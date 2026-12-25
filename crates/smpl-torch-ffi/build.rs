//! Cargo build script compiling the C++20 LibTorch compute bridge directly
//! against the installed LibTorch headers & shared libraries (CUDA or CPU-only)
//! with embedded RPATH.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_libtorch_dir() -> Option<PathBuf> {
    for var in ["LIBTORCH", "SMPL_LIBTORCH_DIR"] {
        if let Ok(val) = env::var(var) {
            let p = PathBuf::from(val);
            if p.join("include").exists() && p.join("lib").exists() {
                return Some(p);
            }
        }
    }
    // Check standard user site-packages torch installations
    if let Ok(home) = env::var("HOME") {
        let base = PathBuf::from(&home).join(".local/lib");
        if let Ok(entries) = std::fs::read_dir(&base) {
            for e in entries.flatten() {
                let cand = e.path().join("site-packages/torch");
                if cand.join("include").exists() && cand.join("lib").exists() {
                    return Some(cand);
                }
            }
        }
    }
    // Fallback: ask python3 once at build time only to locate torch's C++ libtorch prefix
    if let Ok(out) = Command::new("python3")
        .args(["-c", "import torch, os; print(os.path.dirname(torch.__file__))"])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let p = PathBuf::from(s);
            if p.join("include").exists() && p.join("lib").exists() {
                return Some(p);
            }
        }
    }
    None
}

fn find_cxx_compiler() -> &'static str {
    for cand in ["g++-13", "g++-12", "g++", "clang++"] {
        if Command::new(cand).arg("--version").output().is_ok() {
            return cand;
        }
    }
    "g++"
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_libtorch)");
    println!("cargo:rerun-if-changed=cpp/smpl_torch_bridge.h");
    println!("cargo:rerun-if-changed=cpp/smpl_torch_bridge.cpp");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=SMPL_LIBTORCH_DIR");

    let libtorch_feature = env::var("CARGO_FEATURE_LIBTORCH").is_ok();
    if !libtorch_feature {
        return;
    }

    let Some(torch_dir) = find_libtorch_dir() else {
        println!("cargo:warning=LibTorch not found; building smpl-torch-ffi with pure-Rust fallback only.");
        return;
    };

    let inc_a = torch_dir.join("include");
    let inc_b = torch_dir.join("include/torch/csrc/api/include");
    let lib_dir = torch_dir.join("lib");

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .compiler(find_cxx_compiler())
        .file("cpp/smpl_torch_bridge.cpp")
        .include("cpp")
        .include(&inc_a)
        .include(&inc_b)
        .flag("-std=c++20")
        .flag("-O3")
        .flag("-D_GLIBCXX_USE_CXX11_ABI=1")
        .flag("-Wno-unused-parameter")
        .flag("-Wno-deprecated-declarations");
    build.compile("smpl_torch_bridge");

    println!("cargo:rustc-cfg=has_libtorch");
    println!("cargo:lib_dir={}", lib_dir.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());

    // Link CUDA libraries eagerly when present (CUDA builds); skip cleanly on CPU-only LibTorch.
    let has_torch_cuda = lib_dir.join("libtorch_cuda.so").exists();
    let has_c10_cuda = lib_dir.join("libc10_cuda.so").exists();
    if has_torch_cuda || has_c10_cuda {
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
        if has_torch_cuda {
            println!("cargo:rustc-link-lib=dylib=torch_cuda");
        }
        if has_c10_cuda {
            println!("cargo:rustc-link-lib=dylib=c10_cuda");
        }
    }
    println!("cargo:rustc-link-lib=dylib=torch");
    println!("cargo:rustc-link-lib=dylib=torch_cpu");
    println!("cargo:rustc-link-lib=dylib=c10");

    // Link libstdc++ cleanly
    if Path::new("/usr/lib/x86_64-linux-gnu").exists() {
        println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
