fn main() {
    if let Ok(lib_dir) = std::env::var("DEP_SMPL_TORCH_BRIDGE_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
    }
}
