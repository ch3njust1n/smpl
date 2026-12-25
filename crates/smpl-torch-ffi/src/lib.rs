//! Safe Rust wrapper around the C++20 LibTorch 2.13+cu130 compute backend, plus a pure-Rust
//! fallback backend so Pure Seeders and LibTorch-free CI builds work cleanly.

use anyhow::{bail, Result};
use safetensors::{Dtype, SafeTensors};
use smpl_core::{
    FragmentPlan, FragmentSpec, InnerOptimConfig, InnerOptimKind, ModelSpec, resolve_model_spec,
};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_float, c_int};

pub trait ComputeBackend: Send {
    fn backend_name(&self) -> &str;
    fn device_name(&self) -> String;
    fn total_params(&self) -> u64;
    fn train_step(&mut self, input_ids: &[i64], labels: &[i64], batch_size: usize, seq_len: usize) -> Result<f64>;
    fn eval_step(&mut self, input_ids: &[i64], labels: &[i64], batch_size: usize, seq_len: usize) -> Result<f64>;
    fn set_lr_multiplier(&mut self, mult: f64);
    fn extract_fragment(&self, spec: &FragmentSpec) -> Result<Vec<f32>>;
    fn apply_fragment(&mut self, spec: &FragmentSpec, data: &[f32]) -> Result<()>;

    /// Serialize an entire fragment into standard HuggingFace SafeTensors bytes for BitTorrent seeding!
    fn export_fragment_safetensors(&self, spec: &FragmentSpec) -> Result<Vec<u8>> {
        let flat = self.extract_fragment(spec)?;
        let mut raw_slices: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(spec.params.len());
        for p in &spec.params {
            let off = p.offset_in_fragment as usize;
            let len = p.numel as usize;
            let bytes: Vec<u8> = flat[off..off + len]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect();
            raw_slices.push((p.name.clone(), p.shape.clone(), bytes));
        }
        let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = raw_slices
            .iter()
            .map(|(n, shape, b)| {
                (
                    n.as_str(),
                    safetensors::tensor::TensorView::new(Dtype::F32, shape.clone(), b).unwrap(),
                )
            })
            .collect();
        Ok(safetensors::serialize(views, &None)?)
    }

    /// Load a verified SafeTensors fragment blob fetched via BitTorrent straight into GPU/CPU weights!
    fn import_fragment_safetensors(&mut self, spec: &FragmentSpec, st_bytes: &[u8]) -> Result<()> {
        let st = SafeTensors::deserialize(st_bytes)?;
        let mut flat = vec![0.0f32; spec.total_numel as usize];
        for p in &spec.params {
            let view = st.tensor(&p.name)?;
            let raw = view.data();
            let off = p.offset_in_fragment as usize;
            let len = p.numel as usize;
            if raw.len() != len * 4 {
                bail!("safetensors size mismatch for {}", p.name);
            }
            for (i, ch) in raw.chunks_exact(4).enumerate() {
                flat[off + i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        self.apply_fragment(spec, &flat)
    }
}

pub fn cuda_available() -> bool {
    #[cfg(has_libtorch)]
    {
        unsafe { ffi::smpl_torch_cuda_is_available() != 0 }
    }
    #[cfg(not(has_libtorch))]
    {
        false
    }
}

pub fn cuda_device_count() -> i32 {
    #[cfg(has_libtorch)]
    {
        unsafe { ffi::smpl_torch_cuda_device_count() }
    }
    #[cfg(not(has_libtorch))]
    {
        0
    }
}

pub fn create_backend(
    model_spec: &ModelSpec,
    optim_cfg: &InnerOptimConfig,
    device: &str,
    seed: u64,
    plan: &FragmentPlan,
) -> Result<Box<dyn ComputeBackend>> {
    #[cfg(has_libtorch)]
    {
        let resolved = resolve_model_spec(model_spec);
        let backend = LibTorchBackend::new(&resolved, optim_cfg, device, seed)?;
        let _ = plan;
        return Ok(Box::new(backend));
    }
    #[cfg(not(has_libtorch))]
    {
        let _ = (model_spec, optim_cfg, device);
        Ok(Box::new(PureRustSimBackend::new(plan, seed)))
    }
}

#[cfg(has_libtorch)]
mod ffi {
    use super::*;

    #[repr(C)]
    pub struct SmplModelHandle {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct SmplModelCConfig {
        pub is_moe: i32,
        pub vocab_size: i32,
        pub dim: i32,
        pub n_layers: i32,
        pub n_heads: i32,
        pub n_kv_heads: i32,
        pub hidden_dim: i32,
        pub max_seq_len: i32,
        pub rope_theta: c_double,
        pub qk_norm: i32,
        pub tie_word_embeddings: i32,
        pub num_experts: i32,
        pub num_experts_per_tok: i32,
        pub moe_aux_loss_coef: c_double,
        pub optim_kind: i32,
        pub lr: c_double,
        pub muon_lr: c_double,
        pub muon_momentum: c_double,
        pub muon_ns_steps: i32,
        pub weight_decay: c_double,
        pub beta1: c_double,
        pub beta2: c_double,
        pub grad_clip: c_double,
        pub warmup_steps: i32,
        pub total_steps: i32,
        pub min_lr_ratio: c_double,
        pub use_bf16: i32,
        pub seed: u64,
        pub device_str: *const c_char,
    }

    extern "C" {
        pub fn smpl_torch_cuda_is_available() -> i32;
        pub fn smpl_torch_cuda_device_count() -> i32;
        pub fn smpl_model_create(cfg: *const SmplModelCConfig, err_buf: *mut c_char, err_cap: usize) -> *mut SmplModelHandle;
        pub fn smpl_model_destroy(handle: *mut SmplModelHandle);
        pub fn smpl_model_total_params(handle: *const SmplModelHandle) -> i64;
        pub fn smpl_model_device_name(handle: *const SmplModelHandle, out_buf: *mut c_char, out_cap: usize) -> i32;
        pub fn smpl_model_train_step(
            handle: *mut SmplModelHandle,
            input_ids: *const i64,
            labels: *const i64,
            batch_size: i64,
            seq_len: i64,
            out_loss: *mut c_double,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn smpl_model_eval_step(
            handle: *mut SmplModelHandle,
            input_ids: *const i64,
            labels: *const i64,
            batch_size: i64,
            seq_len: i64,
            out_loss: *mut c_double,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn smpl_model_set_lr_multiplier(handle: *mut SmplModelHandle, mult: c_double);
        pub fn smpl_model_extract_params(
            handle: *const SmplModelHandle,
            param_names: *const *const c_char,
            num_names: usize,
            out_buf: *mut c_float,
            out_len: usize,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn smpl_model_apply_params(
            handle: *mut SmplModelHandle,
            param_names: *const *const c_char,
            num_names: usize,
            in_buf: *const c_float,
            in_len: usize,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
    }
}

#[cfg(has_libtorch)]
pub struct LibTorchBackend {
    handle: *mut ffi::SmplModelHandle,
}

#[cfg(has_libtorch)]
unsafe impl Send for LibTorchBackend {}

#[cfg(has_libtorch)]
impl Drop for LibTorchBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { ffi::smpl_model_destroy(self.handle) };
        }
    }
}

#[cfg(has_libtorch)]
impl LibTorchBackend {
    pub fn new(spec: &ModelSpec, optim: &InnerOptimConfig, device: &str, seed: u64) -> Result<Self> {
        let dev_c = CString::new(device)?;
        let c_cfg = ffi::SmplModelCConfig {
            is_moe: i32::from(spec.is_moe),
            vocab_size: spec.vocab_size as i32,
            dim: spec.dim as i32,
            n_layers: spec.n_layers as i32,
            n_heads: spec.n_heads as i32,
            n_kv_heads: spec.n_kv_heads as i32,
            hidden_dim: spec.hidden_dim as i32,
            max_seq_len: spec.max_seq_len as i32,
            rope_theta: spec.rope_theta,
            qk_norm: i32::from(spec.qk_norm),
            tie_word_embeddings: i32::from(spec.tie_word_embeddings),
            num_experts: spec.num_experts as i32,
            num_experts_per_tok: spec.num_experts_per_tok as i32,
            moe_aux_loss_coef: spec.moe_aux_loss_coef,
            optim_kind: match optim.kind {
                InnerOptimKind::AdamW => 0,
                InnerOptimKind::Muon => 1,
                InnerOptimKind::Sgd => 2,
            },
            lr: optim.lr,
            muon_lr: optim.muon_lr,
            muon_momentum: optim.muon_momentum,
            muon_ns_steps: optim.muon_ns_steps as i32,
            weight_decay: optim.weight_decay,
            beta1: optim.beta1,
            beta2: optim.beta2,
            grad_clip: optim.grad_clip,
            warmup_steps: optim.warmup_steps as i32,
            total_steps: optim.total_steps as i32,
            min_lr_ratio: optim.min_lr_ratio,
            use_bf16: i32::from(optim.use_bf16),
            seed,
            device_str: dev_c.as_ptr(),
        };
        let mut err = vec![0i8; 1024];
        let handle = unsafe { ffi::smpl_model_create(&c_cfg, err.as_mut_ptr(), err.len()) };
        if handle.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            bail!("LibTorch model creation failed: {msg}");
        }
        Ok(Self { handle })
    }
}

#[cfg(has_libtorch)]
impl ComputeBackend for LibTorchBackend {
    fn backend_name(&self) -> &str {
        "libtorch-cpp20-cuda"
    }

    fn device_name(&self) -> String {
        let mut buf = vec![0i8; 128];
        unsafe { ffi::smpl_model_device_name(self.handle, buf.as_mut_ptr(), buf.len()) };
        unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
    }

    fn total_params(&self) -> u64 {
        unsafe { ffi::smpl_model_total_params(self.handle) as u64 }
    }

    fn train_step(&mut self, input_ids: &[i64], labels: &[i64], batch_size: usize, seq_len: usize) -> Result<f64> {
        let mut loss = 0.0f64;
        let mut err = vec![0i8; 1024];
        let rc = unsafe {
            ffi::smpl_model_train_step(
                self.handle,
                input_ids.as_ptr(),
                labels.as_ptr(),
                batch_size as i64,
                seq_len as i64,
                &mut loss,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            bail!("LibTorch train_step failed: {msg}");
        }
        Ok(loss)
    }

    fn eval_step(&mut self, input_ids: &[i64], labels: &[i64], batch_size: usize, seq_len: usize) -> Result<f64> {
        let mut loss = 0.0f64;
        let mut err = vec![0i8; 1024];
        let rc = unsafe {
            ffi::smpl_model_eval_step(
                self.handle,
                input_ids.as_ptr(),
                labels.as_ptr(),
                batch_size as i64,
                seq_len as i64,
                &mut loss,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            bail!("LibTorch eval_step failed: {msg}");
        }
        Ok(loss)
    }

    fn set_lr_multiplier(&mut self, mult: f64) {
        unsafe { ffi::smpl_model_set_lr_multiplier(self.handle, mult) };
    }

    fn extract_fragment(&self, spec: &FragmentSpec) -> Result<Vec<f32>> {
        let c_names: Vec<CString> = spec
            .params
            .iter()
            .map(|p| CString::new(p.name.as_str()).unwrap())
            .collect();
        let ptrs: Vec<*const c_char> = c_names.iter().map(|c| c.as_ptr()).collect();
        let mut out = vec![0.0f32; spec.total_numel as usize];
        let mut err = vec![0i8; 1024];
        let rc = unsafe {
            ffi::smpl_model_extract_params(
                self.handle,
                ptrs.as_ptr(),
                ptrs.len(),
                out.as_mut_ptr(),
                out.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            bail!("LibTorch extract_params failed: {msg}");
        }
        Ok(out)
    }

    fn apply_fragment(&mut self, spec: &FragmentSpec, data: &[f32]) -> Result<()> {
        let c_names: Vec<CString> = spec
            .params
            .iter()
            .map(|p| CString::new(p.name.as_str()).unwrap())
            .collect();
        let ptrs: Vec<*const c_char> = c_names.iter().map(|c| c.as_ptr()).collect();
        let mut err = vec![0i8; 1024];
        let rc = unsafe {
            ffi::smpl_model_apply_params(
                self.handle,
                ptrs.as_ptr(),
                ptrs.len(),
                data.as_ptr(),
                data.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            bail!("LibTorch apply_params failed: {msg}");
        }
        Ok(())
    }
}

/// Pure-Rust quadratic/linear simulation backend for LibTorch-free pure-seeder / CI builds.
pub struct PureRustSimBackend {
    fragments: HashMap<usize, Vec<f32>>,
    target: HashMap<usize, Vec<f32>>,
    total: u64,
    lr_mult: f64,
}

impl PureRustSimBackend {
    pub fn new(plan: &FragmentPlan, seed: u64) -> Self {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut fragments = HashMap::new();
        let mut target = HashMap::new();
        for f in &plan.fragments {
            let n = f.total_numel as usize;
            let w: Vec<f32> = (0..n).map(|_| rng.gen_range(-0.1..0.1)).collect();
            let t: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
            fragments.insert(f.fragment_id, w);
            target.insert(f.fragment_id, t);
        }
        Self {
            fragments,
            target,
            total: plan.total_numel,
            lr_mult: 1.0,
        }
    }
}

impl ComputeBackend for PureRustSimBackend {
    fn backend_name(&self) -> &str {
        "pure-rust-sim"
    }

    fn device_name(&self) -> String {
        "cpu".into()
    }

    fn total_params(&self) -> u64 {
        self.total
    }

    fn train_step(&mut self, _input_ids: &[i64], _labels: &[i64], _batch_size: usize, _seq_len: usize) -> Result<f64> {
        let lr = (0.05 * self.lr_mult) as f32;
        let mut mse = 0.0f64;
        let mut n = 0usize;
        for (fid, w) in &mut self.fragments {
            let t = &self.target[fid];
            for (wi, &ti) in w.iter_mut().zip(t.iter()) {
                let diff = *wi - ti;
                mse += (diff as f64) * (diff as f64);
                *wi -= lr * diff;
            }
            n += w.len();
        }
        Ok(mse / n.max(1) as f64)
    }

    fn eval_step(&mut self, _input_ids: &[i64], _labels: &[i64], _batch_size: usize, _seq_len: usize) -> Result<f64> {
        let mut mse = 0.0f64;
        let mut n = 0usize;
        for (fid, w) in &self.fragments {
            let t = &self.target[fid];
            for (&wi, &ti) in w.iter().zip(t.iter()) {
                let diff = (wi - ti) as f64;
                mse += diff * diff;
            }
            n += w.len();
        }
        Ok(mse / n.max(1) as f64)
    }

    fn set_lr_multiplier(&mut self, mult: f64) {
        self.lr_mult = mult;
    }

    fn extract_fragment(&self, spec: &FragmentSpec) -> Result<Vec<f32>> {
        Ok(self.fragments[&spec.fragment_id].clone())
    }

    fn apply_fragment(&mut self, spec: &FragmentSpec, data: &[f32]) -> Result<()> {
        self.fragments.insert(spec.fragment_id, data.to_vec());
        Ok(())
    }
}
