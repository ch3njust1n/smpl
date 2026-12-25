//! Rayon-parallel native Rust tensor compression pipeline for WAN HG-SGD:
//! - `None`, `Bf16`, `Int8` (block-scaled), `Int4` (4-bit nibble-packed), `E3m0` (Streaming-DiLoCo 4-bit log-magnitude)
//! - `TopK` (fast partial selection) + `DeMo` / `DeMoInt8` (orthonormal Block-DCT + Top-K)
//! - `ErrorFeedbackBuffer` (EF21 / DeMo residual accumulation)
//! - Index-free `SpartaCodec` (deterministic coprime-stride coordinate mask — zero index bytes on wire!)

pub mod codecs;
pub mod sparta;

pub use codecs::{
    CompressedPayload, ErrorFeedbackBuffer, compress_tensor, compress_with_ef, decompress_tensor,
};
pub use sparta::SpartaCodec;
