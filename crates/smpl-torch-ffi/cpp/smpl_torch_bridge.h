#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SmplModelHandle SmplModelHandle;

typedef struct SmplModelCConfig {
    int32_t is_moe;
    int32_t vocab_size;
    int32_t dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t hidden_dim;
    int32_t max_seq_len;
    double rope_theta;
    int32_t qk_norm;
    int32_t tie_word_embeddings;
    int32_t num_experts;
    int32_t num_experts_per_tok;
    double moe_aux_loss_coef;
    // Optimizer & device config
    int32_t optim_kind; // 0=AdamW, 1=Muon, 2=SGD
    double lr;
    double muon_lr;
    double muon_momentum;
    int32_t muon_ns_steps;
    double weight_decay;
    double beta1;
    double beta2;
    double grad_clip;
    int32_t warmup_steps;
    int32_t total_steps;
    double min_lr_ratio;
    int32_t use_bf16;
    uint64_t seed;
    const char* device_str; // "auto", "cpu", "cuda:0", "cuda:1"
} SmplModelCConfig;

int32_t smpl_torch_cuda_is_available(void);
int32_t smpl_torch_cuda_device_count(void);

SmplModelHandle* smpl_model_create(const SmplModelCConfig* cfg, char* err_buf, size_t err_cap);
void smpl_model_destroy(SmplModelHandle* handle);

int64_t smpl_model_total_params(const SmplModelHandle* handle);
int32_t smpl_model_device_name(const SmplModelHandle* handle, char* out_buf, size_t out_cap);

/// Run 1 forward + backward + inner optimizer step (Muon / AdamW / SGD) on GPU/CPU.
/// Returns 0 on success and writes loss to `*out_loss`.
int32_t smpl_model_train_step(
    SmplModelHandle* handle,
    const int64_t* input_ids,
    const int64_t* labels,
    int64_t batch_size,
    int64_t seq_len,
    double* out_loss,
    char* err_buf,
    size_t err_cap
);

/// Run no-grad evaluation forward pass. Returns 0 on success and writes loss to `*out_loss`.
int32_t smpl_model_eval_step(
    SmplModelHandle* handle,
    const int64_t* input_ids,
    const int64_t* labels,
    int64_t batch_size,
    int64_t seq_len,
    double* out_loss,
    char* err_buf,
    size_t err_cap
);

/// Dynamically adjust inner LR multiplier (for Modern PBT hyperparameter perturbation!).
void smpl_model_set_lr_multiplier(SmplModelHandle* handle, double multiplier);

/// Extract concatenated FP32 flat weights for a list of `num_names` parameter names.
int32_t smpl_model_extract_params(
    const SmplModelHandle* handle,
    const char* const* param_names,
    size_t num_names,
    float* out_buf,
    size_t out_len,
    char* err_buf,
    size_t err_cap
);

/// Overwrite named parameters in-place from a concatenated FP32 flat buffer.
int32_t smpl_model_apply_params(
    SmplModelHandle* handle,
    const char* const* param_names,
    size_t num_names,
    const float* in_buf,
    size_t in_len,
    char* err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif
