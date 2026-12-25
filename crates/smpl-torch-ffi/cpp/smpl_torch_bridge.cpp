// Native C++20 LibTorch 2.13+cu130 Compute Backend for SMPL v2 (Zero Python Runtime!)
// Implements:
// - Modern Decoder-Only Transformer & Sparse MoE (RMSNorm, RoPE, SwiGLU, GQA, QK-Norm, FlashAttn SDPA)
// - Mixed-Precision BF16 CUDA Tensor Core forward/backward with FP32 master parameters
// - Muon (5-step quintic Newton-Schulz orthogonalized momentum for 2D matrices + Aux AdamW for 1D/emb)
// - Fused AdamW and Momentum SGD with Cosine LR schedule & live Modern PBT LR multiplier
// - Deterministic named fragment extract/apply for Streaming HG-SGD & BitTorrent SafeTensors checkpoints

#include "smpl_torch_bridge.h"

#include <torch/torch.h>
#include <ATen/autocast_mode.h>
#include <c10/core/DeviceGuard.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    size_t n = std::min(cap - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

torch::Device resolve_device(const char* spec) {
    std::string s = spec ? std::string(spec) : "auto";
    if (s == "auto") {
        if (torch::cuda::is_available()) {
            return torch::Device(torch::kCUDA, 0);
        }
        return torch::Device(torch::kCPU);
    }
    if (s == "cpu") {
        return torch::Device(torch::kCPU);
    }
    if (s == "cuda") {
        return torch::Device(torch::kCUDA, 0);
    }
    if (s.rfind("cuda:", 0) == 0) {
        int idx = std::stoi(s.substr(5));
        return torch::Device(torch::kCUDA, static_cast<torch::DeviceIndex>(idx));
    }
    return torch::Device(torch::kCPU);
}

// =========================================================================
// Frontier Transformer & Sparse MoE Modules in LibTorch C++20
// =========================================================================

struct RMSNormImpl : torch::nn::Module {
    torch::Tensor weight;
    double eps;

    RMSNormImpl(int64_t dim, double eps_ = 1e-6) : eps(eps_) {
        weight = register_parameter("weight", torch::ones({dim}));
    }

    torch::Tensor forward(const torch::Tensor& x) {
        auto xf = x.to(torch::kFloat32);
        auto norm = xf.pow(2).mean(-1, /*keepdim=*/true);
        auto out = xf * torch::rsqrt(norm + eps);
        return out.to(x.dtype()) * weight.to(x.dtype());
    }
};
TORCH_MODULE(RMSNorm);

static std::pair<torch::Tensor, torch::Tensor> compute_rope(
    int64_t head_dim, int64_t seq_len, double theta, torch::Device dev
) {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto ar = torch::arange(0, head_dim, 2, opts);
    auto freqs = 1.0 / torch::pow(theta, ar / static_cast<double>(head_dim));
    auto t = torch::arange(0, seq_len, opts);
    auto angles = torch::outer(t, freqs);
    return {torch::cos(angles), torch::sin(angles)};
}

static torch::Tensor apply_rope(const torch::Tensor& x, const torch::Tensor& cos_t, const torch::Tensor& sin_t) {
    // x: [B, H, T, D]
    int64_t half = x.size(-1) / 2;
    int64_t seq = x.size(2);
    auto x1 = x.slice(-1, 0, half);
    auto x2 = x.slice(-1, half, 2 * half);
    auto c = cos_t.slice(0, 0, seq).unsqueeze(0).unsqueeze(0).to(x.dtype());
    auto s = sin_t.slice(0, 0, seq).unsqueeze(0).unsqueeze(0).to(x.dtype());
    return torch::cat({x1 * c - x2 * s, x2 * c + x1 * s}, -1);
}

struct GQAImpl : torch::nn::Module {
    int64_t n_heads, n_kv_heads, head_dim, kv_rep;
    bool use_qk_norm;
    torch::nn::Linear q_proj{nullptr}, k_proj{nullptr}, v_proj{nullptr}, o_proj{nullptr};
    RMSNorm q_norm{nullptr}, k_norm{nullptr};

    GQAImpl(int64_t dim, int64_t nh, int64_t nkv, bool qk_norm_)
        : n_heads(nh), n_kv_heads(nkv), head_dim(dim / nh), kv_rep(nh / nkv), use_qk_norm(qk_norm_) {
        q_proj = register_module("q_proj", torch::nn::Linear(torch::nn::LinearOptions(dim, nh * head_dim).bias(false)));
        k_proj = register_module("k_proj", torch::nn::Linear(torch::nn::LinearOptions(dim, nkv * head_dim).bias(false)));
        v_proj = register_module("v_proj", torch::nn::Linear(torch::nn::LinearOptions(dim, nkv * head_dim).bias(false)));
        o_proj = register_module("o_proj", torch::nn::Linear(torch::nn::LinearOptions(nh * head_dim, dim).bias(false)));
        if (use_qk_norm) {
            q_norm = register_module("q_norm", RMSNorm(head_dim));
            k_norm = register_module("k_norm", RMSNorm(head_dim));
        }
    }

    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& cos_t, const torch::Tensor& sin_t) {
        int64_t b = x.size(0), t = x.size(1);
        auto q = q_proj(x).view({b, t, n_heads, head_dim}).transpose(1, 2);
        auto k = k_proj(x).view({b, t, n_kv_heads, head_dim}).transpose(1, 2);
        auto v = v_proj(x).view({b, t, n_kv_heads, head_dim}).transpose(1, 2);

        if (use_qk_norm) {
            q = q_norm(q);
            k = k_norm(k);
        }
        q = apply_rope(q, cos_t, sin_t);
        k = apply_rope(k, cos_t, sin_t);

        if (kv_rep > 1) {
            k = k.repeat_interleave(kv_rep, 1);
            v = v.repeat_interleave(kv_rep, 1);
        }
        // Native FlashAttention / Memory-Efficient SDPA on CUDA 13 Tensor Cores!
        auto out = at::scaled_dot_product_attention(
            q, k, v, /*attn_mask=*/c10::nullopt, /*dropout_p=*/0.0, /*is_causal=*/true
        );
        out = out.transpose(1, 2).contiguous().view({b, t, n_heads * head_dim});
        return o_proj(out);
    }
};
TORCH_MODULE(GQA);

struct SwiGLUImpl : torch::nn::Module {
    torch::nn::Linear gate_proj{nullptr}, up_proj{nullptr}, down_proj{nullptr};

    SwiGLUImpl(int64_t dim, int64_t hidden) {
        gate_proj = register_module("gate_proj", torch::nn::Linear(torch::nn::LinearOptions(dim, hidden).bias(false)));
        up_proj = register_module("up_proj", torch::nn::Linear(torch::nn::LinearOptions(dim, hidden).bias(false)));
        down_proj = register_module("down_proj", torch::nn::Linear(torch::nn::LinearOptions(hidden, dim).bias(false)));
    }

    torch::Tensor forward(const torch::Tensor& x) {
        return down_proj(torch::silu(gate_proj(x)) * up_proj(x));
    }
};
TORCH_MODULE(SwiGLU);

struct SparseMoEImpl : torch::nn::Module {
    int64_t num_experts, top_k;
    torch::nn::Linear router{nullptr};
    torch::nn::ModuleList experts{nullptr};

    SparseMoEImpl(int64_t dim, int64_t hidden, int64_t n_exp, int64_t k)
        : num_experts(n_exp), top_k(std::min(k, n_exp)) {
        router = register_module("router", torch::nn::Linear(torch::nn::LinearOptions(dim, n_exp).bias(false)));
        experts = register_module("experts", torch::nn::ModuleList());
        for (int64_t i = 0; i < n_exp; ++i) {
            experts->push_back(SwiGLU(dim, hidden));
        }
    }

    std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& x) {
        int64_t b = x.size(0), t = x.size(1), d = x.size(2);
        auto flat_x = x.reshape({-1, d});
        auto logits = router(flat_x);
        auto probs = torch::softmax(logits.to(torch::kFloat32), -1);
        auto top = torch::topk(probs, top_k, -1);
        auto top_w = std::get<0>(top);
        auto top_idx = std::get<1>(top);
        top_w = (top_w / (top_w.sum(-1, true) + 1e-9)).to(x.dtype());

        auto one_hot = torch::nn::functional::one_hot(top_idx.select(1, 0), num_experts).to(torch::kFloat32);
        auto aux_loss = static_cast<double>(num_experts) * (one_hot.mean(0) * probs.mean(0)).sum();

        auto out = torch::zeros_like(flat_x);
        for (int64_t e = 0; e < num_experts; ++e) {
            auto mask = (top_idx == e);
            if (!mask.any().item<bool>()) continue;
            auto coords = torch::nonzero(mask);
            auto tok_idx = coords.select(1, 0);
            auto slot_idx = coords.select(1, 1);
            auto e_out = experts->ptr<SwiGLUImpl>(e)->forward(flat_x.index_select(0, tok_idx));
            auto w = top_w.index({tok_idx, slot_idx}).unsqueeze(-1);
            out.index_add_(0, tok_idx, (e_out * w).to(out.dtype()));
        }
        return {out.view({b, t, d}), aux_loss};
    }
};
TORCH_MODULE(SparseMoE);

struct TransformerBlockImpl : torch::nn::Module {
    bool is_moe;
    RMSNorm attn_norm{nullptr}, ffn_norm{nullptr};
    GQA attn{nullptr};
    SwiGLU dense_ffn{nullptr};
    SparseMoE moe_ffn{nullptr};

    TransformerBlockImpl(const SmplModelCConfig& c) : is_moe(c.is_moe != 0) {
        attn_norm = register_module("attn_norm", RMSNorm(c.dim));
        attn = register_module("attn", GQA(c.dim, c.n_heads, c.n_kv_heads, c.qk_norm != 0));
        ffn_norm = register_module("ffn_norm", RMSNorm(c.dim));
        if (is_moe) {
            moe_ffn = register_module("ffn", SparseMoE(c.dim, c.hidden_dim, c.num_experts, c.num_experts_per_tok));
        } else {
            dense_ffn = register_module("ffn", SwiGLU(c.dim, c.hidden_dim));
        }
    }

    std::pair<torch::Tensor, torch::Tensor> forward(
        const torch::Tensor& x_in, const torch::Tensor& cos_t, const torch::Tensor& sin_t
    ) {
        auto x = x_in + attn(attn_norm(x_in), cos_t, sin_t);
        if (is_moe) {
            auto [ffn_out, aux] = moe_ffn(ffn_norm(x));
            return {x + ffn_out, aux};
        }
        return {x + dense_ffn(ffn_norm(x)), torch::Tensor()};
    }
};
TORCH_MODULE(TransformerBlock);

struct SMPLTransformerImpl : torch::nn::Module {
    SmplModelCConfig cfg;
    torch::nn::Embedding tok_embeddings{nullptr};
    torch::nn::ModuleList layers{nullptr};
    RMSNorm norm{nullptr};
    torch::nn::Linear lm_head{nullptr};
    torch::Tensor rope_cos, rope_sin;
    int64_t rope_len = 0;

    SMPLTransformerImpl(const SmplModelCConfig& c) : cfg(c) {
        tok_embeddings = register_module("tok_embeddings", torch::nn::Embedding(c.vocab_size, c.dim));
        layers = register_module("layers", torch::nn::ModuleList());
        for (int32_t i = 0; i < c.n_layers; ++i) {
            layers->push_back(TransformerBlock(c));
        }
        norm = register_module("norm", RMSNorm(c.dim));
        lm_head = register_module("lm_head", torch::nn::Linear(torch::nn::LinearOptions(c.dim, c.vocab_size).bias(false)));

        torch::NoGradGuard ng;
        double std = 0.02;
        double resid_std = std / std::sqrt(2.0 * std::max(1, c.n_layers));
        for (auto& kv : named_parameters()) {
            const auto& name = kv.key();
            auto& p = kv.value();
            if (name.find("norm") != std::string::npos) {
                p.fill_(1.0);
            } else if (name.find("o_proj") != std::string::npos || name.find("down_proj") != std::string::npos) {
                torch::nn::init::normal_(p, 0.0, resid_std);
            } else {
                torch::nn::init::normal_(p, 0.0, std);
            }
        }
    }

    torch::Tensor forward_loss(const torch::Tensor& input_ids, const torch::Tensor& labels) {
        int64_t seq = input_ids.size(1);
        auto x = tok_embeddings(input_ids);
        if (!rope_cos.defined() || rope_len < seq || rope_cos.device() != x.device()) {
            int64_t target = std::max<int64_t>(seq, std::min<int64_t>(cfg.max_seq_len, 4096));
            auto [c, s] = compute_rope(cfg.dim / cfg.n_heads, target, cfg.rope_theta, x.device());
            rope_cos = c;
            rope_sin = s;
            rope_len = target;
        }
        torch::Tensor total_aux;
        for (size_t i = 0; i < layers->size(); ++i) {
            auto [h, aux] = layers->ptr<TransformerBlockImpl>(i)->forward(x, rope_cos, rope_sin);
            x = h;
            if (aux.defined()) {
                total_aux = total_aux.defined() ? (total_aux + aux) : aux;
            }
        }
        auto logits = lm_head(norm(x));
        auto loss = torch::nn::functional::cross_entropy(
            logits.reshape({-1, logits.size(-1)}).to(torch::kFloat32),
            labels.reshape({-1})
        );
        if (total_aux.defined() && cfg.moe_aux_loss_coef > 0.0) {
            loss = loss + (cfg.moe_aux_loss_coef / std::max(1, cfg.n_layers)) * total_aux;
        }
        return loss;
    }
};
TORCH_MODULE(SMPLTransformer);

// =========================================================================
// Native GPU Muon (Newton-Schulz) + Aux AdamW + SGD Inner Optimizer
// =========================================================================

static torch::Tensor newton_schulz_5(const torch::Tensor& g, int steps) {
    constexpr double a = 3.4445, b = -4.7750, c = 2.0315;
    auto x = g.is_cuda() ? g.to(torch::kBFloat16) : g.to(torch::kFloat32);
    bool transposed = x.size(0) > x.size(1);
    if (transposed) x = x.t();
    x = x / (x.norm() + 1e-7);
    for (int i = 0; i < steps; ++i) {
        auto aa = torch::matmul(x, x.t());
        auto bb = b * aa + c * torch::matmul(aa, aa);
        x = a * x + torch::matmul(bb, x);
    }
    if (transposed) x = x.t();
    return x.to(g.dtype());
}

struct ParamOptState {
    int64_t step = 0;
    torch::Tensor m;
    torch::Tensor v;
};

struct NativeOptimizer {
    SmplModelCConfig cfg;
    int64_t global_step = 0;
    double pbt_lr_mult = 1.0;
    std::unordered_map<std::string, ParamOptState> state;

    explicit NativeOptimizer(const SmplModelCConfig& c) : cfg(c) {}

    double schedule_factor() const {
        if (cfg.warmup_steps > 0 && global_step < cfg.warmup_steps) {
            return static_cast<double>(global_step + 1) / static_cast<double>(cfg.warmup_steps);
        }
        double denom = static_cast<double>(std::max(1, cfg.total_steps - cfg.warmup_steps));
        double p = std::clamp(static_cast<double>(global_step - cfg.warmup_steps) / denom, 0.0, 1.0);
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + std::cos(M_PI * p));
    }

    void step(SMPLTransformer& model) {
        torch::NoGradGuard ng;
        double mult = schedule_factor() * pbt_lr_mult;
        global_step += 1;

        for (auto& kv : model->named_parameters()) {
            const std::string& name = kv.key();
            auto& p = kv.value();
            if (!p.grad().defined()) continue;
            auto g = p.grad();

            bool is_emb_or_head = (name.find("embed") != std::string::npos) || (name.find("lm_head") != std::string::npos);
            bool use_muon = (cfg.optim_kind == 1) && (p.dim() == 2) && !is_emb_or_head && (p.size(0) >= 2 && p.size(1) >= 2);
            double wd = (p.dim() >= 2 && !is_emb_or_head) ? cfg.weight_decay : 0.0;

            auto& st = state[name];
            st.step += 1;

            if (use_muon) {
                double lr = cfg.muon_lr * mult;
                if (!st.m.defined()) st.m = torch::zeros_like(g);
                st.m.mul_(cfg.muon_momentum).add_(g);
                auto nest = g + cfg.muon_momentum * st.m;
                auto orth = newton_schulz_5(nest, std::max(1, cfg.muon_ns_steps));
                double aspect = std::sqrt(std::max(1.0, static_cast<double>(p.size(0)) / static_cast<double>(p.size(1))));
                if (wd > 0.0) p.mul_(1.0 - lr * wd);
                p.add_(orth, -lr * aspect);
            } else if (cfg.optim_kind == 2) {
                double lr = cfg.lr * mult;
                if (!st.m.defined()) st.m = torch::zeros_like(g);
                st.m.mul_(0.9).add_(g);
                if (wd > 0.0) p.mul_(1.0 - lr * wd);
                p.add_(st.m, -lr);
            } else {
                // AdamW
                double lr = cfg.lr * mult;
                if (!st.m.defined()) {
                    st.m = torch::zeros_like(p);
                    st.v = torch::zeros_like(p);
                }
                st.m.mul_(cfg.beta1).add_(g, 1.0 - cfg.beta1);
                st.v.mul_(cfg.beta2).addcmul_(g, g, 1.0 - cfg.beta2);
                double bc1 = 1.0 - std::pow(cfg.beta1, static_cast<double>(st.step));
                double bc2 = 1.0 - std::pow(cfg.beta2, static_cast<double>(st.step));
                if (wd > 0.0) p.mul_(1.0 - lr * wd);
                auto denom = (st.v.sqrt() / std::sqrt(bc2)).add_(1e-8);
                p.addcdiv_(st.m, denom, -lr / bc1);
            }
        }
    }
};

} // namespace

struct SmplModelHandle {
    SmplModelCConfig cfg;
    torch::Device device;
    SMPLTransformer model;
    NativeOptimizer optim;
    std::unordered_map<std::string, torch::Tensor> param_map;

    SmplModelHandle(const SmplModelCConfig& c, torch::Device dev)
        : cfg(c), device(dev), model(c), optim(c) {
        model->to(device);
        for (auto& kv : model->named_parameters()) {
            param_map.emplace(kv.key(), kv.value());
        }
    }
};

extern "C" {

int32_t smpl_torch_cuda_is_available(void) {
    return torch::cuda::is_available() ? 1 : 0;
}

int32_t smpl_torch_cuda_device_count(void) {
    return static_cast<int32_t>(torch::cuda::device_count());
}

SmplModelHandle* smpl_model_create(const SmplModelCConfig* cfg, char* err_buf, size_t err_cap) {
    try {
        torch::manual_seed(static_cast<uint64_t>(cfg->seed));
        if (torch::cuda::is_available()) {
            torch::cuda::manual_seed_all(static_cast<uint64_t>(cfg->seed));
        }
        auto dev = resolve_device(cfg->device_str);
        c10::OptionalDeviceGuard guard(dev.is_cuda() ? std::optional<c10::Device>(dev) : std::nullopt);
        return new SmplModelHandle(*cfg, dev);
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return nullptr;
    }
}

void smpl_model_destroy(SmplModelHandle* handle) {
    delete handle;
}

int64_t smpl_model_total_params(const SmplModelHandle* handle) {
    if (!handle) return 0;
    int64_t total = 0;
    for (const auto& kv : handle->param_map) {
        total += kv.second.numel();
    }
    return total;
}

int32_t smpl_model_device_name(const SmplModelHandle* handle, char* out_buf, size_t out_cap) {
    if (!handle) return -1;
    std::string s = handle->device.str();
    write_err(out_buf, out_cap, s);
    return 0;
}

int32_t smpl_model_train_step(
    SmplModelHandle* handle,
    const int64_t* input_ids,
    const int64_t* labels,
    int64_t batch_size,
    int64_t seq_len,
    double* out_loss,
    char* err_buf,
    size_t err_cap
) {
    try {
        c10::OptionalDeviceGuard guard(
            handle->device.is_cuda() ? std::optional<c10::Device>(handle->device) : std::nullopt
        );
        handle->model->train();
        for (auto& kv : handle->param_map) {
            if (kv.second.grad().defined()) {
                kv.second.mutable_grad().reset();
            }
        }
        auto cpu_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
        auto x = torch::from_blob(const_cast<int64_t*>(input_ids), {batch_size, seq_len}, cpu_opts).to(handle->device);
        auto y = torch::from_blob(const_cast<int64_t*>(labels), {batch_size, seq_len}, cpu_opts).to(handle->device);

        torch::Tensor loss;
        if (handle->cfg.use_bf16 && handle->device.is_cuda()) {
            at::autocast::set_autocast_enabled(at::kCUDA, true);
            at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
            loss = handle->model->forward_loss(x, y);
            at::autocast::clear_cache();
            at::autocast::set_autocast_enabled(at::kCUDA, false);
        } else {
            loss = handle->model->forward_loss(x, y);
        }

        loss.backward();

        if (handle->cfg.grad_clip > 0.0) {
            torch::nn::utils::clip_grad_norm_(handle->model->parameters(), handle->cfg.grad_clip);
        }
        handle->optim.step(handle->model);
        *out_loss = loss.detach().to(torch::kFloat64).item<double>();
        return 0;
    } catch (const std::exception& e) {
        if (handle && handle->device.is_cuda()) {
            at::autocast::set_autocast_enabled(at::kCUDA, false);
        }
        write_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t smpl_model_eval_step(
    SmplModelHandle* handle,
    const int64_t* input_ids,
    const int64_t* labels,
    int64_t batch_size,
    int64_t seq_len,
    double* out_loss,
    char* err_buf,
    size_t err_cap
) {
    try {
        c10::OptionalDeviceGuard guard(
            handle->device.is_cuda() ? std::optional<c10::Device>(handle->device) : std::nullopt
        );
        torch::NoGradGuard ng;
        handle->model->eval();
        auto cpu_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
        auto x = torch::from_blob(const_cast<int64_t*>(input_ids), {batch_size, seq_len}, cpu_opts).to(handle->device);
        auto y = torch::from_blob(const_cast<int64_t*>(labels), {batch_size, seq_len}, cpu_opts).to(handle->device);

        torch::Tensor loss;
        if (handle->cfg.use_bf16 && handle->device.is_cuda()) {
            at::autocast::set_autocast_enabled(at::kCUDA, true);
            at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
            loss = handle->model->forward_loss(x, y);
            at::autocast::clear_cache();
            at::autocast::set_autocast_enabled(at::kCUDA, false);
        } else {
            loss = handle->model->forward_loss(x, y);
        }
        *out_loss = loss.to(torch::kFloat64).item<double>();
        return 0;
    } catch (const std::exception& e) {
        if (handle && handle->device.is_cuda()) {
            at::autocast::set_autocast_enabled(at::kCUDA, false);
        }
        write_err(err_buf, err_cap, e.what());
        return -1;
    }
}

void smpl_model_set_lr_multiplier(SmplModelHandle* handle, double multiplier) {
    if (handle) {
        handle->optim.pbt_lr_mult = std::clamp(multiplier, 0.05, 10.0);
    }
}

int32_t smpl_model_extract_params(
    const SmplModelHandle* handle,
    const char* const* param_names,
    size_t num_names,
    float* out_buf,
    size_t out_len,
    char* err_buf,
    size_t err_cap
) {
    try {
        torch::NoGradGuard ng;
        size_t offset = 0;
        for (size_t i = 0; i < num_names; ++i) {
            auto it = handle->param_map.find(param_names[i]);
            if (it == handle->param_map.end()) {
                write_err(err_buf, err_cap, std::string("unknown parameter: ") + param_names[i]);
                return -2;
            }
            auto cpu_f = it->second.detach().to(torch::kCPU, torch::kFloat32).contiguous();
            size_t n = static_cast<size_t>(cpu_f.numel());
            if (offset + n > out_len) {
                write_err(err_buf, err_cap, "extract buffer too small");
                return -3;
            }
            std::memcpy(out_buf + offset, cpu_f.data_ptr<float>(), n * sizeof(float));
            offset += n;
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t smpl_model_apply_params(
    SmplModelHandle* handle,
    const char* const* param_names,
    size_t num_names,
    const float* in_buf,
    size_t in_len,
    char* err_buf,
    size_t err_cap
) {
    try {
        torch::NoGradGuard ng;
        size_t offset = 0;
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
        for (size_t i = 0; i < num_names; ++i) {
            auto it = handle->param_map.find(param_names[i]);
            if (it == handle->param_map.end()) {
                write_err(err_buf, err_cap, std::string("unknown parameter: ") + param_names[i]);
                return -2;
            }
            auto& target = it->second;
            size_t n = static_cast<size_t>(target.numel());
            if (offset + n > in_len) {
                write_err(err_buf, err_cap, "apply buffer too small");
                return -3;
            }
            auto src = torch::from_blob(const_cast<float*>(in_buf + offset), target.sizes(), opts);
            target.copy_(src.to(target.device(), target.dtype()));
            offset += n;
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return -1;
    }
}

} // extern "C"
