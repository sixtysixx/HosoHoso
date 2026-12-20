// include/swaggifier/models/nemochonk/kernels.hpp - CUDA kernel declarations for NemoChonk
// (DSA sparse attention, Gated DeltaNet linear attention / SSM, and MoE routing / expert sum).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace swaggifier::models::nemochonk::kernels {

/// DSA indexer query/key score and top-k selection
struct DsaIndexerParams {
    const float* q = nullptr;           ///< [n_tokens, n_heads * head_dim]
    const float* k_pool = nullptr;      ///< [n_pools, head_dim]
    int32_t* selected_pools = nullptr;  ///< [n_tokens, top_k]
    float* scores = nullptr;            ///< [n_tokens, n_pools]
    int n_tokens = 0;
    int n_pools = 0;
    int n_heads = 4;
    int head_dim = 128;
    int top_k = 2048;
};

cudaError_t launch_dsa_indexer(const DsaIndexerParams& p, cudaStream_t stream);

/// Gated DeltaNet linear attention SSM step
struct DeltaNetParams {
    const float* x = nullptr;       ///< input [n_tokens, inner_size]
    const float* beta = nullptr;    ///< gating beta [n_tokens, n_groups]
    const float* dt = nullptr;      ///< time step [n_tokens, n_groups]
    float* state = nullptr;         ///< recurrent state [n_groups, state_size, state_size]
    float* out = nullptr;           ///< output [n_tokens, inner_size]
    int n_tokens = 0;
    int n_groups = 24;
    int state_size = 128;
    int inner_size = 1536;
};

cudaError_t launch_deltanet_step(const DeltaNetParams& p, cudaStream_t stream);

/// MoE router and weighted expert accumulation
struct MoeParams {
    const float* hidden = nullptr;      ///< [n_tokens, n_embd]
    const float* gate_w = nullptr;      ///< [n_expert, n_embd]
    int32_t* route_ids = nullptr;       ///< [n_tokens, n_used]
    float* route_weights = nullptr;     ///< [n_tokens, n_used]
    const float* expert_outputs = nullptr; ///< [n_tokens, n_used, n_embd]
    float* out = nullptr;               ///< [n_tokens, n_embd]
    int n_tokens = 0;
    int n_embd = 3072;
    int n_expert = 512;
    int n_used = 10;
    float expert_weights_scale = 3.16f;
};

cudaError_t launch_moe_routing(MoeParams& p, cudaStream_t stream);
cudaError_t launch_moe_accumulate(const MoeParams& p, cudaStream_t stream);

}  // namespace swaggifier::models::nemochonk::kernels
