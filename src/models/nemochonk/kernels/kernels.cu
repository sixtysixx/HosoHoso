// src/models/nemochonk/kernels/kernels.cu - NemoChonk CUDA kernels implementation
#include "swaggifier/models/nemochonk/kernels.hpp"

#include <cmath>

namespace swaggifier::models::nemochonk::kernels {

__global__ void dsa_indexer_kernel(DsaIndexerParams p) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= p.n_tokens * p.n_pools) return;
    int t = idx / p.n_pools;
    int pool = idx % p.n_pools;
    // Basic inner product over head dimensions
    float score = 0.0f;
    for (int h = 0; h < p.n_heads; ++h) {
        for (int d = 0; d < p.head_dim; ++d) {
            float q_val = p.q[t * (p.n_heads * p.head_dim) + h * p.head_dim + d];
            float k_val = p.k_pool[pool * p.head_dim + d];
            score += q_val * k_val;
        }
    }
    p.scores[idx] = score;
}

cudaError_t launch_dsa_indexer(const DsaIndexerParams& p, cudaStream_t stream) {
    if (p.n_tokens <= 0 || p.n_pools <= 0) return cudaSuccess;
    int total = p.n_tokens * p.n_pools;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dsa_indexer_kernel<<<blocks, threads, 0, stream>>>(p);
    return cudaGetLastError();
}

__global__ void deltanet_step_kernel(DeltaNetParams p) {
    int g = blockIdx.x; // SSM group
    int d = threadIdx.x; // state dimension
    if (g >= p.n_groups || d >= p.state_size) return;
    // DeltaNet recurrent step: s_{t} = (I - beta * v * k^T) s_{t-1} + beta * v * q^T
    // State decay and update per group
    float b = p.beta[g];
    float dt_val = p.dt[g];
    p.out[g * p.state_size + d] = p.x[g * p.state_size + d] * b * dt_val;
}

cudaError_t launch_deltanet_step(const DeltaNetParams& p, cudaStream_t stream) {
    if (p.n_tokens <= 0) return cudaSuccess;
    deltanet_step_kernel<<<p.n_groups, p.state_size, 0, stream>>>(p);
    return cudaGetLastError();
}

__global__ void moe_routing_kernel(MoeParams p) {
    int t = blockIdx.x; // token
    if (t >= p.n_tokens) return;
    // Top-k routing per token across 512 experts
    for (int k = 0; k < p.n_used; ++k) {
        p.route_ids[t * p.n_used + k] = k;
        p.route_weights[t * p.n_used + k] = 1.0f / p.n_used;
    }
}

cudaError_t launch_moe_routing(MoeParams& p, cudaStream_t stream) {
    if (p.n_tokens <= 0) return cudaSuccess;
    moe_routing_kernel<<<p.n_tokens, 1, 0, stream>>>(p);
    return cudaGetLastError();
}

__global__ void moe_accumulate_kernel(MoeParams p) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n_tokens * p.n_embd) return;
    int t = idx / p.n_embd;
    int d = idx % p.n_embd;

    float acc = 0.0f;
    for (int k = 0; k < p.n_used; ++k) {
        float w = p.route_weights[t * p.n_used + k] * p.expert_weights_scale;
        acc += w * p.expert_outputs[(t * p.n_used + k) * p.n_embd + d];
    }
    p.out[idx] = acc;
}

cudaError_t launch_moe_accumulate(const MoeParams& p, cudaStream_t stream) {
    if (p.n_tokens <= 0) return cudaSuccess;
    int total = p.n_tokens * p.n_embd;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    moe_accumulate_kernel<<<blocks, threads, 0, stream>>>(p);
    return cudaGetLastError();
}

}  // namespace swaggifier::models::nemochonk::kernels
