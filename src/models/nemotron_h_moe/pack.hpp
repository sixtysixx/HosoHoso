// src/models/nemotron_h_moe/pack.hpp - NemotronH .swaggifier pack definitions
#pragma once

#include "swaggifier/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace swaggifier::models::nemotron_h_moe {

struct Geometry {
    int n_layers = 52;
    int n_embd = 2688;
    int n_vocab = 131072;
    int n_head = 32;
    int key_length = 128;
    int value_length = 128;
    int n_expert = 128;
    int n_used = 6;
    int n_shared = 1;
    int moe_latent_size = 768;
    float expert_weights_scale = 2.5f;
    int idx_heads = 4;
    int idx_key_length = 128;
    int idx_top_k = 2048;
    int scv_kernel = 4;
    int ssm_groups = 24;
    int ssm_state_size = 128;
    int ssm_inner_size = 1536;
    int hc_count = 3;
    int64_t context_length = 1048576;
    std::vector<int> head_count_kv;  ///< per-layer kv head count: 0 for DeltaNet SSM, 1 for DSA attention
    std::vector<int> ffn_length;     ///< per-layer dense FFN length (0 for sparse MoE layers)
    std::vector<int> exp_ffn_length; ///< per-layer expert FFN length (4096 for sparse layers)

    bool is_dsa(int layer) const {
        return layer >= 0 && layer < (int) head_count_kv.size() && head_count_kv[layer] > 0;
    }
    bool is_moe(int layer) const {
        return layer >= 0 && layer < (int) exp_ffn_length.size() && exp_ffn_length[layer] > 0;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0;
    int d_type = 0;
    uint64_t offset = 0;
    uint64_t blob_bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace swaggifier::models::nemotron_h_moe
