// src/models/nemotron_h_moe/meta.hpp - metadata reader and validator for NemotronH
#pragma once

#include "swaggifier/artifact/gguf_reader.hpp"
#include "swaggifier/model/adapter.hpp"

#include <cstdint>
#include <string>

namespace swaggifier::models::nemotron_h_moe {

inline constexpr const char* kArch = "nemotron_h_moe";
inline constexpr int64_t kDefaultContext = 1048576;
inline constexpr int64_t kDefaultLayers = 52;
inline constexpr int64_t kDefaultWidth = 2688;
inline constexpr int64_t kDefaultExperts = 128;
inline constexpr int64_t kDefaultExpertsUsed = 6;
inline constexpr int64_t kDefaultExpertsShared = 1;

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) {
        return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    }
    const uint64_t layers = key_u(g, "block_count");
    if (layers != kDefaultLayers) {
        return "expected 52 layers, got " + std::to_string(layers);
    }
    const uint64_t width = key_u(g, "embedding_length");
    if (width != kDefaultWidth) {
        return "expected embedding width 2688, got " + std::to_string(width);
    }
    const uint64_t experts = key_u(g, "expert_count");
    if (experts != kDefaultExperts) {
        return "expected 128 experts, got " + std::to_string(experts);
    }
    return "";
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_expert_shared = (int64_t) key_u(g, "expert_shared_count");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) {
        d.n_vocab = (int64_t) t->count;
    } else {
        d.n_vocab = 131072;
    }
    return d;
}

}  // namespace swaggifier::models::nemotron_h_moe
