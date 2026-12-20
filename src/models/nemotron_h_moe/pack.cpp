// src/models/nemotron_h_moe/pack.cpp - NemotronH pack reader implementation
#include "models/nemotron_h_moe/pack.hpp"

#include "swaggifier/log.hpp"

namespace swaggifier::models::nemotron_h_moe {

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err)) return false;
    if (!p.file.load_meta(err)) return false;

    const core::Json& meta = p.file.meta();
    const core::Json* arch = meta.get("arch");
    if (!arch || arch->s != "nemotron_h_moe") {
        const core::Json* garch = meta.get("gguf_kv");
        const core::Json* a = garch ? garch->get("general.architecture") : nullptr;
        if (!a || a->s != "nemotron_h_moe") {
            err = path + ": expected general.architecture 'nemotron_h_moe'";
            return false;
        }
    }

    const core::Json* geo = meta.get("geometry");
    if (geo) {
        if (const core::Json* v = geo->get("block_count")) p.geo.n_layers = (int) v->i64();
        if (const core::Json* v = geo->get("embedding_length")) p.geo.n_embd = (int) v->i64();
        if (const core::Json* v = geo->get("expert_count")) p.geo.n_expert = (int) v->i64();
        if (const core::Json* v = geo->get("expert_used_count")) p.geo.n_used = (int) v->i64();
        if (const core::Json* v = geo->get("expert_shared_count")) p.geo.n_shared = (int) v->i64();
        if (const core::Json* v = geo->get("context_length")) p.geo.context_length = v->i64();
    }

    const core::Json* t = meta.get("tensors");
    if (t && t->is_object()) {
        for (const auto& item : t->members) {
            TensorRef tr;
            tr.name = item.first;
            if (const core::Json* v = item.second.get("offset")) tr.offset = v->u64();
            if (const core::Json* v = item.second.get("bytes")) tr.bytes = v->u64();
            p.tensors[tr.name] = tr;
        }
    }

    return true;
}

}  // namespace swaggifier::models::nemotron_h_moe
