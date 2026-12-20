// src/models/nemotron_h_moe/adapter.cpp - NemotronH ModelAdapter implementation
#include "models/nemotron_h_moe/adapter.hpp"

#include "swaggifier/model/adapter.hpp"
#include "swaggifier/model/flags.hpp"
#include "swaggifier/program/grammar/tool_form.hpp"
#include "swaggifier/program/options.hpp"
#include "swaggifier/program/qwen_forms.hpp"
#include "swaggifier/program/tekken_forms.hpp"
#include "models/nemotron_h_moe/meta.hpp"
#include "models/nemotron_h_moe/model.hpp"

#include <memory>

namespace swaggifier::models::nemotron_h_moe {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override {
        return std::make_unique<NemotronModel>();
    }

    int max_slots() const override { return 1; }

    model::TokenizerSpec tokenizer_spec() const override {
        return {"tokenizer.ggml.tokens", "nemotron"};
    }

    program::GpuModes gpu_modes() const override {
        return {1, 0, 0, false};
    }

    PreTokenizer pretokenizer() const override {
        return {"tekken", program::tokenizer::pretok_tekken, true};
    }

    model::TokenNames token_names() const override { return program::qwen_token_names(); }

    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        if (a == "--n-gpu-layers") {
            (void) args.next("--n-gpu-layers");
            return true;
        }
        return false;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    return std::make_unique<Adapter>();
}

}  // namespace swaggifier::models::nemotron_h_moe
