// src/models/nemochonk/adapter.cpp - NemoChonk ModelAdapter implementation
#include "models/nemochonk/adapter.hpp"

#include "swaggifier/model/adapter.hpp"
#include "swaggifier/model/flags.hpp"
#include "swaggifier/program/grammar/tool_form.hpp"
#include "swaggifier/program/options.hpp"
#include "swaggifier/program/tekken_forms.hpp"
#include "models/nemochonk/meta.hpp"
#include "models/nemochonk/model.hpp"

#include <memory>

namespace swaggifier::models::nemochonk {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override {
        return std::make_unique<NemoModel>();
    }

    int max_slots() const override { return 1; }

    model::TokenizerSpec tokenizer_spec() const override {
        return {"tokenizer.ggml.tokens", "nemochonk"};
    }

    program::GpuModes gpu_modes() const override {
        return {1, 0, 0, false};
    }

    PreTokenizer pretokenizer() const override {
        return {"tekken-num3", program::tokenizer::pretok_tekken_num3, true};
    }

    model::TokenNames token_names() const override {
        return {{"</s>", "[/INST]"}, "[INST]", "[IMG]", "", "", ""};
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.call_close = "";
        f.fn_open = "";
        f.fn_mid = "[ARGS]";
        f.fn_close = "";
        f.param_open = "";
        f.param_mid_text = "";
        f.param_mid_value = "";
        f.param_close = "";
        f.text_end = "";
        f.calls_share_block = false;
        f.sorted_args = false;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";
        return f;
    }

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

}  // namespace swaggifier::models::nemochonk
