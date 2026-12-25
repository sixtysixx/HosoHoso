// src/models/muse_glimmer/adapter.cpp - MuseGlimmer ModelAdapter implementation
#include "models/muse_glimmer/adapter.hpp"

#include "hosohoso/log.hpp"
#include "hosohoso/model/adapter.hpp"
#include "hosohoso/model/flags.hpp"
#include "hosohoso/program/grammar/tool_form.hpp"
#include "hosohoso/program/options.hpp"
#include "models/muse_glimmer/meta.hpp"
#include "models/muse_glimmer/model.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>

namespace hosohoso::models::muse_glimmer {
namespace {

class Adapter final : public model::ModelAdapter {
public:
  const char *arch() const override { return kArch; }

  std::string validate(const GgufFile &g) const override {
    return validate_meta(g);
  }

  model::ModelDesc describe(const GgufFile &g) const override {
    return describe_meta(g);
  }

  std::unique_ptr<model::LoadedModel> make_model() const override {
    return std::make_unique<MuseModel>();
  }

  int max_slots() const override { return 1; }

  model::TokenizerSpec tokenizer_spec() const override {
    return {"tokenizer.ggml.tokens", "muse"};
  }

  program::GpuModes gpu_modes() const override { return {1, 0, 0, false}; }

  PreTokenizer pretokenizer() const override {
    return {"muse", pretok_muse, true};
  }

  model::TokenNames token_names() const override {
    return {{"<|eot|>", "<|end_of_text|>"},
            "<|start|>",
            "<|patch|>",
            "<|video|>",
            "assistant",
            "system"};
  }

  program::grammar::ToolForm tool_form() const override {
    program::grammar::ToolForm f;
    f.call_open = "<atem:function_calls>\n";
    f.call_close = "\n</atem:function_calls>";
    f.fn_open = "<atem:invoke name=\"";
    f.fn_mid = "\">\n";
    f.fn_close = "</atem:invoke>";
    f.param_open = "<atem:parameter name=\"";
    f.param_mid_text = f.param_mid_value = "\">";
    f.param_close = "</atem:parameter>\n";
    f.text_end = "</atem:parameter>";
    f.calls_share_block = true;
    f.trigger = "<atem:function_calls>";
    return f;
  }

  program::grammar::ReplyForm reply_form() const override {
    program::grammar::ReplyForm f;
    f.header = "<|start|>assistant";
    f.think_open = "<|start|>assistant to=self<|message|>";
    f.think_close = "<|eom|>";
    f.answer_open = "<|start|>assistant to=user<|message|>";
    return f;
  }

  bool parse_flag(const std::string &a, model::FlagArgs &args,
                  program::CommonOptions &o, int &) const override {
    if (a == "--spec") {
      o.spec = std::atoi(args.next("--spec"));
      o.spec_given = true;
      return true;
    }
    if (a == "--suffix-draft") {
      o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
      return true;
    }
    if (a == "--kv") {
      o.kv = args.next("--kv");
      return true;
    }
    if (a == "--n-gpu-layers") {
      (void)args.next("--n-gpu-layers");
      return true;
    }
    return false;
  }

  std::optional<int> finish_flags(program::CommonOptions &o) const override {
    if (!o.spec_given)
      o.spec =
          o.suffix_draft > 0 ? program::CommonOptions::kLookupSpecWindow : 0;
    if (o.spec < 0 || o.spec > program::CommonOptions::kLookupSpecWindow) {
      hosohoso::log::error("hosohoso muse_glimmer", "--spec %d: 0 (off) to %d",
                           o.spec, program::CommonOptions::kLookupSpecWindow);
      return 2;
    }
    if (o.spec >= 2 && o.suffix_draft <= 0 && o.spec_oracle.empty())
      o.spec = 0;
    return std::nullopt;
  }
};

} // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
  return std::make_unique<Adapter>();
}

} // namespace hosohoso::models::muse_glimmer
