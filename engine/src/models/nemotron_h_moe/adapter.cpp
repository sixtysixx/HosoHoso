// src/models/nemotron_h_moe/adapter.cpp - NemotronH ModelAdapter implementation
#include "models/nemotron_h_moe/adapter.hpp"

#include "hosohoso/log.hpp"
#include "hosohoso/model/adapter.hpp"
#include "hosohoso/model/flags.hpp"
#include "hosohoso/program/grammar/tool_form.hpp"
#include "hosohoso/program/options.hpp"
#include "hosohoso/program/qwen_forms.hpp"
#include "hosohoso/program/tekken_forms.hpp"
#include "models/nemotron_h_moe/meta.hpp"
#include "models/nemotron_h_moe/model.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>

namespace hosohoso::models::nemotron_h_moe {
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
    return std::make_unique<NemotronModel>();
  }

  int max_slots() const override { return 1; }

  model::TokenizerSpec tokenizer_spec() const override {
    return {"tokenizer.ggml.tokens", "nemotron"};
  }

  program::GpuModes gpu_modes() const override { return {1, 0, 0, false}; }

  PreTokenizer pretokenizer() const override {
    return {"tekken", program::tokenizer::pretok_tekken, true};
  }

  model::TokenNames token_names() const override {
    return program::qwen_token_names();
  }

  program::grammar::ToolForm tool_form() const override {
    return program::qwen_tool_form();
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
      hosohoso::log::error("hosohoso nemotron_h_moe",
                           "--spec %d: 0 (off) to %d", o.spec,
                           program::CommonOptions::kLookupSpecWindow);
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

} // namespace hosohoso::models::nemotron_h_moe
