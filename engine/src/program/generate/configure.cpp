#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"
#include "run.hpp"
#include "session_model.hpp"

#include "hosohoso/log.hpp"
#include "hosohoso/model/adapter.hpp"
#include "hosohoso/models/builtin.hpp"
#include "hosohoso/program/gpu_select.hpp"
#include "hosohoso/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace hosohoso::program::generate {

namespace cli = hosohoso::program::cli;

int run(int argc, char **argv) {
  hosohoso::models::register_builtin_models();
  std::unique_ptr<hosohoso::program::CommonOptions> options;
  const hosohoso::model::ModelAdapter *adapter = nullptr;
  if (const auto code = cli::start(argc, argv, options, adapter))
    return *code;
  hosohoso::program::CommonOptions &common = *options;
  // ---- the GPUs: chosen before any CUDA call, which then sees only them, the
  // main card as device 0
  std::vector<hosohoso::program::GpuCard> chosen_cards;
  if (const auto code = cli::select_gpus(common, chosen_cards, adapter))
    return *code;
  // ---- where every loader reads from: the sections of the .hosohoso file
  if (const auto code = cli::prepare_model_process(common))
    return *code;
  if (adapter == nullptr) {
    hosohoso::log::error("hosohoso generate",
                         "--model FILE.hosohoso is required");
    return 2;
  }
  if (const std::optional<int> code = adapter->run(common, chosen_cards))
    return *code;
  return run_session_model(common, *adapter);
}

} // namespace hosohoso::program::generate
