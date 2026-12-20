#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "swaggifier/log.hpp"
#include "swaggifier/model/adapter.hpp"
#include "swaggifier/models/builtin.hpp"
#include "swaggifier/program/gpu_select.hpp"
#include "swaggifier/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace swaggifier::program::generate {

namespace cli = swaggifier::program::cli;

int run(int argc, char** argv) {
    swaggifier::models::register_builtin_models();
    std::unique_ptr<swaggifier::program::CommonOptions> options;
    const swaggifier::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    swaggifier::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<swaggifier::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .swaggifier file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        swaggifier::log::error("swaggifier generate", "--model FILE.swaggifier is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
