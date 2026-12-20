#pragma once

#include <optional>
#include <vector>
#include "swaggifier/program/gpu_select.hpp"

namespace swaggifier::model { class ModelAdapter; }
namespace swaggifier::program { struct CommonOptions; }

namespace swaggifier::program::cli {

// An exit code for --gpu-plan or a failed choice; otherwise the chosen cards are applied (the CUDA view narrowed to them),
// o.gpus set (each card's free memory, the mode and the shares) and the start line before the load printed.  `adapter`
// (null before a model is known): the modes and card counts its model runs, refused here before any load.
std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, const model::ModelAdapter* adapter);

}  // namespace swaggifier::program::cli
