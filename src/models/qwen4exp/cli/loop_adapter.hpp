// Load the opt-in Looped-Qwen4-35B-A3B sidecar adapter.
#pragma once

#include "swaggifier/models/qwen4exp/shared_names.hpp"
#include <string>

namespace swaggifier::core {
struct ModelGeometry;
}

namespace swaggifier::models::qwen4exp {
struct Options;
}

namespace swaggifier::models::qwen4exp::cli {

bool load_loop_adapter(const Options& o, const swaggifier::core::ModelGeometry& g, std::string& error);

}  // namespace swaggifier::models::qwen4exp::cli
