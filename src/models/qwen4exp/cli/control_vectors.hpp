// Load the control-vector files selected by the CLI.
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

bool load_control_vectors(const Options& o, const swaggifier::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace swaggifier::models::qwen4exp::cli
