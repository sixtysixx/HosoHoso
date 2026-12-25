// Load the control-vector files selected by the CLI.
#pragma once

#include "hosohoso/models/qwen4exp/shared_names.hpp"
#include <string>

namespace hosohoso::core {
struct ModelGeometry;
}

namespace hosohoso::models::qwen4exp {
struct Options;
}

namespace hosohoso::models::qwen4exp::cli {

bool load_control_vectors(const Options &o,
                          const hosohoso::core::ModelGeometry &g,
                          std::string &summary, std::string &error);

} // namespace hosohoso::models::qwen4exp::cli
