// Load the opt-in Looped-Qwen4-35B-A3B sidecar adapter.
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

bool load_loop_adapter(const Options &o, const hosohoso::core::ModelGeometry &g,
                       std::string &error);

} // namespace hosohoso::models::qwen4exp::cli
