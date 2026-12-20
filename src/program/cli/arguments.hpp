#pragma once

#include <optional>
#include <string>

namespace swaggifier::program { struct CommonOptions; }
namespace swaggifier::model { class ModelAdapter; }

namespace swaggifier::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter);

}  // namespace swaggifier::program::cli
