#pragma once

#include <optional>
#include <string>

namespace hosohoso::program {
struct CommonOptions;
}
namespace hosohoso::model {
class ModelAdapter;
}

namespace hosohoso::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char **argv, CommonOptions &o,
                                 const model::ModelAdapter *adapter);

} // namespace hosohoso::program::cli
