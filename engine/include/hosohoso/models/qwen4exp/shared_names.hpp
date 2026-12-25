// include/hosohoso/models/qwen4exp/shared_names.hpp - this model's namespaces
// see the shared server's and tools' names.
#pragma once

namespace hosohoso::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
} // namespace hosohoso::program

namespace hosohoso::models::qwen4exp {
using namespace hosohoso::program;
namespace cli {
using namespace hosohoso::program::cli;
}
namespace serve {
using namespace hosohoso::program::serve;
}
namespace tokenizer {
using namespace hosohoso::program::tokenizer;
}
} // namespace hosohoso::models::qwen4exp
