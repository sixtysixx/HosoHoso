// include/swaggifier/models/qwen4exp/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once

namespace swaggifier::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace swaggifier::program

namespace swaggifier::models::qwen4exp {
using namespace swaggifier::program;
namespace cli { using namespace swaggifier::program::cli; }
namespace serve { using namespace swaggifier::program::serve; }
namespace tokenizer { using namespace swaggifier::program::tokenizer; }
}  // namespace swaggifier::models::qwen4exp
