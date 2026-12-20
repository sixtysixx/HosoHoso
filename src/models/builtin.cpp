#include "swaggifier/models/builtin.hpp"

#include "swaggifier/model/adapter.hpp"

#include <memory>

// One SWAGGIFIER_BUILT_MODEL(<arch>) line per model in SWAGGIFIER_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is swaggifier::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace swaggifier::models {
#define SWAGGIFIER_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef SWAGGIFIER_BUILT_MODEL

void register_builtin_models() {
    register_model_table();
#define SWAGGIFIER_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef SWAGGIFIER_BUILT_MODEL
}

}  // namespace swaggifier::models
