#include "hosohoso/models/builtin.hpp"

#include "hosohoso/model/adapter.hpp"

#include <memory>

// One HOSOHOSO_BUILT_MODEL(<arch>) line per model in HOSOHOSO_MODELS, written
// by cmake/models.cmake. Each model's adapter factory is
// hosohoso::models::<arch>::make_adapter(), declared here so the model's
// headers stay out of this file.
namespace hosohoso::models {
#define HOSOHOSO_BUILT_MODEL(arch)                                             \
  namespace arch {                                                             \
  std::unique_ptr<model::ModelAdapter> make_adapter();                         \
  }
#include "builtin_models.inc"
#undef HOSOHOSO_BUILT_MODEL

void register_builtin_models() {
  register_model_table();
#define HOSOHOSO_BUILT_MODEL(arch)                                             \
  if (model::find_adapter(#arch) == nullptr)                                   \
    model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef HOSOHOSO_BUILT_MODEL
}

} // namespace hosohoso::models
