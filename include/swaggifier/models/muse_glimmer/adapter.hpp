// include/swaggifier/models/muse_glimmer/adapter.hpp - the muse_glimmer adapter contract: factory for swaggifier::models::muse_glimmer.
#pragma once

#include "swaggifier/model/adapter.hpp"

#include <memory>

namespace swaggifier::models::muse_glimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace swaggifier::models::muse_glimmer
