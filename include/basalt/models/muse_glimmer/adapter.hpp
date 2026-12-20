// include/basalt/models/muse_glimmer/adapter.hpp - the muse_glimmer adapter contract: factory for basalt::models::muse_glimmer.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::muse_glimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::muse_glimmer
