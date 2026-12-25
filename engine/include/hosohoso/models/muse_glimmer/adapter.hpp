// include/hosohoso/models/muse_glimmer/adapter.hpp - the muse_glimmer adapter
// contract: factory for hosohoso::models::muse_glimmer.
#pragma once

#include "hosohoso/model/adapter.hpp"

#include <memory>

namespace hosohoso::models::muse_glimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();

} // namespace hosohoso::models::muse_glimmer
