// include/hosohoso/models/nemotron_h_moe/adapter.hpp - the nemotron_h_moe
// adapter contract: factory for hosohoso::models::nemotron_h_moe.
#pragma once

#include "hosohoso/model/adapter.hpp"

#include <memory>

namespace hosohoso::models::nemotron_h_moe {

std::unique_ptr<model::ModelAdapter> make_adapter();

} // namespace hosohoso::models::nemotron_h_moe
