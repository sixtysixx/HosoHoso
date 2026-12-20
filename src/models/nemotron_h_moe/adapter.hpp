#pragma once
#include "hosohoso/model/adapter.hpp"
#include <memory>

namespace hosohoso::models::nemotron_h_moe {

std::unique_ptr<model::ModelAdapter> make_adapter();

} // namespace hosohoso::models::nemotron_h_moe
