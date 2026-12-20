#pragma once
#include "basalt/model/adapter.hpp"
#include <memory>

namespace basalt::models::nemotron_h_moe {

std::unique_ptr<model::ModelAdapter> make_adapter();

} // namespace basalt::models::nemotron_h_moe
