#pragma once
#include "swaggifier/model/adapter.hpp"
#include <memory>

namespace swaggifier::models::nemotron_h_moe {

std::unique_ptr<model::ModelAdapter> make_adapter();

} // namespace swaggifier::models::nemotron_h_moe
