// include/swaggifier/models/nemotron_h_moe/adapter.hpp - the nemotron_h_moe adapter contract: factory for swaggifier::models::nemotron_h_moe.
#pragma once

#include "swaggifier/model/adapter.hpp"

#include <memory>

namespace swaggifier::models::nemotron_h_moe {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace swaggifier::models::nemotron_h_moe
