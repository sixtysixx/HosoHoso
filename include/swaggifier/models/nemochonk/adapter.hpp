// include/swaggifier/models/nemochonk/adapter.hpp - the nemochonk adapter contract: factory for swaggifier::models::nemochonk.
#pragma once

#include "swaggifier/model/adapter.hpp"

#include <memory>

namespace swaggifier::models::nemochonk {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace swaggifier::models::nemochonk
