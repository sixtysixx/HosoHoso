// include/basalt/models/nemochonk/adapter.hpp - the nemochonk adapter contract: factory for basalt::models::nemochonk.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::nemochonk {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::nemochonk
