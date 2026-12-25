// include/hosohoso/models/nemochonk/adapter.hpp - the nemochonk adapter
// contract: factory for hosohoso::models::nemochonk.
#pragma once

#include "hosohoso/model/adapter.hpp"

#include <memory>

namespace hosohoso::models::nemochonk {

std::unique_ptr<model::ModelAdapter> make_adapter();

} // namespace hosohoso::models::nemochonk
