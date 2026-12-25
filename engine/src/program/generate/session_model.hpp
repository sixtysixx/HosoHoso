#pragma once

#include "hosohoso/model/adapter.hpp"
#include "hosohoso/program/options.hpp"

namespace hosohoso::program::generate {

/// A model served through its sessions, to its exit code.
int run_session_model(hosohoso::program::CommonOptions &o,
                      const hosohoso::model::ModelAdapter &adapter);

} // namespace hosohoso::program::generate
