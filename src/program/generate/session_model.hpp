#pragma once

#include "swaggifier/model/adapter.hpp"
#include "swaggifier/program/options.hpp"

namespace swaggifier::program::generate {

/// A model served through its sessions, to its exit code.
int run_session_model(swaggifier::program::CommonOptions& o, const swaggifier::model::ModelAdapter& adapter);

}  // namespace swaggifier::program::generate
