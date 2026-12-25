// src/program/serve/session_engine.hpp - serving a model that offers only a
// ModelSession.
#pragma once

#include "hosohoso/model/adapter.hpp"
#include "request.hpp"

namespace hosohoso::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions &o, hosohoso::core::ModelFile &file,
                const hosohoso::model::ModelAdapter &adapter,
                hosohoso::model::Started &started);

} // namespace hosohoso::program::serve
