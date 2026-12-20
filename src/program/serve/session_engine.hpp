// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "swaggifier/model/adapter.hpp"

namespace swaggifier::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, swaggifier::core::ModelFile& file, const swaggifier::model::ModelAdapter& adapter,
                swaggifier::model::Started& started);

}  // namespace swaggifier::program::serve
