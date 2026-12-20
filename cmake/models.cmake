# The models a build contains. Adding a model is one word in SWAGGIFIER_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace swaggifier::models::<arch>, with make_adapter()), gated by
# `if(SWAGGIFIER_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(SWAGGIFIER_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next nemochonk nemotron_h_moe muse_glimmer)

# SWAGGIFIER_MODELS is required, with no default: a configure that leaves it out stops and says how to set it. "all" follows
# SWAGGIFIER_BUILTIN_MODELS, so a build folder picks up a model added later. The cache keeps the word, not the list: a list
# would stay in the folder and leave every newer model out. A folder that already holds a value keeps it.
set(SWAGGIFIER_MODELS "" CACHE STRING
    "Models to build (required): all, or a semicolon list from: ${SWAGGIFIER_BUILTIN_MODELS}")
string(REPLACE ";" ", " _swaggifier_valid "${SWAGGIFIER_BUILTIN_MODELS}")
if(NOT SWAGGIFIER_MODELS)
  message(FATAL_ERROR "SWAGGIFIER_MODELS is not set: pass -DSWAGGIFIER_MODELS=all to build every model, or a semicolon list "
                      "from: ${_swaggifier_valid} (quote the list, as in \"-DSWAGGIFIER_MODELS=qwen4exp;deepseek41\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(SWAGGIFIER_MODELS STREQUAL "all")
  set(SWAGGIFIER_MODELS ${SWAGGIFIER_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES SWAGGIFIER_MODELS)
foreach(_m IN LISTS SWAGGIFIER_MODELS)
  if(NOT _m IN_LIST SWAGGIFIER_BUILTIN_MODELS)
    message(FATAL_ERROR "SWAGGIFIER_MODELS names '${_m}', which is not a Swaggifier model. Valid: all, ${_swaggifier_valid}")
  endif()
endforeach()

foreach(_m IN LISTS SWAGGIFIER_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST SWAGGIFIER_MODELS)
    set(SWAGGIFIER_MODEL_${_up} ON)
  else()
    set(SWAGGIFIER_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "swaggifier: models ${SWAGGIFIER_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_swaggifier_registrations "")
foreach(_m IN LISTS SWAGGIFIER_MODELS)
  string(APPEND _swaggifier_registrations "SWAGGIFIER_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_swaggifier_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _swaggifier_known "${SWAGGIFIER_BUILTIN_MODELS}")
string(REPLACE ";" "," _swaggifier_built "${SWAGGIFIER_MODELS}")
