# The models a build contains. Adding a model is one word in HOSOHOSO_BUILTIN_MODELS plus its own library under
# engine/src/models/<arch> (named model_<arch>, in the namespace hosohoso::models::<arch>, with make_adapter()), gated by
# `if(HOSOHOSO_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(HOSOHOSO_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next nemochonk nemotron_h_moe muse_glimmer)

# HOSOHOSO_MODELS is required, with no default: a configure that leaves it out stops and says how to set it. "all" follows
# HOSOHOSO_BUILTIN_MODELS, so a build folder picks up a model added later. The cache keeps the word, not the list: a list
# would stay in the folder and leave every newer model out. A folder that already holds a value keeps it.
set(HOSOHOSO_MODELS "" CACHE STRING
    "Models to build (required): all, or a semicolon list from: ${HOSOHOSO_BUILTIN_MODELS}")
string(REPLACE ";" ", " _hosohoso_valid "${HOSOHOSO_BUILTIN_MODELS}")
if(NOT HOSOHOSO_MODELS)
  message(FATAL_ERROR "HOSOHOSO_MODELS is not set: pass -DHOSOHOSO_MODELS=all to build every model, or a semicolon list "
                      "from: ${_hosohoso_valid} (quote the list, as in \"-DHOSOHOSO_MODELS=qwen4exp;deepseek41\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(HOSOHOSO_MODELS STREQUAL "all")
  set(HOSOHOSO_MODELS ${HOSOHOSO_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES HOSOHOSO_MODELS)
foreach(_m IN LISTS HOSOHOSO_MODELS)
  if(NOT _m IN_LIST HOSOHOSO_BUILTIN_MODELS)
    message(FATAL_ERROR "HOSOHOSO_MODELS names '${_m}', which is not a HosoHoso model. Valid: all, ${_hosohoso_valid}")
  endif()
endforeach()

foreach(_m IN LISTS HOSOHOSO_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST HOSOHOSO_MODELS)
    set(HOSOHOSO_MODEL_${_up} ON)
  else()
    set(HOSOHOSO_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "hosohoso: models ${HOSOHOSO_MODELS}")

# The registration list the composition root (engine/src/models/builtin.cpp) expands, one entry per built model.
set(_hosohoso_registrations "")
foreach(_m IN LISTS HOSOHOSO_MODELS)
  string(APPEND _hosohoso_registrations "HOSOHOSO_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_hosohoso_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _hosohoso_known "${HOSOHOSO_BUILTIN_MODELS}")
string(REPLACE ";" "," _hosohoso_built "${HOSOHOSO_MODELS}")
