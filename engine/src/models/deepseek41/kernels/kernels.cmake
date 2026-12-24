# DeepSeek-V4.1 kernels: the library and its parity tests. Included from the top-level CMakeLists.txt.
add_library(deepseek41_kernels STATIC
  engine/src/models/deepseek41/kernels/engram.cu
  engine/src/models/deepseek41/kernels/attn_index.cu
  engine/src/models/deepseek41/kernels/engram_hash.cpp)
target_include_directories(deepseek41_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
target_link_libraries(deepseek41_kernels PUBLIC kernels ${_gpu_runtime_target})
set_target_properties(deepseek41_kernels PROPERTIES CUDA_ARCHITECTURES ${HOSOHOSO_CUDA_ARCH_A})

foreach(_t router_parity norm_parity hc_parity engram_parity attn_index_parity prefill_index_parity)
  if(BUILD_TESTING AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/models/deepseek41/kernels/${_t}.cpp)
    add_executable(ds41_${_t} engine/src/models/deepseek41/kernels/${_t}.cpp)
    target_include_directories(ds41_${_t} PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/engine/src)
    target_link_libraries(ds41_${_t} PRIVATE deepseek41_kernels kernels artifact ${_gpu_runtime_target})
    hosohoso_gpu_test(NAME ds41_${_t} COMMAND ds41_${_t})
  endif()
endforeach()
if(BUILD_TESTING)
  add_executable(ds41_engram_hash_test
    engine/src/models/deepseek41/kernels/engram_hash_test.cpp
    engine/src/models/deepseek41/kernels/engram_hash.cpp)
  target_include_directories(ds41_engram_hash_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
  target_link_libraries(ds41_engram_hash_test PRIVATE warnings)
  hosohoso_cpu_test(NAME ds41_engram_hash_test COMMAND ds41_engram_hash_test)
  add_executable(ds41_cache_rows_parity engine/src/models/deepseek41/kernels/cache_rows_parity.cu)
  target_include_directories(ds41_cache_rows_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
  target_link_libraries(ds41_cache_rows_parity PRIVATE ${_gpu_runtime_target})
  hosohoso_gpu_test(NAME ds41_cache_rows_parity COMMAND ds41_cache_rows_parity)
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/engine/src/models/deepseek41/kernels/attn.cmake)
