# QFN (Qwen3.8-Flash-Next) targets. Per-file flags (--use_fast_math) are set in CMakeLists.txt by source path.

# The model's CUDA kernels: GDN, gated residual, QSA, heads, router, shared expert, verify, KV, control vectors.
add_library(model_qwen4exp_kernels STATIC
  engine/src/models/qwen4exp/kernels/ngram.cpp
  engine/src/models/qwen4exp/kernels/dec_moe.cu
  engine/src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu
  engine/src/models/qwen4exp/kernels/dec_moe_peer_q0_m1.cu
  engine/src/models/qwen4exp/kernels/dec_moe_peer_q1_m0.cu
  engine/src/models/qwen4exp/kernels/dec_moe_peer_q1_m1.cu
  engine/src/models/qwen4exp/kernels/dec_moe_vram.cu
  engine/src/models/qwen4exp/kernels/pk_moe.cu
  engine/src/models/qwen4exp/kernels/s_gemv.cu
  engine/src/models/qwen4exp/kernels/router_top10.cu
  engine/src/models/qwen4exp/kernels/rope.cu
  engine/src/models/qwen4exp/kernels/s2_gemv_q8.cu
  engine/src/models/qwen4exp/kernels/s2_expert_grouped.cu
  engine/src/models/qwen4exp/kernels/shared_expert.cu
  engine/src/models/qwen4exp/kernels/gr.cu
  engine/src/models/qwen4exp/kernels/gdn.cu
  engine/src/models/qwen4exp/kernels/qsa.cu
  engine/src/models/qwen4exp/kernels/native_gr_norm.cu
  engine/src/models/qwen4exp/kernels/native_moe.cu
  engine/src/models/qwen4exp/kernels/native_gdn.cu
  engine/src/models/qwen4exp/kernels/native_gr_postops.cu
  engine/src/models/qwen4exp/kernels/native_router.cu
  engine/src/models/qwen4exp/kernels/native_gdn_preprocess.cu
  engine/src/models/qwen4exp/kernels/native_qsa.cu
  engine/src/models/qwen4exp/kernels/native_rope.cu
  engine/src/models/qwen4exp/kernels/native_ple_postops.cu
  engine/src/models/qwen4exp/kernels/native_qsa_indexer.cu
  engine/src/models/qwen4exp/kernels/ple.cu
  engine/src/models/qwen4exp/kernels/ple_dev.cu
  engine/src/models/qwen4exp/kernels/kv_q8.cu
  engine/src/models/qwen4exp/kernels/kv_k8v5.cu
  engine/src/models/qwen4exp/kernels/kv_stream.cu
  engine/src/models/qwen4exp/kernels/kv_q4.cu
  engine/src/models/qwen4exp/kernels/fused_gr.cu
  engine/src/models/qwen4exp/kernels/cvec.cu
  engine/src/models/qwen4exp/kernels/qsa_decode_attn.cu
  engine/src/models/qwen4exp/kernels/qsa_dec_attn.cu
  engine/src/models/qwen4exp/kernels/qsa_dec_fused.cu
  engine/src/models/qwen4exp/kernels/q5k_head.cu
  engine/src/models/qwen4exp/kernels/q6k_head.cu
  engine/src/models/qwen4exp/kernels/q80_proxy.cu
  engine/src/models/qwen4exp/kernels/q80_vhead.cu
  engine/src/models/qwen4exp/kernels/qsa_prompt_union.cu
    engine/src/models/qwen4exp/kernels/qsa_topk_part.cu
  engine/src/models/qwen4exp/kernels/fused_gdn.cu
  engine/src/models/qwen4exp/kernels/qsa_select.cu
  engine/src/models/qwen4exp/kernels/qsa_select_wide.cu
  engine/src/models/qwen4exp/kernels/verify_kernels.cu
  engine/src/models/qwen4exp/kernels/dense_tc.cu
  engine/src/models/qwen4exp/kernels/dense_w8a8.cu
  engine/src/models/qwen4exp/kernels/dense_sk.cu
  engine/src/models/qwen4exp/kernels/dense_sk_q8.cu
  engine/src/models/qwen4exp/kernels/mid_chain.cu
  engine/src/models/qwen4exp/kernels/mid_chain_a3b.cu
  engine/src/models/qwen4exp/kernels/qsa_mid.cu
  engine/src/models/qwen4exp/kernels/hc_fused.cu
  engine/src/models/qwen4exp/kernels/hc_fused_a3b.cu
  engine/src/models/qwen4exp/kernels/hc8_gr.cu
  engine/src/models/qwen4exp/kernels/dmtp_ops.cu
  engine/src/models/qwen4exp/kernels/loop_ops.cu
)
# the v3 prompt attention builds in its own small static library for the arch-specific target, so its NVFP4 codes
# convert with cvt.rn.f16x2.e2m1x2 (the pattern of the kernels_tile arch-specific target); model_qwen4exp_kernels
# links it PUBLIC, so qsa_prompt_attn_parity and the engine still find it. It links kernels and kernels_cpu;
# engine/src is added to its includes for the shared fp4_cvt.cuh.
add_library(model_qwen4exp_prompt_attn STATIC engine/src/models/qwen4exp/kernels/qsa_prompt_attn.cu)
set_target_properties(model_qwen4exp_prompt_attn PROPERTIES CUDA_ARCHITECTURES ${HOSOHOSO_CUDA_ARCH_A})
target_include_directories(model_qwen4exp_prompt_attn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/src)
target_link_libraries(model_qwen4exp_prompt_attn PUBLIC kernels kernels_cpu)
# the 2048-wide hyper-connection read as NInfer's FP8 mix chain (FP8 block-scaled mma: the a-variant)
add_library(model_qwen4exp_hc_fp8_mix STATIC engine/src/models/qwen4exp/kernels/hc_fp8_mix.cu)
set_target_properties(model_qwen4exp_hc_fp8_mix PROPERTIES CUDA_ARCHITECTURES ${HOSOHOSO_CUDA_ARCH_A})
target_include_directories(model_qwen4exp_hc_fp8_mix PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
target_link_libraries(model_qwen4exp_hc_fp8_mix PUBLIC fp8_tma $<LINK_ONLY:kernels>)   # native_quantize_q8_1 (not its compile flags)
target_link_libraries(model_qwen4exp_kernels PUBLIC kernels kernels_cpu model_qwen4exp_hc_fp8_mix prefill_i8
                      model_qwen4exp_prompt_attn)

# The composed layer: layer and session, the verify windows, the MTP drafter, the conversation state.
add_library(model_qwen4exp_engine STATIC engine/src/models/qwen4exp/decode/layer.cpp engine/src/models/qwen4exp/decode/expert_dispatch.cpp
  engine/src/models/qwen4exp/decode/session.cpp
  engine/src/models/qwen4exp/decode/kv_arena.cpp
  engine/src/models/qwen4exp/decode/layout.cpp
  engine/src/models/qwen4exp/decode/native_head.cpp
  engine/src/models/qwen4exp/decode/native_dense.cpp
  engine/src/models/qwen4exp/decode/verify/batch_capture.cpp
  engine/src/models/qwen4exp/decode/verify/batch_execution.cpp
  engine/src/models/qwen4exp/decode/verify/batch_sessions.cpp
  engine/src/models/qwen4exp/decode/verify/capture.cpp
  engine/src/models/qwen4exp/decode/verify/commit.cpp
  engine/src/models/qwen4exp/decode/verify/cpu_warm.cpp
  engine/src/models/qwen4exp/decode/verify/diagnostics.cpp
  engine/src/models/qwen4exp/decode/verify/execution.cpp
  engine/src/models/qwen4exp/decode/verify/expert_execution.cpp
  engine/src/models/qwen4exp/decode/verify/expert_plan.cpp
  engine/src/models/qwen4exp/decode/verify/expert_resources.cpp
  engine/src/models/qwen4exp/decode/verify/gdn_split.cpp
  engine/src/models/qwen4exp/decode/verify/hc8.cpp
  engine/src/models/qwen4exp/decode/verify/head_split.cpp
  engine/src/models/qwen4exp/decode/verify/lifecycle.cpp
  engine/src/models/qwen4exp/decode/verify/pipeline.cpp
  engine/src/models/qwen4exp/decode/verify/profile.cpp
  engine/src/models/qwen4exp/decode/verify/projection.cpp
  engine/src/models/qwen4exp/decode/verify/record.cpp
  engine/src/models/qwen4exp/decode/verify/record_gdn.cpp
  engine/src/models/qwen4exp/decode/verify/record_head.cpp
  engine/src/models/qwen4exp/decode/verify/record_inputs.cpp
  engine/src/models/qwen4exp/decode/verify/record_layer.cpp
  engine/src/models/qwen4exp/decode/verify/record_moe.cpp
  engine/src/models/qwen4exp/decode/verify/record_qsa.cpp
  engine/src/models/qwen4exp/decode/verify/sampling.cpp
  engine/src/models/qwen4exp/decode/mtp/helpers.cpp
  engine/src/models/qwen4exp/decode/mtp/lifecycle.cpp
  engine/src/models/qwen4exp/decode/mtp/tensors.cpp
  engine/src/models/qwen4exp/decode/mtp/load.cpp
  engine/src/models/qwen4exp/decode/mtp/head.cpp
  engine/src/models/qwen4exp/decode/mtp/forward.cpp
  engine/src/models/qwen4exp/decode/mtp/graphs.cpp
  engine/src/models/qwen4exp/decode/mtp/branches.cpp
  engine/src/models/qwen4exp/decode/mtp/conditional.cpp
  engine/src/models/qwen4exp/decode/mtp/prefill.cpp
  engine/src/models/qwen4exp/decode/dflash2.cpp
  engine/src/models/qwen4exp/decode/dmtp.cpp
  engine/src/models/qwen4exp/decode/mtp/context.cpp
  engine/src/models/qwen4exp/decode/mtp/draft.cpp
  engine/src/models/qwen4exp/decode/mtp/stores.cpp
  engine/src/models/qwen4exp/decode/mtp/batching.cpp
  engine/src/models/qwen4exp/conversation/conversation_snapshot.cpp
  engine/src/models/qwen4exp/conversation/conversation_state.cpp)
target_include_directories(model_qwen4exp_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
target_link_libraries(model_qwen4exp_engine PUBLIC core model tiers model_qwen4exp_kernels kernels_cpu window_gemm ${_gpu_runtime_target})

# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).
add_library(model_qwen4exp_prefill STATIC engine/src/models/qwen4exp/prefill/gemm.cu engine/src/models/qwen4exp/prefill/kernels.cu
  engine/src/models/qwen4exp/prefill/lifecycle.cpp
  engine/src/models/qwen4exp/prefill/layout.cpp
  engine/src/models/qwen4exp/prefill/projection.cpp
  engine/src/models/qwen4exp/prefill/draft_kv.cpp
  engine/src/models/qwen4exp/prefill/peer.cpp
  engine/src/models/qwen4exp/prefill/pipeline.cpp
  engine/src/models/qwen4exp/prefill/statistics.cpp
  engine/src/models/qwen4exp/prefill/run.cpp
  engine/src/models/qwen4exp/prefill/inputs.cpp
  engine/src/models/qwen4exp/prefill/ple.cpp
  engine/src/models/qwen4exp/prefill/stream.cpp
  engine/src/models/qwen4exp/prefill/ahead.cpp
  engine/src/models/qwen4exp/prefill/layer.cpp
  engine/src/models/qwen4exp/prefill/gdn.cpp
  engine/src/models/qwen4exp/prefill/qsa.cpp
  engine/src/models/qwen4exp/prefill/shared_expert.cpp
  engine/src/models/qwen4exp/prefill/routing.cpp
  engine/src/models/qwen4exp/prefill/cpu_experts.cpp
  engine/src/models/qwen4exp/prefill/experts.cpp
  engine/src/models/qwen4exp/prefill/expert_fused.cpp
  engine/src/models/qwen4exp/prefill/expert_mmq.cpp
  engine/src/models/qwen4exp/prefill/expert_fp4.cpp
  engine/src/models/qwen4exp/prefill/expert_mx8.cpp
  engine/src/models/qwen4exp/prefill/expert_fp16.cpp
  engine/src/models/qwen4exp/prefill/peer_experts.cpp
  engine/src/models/qwen4exp/prefill/expert_stream.cpp
  engine/src/models/qwen4exp/prefill/combine.cpp
  engine/src/models/qwen4exp/prefill/handoff.cpp)
target_include_directories(model_qwen4exp_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/include ${_gpu_include_directories})
target_link_libraries(model_qwen4exp_prefill PUBLIC model_qwen4exp_engine prefill_mxfp8 ${_gpu_blas_target} CUDA::cublasLt ${_gpu_runtime_target})
