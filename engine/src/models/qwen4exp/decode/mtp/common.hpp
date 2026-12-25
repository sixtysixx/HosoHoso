#pragma once

#include "hosohoso/core/diag.hpp"
#include "hosohoso/core/draft_cum.hpp"
#include "hosohoso/core/load_progress.hpp"
#include "hosohoso/core/loader.hpp"
#include "hosohoso/core/on_device.hpp"
#include "hosohoso/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "hosohoso/models/qwen4exp/decode/kv_arena.hpp"
#include "hosohoso/models/qwen4exp/decode/mtp.hpp"
#include "hosohoso/models/qwen4exp/decode/verify.hpp"

#include "hosohoso/core/peer_experts.hpp"
#include "hosohoso/kernels/bf16_gemv.hpp"
#include "hosohoso/kernels/cpu/expert.hpp"
#include "hosohoso/kernels/elementwise.hpp"
#include "hosohoso/kernels/native_mmvq.hpp"
#include "hosohoso/kernels/pdl.hpp"
#include "hosohoso/kernels/quantize_act.hpp"
#include "hosohoso/kernels/sampler.hpp"
#include "hosohoso/models/qwen4exp/decode/native_head.hpp"
#include "hosohoso/models/qwen4exp/geometry.hpp"
#include "hosohoso/models/qwen4exp/kernels/dense_tc.hpp"
#include "hosohoso/models/qwen4exp/kernels/fused_gr.hpp"
#include "hosohoso/models/qwen4exp/kernels/gr.hpp"
#include "hosohoso/models/qwen4exp/kernels/hc_fused.hpp"
#include "hosohoso/models/qwen4exp/kernels/kv_q4.hpp"
#include "hosohoso/models/qwen4exp/kernels/kv_q8.hpp"
#include "hosohoso/models/qwen4exp/kernels/native_moe.hpp"
#include "hosohoso/models/qwen4exp/kernels/native_qsa.hpp"
#include "hosohoso/models/qwen4exp/kernels/native_rope.hpp"
#include "hosohoso/models/qwen4exp/kernels/native_router.hpp"
#include "hosohoso/models/qwen4exp/kernels/ngram.hpp"
#include "hosohoso/models/qwen4exp/kernels/q5k_head.hpp"
#include "hosohoso/models/qwen4exp/kernels/q6k_head.hpp"
#include "hosohoso/models/qwen4exp/kernels/q80_proxy.hpp"
#include "hosohoso/models/qwen4exp/kernels/qsa.hpp"
#include "hosohoso/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "hosohoso/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "hosohoso/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "hosohoso/models/qwen4exp/kernels/rope.hpp"
#include "hosohoso/models/qwen4exp/kernels/router_top10.hpp"
#include "hosohoso/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "hosohoso/models/qwen4exp/kernels/shared_expert.hpp"
#include "hosohoso/models/qwen4exp/kernels/verify_kernels.hpp"
#include "hosohoso/platform/file.hpp"
#include "hosohoso/platform/memory.hpp"

#include "hosohoso/log.hpp"
#include "hosohoso/platform/compiler.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <vector>

namespace hosohoso::core::mtp_detail {

constexpr float EPS = 1e-6f;
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;

// spare rows the draft head carries after the base rows, for the head rows of
// tokens the subset lacks
constexpr int64_t kDraftCtxRows = 512;
// of them, the rows a prompt's tokens may take: the rest stay free for the
// reply's own
constexpr int64_t kDraftCtxPromptRows = 384;
// the rows the target's candidates leave free for the reply's own picks
constexpr int64_t kDraftCtxPickRows = 64;

double ms_since(Clock::time_point t);
hosohoso::kernels::QsaShapes shapes_of(const ModelGeometry &g);
bool read_file(const FileRange &r, std::vector<uint8_t> &out);

} // namespace hosohoso::core::mtp_detail
