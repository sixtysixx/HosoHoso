#pragma once

#include "swaggifier/models/qwen4exp/decode/mtp.hpp"
#include "swaggifier/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "swaggifier/models/qwen4exp/decode/verify.hpp"
#include "swaggifier/core/diag.hpp"
#include "swaggifier/core/draft_cum.hpp"
#include "swaggifier/models/qwen4exp/decode/kv_arena.hpp"
#include "swaggifier/core/loader.hpp"
#include "swaggifier/core/load_progress.hpp"
#include "swaggifier/core/on_device.hpp"

#include "swaggifier/models/qwen4exp/decode/native_head.hpp"
#include "swaggifier/core/peer_experts.hpp"
#include "swaggifier/platform/file.hpp"
#include "swaggifier/platform/memory.hpp"
#include "swaggifier/kernels/bf16_gemv.hpp"
#include "swaggifier/kernels/cpu/expert.hpp"
#include "swaggifier/models/qwen4exp/geometry.hpp"
#include "swaggifier/kernels/elementwise.hpp"
#include "swaggifier/models/qwen4exp/kernels/fused_gr.hpp"
#include "swaggifier/models/qwen4exp/kernels/gr.hpp"
#include "swaggifier/models/qwen4exp/kernels/hc_fused.hpp"
#include "swaggifier/models/qwen4exp/kernels/kv_q4.hpp"
#include "swaggifier/models/qwen4exp/kernels/kv_q8.hpp"
#include "swaggifier/models/qwen4exp/kernels/native_moe.hpp"
#include "swaggifier/kernels/native_mmvq.hpp"
#include "swaggifier/models/qwen4exp/kernels/native_qsa.hpp"
#include "swaggifier/models/qwen4exp/kernels/native_rope.hpp"
#include "swaggifier/models/qwen4exp/kernels/native_router.hpp"
#include "swaggifier/models/qwen4exp/kernels/qsa.hpp"
#include "swaggifier/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "swaggifier/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "swaggifier/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "swaggifier/models/qwen4exp/kernels/q5k_head.hpp"
#include "swaggifier/models/qwen4exp/kernels/q6k_head.hpp"
#include "swaggifier/models/qwen4exp/kernels/q80_proxy.hpp"
#include "swaggifier/kernels/quantize_act.hpp"
#include "swaggifier/models/qwen4exp/kernels/rope.hpp"
#include "swaggifier/models/qwen4exp/kernels/router_top10.hpp"
#include "swaggifier/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "swaggifier/kernels/sampler.hpp"
#include "swaggifier/models/qwen4exp/kernels/shared_expert.hpp"
#include "swaggifier/models/qwen4exp/kernels/verify_kernels.hpp"
#include "swaggifier/models/qwen4exp/kernels/ngram.hpp"
#include "swaggifier/models/qwen4exp/kernels/dense_tc.hpp"
#include "swaggifier/kernels/pdl.hpp"

#include <memory>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <optional>
#include <sstream>
#include <vector>
#include "swaggifier/platform/compiler.hpp"
#include "swaggifier/log.hpp"


namespace swaggifier::core::mtp_detail {

constexpr float EPS = 1e-6f;
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;

// spare rows the draft head carries after the base rows, for the head rows of tokens the subset lacks
constexpr int64_t kDraftCtxRows = 512;
// of them, the rows a prompt's tokens may take: the rest stay free for the reply's own
constexpr int64_t kDraftCtxPromptRows = 384;
// the rows the target's candidates leave free for the reply's own picks
constexpr int64_t kDraftCtxPickRows = 64;

double ms_since(Clock::time_point t);
swaggifier::kernels::QsaShapes shapes_of(const ModelGeometry& g);
bool read_file(const FileRange& r, std::vector<uint8_t>& out);

}
