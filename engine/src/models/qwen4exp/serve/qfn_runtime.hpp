// src/models/qwen4exp/serve/qfn_runtime.hpp - the persistent driver over startup's loaded engine.
#pragma once

#include "hosohoso/model/stage_tuner.hpp"
#include "hosohoso/models/qwen4exp/decode/dflash2.hpp"
#include "hosohoso/models/qwen4exp/kernels/verify_kernels.hpp"
#include "hosohoso/models/qwen4exp/decode/dmtp.hpp"
#include "hosohoso/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/state.hpp"
#include "../load/engine_local.hpp"
#include "hosohoso/program/expert_spill.hpp"
#include "hosohoso/program/grammar/guard.hpp"
#include "hosohoso/platform/system.hpp"

#include <functional>
#include <optional>

namespace hosohoso::core {
class ModelFile;
class MtpDrafter;
}  // namespace hosohoso::core
namespace hosohoso::kernels { class PleTable; }
namespace hosohoso::kernels::cpu { class ExpertPool; }
namespace hosohoso::vision { class CudaEncoder; }

namespace hosohoso::models::qwen4exp {
struct Options;
namespace serve {

/// The device memory the pool keeps free for batch window graphs beyond the reserve (a few row counts' graphs and commits).
inline constexpr uint64_t kGraphHeadroom = 4ull * (28ull << 20);
/// The device memory a slot's set of solo window graphs is charged (every window width's graph and the commit's).
inline constexpr uint64_t kSoloGraphBytes = 48ull << 20;
/// The device memory the draft layer's graphs take (MtpDrafter::prewarm: each draft-head tier's, every window width).
inline constexpr uint64_t kDraftGraphBytes = 56ull << 20;
/// The device memory the CUDA runtime itself takes while the windows are set up: their streams and events, the kernel
/// modules their first launches load, the host buffers mapped for them, and the allocator's rounding of each buffer.
inline constexpr uint64_t kStartRuntimeBytes = 32ull << 20;
/// The device memory the first prompt read leaves allocated (the prompt path's MMQ scratch and its streams).
inline constexpr uint64_t kPromptLateBytes = 16ull << 20;
/// The penalty history's entries: a window of the widest penalty span for every row of the widest verify window.
inline constexpr size_t kHistSlots = (size_t) hosohoso::program::serve::Runtime::kPenaltyWindowCap * (size_t) hosohoso::kernels::kVerifyMaxT;

// All engine objects belong to startup and outlive run(). Callbacks borrow the same objects.
struct Context {
    Options& o;
    std::string& ppl_base;
    std::string& ppl_out;
    hosohoso::core::ModelFile& model_file;
    std::vector<int64_t>& split_at;
    std::vector<int>& split_devs;
    bool& split_same;
    bool& multi_gpu;
    const bool& pipe_want;
    const bool& no_spec;
    std::string& err;
    double& main_link_gbps;
    hosohoso::core::ModelGeometry& g;
    int64_t& K;
    std::vector<std::pair<int32_t, int32_t>>& profile;
    double& peer_hot_share;
    std::vector<std::pair<int32_t, int32_t>>& profile_loaded;
    const bool& pf_borrow;
    hosohoso::core::WeightTable& wt;
    int32_t*& d_mrope;
    std::vector<int32_t>& mrope_host;
    std::string& cvec_summary;
    hosohoso::core::SessionState& ss;
    cudaStream_t& main_stream;
    void* const& main_cs;
    hosohoso::kernels::PleTable& ple_table;
    hosohoso::vision::CudaEncoder& vis_enc;
    std::vector<std::unique_ptr<engine_local::GpuStage>>& stages;
    engine_local::GpuStage* const& last_st;
    std::function<int(int64_t)> stage_of;
    std::vector<std::pair<int32_t, int32_t>>& profile_all;
    const int64_t& kv_floor;
    std::vector<std::vector<engine_local::SlotSession>>& bslot_ss;
    std::vector<int64_t>& slot_cap;
    bool& slot0_is_solo;
    hosohoso::core::MtpDrafter& mtp;
    const bool& mtp_on;
    hosohoso::core::Dflash2Drafter& dflash2;   ///< the block drafter, in place of the MTP (df_on)
    const bool& df_on;
    const uint64_t window_arena_planned;   ///< the verify window's arena the auto cache was sized for (0: not sized)
    hosohoso::core::DmtpDrafter& dmtp;   ///< the DMTP drafter: the MTP's T1 plus a block for T2..T7 (dm_on)
    const bool& dm_on;
    const hosohoso::core::QsaState* const& mtp_kv;
    const int64_t& n_vocab;
    std::optional<hosohoso::program::grammar::PackVocab>& grammar_vocab;
    hosohoso::core::NativeHead& native_head;
    hosohoso::core::NativeHead& mtp_head;
    hosohoso::core::FileExpertSource& src;
    hosohoso::core::ExpertSource*& srcp;
    hosohoso::core::ExpertCache& xcache;
    hosohoso::core::PeerExperts& peer;
    std::vector<std::unique_ptr<hosohoso::core::PeerExperts>>& xpeers;
    engine_local::Drive& drive;
    std::vector<int32_t>& host_res;
    std::function<cudaError_t(int32_t*)> res_put;
    int32_t*& d_res;
    hosohoso::core::TokenHits& thits;
    const bool& graph_hits;
    int64_t& auto_lend_pct;
    int64_t& auto_ceiling;
    hosohoso::kernels::cpu::ExpertPool& pool;
    std::vector<std::unique_ptr<engine_local::PromptStage>>& pstages;
    std::function<int64_t()> read_cap;
    const int64_t& kSplitRefCells;
    int64_t& split_hand_rows;
    int64_t& split_chunk_cap;
    int64_t& split_peer_rows;
    std::function<engine_local::SplitPart(int64_t, int64_t, int64_t)> split_part;
    std::function<std::string(int, const std::vector<int>&)> split_layers_text;
    const std::vector<int>& split_cuts;
    hosohoso::model::StageTuner& split_tuner;
    int& split_stages;
    hosohoso::program::ExpertSpill& tier_spill;
    std::function<void()> report_expert_tiers;
};

// Serves until QUIT or stdin closes; returns the process exit code.
int run(Context& context);

}  // namespace serve
}  // namespace hosohoso::models::qwen4exp
