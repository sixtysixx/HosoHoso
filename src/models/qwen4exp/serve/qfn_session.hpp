// src/models/qwen4exp/serve/qfn_session.hpp - a Flash-Next slot as a session of the shared engine: its windows on the engine's
// verifier over the slot's own state, its cells and running state, its prompt reads and its drafts.
#pragma once

#include "qfn_engine.hpp"
#include <limits>

namespace swaggifier::models::qwen4exp::serve {

class QfnSession final : public swaggifier::model::BatchSession {
public:
    static constexpr int kBetweenRows = 8192;   ///< a read's chunk while other slots decode (prefill_window_rows)
    QfnSession(QfnEngine& e, int b) : e_(e), b_(b) {}
    int slot() const { return b_; }

    swaggifier::model::Result decode_window(const swaggifier::model::DecodeRequest& r) override;
    swaggifier::model::Result prefill_chunk(const swaggifier::model::PrefillRequest& r) override;
    void end_prompt() override;
    void admissions_follow(bool more) override { e_.keep_own_ = more; }
    int prefill_window_rows() const override;
    int prefill_alone_rows() const override { return 0; }   // alone, a read stays one part (its own chunks)
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }   // between rounds, never beside
    int64_t prefill_between_min_rows() const override { return 2 * kBetweenRows; }
    bool prefill_mixed_images() const override { return !e_.mrope_host.empty(); }
    int prefill_mixed_chunk_rows() const override { return (int) std::max<int64_t>(e_.o.prefill_chunk, 0); }
    swaggifier::model::Result prepare() override;
    void before_request() override;
    int batch_rows() const override;
    int round_rows(int slots) const override;
    int window_rows_class(int rows) const override;
    bool timed_windows() const override { return false; }
    bool measured_rounds() const override { return false; }   // one group a round (batch_groups): no split from measured times
    bool full_draft_windows() const override { return true; }
    std::pair<int, int> routed_experts() const override;
    swaggifier::model::Result round_begin(int running) override;
    swaggifier::model::Result decode_kept(swaggifier::model::ModelSession* const* sessions, const int* kept, int n) override;
    int max_window() const override;
    int own_window(const float* chance, int n) const override;
    bool copy_drafts() const override { return max_window() > 1; }   // a window of one row has nothing to copy
    swaggifier::model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { e_.solo_hook_ = hook; }
    swaggifier::model::Result draft_batch(swaggifier::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                      const int* n, int count) override;
    swaggifier::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    swaggifier::model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    swaggifier::model::Result copy_logits(int row, float* out) override;
    swaggifier::model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    swaggifier::model::Result set_logit_bias(const float* bias) override;
    swaggifier::core::DecodeHostTiming::AdaptStats decode_adapt_stats() const override;
    void set_control_vector(bool on) override { swaggifier::kernels::cvec_set_enabled(on); }
    bool window_parts(swaggifier::core::WindowParts& p) const override { return e_.window_parts(p); }
    bool slot_logit_bias() const override { return e_.turns; }

    // the cells and the running state
    swaggifier::model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int64_t kv_bytes() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t tokens) override;
    void kv_room_take() override;
    int64_t kv_ceiling() override;
    void vram_commit_sweep() override;
    std::string take_vram_line() override;
    size_t running_bytes() const override;
    swaggifier::model::Result running_state(int64_t pos, bool save, swaggifier::core::RunningState& s) override;
    swaggifier::model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    bool reuses_restored_cells() const override { return true; }
    size_t cells_capture_bytes(int64_t positions, const swaggifier::core::ConversationKvReuse* reuse) const override;
    swaggifier::model::Result save_cells(std::vector<swaggifier::core::ConversationKv>& kv, int64_t positions) override;
    size_t park_cells_bytes(int64_t positions, size_t& full_segments) const override;
    std::vector<size_t> park_prefault_sizes(int64_t positions) const override;
    swaggifier::model::Result save_park_cells(std::vector<swaggifier::core::ConversationKv>& kv, int64_t positions,
                                         swaggifier::core::ConversationSegmentPool* pool) override;
    swaggifier::model::Result save_reusing_cells(std::vector<swaggifier::core::ConversationKv>& kv, int64_t positions,
                                              swaggifier::core::ConversationKvReuse& reuse, size_t* reused_bytes) override;
    swaggifier::model::Result restore_cells(const std::vector<swaggifier::core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override;
    bool can_copy_cells_from(const swaggifier::model::ModelSession& from, int64_t positions) const override;
    swaggifier::model::Result copy_cells_from(swaggifier::model::ModelSession& from, int64_t positions) override;
    bool streams_cells() const override;
    swaggifier::model::Result cells_source(std::vector<swaggifier::core::ConversationKvSource>& kv, int64_t positions) override;
    swaggifier::model::Result restore_cells_read(const std::vector<swaggifier::core::ConversationKv>& shapes,
                                             swaggifier::core::ConversationKvRead& kv, int64_t positions) override;
    int64_t disk_row_cells() const override { return swaggifier::kernels::qsa_real_shapes().idx_block; }
    swaggifier::model::Result set_history(const int32_t* tokens, int64_t n) override;

    // pictures
    bool reads_patches() const override;
    swaggifier::model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                       swaggifier::model::ImageGrid& grid) override;
    swaggifier::model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    void images_done() override;
    swaggifier::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, swaggifier::model::ImageGrid grid) override;

    // the engine's facts
    swaggifier::model::Result probe_env(swaggifier::program::ProbeEnv& env) override;
    swaggifier::model::Result probe_command(const std::string& line) override { return e_.probe_command(line); }
    swaggifier::model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    swaggifier::model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

    /// A new request in the slot: its drafter's length rule and draft share start over.
    void reset();

protected:
    const char* batch_name() const override { return "qwen4exp"; }
    int64_t batch_context() const override;
    swaggifier::model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override;
    bool batch_reserve(const swaggifier::model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const swaggifier::model::BatchView&, swaggifier::model::GraphLru<swaggifier::core::CapturedGraph>::Key&, std::string&) override {
        return true;
    }
    bool batch_forward(const swaggifier::model::BatchView& v, std::string& err) override;
    bool batch_captured() const override { return false; }
    void batch_take(const swaggifier::model::BatchView& v, int i) override;
    const int32_t* batch_draw(const swaggifier::model::BatchView& v, int i, std::string& err) override;

private:
    friend class QfnEngine;
    QfnEngine& e_;
    const int b_;
    // its segment of the last window: first row, rows, position, whether the drafts were its drafter's, the rows kept
    int r0_ = 0, rows_ = 0, kept_ = 0;
    int64_t pos0_ = 0;
    bool own_ = false;
    // the drafter's side: the draft-length rule, the share of drafts accepted and the windows since it last drafted (who
    // takes a draft chain when not every slot can), the drafts it made and their probabilities
    swaggifier::core::DraftCumAdapt cum_{e_.draft_table()};
    double acc_ = 0.6;
    int64_t since_draft_ = 0;
    int32_t dr_[swaggifier::spec::DraftPolicy::kMaxT] = {};
    float dp_[swaggifier::spec::DraftPolicy::kMaxT] = {};
    int n_dr_ = 0;
    int take_i_ = -1;   // the block drafter's drafts of this slot are still in the pass's pinned buffer (draft_end reads them)
    swaggifier::kernels::SamplerParams last_sp_{};
    int64_t drawn_pos_ = -1;
    int32_t drawn_anchor_ = -1;
    int drawn_idx_ = -1;
    bool solo_now() const { return e_.solo() || solo_win_; }
    bool solo_win_ = false;   ///< the last window ran on the verifier's solo path
    bool reading_ = false;   ///< a prompt read of this slot is open (its parts after the first, end_prompt)
};

}  // namespace swaggifier::models::qwen4exp::serve
