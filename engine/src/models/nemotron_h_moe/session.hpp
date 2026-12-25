// src/models/nemotron_h_moe/session.hpp - NemotronH ModelSession definition
#pragma once

#include "hosohoso/model/adapter.hpp"
#include "models/nemotron_h_moe/model.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>

namespace hosohoso::models::nemotron_h_moe {

class NemotronSession final : public model::ModelSession {
public:
  NemotronSession(NemotronModel &model, int device, uint64_t context, int spec,
                  std::string &err);
  ~NemotronSession() override;

  model::Result decode_window(const model::DecodeRequest &r) override;
  model::Result prefill_chunk(const model::PrefillRequest &r) override;
  model::Result copy_logits(int row, float *out) override;
  model::Result set_logit_bias(const float *bias) override;
  model::Result resample_row(int row, const uint32_t *allow_mask,
                             const float *bias, int32_t &token) override;

  int max_window() const override { return max_window_; }
  bool copy_drafts() const override { return max_window() > 1; }

  void end_prompt() override {}

  size_t running_bytes() const override { return 0; }
  model::Result running_state(int64_t pos, bool save,
                              core::RunningState &s) override;
  model::Result running_restored(int64_t pos, const uint8_t *head) override;

  size_t cells_bytes(int64_t positions) const override;
  model::Result save_cells(std::vector<core::ConversationKv> &kv,
                           int64_t positions) override;
  model::Result restore_cells(const std::vector<core::ConversationKv> &kv,
                              int64_t positions) override;

  // Multimodal Pixtral image encoding and prefill support
  model::Result encode_image(const uint8_t *data, size_t bytes,
                             std::vector<float> &rows, int &n_rows,
                             model::ImageGrid &grid) override;
  model::Result prefill_embeddings(const float *rows, int n_rows, int64_t pos,
                                   model::ImageGrid grid) override;
  void images_done() override;

private:
  NemotronModel &model_;
  int device_ = 0;
  cudaStream_t stream_ = nullptr;
  uint64_t context_ = 1048576;
  float *logits_ = nullptr;
  float *d_bias_ = nullptr;
  int n_vocab_ = 131072;
  void *llama_ctx_ = nullptr;
  int64_t pos_ = 0;
  std::vector<float> logits_host_;
  int logits_rows_ = 0;
  std::vector<float> logit_bias_;
  bool has_logit_bias_ = false;
  int max_window_ = 1;
  std::string last_error_;
};

} // namespace hosohoso::models::nemotron_h_moe
