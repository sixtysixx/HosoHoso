// src/models/nemotron_h_moe/session.cpp - NemotronH ModelSession backed by
// llama.cpp in-process.
//
// The native HosoHoso server drives this session with token ids; the GGUF model
// itself is loaded by the NemotronModel through llama.dll.  Text-only for now:
// image encoding/embedding spans return NotImplemented.
#include "models/nemotron_h_moe/session.hpp"

#include <llama.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace hosohoso::models::nemotron_h_moe {

namespace {

constexpr int kDefaultThreads = 12;
constexpr size_t kMoeCacheBytes = (size_t)4088 * 1024 * 1024;

void clear_memory(llama_context *ctx) {
  if (ctx)
    llama_memory_clear(llama_get_memory(ctx), true);
}

int argmax_token(const std::vector<float> &logits) {
  int best = 0;
  float best_v =
      logits.empty() ? -std::numeric_limits<float>::infinity() : logits[0];
  for (int i = 1; i < (int)logits.size(); ++i) {
    if (logits[(size_t)i] > best_v) {
      best_v = logits[(size_t)i];
      best = i;
    }
  }
  return best;
}

void apply_bias_mask_penalties(std::vector<float> &logits, const float *bias,
                               const std::vector<float> &stored_bias,
                               bool has_stored_bias, const uint32_t *allow_mask,
                               const hosohoso::kernels::SamplerParams *sp,
                               const int32_t *history, int history_len) {
  const int n = (int)logits.size();
  const float *b =
      bias ? bias : (has_stored_bias ? stored_bias.data() : nullptr);
  if (b) {
    for (int i = 0; i < n; ++i)
      logits[(size_t)i] += b[i];
  }
  if (allow_mask) {
    for (int i = 0; i < n; ++i) {
      if ((allow_mask[i >> 5] >> (i & 31)) & 1u)
        logits[(size_t)i] = -std::numeric_limits<float>::infinity();
    }
  }
  if (!sp || sp->penalty_last_n <= 0 || !history || history_len <= 0)
    return;
  const int take = std::min(history_len, sp->penalty_last_n);
  std::vector<int> count((size_t)n, 0);
  for (int i = history_len - take; i < history_len; ++i) {
    const int id = history[i];
    if (id >= 0 && id < n)
      ++count[(size_t)id];
  }
  for (int i = 0; i < n; ++i) {
    const int c = count[(size_t)i];
    if (c == 0)
      continue;
    float v = logits[(size_t)i];
    if (sp->penalty_repeat != 1.0f)
      v = v > 0.0f ? v / sp->penalty_repeat : v * sp->penalty_repeat;
    if (sp->penalty_freq != 0.0f)
      v -= sp->penalty_freq * (float)c;
    if (sp->penalty_present != 0.0f)
      v -= sp->penalty_present;
    logits[(size_t)i] = v;
  }
}

int sample_logits(const float *base, int n_vocab,
                  const hosohoso::kernels::SamplerParams *sp,
                  const int32_t *history, int history_len, const float *bias,
                  const std::vector<float> &stored_bias, bool has_stored_bias,
                  const uint32_t *allow_mask, uint64_t draw) {
  std::vector<float> logits(base, base + n_vocab);
  apply_bias_mask_penalties(logits, bias, stored_bias, has_stored_bias,
                            allow_mask, sp, history, history_len);
  if (!sp || sp->greedy || sp->temperature <= 0.0f)
    return argmax_token(logits);

  const int n = n_vocab;
  std::vector<int> ids((size_t)n);
  std::iota(ids.begin(), ids.end(), 0);
  int top_k = sp->top_k > 0 && sp->top_k < n ? sp->top_k : n;
  std::partial_sort(
      ids.begin(), ids.begin() + top_k, ids.end(),
      [&](int a, int b) { return logits[(size_t)a] > logits[(size_t)b]; });
  ids.resize((size_t)top_k);

  float max_l = -std::numeric_limits<float>::infinity();
  for (int id : ids)
    max_l = std::max(max_l, logits[(size_t)id]);
  if (!std::isfinite(max_l))
    return 0;
  std::vector<float> probs(ids.size());
  double sum = 0.0;
  for (size_t i = 0; i < ids.size(); ++i) {
    probs[i] = std::exp(logits[(size_t)ids[i]] - max_l);
    sum += probs[i];
  }
  if (sum <= 0.0)
    return ids[0];
  for (float &p : probs)
    p = (float)(p / sum);

  // top_p / min_p over the sorted list
  const float p_max = probs[0];
  const int min_keep = std::max(1, sp->min_keep);
  size_t keep = 0;
  double cum = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    if (sp->min_p > 0.0f && probs[i] < sp->min_p * p_max)
      break;
    cum += probs[i];
    keep = i + 1;
    if (sp->top_p < 1.0f && cum >= sp->top_p && (int)keep >= min_keep)
      break;
  }
  keep = std::max(keep, (size_t)std::min<int>(min_keep, (int)probs.size()));
  ids.resize(keep);
  probs.resize(keep);

  const float temp = sp->temperature;
  if (temp != 1.0f) {
    std::vector<float> scaled(ids.size());
    float m = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < ids.size(); ++i) {
      scaled[i] = logits[(size_t)ids[i]] / temp;
      m = std::max(m, scaled[i]);
    }
    double s = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
      probs[i] = std::exp(scaled[i] - m);
      s += probs[i];
    }
    for (float &p : probs)
      p = (float)(p / s);
  } else {
    double s = 0.0;
    for (float p : probs)
      s += p;
    for (float &p : probs)
      p = (float)(p / s);
  }

  std::mt19937_64 rng(sp->seed ^ (sp->counter + draw) * 0x9e3779b97f4a7c15ULL);
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double r = dist(rng);
  double acc = 0.0;
  for (size_t i = 0; i < ids.size(); ++i) {
    acc += probs[i];
    if (r < acc)
      return ids[i];
  }
  return ids.back();
}

} // namespace

NemotronSession::NemotronSession(NemotronModel &model, int device,
                                 uint64_t context, int spec, std::string &err)
    : model_(model), device_(device), context_(context ? context : 1048576),
      max_window_(spec < 1   ? 1
                  : spec > 8 ? 8
                             : spec) {
  n_vocab_ = (int)model_.desc().n_vocab;
  if (n_vocab_ <= 0)
    n_vocab_ = 131072;
  if (context_ > 1048576)
    context_ = 1048576;

  llama_model *lm = static_cast<llama_model *>(model_.llama_model_ptr());
  if (!lm) {
    err = "nemotron_h_moe: model is not loaded";
    return;
  }
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = (uint32_t)context_;
  cp.n_batch = 1024;
  cp.n_ubatch = 1024;
  cp.n_seq_max = 1;
  cp.n_threads = kDefaultThreads;
  cp.n_threads_batch = kDefaultThreads;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
  const bool fp16 = model_.kv() == "fp16";
  cp.type_k = fp16 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
  cp.type_v = fp16 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
  cp.moe_cache_size = kMoeCacheBytes;
  cp.moe_cache_cpu_share = 0.0f;
  cp.offload_kqv = true;
  cp.no_perf = true;
  cp.kv_unified = false;
  llama_ctx_ = llama_init_from_model(lm, cp);
  if (!llama_ctx_) {
    err = "nemotron_h_moe: llama_init_from_model failed";
    return;
  }
  if (const llama_vocab *vocab = llama_model_get_vocab(lm)) {
    const int n = llama_vocab_n_tokens(vocab);
    if (n > 0)
      n_vocab_ = n;
  }
}

NemotronSession::~NemotronSession() {
  if (llama_ctx_) {
    llama_free(static_cast<llama_context *>(llama_ctx_));
    llama_ctx_ = nullptr;
  }
  if (logits_) {
    cudaFree(logits_);
    logits_ = nullptr;
  }
  if (d_bias_) {
    cudaFree(d_bias_);
    d_bias_ = nullptr;
  }
  if (stream_) {
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

model::Result NemotronSession::decode_window(const model::DecodeRequest &r) {
  if (r.n_tokens < 1)
    return {model::Status::Error, "nemotron_h_moe: empty decode window"};
  llama_context *ctx = static_cast<llama_context *>(llama_ctx_);
  if (!ctx)
    return {model::Status::Error,
            last_error_.empty() ? "nemotron_h_moe: no context" : last_error_};
  if (r.pos < 0 || r.pos + r.n_tokens > (int64_t)context_)
    return {model::Status::Refused, "nemotron_h_moe: window runs past context"};
  if (r.pos == 0 || r.pos < pos_) {
    clear_memory(ctx);
    pos_ = 0;
  }

  const bool want_rows = r.row_tokens != nullptr;
  const bool want_last = r.next_token != nullptr || r.logits != nullptr;
  if (!want_rows && !want_last) {
    // still run the window (the caller may just be advancing state)
  }
  llama_batch batch = llama_batch_init(r.n_tokens, 0, 1);
  batch.n_tokens = r.n_tokens;
  for (int i = 0; i < r.n_tokens; ++i) {
    batch.token[i] = (llama_token)r.tokens[i];
    batch.pos[i] = (llama_pos)(r.pos + i);
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = (want_rows || (want_last && i == r.n_tokens - 1)) ? 1 : 0;
  }
  const int rc = llama_decode(ctx, batch);
  if (rc != 0) {
    llama_batch_free(batch);
    return {rc == 1 ? model::Status::Refused : model::Status::Error,
            "nemotron_h_moe: llama_decode failed (" + std::to_string(rc) + ")"};
  }

  logits_rows_ = want_rows ? r.n_tokens : 1;
  logits_host_.assign((size_t)logits_rows_ * (size_t)n_vocab_, 0.0f);
  for (int i = 0; i < logits_rows_; ++i) {
    const int idx = want_rows ? i : r.n_tokens - 1;
    const float *src = llama_get_logits_ith(ctx, idx);
    if (src)
      std::memcpy(logits_host_.data() + (size_t)i * (size_t)n_vocab_, src,
                  (size_t)n_vocab_ * sizeof(float));
  }
  if (r.row_tokens) {
    for (int i = 0; i < r.n_tokens; ++i) {
      const int32_t *hist =
          r.history ? r.history + (size_t)i * (size_t)r.history_len : nullptr;
      r.row_tokens[i] =
          sample_logits(logits_host_.data() + (size_t)i * (size_t)n_vocab_,
                        n_vocab_, r.sampling, hist, r.history_len, nullptr,
                        logit_bias_, has_logit_bias_, nullptr, (uint64_t)i);
    }
  }
  if (r.next_token) {
    const int row = r.n_tokens - 1;
    const int32_t *hist =
        r.history ? r.history + (size_t)row * (size_t)r.history_len : nullptr;
    *r.next_token =
        sample_logits(logits_host_.data() + (size_t)row * (size_t)n_vocab_,
                      n_vocab_, r.sampling, hist, r.history_len, nullptr,
                      logit_bias_, has_logit_bias_, nullptr, 0);
  }
  if (r.logits) {
    const float *src =
        logits_host_.data() + (size_t)(r.n_tokens - 1) * (size_t)n_vocab_;
    std::memcpy(r.logits, src, (size_t)n_vocab_ * sizeof(float));
  }
  pos_ = r.pos + r.n_tokens;
  llama_batch_free(batch);
  return {};
}

model::Result NemotronSession::prefill_chunk(const model::PrefillRequest &r) {
  if (r.n_tokens <= 0)
    return {};
  if (r.n_images > 0 || r.images)
    return {model::Status::NotImplemented,
            "nemotron_h_moe: image spans are not supported yet"};
  llama_context *ctx = static_cast<llama_context *>(llama_ctx_);
  if (!ctx)
    return {model::Status::Error,
            last_error_.empty() ? "nemotron_h_moe: no context" : last_error_};
  if (r.pos < 0 || r.pos + r.n_tokens > (int64_t)context_)
    return {model::Status::Refused, "nemotron_h_moe: prompt runs past context"};
  if (r.pos == 0 || r.pos < pos_) {
    clear_memory(ctx);
    pos_ = 0;
  }
  int done = 0;
  while (done < r.n_tokens) {
    const int n = std::min(1024, r.n_tokens - done);
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
      batch.token[i] = (llama_token)r.tokens[done + i];
      batch.pos[i] = (llama_pos)(r.pos + done + i);
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0)
      return {rc == 1 ? model::Status::Refused : model::Status::Error,
              "nemotron_h_moe: llama_decode prefill failed (" +
                  std::to_string(rc) + ")"};
    done += n;
    if (r.progress)
      r.progress(done);
    if (r.stop && r.stop())
      break;
  }
  pos_ = r.pos + done;
  return {};
}

model::Result NemotronSession::copy_logits(int row, float *out) {
  if (!out)
    return {model::Status::Error, "nemotron_h_moe: null logits output"};
  if (logits_host_.empty())
    return {model::Status::Error, "nemotron_h_moe: no logits available"};
  int r = row;
  if (r < 0 || r >= logits_rows_)
    r = logits_rows_ - 1;
  std::memcpy(out, logits_host_.data() + (size_t)r * (size_t)n_vocab_,
              (size_t)n_vocab_ * sizeof(float));
  return {};
}

model::Result NemotronSession::set_logit_bias(const float *bias) {
  if (!bias) {
    has_logit_bias_ = false;
    logit_bias_.clear();
    return {};
  }
  logit_bias_.assign(bias, bias + n_vocab_);
  has_logit_bias_ = true;
  return {};
}

model::Result NemotronSession::resample_row(int row, const uint32_t *allow_mask,
                                            const float *bias, int32_t &token) {
  if (logits_host_.empty())
    return {model::Status::Error, "nemotron_h_moe: no logits available"};
  int r = row;
  if (r < 0 || r >= logits_rows_)
    r = logits_rows_ - 1;
  hosohoso::kernels::SamplerParams greedy;
  greedy.greedy = true;
  token = sample_logits(logits_host_.data() + (size_t)r * (size_t)n_vocab_,
                        n_vocab_, &greedy, nullptr, 0, bias, logit_bias_,
                        has_logit_bias_, allow_mask, 0);
  return {};
}

model::Result NemotronSession::running_state(int64_t pos, bool save,
                                             core::RunningState &s) {
  (void)pos;
  (void)save;
  (void)s;
  return {model::Status::NotImplemented,
          "nemotron_h_moe: running state is not checkpointed"};
}

model::Result NemotronSession::running_restored(int64_t pos,
                                                const uint8_t *head) {
  (void)pos;
  (void)head;
  return {model::Status::NotImplemented,
          "nemotron_h_moe: running state is not checkpointed"};
}

size_t NemotronSession::cells_bytes(int64_t positions) const {
  (void)positions;
  return 0;
}

model::Result NemotronSession::save_cells(std::vector<core::ConversationKv> &kv,
                                          int64_t positions) {
  (void)kv;
  (void)positions;
  return {model::Status::NotImplemented,
          "nemotron_h_moe: conversation cells are not saved"};
}

model::Result
NemotronSession::restore_cells(const std::vector<core::ConversationKv> &kv,
                               int64_t positions) {
  (void)kv;
  (void)positions;
  return {model::Status::NotImplemented,
          "nemotron_h_moe: conversation cells are not saved"};
}

model::Result NemotronSession::encode_image(const uint8_t *data, size_t bytes,
                                            std::vector<float> &rows,
                                            int &n_rows,
                                            model::ImageGrid &grid) {
  (void)data;
  (void)bytes;
  (void)rows;
  n_rows = 0;
  grid = {0, 0};
  return {model::Status::NotImplemented,
          "nemotron_h_moe: image encoding is not implemented yet"};
}

model::Result NemotronSession::prefill_embeddings(const float *rows, int n_rows,
                                                  int64_t pos,
                                                  model::ImageGrid grid) {
  (void)rows;
  (void)n_rows;
  (void)pos;
  (void)grid;
  return {model::Status::NotImplemented,
          "nemotron_h_moe: image embeddings are not implemented yet"};
}

void NemotronSession::images_done() {}

} // namespace hosohoso::models::nemotron_h_moe
