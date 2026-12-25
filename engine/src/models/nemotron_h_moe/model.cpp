// src/models/nemotron_h_moe/model.cpp - NemotronH LoadedModel implementation.
//
// The native HosoHoso session for NemotronH runs the GGUF through llama.cpp's
// library (llama.dll) in-process. The .hosohoso pack carries the source GGUF as
// the `gguf.source` section (or a `gguf_path` meta key) and the tokenizer/meta
// sections the Python server needs; no separate llama-server process is
// started.
#include "models/nemotron_h_moe/model.hpp"

#include "hosohoso/core/model_file.hpp"
#include "hosohoso/platform/file.hpp"
#include "models/nemotron_h_moe/session.hpp"

#include <llama.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace hosohoso::models::nemotron_h_moe {

namespace {

std::string parent_dir(const std::string &path) {
  const size_t p = path.find_last_of("/\\");
  return p == std::string::npos ? std::string() : path.substr(0, p + 1);
}

bool is_absolute(const std::string &path) {
  return !path.empty() && (path[0] == '/' || path[0] == '\\' ||
                           (path.size() > 1 && path[1] == ':'));
}

} // namespace

NemotronModel::NemotronModel() {
  desc_.arch = "nemotron_h_moe";
  desc_.n_layers = 52;
  desc_.n_embd = 2688;
  desc_.n_vocab = 131072;
  desc_.n_expert = 128;
  desc_.n_expert_used = 6;
  desc_.n_expert_shared = 1;
  desc_.context_length = 1048576;
}

NemotronModel::~NemotronModel() {
  if (llama_model_) {
    llama_model_free(static_cast<llama_model *>(llama_model_));
    llama_model_ = nullptr;
  }
  if (source_file_) {
    std::fclose(source_file_);
    source_file_ = nullptr;
  }
}

model::Result NemotronModel::plan(
    const model::LoadRequest &req, core::LoadPlan &reads,
    std::vector<std::unique_ptr<model::ModelSession>> &sessions) {
  (void)reads;
  if (req.paths.empty())
    return {model::Status::Error, "nemotron_h_moe: no model file"};
  path_ = req.paths[0];
  device_ = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
  kv_ = req.kv.empty() ? "int8" : req.kv;

  core::ModelFile file;
  std::string err;
  if (!file.open(path_, err) || !file.load_meta(err))
    return {model::Status::Error, "nemotron_h_moe: " + err};

  static bool backend_ready = false;
  if (!backend_ready) {
    llama_backend_init();
    backend_ready = true;
  }

  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 99;
  mp.main_gpu = device_;
  mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;

  std::string section;
  if (const core::Json *src = file.meta().get("gguf_source")) {
    if (const core::Json *s = src->get("section"))
      section = s->s;
  }
  if (!section.empty()) {
    const core::ModelFile::Section *sec = file.find(section);
    if (!sec)
      return {model::Status::Error,
              "nemotron_h_moe: pack has no section " + section};
    source_file_ = std::fopen(path_.c_str(), "rb");
    if (!source_file_)
      return {model::Status::Error,
              "nemotron_h_moe: cannot open pack " + path_};
    if (hosohoso::platform::fseek64(
            source_file_, static_cast<int64_t>(sec->offset), SEEK_SET) != 0) {
      std::fclose(source_file_);
      source_file_ = nullptr;
      return {model::Status::Error,
              "nemotron_h_moe: cannot seek to " + section};
    }
    llama_model_ = llama_model_load_from_file_ptr(source_file_, mp);
  } else {
    std::string gguf_path;
    if (const core::Json *p = file.meta().get("gguf_path"))
      gguf_path = p->s;
    if (gguf_path.empty())
      return {model::Status::Error,
              "nemotron_h_moe: pack has neither gguf_source nor gguf_path"};
    if (!is_absolute(gguf_path))
      gguf_path = parent_dir(path_) + gguf_path;
    llama_model_ = llama_model_load_from_file(gguf_path.c_str(), mp);
  }
  if (!llama_model_)
    return {model::Status::Error, "nemotron_h_moe: llama_model_load failed"};

  sessions.clear();
  for (int i = 0; i < req.sessions; ++i) {
    std::string serr;
    auto s = std::make_unique<NemotronSession>(*this, device_, req.max_context,
                                               req.spec, serr);
    if (!serr.empty())
      return {model::Status::Error, "nemotron_h_moe: " + serr};
    sessions.push_back(std::move(s));
  }
  return {};
}

model::Result NemotronModel::attach(
    const model::LoadRequest &req,
    std::vector<std::unique_ptr<model::ModelSession>> &sessions) {
  (void)req;
  (void)sessions;
  return {};
}

const DevTensor *NemotronModel::tensor(const std::string &name) const {
  auto it = dev_.find(name);
  return it == dev_.end() ? nullptr : &it->second;
}

} // namespace hosohoso::models::nemotron_h_moe
