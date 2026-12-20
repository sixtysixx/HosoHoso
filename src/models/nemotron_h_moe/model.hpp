// src/models/nemotron_h_moe/model.hpp - NemotronH LoadedModel definition
#pragma once

#include "swaggifier/core/expert_tier.hpp"
#include "swaggifier/model/adapter.hpp"
#include "models/nemotron_h_moe/pack.hpp"

#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

namespace swaggifier::models::nemotron_h_moe {

struct DevTensor {
    std::string name;
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

class NemotronModel final : public model::LoadedModel {
public:
    NemotronModel();
    ~NemotronModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }

    const DevTensor* tensor(const std::string& name) const;
    const std::map<std::string, DevTensor>& dev_tensors() const { return dev_; }

    core::ExpertTier* tier() const { return tier_.get(); }
    int device() const { return device_; }
    void* llama_model_ptr() const { return llama_model_; }
    const std::string& kv() const { return kv_; }
    const std::string& path() const { return path_; }

private:
    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    std::string path_;
    int device_ = 0;
    std::unique_ptr<core::ExpertTier> tier_;
    void* llama_model_ = nullptr;
    FILE* source_file_ = nullptr;
    std::string kv_ = "int8";
};

}  // namespace swaggifier::models::nemotron_h_moe
