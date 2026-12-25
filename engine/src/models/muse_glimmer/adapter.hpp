#pragma once
#include "hosohoso/model/adapter.hpp"
#include <cstddef>
#include <memory>
#include <vector>

namespace hosohoso::models::muse_glimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();

/// The Muse-Glimmer pre-tokenizer (OpenAI o200k split, shared with Inkling 2).
void pretok_muse(const char *text, size_t size, std::vector<size_t> &ends);

} // namespace hosohoso::models::muse_glimmer
