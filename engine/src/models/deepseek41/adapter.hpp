#pragma once
#include "hosohoso/model/adapter.hpp"

namespace hosohoso::models::deepseek41 {
std::unique_ptr<model::ModelAdapter> make_adapter();
void pretok_joyai(const char *text, size_t size, std::vector<size_t> &ends);
} // namespace hosohoso::models::deepseek41
