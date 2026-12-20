#pragma once
#include "swaggifier/model/adapter.hpp"

namespace swaggifier::models::deepseek41 {
std::unique_ptr<model::ModelAdapter> make_adapter();
void pretok_joyai(const char* text, size_t size, std::vector<size_t>& ends);
}
