// include/hosohoso/program/tekken_forms.hpp - Mistral Tekken pre-tokenizer
// forms.
#pragma once

#include <cstddef>
#include <vector>

namespace hosohoso::program::tokenizer {

/// Splits `text` (UTF-8) into the pieces the `tekken` pre-tokenizer yields and
/// appends each piece's end byte offset.
void pretok_tekken(const char *text, size_t size, std::vector<size_t> &ends);

/// Splits `text` (UTF-8) into the pieces the `tekken-num3` pre-tokenizer yields
/// and appends each piece's end byte offset.
void pretok_tekken_num3(const char *text, size_t size,
                        std::vector<size_t> &ends);

} // namespace hosohoso::program::tokenizer
