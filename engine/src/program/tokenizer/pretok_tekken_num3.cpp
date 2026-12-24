// src/program/tokenizer/pretok_tekken_num3.cpp - the tekken-num3 pre-tokenizer: the text split into the pieces BPE merges.
//
// The splitting rules are the Mistral Tekken num3 expression shipped by tools/HosoVerify/checks/python/tokenizer.py and llama.cpp's
// LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3:
//   [^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])(?:[^a-z]))*(?:(?=[\p{L}\p{M}])(?:[^A-Z]))+
//   |[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])(?:[^a-z]))+(?:(?=[\p{L}\p{M}])(?:[^A-Z]))*
//   |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// The case split and right-aligned digit groups are implemented by hand, without backtracking, over code points with
// their flags; the pieces come back as byte offsets into the UTF-8 text.
#include "hosohoso/program/tekken_forms.hpp"
#include "unicode_flags.hpp"

namespace hosohoso::program::tokenizer {

namespace {

constexpr uint16_t kLetterOrMark = kLetter | kMark;
constexpr uint16_t kNotPunct = kWhitespace | kLetter | kNumber;

inline bool is_ascii_lower(uint32_t c) { return c >= 'a' && c <= 'z'; }
inline bool is_ascii_upper(uint32_t c) { return c >= 'A' && c <= 'Z'; }

}  // namespace

void pretok_tekken_num3(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (!text || size == 0) return;

    const uint8_t* s = (const uint8_t*) text;
    const uint16_t* table = cpt_flag_table();
    std::vector<uint32_t> cps;
    std::vector<uint16_t> fl;
    std::vector<size_t> off;
    cps.reserve(size);
    fl.reserve(size);
    off.reserve(size + 1);
    for (size_t i = 0; i < size;) {
        size_t len = 0;
        const uint32_t c = decode_cp(s, size, i, len);
        off.push_back(i);
        cps.push_back(c);
        fl.push_back(c < 0x110000 ? table[c] : (uint16_t) 0);
        i += len;
    }
    off.push_back(size);
    const size_t n = cps.size();

    auto is_word = [&](size_t i) -> bool { return i < n && (fl[i] & kLetterOrMark) != 0; };
    auto is_non_lower = [&](size_t i) -> bool { return is_word(i) && !is_ascii_lower(cps[i]); };
    auto is_non_upper = [&](size_t i) -> bool { return is_word(i) && !is_ascii_upper(cps[i]); };
    auto is_lead = [&](size_t i) -> bool {
        return i < n && cps[i] != '\r' && cps[i] != '\n' && !(fl[i] & (kLetter | kNumber));
    };

    // A: lead? non_lower* non_upper+
    auto try_a = [&](size_t start, size_t& out) -> bool {
        size_t j = start;
        while (j < n && is_non_lower(j)) ++j;
        // Greedy `*` ends at j; backtrack to the last non_upper character, where `+` can start.
        for (size_t k = j + 1; k-- > start;) {
            if (is_non_upper(k)) {
                size_t e = k;
                while (e < n && is_non_upper(e)) ++e;
                out = e;
                return true;
            }
            if (k == start) break;
        }
        return false;
    };

    // B: lead? non_lower+ non_upper*
    auto try_b = [&](size_t start, size_t& out) -> bool {
        size_t j = start;
        while (j < n && is_non_lower(j)) ++j;
        if (j == start) return false;
        size_t e = j;
        while (e < n && is_non_upper(e)) ++e;
        out = e;
        return true;
    };

    auto match_word = [&](size_t pos, size_t& out) -> bool {
        // A is tried first with its greedy lead and then without it; B follows.
        for (int lead = 1; lead >= 0; --lead) {
            if (lead && !is_lead(pos)) continue;
            const size_t start = pos + (lead ? 1 : 0);
            if (try_a(start, out)) return true;
        }
        for (int lead = 1; lead >= 0; --lead) {
            if (lead && !is_lead(pos)) continue;
            const size_t start = pos + (lead ? 1 : 0);
            if (try_b(start, out)) return true;
        }
        return false;
    };

    size_t prev_end = 0;
    auto add = [&](size_t end) {
        if (end > prev_end) ends.push_back(off[end]);
        prev_end = end;
    };

    for (size_t pos = 0; pos < n;) {
        size_t end = pos;
        if (match_word(pos, end)) {
            pos = end;
            add(pos);
            continue;
        }

        // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}: right-aligned groups of three.
        if (fl[pos] & kNumber) {
            size_t j = pos;
            while (j < n && (fl[j] & kNumber)) ++j;
            size_t lead = (j - pos) % 3;
            if (lead == 0) lead = 3;
            size_t p = pos;
            while (p < j) {
                p += (p == pos) ? lead : 3;
                add(p);
            }
            pos = j;
            continue;
        }

        // ' '?[^\s\p{L}\p{N}]+[\r\n/]*  (marks are punctuation in this expression)
        size_t punct = pos;
        if (cps[pos] == ' ') {
            if (pos + 1 < n && !(fl[pos + 1] & kNotPunct)) punct = pos + 1;
        }
        if (punct < n && !(fl[punct] & kNotPunct)) {
            pos = punct + 1;
            while (pos < n && !(fl[pos] & kNotPunct)) ++pos;
            while (pos < n && (cps[pos] == '\r' || cps[pos] == '\n' || cps[pos] == '/')) ++pos;
            add(pos);
            continue;
        }

        if (fl[pos] & kWhitespace) {
            size_t ws = pos;
            size_t prev_ws = pos;
            size_t last_end_rn = 0;
            size_t num_ws = 0;
            while (ws < n && (fl[ws] & kWhitespace)) {
                prev_ws = ws;
                if (cps[ws] == '\r' || cps[ws] == '\n') last_end_rn = ws + 1;
                ++num_ws;
                ++ws;
            }
            // \s*[\r\n]+
            if (last_end_rn > 0) {
                pos = last_end_rn;
                add(pos);
                continue;
            }
            // \s+(?!\S): all but the last whitespace before a non-whitespace character
            if (num_ws > 1 && ws < n) {
                pos = prev_ws;
                add(pos);
                continue;
            }
            // \s+
            pos = ws;
            add(pos);
            continue;
        }

        // Every code point belongs to one of the classes above; keep progress if an undefined one slips through.
        pos += 1;
        add(pos);
    }
}

}  // namespace hosohoso::program::tokenizer
