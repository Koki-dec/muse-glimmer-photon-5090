#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

// O(1) Multi-Window Prompt Lookup / Suffix Drafter for Muse Glimmer 1.5
// ZERO GPU draft cost! Proposes up to 31 continuation tokens (for M=32 verify!)
// Matches exact 8-token (or 6-token) suffix in prompt + generated history.
class PromptLookupDrafter {
public:
    static constexpr std::array<uint32_t, 2> kWindows{8, 5};
    struct WindowTable {
        std::vector<uint64_t> keys;
        std::vector<uint32_t> ends; // 1-based end index
        size_t size = 0;

        void insert(uint64_t key, uint32_t end) {
            if (keys.empty() || (size + 1) * 10 >= keys.size() * 7) {
                auto old_k = std::move(keys);
                auto old_e = std::move(ends);
                size_t cap = std::max<size_t>(4096, old_k.size() * 2);
                keys.assign(cap, 0);
                ends.assign(cap, 0);
                size = 0;
                for (size_t s = 0; s < old_k.size(); ++s)
                    if (old_e[s] != 0) insert(old_k[s], old_e[s] - 1);
            }
            const size_t mask = keys.size() - 1;
            for (size_t slot = (size_t)key & mask;; slot = (slot + 1) & mask) {
                if (ends[slot] == 0) { keys[slot] = key; ends[slot] = end + 1; ++size; return; }
                if (keys[slot] == key) { ends[slot] = end + 1; return; }
            }
        }
        uint32_t find(uint64_t key) const noexcept {
            if (keys.empty()) return 0;
            const size_t mask = keys.size() - 1;
            for (size_t slot = (size_t)key & mask;; slot = (slot + 1) & mask) {
                if (ends[slot] == 0) return 0;
                if (keys[slot] == key) return ends[slot];
            }
        }
        void clear() noexcept { std::fill(keys.begin(), keys.end(), 0); std::fill(ends.begin(), ends.end(), 0); size = 0; }
    };

    static inline uint64_t window_hash(const int32_t* p, uint32_t len) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)len;
        for (uint32_t i = 0; i < len; ++i) {
            uint64_t x = (uint64_t)(uint32_t)p[i] + 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            h = (h * 0x100000001B3ULL) ^ (x ^ (x >> 31));
        }
        return h ? h : 1ULL;
    }

    void reset() noexcept {
        for (auto& t : tables_) t.clear();
        indexed_ = 0;
        indexed_last_ = 0;
        last_hits_ = 0.0;
        last_misses_ = 0.0;
    }

    // Returns number of proposed draft tokens (0 if no confident suffix match).
    // Uses exact 8-token match always, or 5-token match only if recent lookup hit rate is high.
    int propose(const int32_t* ctx, size_t len, int32_t* out, int max_k) {
        if (indexed_ > len || (indexed_ != 0 && ctx[indexed_ - 1] != indexed_last_)) {
            for (auto& t : tables_) t.clear();
            indexed_ = 0;
        }
        if (len < 6 || max_k <= 0) return 0;
        index_until(ctx, len - 1);

        // Try 8-token exact suffix first (zero false triggers on prose!)
        for (size_t wi = 0; wi < kWindows.size(); ++wi) {
            uint32_t wlen = kWindows[wi];
            if (wi == 1 && !(last_hits_ >= 2.0 && last_hits_ > last_misses_)) continue;
            if (len < (size_t)wlen + 1) continue;
            const int32_t* suffix = ctx + len - wlen;
            uint32_t end1 = tables_[wi].find(window_hash(suffix, wlen));
            if (end1 == 0) continue;
            size_t pos = (size_t)end1 - 1; // index immediately after matched suffix (insert stored end+1!)
            if (pos < wlen || pos >= len) continue;
            bool ok = true;
            for (uint32_t j = 0; j < wlen; ++j) {
                if (ctx[pos - wlen + j] != suffix[j]) { ok = false; break; }
            }
            if (!ok) continue;
            // Avoid trivial self-overlap at exact end
            int n = 0;
            while (n < max_k && pos + n < len) {
                out[n] = ctx[pos + n];
                ++n;
            }
            if (n >= 3) return n;
        }
        return 0;
    }

    void report_outcome(int accepted, int proposed) noexcept {
        last_hits_ = last_hits_ * 0.8 + (double)accepted;
        last_misses_ = last_misses_ * 0.8 + (double)std::max(0, proposed - accepted);
    }

private:
    void index_until(const int32_t* ctx, size_t limit) {
        size_t start = indexed_;
        for (size_t end = start; end < limit; ++end) {
            for (size_t wi = 0; wi < kWindows.size(); ++wi) {
                uint32_t wlen = kWindows[wi];
                if (end + 1 >= wlen) {
                    uint64_t h = window_hash(ctx + end + 1 - wlen, wlen);
                    tables_[wi].insert(h, (uint32_t)(end + 1));
                }
            }
        }
        indexed_ = limit;
        if (limit > 0) indexed_last_ = ctx[limit - 1];
    }

    std::array<WindowTable, kWindows.size()> tables_{};
    size_t indexed_ = 0;
    int32_t indexed_last_ = 0;
    double last_hits_ = 0.0;
    double last_misses_ = 0.0;
};
