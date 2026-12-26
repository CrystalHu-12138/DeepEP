#pragma once

#include <layout/token256.hpp>

namespace deep_ep::mega_moe_grad::token256 {

// In the balanced EP32 trace each group of four adjacent AICs has
// identical tile counts. Keep the four grids, not a timed replay.
struct Quota {
    uint8_t count[8];
    __aicore__ constexpr uint32_t sum() const {
        uint32_t total = 0;
        for (uint32_t i = 0; i < 8; ++i)
            total += count[i] * 4;
        return total;
    }
};

struct Grid {
    Quota c4, c3, c5, c6;
};

__aicore__ constexpr Grid grid(uint32_t s) {
    if (s == kShared)
        return {{7, 6, 6, 6, 6, 6, 6, 6}, {3, 4, 4, 4, 4, 3, 3, 3}, {7, 7, 7, 7, 7, 7, 7, 7}, {12, 12, 12, 12, 11, 13, 13, 13}};
    if (s == L)
        return {{7, 5, 5, 5, 7, 7, 7, 6}, {2, 2, 2, 2, 2, 1, 1, 2}, {3, 4, 3, 3, 3, 4, 4, 4}, {13, 10, 13, 13, 13, 13, 13, 10}};
    if (s == L + 1)
        return {{6, 6, 7, 6, 6, 6, 6, 6}, {2, 2, 1, 2, 2, 2, 1, 2}, {3, 3, 4, 4, 4, 3, 4, 3}, {13, 13, 13, 10, 10, 13, 13, 13}};
    // After R1 the slot pattern repeats every four experts.
    switch (s % 4) {
        case 0:
            return {{6, 6, 6, 6, 6, 6, 7, 6}, {2, 2, 2, 1, 2, 2, 1, 2}, {4, 4, 3, 4, 3, 3, 4, 3}, {10, 10, 13, 13, 13, 13, 13, 13}};
        case 1:
            return {{6, 6, 7, 6, 6, 6, 6, 6}, {2, 2, 1, 2, 2, 2, 1, 2}, {3, 3, 4, 3, 4, 4, 4, 3}, {13, 13, 13, 13, 10, 10, 13, 13}};
        case 2:
            return {{6, 6, 6, 6, 6, 6, 6, 7}, {2, 2, 1, 2, 2, 2, 2, 1}, {4, 4, 4, 3, 3, 3, 3, 4}, {10, 10, 13, 13, 13, 13, 13, 13}};
        default:
            return {{6, 6, 6, 7, 6, 6, 6, 6}, {2, 2, 2, 1, 2, 2, 2, 1}, {3, 3, 3, 4, 4, 4, 3, 4}, {13, 13, 13, 13, 10, 10, 13, 13}};
    }
}

__aicore__ constexpr bool valid_grid() {
    uint32_t steps[8]{};
    for (uint32_t s = 0; s <= kShared; ++s) {
        auto g = grid(s);
        uint32_t b = s == kShared ? T / B : kBalancedBlocks;
        if (g.c4.sum() != M2 * Q || g.c3.sum() != b * J || g.c5.sum() != b * Q || g.c6.sum() != M1 * 2 * J)
            return false;
        for (uint32_t i = 0; i < 8; ++i)
            steps[i] += (g.c4.count[i] + g.c6.count[i]) * b + (g.c3.count[i] + g.c5.count[i]) * (H / 128);
    }
    for (uint32_t i = 0; i < 8; ++i)
        if (steps[i] != (i == 3 ? 5296 : i == 6 ? 5288 : 5292))
            return false;
    return true;
}
static_assert(valid_grid());

// Issue full waves across all cores, then distribute the remaining tiles
// in groups of four. For skewed inputs use the full, actual grid extent.
struct TileRange {
    uint32_t pending = 0, waves = 0, tail = 0;

    __aicore__ void init(const Quota& quota, uint32_t count, bool balanced) {
        const uint32_t core = block_idx, group = core / 4;
        uint32_t jobs = (count + P - 1 - core) / P;
        waves = jobs;
        if (balanced) {
            jobs = waves = quota.count[group];
            uint32_t prefix = 0;
            for (uint32_t i = 0; i < 8; ++i) {
                if (i < group)
                    prefix += quota.count[i];
                if (quota.count[i] < waves)
                    waves = quota.count[i];
            }
            tail = waves * P + (prefix - waves * group) * 4 + core % 4;
        }
        pending = (1u << jobs) - 1;
    }

    __aicore__ uint32_t at(uint32_t bit) const {
        uint32_t i = __builtin_ctz(bit);
        return i < waves ? uint32_t(block_idx) + i * P : tail + (i - waves) * 4;
    }
};

} // namespace deep_ep::mega_moe_grad::token256
