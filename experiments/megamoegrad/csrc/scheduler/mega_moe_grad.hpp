#pragma once

#include <ascend/timer.hpp>
#include <layout/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad::pipeline {

#ifndef MEGAMOEGRAD_SHARED_TEAM
#define MEGAMOEGRAD_SHARED_TEAM 0
#endif
#ifndef MEGAMOEGRAD_HOME_ACK
#define MEGAMOEGRAD_HOME_ACK 1
#endif
constexpr bool kHomeAck = MEGAMOEGRAD_HOME_ACK != 0;
#ifndef MEGAMOEGRAD_DW_QUEUE
#define MEGAMOEGRAD_DW_QUEUE 1
#endif
constexpr bool kDwQueue = MEGAMOEGRAD_DW_QUEUE != 0;

// For the balanced reference workload, each group of four adjacent AICs has
// identical tile counts. Keep the four grids, not a timed replay.
struct Quota {
    uint8_t count[8];
    __aicore__ constexpr uint32_t sum() const
    {
        uint32_t total = 0;
        for (uint32_t i = 0; i < 8; ++i) total += count[i] * 4;
        return total;
    }
};

struct Grid {
    Quota c4, c3, c5, c6;
};

__aicore__ constexpr Grid grid(uint32_t s)
{
    if (s == kShared)
        return {{7, 6, 6, 6, 6, 6, 6, 6},
                {3, 4, 4, 4, 4, 3, 3, 3},
                {7, 7, 7, 7, 7, 7, 7, 7},
                {12, 12, 12, 12, 11, 13, 13, 13}};
    if (s == L)
        return {{7, 5, 5, 5, 7, 7, 7, 6},
                {2, 2, 2, 2, 2, 1, 1, 2},
                {3, 4, 3, 3, 3, 4, 4, 4},
                {13, 10, 13, 13, 13, 13, 13, 10}};
    if (s == L + 1)
        return {{6, 6, 7, 6, 6, 6, 6, 6},
                {2, 2, 1, 2, 2, 2, 1, 2},
                {3, 3, 4, 4, 4, 3, 4, 3},
                {13, 13, 13, 10, 10, 13, 13, 13}};
    // After R1 the slot pattern repeats every four experts.
    switch (s % 4) {
        case 0:
            return {{6, 6, 6, 6, 6, 6, 7, 6},
                    {2, 2, 2, 1, 2, 2, 1, 2},
                    {4, 4, 3, 4, 3, 3, 4, 3},
                    {10, 10, 13, 13, 13, 13, 13, 13}};
        case 1:
            return {{6, 6, 7, 6, 6, 6, 6, 6},
                    {2, 2, 1, 2, 2, 2, 1, 2},
                    {3, 3, 4, 3, 4, 4, 4, 3},
                    {13, 13, 13, 13, 10, 10, 13, 13}};
        case 2:
            return {{6, 6, 6, 6, 6, 6, 6, 7},
                    {2, 2, 1, 2, 2, 2, 2, 1},
                    {4, 4, 4, 3, 3, 3, 3, 4},
                    {10, 10, 13, 13, 13, 13, 13, 13}};
        default:
            return {{6, 6, 6, 7, 6, 6, 6, 6},
                    {2, 2, 2, 1, 2, 2, 2, 1},
                    {3, 3, 3, 4, 4, 4, 3, 4},
                    {13, 13, 13, 13, 10, 10, 13, 13}};
    }
}

__aicore__ constexpr bool valid_grid()
{
    uint32_t steps[8]{};
    for (uint32_t s = 0; s <= kShared; ++s) {
        auto g = grid(s);
        uint32_t b = s == kShared ? kSharedBlocks : kBalancedBlocks;
        if (g.c4.sum() != M2 * Q || g.c3.sum() != b * J || g.c5.sum() != b * Q || g.c6.sum() != M1 * 2 * J)
            return false;
        for (uint32_t i = 0; i < 8; ++i)
            steps[i] += (g.c4.count[i] + g.c6.count[i]) * b + (g.c3.count[i] + g.c5.count[i]) * (H / 128);
    }
    for (uint32_t i = 0; i < 8; ++i)
        if (steps[i] != (i == 3 ? 5296 : i == 6 ? 5288 : 5292)) return false;
    return true;
}
static_assert(valid_grid());

__aicore__ inline uint32_t all(uint32_t n)
{
    return n >= 32 ? ~0u : (1u << n) - 1;
}
__aicore__ inline uint32_t load(__gm__ uint32_t* p)
{
    return asc_load_dev(p);
}
__aicore__ inline void flush()
{
    asc_sync();
    asc_sync_data_barrier(DSB_DDR);
}
__aicore__ inline bool last(__gm__ uint32_t* count, uint32_t expected)
{
    return asc_atomic_add(count, 1u) + 1 == expected;
}
__aicore__ inline bool complete(__gm__ uint32_t* row, uint32_t cols)
{
    for (uint32_t i = 0; i < cols; ++i)
        if (!load(row + i)) return false;
    return true;
}

// A 32-bit mask is a sliding window of private jobs, not a bound on slot size.
struct Window {
    uint32_t start = 0, bits = 0, jobs = 0;
    __aicore__ void init(uint32_t n)
    {
        jobs = n;
        bits = all(n);
    }
    __aicore__ void split(uint32_t tasks, uint32_t workers)
    {
        init((tasks + workers - 1 - block_idx) / workers);
    }
    __aicore__ uint32_t index(uint32_t mask) const
    {
        return start + __builtin_ctz(mask);
    }
    __aicore__ uint32_t at(uint32_t mask, uint32_t workers) const
    {
        return block_idx + index(mask) * workers;
    }
    __aicore__ void pop(uint32_t mask)
    {
        bits ^= mask & -mask;
        if (!bits && start + 32 < jobs) {
            start += 32;
            bits = all(jobs - start);
        }
    }
    __aicore__ uint32_t remaining() const
    {
        uint32_t n = jobs - start > 32 ? jobs - start - 32 : 0;
        for (uint32_t m = bits; m; m &= m - 1) ++n;
        return n;
    }
};

struct TileRange : Window {
    uint32_t waves = 0, tail = 0;
#if MEGAMOEGRAD_DGRAD_CORES || (MEGAMOEGRAD_WIDE_DW && MEGAMOEGRAD_QPS == 32)
    uint32_t team = 0, member = 0;
    __aicore__ void partition(uint32_t n, uint32_t first, uint32_t count, uint32_t slot)
    {
        if (block_idx < first || block_idx >= first + count) return;
        team = count;
        member = (block_idx - first + slot * (n % count)) % count;
        init((n + count - 1 - member) / count);
    }
#endif
    __aicore__ void assign(const Quota& quota, uint32_t count, bool balanced, uint32_t workers)
    {
        if (!balanced) {
            split(count, workers);
            waves = jobs;
            return;
        }
        const uint32_t group = block_idx / 4;
        init(quota.count[group]);
        waves = jobs;
        uint32_t prefix = 0;
        for (uint32_t i = 0; i < 8; ++i) {
            if (i < group) prefix += quota.count[i];
            if (quota.count[i] < waves) waves = quota.count[i];
        }
        tail = waves * kGridGroups + (prefix - waves * group) * 4 + block_idx % 4;
    }
    __aicore__ uint32_t at(uint32_t mask, uint32_t workers) const
    {
        uint32_t i = index(mask);
#if MEGAMOEGRAD_DGRAD_CORES || (MEGAMOEGRAD_WIDE_DW && MEGAMOEGRAD_QPS == 32)
        if (team) return member + i * team;
#endif
        return i < waves ? uint32_t(block_idx) + i * workers : tail + (i - waves) * 4;
    }
};

enum class Op : uint32_t {
    C4 = timing::kDownWgrad,
    C3 = timing::kDownDgrad,
    Gate = timing::kRecompute,
    C5 = timing::kGateUpDgrad,
    C6 = timing::kGateUpWgrad
};
struct Tile {
    Op op;
    uint32_t m, n;
};

__aicore__ inline bool wide_wgrad(const Expert& e)
{
#if MEGAMOEGRAD_WIDE_DW
    return (!e.shared || MEGAMOEGRAD_WIDE_DW == 2) && e.h % B == 0 && e.width % B == 0;
#else
    return false;
#endif
}

struct CubeQueue {
    TileRange c4, c3, gate, c5, c6;
    bool initialized = false;

    __aicore__ bool pick(const Expert& e, Tile& tile, bool& finished, bool only_c3 = false)
    {
        const uint32_t rows = wide_wgrad(e) ? 2u : 1u;
        const uint32_t m1 = e.h / (128 * rows), m2 = e.width / (128 * rows), j = e.j, q = e.q;
#if MEGAMOEGRAD_DGRAD_CORES
        if (!initialized && (!e.shared || MEGAMOEGRAD_SHARED_TEAM)) {
            // Shared input gradients still use the full grid. Optional
            // shared Wgrad runs on the Wgrad team, freeing the first
            // Dgrad workers to start routed jobs as their inputs arrive.
            constexpr uint32_t d = MEGAMOEGRAD_DGRAD_CORES;
            const uint32_t producers = e.shared ? e.workers : d;
            if (e.dw2) c4.partition(m2 * q, d, e.workers - d, e.slot);
            c3.partition(e.blocks * j, 0, producers, e.slot);
            if (e.recompute) gate.partition(e.blocks * 2 * j, 0, producers, e.slot);
            c5.partition(e.blocks * q, 0, producers, e.slot);
            if (e.dw1) c6.partition(m1 * 2 * j, d, e.workers - d, e.slot);
            initialized = true;
        }
#endif
        if (!initialized) {
            const bool balanced = e.local == L && e.h == H && e.width == I && e.workers == kGridGroups &&
                                  e.blocks == (e.shared ? kSharedBlocks : kBalancedBlocks);
            const auto g = grid(e.slot);
#if MEGAMOEGRAD_WIDE_DW && MEGAMOEGRAD_QPS == 32
            // The 32-core reference quotas count 128-row Wgrad tiles.
            // Rotate the remainder of the 256-row grid across experts.
            if (wide_wgrad(e)) {
                if (e.dw2) c4.partition(m2 * q, 0, e.workers, e.slot);
                if (e.dw1) c6.partition(m1 * 2 * j, 0, e.workers, e.slot);
            } else
#endif
            {
                if (e.dw2) c4.assign(g.c4, m2 * q, balanced, e.workers);
                if (e.dw1) c6.assign(g.c6, m1 * 2 * j, balanced, e.workers);
            }
            c3.assign(g.c3, e.blocks * j, balanced, e.workers);
            if (e.recompute) gate.assign({}, e.blocks * 2 * j, false, e.workers);
            c5.assign(g.c5, e.blocks * q, balanced, e.workers);
            initialized = true;
        }
        finished = !(c4.bits | c3.bits | gate.bits | c5.bits | c6.bits);
        auto s = e.state;
        if (!only_c3 && c4.bits && load(&s->input) == e.blocks && load(&s->us) == e.blocks) {
            uint32_t i = c4.at(c4.bits, e.workers);
            c4.pop(c4.bits);
            tile = {Op::C4, (i / q) * rows, i % q};
            return true;
        }
        for (uint32_t op = 0; op < (only_c3 ? 1u : 3u); ++op) {
            auto& range = op == 0 ? c3 : op == 1 ? gate : c5;
#if MEGAMOEGRAD_EXPERT_PULL
            const auto packers = e.vectors;
#else
            const auto packers = e.workers;
#endif
            if (!range.bits || load(op == 0 ? &s->packed2 : op == 1 ? &s->transposed : &s->packed1) != packers)
                continue;
            uint32_t cols = op == 0 ? j : op == 1 ? 2 * j : q;
            for (uint32_t mask = range.bits; mask; mask &= mask - 1) {
                uint32_t i = range.at(mask, e.workers), b = i / cols;
                if (op == 2 ? load(&e.block[b].z) != j : load(&e.block[b].packed) != kPackShards) continue;
                range.pop(mask);
                tile = {op == 0 ? Op::C3 : op == 1 ? Op::Gate : Op::C5, b, i % cols};
                return true;
            }
        }
        if (!only_c3 && c6.bits && load(&s->input) == e.blocks) {
            for (uint32_t mask = c6.bits; mask; mask &= mask - 1) {
                const uint32_t i = c6.at(mask, e.workers);
                uint32_t m = i / 2 % m1, stripe = i / (2 * m1);
#if MEGAMOEGRAD_ROW_DW
                // Each set of 2*j tiles now closes an entire row. Rotate
                // the first column so a core can skip an unready Z stripe.
                if (wide_wgrad(e)) {
                    m = i / (2 * j);
                    stripe = (i / 2 + m) % j;
                }
#endif
                if (load(e.filled + stripe) != e.blocks) continue;
                c6.pop(mask);
                tile = {Op::C6, m * rows, stripe + (i % 2) * j};
                return true;
            }
        }
        return false;
    }
};

__aicore__ inline void retire(const Expert& e, Tile t)
{
#if MEGAMOEGRAD_FIX_ONLY
    if (!e.shared) {
        // Last MMAD and FIX are paired by unit flags. The per-tile
        // L1 and L0 release events already guard operand reuse.
        // Only publish after this core's GM store has completed.
        PipeEvent<PIPE_FIX, PIPE_S>{0}.notify();
        PipeEvent<PIPE_FIX, PIPE_S>{0}.wait();
        asc_sync_data_barrier(DSB_DDR);
    } else
#endif
    flush();
    if (t.op == Op::C3)
        asc_store_dev(e.done(t.m) + t.n, 1u);
    else if (t.op == Op::Gate)
        asc_store_dev(e.done(t.m) + e.j + t.n, 1u);
    else if (t.op == Op::C5 && !e.shared)
        asc_store_dev(e.done(t.m) + 3 * e.j + t.n, 1u);
    else if ((t.op == Op::C4 || t.op == Op::C6) && e.dw_done) {
        const uint32_t stride = t.op == Op::C4 ? e.q : 2 * e.j;
        auto done = e.dw_done + (t.op == Op::C4 ? 0 : 2 * e.j * e.q) + t.m * stride + t.n;
        asc_store_dev(done, 1u);
        if (wide_wgrad(e)) asc_store_dev(done + stride, 1u);
    }
}

}  // namespace deep_ep::mega_moe_grad::pipeline
