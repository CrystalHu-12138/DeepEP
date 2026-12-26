#pragma once

#include <layout/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad::sched {

// Slot -1 visits the optional shared expert before the physical slots.
// All blocks start on a token-scale boundary. Only the last K slice is padded.
struct ExpertCursor {
    int32_t slot;
    uint32_t begin = 0, offset = 0, num_rows = 0;

    __aicore__ bool advance(const Workspace& workspace, uint64_t base)
    {
        const auto& config = workspace.config;
        offset += num_rows;
        for (; slot < int32_t(2 * config.num_local_experts); ++slot, offset = 0) {
            const uint32_t first = slot < 0 ? 0 : workspace.expert_start.load(base, slot);
            const uint32_t end = slot < 0 ? config.num_tokens : workspace.expert_start.load(base, slot + 1);
            begin = first + offset;
            if (begin >= end) continue;
            num_rows = end - begin < layout::BLOCK_M ? end - begin : layout::BLOCK_M;
            return true;
        }
        return false;
    }
};

enum Task : uint32_t {
    kNone = 0,
    kGetPair = 1u,
    kPrefetchPair = 2u,
    kPutDp = 4u,
    kPutDx = 8u,
    kPutWeightGrad = 16u,
    kPackW2 = 1u << 5,
    kPackDy = 1u << 6,
    kPackDyTokens = 1u << 7,
    kPackXTokens = 1u << 8,
    kPackX = 1u << 9,
    kPackW1Transposed = 1u << 10,
    kActivationGrad = 1u << 11,
    kPackZ = 1u << 12,
    kPackW1 = 1u << 13,
    kPackUTokens = 1u << 14,
    kPackZTokens = 1u << 15,
    kAddDw1 = 1u << 16,
    kAddDw2 = 1u << 17,
    kDownDgrad = 1u << 18,
    kRecompute = 1u << 19,
    kGateUpDgrad = 1u << 20,
    kDownWgrad = 1u << 21,
    kGateUpWgrad = 1u << 22
};

// Every participant derives the same ready set from completed work.
// A bit remains pending until its producer pipeline and all groups join.
__aicore__ inline Task pick(uint32_t pending, Task task, uint32_t dependencies = 0)
{
    return (pending & task) && !(pending & dependencies) ? task : kNone;
}

struct ReadyTasks {
    Task comm, vector, cube;
    __aicore__ explicit ReadyTasks(uint32_t pending)
    {
        comm = pick(pending, kGetPair);
        if (!comm) comm = pick(pending, kPutDp, kActivationGrad);
        if (!comm) comm = pick(pending, kPutDx, kGateUpDgrad);
        if (!comm) comm = pick(pending, kPrefetchPair);
        if (!comm) comm = pick(pending, kPutWeightGrad, kDownWgrad | kGateUpWgrad | kAddDw1 | kAddDw2);

        cube = pick(pending, kDownDgrad, kPackDy | kPackW2);
        if (!cube) cube = pick(pending, kRecompute, kPackX | kPackW1Transposed);
        if (!cube) cube = pick(pending, kGateUpDgrad, kPackZ | kPackW1);
        if (!cube) cube = pick(pending, kDownWgrad, kPackDyTokens | kPackUTokens);
        if (!cube) cube = pick(pending, kGateUpWgrad, kPackXTokens | kPackZTokens);

        vector = pick(pending, kPackW2);
        if (!vector) vector = pick(pending, kPackDy, kGetPair);
        if (!vector) vector = pick(pending, kPackX, kGetPair);
        if (!vector) vector = pick(pending, kPackW1Transposed, kDownDgrad);
        if (!vector) vector = pick(pending, kActivationGrad, kDownDgrad | kRecompute);
        if (!vector) vector = pick(pending, kPackZ, kActivationGrad);
        if (!vector) vector = pick(pending, kPackW1, kDownDgrad | kRecompute);
        if (!vector) vector = pick(pending, kPackDyTokens, kGetPair);
        if (!vector) vector = pick(pending, kPackUTokens, kActivationGrad);
        if (!vector) vector = pick(pending, kPackXTokens, kGetPair);
        if (!vector) vector = pick(pending, kPackZTokens, kActivationGrad);
        if (!vector) vector = pick(pending, kAddDw2, kDownWgrad);
        if (!vector) vector = pick(pending, kAddDw1, kGateUpWgrad);
    }
};

struct ExpertTask {
    bool is_shared, is_replica;
    uint32_t intermediate_hidden, num_rows, pending;
    uint64_t pair, next_pair, gate, prob, dx, x;
    uint64_t w1, w2, sf1, sf2, dw1, dw2, dw1_out, dw2_out;

    __aicore__ ExpertTask(const KernelArgs& args, const Workspace& workspace, const LocalWorkspace& scratch,
                          const ExpertCursor& cursor, bool first_block, bool prefetch, uint32_t stage_idx)
    {
        const auto& config = workspace.config;
        const auto base = args.local_base();
        is_shared = cursor.slot < 0;
        is_replica = cursor.slot >= int32_t(config.num_local_experts);
        intermediate_hidden = is_shared ? config.shared_intermediate_hidden : config.intermediate_hidden;
        num_rows = cursor.num_rows;
        const uint64_t stage_bytes = layout::BLOCK_M * workspace.pair.stride_bytes;
        pair = is_shared ? workspace.pair.address(base, cursor.begin) : scratch.pairs + stage_idx * stage_bytes;
        next_pair = scratch.pairs + (stage_idx ^ 1) * stage_bytes;
        gate = is_shared ? args.shared_gate : args.gate;
        if (gate) gate += uint64_t(cursor.begin) * 2 * intermediate_hidden * sizeof(uint16_t);
        prob = is_shared ? 0 : (args.row_prob ? args.row_prob : scratch.probs) + cursor.begin * sizeof(float);
        const uint64_t offset = uint64_t(cursor.begin) * config.hidden;
        dx = is_shared ? scratch.shared_dx + offset * sizeof(float) : scratch.dx;
        x = is_shared ? args.x + offset * sizeof(uint16_t) : pair;
        w1 = is_shared ? args.shared_w1 : workspace.weights.address(base, cursor.slot);
        w2 = is_shared ? args.shared_w2 : w1 + workspace.expert.w2;
        sf1 = is_shared ? args.shared_sf1 : w1 + workspace.expert.sf1;
        sf2 = is_shared ? args.shared_sf2 : w1 + workspace.expert.sf2;

        // Later K slices accumulate into the same destination. Replica results
        // stay local until both weight gradients have consumed the final slice.
        const uint64_t dw2_bytes = uint64_t(config.hidden) * intermediate_hidden * sizeof(float);
        if (is_shared) {
            dw1_out = args.shared_dw1;
            dw2_out = args.shared_dw2;
        } else if (is_replica) {
            dw1_out = scratch.replica;
            dw2_out = scratch.replica + 2 * dw2_bytes;
        } else {
            dw1_out = args.dw1 + cursor.slot * 2 * dw2_bytes;
            dw2_out = args.dw2 + cursor.slot * dw2_bytes;
        }
        const bool accumulate = cursor.offset || (!is_replica && config.accumulate_weight_grad);
        dw1 = accumulate ? scratch.partial : dw1_out;
        dw2 = accumulate ? scratch.partial + 2 * dw2_bytes : dw2_out;
        pending = kPackDy | kPackW2 | kDownDgrad | kActivationGrad | kPackZ | kPackW1 | kGateUpDgrad;
        if (first_block && !is_shared) pending |= kGetPair;
        if (prefetch) pending |= kPrefetchPair;
        if (!is_shared) pending |= kPutDp | kPutDx;
        if (!gate) pending |= kPackX | kPackW1Transposed | kRecompute;
        if (dw1_out) pending |= kPackXTokens | kPackZTokens | kGateUpWgrad | (accumulate ? kAddDw1 : kNone);
        if (dw2_out) pending |= kPackDyTokens | kPackUTokens | kDownWgrad | (accumulate ? kAddDw2 : kNone);
        if (is_replica && cursor.begin + num_rows == workspace.expert_start.load(base, cursor.slot + 1))
            pending |= kPutWeightGrad;
    }
};

}  // namespace deep_ep::mega_moe_grad::sched

namespace deep_ep::mega_moe_grad::pipeline {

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

// Issue full waves across all cores, then distribute the remaining tiles
// in groups of four. For skewed inputs use the full, actual grid extent.
struct TileRange {
    uint32_t pending = 0, waves = 0, tail = 0;

    __aicore__ void init(const Quota& quota, uint32_t count, bool balanced, uint32_t workers)
    {
        const uint32_t core = block_idx, group = core / 4;
        uint32_t jobs = (count + workers - 1 - core) / workers;
        waves = jobs;
        if (balanced) {
            jobs = waves = quota.count[group];
            uint32_t prefix = 0;
            for (uint32_t i = 0; i < 8; ++i) {
                if (i < group) prefix += quota.count[i];
                if (quota.count[i] < waves) waves = quota.count[i];
            }
            tail = waves * kGridGroups + (prefix - waves * group) * 4 + core % 4;
        }
        pending = (1u << jobs) - 1;
    }

    __aicore__ uint32_t at(uint32_t bit, uint32_t workers) const
    {
        uint32_t i = __builtin_ctz(bit);
        return i < waves ? uint32_t(block_idx) + i * workers : tail + (i - waves) * 4;
    }
};

__aicore__ inline uint32_t all(uint32_t n)
{
    return n == 32 ? ~0u : (1u << n) - 1;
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

// AIV completion counters are integers. Sparse signals use a bit per
// block. Neither operation is used to accumulate a numerical result.
__aicore__ inline bool last(__gm__ uint32_t* count, uint32_t expected)
{
    return asc_atomic_add(count, 1u) + 1 == expected;
}
__aicore__ inline void publish(__gm__ uint32_t* p, uint32_t i)
{
    asc_atomic_or(p, 1u << i);
}

__aicore__ inline bool complete(__gm__ Columns* row)
{
    for (uint32_t i = 0; i < Q; ++i)
        if (!load(&row->done[i])) return false;
    return true;
}

// Private pending bits, one bit per job on this core. Readiness only
// changes the order of independent jobs, never the writer of an output.
struct Stripes {
    uint32_t first, pending, stride;

    __aicore__ Stripes(uint32_t count, uint32_t used, uint32_t workers) : stride(workers)
    {
        first = block_idx;
        pending = all((count + workers - 1 - first) / workers) & ~used;
    }

    __aicore__ uint32_t next()
    {
        const uint32_t i = __builtin_ctz(pending);
        pending &= pending - 1;
        return first + i * stride;
    }
};

enum class Op { C4, C3, C5, C6 };
struct Tile {
    Op op;
    uint32_t m, n;
};

struct CubeQueue {
    TileRange c4, c3, c5, c6;
    bool initialized = false;

    __aicore__ bool pick(const Expert& e, Tile& tile, bool& finished)
    {
        if (!initialized) {
            const bool balanced = e.workers == kGridGroups && e.blocks == (e.shared ? kSharedBlocks : kBalancedBlocks);
            const auto g = grid(e.slot);
            c4.init(g.c4, M2 * Q, balanced, e.workers);
            c3.init(g.c3, e.blocks * J, balanced, e.workers);
            c5.init(g.c5, e.blocks * Q, balanced, e.workers);
            c6.init(g.c6, M1 * 2 * J, balanced, e.workers);
            initialized = true;
        }
        finished = !(c4.pending | c3.pending | c5.pending | c6.pending);
        auto s = e.state;
        if (c4.pending && load(&s->input) == all(e.blocks) && load(&s->us) == all(e.blocks)) {
            uint32_t i = c4.at(c4.pending, e.workers);
            c4.pending &= c4.pending - 1;
            tile = {Op::C4, i / Q, i % Q};
            return true;
        }
        if (c3.pending && load(&s->packed2) == e.workers) {
            uint32_t ready = load(&s->input);
            for (uint32_t bits = c3.pending; bits; bits &= bits - 1) {
                uint32_t i = c3.at(bits, e.workers);
                if (ready & (1u << (i / J))) {
                    c3.pending ^= bits & -bits;
                    tile = {Op::C3, i / J, i % J};
                    return true;
                }
            }
        }
        if (c5.pending && load(&s->packed1) == e.workers) {
            for (uint32_t bits = c5.pending; bits; bits &= bits - 1) {
                uint32_t i = c5.at(bits, e.workers);
                if (load(&s->block[i / Q].z) == all(J)) {
                    c5.pending ^= bits & -bits;
                    tile = {Op::C5, i / Q, i % Q};
                    return true;
                }
            }
        }
        for (uint32_t bits = c6.pending; bits; bits &= bits - 1) {
            uint32_t i = c6.at(bits, e.workers), j = i / (2 * M1);
            if (load(&s->filled[j]) == all(e.blocks)) {
                c6.pending ^= bits & -bits;
                tile = {Op::C6, i / 2 % M1, j + (i % 2) * J};
                return true;
            }
        }
        return false;
    }
};

__aicore__ inline void retire(const Expert& e, Tile t)
{
    auto s = e.state;
    flush();
    if (t.op == Op::C3)
        asc_store_dev(&s->block[t.m].du[t.n], 1u);
    else if (t.op == Op::C5 && !e.shared)
        asc_store_dev(&s->block[t.m].dx.done[t.n], 1u);
    else if (t.op == Op::C4 && e.replica)
        asc_store_dev(&s->dw2[t.m].done[t.n], 1u);
    else if (t.op == Op::C6 && e.replica)
        asc_store_dev(&s->dw1[t.m].done[t.n], 1u);
}

}  // namespace deep_ep::mega_moe_grad::pipeline
