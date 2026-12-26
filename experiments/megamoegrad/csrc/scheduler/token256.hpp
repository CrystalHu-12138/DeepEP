#pragma once

#include <ascend/ep32_grid.hpp>

namespace deep_ep::mega_moe_grad::token256 {

__aicore__ inline uint32_t all(uint32_t n) { return n == 32 ? ~0u : (1u << n) - 1; }
__aicore__ inline uint32_t load(__gm__ uint32_t* p) { return asc_load_dev(p); }

__aicore__ inline void flush() {
    asc_sync();
    asc_sync_data_barrier(DSB_DDR);
}

// AIV completion counters are integers. Sparse signals use a bit per
// block. Neither operation is used to accumulate a numerical result.
__aicore__ inline bool last(__gm__ uint32_t* count, uint32_t expected) { return asc_atomic_add(count, 1u) + 1 == expected; }
__aicore__ inline void publish(__gm__ uint32_t* p, uint32_t i) { asc_atomic_or(p, 1u << i); }

__aicore__ inline bool complete(__gm__ Columns* row) {
    for (uint32_t i = 0; i < Q; ++i)
        if (!load(&row->done[i]))
            return false;
    return true;
}

// Private pending bits, one bit per job on this core. Readiness only
// changes the order of independent jobs, never the writer of an output.
struct Stripes {
    uint32_t first, pending;

    __aicore__ Stripes(uint32_t count, uint32_t used) {
        first = block_idx;
        pending = all((count + P - 1 - first) / P) & ~used;
    }

    __aicore__ uint32_t next() {
        const uint32_t i = __builtin_ctz(pending);
        pending &= pending - 1;
        return first + i * P;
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

    __aicore__ bool pick(const Expert& e, Tile& tile, bool& finished) {
        if (!initialized) {
            const bool balanced = e.shared || e.blocks == kBalancedBlocks;
            const auto g = grid(e.slot);
            c4.init(g.c4, M2 * Q, balanced);
            c3.init(g.c3, e.blocks * J, balanced);
            c5.init(g.c5, e.blocks * Q, balanced);
            c6.init(g.c6, M1 * 2 * J, balanced);
            initialized = true;
        }
        finished = !(c4.pending | c3.pending | c5.pending | c6.pending);
        auto s = e.state;
        if (c4.pending && load(&s->input) == all(e.blocks) && load(&s->us) == all(e.blocks)) {
            uint32_t i = c4.at(c4.pending);
            c4.pending &= c4.pending - 1;
            tile = {Op::C4, i / Q, i % Q};
            return true;
        }
        if (c3.pending && load(&s->packed2) == P) {
            uint32_t ready = load(&s->input);
            for (uint32_t bits = c3.pending; bits; bits &= bits - 1) {
                uint32_t i = c3.at(bits);
                if (ready & (1u << (i / J))) {
                    c3.pending ^= bits & -bits;
                    tile = {Op::C3, i / J, i % J};
                    return true;
                }
            }
        }
        if (c5.pending && load(&s->packed1) == P) {
            for (uint32_t bits = c5.pending; bits; bits &= bits - 1) {
                uint32_t i = c5.at(bits);
                if (load(&s->block[i / Q].z) == all(J)) {
                    c5.pending ^= bits & -bits;
                    tile = {Op::C5, i / Q, i % Q};
                    return true;
                }
            }
        }
        for (uint32_t bits = c6.pending; bits; bits &= bits - 1) {
            uint32_t i = c6.at(bits), j = i / (2 * M1);
            if (load(&s->filled[j]) == all(e.blocks)) {
                c6.pending ^= bits & -bits;
                tile = {Op::C6, i / 2 % M1, j + (i % 2) * J};
                return true;
            }
        }
        return false;
    }
};

__aicore__ inline void retire(const Expert& e, Tile t) {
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

} // namespace deep_ep::mega_moe_grad::token256
