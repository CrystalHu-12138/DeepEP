#pragma once
#include "transfer.hpp"
#include "vector.hpp"

namespace megamoegrad {
// Forward already grouped the rows. Locate each run directly without
// sorting, exchanging counts or reading any routing data back to the host.
__simt_callee__ __aicore__ inline unsigned lowerBound(__gm__ Row* rows, unsigned n, unsigned slot)
{
    unsigned lo = 0;
    while (lo < n) {
        unsigned m = lo + (n - lo) / 2;
        if (rows[m].slot < slot) lo = m + 1;
        else n = m;
    }
    return lo;
}

__simt_vf__ __aicore__ __launch_bounds__(threads)
void findRuns(__gm__ Row* rows, __gm__ int32_t* plan, __gm__ unsigned* starts, __gm__ unsigned* requests,
              __gm__ unsigned* error, unsigned n, unsigned local, unsigned rank, unsigned world,
              unsigned core, unsigned cores, __gm__ unsigned* visited, unsigned capacity)
{
    for (unsigned t = core * threads + threadIdx.x; t < world * capacity; t += threads * cores)
        visited[t] = 0;
    for (unsigned s = core * threads + threadIdx.x; s <= 2 * local; s += threads * cores) {
        unsigned begin = lowerBound(rows, n, s);
        starts[s] = begin;
        if (s < local || s == 2 * local) continue;
        unsigned j = s - local;
        int g = plan ? plan[rank * local + j] : -1;
        bool active = begin < n && rows[begin].slot == s;
        bool invalid = g < -1 || (active && g == -1);
        if (g >= 0) {
            invalid |= unsigned(g) >= world * local || unsigned(g) / local == rank;
            for (unsigned k = 0; k < j; ++k) invalid |= plan[rank * local + k] == g;
        }
        if (invalid) asc_atomic_or(error, 2u);
        requests[j] = active && !invalid ? unsigned(g) + 1 : 0;
    }
}

__simt_vf__ __aicore__ __launch_bounds__(threads)
void bindRows(__gm__ Row* rows, __gm__ float* prob, __gm__ float* aligned,
              __gm__ unsigned* lengths, __gm__ unsigned* error, unsigned n, unsigned local,
              unsigned topk, unsigned world, unsigned core, unsigned cores,
              __gm__ unsigned* visited, unsigned capacity)
{
    for (unsigned i = core * threads + threadIdx.x; i < n; i += cores * threads) {
        auto& r = rows[i];
        if (r.slot >= 2 * local || (i && r.slot < rows[i-1].slot) ||
            r.src >= world || r.token >= lengths[r.src] || r.lane >= topk) {
            asc_atomic_or(error, 1u);
        } else {
            unsigned bit = 1u << r.lane;
            if (asc_atomic_or(visited + r.src * capacity + r.token, bit) & bit)
                asc_atomic_or(error, 8u);
            if (aligned) aligned[i] = prob[uint64_t(r.token) * topk + r.lane];
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(threads)
void zeroEmpty(__gm__ unsigned* starts, __gm__ float* w1, __gm__ float* w2, unsigned slots,
               uint64_t elements, unsigned core, unsigned cores)
{
    for (unsigned s = 0; s < slots; ++s) {
        if (starts && starts[s] != starts[s + 1]) continue;
        for (uint64_t j = core * threads + threadIdx.x; j < elements; j += cores * threads) {
            uint64_t i = s * elements + j;
            if (w1) w1[2*i] = w1[2*i + 1] = 0;
            if (w2) w2[i] = 0;
        }
    }
}

__aicore__ inline bool prepare(const Args& a, const Layout& l, const Scratch& w)
{
    Addr base = a.peers[a.rank];
    unsigned core = block_idx;
    if ASC_IS_AIV {
        if (!core && !asc_get_sub_block_id()) {
            store(base + Layout::status, 0);
            store(base + Layout::tokens, a.tokens);
            store(base + Layout::error, 0);
        }
    }
    join();
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            asc_vf_call<findRuns>(cce::dim3(threads), ptr<Row>(a.rows), ptr<int32_t>(a.plan),
                ptr<unsigned>(base + l.starts), ptr<unsigned>(base + l.requests),
                ptr<unsigned>(base + Layout::error), a.count, a.local, a.rank, a.world, core, a.cores,
                ptr<unsigned>(w.pairs), a.capacity);
            asc_vf_call<clearReturns>(cce::dim3(threads), ptr<float>(base + l.dx), ptr<float>(base + l.dp),
                uint64_t(a.tokens) * a.topk, a.h, core, a.cores);
        }
    }
    if (!rendezvous(a)) return false;
    if ASC_IS_AIV {
        if (!asc_get_sub_block_id()) {
            distribute(a, l);
        } else {
            asc_vf_call<makePair>(cce::dim3(threads), ptr<uint16_t>(a.x), ptr<uint16_t>(a.dy),
                ptr<uint8_t>(base + l.pair), a.tokens, a.h, unsigned(l.pitch), core, a.cores);
        }
    }
    join();
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            asc_vf_call<bindRows>(cce::dim3(threads), ptr<Row>(a.rows), ptr<float>(a.prob),
                ptr<float>(a.rowProb ? 0 : w.probs), ptr<unsigned>(base + Layout::lengths),
                ptr<unsigned>(base + Layout::error), a.count, a.local, a.topk, a.world, core, a.cores,
                ptr<unsigned>(w.pairs), a.capacity);
        }
    }
    // All ranks take the same error path before any address derived from a row is used.
    if (!rendezvous(a)) return false;
    if ASC_IS_AIV {
        if (!core && !asc_get_sub_block_id()) {
            unsigned status = 0;
            for (unsigned p = 0; p < a.world; ++p) status |= load(a.peers[p] + Layout::error);
            store(base + Layout::status, status);
        }
    }
    join();
    if (load(base + Layout::status)) return false;
    if ASC_IS_AIV {
        if (!a.accumulate && asc_get_sub_block_id()) {
            asc_vf_call<zeroEmpty>(cce::dim3(threads), ptr<unsigned>(base + l.starts),
                ptr<float>(a.dw1), ptr<float>(a.dw2), a.local, uint64_t(a.h) * a.i, core, a.cores);
            if (a.shared && !a.tokens)
                asc_vf_call<zeroEmpty>(cce::dim3(threads), ptr<unsigned>(0), ptr<float>(a.sdw1),
                    ptr<float>(a.sdw2), 1u, uint64_t(a.h) * a.shared, core, a.cores);
        }
    }
    return true;
}
} // namespace megamoegrad
