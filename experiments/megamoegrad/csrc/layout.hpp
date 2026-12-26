#pragma once
#include <cstdint>
#include "c_api/asc_simd.h"

namespace megamoegrad {

constexpr unsigned MAX_RANKS = 64, CHUNK = 512;
using Addr = uint64_t;

// Only tensor addresses, topology and shape/configuration scalars cross the ABI.
struct Args {
    Addr x, dy, dx, dp, dw1, dw2, rows, rowProb, prob, plan, gate, sharedGate;
    Addr sw1, sw2, ss1, ss2, sdw1, sdw2, scratch;
    Addr peers[MAX_RANKS];
    unsigned h, i, local, capacity, topk, returns, rank, world, cores;
    unsigned tokens, count, shared, accumulate;
    float limit;
};
static_assert(sizeof(Args) == 720);

template<class T>
__aicore__ inline __gm__ T* ptr(Addr p) { return reinterpret_cast<__gm__ T*>(p); }
__aicore__ inline unsigned load(Addr p) { return asc_load_dev(ptr<unsigned>(p)); }
__aicore__ inline void store(Addr p, unsigned v) { asc_store_dev(ptr<unsigned>(p), v); }
__aicore__ inline uint64_t alignUp(uint64_t n, unsigned a = 512) { return (n + a - 1) & ~(uint64_t(a) - 1); }
__aicore__ inline uint64_t mx(uint64_t n) { return n + n / 32; }

// Byte offsets relative to each rank's symmetric allocation. The first
// cache lines hold persistent peer generations and per-launch control.
struct Layout {
    static constexpr Addr status = 512, error = 544, incoming = 576, tokens = 608;
    static constexpr Addr lengths = 768, weights = 1024;
    Addr w2, sf1, sf2, stride, pair, pitch, dx, dp, dw, grad, starts, requests, targets, homes;

    __aicore__ explicit Layout(const Args& a)
    {
        uint64_t n = uint64_t(a.h) * a.i;
        w2 = alignUp(2 * n);
        sf1 = w2 + alignUp(n);
        sf2 = sf1 + alignUp(2 * n / 32);
        stride = sf2 + alignUp(n / 32);
        pair = weights + 2 * a.local * stride;
        pitch = alignUp(2 * mx(a.h), 32);
        dx = pair + alignUp(a.capacity * pitch);
        uint64_t routes = uint64_t(a.capacity) * a.topk;
        dp = dx + alignUp(routes * a.h * 4);
        dw = dp + alignUp(routes * 32);
        grad = 12 * n;
        starts = dw + a.returns * grad;
        requests = starts + alignUp((2 * a.local + 1) * 4);
        targets = requests + alignUp(a.local * 4);
        homes = targets + alignUp(a.local * 4);
    }
};

// Single reuse arena. Two A12 banks decouple GET from compute. W2, W1^T
// and W1 occupy the same bank at disjoint points of the device dependency graph.
struct Scratch {
    Addr pairs, weight, d, ds, xh, xs, us, zh, zs, gate, du, u, z, dx, dp;
    Addr sharedDx, partial, replica, probs;
    __aicore__ Scratch(const Args& a, const Layout& l)
    {
        uint64_t width = a.i > a.shared ? a.i : a.shared;
        uint64_t x = CHUNK * uint64_t(a.h), y = CHUNK * width, w = a.h * width;
        pairs = a.scratch;
        weight = pairs + 2 * CHUNK * l.pitch;
        d = weight + mx(2 * w);
        ds = d + mx(x);
        xh = ds + mx(x);
        xs = xh + mx(x);
        us = xs + mx(x);
        zh = us + mx(y);
        zs = zh + mx(2 * y);
        gate = zs + mx(2 * y);
        du = gate + 8 * y;
        u = du + 4 * y;
        z = u + 4 * y;
        dx = z + 8 * y;
        dp = dx + 4 * x;
        sharedDx = dp + CHUNK * 32;
        partial = sharedDx + (a.shared ? alignUp(a.tokens, 64) * a.h * 4 : 0);
        replica = partial + 12 * w;
        probs = replica + (a.world > 1 ? l.grad : 0);
        // During binding, the pair arena holds a temporary per-token lane mask.
        Addr masksEnd = pairs + 4ull * a.capacity * a.world;
        if (probs < masksEnd) probs = masksEnd;
    }
};

struct Row { unsigned slot, src, token, lane; };

__aicore__ inline void join()
{
    asc_sync();
    if ASC_IS_AIC {
        asc_sync_block_arrive(PIPE_FIX, 0);
        asc_sync_block_wait(PIPE_S, 1);
    }
    if ASC_IS_AIV {
        asc_sync_block_wait(PIPE_S, 0);
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_inter_arrive(PIPE_MTE3, 2);
        asc_sync_inter_wait(PIPE_S, 2);
        asc_sync_block_arrive(PIPE_MTE3, 1);
    }
}
} // namespace megamoegrad
