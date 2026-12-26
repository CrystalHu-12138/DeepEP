#pragma once
#include "metadata.hpp"
#include "gemm.hpp"

namespace megamoegrad {

// Each block starts on a token-scale boundary. Only the final K slice
// needs padding. Slot -1 denotes the optional local shared expert.
struct Block {
    int slot;
    unsigned begin, offset, rows;
    __aicore__ inline bool next(const Args& a, const Layout& l)
    {
        offset += rows;
        Addr starts = a.peers[a.rank] + l.starts;
        for (; slot < int(2 * a.local); ++slot, offset = 0) {
            unsigned first = slot < 0 ? 0 : load(starts + 4 * slot);
            unsigned end = slot < 0 ? a.tokens : load(starts + 4 * (slot + 1));
            begin = first + offset;
            if (begin >= end) continue;
            rows = end - begin < CHUNK ? end - begin : CHUNK;
            return true;
        }
        return false;
    }
};

enum Task : unsigned {
    GET = 1u, PREFETCH = 2u, A5 = 4u, A7 = 8u, A68 = 16u,
    W22 = 1u<<5, D = 1u<<6, DS = 1u<<7, XS = 1u<<8, XH = 1u<<9,
    W1T = 1u<<10, ACT = 1u<<11, ZH = 1u<<12, W11 = 1u<<13, US = 1u<<14,
    ZS = 1u<<15, ADD1 = 1u<<16, ADD2 = 1u<<17,
    C3 = 1u<<18, RECOMPUTE = 1u<<19, C5 = 1u<<20, C4 = 1u<<21, C6 = 1u<<22
};

// Every participant derives the same ready set from completed work.
// A bit remains pending until its producer pipeline and all groups join.
__aicore__ inline unsigned pick(unsigned pending, unsigned task, unsigned deps = 0)
{
    return (pending & task) && !(pending & deps) ? task : 0;
}

struct Issue {
    unsigned comm, vec, cube;
    __aicore__ explicit Issue(unsigned p)
    {
        comm = pick(p, GET);
        if (!comm) comm = pick(p, A5, ACT);
        if (!comm) comm = pick(p, A7, C5);
        if (!comm) comm = pick(p, PREFETCH);
        if (!comm) comm = pick(p, A68, C4 | C6 | ADD1 | ADD2);

        cube = pick(p, C3, D | W22);
        if (!cube) cube = pick(p, RECOMPUTE, XH | W1T);
        if (!cube) cube = pick(p, C5, ZH | W11);
        if (!cube) cube = pick(p, C4, DS | US);
        if (!cube) cube = pick(p, C6, XS | ZS);

        vec = pick(p, W22);
        if (!vec) vec = pick(p, D, GET);
        if (!vec) vec = pick(p, XH, GET);
        if (!vec) vec = pick(p, W1T, C3);
        if (!vec) vec = pick(p, ACT, C3 | RECOMPUTE);
        if (!vec) vec = pick(p, ZH, ACT);
        if (!vec) vec = pick(p, W11, C3 | RECOMPUTE);
        if (!vec) vec = pick(p, DS, GET);
        if (!vec) vec = pick(p, US, ACT);
        if (!vec) vec = pick(p, XS, GET);
        if (!vec) vec = pick(p, ZS, ACT);
        if (!vec) vec = pick(p, ADD2, C4);
        if (!vec) vec = pick(p, ADD1, C6);
    }
};

struct Expert {
    bool shared, replica;
    unsigned mid, rows, m, k, pending;
    Addr pair, nextPair, gate, prob, dx, first, second, dw1, dw2, w1, w2, sf1, sf2, x;

    __aicore__ Expert(const Args& a, const Layout& l, const Scratch& w, const Block& b,
                       bool initial, bool more, unsigned bank)
    {
        Addr base = a.peers[a.rank];
        shared = b.slot < 0;
        replica = b.slot >= int(a.local);
        mid = shared ? a.shared : a.i;
        rows = b.rows;
        m = alignUp(rows, 64);
        k = alignUp(rows, 128);
        pair = shared ? base + l.pair + b.begin * l.pitch : w.pairs + bank * CHUNK * l.pitch;
        nextPair = w.pairs + (bank ^ 1) * CHUNK * l.pitch;
        gate = shared ? a.sharedGate : a.gate;
        if (gate) gate += uint64_t(b.begin) * 4 * mid;
        prob = shared ? 0 : (a.rowProb ? a.rowProb : w.probs) + uint64_t(b.begin) * 4;
        dx = shared ? w.sharedDx + uint64_t(b.begin) * a.h * 4 : w.dx;
        x = shared ? a.x + uint64_t(b.begin) * a.h * 2 : pair;
        w1 = shared ? a.sw1 : base + Layout::weights + b.slot * l.stride;
        w2 = shared ? a.sw2 : w1 + l.w2;
        sf1 = shared ? a.ss1 : w1 + l.sf1;
        sf2 = shared ? a.ss2 : w1 + l.sf2;

        uint64_t size = uint64_t(a.h) * mid * 4;
        first = shared ? a.sdw1 : replica ? w.replica : a.dw1 + b.slot * 2 * size;
        second = shared ? a.sdw2 : replica ? w.replica + 2 * size : a.dw2 + b.slot * size;
        bool add = b.offset || (!replica && a.accumulate);
        dw1 = add ? w.partial : first;
        dw2 = add ? w.partial + 2 * size : second;
        pending = D | W22 | C3 | ACT | ZH | W11 | C5;
        if (initial && !shared) pending |= GET;
        if (more) pending |= PREFETCH;
        if (!shared) pending |= A5 | A7;
        if (!gate) pending |= XH | W1T | RECOMPUTE;
        if (first) pending |= XS | ZS | C6 | (add ? ADD1 : 0u);
        if (second) pending |= DS | US | C4 | (add ? ADD2 : 0u);
        if (replica && b.begin + rows == load(base + l.starts + (b.slot + 1) * 4)) pending |= A68;
    }
};

__aicore__ inline void communicate(unsigned task, const Args& a, const Layout& l, const Scratch& w,
                                  const Block& b, const Block& next, const Expert& e)
{
    switch (task) {
        case GET: transfer(a, l, GET_PAIR, 0, e.pair, l.pitch, b.begin, b.rows); break;
        case PREFETCH: transfer(a, l, GET_PAIR, 0, e.nextPair, l.pitch, next.begin, next.rows); break;
        case A5: transfer(a, l, PUT_DP, w.dp, 0, 32, b.begin, b.rows); break;
        case A7: transfer(a, l, PUT_DX, e.dx, 0, a.h * 4, b.begin, b.rows); break;
        case A68: {
            unsigned j = b.slot - a.local;
            Addr self = a.peers[a.rank];
            unsigned owner = (load(self + l.requests + 4 * j) - 1) / a.local;
            unsigned idx = load(self + l.targets + 4 * j);
            transfer(a, l, WINDOW, w.replica, a.peers[owner] + l.dw + idx * l.grad, l.grad);
            break;
        }
    }
}

__aicore__ inline void matrix(unsigned task, const Args& a, const Scratch& w, const Expert& e)
{
    unsigned h = a.h, i = e.mid;
    switch (task) {
        case C3: gemm<DX>(ptr<uint8_t>(w.d), ptr<uint8_t>(w.weight), ptr<float>(w.du), e.m, i, h, a.cores); break;
        case RECOMPUTE: gemm<DX>(ptr<uint8_t>(w.xh), ptr<uint8_t>(w.weight), ptr<float>(w.gate), e.m, 2*i, h, a.cores); break;
        case C5: gemm<DX>(ptr<uint8_t>(w.zh), ptr<uint8_t>(w.weight), ptr<float>(e.dx), e.m, h, 2*i, a.cores); break;
        case C4: gemm<DW>(ptr<uint8_t>(w.us), ptr<uint8_t>(w.ds), ptr<float>(e.dw2), i, h, e.k, a.cores); break;
        case C6: gemm<DW>(ptr<uint8_t>(w.xs), ptr<uint8_t>(w.zs), ptr<float>(e.dw1), h, 2*i, e.k, a.cores); break;
    }
}

__aicore__ inline void vectorTask(unsigned task, const Args& a, const Layout& l, const Scratch& w, const Expert& e)
{
    unsigned core = block_idx, h = a.h, i = e.mid;
    auto lanes = cce::dim3(threads);
    Addr dy = e.pair + mx(h);
    Addr src = 0, sf = 0, dst = w.weight;
    unsigned fmt = F32, lines = e.rows, depth = h, tile = DX_M;
    bool dw = false;
    switch (task) {
        case W22: src = e.w2; sf = e.sf2; lines = i; tile = TILE_N; fmt = sf ? WEIGHT : BF16; break;
        case D: src = dy; dst = w.d; fmt = PAIR; break;
        case XH: src = e.pair; dst = w.xh; fmt = PAIR; break;
        case W1T: src = e.w1; sf = e.sf1; lines = 2*i; tile = TILE_N; fmt = sf ? TRANSPOSE_WEIGHT : TRANSPOSE_BF16; break;
        case W11: src = e.w1; sf = e.sf1; lines = h; depth = 2*i; tile = TILE_N; fmt = sf ? WEIGHT : BF16; break;
        case ZH: src = w.z; dst = w.zh; depth = 2*i; break;
        case DS: src = dy; dst = w.ds; fmt = PAIR; dw = true; lines = h; tile = TILE_N; break;
        case XS: src = e.x; dst = w.xs; fmt = e.shared ? BF16 : PAIR; dw = true; lines = h; tile = DW_M; break;
        case US: src = w.u; dst = w.us; dw = true; lines = i; tile = DW_M; break;
        case ZS: src = w.z; dst = w.zs; dw = true; lines = 2*i; tile = TILE_N; break;
        case ACT:
            asc_vf_call<activate>(lanes, ptr<uint16_t>(e.gate), ptr<float>(w.gate), ptr<float>(w.du),
                ptr<float>(e.prob), ptr<float>(e.second ? w.u : 0), ptr<float>(w.z), ptr<float>(e.shared ? 0 : w.dp),
                e.rows, i, a.limit, core, a.cores);
            return;
        case ADD1: addWeight(ptr<float>(e.first), ptr<float>(e.dw1), uint64_t(h) * 2 * i, core, a.cores); return;
        case ADD2: addWeight(ptr<float>(e.second), ptr<float>(e.dw2), uint64_t(h) * i, core, a.cores); return;
        default: return;
    }
    if (dw)
        asc_vf_call<pack<true>>(lanes, ptr<uint8_t>(src), ptr<uint8_t>(sf), ptr<uint8_t>(dst),
                               fmt, lines, e.rows, unsigned(l.pitch), tile, core, a.cores);
    else
        asc_vf_call<pack<false>>(lanes, ptr<uint8_t>(src), ptr<uint8_t>(sf), ptr<uint8_t>(dst),
                                fmt, lines, depth, unsigned(l.pitch), tile, core, a.cores);
}

__aicore__ inline void schedule(const Args& a, const Layout& l, const Scratch& w)
{
    Block b{a.shared ? -1 : 0, 0, 0, 0};
    bool initial = true;
    unsigned bank = 0;
    if (!b.next(a, l)) return;
    for (;;) {
        Block next = b;
        bool more = next.next(a, l);
        Expert e(a, l, w, b, initial, more && next.slot >= 0, bank);
        while (e.pending) {
            Issue issue(e.pending);
            if ASC_IS_AIC {
                matrix(issue.cube, a, w, e);
            }
            if ASC_IS_AIV {
                if (asc_get_sub_block_id()) vectorTask(issue.vec, a, l, w, e);
                else communicate(issue.comm, a, l, w, b, next, e);
            }
            join();
            e.pending &= ~(issue.cube | issue.vec | issue.comm);
        }
        if (!more) break;
        bank ^= 1;
        initial = false;
        b = next;
    }
}
} // namespace megamoegrad
