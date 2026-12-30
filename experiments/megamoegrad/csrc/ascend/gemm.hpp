#pragma once

#include <ascend/cube.hpp>
#include <scheduler/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad {

#ifndef MEGAMOEGRAD_L1_SLOTS
#define MEGAMOEGRAD_L1_SLOTS 4
#endif

// Each physical slot holds one K=128 step. Paired fetch keeps two
// contiguous A steps followed by two contiguous B steps per L1 event.
// The L1 events use IDs 2..7. L0A/B keep their own two-slot pipeline.
constexpr uint32_t kL1Slots = MEGAMOEGRAD_L1_SLOTS;
static_assert(kL1Slots >= 2 && kL1Slots <= 6);
static_assert(kL1Full.base + kL1Slots <= 8 && kL1Empty.base + kL1Slots <= 8);
#if MEGAMOEGRAD_PAIR_K
constexpr uint32_t kKSteps = 2;
#else
constexpr uint32_t kKSteps = 1;
#endif
constexpr uint32_t kFetchSlots = kL1Slots / kKSteps;
static_assert(kFetchSlots * kKSteps == kL1Slots);

template <Grad G>
struct L1Pipeline {
    static constexpr uint32_t M = kTileM<G>, N = TILE_N, K = TILE_K;
    static constexpr uint32_t A = M * (K + K / 32), B = N * (K + K / 32);
    static_assert(A % 32 == 0 && B % 32 == 0);
    static_assert(kL1Slots * (A + B) <= 512 * 1024);

    __gm__ uint8_t *lhs, *rhs;

    __aicore__ static __cbuf__ uint8_t* base(uint32_t slot)
    {
        return reinterpret_cast<__cbuf__ uint8_t*>(slot * kKSteps * (A + B));
    }

    __aicore__ void load(uint32_t slot, uint32_t step, uint64_t panel_stride)
    {
        // A 256-row DW panel holds two adjacent K=128 slices of each operand.
        const uint32_t physical = step * kKSteps;
        const uint64_t panel = physical / 2 * panel_stride;
        const uint32_t inner = panel_stride ? physical % 2 : physical;
        auto dst = base(slot);
        // GM2L1 burst lengths count 32-byte blocks. All offsets are bytes.
        asc_copy_gm2l1(dst, lhs + panel + inner * A, 1, kKSteps * A / 32, static_cast<asc_channel_pad_mode>(0), 0, 0);
        asc_copy_gm2l1(dst + kKSteps * A, rhs + panel + inner * B, 1, kKSteps * B / 32, static_cast<asc_channel_pad_mode>(0), 0, 0);
        kL1Full.notify(slot);
    }

    __aicore__ void consume(Cube& cube, uint32_t slot, __gm__ float* dst, uint32_t cols, bool first, bool last, uint32_t bank = 0)
    {
        auto ptr = base(slot);
        kL1Full.wait(slot);
        #pragma unroll
        for (uint32_t i = 0; i < kKSteps; ++i) {
            auto a = ptr + i * A;
            auto b = ptr + kKSteps * A + i * B;
            MxScale sf{reinterpret_cast<__cbuf__ fp8_e8m0_t*>(a + M * K),
                       reinterpret_cast<__cbuf__ fp8_e8m0_t*>(b + N * K)};
            cube.matmul_mx<G>(reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(a),
                              reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(b), sf, dst, cols,
                              first && i == 0, last && i + 1 == kKSteps, bank);
        }
        // MTE1 has read both operands and both scales before MTE2 can refill.
        kL1Empty.notify(slot);
    }
};

// The queue owns output tile selection. Prefetch only this tile's K chain.
template <Grad G>
__aicore__ inline void gemm(__gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ float* out, uint32_t cols, uint32_t depth,
                            uint64_t panel_stride = 0, uint32_t bank = 0)
{
    const uint32_t steps = depth / (kKSteps * TILE_K);
    Cube cube;
    cube_config::refresh_mmad();
    cube_config::refresh_fixpipe();
    cube.init();
    L1Pipeline<G> fetch{a, b};
#if MEGAMOEGRAD_UNROLL_RING
    // A full turn gives each transfer a constant event ID and L1 address.
    // The last turn consumes the prefetched operands without refilling.
    if (steps >= kFetchSlots && steps % kFetchSlots == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < kFetchSlots; ++i) fetch.load(i, i, panel_stride);
        for (uint32_t k = 0; k < steps - kFetchSlots; k += kFetchSlots) {
            #pragma unroll
            for (uint32_t i = 0; i < kFetchSlots; ++i) {
                fetch.consume(cube, i, out, cols, k + i == 0, false, bank);
                kL1Empty.wait(i);
                fetch.load(i, k + kFetchSlots + i, panel_stride);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < kFetchSlots; ++i)
            fetch.consume(cube, i, out, cols, steps == kFetchSlots && i == 0, i + 1 == kFetchSlots, bank);
        #pragma unroll
        for (uint32_t i = 0; i < kFetchSlots; ++i) kL1Empty.wait(i);
        cube.drain();
        return;
    }
#endif
    const uint32_t active = steps < kFetchSlots ? steps : kFetchSlots;
    for (uint32_t i = 0; i < active; ++i) fetch.load(i, i, panel_stride);
    for (uint32_t k = 0, slot = 0; k < steps; ++k) {
        fetch.consume(cube, slot, out, cols, k == 0, k + 1 == steps, bank);
        if (k + kFetchSlots < steps) {
            kL1Empty.wait(slot);
            fetch.load(slot, k + kFetchSlots, panel_stride);
        }
        slot = slot + 1 == kFetchSlots ? 0 : slot + 1;
    }
    for (uint32_t i = 0; i < active; ++i) kL1Empty.wait(i);
    cube.drain();
}
}  // namespace deep_ep::mega_moe_grad

namespace deep_ep::mega_moe_grad::pipeline {

static_assert(kTileM<DX256> == B && DW_M == 128 && TILE_N == B && 2 * TILE_K == B);

// Successive Wgrad operations can alternate L0C halves. Full-width
// Dgrad uses a FIX -> M dependency before any overlapping L0C write.
struct PendingFix {
#if MEGAMOEGRAD_FIX_PAIR
    __gm__ uint32_t* ready = nullptr;
    uint32_t bank = 0, slot = 0, row = 0, column = 0;
    bool dgrad = false;
#if MEGAMOEGRAD_WIDE_DW
    uint32_t second = 0;
#endif
#endif
    template <typename Timer>
    __aicore__ inline void finish(Timer& timer)
    {
#if MEGAMOEGRAD_FIX_PAIR
        if (!ready) return;
        timer.begin();
        PipeEvent<PIPE_FIX, PIPE_S>{0}.wait(bank);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(ready, 1u);
#if MEGAMOEGRAD_WIDE_DW
        if (second) asc_store_dev(ready + second, 1u);
#endif
        timer.end(dgrad ? timing::kDgradDone : timing::kLocalDwDone, slot, row, column);
        ready = nullptr;
#endif
    }
};

template <typename Timer>
__aicore__ inline bool run_tile(const Expert& e, CubeQueue& queue, bool& finished, Timer& timer, PendingFix& pending,
                                bool only_c3 = false, bool second_c3 = false)
{
    Tile t;
    if (!queue.pick(e, t, finished, only_c3)) return false;
    uint32_t bank = 0;
#if MEGAMOEGRAD_FIX_PAIR
    const bool is_dgrad = t.op != Op::C4 && t.op != Op::C6;
    const bool deferred = !e.shared && (!is_dgrad || MEGAMOEGRAD_FIX_PAIR == 2
#if MEGAMOEGRAD_DGRAD_FIX == 3
                                      || t.op == Op::C3
#elif MEGAMOEGRAD_DGRAD_FIX == 5
                                      || t.op == Op::C5
#endif
                                      );
    if (!deferred) pending.finish(timer);
#if MEGAMOEGRAD_FIX_PAIR == 2 || MEGAMOEGRAD_DGRAD_FIX
    if (pending.ready && (pending.dgrad || is_dgrad || wide_wgrad(e))) {
        // Order MMAD against the previous store while MTE2/MTE1 fetch
        // operands for this tile. The scalar completion is separate.
        PipeEvent<PIPE_FIX, PIPE_M>{0}.notify();
        PipeEvent<PIPE_FIX, PIPE_M>{0}.wait();
    }
#endif
    bank = pending.bank ^ 1;
#endif
    asc_sync_data_barrier(DSB_DDR);
    timer.begin();
    if (t.op == Op::C4 || t.op == Op::C6) {
        const bool down = t.op == Op::C4;
        const auto p = e.panel(0);
        auto a = get_ptr<uint8_t>(down ? p.us : p.xs);
        auto b = get_ptr<uint8_t>(down ? p.ds : p.zs);
        const uint32_t cols = down ? e.h : 2 * e.width;
        auto out = (down ? e.dw2 : e.dw1) + uint64_t(t.m) * DW_M * cols + t.n * B;
        auto lhs = a + t.m * mx_bytes(DW_M * B);
        auto rhs = b + t.n * mx_bytes(B * B);
        if (wide_wgrad(e))
            gemm<DW256>(lhs, rhs, out, cols, e.blocks * B, e.stride);
        else
            gemm<DW>(lhs, rhs, out, cols, e.blocks * B, e.stride, bank);
    } else {
        const auto p = e.panel(t.m);
        const bool down = t.op == Op::C3, gate = t.op == Op::Gate;
        const uint32_t cols = down ? e.width : gate ? 2 * e.width : e.h;
        const uint32_t depth = down || gate ? e.h : 2 * e.width;
        auto a = get_ptr<uint8_t>(down ? p.d : gate ? p.xh : p.zh);
        auto b = get_ptr<uint8_t>(down ? e.w2 : gate ? e.wt : e.w1);
        auto out = get_ptr<float>(gate ? p.gate : p.du) + t.n * B;
        gemm<DX256>(a, b + t.n * mx_bytes(uint64_t(B) * depth), out, cols, depth);
    }
    uint32_t row = t.m;
    if constexpr (Timer::kEnabled) {
#if MEGAMOEGRAD_UNROLL_RING
        const auto depth = t.op == Op::C4 || t.op == Op::C6 ? e.blocks * B :
                           t.op == Op::C5 ? 2 * e.width : e.h;
        if (depth && depth % (kL1Slots * TILE_K) == 0) row |= timing::kUnrolledRing;
#endif
        if (wide_wgrad(e) && (t.op == Op::C4 || t.op == Op::C6)) row |= timing::kWideWgrad;
#if MEGAMOEGRAD_ROW_DW
        if (wide_wgrad(e) && t.op == Op::C6) row |= timing::kRowWgrad;
#endif
#if MEGAMOEGRAD_DGRAD_FIX
        if (deferred && is_dgrad) row |= timing::kDeferredDgrad;
#endif
        timer.issue(uint32_t(t.op), e.trace_slot(), row | (only_c3 ? timing::kLeadC3 : 0)
                    | (second_c3 ? timing::kSecondC3 : 0)
#if MEGAMOEGRAD_FIX_ONLY
                    | (!e.shared ? timing::kFixOnly : 0)
#endif
                    | (kKSteps == 2 ? timing::kPairedK : 0), t.n);
    }
#if MEGAMOEGRAD_FIX_PAIR
    if (deferred) {
        PipeEvent<PIPE_FIX, PIPE_S>{0}.notify(bank);
        pending.finish(timer);
        const bool up = t.op == Op::C6;
        const uint32_t offset = t.op == Op::C3 ? 0 : t.op == Op::Gate ? e.j : 3 * e.j;
        pending.dgrad = is_dgrad;
#if MEGAMOEGRAD_WIDE_DW
        pending.second = !is_dgrad && wide_wgrad(e) ? (up ? 2 * e.j : e.q) : 0;
#endif
        pending.ready = is_dgrad ? e.done(t.m) + offset + t.n :
            e.dw_done + (up ? 2 * e.j * e.q + t.m * 2 * e.j : t.m * e.q) + t.n;
        pending.bank = bank;
        if constexpr (Timer::kEnabled) {
            pending.slot = e.slot;
            pending.row = row;
            pending.column = t.n | ((up || t.op == Op::C5) ? 65536u : t.op == Op::Gate ? 131072u : 0u);
        }
        return true;
    }
#endif
#if MEGAMOEGRAD_DATA_FLAG >= 2
    if constexpr (Timer::kEnabled) timer.begin();
#endif
    retire(e, t);
#if MEGAMOEGRAD_DATA_FLAG >= 2
    if ((!e.shared || wide_wgrad(e)) && (t.op == Op::C4 || t.op == Op::C6))
        timer.end(timing::kLocalDwDone, e.trace_slot(), row, t.n | (t.op == Op::C6 ? 65536u : 0u));
    else if (t.op == Op::C3 || t.op == Op::C5 || t.op == Op::Gate)
        timer.end(timing::kDgradDone, e.trace_slot(), row,
                  t.n | (t.op == Op::C5 ? 65536u : t.op == Op::Gate ? 131072u : 0u));
#endif
    return true;
}

}  // namespace deep_ep::mega_moe_grad::pipeline
