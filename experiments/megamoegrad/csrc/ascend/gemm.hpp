#pragma once

#include <ascend/cube.hpp>
#include <scheduler/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad {

#ifndef MEGAMOEGRAD_L1_SLOTS
#define MEGAMOEGRAD_L1_SLOTS 4
#endif

// One slot per physical K=128 step: [A NZ | A MX | B NZ | B MX].
// The L1 events use IDs 2..7. L0A/B keep their own two-slot pipeline.
constexpr uint32_t kL1Slots = MEGAMOEGRAD_L1_SLOTS;
static_assert(kL1Slots >= 2 && kL1Slots <= 6);
static_assert(kL1Full.base + kL1Slots <= 8 && kL1Empty.base + kL1Slots <= 8);

template <Grad G>
struct L1Pipeline {
    static constexpr uint32_t M = kTileM<G>, N = TILE_N, K = TILE_K;
    static constexpr uint32_t A = M * (K + K / 32), B = N * (K + K / 32);
    static_assert(A % 32 == 0 && B % 32 == 0);
    static_assert(kL1Slots * (A + B) <= 512 * 1024);

    __gm__ uint8_t *lhs, *rhs;

    __aicore__ static __cbuf__ uint8_t* base(uint32_t slot)
    {
        return reinterpret_cast<__cbuf__ uint8_t*>(slot * (A + B));
    }

    __aicore__ void load(uint32_t slot, uint32_t step, uint64_t panel_stride)
    {
        // A 256-row DW panel holds two adjacent K=128 slices of each operand.
        const uint64_t panel = step / 2 * panel_stride;
        const uint32_t inner = panel_stride ? step % 2 : step;
        auto dst = base(slot);
        // GM2L1 burst lengths count 32-byte blocks. All offsets are bytes.
        asc_copy_gm2l1(dst, lhs + panel + inner * A, 1, A / 32, static_cast<asc_channel_pad_mode>(0), 0, 0);
        asc_copy_gm2l1(dst + A, rhs + panel + inner * B, 1, B / 32, static_cast<asc_channel_pad_mode>(0), 0, 0);
        kL1Full.notify(slot);
    }

    __aicore__ void consume(Cube& cube, uint32_t slot, __gm__ float* dst, uint32_t cols, bool first, bool last)
    {
        auto ptr = base(slot);
        MxScale sf{reinterpret_cast<__cbuf__ fp8_e8m0_t*>(ptr + M * K),
                   reinterpret_cast<__cbuf__ fp8_e8m0_t*>(ptr + A + N * K)};
        kL1Full.wait(slot);
        cube.matmul_mx<G>(reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(ptr),
                          reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(ptr + A), sf, dst, cols, first, last, 0);
        // MTE1 has read both operands and both scales before MTE2 can refill.
        kL1Empty.notify(slot);
    }
};

// The queue owns output tile selection. Prefetch only this tile's K chain.
template <Grad G>
__aicore__ inline void gemm(__gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ float* out, uint32_t cols, uint32_t depth,
                            uint64_t panel_stride = 0)
{
    const uint32_t steps = depth / TILE_K;
    Cube cube;
    cube_config::refresh_mmad();
    cube_config::refresh_fixpipe();
    cube.init();
    L1Pipeline<G> fetch{a, b};
    const uint32_t active = steps < kL1Slots ? steps : kL1Slots;
    for (uint32_t i = 0; i < active; ++i) fetch.load(i, i, panel_stride);
    for (uint32_t k = 0, slot = 0; k < steps; ++k) {
        fetch.consume(cube, slot, out, cols, k == 0, k + 1 == steps);
        if (k + kL1Slots < steps) {
            kL1Empty.wait(slot);
            fetch.load(slot, k + kL1Slots, panel_stride);
        }
        slot = slot + 1 == kL1Slots ? 0 : slot + 1;
    }
    for (uint32_t i = 0; i < active; ++i) kL1Empty.wait(i);
    cube.drain();
}
}  // namespace deep_ep::mega_moe_grad

namespace deep_ep::mega_moe_grad::pipeline {

static_assert(kTileM<DX256> == B && DW_M == 128 && TILE_N == B && 2 * TILE_K == B);

template <typename Timer>
__aicore__ inline bool run_tile(const Expert& e, CubeQueue& queue, bool& finished, Timer& timer)
{
    Tile t;
    if (!queue.pick(e, t, finished)) return false;
    asc_sync_data_barrier(DSB_DDR);
    timer.begin();
    if (t.op == Op::C4 || t.op == Op::C6) {
        const bool down = t.op == Op::C4;
        const auto p = e.panel(0);
        auto a = get_ptr<uint8_t>(down ? p.us : p.xs);
        auto b = get_ptr<uint8_t>(down ? p.ds : p.zs);
        const uint32_t cols = down ? e.h : 2 * e.width;
        auto out = (down ? e.dw2 : e.dw1) + uint64_t(t.m) * DW_M * cols + t.n * B;
        gemm<DW>(a + t.m * mx_bytes(DW_M * B), b + t.n * mx_bytes(B * B), out, cols, e.blocks * B, e.stride);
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
    timer.issue(uint32_t(t.op), e.trace_slot(), t.m, t.n);
#if MEGAMOEGRAD_DATA_FLAG >= 2
    if constexpr (Timer::kEnabled) timer.begin();
#endif
    retire(e, t);
#if MEGAMOEGRAD_DATA_FLAG >= 2
    if (!e.shared && (t.op == Op::C4 || t.op == Op::C6))
        timer.end(timing::kLocalDwDone, e.slot, t.m, t.n | (t.op == Op::C6 ? 65536u : 0u));
#endif
    return true;
}

}  // namespace deep_ep::mega_moe_grad::pipeline
