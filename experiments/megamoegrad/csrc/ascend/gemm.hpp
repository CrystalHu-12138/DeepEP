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

    // Only advance through the output tiles assigned to this AIC.
    __gm__ uint8_t *a, *b;
    uint32_t tile, step = 0;
    __gm__ uint8_t *lhs = nullptr, *rhs = nullptr;

    __aicore__ static __cbuf__ uint8_t* base(uint32_t slot)
    {
        return reinterpret_cast<__cbuf__ uint8_t*>(slot * (A + B));
    }

    __aicore__ void load(uint32_t slot, uint32_t n_tiles, uint32_t k_tiles, uint32_t num_aic, uint64_t panel_stride)
    {
        if (!step) {
            lhs = a + uint64_t(tile / n_tiles) * k_tiles * A;
            rhs = b + uint64_t(tile % n_tiles) * k_tiles * B;
        }
        // A 256-row DW panel holds two adjacent K=128 slices of each operand.
        const uint64_t panel = step / 2 * panel_stride;
        const uint32_t inner = panel_stride ? step % 2 : step;
        auto dst = base(slot);
        // GM2L1 burst lengths count 32-byte blocks. All offsets are bytes.
        asc_copy_gm2l1(dst, lhs + panel + inner * A, 1, A / 32, static_cast<asc_channel_pad_mode>(0), 0, 0);
        asc_copy_gm2l1(dst + A, rhs + panel + inner * B, 1, B / 32, static_cast<asc_channel_pad_mode>(0), 0, 0);
        kL1Full.notify(slot);
        if (++step == k_tiles) {
            step = 0;
            tile += num_aic;
        }
    }

    __aicore__ void consume(Cube& cube, uint32_t slot, __gm__ float* dst, uint32_t cols, bool first, bool last,
                            uint32_t bank)
    {
        auto ptr = base(slot);
        MxScale sf{reinterpret_cast<__cbuf__ fp8_e8m0_t*>(ptr + M * K),
                   reinterpret_cast<__cbuf__ fp8_e8m0_t*>(ptr + A + N * K)};
        kL1Full.wait(slot);
        cube.matmul_mx<G>(reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(ptr),
                          reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(ptr + A), sf, dst, cols, first, last, bank);
        // MTE1 has read both operands and both scales before MTE2 can refill.
        kL1Empty.notify(slot);
    }
};

template <Grad G, bool kSingleTile = false>
__aicore__ inline void gemm(__gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ float* out, uint32_t rows, uint32_t cols,
                            uint32_t depth, uint32_t num_aic, uint64_t panel_stride = 0)
{
    constexpr uint32_t M = kTileM<G>, N = TILE_N;
    const uint32_t k_tiles = depth / TILE_K, n_tiles = cols / N;
    const uint32_t first = kSingleTile ? 0 : block_idx;
    const uint32_t count = kSingleTile ? 1 : rows / M * n_tiles;
    if (first >= count || !k_tiles) return;

    Cube cube;
    cube_config::refresh_mmad();
    cube_config::refresh_fixpipe();
    cube.init();
    L1Pipeline<G> fetch{a, b, first};
    uint32_t active = 0;
    while (active < kL1Slots && fetch.tile < count) fetch.load(active++, n_tiles, k_tiles, num_aic, panel_stride);

    // Keep the producer ahead across short K chains without changing MMAD order.
    uint32_t slot = 0;
    for (uint32_t tile = first; tile < count; tile += num_aic) {
        auto dst = out + uint64_t(tile / n_tiles) * M * cols + tile % n_tiles * N;
        for (uint32_t k = 0; k < k_tiles; ++k) {
            fetch.consume(cube, slot, dst, cols, !k, k + 1 == k_tiles, tile / num_aic % 2);
            if (fetch.tile < count) {
                kL1Empty.wait(slot);
                fetch.load(slot, n_tiles, k_tiles, num_aic, panel_stride);
            }
            slot = slot + 1 == kL1Slots ? 0 : slot + 1;
        }
        // A full Dgrad tile owns all of L0C until FIX completes.
        if constexpr (G == DX256 && !kSingleTile) {
            if (tile + num_aic < count) asc_sync();
        }
    }
    // A short stream may not have issued every slot. Only drain live events.
    for (uint32_t i = 0; i < active; ++i) kL1Empty.wait(i);
    cube.drain();
}
}  // namespace deep_ep::mega_moe_grad

namespace deep_ep::mega_moe_grad::pipeline {

static_assert(kTileM<DX256> == B && DW_M == 128 && TILE_N == B && 2 * TILE_K == B);

__aicore__ inline bool run_tile(const Expert& e, CubeQueue& queue, bool& finished)
{
    Tile t;
    if (!queue.pick(e, t, finished)) return false;
    asc_sync_data_barrier(DSB_DDR);
    auto p = e.panels;
    if (t.op == Op::C4 || t.op == Op::C6) {
        const bool down = t.op == Op::C4;
        auto a = down ? &p->us[0][0] : p->xs;
        auto b = down ? p->ds : &p->zs[0][0];
        const uint32_t cols = down ? H : 2 * I;
        auto out = (down ? e.dw2 : e.dw1) + t.m * DW_M * cols + t.n * B;
        gemm<DW, true>(a + t.m * layout::mx_bytes(DW_M * B), b + t.n * layout::mx_bytes(B * B), out, DW_M, cols,
                       e.blocks * B, 1, sizeof(Panel));
    } else {
        const bool down = t.op == Op::C3;
        const uint32_t cols = down ? I : H, depth = down ? H : 2 * I;
        auto a = down ? p[t.m].d : &p[t.m].zh[0][0];
        auto b = down ? e.packed->w2 : e.packed->w1;
        auto out = (down ? &p[t.m].du[0][0] : &p[t.m].dx[0][0]) + t.n * B;
        gemm<DX256, true>(a, b + t.n * layout::mx_bytes(B * depth), out, B, cols, depth, 1);
    }
    retire(e, t);
    return true;
}

}  // namespace deep_ep::mega_moe_grad::pipeline
