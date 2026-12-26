#pragma once

#include <ascend/gemm.hpp>
#include <scheduler/token256.hpp>

namespace deep_ep::mega_moe_grad::token256 {

static_assert(kTileM<DX256> == B && DW_M == 128 && TILE_N == B && 2 * TILE_K == B);

__aicore__ inline bool run_tile(const Expert& e, CubeQueue& queue, bool& finished) {
    Tile t;
    if (!queue.pick(e, t, finished))
        return false;
    asc_sync_data_barrier(DSB_DDR);
    auto p = e.panels;
    if (t.op == Op::C4 || t.op == Op::C6) {
        const bool down = t.op == Op::C4;
        auto a = down ? &p->us[0][0] : p->xs;
        auto b = down ? p->ds : &p->zs[0][0];
        const uint32_t cols = down ? H : 2 * I;
        auto out = (down ? e.dw2 : e.dw1) + t.m * DW_M * cols + t.n * B;
        gemm<DW, true>(a + t.m * layout::mx_bytes(DW_M * B), b + t.n * layout::mx_bytes(B * B), out, DW_M, cols, e.blocks * B, 1,
                       sizeof(Panel));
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

} // namespace deep_ep::mega_moe_grad::token256
