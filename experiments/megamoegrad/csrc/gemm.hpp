#pragma once
#include "cube.hpp"

namespace megamoegrad {
// Each operand is [line_tile, k_tile, NZ data | MX pairs]. Keep both
// operands for one reduction step in the same L1 bank.
template<Grad G>
__aicore__ inline void gemm(__gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ float* out,
                            unsigned rows, unsigned cols, unsigned depth, unsigned cores)
{
    constexpr unsigned M = G == DX ? DX_M : DW_M, N = TILE_N, K = TILE_K;
    constexpr unsigned A = M * (K + K / 32), B = N * (K + K / 32);
    constexpr unsigned bank = 65536;
    static_assert(A + B <= bank);
    unsigned steps = depth / K, nt = cols / N;
    Cube cube;
    cube_config::refreshMmad();
    cube_config::refreshFixpipe();
    cube.init();
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    unsigned slot = 0;
    for (unsigned t = block_idx; t < rows / M * nt; t += cores) {
        unsigned m = t / nt, n = t % nt;
        auto dst = out + uint64_t(m) * M * cols + n * N;
        for (unsigned k = 0; k < steps; ++k, slot ^= 1) {
            auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            auto p = reinterpret_cast<__cbuf__ uint8_t*>(slot * bank);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev);
            asc_copy_gm2l1(p, a + (uint64_t(m) * steps + k) * A, 1, A, static_cast<asc_channel_pad_mode>(0), 0, 0);
            asc_copy_gm2l1(p + A, b + (uint64_t(n) * steps + k) * B, 1, B, static_cast<asc_channel_pad_mode>(0), 0, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev);
            MxScale sf{reinterpret_cast<__cbuf__ fp8_e8m0_t*>(p + M * K),
                       reinterpret_cast<__cbuf__ fp8_e8m0_t*>(p + A + N * K)};
            cube.matmulMx<G>(reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(p),
                             reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(p + A), sf, dst, cols,
                             k == 0, k + 1 == steps, t / cores % 2);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev);
        }
    }
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    cube.drain();
}
} // namespace megamoegrad
