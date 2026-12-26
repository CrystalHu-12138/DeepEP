#pragma once

#include <ascend/cube.hpp>

namespace deep_ep::mega_moe_grad {

// Each operand is [line_tile, k_tile, NZ data | MX pairs]. Keep both
// operands for one reduction step in the same L1 bank.
template <Grad G, bool kSingleTile = false>
__aicore__ inline void gemm(__gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ float* out, uint32_t rows, uint32_t cols, uint32_t depth,
                            uint32_t num_aic, uint64_t panel_stride = 0) {
    constexpr uint32_t M = kTileM<G>, N = TILE_N, K = TILE_K;
    constexpr uint32_t A = M * (K + K / 32), B = N * (K + K / 32);
    constexpr uint32_t kL1StageBytes = 68 * 1024;
    static_assert(A + B <= kL1StageBytes);
    static_assert(A % 32 == 0 && B % 32 == 0);
    const uint32_t num_k_tiles = depth / K, num_n_tiles = cols / N;
    Cube cube;
    cube_config::refresh_mmad();
    cube_config::refresh_fixpipe();
    cube.init();
    kL1Empty.notify(0);
    kL1Empty.notify(1);
    uint32_t slot = 0;
    const uint32_t count = kSingleTile ? 1 : rows / M * num_n_tiles;
    for (uint32_t tile_idx = kSingleTile ? 0 : block_idx; tile_idx < count; tile_idx += num_aic) {
        const uint32_t m = tile_idx / num_n_tiles, n = tile_idx % num_n_tiles;
        auto dst = out + uint64_t(m) * M * cols + n * N;
        for (uint32_t k = 0; k < num_k_tiles; ++k, slot ^= 1) {
            auto l1_ptr = reinterpret_cast<__cbuf__ uint8_t*>(slot * kL1StageBytes);
            kL1Empty.wait(slot);
            // One DW K=256 step uses two K=128 loads from the same token panel.
            const uint64_t panel = k / 2 * panel_stride;
            const uint32_t inner = panel_stride ? k % 2 : k;
            auto lhs = a + panel + (uint64_t(m) * num_k_tiles + inner) * A;
            auto rhs = b + panel + (uint64_t(n) * num_k_tiles + inner) * B;
            // GM2L1 len_burst counts 32-byte blocks. Pointer offsets remain in bytes.
            asc_copy_gm2l1(l1_ptr, lhs, 1, A / 32, static_cast<asc_channel_pad_mode>(0), 0, 0);
            asc_copy_gm2l1(l1_ptr + A, rhs, 1, B / 32, static_cast<asc_channel_pad_mode>(0), 0, 0);
            kL1Full.notify(slot);
            kL1Full.wait(slot);
            MxScale sf{reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_ptr + M * K),
                       reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_ptr + A + N * K)};
            cube.matmul_mx<G>(reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(l1_ptr),
                              reinterpret_cast<__cbuf__ fp8_e4m3fn_t*>(l1_ptr + A), sf, dst, cols, k == 0, k + 1 == num_k_tiles,
                              tile_idx / num_aic % 2);
            kL1Empty.notify(slot);
        }
    }
    kL1Empty.wait(0);
    kL1Empty.wait(1);
    cube.drain();
}
} // namespace deep_ep::mega_moe_grad
