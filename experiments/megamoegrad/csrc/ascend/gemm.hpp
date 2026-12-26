#pragma once

#include <ascend/cube.hpp>

namespace deep_ep::mega_moe_grad {

// Each operand is [line_tile, k_tile, NZ data | MX pairs]. Keep both
// operands for one reduction step in the same L1 bank.
template <Grad G>
__aicore__ inline void gemm(__gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ float* out, uint32_t rows, uint32_t cols, uint32_t depth,
                            uint32_t num_aic) {
    constexpr uint32_t M = G == DX ? DX_M : DW_M, N = TILE_N, K = TILE_K;
    constexpr uint32_t A = M * (K + K / 32), B = N * (K + K / 32);
    constexpr uint32_t kL1StageBytes = 65536;
    static_assert(A + B <= kL1StageBytes);
    const uint32_t num_k_tiles = depth / K, num_n_tiles = cols / N;
    Cube cube;
    cube_config::refresh_mmad();
    cube_config::refresh_fixpipe();
    cube.init();
    kL1Empty.notify(0);
    kL1Empty.notify(1);
    uint32_t slot = 0;
    for (uint32_t tile_idx = block_idx; tile_idx < rows / M * num_n_tiles; tile_idx += num_aic) {
        const uint32_t m = tile_idx / num_n_tiles, n = tile_idx % num_n_tiles;
        auto dst = out + uint64_t(m) * M * cols + n * N;
        for (uint32_t k = 0; k < num_k_tiles; ++k, slot ^= 1) {
            auto l1_ptr = reinterpret_cast<__cbuf__ uint8_t*>(slot * kL1StageBytes);
            kL1Empty.wait(slot);
            asc_copy_gm2l1(l1_ptr, a + (uint64_t(m) * num_k_tiles + k) * A, 1, A, static_cast<asc_channel_pad_mode>(0), 0, 0);
            asc_copy_gm2l1(l1_ptr + A, b + (uint64_t(n) * num_k_tiles + k) * B, 1, B, static_cast<asc_channel_pad_mode>(0), 0, 0);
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
