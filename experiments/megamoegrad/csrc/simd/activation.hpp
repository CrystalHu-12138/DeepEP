#pragma once

#include <ascend/sync.hpp>

#ifndef MEGAMOEGRAD_GATE_DMA
#define MEGAMOEGRAD_GATE_DMA 0
#endif

namespace deep_ep::mega_moe_grad::simd {

__simd_callee__ inline vector_float load_gate(__ubuf__ uint16_t* src, vector_bool all)
{
    auto bf = asc_loadalign_unpack(src);
    auto bits = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(bf), 16, all);
    return reinterpret_cast<vector_float&>(bits);
}

template <bool Shared>
__simd_vf__ inline void vf_activation(__ubuf__ uint16_t* gate, __ubuf__ uint16_t* up, __ubuf__ float* prob,
                                      __ubuf__ float* out, float limit)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto one = asc_duplicate_scalar(1.0f);
    auto hi = asc_duplicate_scalar(limit);
    auto lo = asc_neg(hi, all);
    for (uint16_t r = 0; r < 16; ++r) {
        auto p = one;
        if constexpr (!Shared) p = asc_loadalign_brc_elem(prob + r);
#pragma unroll
        for (uint16_t col = 0; col < 256; col += 64) {
            const uint32_t i = r * 256 + col;
            const uint32_t input = r * (MEGAMOEGRAD_GATE_DMA ? 512 : 256) + col;
            auto g = load_gate(gate + input, all);
            auto v = load_gate(up + input, all);
            // Like SIMT fminf(x, limit), select limit for unordered x.
            auto a = asc_select(g, hi, asc_le(g, hi, all));
            auto b = asc_max(lo, asc_select(v, hi, asc_le(v, hi, all)), all);
            auto den = asc_add(one, asc_exp(asc_neg(a, all), all), all);
            auto silu = asc_mul(a, asc_div(one, den, all), all);
            asc_storealign(out + i, asc_mul(p, asc_mul(silu, b, all), all), all);
        }
    }
}

// One saved 256-row Gate/Up stripe. Read the probabilities once, then
// alternate 16-row slots. The first MTE2 -> V event also covers prob.
__aicore__ inline void activation(__gm__ uint16_t* gate, __gm__ float* prob, __gm__ float* out, uint32_t width,
                                  uint32_t j, float limit)
{
    constexpr uint32_t base = 16 * 1024, rows = 16, count = rows * 256, bytes = count * 8;
    constexpr uint32_t slots = base + 256 * sizeof(float);
    static_assert(slots + 2 * bytes == 81 * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    auto p = reinterpret_cast<__ubuf__ float*>(base);
    if (prob) asc_copy_gm2ub(p, prob, 256 * sizeof(float));
    kUbEmpty.notify(4);
    kUbEmpty.notify(5);
    for (uint32_t r = 0, slot = 0; r < 256; r += rows, slot ^= 1) {
        const uint32_t event = 4 + slot;
        auto g = reinterpret_cast<__ubuf__ uint16_t*>(slots + slot * bytes);
        auto v = g + (MEGAMOEGRAD_GATE_DMA ? 256 : count);
        auto u = reinterpret_cast<__ubuf__ float*>(g + 2 * count);
        auto src = gate + uint64_t(r) * 2 * width + j * 256;
        kUbEmpty.wait(event);
#if MEGAMOEGRAD_GATE_DMA
        // Consecutive Gate and Up stripes are one width apart in GM.
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(g), reinterpret_cast<__gm__ uint8_t*>(src),
                             2 * rows, 512, 0, 0, false, cache, uint64_t(width) * 2, 512);
#else
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(g), reinterpret_cast<__gm__ uint8_t*>(src), rows, 512,
                             0, 0, false, cache, uint64_t(width) * 4, 512);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(v), reinterpret_cast<__gm__ uint8_t*>(src + width),
                             rows, 512, 0, 0, false, cache, uint64_t(width) * 4, 512);
#endif
        kInputFull.notify(event);
        kInputFull.wait(event);
        if (prob)
            vf_activation<false>(g, v, p + r, u, limit);
        else
            vf_activation<true>(g, v, p + r, u, limit);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        asc_copy_ub2gm(out + r * 256, u, count * sizeof(float));
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(4);
    kUbEmpty.wait(5);
    // The caller flushes MTE3 before PackUTokens reads out and reuses UB.
}

}  // namespace deep_ep::mega_moe_grad::simd
