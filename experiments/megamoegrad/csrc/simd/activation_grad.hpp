#pragma once

#include <simd/activation.hpp>
#include <simt_api/asc_simt.h>

namespace deep_ep::mega_moe_grad::simd {

// Match the two FFMA sites in vf_stripe. Each FP32 vector spans two
// consecutive sets of 32 columns. Only the low 32 sums are live.
template <bool Shared, uint16_t Rows>
__simd_vf__ inline void vf_activation_grad(__ubuf__ uint16_t* gate, __ubuf__ uint16_t* up, __ubuf__ float* du,
                                           __ubuf__ float* prob, __ubuf__ float* z, __ubuf__ float* sums, float limit)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto half = asc_create_mask_b32(PAT_VL32);
    const auto one = asc_duplicate_scalar(1.0f), zero = asc_duplicate_scalar(0.0f);
    auto hi = asc_duplicate_scalar(limit);
    auto lo = asc_neg(hi, all);
    auto i = asc_arange(int32_t(0));
    auto upper = asc_or(reinterpret_cast<vector_uint32_t&>(i), asc_duplicate_scalar(32u), all);
    for (uint16_t r = 0; r < Rows; ++r) {
        auto p = one, sum = zero;
        if constexpr (!Shared) p = asc_loadalign_brc_elem(prob + r);
#pragma unroll
        for (uint16_t col = 0; col < 256; col += 64) {
            const uint32_t k = r * 256 + col;
            const uint32_t input = r * (MEGAMOEGRAD_GATE_DMA ? 512 : 256) + col;
            auto g = load_gate(gate + input, all);
            auto v = load_gate(up + input, all);
            auto d = asc_loadalign(du + k);
            auto active = asc_le(g, hi, all);
            auto a = asc_select(g, hi, active);
            auto b = asc_max(lo, asc_select(v, hi, asc_le(v, hi, all)), all);
            auto sig = asc_div(one, asc_add(one, asc_exp(asc_neg(a, all), all), all), all);
            auto silu = asc_mul(a, sig, all);
            auto dp = asc_mul(d, p, all);
            auto slope = asc_fma(a, asc_sub(one, sig, all), one, all);
            auto dg = asc_mul(asc_mul(asc_mul(dp, b, all), sig, all), slope, all);
            auto dv = asc_mul(dp, silu, all);
            asc_storealign(z + k, asc_select(dg, zero, active), all);
            asc_storealign(z + Rows * 256 + k, asc_select(dv, zero, asc_le(asc_abs(v, all), hi, all)), all);
            if constexpr (!Shared) {
                auto u = asc_mul(silu, b, all);
                sum = asc_fma(d, u, sum, half);
                sum = asc_fma(asc_gather(d, upper), asc_gather(u, upper), sum, half);
            }
        }
        if constexpr (!Shared) asc_storealign(sums + r * 32, sum, half);
    }
}

// SIMT reads staged GM values with vf_stripe's warp primitive and row mapping.
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_grad_dot(__gm__ float* sums, __gm__ float* partial)
{
    const uint32_t lane = threadIdx.x % 32;
    for (uint32_t r = threadIdx.x / 32; r < 256; r += 8) {
        float dot = asc_reduce_add(sums[r * 32 + lane]);
        if (!lane) partial[r] = dot;
    }
}

__aicore__ inline void grad_dot(__gm__ float* staging, __gm__ float* partial, uint32_t j)
{
    asc_vf_call<vf_grad_dot>(cce::dim3(256), staging, partial + j * 256);
}

__aicore__ inline void activation_grad(__gm__ uint16_t* gate, __gm__ float* prob, __gm__ float* du, __gm__ float* out,
                                       __gm__ float* staging, uint32_t width, uint32_t j, float limit)
{
    constexpr uint32_t base = 16 * 1024, rows = 8, count = rows * 256, bytes = count * 16;
    constexpr uint32_t group = 32, slots = base + (256 + 2 * group * 32) * sizeof(float);
    static_assert(slots + 2 * bytes == 89 * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    auto p = reinterpret_cast<__ubuf__ float*>(base);
    auto sums = p + 256;
    if (prob) asc_copy_gm2ub(p, prob, 256 * sizeof(float));
    kUbEmpty.notify(4);
    kUbEmpty.notify(5);
    for (uint32_t r = 0, slot = 0; r < 256; r += rows, slot ^= 1) {
        const uint32_t event = 4 + slot;
        auto g = reinterpret_cast<__ubuf__ uint16_t*>(slots + slot * bytes);
        auto v = g + (MEGAMOEGRAD_GATE_DMA ? 256 : count);
        auto d = reinterpret_cast<__ubuf__ float*>(g + 2 * count);
        auto z = d + count;
        auto src = gate + uint64_t(r) * 2 * width + j * 256;
        auto grad = du + uint64_t(r) * width + j * 256;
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
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(d), reinterpret_cast<__gm__ uint8_t*>(grad), rows,
                             1024, 0, 0, false, cache, uint64_t(width) * 4, 1024);
        kInputFull.notify(event);
        kInputFull.wait(event);
        auto lanes = sums + r % (2 * group) * 32;
        if (prob)
            vf_activation_grad<false, rows>(g, v, d, p + r, z, lanes, limit);
        else
            vf_activation_grad<true, rows>(g, v, d, p + r, z, lanes, limit);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        asc_copy_ub2gm(out + r * 256, z, count * sizeof(float));
        asc_copy_ub2gm(out + 256 * 256 + r * 256, z + count, count * sizeof(float));
        // Publish four batches of lane sums together. The slot credit after
        // this copy is consumed two batches later, before reuse five batches later.
        if (prob && (r + rows) % group == 0) {
            const uint32_t first = r + rows - group;
            asc_copy_ub2gm(staging + first * 32, sums + first % (2 * group) * 32, group * 32 * sizeof(float));
        }
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(4);
    kUbEmpty.wait(5);
    // Caller flushes GM before grad_dot and retires SIMT before PackZ.
}

}  // namespace deep_ep::mega_moe_grad::simd
