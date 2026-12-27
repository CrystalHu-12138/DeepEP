#pragma once

#include <ascend/sync.hpp>
#include <type_traits>

namespace deep_ep::mega_moe_grad::simd {

// One FP32 vector spans 64 independent columns. Each exponent covers 32 tokens.
__simd_callee__ inline vector_uint32_t quantize_tokens(__ubuf__ float* x, __ubuf__ uint8_t* dst)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto zero = asc_duplicate_scalar(0u);
    const auto mag = asc_duplicate_scalar(0x7fffffffu);
    const auto inf = asc_duplicate_scalar(0x7f800000u);
    auto peak = zero;
    for (uint16_t i = 0; i < 32; ++i) {
        auto row = asc_loadalign(x + i * 64);
        auto bits = asc_and(reinterpret_cast<vector_uint32_t&>(row), mag, all);
        // Preserve subnormal magnitudes and ignore NaNs like fmaxf(peak, fabsf(x)).
        peak = asc_max(peak, asc_select(bits, zero, asc_ge(inf, bits, all)), all);
    }
    // Carry into the exponent iff the mantissa exceeds 0x600000 (448 boundary).
    auto power = asc_shiftright_scalar(asc_add_scalar(peak, 0x1fffffu, all), 23, all);
    auto e = asc_add_scalar(asc_max_scalar(power, 9u, all), uint32_t(-8), all);
    e = asc_select(asc_duplicate_scalar(127u), e, asc_eq_scalar(peak, 0u, all));
    auto inv = asc_shiftleft_scalar(asc_sub(asc_duplicate_scalar(254u), e, all), 23, all);
    const auto mask = asc_create_mask_b8(PAT_VL64);
    for (uint16_t i = 0; i < 32; ++i) {
        auto scaled = asc_mul(asc_loadalign(x + i * 64), reinterpret_cast<vector_float&>(inv), all);
        auto q = asc_float2e4m3_rn_sat(
            scaled, all,
            std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
        auto packed = asc_pack_to_low(asc_pack_to_low(reinterpret_cast<vector_uint32_t&>(q)));
        // Two adjacent NZ column groups are 128 rows apart.
        asc_storealign(dst + i * 32, packed, 128, 0, mask);
    }
    return e;
}

__simd_vf__ inline void vf_mx_panel(__ubuf__ float* src, __ubuf__ uint8_t* dst)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t pair = 0; pair < 2; ++pair) {
        auto input = src + pair * 64 * 64;
        auto data = dst + pair * 64 * 32;
        auto first = quantize_tokens(input, data);
        auto second = quantize_tokens(input + 32 * 64, data + 32 * 32);
        auto scales = asc_pack_to_low(asc_or(first, asc_shiftleft_scalar(second, 8, all), all));
        // L1 scale layout [column / 16, token / 64, 16, 2].
        asc_storealign(dst + 128 * 64 + pair * 32, reinterpret_cast<vector_uint8_t&>(scales), 2, 0,
                       asc_create_mask_b8(PAT_VL128));
    }
}

// Each slot owns one 128x64 FP32 strip and its NZ data and scales. The
// caller retires the SIMT producer before entry and flushes before publication.
template <uint32_t Tile>
__aicore__ inline void pack_mx_panel(__gm__ float* src, __gm__ uint8_t* dst)
{
    static_assert(Tile == 128 || Tile == 256);
    constexpr uint32_t base = 16 * 1024, bytes = 64 * (128 * sizeof(float) + 132);
    static_assert(base + 2 * bytes <= 120 * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    kUbEmpty.notify(2);
    kUbEmpty.notify(3);
    for (uint32_t task = 0; task < 8; ++task) {
        const uint32_t slot = task & 1, event = 2 + slot, col = (task / 2) * 64;
        auto in = reinterpret_cast<__ubuf__ uint8_t*>(base + slot * bytes);
        auto out = in + 128 * 64 * sizeof(float);
        auto x = src + (task % 2) * 128 * 256 + col;
        auto tile = dst + (col / Tile * 2 + task % 2) * Tile * 132;
        kUbEmpty.wait(event);
        asc_copy_gm2ub_align(in, reinterpret_cast<__gm__ uint8_t*>(x), 128, 256, 0, 0, false, cache, 1024, 256);
        kInputFull.notify(event);
        kInputFull.wait(event);
        vf_mx_panel(reinterpret_cast<__ubuf__ float*>(in), out);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        asc_copy_ub2gm(tile + col % Tile * 128, out, 64 * 128);
        asc_copy_ub2gm(tile + Tile * 128 + col % Tile * 4, out + 64 * 128, 64 * 4);
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(2);
    kUbEmpty.wait(3);
}

}  // namespace deep_ep::mega_moe_grad::simd
