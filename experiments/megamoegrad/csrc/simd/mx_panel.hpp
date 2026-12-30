#pragma once

#include <ascend/sync.hpp>
#include <type_traits>

namespace deep_ep::mega_moe_grad::simd {

__simd_callee__ inline vector_uint32_t panel_magnitude(vector_float x, vector_bool all)
{
    // Preserve subnormal magnitudes and ignore NaNs like fmaxf(peak, fabsf(x)).
    auto bits = asc_and(reinterpret_cast<vector_uint32_t&>(x), asc_duplicate_scalar(0x7fffffffu), all);
    return asc_select(bits, asc_duplicate_scalar(0u), asc_ge(asc_duplicate_scalar(0x7f800000u), bits, all));
}

__simd_callee__ inline vector_uint32_t panel_exponent(vector_uint32_t peak, vector_bool all)
{
    // Carry into the exponent iff the mantissa exceeds 0x600000 (448 boundary).
    auto power = asc_shiftright_scalar(asc_add_scalar(peak, 0x1fffffu, all), 23, all);
    auto e = asc_add_scalar(asc_max_scalar(power, 9u, all), uint32_t(-8), all);
    return asc_select(asc_duplicate_scalar(127u), e, asc_eq_scalar(peak, 0u, all));
}

template <asc_position_quarter_mode Part>
__simd_callee__ inline vector_uint32_t panel_encode(vector_float x, vector_uint32_t inv, vector_bool all)
{
    auto scaled = asc_mul(x, reinterpret_cast<vector_float&>(inv), all);
    auto q = asc_float2e4m3_rn_sat(scaled, all, std::integral_constant<asc_position_quarter_mode, Part>{});
    return reinterpret_cast<vector_uint32_t&>(q);
}

// One FP32 vector spans 64 independent columns. Each exponent covers 32 tokens.
__simd_callee__ inline vector_uint32_t quantize_tokens(__ubuf__ float* x, __ubuf__ uint8_t* dst)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    auto peak = asc_duplicate_scalar(0u);
    for (uint16_t i = 0; i < 32; ++i) peak = asc_max(peak, panel_magnitude(asc_loadalign(x + i * 64), all), all);
    auto e = panel_exponent(peak, all);
    auto inv = asc_shiftleft_scalar(asc_sub(asc_duplicate_scalar(254u), e, all), 23, all);
    const auto mask = asc_create_mask_b8(PAT_VL64);
    for (uint16_t i = 0; i < 32; ++i) {
        auto q = panel_encode<asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>(asc_loadalign(x + i * 64), inv, all);
        auto packed = asc_pack_to_low(asc_pack_to_low(q));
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

// PackZ reduces along columns. Split two rows into quartets so one 8-lane
// block reduction covers a 32-column MX group without narrowing FP32.
__simd_vf__ inline void vf_mx_rows(__ubuf__ float* src, __ubuf__ uint8_t* dst)
{
    using Part = asc_position_quarter_mode;
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto half = asc_create_mask_b8(PAT_VL128);
    const auto four = asc_create_mask_b16(PAT_VL4);
    const auto words = asc_create_mask_b16(PAT_ALL);
    auto i = asc_arange(int32_t(0));
    auto& lanes = reinterpret_cast<vector_uint32_t&>(i);
    auto group = asc_shiftright_scalar(lanes, 3, all);
    auto next = asc_or(lanes, asc_duplicate_scalar(32u), all);
    auto j = asc_arange(int16_t(0));
    auto& indices = reinterpret_cast<vector_uint16_t&>(j);
    auto pair = asc_and(indices, asc_duplicate_scalar(uint16_t(1)), words);
    auto offsets = asc_add(asc_shiftleft_scalar(pair, 4, words), asc_shiftright_scalar(indices, 1, words), words);
    auto sf = reinterpret_cast<__ubuf__ uint16_t*>(dst + 64 * 128);
    for (uint16_t r = 0; r < 64; r += 2) {
        vector_float even0, odd0, even1, odd1, a, b, c, d;
        asc_loadalign_deintlv(even0, odd0, src + r * 128);
        asc_loadalign_deintlv(even1, odd1, src + (r + 1) * 128);
        asc_deintlv(a, c, even0, even1);
        asc_deintlv(b, d, odd0, odd1);
        auto ab = asc_max(panel_magnitude(a, all), panel_magnitude(b, all), all);
        auto cd = asc_max(panel_magnitude(c, all), panel_magnitude(d, all), all);
        auto e = panel_exponent(asc_reduce_max_datablock(asc_max(ab, cd, all), all), all);
        auto scales = asc_pack_to_low(asc_pack_to_low(e));
        auto addr = asc_add_scalar(offsets, uint16_t(r + (r & ~15u)), words);
        asc_scatter(sf, reinterpret_cast<vector_uint16_t&>(scales), addr, four);
        auto inv = asc_gather(asc_shiftleft_scalar(asc_sub(asc_duplicate_scalar(254u), e, all), 23, all), group);
        auto q0 = panel_encode<Part::DISPERSE_FIRST_QUARTER>(a, inv, all);
        auto q1 = panel_encode<Part::DISPERSE_SECOND_QUARTER>(b, inv, all);
        auto q2 = panel_encode<Part::DISPERSE_THIRD_QUARTER>(c, inv, all);
        auto q3 = panel_encode<Part::DISPERSE_FOURTH_QUARTER>(d, inv, all);
        auto packed = asc_or(asc_or(q0, q1, all), asc_or(q2, q3, all), all);
        auto second = asc_gather(packed, next);
        asc_storealign(dst + r * 32, reinterpret_cast<vector_uint8_t&>(packed), 64, 0, half);
        asc_storealign(dst + (r + 1) * 32, reinterpret_cast<vector_uint8_t&>(second), 64, 0, half);
    }
}

// Each slot owns 8192 FP32 elements and their NZ data and scales. The
// caller retires the SIMT producer before entry and flushes before publication.
template <uint32_t Tile, bool Rowwise = false>
__aicore__ inline void pack_mx_panel(__gm__ float* src, __gm__ uint8_t* dst)
{
    static_assert(Tile == 256 || (!Rowwise && Tile == 128));
    constexpr uint32_t base = 16 * 1024, bytes = 64 * (128 * sizeof(float) + 132);
    static_assert(base + 2 * bytes <= 120 * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    kUbEmpty.notify(2);
    kUbEmpty.notify(3);
    for (uint32_t task = 0; task < 8; ++task) {
        const uint32_t slot = task & 1, event = 2 + slot, line = (task / 2) * 64;
        auto in = reinterpret_cast<__ubuf__ uint8_t*>(base + slot * bytes);
        auto out = in + 128 * 64 * sizeof(float);
        const uint32_t k = (task % 2) * 128;
        auto x = src + (Rowwise ? line * 256 + k : k * 256 + line);
        auto tile = dst + (line / Tile * 2 + task % 2) * Tile * 132;
        kUbEmpty.wait(event);
        constexpr uint32_t rows = Rowwise ? 64 : 128, width = Rowwise ? 512 : 256;
        asc_copy_gm2ub_align(in, reinterpret_cast<__gm__ uint8_t*>(x), rows, width, 0, 0, false, cache, 1024, width);
        kInputFull.notify(event);
        kInputFull.wait(event);
        if constexpr (Rowwise)
            vf_mx_rows(reinterpret_cast<__ubuf__ float*>(in), out);
        else
            vf_mx_panel(reinterpret_cast<__ubuf__ float*>(in), out);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        if constexpr (Rowwise)
            asc_copy_ub2gm_align(tile + line * 32, out, 4, 64 * 32, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 Tile * 32, 64 * 32);
        else
            asc_copy_ub2gm(tile + line % Tile * 128, out, 64 * 128);
        asc_copy_ub2gm(tile + Tile * 128 + line % Tile * 4, out + 64 * 128, 64 * 4);
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(2);
    kUbEmpty.wait(3);
}

}  // namespace deep_ep::mega_moe_grad::simd
