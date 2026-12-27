#pragma once

#include <simd/mx_panel.hpp>

namespace deep_ep::mega_moe_grad::simd {

// One BF16 vector covers 128 independent columns. With the sign cleared
// the bit pattern orders magnitudes exactly, including subnormals.
__simd_callee__ inline vector_uint16_t bf16_token_group(__ubuf__ uint16_t* src, __ubuf__ uint8_t* dst)
{
    const auto all = asc_create_mask_b16(PAT_ALL);
    auto zero = asc_duplicate_scalar(uint16_t(0));
    auto peak = zero;
    for (uint16_t r = 0; r < 32; ++r) {
        auto mag = asc_and(asc_loadalign(src + r * 128), asc_duplicate_scalar(uint16_t(0x7fff)), all);
        auto valid = asc_ge(asc_duplicate_scalar(uint16_t(0x7f80)), mag, all);
        peak = asc_max(peak, asc_select(mag, zero, valid), all);
    }
    // BF16 has seven fraction bits. Carry only above 0x60 (448).
    auto power = asc_shiftright_scalar(asc_add_scalar(peak, uint16_t(0x1f), all), 7, all);
    auto scale = asc_add_scalar(asc_max_scalar(power, uint16_t(9), all), uint16_t(-8), all);
    auto e = asc_select(asc_duplicate_scalar(uint16_t(127)), scale, asc_eq_scalar(peak, 0, all));
    auto inv = asc_shiftleft_scalar(asc_sub(asc_duplicate_scalar(uint16_t(254)), e, all), 7, all);

    // Two adjacent BF16 lanes form one word. Zero-extend the two halves
    // into FP32, scale once and round directly to E4M3 in bytes 0 and 2.
    const auto words = asc_create_mask_b32(PAT_ALL);
    auto high = asc_duplicate_scalar(0xffff0000u);
    auto even = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(inv), 16, words);
    auto odd = asc_and(reinterpret_cast<vector_uint32_t&>(inv), high, words);
    using Part = asc_position_quarter_mode;
    for (uint16_t r = 0; r < 32; ++r) {
        auto raw = asc_loadalign(src + r * 128);
        auto lo = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(raw), 16, words);
        auto hi = asc_and(reinterpret_cast<vector_uint32_t&>(raw), high, words);
        auto a = panel_encode<Part::DISPERSE_FIRST_QUARTER>(reinterpret_cast<vector_float&>(lo), even, words);
        auto b = panel_encode<Part::DISPERSE_THIRD_QUARTER>(reinterpret_cast<vector_float&>(hi), odd, words);
        auto pair = asc_or(a, b, words);
        auto q = asc_pack_to_low(reinterpret_cast<vector_uint16_t&>(pair));
        asc_storealign(dst + r * 32, q, 128, 0, asc_create_mask_b8(PAT_VL128));
    }
    return e;
}

__simd_vf__ inline void vf_bf16_tokens(__ubuf__ uint16_t* src, __ubuf__ uint8_t* dst)
{
    const auto all = asc_create_mask_b16(PAT_ALL);
    auto sf = reinterpret_cast<__ubuf__ uint16_t*>(dst + 128 * 128);
    for (uint16_t pair = 0; pair < 2; ++pair) {
        auto x = src + pair * 64 * 128;
        auto data = dst + pair * 64 * 32;
        auto first = bf16_token_group(x, data);
        auto second = bf16_token_group(x + 32 * 128, data + 32 * 32);
        asc_storealign(sf + pair * 16, asc_or(first, asc_shiftleft_scalar(second, 8, all), all), 2, 0, all);
    }
}

// Shared dW1 consumes the original X. Each shard writes complete K=128
// tiles, with paired exponents directly following the four NZ groups.
__aicore__ inline void pack_bf16_tokens(__gm__ uint16_t* src, __gm__ uint8_t* dst, uint32_t hidden, uint32_t shard,
                                        uint32_t shards)
{
    constexpr uint32_t base = 16 * 1024, event = 4;
    static_assert(base + 128 * (256 + 132) <= 96 * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    auto in = reinterpret_cast<__ubuf__ uint8_t*>(base);
    auto out = in + 128 * 256;
    const uint32_t strips = hidden / 128;
    kUbEmpty.notify(event);
    for (uint32_t task = shard; task < 2 * strips; task += shards) {
        const uint32_t part = task >= strips, col = task - part * strips;
        auto x = src + uint64_t(part * 128) * hidden + col * 128;
        kUbEmpty.wait(event);
        asc_copy_gm2ub_align(in, reinterpret_cast<__gm__ uint8_t*>(x), 128, 256, 0, 0, false, cache,
                             uint64_t(hidden) * 2, 256);
        kInputFull.notify(event);
        kInputFull.wait(event);
        vf_bf16_tokens(reinterpret_cast<__ubuf__ uint16_t*>(in), out);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        asc_copy_ub2gm(dst + (uint64_t(col) * 2 + part) * 128 * 132, out, 128 * 132);
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(event);
}

}  // namespace deep_ep::mega_moe_grad::simd
