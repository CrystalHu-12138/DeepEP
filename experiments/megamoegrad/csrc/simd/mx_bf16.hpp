#pragma once

#include <simd/mx_panel.hpp>

namespace deep_ep::mega_moe_grad::simd {

// Clearing the sign orders magnitudes exactly, including subnormals.
__simd_callee__ inline vector_uint16_t bf16_magnitude(vector_uint16_t x, vector_bool all)
{
    auto mag = asc_and(x, asc_duplicate_scalar(uint16_t(0x7fff)), all);
    auto valid = asc_ge(asc_duplicate_scalar(uint16_t(0x7f80)), mag, all);
    return asc_select(mag, asc_duplicate_scalar(uint16_t(0)), valid);
}

__simd_callee__ inline vector_uint16_t bf16_exponent(vector_uint16_t peak, vector_bool all)
{
    // BF16 has seven fraction bits. Carry only above 0x60 (448).
    auto power = asc_shiftright_scalar(asc_add_scalar(peak, uint16_t(0x1f), all), 7, all);
    auto scale = asc_add_scalar(asc_max_scalar(power, uint16_t(9), all), uint16_t(-8), all);
    return asc_select(asc_duplicate_scalar(uint16_t(127)), scale, asc_eq_scalar(peak, 0, all));
}

// Two adjacent BF16 lanes form one word. Expand the two halves to FP32,
// scale once and round directly to E4M3 in bytes 0 and 2.
__simd_callee__ inline vector_uint8_t bf16_encode(vector_uint16_t raw, vector_uint32_t even, vector_uint32_t odd)
{
    using Part = asc_position_quarter_mode;
    const auto words = asc_create_mask_b32(PAT_ALL);
    auto lo = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(raw), 16, words);
    auto hi = asc_and(reinterpret_cast<vector_uint32_t&>(raw), asc_duplicate_scalar(0xffff0000u), words);
    auto a = panel_encode<Part::DISPERSE_FIRST_QUARTER>(reinterpret_cast<vector_float&>(lo), even, words);
    auto b = panel_encode<Part::DISPERSE_THIRD_QUARTER>(reinterpret_cast<vector_float&>(hi), odd, words);
    auto pair = asc_or(a, b, words);
    return asc_pack_to_low(reinterpret_cast<vector_uint16_t&>(pair));
}

__simd_callee__ inline vector_uint16_t bf16_token_group(__ubuf__ uint16_t* src, __ubuf__ uint8_t* dst)
{
    const auto all = asc_create_mask_b16(PAT_ALL);
    auto peak = asc_duplicate_scalar(uint16_t(0));
    for (uint16_t r = 0; r < 32; ++r) peak = asc_max(peak, bf16_magnitude(asc_loadalign(src + r * 128), all), all);
    auto e = bf16_exponent(peak, all);
    auto inv = asc_shiftleft_scalar(asc_sub(asc_duplicate_scalar(uint16_t(254)), e, all), 7, all);
    const auto words = asc_create_mask_b32(PAT_ALL);
    auto high = asc_duplicate_scalar(0xffff0000u);
    auto even = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(inv), 16, words);
    auto odd = asc_and(reinterpret_cast<vector_uint32_t&>(inv), high, words);
    for (uint16_t r = 0; r < 32; ++r) {
        auto q = bf16_encode(asc_loadalign(src + r * 128), even, odd);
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
                                        uint32_t shards, bool wide = false)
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
        if (wide) {
            // Two independent 128-column strips form one NZ tile.
            // Keep the scale plane contiguous after both data halves.
            auto panel = dst + (uint64_t(col / 2) * 2 + part) * 256 * 132;
            asc_copy_ub2gm(panel + (col % 2) * 128 * 128, out, 128 * 128);
            asc_copy_ub2gm(panel + 256 * 128 + (col % 2) * 128 * 4, out + 128 * 128, 128 * 4);
        } else {
            asc_copy_ub2gm(dst + (uint64_t(col) * 2 + part) * 128 * 132, out, 128 * 132);
        }
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(event);
}

// Two rows give eight K=32 groups. Splitting even/odd columns turns
// each group into a single 16-lane block for the magnitude reduction.
__simd_vf__ inline void vf_bf16_weight(__ubuf__ uint16_t* src, __ubuf__ uint8_t* dst)
{
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto words = asc_create_mask_b32(PAT_ALL);
    const auto row = asc_create_mask_b8(PAT_VL128);
    auto i = asc_arange(int16_t(0));
    auto& lanes = reinterpret_cast<vector_uint16_t&>(i);
    auto first = asc_shiftright_scalar(lanes, 5, all);
    auto second = asc_add_scalar(first, uint16_t(4), all);
    auto pair = asc_and(lanes, asc_duplicate_scalar(uint16_t(1)), all);
    auto offsets = asc_add(asc_shiftleft_scalar(pair, 4, all), asc_shiftright_scalar(lanes, 1, all), all);
    auto sf = reinterpret_cast<__ubuf__ uint16_t*>(dst + 64 * 128);
    for (uint16_t r = 0; r < 64; r += 2) {
        auto x = asc_loadalign(src + r * 128);
        auto y = asc_loadalign(src + (r + 1) * 128);
        vector_uint16_t even, odd;
        asc_deintlv(even, odd, x, y);
        auto mag = asc_max(bf16_magnitude(even, all), bf16_magnitude(odd, all), all);
        auto e = bf16_exponent(asc_reduce_max_datablock(mag, all), all);
        auto scales = asc_pack_to_low(e);
        auto addr = asc_add_scalar(offsets, uint16_t(r + (r & ~15u)), all);
        asc_scatter(sf, reinterpret_cast<vector_uint16_t&>(scales), addr, asc_create_mask_b16(PAT_VL4));
        // Each adjacent pair of columns uses the same FP32 reciprocal.
        auto inv = asc_sub(asc_duplicate_scalar(uint16_t(254)), e, all);
        auto a = asc_gather(inv, first);
        auto b = asc_gather(inv, second);
        auto s0 = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(a), 23, words);
        auto s1 = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(b), 23, words);
        asc_storealign(dst + r * 32, bf16_encode(x, s0, s0), 64, 0, row);
        asc_storealign(dst + (r + 1) * 32, bf16_encode(y, s1, s1), 64, 0, row);
    }
}

// Workers own disjoint 64-row quarters of each 256x128 NZ weight tile.
__aicore__ inline void pack_bf16_weight(__gm__ uint16_t* src, __gm__ uint8_t* dst, uint32_t lines, uint32_t depth,
                                        uint32_t core, uint32_t workers)
{
    constexpr uint32_t base = 16 * 1024, bytes = 64 * (256 + 132);
    static_assert(base + 2 * bytes <= 96 * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const uint32_t steps = depth / 128, tasks = (lines / 64) * steps;
    kUbEmpty.notify(2);
    kUbEmpty.notify(3);
    for (uint32_t t = core, slot = 0; t < tasks; t += workers, slot ^= 1) {
        const uint32_t event = 2 + slot, tile = t / 4, start = (t % 4) * 64;
        const uint32_t line = tile / steps * 256 + start, col = tile % steps * 128;
        auto x = src + uint64_t(line) * depth + col;
        auto in = reinterpret_cast<__ubuf__ uint8_t*>(base + slot * bytes);
        auto out = in + 64 * 256;
        kUbEmpty.wait(event);
        asc_copy_gm2ub_align(in, reinterpret_cast<__gm__ uint8_t*>(x), 64, 256, 0, 0, false, cache, uint64_t(depth) * 2,
                             256);
        kInputFull.notify(event);
        kInputFull.wait(event);
        vf_bf16_weight(reinterpret_cast<__ubuf__ uint16_t*>(in), out);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        auto nz = dst + uint64_t(tile) * 256 * 132;
        asc_copy_ub2gm_align(nz + start * 32, out, 4, 64 * 32, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 256 * 32,
                             64 * 32);
        asc_copy_ub2gm(nz + 256 * 128 + start * 4, out + 64 * 128, 64 * 4);
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(2);
    kUbEmpty.wait(3);
}

}  // namespace deep_ep::mega_moe_grad::simd
