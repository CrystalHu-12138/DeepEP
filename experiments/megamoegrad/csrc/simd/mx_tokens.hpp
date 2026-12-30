#pragma once

#include <simd/mx_weight.hpp>

namespace deep_ep::mega_moe_grad::simd {

// A12 supplies one exponent per 32 hidden columns. Keep the columns in
// vector lanes and reduce across 32 tokens. The strided stores directly
// form [column / 32, token, column % 32] without transposing through GM.
__simd_vf__ inline void vf_mx_tokens(__ubuf__ uint8_t* src, __ubuf__ uint16_t* scratch, __ubuf__ uint8_t* dst,
                                     uint32_t rows)
{
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto row_mask = asc_create_mask_b8(PAT_VL128);
    vector_uint16_t lanes, normalized;
    asc_arange(reinterpret_cast<vector_int16_t&>(lanes), 0);
    asc_arange(reinterpret_cast<vector_int16_t&>(normalized), 24);
    auto& norm = reinterpret_cast<vector_uint32_t&>(normalized);
    set_word(norm, 0, 0x00080000);
    set_word(norm, 1, 0x00140010);
    set_word(norm, 2, 0x001a0018);
    set_word(norm, 3, 0x001e001c);
    // Same biased E4M3 code and ties-to-even underflow table as vf_mx_weight.
    vector_uint8_t rounded;
    asc_arange(reinterpret_cast<vector_int8_t&>(rounded), -24);
    auto& lut = reinterpret_cast<vector_uint32_t&>(rounded);
    set_word(lut, 0, 0x01010100);
    set_word(lut, 1, 0x01010101);
    set_word(lut, 2, 0x01010101);
    set_word(lut, 3, 0x02020202);
    set_word(lut, 4, 0x03020202);
    set_word(lut, 5, 0x04040303);
    set_word(lut, 6, 0x06050404);
    set_word(lut, 7, 0x08070606);

    auto group = asc_shiftright_scalar(lanes, 5, all);
    const auto byte = asc_duplicate_scalar(uint16_t(255));
    const auto mag = asc_duplicate_scalar(uint16_t(127));
    const auto sign = asc_duplicate_scalar(uint16_t(0x8000));
    const auto zero = asc_duplicate_scalar(uint16_t(0));
    auto even = zero;
    for (uint16_t j = 0; j < 4; ++j) {
        const uint32_t start = j * 32;
        const uint32_t valid = rows <= start ? 0 : rows - start < 32 ? rows - start : 32;
        auto peak = zero;
        for (uint16_t r = 0; r < valid; ++r) {
            const uint32_t row = start + r;
            auto scales = asc_loadalign_brc_datablock(src + 128 * 128 + row * 32);
            auto expanded = asc_gather(scales, reinterpret_cast<vector_uint8_t&>(group));
            auto sf = asc_and(reinterpret_cast<vector_uint16_t&>(expanded), byte, all);
            auto data = asc_loadalign_unpack(src + row * 128);
            auto& q = reinterpret_cast<vector_uint16_t&>(data);
            auto code = weight_code(asc_and(q, mag, all), asc_shiftleft_scalar(sf, 3, all), normalized, all);
            peak = asc_max(peak, code, all);
            auto signs = asc_and(asc_shiftleft_scalar(q, 8, all), sign, all);
            asc_storealign(scratch + row * 128, asc_or(code, signs, all), all);
        }
        auto biased = asc_add_scalar(asc_max_scalar(peak, 151, all), uint16_t(-143), all);
        auto e = asc_select(mag, asc_shiftright_scalar(biased, 3, all), asc_eq_scalar(peak, 0, all));
        if (!(j & 1)) {
            even = e;
        } else {
            auto paired = asc_or(even, asc_shiftleft_scalar(e, 8, all), all);
            auto out_sf = reinterpret_cast<__ubuf__ uint16_t*>(dst + 128 * 128);
            asc_storealign(out_sf + (j / 2) * 16, paired, 2, 0, all);
        }
        auto shift = asc_shiftleft_scalar(e, 3, all);
        asc_mem_bar(VST_VLD);
        for (uint16_t r = 0; r < valid; ++r) {
            const uint32_t row = start + r;
            auto saved = asc_loadalign(scratch + row * 128);
            auto code = asc_and(saved, asc_duplicate_scalar(uint16_t(0x7fff)), all);
            auto delta = asc_sub(code, shift, asc_ge(code, shift, all));
            auto out = asc_gather(rounded, asc_pack_to_low(delta));
            auto signs = asc_pack_to_low(asc_shiftright_scalar(asc_and(saved, sign, all), 8, all));
            asc_storealign(dst + row * 32, asc_or(out, signs, row_mask), 128, 0, row_mask);
        }
        for (uint16_t r = valid; r < 32; ++r)
            asc_storealign(dst + (start + r) * 32, asc_pack_to_low(zero), 128, 0, row_mask);
    }
}

// A shard owns entire 128-column strips of one K=128 panel. A 256-column
// dY tile is split into disjoint data and exponent halves. X uses 128 columns.
template <uint32_t Tile, bool Single = false>
__aicore__ inline void pack_mx_tokens(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t hidden, uint32_t rows,
                                      uint32_t pitch, uint32_t shard, uint32_t shards)
{
    static_assert(Tile == 128 || Tile == 256);
    constexpr uint32_t bytes = 128 * (128 + 32 + 256 + 132);
    static_assert(16384 + (Single ? 1 : 2) * bytes <= (Single ? 96 : 248) * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const uint32_t strips = hidden / 128;
    kUbEmpty.notify(0);
    if constexpr (!Single) kUbEmpty.notify(1);
    for (uint32_t task = shard, slot = 0; task < 2 * strips; task += shards, slot ^= Single ? 0 : 1) {
        const uint32_t part = task >= strips, col = (task - part * strips) * 128;
        const uint32_t start = part * 128;
        const uint32_t valid = rows <= start ? 0 : rows - start < 128 ? rows - start : 128;
        // Leave the low 16 KiB for VF stack arguments and compiler temporaries.
        auto in = reinterpret_cast<__ubuf__ uint8_t*>(16384 + slot * bytes);
        auto scratch = reinterpret_cast<__ubuf__ uint16_t*>(in + 128 * (128 + 32));
        auto out = in + 128 * (128 + 32 + 256);
        kUbEmpty.wait(slot);
        if (valid) {
            auto p = src + uint64_t(start) * pitch;
            asc_copy_gm2ub_align(in, p + col, valid, 128, 0, 0, false, cache, pitch, 128);
            asc_copy_gm2ub_align(in + 128 * 128, p + hidden + col / 32, valid, 4, 0, 0, false, cache, pitch, 32);
        }
        kInputFull.notify(slot);
        kInputFull.wait(slot);
        vf_mx_tokens(in, scratch, out, valid);
        kOutputFull.notify(slot);
        kOutputFull.wait(slot);
        auto tile = dst + (uint64_t(col / Tile) * 2 + part) * Tile * 132;
        if constexpr (Tile == 128) {
            asc_copy_ub2gm(tile, out, 128 * 132);
        } else {
            asc_copy_ub2gm(tile + (col % Tile) * 128, out, 128 * 128);
            asc_copy_ub2gm(tile + Tile * 128 + (col % Tile) * 4, out + 128 * 128, 128 * 4);
        }
        kUbEmpty.notify(slot);
    }
    kUbEmpty.wait(0);
    if constexpr (!Single) kUbEmpty.wait(1);
}

}  // namespace deep_ep::mega_moe_grad::simd
