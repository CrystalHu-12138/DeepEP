#pragma once

#include <simd/mx_panel.hpp>

namespace deep_ep::mega_moe_grad::simd {

// Compare BF16 magnitudes as unsigned integers. Ignore NaNs in the maximum.
__simd_callee__ inline vector_uint16_t pair_magnitude(vector_uint16_t x, vector_bool all)
{
    auto mag = asc_and(x, asc_duplicate_scalar(uint16_t(0x7fff)), all);
    auto valid = asc_ge(asc_duplicate_scalar(uint16_t(0x7f80)), mag, all);
    return asc_select(mag, asc_duplicate_scalar(uint16_t(0)), valid);
}

// Expand adjacent BF16 columns exactly and round once to E4M3.
__simd_callee__ inline vector_uint8_t pair_encode(vector_uint16_t x, vector_uint16_t inv)
{
    using Part = asc_position_quarter_mode;
    const auto words = asc_create_mask_b32(PAT_ALL);
    auto scale = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(inv), 23, words);
    auto lo = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(x), 16, words);
    auto hi = asc_and(reinterpret_cast<vector_uint32_t&>(x), asc_duplicate_scalar(0xffff0000u), words);
    auto a = panel_encode<Part::DISPERSE_FIRST_QUARTER>(reinterpret_cast<vector_float&>(lo), scale, words);
    auto b = panel_encode<Part::DISPERSE_THIRD_QUARTER>(reinterpret_cast<vector_float&>(hi), scale, words);
    auto pair = asc_or(a, b, words);
    return asc_pack_to_low(reinterpret_cast<vector_uint16_t&>(pair));
}

// Each UB record reserves 256 aligned bytes for scales and padding. GM
// keeps exactly H/32 scales per record and only pads the end of the pair.
__simd_vf__ inline void vf_pair_row(__ubuf__ uint16_t* src, __ubuf__ uint8_t* out, uint32_t h)
{
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto half = asc_create_mask_b8(PAT_VL128);
    auto i = asc_arange(int16_t(0));
    auto& lanes = reinterpret_cast<vector_uint16_t&>(i);
    auto first = asc_shiftright_scalar(lanes, 5, all);
    auto second = asc_add_scalar(first, uint16_t(4), all);
    for (uint16_t part = 0; part < 2; ++part) {
        auto dst = out + part * (h + 256);
        auto sf = reinterpret_cast<__ubuf__ uint16_t*>(dst + h);
        for (uint16_t k = 0; k < h; k += 256) {
            auto x = asc_loadalign(src + part * h + k);
            auto y = asc_loadalign(src + part * h + k + 128);
            vector_uint16_t even, odd;
            asc_deintlv(even, odd, x, y);
            auto mag = asc_max(pair_magnitude(even, all), pair_magnitude(odd, all), all);
            auto peak = asc_reduce_max_datablock(mag, all);
            // Carry above 448. The zero group uses biased exponent 127.
            auto power = asc_shiftright_scalar(asc_add_scalar(peak, uint16_t(0x1f), all), 7, all);
            auto scale = asc_add_scalar(asc_max_scalar(power, uint16_t(9), all), uint16_t(-8), all);
            auto e = asc_select(asc_duplicate_scalar(uint16_t(127)), scale, asc_eq_scalar(peak, 0, all));
            auto packed = asc_pack_to_low(e);
            auto pos = asc_add_scalar(lanes, uint16_t(k / 64), all);
            asc_scatter(sf, reinterpret_cast<vector_uint16_t&>(packed), pos, asc_create_mask_b16(PAT_VL4));
            auto inv = asc_sub(asc_duplicate_scalar(uint16_t(254)), e, all);
            asc_storealign(dst + k, pair_encode(x, asc_gather(inv, first)), 1, 0, half);
            asc_storealign(dst + k + 128, pair_encode(y, asc_gather(inv, second)), 1, 0, half);
        }
    }
    // H is a multiple of 256, so A12 has zero or 16 trailing bytes.
    auto pad = asc_add_scalar(lanes, uint16_t(h / 64), all);
    asc_scatter(reinterpret_cast<__ubuf__ uint16_t*>(out + 2 * h + 256), asc_duplicate_scalar(uint16_t(0)), pad,
                asc_create_mask_b16(PAT_VL8));
}

constexpr uint32_t kPairSlotBytes = 40 * 1024;
__aicore__ inline bool pair_simd(uint32_t rows, uint32_t h, uint32_t pitch, uint32_t workers)
{
    return rows >= workers && h && !(h % 256) && h <= (kPairSlotBytes - 512) / 6 &&
           pitch == ((2 * (h + h / 32) + 31) & ~31u);
}

__aicore__ inline void make_pair_rows(__gm__ uint16_t* x, __gm__ uint16_t* dy, __gm__ uint8_t* out, uint32_t rows,
                                      uint32_t h, uint32_t pitch, uint32_t worker, uint32_t workers)
{
    constexpr uint32_t base = 16 * 1024, bytes = kPairSlotBytes;
    static_assert(base + 2 * bytes == 96 * 1024);
    const uint32_t record = h + h / 32;
    constexpr auto load = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto store = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    kUbEmpty.notify(2);
    kUbEmpty.notify(3);
    for (uint32_t r = worker, slot = 0; r < rows; r += workers, slot ^= 1) {
        const uint32_t event = 2 + slot;
        auto in = reinterpret_cast<__ubuf__ uint8_t*>(base + slot * bytes);
        auto pair = in + 4 * h;
        auto dst = out + uint64_t(r) * pitch;
        const auto offset = uint64_t(r) * h;
        kUbEmpty.wait(event);
        asc_copy_gm2ub_align(in, reinterpret_cast<__gm__ uint8_t*>(x + offset), 1, 2 * h, 0, 0, false, load, 0, 0);
        asc_copy_gm2ub_align(in + 2 * h, reinterpret_cast<__gm__ uint8_t*>(dy + offset), 1, 2 * h, 0, 0, false, load, 0,
                             0);
        kInputFull.notify(event);
        kInputFull.wait(event);
        vf_pair_row(reinterpret_cast<__ubuf__ uint16_t*>(in), pair, h);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        if (pitch == 2 * record) {
            asc_copy_ub2gm_align(dst, pair, 2, record, store, record, h + 256);
        } else {
            asc_copy_ub2gm_align(dst, pair, 1, record, store, 0, 0);
            asc_copy_ub2gm_align(dst + record, pair + h + 256, 1, pitch - record, store, 0, 0);
        }
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(2);
    kUbEmpty.wait(3);
}

}  // namespace deep_ep::mega_moe_grad::simd
