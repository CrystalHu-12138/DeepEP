#pragma once

#include <ascend/sync.hpp>

namespace deep_ep::mega_moe_grad::simd {

// A positive normal E4M3 value scaled by 2^(sf-127) has monotonic integer
// code 8*sf + magnitude + 24. The bias leaves room for subnormal inputs.
// Reserve code 0 for zero, independent of the column scale.
__simd_callee__ inline vector_uint16_t weight_code(vector_uint16_t mag, vector_uint16_t sf8, vector_uint16_t normalized,
                                                   vector_bool all)
{
    auto code = asc_add(asc_gather(normalized, mag), sf8, asc_ne_scalar(mag, 0, all));
    // At biased FP32 exponent 255 the scalar decoder returns infinity.
    // Saturate to 448 at output scale 247, also preserving other lanes.
    return asc_select(asc_duplicate_scalar(uint16_t(2126)), code, asc_ge_scalar(code, 2120, all));
}

__simd_callee__ inline void set_word(vector_uint32_t& table, uint32_t index, uint32_t value)
{
    auto i = asc_arange(int32_t(0));
    auto mask = asc_eq_scalar(reinterpret_cast<vector_uint32_t&>(i), index, asc_create_mask_b32(PAT_ALL));
    table = asc_select(asc_duplicate_scalar(value), table, mask);
}

// Rotate 256x128 ND weights into four NZ columns and their paired scales.
// Two rows per iteration, one block reduction for eight independent MX32s.
__simd_vf__ inline void vf_mx_weight(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst)
{
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto one_row = asc_create_mask_b8(PAT_VL128);
    const auto four = asc_create_mask_b16(PAT_VL4);
    vector_uint16_t lanes, normalized;
    asc_arange(reinterpret_cast<vector_int16_t&>(lanes), 0);
    asc_arange(reinterpret_cast<vector_int16_t&>(normalized), 24);
    // Replace entries 0..7 by 0,8,16,20,24,26,28,30 (normalized subnormals).
    auto& norm = reinterpret_cast<vector_uint32_t&>(normalized);
    set_word(norm, 0, 0x00080000);
    set_word(norm, 1, 0x00140010);
    set_word(norm, 2, 0x001a0018);
    set_word(norm, 3, 0x001e001c);

    // Below the first normal, round (8 + (i % 8)) * 2^(i/8 - 4) to nearest
    // even. Indices 32..150 are exact and only need the bias removed.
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

    const auto groups = asc_shiftright_scalar(lanes, 4, all);
    const auto hi = asc_or(lanes, asc_duplicate_scalar(uint16_t(64)), all);
    const auto pair = asc_and(lanes, asc_duplicate_scalar(uint16_t(1)), all);
    const auto offsets = asc_add(asc_shiftleft_scalar(pair, 4, all), asc_shiftright_scalar(lanes, 1, all), all);
    const auto mag_mask = asc_duplicate_scalar(uint16_t(127));
    const auto sign_mask = asc_duplicate_scalar(uint16_t(0x8080));
    const auto even_idx = asc_and(asc_shiftleft_scalar(lanes, 1, all), mag_mask, all);
    const auto odd_idx = asc_add_scalar(even_idx, 1, all);
    auto scale_out = reinterpret_cast<__ubuf__ uint16_t*>(dst + 256 * 128);
    for (uint16_t block = 0; block < 8; ++block) {
        // Duplicate the 128 column exponents for both rows, split even/odd.
        auto sf = asc_loadalign_unpack(src + 256 * 128 + block * 128);
        auto scale = asc_and(reinterpret_cast<vector_uint16_t&>(sf), asc_duplicate_scalar(uint16_t(255)), all);
        scale = asc_shiftleft_scalar(scale, 3, all);
        auto sf0 = asc_gather(scale, even_idx);
        auto sf1 = asc_gather(scale, odd_idx);
#if MEGAMOEGRAD_SPLIT_MX == 2
        // Schedule two independent row pairs together, retaining the same
        // reduction groups, exponent addresses and UB lifetimes.
        for (uint16_t base = 0; base < 32; base += 4) {
#pragma unroll
        for (uint16_t pair_idx = 0; pair_idx < 2; ++pair_idx) {
            uint16_t i = base + 2 * pair_idx;
#else
        for (uint16_t i = 0; i < 32; i += 2) {
#endif
            uint16_t row = block * 32 + i;
            auto data = asc_loadalign(reinterpret_cast<__ubuf__ uint16_t*>(src + row * 128));
            auto lo = weight_code(asc_and(data, mag_mask, all), sf0, normalized, all);
            auto high = asc_shiftright_scalar(data, 8, all);
            auto odd = weight_code(asc_and(high, mag_mask, all), sf1, normalized, all);
            auto peak = asc_reduce_max_datablock(asc_max(lo, odd, all), all);
            // max(1, ceil((peak - 24 - 126) / 8)), with 127 for zero groups.
            auto biased = asc_add_scalar(asc_max_scalar(peak, 151, all), uint16_t(-143), all);
            auto e = asc_select(asc_duplicate_scalar(uint16_t(127)), asc_shiftright_scalar(biased, 3, all),
                                asc_eq_scalar(peak, 0, all));
            auto packed = asc_pack_to_low(e);
            auto addr = asc_add_scalar(offsets, uint16_t(row + (row & ~15u)), all);
            asc_scatter(scale_out, reinterpret_cast<vector_uint16_t&>(packed), addr, four);

            auto shift = asc_gather(asc_shiftleft_scalar(e, 3, all), groups);
            lo = asc_sub(lo, shift, asc_ge(lo, shift, all));
            odd = asc_sub(odd, shift, asc_ge(odd, shift, all));
            auto idx = asc_or(lo, asc_shiftleft_scalar(odd, 8, all), all);
            auto bytes = asc_gather(rounded, reinterpret_cast<vector_uint8_t&>(idx));
            auto result = asc_or(reinterpret_cast<vector_uint16_t&>(bytes), asc_and(data, sign_mask, all), all);
            auto next = asc_gather(result, hi);
            asc_storealign(dst + row * 32, reinterpret_cast<vector_uint8_t&>(result), 256, 0, one_row);
            asc_storealign(dst + (row + 1) * 32, reinterpret_cast<vector_uint8_t&>(next), 256, 0, one_row);
        }
#if MEGAMOEGRAD_SPLIT_MX == 2
        }
#endif
    }
}

template <typename Timer = void>
__aicore__ inline void pack_mx_weight(__gm__ uint8_t* src, __gm__ uint8_t* sf, __gm__ uint8_t* dst, uint32_t lines,
                                      uint32_t depth, uint32_t core, uint32_t workers,
                                      __gm__ uint8_t* remote = nullptr, Timer* timer = nullptr,
                                      uint32_t stage = 0, uint32_t home = 0, uint32_t target = 0)
{
    constexpr uint32_t bytes = 256 * 132;
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const uint32_t steps = depth / 128, tiles = (lines / 256) * steps;
    // Local packers share the vector core with SIMT tail activation. Keep
    // their scratch inside [16,82) KiB. Remote publishers keep both slots.
    constexpr bool publish = !__is_same(Timer, void);
#if MEGAMOEGRAD_SPLIT_MX
    // Local tiles have separate input and output regions. Their lifetimes
    // end on V and MTE3 respectively, so the next read can overlap a store.
    constexpr PipeEvent<PIPE_V, PIPE_MTE2> input_free{0};
    constexpr PipeEvent<PIPE_MTE3, PIPE_V> output_free{0};
    if constexpr (!publish) {
        input_free.notify();
        output_free.notify();
    } else
#endif
    kUbEmpty.notify(0);
    if constexpr (publish) kUbEmpty.notify(1);
    for (uint32_t t = core, slot = 0; t < tiles; t += workers, slot ^= uint32_t(publish)) {
        if constexpr (!__is_same(Timer, void)) timer->begin();
        const uint32_t row = t / steps * 256, col = t % steps * 128;
        auto in = reinterpret_cast<__ubuf__ uint8_t*>(16384 + slot * 2 * bytes);
        auto out = in + bytes;
#if MEGAMOEGRAD_SPLIT_MX
        if constexpr (!publish) input_free.wait();
        else
#endif
        kUbEmpty.wait(slot);
        asc_copy_gm2ub_align(in, src + row * depth + col, 256, 128, 0, 0, false, cache, depth, 128);
        asc_copy_gm2ub_align(in + 256 * 128, sf + row / 32 * depth + col, 8, 128, 0, 0, false, cache, depth, 128);
        kInputFull.notify(slot);
        kInputFull.wait(slot);
#if MEGAMOEGRAD_SPLIT_MX
        if constexpr (!publish) output_free.wait();
#endif
        vf_mx_weight(in, out);
#if MEGAMOEGRAD_SPLIT_MX
        if constexpr (!publish) input_free.notify();
#endif
        kOutputFull.notify(slot);
        kOutputFull.wait(slot);
        // The packed tile already contains the 1024 paired exponent bytes.
        // Queue both stores before returning this UB credit.
        if constexpr (!__is_same(Timer, void))
            asc_copy_ub2gm(remote + uint64_t(t) * bytes, out, bytes);
        asc_copy_ub2gm(dst + uint64_t(t) * bytes, out, bytes);
#if MEGAMOEGRAD_SPLIT_MX
        if constexpr (!publish) output_free.notify();
        else
#endif
        kUbEmpty.notify(slot);
        if constexpr (!__is_same(Timer, void)) timer->issue(stage, home, t, target);
    }
    if constexpr (!__is_same(Timer, void)) timer->begin();
#if MEGAMOEGRAD_SPLIT_MX
    if constexpr (!publish) {
        input_free.wait();
        output_free.wait();
    } else
#endif
    kUbEmpty.wait(0);
    if constexpr (publish) kUbEmpty.wait(1);
}

}  // namespace deep_ep::mega_moe_grad::simd
