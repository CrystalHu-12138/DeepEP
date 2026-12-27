#pragma once

#include <ascend/sync.hpp>

namespace deep_ep::mega_moe_grad::simd {

// A12 dY already uses the required K axis. Move the bytes unchanged,
// splitting each row into four 32-byte NZ blocks in one strided store.
__simd_vf__ inline void vf_mx_dy(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst)
{
    const auto row = asc_create_mask_b8(PAT_VL128);
    // The final 256-byte load ends inside the DMA scale buffer.
    for (uint16_t r = 0; r < 128; ++r) asc_storealign(dst + r * 32, asc_loadalign(src + r * 128), 128, 0, row);

    // MTE2 puts four exponents at the start of each 32-byte block.
    // Split the two pairs per row into [row / 16, K / 64, 16, 2].
    const auto all = asc_create_mask_b32(PAT_ALL);
    auto i = asc_arange(int32_t(0));
    auto index = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(i), 3, all);
    auto sf = reinterpret_cast<__ubuf__ uint32_t*>(src + 128 * 128);
    auto a = asc_gather(sf, index, all);
    auto b = asc_gather(sf + 64 * 8, index, all);
    vector_uint16_t first, second;
    asc_deintlv(first, second, reinterpret_cast<vector_uint16_t&>(a), reinterpret_cast<vector_uint16_t&>(b));
    auto paired = reinterpret_cast<__ubuf__ uint16_t*>(dst + 128 * 128);
    asc_storealign(paired, first, 2, 0, asc_create_mask_b16(PAT_ALL));
    asc_storealign(paired + 16, second, 2, 0, asc_create_mask_b16(PAT_ALL));
}

// Each shard owns disjoint 128-row halves of 256x128 dY tiles. The caller
// retires the two MTE3 credits before the next pack can reuse this UB.
__aicore__ inline void pack_mx_dy(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t hidden, uint32_t pitch,
                                  uint32_t shard, uint32_t shards)
{
    constexpr uint32_t base = 16 * 1024, bytes = 128 * (128 + 32 + 132);
    static_assert(base + 2 * bytes == 89 * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const uint32_t strips = hidden / 128;
    kUbEmpty.notify(2);
    kUbEmpty.notify(3);
    for (uint32_t task = shard, slot = 0; task < 2 * strips; task += shards, slot ^= 1) {
        const uint32_t event = 2 + slot, part = task >= strips, strip = task - part * strips;
        auto x = src + uint64_t(part * 128) * pitch;
        auto in = reinterpret_cast<__ubuf__ uint8_t*>(base + slot * bytes);
        auto out = in + 128 * (128 + 32);
        kUbEmpty.wait(event);
        asc_copy_gm2ub_align(in, x + strip * 128, 128, 128, 0, 0, false, cache, pitch, 128);
        asc_copy_gm2ub_align(in + 128 * 128, x + hidden + strip * 4, 128, 4, 0, 0, false, cache, pitch, 32);
        kInputFull.notify(event);
        kInputFull.wait(event);
        vf_mx_dy(in, out);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        auto tile = dst + uint64_t(strip) * 256 * 132;
        asc_copy_ub2gm_align(tile + part * 128 * 32, out, 4, 128 * 32, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             256 * 32, 128 * 32);
        asc_copy_ub2gm(tile + 256 * 128 + part * 128 * 4, out + 128 * 128, 128 * 4);
        kUbEmpty.notify(event);
    }
    kUbEmpty.wait(2);
    kUbEmpty.wait(3);
}

}  // namespace deep_ep::mega_moe_grad::simd
