#pragma once

#include <ascend/sync.hpp>
#include <scheduler/mega_moe_grad.hpp>
#include <simd/activation.hpp>
#include <simd/activation_grad.hpp>
#include <simd/mx_bf16.hpp>
#include <simd/mx_dy.hpp>
#include <simd/mx_panel.hpp>
#include <simd/mx_tokens.hpp>
#include <simt_api/asc_simt.h>
#include <simt_api/asc_fp8.h>

namespace deep_ep::mega_moe_grad::simd {

constexpr uint32_t kNumThreads = 256, kWarpSize = 32, kNumWarps = kNumThreads / kWarpSize;
constexpr uint32_t kMxGroupSize = 32;
static_assert(kMxGroupSize == kWarpSize);

enum class Format : uint32_t { kFloat, kBfloat16, kPair, kWeight, kWeightTransposed, kBfloat16Transposed };

__simt_callee__ __aicore__ inline float load_bf16(__gm__ uint16_t* x, uint64_t i)
{
    return __uint_as_float(uint32_t(x[i]) << 16);
}

__simt_callee__ __aicore__ inline uint16_t round_bf16(float x)
{
    uint32_t u = __float_as_uint(x);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

// Smallest power of two with amax / scale <= 448. Clamp to the
// normal FP32 range so the reciprocal also fits in FP32.
__simt_callee__ __aicore__ inline uint32_t get_scale_exponent(float amax)
{
    uint32_t bits = __float_as_uint(amax);
    int e = int(bits >> 23) - 8 + ((bits & 0x7fffff) > 0x600000);
    return amax == 0 ? 127u : uint32_t(e < 1 ? 1 : e);
}

__simt_callee__ __aicore__ inline uint8_t encode_fp8(float x, uint32_t e)
{
    // MX decoding can overflow FP32. On 950 DT the SIMT SATFINITE
    // intrinsic maps either infinity to NaN. Saturate just those two bit
    // patterns to signed E4M3 max, leaving NaNs to the original conversion.
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) == 0x7f800000u) return 0x7eu | ((bits >> 24) & 0x80u);
    return __asc_cvt_float_to_fp8(x * __uint_as_float((254u - e) << 23), __ASC_SATFINITE, __ASC_E4M3);
}

__simt_callee__ __aicore__ inline float decode_fp8(uint8_t q, uint8_t sf)
{
    const uint32_t mag = q & 127, sign = uint32_t(q & 128) << 24;
    const uint32_t bits = mag < 8 ? __float_as_uint(float(mag) * 0x1p-9f) : (mag + 960u) << 20;
    // E4M3 exponents range from -9 to +8. Scaling in this interval is exact.
    if (uint32_t(sf) - 10u <= 236u)
        return __uint_as_float(sign | bits) * __uint_as_float(uint32_t(sf) << 23);
    if (!mag) return __uint_as_float(sign);
    const int exp = int(bits >> 23) + int(sf) - 127;
    const uint32_t mantissa = bits & 0x7fffffu;
    // Even the smallest nonzero value is 2^-136. No significand bits are lost.
    if (exp <= 0) return __uint_as_float(sign | ((0x800000u | mantissa) >> (1 - exp)));
    if (exp >= 255) return __uint_as_float(sign | 0x7f800000u);
    return __uint_as_float(sign | (uint32_t(exp) << 23) | mantissa);
}

// One warp writes a complete 32-element MX group. A12 holds two
// consecutive [H data bytes, H/32 exponents] records per source token.
__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void vf_make_pair(__gm__ uint16_t* x, __gm__ uint16_t* dy,
                                                                        __gm__ uint8_t* out, uint32_t rows, uint32_t h,
                                                                        uint32_t pitch, uint32_t core_idx,
                                                                        uint32_t num_aic)
{
    uint32_t lane = threadIdx.x % 32;
    for (uint32_t g = core_idx * kNumWarps + threadIdx.x / 32; g < rows * (h / 32); g += num_aic * kNumWarps) {
        uint32_t row = g / (h / 32), col = g % (h / 32);
        uint64_t idx = uint64_t(g) * 32 + lane;
        auto dst = out + uint64_t(row) * pitch;
        for (uint32_t j = 0; j < 2; ++j) {
            float val = load_bf16(j ? dy : x, idx);
            uint32_t e = get_scale_exponent(asc_reduce_max(fabsf(val)));
            dst[col * 32 + lane] = encode_fp8(val, e);
            if (!lane) dst[h + col] = e;
            dst += h + h / 32;
        }
        if (col == 0 && lane < pitch - 2 * (h + h / 32)) dst[lane] = 0;
    }
}

// Physical input is ND. Pack NZ and paired exponents directly in GM,
// without a separate transpose or a global scale-permutation pass.
// DX reduces along columns. DW threads own adjacent columns and each
// thread reduces 32 successive rows to preserve coalesced GM accesses.
template <bool kWeightGrad, bool kFullWeight = false, uint32_t kStripeTile = 0>
__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void vf_pack(__gm__ uint8_t* src, __gm__ uint8_t* sf,
                                                                   __gm__ uint8_t* dst, Format format, uint32_t lines,
                                                                   uint32_t depth, uint32_t pitch, uint32_t tile,
                                                                   uint32_t core_idx, uint32_t num_aic)
{
    // Complete FP32 activation tiles have no padding. Fold the format, stride
    // and ownership into the VF so each unrolled load has a constant offset.
    if constexpr (kStripeTile) {
        static_assert(kStripeTile == 128 || kStripeTile == 256);
        format = Format::kFloat;
        lines = depth = layout::BLOCK_M;
        tile = kStripeTile;
        core_idx = 0;
        num_aic = 1;
    }
    constexpr uint32_t kTileK = 128, kGroupsPerTile = kTileK / kMxGroupSize;
    constexpr uint32_t kWorkers = kWeightGrad ? kNumThreads : kNumWarps;
    const uint32_t steps = kWeightGrad ? layout::BLOCK_M / kTileK : (depth + kTileK - 1) / kTileK;
    const uint32_t groups = steps * kGroupsPerTile;
    // All callers use 128 or 256 lines per tile.
    const uint32_t padded = (lines + tile - 1) & ~(tile - 1);
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t worker_idx = kWeightGrad ? threadIdx.x : threadIdx.x / kWarpSize;
    // Decompose the starting task and stride once. Carry into the next row
    // without dividing by a runtime shape on each iteration.
    const uint32_t span = kWeightGrad ? padded : groups;
    if (!span) return;
    const uint32_t first = core_idx * kWorkers + worker_idx, stride = num_aic * kWorkers;
    const uint32_t advance = stride / span, delta = stride - advance * span;
    uint32_t outer = first / span, inner = first - outer * span;
    constexpr uint32_t rows = kFullWeight ? kMxGroupSize : 1;
    while (outer < (kWeightGrad ? groups : padded / rows)) {
        const uint32_t line = kWeightGrad ? inner : outer * rows;
        const uint32_t g = kWeightGrad ? outer : inner;
        inner += delta;
        outer += advance + (inner >= span);
        if (inner >= span) inner -= span;
        const uint32_t l = line & (tile - 1), j = g % kGroupsPerTile;
        const uint64_t tile_idx = uint64_t(line >> (tile == 128 ? 7 : 8)) * steps + g / kGroupsPerTile;
        auto out = dst + tile_idx * tile * (kTileK + kGroupsPerTile);
        // L1 scale layout [line / 16, K / 64, 16, 2], following the NZ data.
        const uint32_t s = tile * kTileK + ((l / 16 * (kGroupsPerTile / 2) + j / 2) * 16 + l % 16) * 2 + j % 2;
        if constexpr (kFullWeight) {
            // One warp rotates a 32x32 block from per-column to per-row
            // scales. Reuse each column exponent across all 32 source rows.
            const uint32_t k = g * kMxGroupSize + lane;
            const uint8_t scale = sf[(line / kMxGroupSize) * depth + k];
            const uint32_t pos = (j * tile + l) * kMxGroupSize + lane;
#pragma unroll 4
            for (uint32_t i = 0; i < kMxGroupSize; ++i) {
                float x = decode_fp8(src[(line + i) * depth + k], scale);
                uint32_t e = get_scale_exponent(asc_reduce_max(fabsf(x)));
                out[pos + i * kMxGroupSize] = encode_fp8(x, e);
                if (!lane) out[s + (i / 16) * 64 + (i % 16) * 2] = e;
            }
        } else if constexpr (kWeightGrad) {
            float values[kMxGroupSize];
            float amax = 0;
#pragma unroll
            for (uint32_t i = 0; i < kMxGroupSize; ++i) {
                uint32_t k = g * kMxGroupSize + i;
                float x = 0;
                if (kStripeTile || (k < depth && line < lines)) {
                    if (format == Format::kPair) {
                        auto row = src + uint64_t(k) * pitch;
                        x = decode_fp8(row[line], row[lines + line / 32]);
                    } else if (format == Format::kBfloat16) {
                        x = load_bf16(reinterpret_cast<__gm__ uint16_t*>(src), uint64_t(k) * lines + line);
                    } else {
                        x = reinterpret_cast<__gm__ float*>(src)[uint64_t(k) * lines + line];
                    }
                }
                values[i] = x;
                amax = fmaxf(amax, fabsf(x));
            }
            uint32_t e = get_scale_exponent(amax);
            out[s] = e;
#pragma unroll
            for (uint32_t i = 0; i < kMxGroupSize; ++i)
                out[(l / kMxGroupSize * kTileK + j * kMxGroupSize + i) * kMxGroupSize + l % kMxGroupSize] =
                    encode_fp8(values[i], e);
        } else {
            uint32_t k = g * kMxGroupSize + lane;
            uint32_t pos = (j * tile + l) * kMxGroupSize + lane;
            bool valid = kStripeTile || (line < lines && k < depth);
            if (format == Format::kPair || format == Format::kWeightTransposed) {
                // F1/F2 and saved forward weights already use this K axis.
                auto row = src + uint64_t(line) * pitch;
                uint64_t idx = uint64_t(k) * lines + line;
                out[pos] = !valid ? 0 : format == Format::kPair ? row[k] : src[idx];
                if (!lane)
                    out[s] = !valid ? 127 : format == Format::kPair ? row[depth + g] : sf[uint64_t(g) * lines + line];
            } else {
                float x = 0;
                if (valid) {
                    uint64_t idx = uint64_t(line) * depth + k;
                    if (format == Format::kWeight)
                        x = decode_fp8(src[idx], sf[uint64_t(line / 32) * depth + k]);
                    else if (format == Format::kFloat)
                        x = reinterpret_cast<__gm__ float*>(src)[idx];
                    else
                        x = load_bf16(reinterpret_cast<__gm__ uint16_t*>(src),
                                      format == Format::kBfloat16 ? idx : uint64_t(k) * lines + line);
                }
                uint32_t e = get_scale_exponent(asc_reduce_max(fabsf(x)));
                out[pos] = encode_fp8(x, e);
                if (!lane) out[s] = e;
            }
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void vf_gather_prob_grad(__gm__ float* dp,
                                                                               __gm__ float* prob_grad, uint64_t count,
                                                                               uint32_t core_idx, uint32_t num_aic)
{
    uint64_t start = core_idx * kNumThreads + threadIdx.x;
    for (uint64_t i = start; i < count; i += num_aic * kNumThreads) prob_grad[i] = dp[i * 8];
}

__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void vf_clear_returns(__gm__ float* dx, __gm__ float* dp,
                                                                            uint64_t routes, uint32_t h,
                                                                            uint32_t core_idx, uint32_t num_aic)
{
    uint64_t start = core_idx * kNumThreads + threadIdx.x;
    // A7 and Combine use the first H BF16 values of a 4*H-byte slot.
    // Clear exactly that range even for dropped routes. H is a multiple of 256.
    for (uint64_t r = core_idx; r < routes; r += num_aic)
        for (uint32_t col = threadIdx.x; col < h / 2; col += kNumThreads)
            dx[r * h + col] = 0;
    for (uint64_t i = start; i < routes; i += num_aic * kNumThreads) dp[i * 8] = 0;
}

// Combine drains before dW reuses the same double-buffered
// UB area. Events 2 and 3 are dedicated to Combine.
constexpr uint32_t kDwBlock = 8192;

template <bool Shared>
__simd_vf__ inline void vf_combine8(__ubuf__ uint16_t* routes, __ubuf__ float* initial, __ubuf__ uint16_t* out,
                                    uint32_t n)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto low = asc_create_mask_b16(PAT_VL64);
    for (uint32_t i = 0; i < n; i += 64) {
        vector_float sum;
        if constexpr (Shared) {
            asc_loadalign(sum, initial + i);
        } else {
            sum = asc_duplicate_scalar(0.0f);
        }
        // Vectorize columns only. Keep the shared-first FP32 dependency chain.
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            auto x = asc_loadalign_unpack(routes + k * n + i);
            auto bits = asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(x), 16, all);
            asc_add(sum, sum, reinterpret_cast<vector_float&>(bits), all);
        }
        // Match round_bf16, including the low bit of the retained half on ties.
        auto& u = reinterpret_cast<vector_uint32_t&>(sum);
        auto odd = asc_and(asc_shiftright_scalar(u, 16, all), asc_duplicate_scalar(1u), all);
        auto rounded = asc_add(asc_add_scalar(u, 0x7fffu, all), odd, all);
        asc_storealign(out + i, asc_pack_to_low(asc_shiftright_scalar(rounded, 16, all)), low);
    }
}

__aicore__ inline void combine8(__gm__ uint16_t* dx, __gm__ float* shared, uint64_t stride, __gm__ uint16_t* out,
                                uint32_t core, uint32_t workers, uint32_t tokens, uint32_t h)
{
    constexpr uint32_t base = 16384;
    constexpr uint32_t slots = 2, cols = 1792, bytes = cols * (9 * sizeof(uint16_t) + sizeof(float));
    static_assert(base >= 16384 && base + slots * bytes <= 128 * 1024);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const uint32_t chunks = (h + cols - 1) / cols;
    for (uint32_t s = 0; s < slots; ++s) kUbEmpty.notify(2 + s);
    uint32_t slot = 0;
    for (uint64_t task = core; task < uint64_t(tokens) * chunks; task += workers) {
        const uint32_t row = task / chunks, col = task % chunks * cols;
        const uint32_t n = h - col < cols ? h - col : cols;
        const uint32_t event = 2 + slot;
        auto routes = reinterpret_cast<__ubuf__ uint16_t*>(base + slot * bytes);
        auto initial = reinterpret_cast<__ubuf__ float*>(routes + 8 * cols);
        auto result = reinterpret_cast<__ubuf__ uint16_t*>(initial + cols);
        kUbEmpty.wait(event);
        // A7 fills the first half of each 4*H-byte return slot.
        auto src = dx + uint64_t(row) * 8 * 2 * h + col;
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(routes), reinterpret_cast<__gm__ uint8_t*>(src), 8,
                             n * 2, 0, 0, false, cache, uint64_t(h) * 4, n * 2);
        if (shared) {
            const auto offset = row / layout::BLOCK_M * stride + uint64_t(row % layout::BLOCK_M) * h + col;
            asc_copy_gm2ub(initial, shared + offset, n * 4);
        }
        kInputFull.notify(event);
        kInputFull.wait(event);
        if (shared)
            vf_combine8<true>(routes, initial, result, n);
        else
            vf_combine8<false>(routes, initial, result, n);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        asc_copy_ub2gm(out + uint64_t(row) * h + col, result, n * 2);
        kUbEmpty.notify(event);
        slot = (slot + 1) % slots;
    }
    for (uint32_t s = 0; s < slots; ++s) kUbEmpty.wait(2 + s);
    // Retire both MTE3 -> MTE2 credits on the scalar side before dW.
    constexpr PipeEvent<PIPE_MTE2, PIPE_S> done{2};
    done.notify();
    done.wait();
}

// Add one FP32 weight contribution to its owner's buffer.
__simd_vf__ inline void vf_add_block(__ubuf__ float* a, __ubuf__ float* b, uint32_t count)
{
    auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint32_t i = 0; i < count; i += 64) {
        vector_float x, y;
        asc_loadalign(x, a + i);
        asc_loadalign(y, b + i);
        asc_add(x, x, y, mask);
        asc_storealign(a + i, x, mask);
    }
}

template <bool Triple = false>
__aicore__ inline void add_weight(__gm__ float* dst, __gm__ float* src, uint64_t count, uint32_t core_idx,
                                  uint32_t num_aic)
{
    // Keep three independent read, add and store tiles within the original UB budget.
    constexpr uint32_t block = Triple ? 4096 : kDwBlock;
    constexpr uint32_t slots = Triple ? 3 : 2;
    static_assert(slots * block <= 2 * kDwBlock);
    for (uint32_t s = 0; s < slots; ++s) kUbEmpty.notify(s);
    uint32_t slot = 0;
    for (uint64_t i = core_idx * block; i < count; i += num_aic * block, slot = (slot + 1) % slots) {
        auto a = reinterpret_cast<__ubuf__ float*>(16384 + slot * 2 * block * sizeof(float));
        auto b = a + block;
        uint32_t n = count - i < block ? count - i : block;
        kUbEmpty.wait(slot);
        asc_copy_gm2ub(a, dst + i, n * 4);
        asc_copy_gm2ub(b, src + i, n * 4);
        const auto event = Triple ? slot : 0u;
        kInputFull.notify(event);
        kInputFull.wait(event);
        vf_add_block(a, b, n);
        kOutputFull.notify(event);
        kOutputFull.wait(event);
        asc_copy_ub2gm(dst + i, a, n * 4);
        kUbEmpty.notify(slot);
    }
    for (uint32_t s = 0; s < slots; ++s) kUbEmpty.wait(s);
}
}  // namespace deep_ep::mega_moe_grad::simd

namespace deep_ep::mega_moe_grad::pipeline {

using simd::Format;

// U1 has no dU dependency. F5 consumes one C3 column, produces both
// Gate and Up stripes and keeps only its local P1 dot product.
template <bool kBackward, bool kSavedFull = false>
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_stripe(__gm__ uint16_t* gate, __gm__ float* recomputed,
                                                             __gm__ float* prob, __gm__ float* du,
                                                             __gm__ float* partial, __gm__ float* __restrict__ temp,
                                                             uint32_t rows, uint32_t width, uint32_t j, float limit)
{
    if constexpr (kSavedFull) {
        rows = B;
        limit = __uint_as_float(0x7f800000u);
    }
    // Expose independent BF16 loads and exponentials without changing the
    // eight ordered FP32 contributions per lane or the final warp reduction.
    constexpr uint32_t columns_per_lane = B / 32;
    constexpr uint32_t factor = kSavedFull ? columns_per_lane : 1;
    uint32_t lane = threadIdx.x % 32;
    for (uint32_t r = threadIdx.x / 32; r < rows; r += 8) {
        float p = prob ? prob[r] : 1.0f, sum = 0;
        const uint64_t gate_row = r * 2 * width + j * B + lane;
        const uint64_t du_row = r * width + j * B + lane;
#pragma unroll factor
        for (uint32_t k = 0; k < columns_per_lane; ++k) {
            const uint32_t col = lane + k * 32;
            const uint64_t idx = gate_row + k * 32;
            float g, v;
            if (kSavedFull || gate) {
                g = simd::load_bf16(gate, idx);
                v = simd::load_bf16(gate, idx + width);
            } else {
                g = __uint_as_float(uint32_t(simd::round_bf16(recomputed[idx])) << 16);
                v = __uint_as_float(uint32_t(simd::round_bf16(recomputed[idx + width])) << 16);
            }
            // Keep the original min/max semantics even for signaling BF16 NaNs.
            float a = fminf(g, limit), b = fmaxf(-limit, fminf(v, limit));
            float sig = 1.0f / (1.0f + expf(-a)), silu = a * sig;
            if constexpr (kBackward) {
                float d = du[du_row + k * 32];
                sum += d * (silu * b);
                temp[r * B + col] = g <= limit ? d * p * b * sig * (1.0f + a * (1.0f - sig)) : 0;
                temp[B * B + r * B + col] = fabsf(v) <= limit ? d * p * silu : 0;
            } else {
                temp[r * B + col] = p * (silu * b);
            }
        }
        if constexpr (kBackward) {
            float dot = asc_reduce_add(sum);
            if (!lane && prob) partial[j * B + r] = dot;
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(256) void vf_cast_dx(__gm__ float* dx, __gm__ uint16_t* wire, uint32_t rows,
                                                              uint32_t h)
{
    for (uint32_t i = threadIdx.x; i < rows * h; i += B) wire[i] = simd::round_bf16(dx[i]);
}

__simd_vf__ inline void vf_dx_block(__ubuf__ float* input, __ubuf__ bfloat16_t* output, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto low = asc_create_mask_b16(PAT_VL64);
    for (uint32_t i = 0; i < count; i += 64) {
        vector_float v;
        vector_bfloat16_t bf;
        vector_uint16_t packed;
        asc_loadalign(v, input + i);
        asc_float2bfloat16_rn(bf, v, all, ASC_POSITION_EVEN);
        asc_pack_to_low(packed, reinterpret_cast<vector_uint32_t&>(bf));
        asc_storealign(output + i, reinterpret_cast<vector_bfloat16_t&>(packed), low);
    }
}

// AIV1 owns this UB during CastDx. Both slots drain before publishing the shard.
__aicore__ inline void cast_dx(__gm__ float* dx, __gm__ uint16_t* wire, uint32_t rows, uint32_t h)
{
    if (h % 64) {
        asc_vf_call<vf_cast_dx>(cce::dim3(B), dx, wire, rows, h);
        return;
    }
    constexpr uint32_t chunk = 8192;
    const uint32_t count = rows * h;
    kUbEmpty.notify(0);
    kUbEmpty.notify(1);
    uint32_t slot = 0;
    for (uint32_t i = 0; i < count; i += chunk, slot ^= 1) {
        const uint32_t n = count - i < chunk ? count - i : chunk;
        auto x = reinterpret_cast<__ubuf__ float*>(16384 + slot * chunk * 6);
        auto y = reinterpret_cast<__ubuf__ bfloat16_t*>(x + chunk);
        kUbEmpty.wait(slot);
        asc_copy_gm2ub(x, dx + i, n * 4);
        kInputFull.notify();
        kInputFull.wait();
        vf_dx_block(x, y, n);
        kOutputFull.notify();
        kOutputFull.wait();
        asc_copy_ub2gm(reinterpret_cast<__gm__ bfloat16_t*>(wire + i), y, n * 2);
        kUbEmpty.notify(slot);
    }
    kUbEmpty.wait(0);
    kUbEmpty.wait(1);
}

// Read the completed stripes in a single MTE2 transfer. Retain the
// scalar reduction order, vectorizing only independent token positions.
__simd_vf__ inline void vf_dp_rows(__ubuf__ float* src, __ubuf__ float* out, uint32_t stripes)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint32_t i = 0; i < B; i += 64) {
        vector_float sum = asc_duplicate_scalar(0.0f);
        for (uint32_t j = 0; j < stripes; ++j) {
            vector_float x;
            asc_loadalign(x, src + j * B + i);
            asc_add(sum, sum, x, all);
        }
        asc_storealign(out + i, sum, all);
    }
}

__aicore__ inline void reduce_dp_rows(__gm__ float* src, __gm__ float* dst, uint32_t stripes)
{
    // Up to 64 KiB of partials and 1 KiB of results above the SIMT reservation.
    auto in = reinterpret_cast<__ubuf__ float*>(16384);
    auto out = in + 64 * B;
    asc_copy_gm2ub(in, src, stripes * B * sizeof(float));
    kInputFull.notify();
    kInputFull.wait();
    vf_dp_rows(in, out, stripes);
    kOutputFull.notify();
    kOutputFull.wait();
    asc_copy_ub2gm(dst, out, B * sizeof(float));
    // Caller drains MTE3 before the completion flag and Timer endpoint.
}

__simt_vf__ __aicore__ __launch_bounds__(256) void vf_reduce_dp(__gm__ float* partial, __gm__ float* dp, uint32_t rows,
                                                                uint32_t stripes)
{
    uint32_t t = threadIdx.x;
    if (t >= rows) return;
    float sum = 0;
    for (uint32_t j = 0; j < stripes; ++j) sum += partial[j * B + t];
    dp[t] = sum;
}

template <bool kDw>
__aicore__ inline void pack(uint64_t src, uint64_t dst, Format fmt, uint32_t lines, uint32_t depth, uint32_t tile,
                            uint32_t idx = 0, uint32_t workers = 1, uint64_t sf = 0, uint32_t pitch = 0)
{
    if constexpr (!kDw) {
        if (fmt == Format::kFloat && lines == B && depth == B && tile == 256 && !idx && workers == 1) {
            asc_vf_call<simd::vf_pack<false, false, 256>>(cce::dim3(256), get_ptr<uint8_t>(src), get_ptr<uint8_t>(sf),
                                                          get_ptr<uint8_t>(dst), fmt, B, B, pitch, 256, 0, 1);
            return;
        }
        if (fmt == Format::kWeight && !(lines & (tile - 1)) && !(depth % 128)) {
            asc_vf_call<simd::vf_pack<false, true>>(cce::dim3(256), get_ptr<uint8_t>(src), get_ptr<uint8_t>(sf),
                                                    get_ptr<uint8_t>(dst), fmt, lines, depth, pitch, tile, idx, workers);
            return;
        }
    }
    asc_vf_call<simd::vf_pack<kDw>>(cce::dim3(256), get_ptr<uint8_t>(src), get_ptr<uint8_t>(sf), get_ptr<uint8_t>(dst),
                                    fmt, lines, depth, pitch, tile, idx, workers);
}

template <bool kBackward, typename Timer>
__aicore__ inline void stripe(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b, uint32_t j,
                              Timer& timer)
{
    auto p = e.panel(b);
    auto tmp = w.arena.temp.get_ptr(a.scratch, block_idx);
    uint32_t n = e.count(b);
    timer.begin();
    static_assert(B == 256);
    const bool full = n == B;
    auto gate = e.gate ? e.gate + uint64_t(b) * B * 2 * e.width : get_ptr<uint16_t>(0);
    auto prob = e.shared ? get_ptr<float>(0) : e.prob + b * B;
    const auto limit = a.config.activation_clamp;
    const bool use_simd = full && gate;
    auto staging = get_ptr<float>(p.zh + j * mx_bytes(B * B));
    if (use_simd) {
        if constexpr (kBackward) {
            // Gate PackZ owns this whole tile until it publishes block[b].z.
            static_assert(B * 32 * sizeof(float) <= mx_bytes(B * B));
            simd::activation_grad(gate, prob, get_ptr<float>(p.du), tmp, staging, e.width, j, limit);
        } else {
            simd::activation(gate, prob, tmp, e.width, j, limit);
        }
    } else {
        asc_vf_call<vf_stripe<kBackward>>(cce::dim3(B), gate, get_ptr<float>(p.gate), prob, get_ptr<float>(p.du),
                                          get_ptr<float>(p.partial), tmp, n, e.width, j, limit);
    }
    flush();
    constexpr uint32_t flag = timing::kActivationSimd | (kBackward ? timing::kGrad8 : 0)
                              | (MEGAMOEGRAD_GATE_DMA ? timing::kGateDma : 0);
    if constexpr (Timer::kEnabled) {
        uint32_t coord = use_simd ? b | flag : b;
#if MEGAMOEGRAD_GRAD_PHASE
        if (kBackward && !e.shared) coord |= uint32_t(MEGAMOEGRAD_GRAD_PHASE) << timing::kGradPhaseShift;
#endif
        timer.end(kBackward ? timing::kActivationGrad : timing::kActivation, e.trace_slot(), coord, j);
    }
    if constexpr (!kBackward) {
        timer.begin();
        const auto dst = p.us + j * mx_bytes(B * B);
        if (full && wide_wgrad(e))
            simd::pack_mx_panel<256>(tmp, get_ptr<uint8_t>(dst));
        else if (full)
            simd::pack_mx_panel<128>(tmp, get_ptr<uint8_t>(dst));
        else
            pack<true>(addr(tmp), dst, Format::kFloat, B, n, wide_wgrad(e) ? B : 128);
        flush();
        timer.end(timing::kPackUTokens, e.trace_slot(), b | (full ? timing::kPanelSimd : 0)
                  | (wide_wgrad(e) ? timing::kWideWgrad : 0), j);
        if (last(&e.block[b].us, e.j)) asc_atomic_add(&e.state->us, 1u);
    } else {
        if (use_simd && prob) {
            timer.begin();
            simd::grad_dot(staging, get_ptr<float>(p.partial), j);
            flush();
            timer.end(timing::kGradDot, e.trace_slot(), b, j);
        }
        for (uint32_t h = 0; h < 2; ++h) {
            auto src = addr(tmp + h * B * B);
            auto offset = (j + h * e.j) * mx_bytes(B * B);
            const uint32_t stripe_idx = j + h * e.j;
            timer.begin();
            if (full) {
                simd::pack_mx_panel<256, true>(get_ptr<float>(src), get_ptr<uint8_t>(p.zh + offset));
                // Each panel drains both MTE3 -> MTE2 slot credits before UB
                // reuse. Publish neither z nor filled until the last flush.
#if MEGAMOEGRAD_STREAM_Z
                const bool stream = !e.shared && e.dw1;
#else
                constexpr bool stream = false;
#endif
                if (stream) {
                    timer.issue(timing::kPackZ, e.trace_slot(), b | timing::kPanelSimd, stripe_idx);
                } else {
                    flush();
                    timer.end(timing::kPackZ, e.trace_slot(), b | timing::kPanelSimd, stripe_idx);
                }
                if (!e.dw1) continue;
                timer.begin();
                simd::pack_mx_panel<256>(get_ptr<float>(src), get_ptr<uint8_t>(p.zs + offset));
                if (stream && h == 0) {
                    timer.issue(timing::kPackZTokens, e.trace_slot(), b | timing::kPanelSimd, stripe_idx);
                    continue;
                }
                flush();
                timer.end(timing::kPackZTokens, e.trace_slot(), b | timing::kPanelSimd, stripe_idx);
            } else {
                pack<false>(src, p.zh + offset, Format::kFloat, n, B, B);
                timer.issue(timing::kPackZ, e.trace_slot(), b, stripe_idx);
                if (e.dw1) {
                    timer.begin();
                    pack<true>(src, p.zs + offset, Format::kFloat, B, n, B);
                    timer.issue(timing::kPackZTokens, e.trace_slot(), b, stripe_idx);
                }
            }
        }
        if (!full) flush();
        if (e.dw1) asc_atomic_add(e.filled + j, 1u);
        asc_atomic_add(&e.block[b].z, 1u);
    }
}

template <typename Timer>
__aicore__ inline void pack_input(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b, uint32_t idx,
                                  Timer& timer)
{
    auto p = e.panel(b);
    uint32_t n = e.count(b), pitch = w.pair.stride_bytes;
    uint64_t pair = e.shared ? w.pair.address(a.local_base(), b * B) : p.pair;
    uint64_t d = pair + mx_bytes(e.h);
    static_assert(B == 256);
    const bool full = n == B && !(e.h % 128);
#if MEGAMOEGRAD_EXPERT_PULL
    constexpr bool assist = false;
#else
    const bool assist = !e.shared && asc_get_sub_block_id();
#endif
    uint32_t block = assist ? b | timing::kPackAssist : b;
#if MEGAMOEGRAD_ROTATE_PACK
    if constexpr (Timer::kEnabled)
        if (!e.shared) block |= timing::kRotatePack;
#endif
    timer.begin();
    if (full)
        simd::pack_mx_dy(get_ptr<uint8_t>(d), get_ptr<uint8_t>(p.d), e.h, pitch, idx, kPackShards);
    else
        pack<false>(d, p.d, Format::kPair, n, e.h, B, idx, kPackShards, 0, pitch);
    // Input packers share UB. Retire DMA and SIMT before switching producers.
    flush();
    timer.end(timing::kPackDy, e.trace_slot(), full ? block | timing::kPanelSimd : block, idx);
    if (e.recompute) {
        timer.begin();
        pack<false>(pair, p.xh, Format::kPair, n, e.h, B, idx, kPackShards, 0, pitch);
        flush();
        timer.end(timing::kPackX, e.trace_slot(), block, idx);
    }
    if (e.dw2) {
        timer.begin();
        if (e.shared || assist)
            // Keep both shared and routed AIV1 token packs inside [16, 84.5) KiB.
            simd::pack_mx_tokens<B, true>(get_ptr<uint8_t>(d), get_ptr<uint8_t>(p.ds), e.h, n, pitch, idx, kPackShards);
        else
            simd::pack_mx_tokens<B>(get_ptr<uint8_t>(d), get_ptr<uint8_t>(p.ds), e.h, n, pitch, idx, kPackShards);
        flush();
        timer.end(timing::kPackDyTokens, e.trace_slot(), block | timing::kPanelSimd, idx);
    }
    if (e.dw1) {
        timer.begin();
        const uint64_t x = a.x + uint64_t(b) * B * e.h * 2;
        if (e.shared && full)
            simd::pack_bf16_tokens(get_ptr<uint16_t>(x), get_ptr<uint8_t>(p.xs), e.h, idx, kPackShards, wide_wgrad(e));
        else if (e.shared)
            pack<true>(x, p.xs, Format::kBfloat16, e.h, n, wide_wgrad(e) ? B : 128, idx, kPackShards);
        else if (wide_wgrad(e))
            simd::pack_mx_tokens<B>(get_ptr<uint8_t>(pair), get_ptr<uint8_t>(p.xs), e.h, n, pitch, idx, kPackShards);
        else if (assist)
            simd::pack_mx_tokens<128, true>(get_ptr<uint8_t>(pair), get_ptr<uint8_t>(p.xs), e.h, n, pitch, idx,
                                            kPackShards);
        else
            simd::pack_mx_tokens<128>(get_ptr<uint8_t>(pair), get_ptr<uint8_t>(p.xs), e.h, n, pitch, idx, kPackShards);
        flush();
        timer.end(timing::kPackXTokens, e.trace_slot(), block | (!e.shared || full ? timing::kPanelSimd : 0)
                  | (wide_wgrad(e) ? timing::kWideWgrad : 0), idx);
    }
    if (last(&e.block[b].packed, kPackShards)) asc_atomic_add(&e.state->input, 1u);
}

__aicore__ inline bool help_pack(const KernelArgs& a, const Expert& e)
{
    return !e.shared && !e.recompute && a.config.num_ranks > 1 && e.workers >= kPackShards && e.rows >= 2 * B &&
           !(e.h % 128);
}

// At 28 workers the 64 shards have an eight-shard remainder. Rotate
// only this local job map, keeping the dispatch row and QP owners intact.
__aicore__ inline uint32_t pack_owner(const Expert& e)
{
#if MEGAMOEGRAD_ROTATE_PACK
    return (block_idx + e.workers - e.slot * kPackShards % e.workers) % e.workers;
#else
    return block_idx;
#endif
}

// Both queues use the same physical core mapping. The loser must not touch
// pair, which CastDx may already have reused. Only pack_input publishes packed.
template <typename Timer, typename Pipe = void>
__aicore__ inline bool issue_routed_input(Window& inputs, const KernelArgs& a, const Workspace& w, const Expert& e,
                                          Timer& timer, Pipe* pipe = nullptr)
{
    for (uint32_t mask = inputs.bits; mask; mask &= mask - 1) {
        const uint32_t i = pack_owner(e) + inputs.index(mask) * e.workers;
        const uint32_t b = i / kPackShards, shard = i % kPackShards;
        if (load(&e.block[b].arrived) != e.workers) continue;
        inputs.pop(mask);
        if (help_pack(a, e) && b < e.rows / B && asc_atomic_add(&e.block[b].claimed[shard], 1u)) continue;
        // Readiness probes and lost claims use no UB. Only the winning AIV0
        // needs both dW credits back before reusing the banks for packing.
        if constexpr (!__is_same(Pipe, void)) {
#if MEGAMOEGRAD_URMA && !MEGAMOEGRAD_EXPERT_PULL
            if (pipe) pipe->finish_pending(timer);
#endif
            if (pipe) pipe->drain();
        }
        asc_sync_data_barrier(DSB_DDR);
        pack_input(a, w, e, b, shard, timer);
        return true;
    }
    return false;
}

template <bool kDown, typename Timer>
__aicore__ inline bool pack_weight(const KernelArgs& a, const Workspace& w, const Expert& e, Timer& timer)
{
    const uint32_t idx = block_idx;
    if (e.replica && !w.weight_ready.load(a.local_base(), 2 * (e.slot - e.local) + !kDown)) return false;
    if (w.owner_pack && !e.shared) {
        // Requested homes are produced by AIV0 even when the home is empty.
        // Unrequested homes keep their regular local PackW.
        if (!e.replica && load(&e.state->owner)) return true;
        if (e.replica) {
            timer.begin();
            asc_sync_data_barrier(DSB_DDR);
            timer.end(kDown ? timing::kAcceptW2 : timing::kAcceptW1, e.trace_slot());
            asc_atomic_add(kDown ? &e.state->packed2 : &e.state->packed1, 1u);
            return true;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
    uint64_t base = w.weights.address(a.local_base(), e.slot);
    auto data = e.shared ? (kDown ? a.shared_w2 : a.shared_w1) : base + (kDown ? w.expert.w2 : 0);
    auto sf = e.shared ? (kDown ? a.shared_sf2 : a.shared_sf1) : base + (kDown ? w.expert.sf2 : w.expert.sf1);
#if MEGAMOEGRAD_DATA_FLAG
    if (e.replica) {
        using W = layout::Wire;
        data = w.wire_rx.address(a.local_base(), w.bank * 8 + e.slot - e.local) + (kDown ? 0 : W::w2);
        sf = data + (kDown ? W::n : 2 * W::n);
        const auto end = data + (kDown ? W::w2 : W::weight - W::w2);
        timer.begin();
        const bool ready = asc_load_dev(get_ptr<uint32_t>(end - 4)) == 0xff000000u;
        timer.end(timing::kWeightProbe, e.slot, !kDown, ready);
        if (!ready) return false;
        asc_sync_data_barrier(DSB_DDR);
    }
#endif
    if (!kDown && e.recompute) {
        timer.begin();
        pack<false>(data, e.wt, sf ? Format::kWeightTransposed : Format::kBfloat16Transposed, 2 * e.width, e.h, B, idx,
                    e.workers, sf);
        flush();
        timer.end(timing::kPackW1Transposed, e.trace_slot());
        asc_atomic_add(&e.state->transposed, 1u);
    }
    const uint32_t lines = kDown ? e.width : e.h, depth = kDown ? e.h : 2 * e.width;
    const uint64_t dst = kDown ? e.w2 : e.w1;
    // BF16 splits each tile into four 64-row quarters. Keep warp striping
    // when assigning whole work units would leave workers idle.
    static_assert(B == 256);
    const uint32_t tiles = (lines / B) * (depth / 128);
    const bool use_simd = sf && tiles >= e.workers;
    const bool bf16 = e.shared && !sf && !(lines % B) && !(depth % 128) && tiles * 4 >= e.workers;
    timer.begin();
    if (bf16)
        simd::pack_bf16_weight(get_ptr<uint16_t>(data), get_ptr<uint8_t>(dst), lines, depth, idx, e.workers);
    else if (use_simd)
        simd::pack_mx_weight(get_ptr<uint8_t>(data), get_ptr<uint8_t>(sf), get_ptr<uint8_t>(dst), lines, depth, idx,
                             e.workers);
    else
        pack<false>(data, dst, sf ? Format::kWeight : Format::kBfloat16, lines, depth, B, idx, e.workers, sf);
    flush();
    timer.end(kDown ? timing::kPackW2 : timing::kPackW1, e.trace_slot(), bf16 ? timing::kBf16Weight : use_simd
#if MEGAMOEGRAD_SPLIT_MX
              , use_simd ? uint32_t(MEGAMOEGRAD_SPLIT_MX) : 0u
#endif
    );
    asc_atomic_add(kDown ? &e.state->packed2 : &e.state->packed1, 1u);
    return true;
}

__aicore__ inline bool help_dx(const KernelArgs& a, const Expert& e)
{
    return e.workers <= 32 && help_pack(a, e);
}

struct VectorQueue {
    Window dx_help;  // Optional, never part of vector completion.
    Window u, inputs, grad, dp, dx;
    uint32_t u_owner, grad_owner;
    bool initialized = false, w2 = false, w1 = false;

    template <typename Timer>
    __aicore__ bool issue(const KernelArgs& a, const Workspace& w, const Expert& e, bool& finished, Timer& timer)
    {
        if (!initialized) {
            // Rotate only the logical stripe assignment. Keep the physical
            // core's private scratch, event IDs and completion flags unchanged.
            const uint32_t order = e.replica ? e.slot - e.local : e.slot + e.local;
            const uint32_t step = e.shared ? 0 : e.workers / 4;
            u_owner = (block_idx + e.workers - (order % 4) * step) % e.workers;
            grad_owner = u_owner;
#if MEGAMOEGRAD_GRAD_PHASE
            // Move the short tail of the gradient jobs away from the
            // corresponding U tail. All staging remains private per lane.
            if (!e.shared) grad_owner = (u_owner + e.workers - MEGAMOEGRAD_GRAD_PHASE * step) % e.workers;
#endif
            if (e.dw2) u.init((e.blocks * e.j + e.workers - 1 - u_owner) / e.workers);
            grad.init((e.blocks * e.j + e.workers - 1 - grad_owner) / e.workers);
            if (e.shared) inputs.split(e.blocks * kPackShards, e.workers);
            if (!e.shared) {
#if !MEGAMOEGRAD_EXPERT_PULL
                if (help_pack(a, e)) inputs.split(e.rows / B * kPackShards, e.workers);
#if !MEGAMOEGRAD_URMA
                if (help_dx(a, e)) dx_help.init(e.rows / B);
#endif
#endif
                dp.split(e.blocks, e.workers);
                dx.split(e.blocks * kDxShards, e.workers);
            }
            initialized = true;
        }
        finished = !(u.bits | inputs.bits | grad.bits | dp.bits | dx.bits) && w2 && w1;
        if (finished) return false;
        for (uint32_t op = 0; op < 2; ++op) {
            auto& jobs = op ? dx : dp;
            for (uint32_t mask = jobs.bits; mask; mask &= mask - 1) {
                const uint32_t task = jobs.at(mask, e.workers);
                const uint32_t b = op ? task / kDxShards : task, shard = op ? task % kDxShards : 0;
                if (op ? !complete(e.done(b) + 3 * e.j, e.q) : load(&e.block[b].z) != e.j) continue;
                jobs.pop(mask);
                asc_sync_data_barrier(DSB_DDR);
                auto p = e.panel(b);
                const bool dp_rows = !op && e.count(b) == B && e.j <= 64;
                timer.begin();
                const bool deferred = op && e.stream_dx(b);
                if (op && !deferred) {
                    const uint32_t start = e.count(b) * shard / kDxShards;
                    const uint32_t end = e.count(b) * (shard + 1) / kDxShards;
                    const uint64_t offset = uint64_t(start) * e.h;
                    if (end > start)
                        cast_dx(get_ptr<float>(p.du) + offset, get_ptr<uint16_t>(p.pair) + offset,
                                end - start, e.h);
                } else if (!op) {
                    if (dp_rows)
                        reduce_dp_rows(get_ptr<float>(p.partial), get_ptr<float>(p.dp), e.j);
                    else
                        asc_vf_call<vf_reduce_dp>(cce::dim3(B), get_ptr<float>(p.partial), get_ptr<float>(p.dp), e.count(b),
                                              e.j);
                }
                flush();
                // Four C5 retirement checks still gate both senders and home
                // admission. A deferred shard has not written BF16 to GM.
                timer.end(deferred ? timing::kDxReady : op ? timing::kCastDx : timing::kReduceDp,
                          e.slot, b, dp_rows ? 1u : shard);
                if (op)
                    asc_atomic_add(&e.block[b].dx, 1u);
                else
                    asc_store_dev(&e.block[b].dp, 1u);
                return true;
            }
        }
        if (!w2 && pack_weight<true>(a, w, e, timer)) {
            w2 = true;
            return true;
        }
        for (uint32_t op = 0; op < 2; ++op) {
            auto& jobs = op ? grad : u;
            for (uint32_t mask = jobs.bits; mask; mask &= mask - 1) {
                uint32_t i = (op ? grad_owner : u_owner) + jobs.index(mask) * e.workers;
                uint32_t b = i / e.j, j = i % e.j;
                auto done = e.done(b);
                if (op && !load(done + j)) continue;
                if (e.recompute && (!load(done + e.j + j) || !load(done + 2 * e.j + j))) continue;
                jobs.pop(mask);
                asc_sync_data_barrier(DSB_DDR);
                if (op)
                    stripe<true>(a, w, e, b, j, timer);
                else
                    stripe<false>(a, w, e, b, j, timer);
                return true;
            }
        }
        if (e.shared && inputs.bits) {
            const uint32_t mask = inputs.bits;
            uint32_t i = inputs.at(mask, e.workers), b = i / kPackShards;
            inputs.pop(mask);
            asc_sync_data_barrier(DSB_DDR);
            pack_input(a, w, e, b, i % kPackShards, timer);
            return true;
        }
        if (!w1 && pack_weight<false>(a, w, e, timer)) {
            w1 = true;
            return true;
        }
        return false;
    }
};

}  // namespace deep_ep::mega_moe_grad::pipeline
