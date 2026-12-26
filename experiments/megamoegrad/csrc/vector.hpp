#pragma once

#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp8.h"

namespace megamoegrad {
constexpr unsigned threads = 256, warps = threads / 32;
enum Format : unsigned { F32, BF16, PAIR, WEIGHT, TRANSPOSE_WEIGHT, TRANSPOSE_BF16 };

__simt_callee__ __aicore__ inline float bf(__gm__ uint16_t* x, uint64_t i)
{
    return __uint_as_float(uint32_t(x[i]) << 16);
}

__simt_callee__ __aicore__ inline uint16_t roundBf(float x)
{
    uint32_t u = __float_as_uint(x);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

// Smallest power of two with amax / scale <= 448. Clamp to the
// normal FP32 range so the reciprocal also fits in FP32.
__simt_callee__ __aicore__ inline unsigned scale(float amax)
{
    unsigned bits = __float_as_uint(amax);
    int e = int(bits >> 23) - 8 + ((bits & 0x7fffff) > 0x600000);
    return amax == 0 ? 127u : unsigned(e < 1 ? 1 : e);
}

__simt_callee__ __aicore__ inline uint8_t encode(float x, unsigned e)
{
    return __asc_cvt_float_to_fp8(x * __uint_as_float((254u - e) << 23), __ASC_SATFINITE, __ASC_E4M3);
}

__simt_callee__ __aicore__ inline float decode(uint8_t q, uint8_t sf)
{
    unsigned mag = q & 127;
    float x = mag < 8 ? float(mag) * (1.0f / 512) : __uint_as_float((mag + 960u) << 20);
    return ldexpf(q & 128 ? -x : x, int(sf) - 127);
}

// One warp writes a complete 32-element MX group. A12 holds two
// consecutive [H data bytes, H/32 exponents] records per source token.
__simt_vf__ __aicore__ __launch_bounds__(threads)
void makePair(__gm__ uint16_t* x, __gm__ uint16_t* dy, __gm__ uint8_t* out,
              unsigned rows, unsigned h, unsigned pitch, unsigned core, unsigned cores)
{
    unsigned lane = threadIdx.x % 32;
    for (unsigned g = core * warps + threadIdx.x / 32; g < rows * (h / 32); g += cores * warps) {
        unsigned row = g / (h / 32), col = g % (h / 32);
        uint64_t idx = uint64_t(g) * 32 + lane;
        auto dst = out + uint64_t(row) * pitch;
        for (unsigned j = 0; j < 2; ++j) {
            float val = bf(j ? dy : x, idx);
            unsigned e = scale(asc_reduce_max(fabsf(val)));
            dst[col * 32 + lane] = encode(val, e);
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
template<bool dw>
__simt_vf__ __aicore__ __launch_bounds__(threads)
void pack(__gm__ uint8_t* src, __gm__ uint8_t* sf, __gm__ uint8_t* dst,
          unsigned fmt, unsigned lines, unsigned depth, unsigned pitch,
          unsigned tile, unsigned core, unsigned cores)
{
    unsigned steps = (depth + 127) / 128, groups = steps * 4;
    unsigned padded = (lines + tile - 1) / tile * tile;
    unsigned lane = threadIdx.x % 32;
    unsigned workers = dw ? threads : warps;
    for (unsigned task = core * workers + (dw ? threadIdx.x : threadIdx.x / 32);
         task < padded * groups; task += cores * workers) {
        unsigned line = dw ? task % padded : task / groups;
        unsigned g = dw ? task / padded : task % groups;
        unsigned l = line % tile, j = g % 4;
        auto out = dst + (uint64_t(line / tile) * steps + g / 4) * (tile * 132);
        unsigned s = tile * 128 + ((l / 16 * 2 + j / 2) * 16 + l % 16) * 2 + j % 2;
        if constexpr (dw) {
            float values[32];
            float amax = 0;
            #pragma unroll
            for (unsigned i = 0; i < 32; ++i) {
                unsigned k = g * 32 + i;
                float x = 0;
                if (k < depth && line < lines) {
                    if (fmt == PAIR) {
                        auto row = src + uint64_t(k) * pitch;
                        x = decode(row[line], row[lines + line / 32]);
                    } else if (fmt == BF16) {
                        x = bf(reinterpret_cast<__gm__ uint16_t*>(src), uint64_t(k) * lines + line);
                    } else {
                        x = reinterpret_cast<__gm__ float*>(src)[uint64_t(k) * lines + line];
                    }
                }
                values[i] = x;
                amax = fmaxf(amax, fabsf(x));
            }
            unsigned e = scale(amax);
            out[s] = e;
            #pragma unroll
            for (unsigned i = 0; i < 32; ++i)
                out[(l / 32 * 128 + j * 32 + i) * 32 + l % 32] = encode(values[i], e);
        } else {
            unsigned k = g * 32 + lane;
            unsigned pos = (j * tile + l) * 32 + lane;
            bool valid = line < lines && k < depth;
            if (fmt == PAIR || fmt == TRANSPOSE_WEIGHT) {
                // F1/F2 and saved forward weights already use this K axis.
                auto row = src + uint64_t(line) * pitch;
                uint64_t idx = uint64_t(k) * lines + line;
                out[pos] = !valid ? 0 : fmt == PAIR ? row[k] : src[idx];
                if (!lane)
                    out[s] = !valid ? 127 : fmt == PAIR ? row[depth + g] : sf[uint64_t(g) * lines + line];
            } else {
                float x = 0;
                if (valid) {
                    uint64_t idx = uint64_t(line) * depth + k;
                    if (fmt == WEIGHT) x = decode(src[idx], sf[uint64_t(line / 32) * depth + k]);
                    else if (fmt == F32) x = reinterpret_cast<__gm__ float*>(src)[idx];
                    else x = bf(reinterpret_cast<__gm__ uint16_t*>(src),
                                fmt == BF16 ? idx : uint64_t(k) * lines + line);
                }
                unsigned e = scale(asc_reduce_max(fabsf(x)));
                out[pos] = encode(x, e);
                if (!lane) out[s] = e;
            }
        }
    }
}

// F5, U1 and P1 share dU and the activation. dP never divides by P.
// A recomputed FP32 first layer follows the same BF16 save boundary.
__simt_vf__ __aicore__ __launch_bounds__(threads)
void activate(__gm__ uint16_t* saved, __gm__ float* recomputed, __gm__ float* du,
              __gm__ float* prob, __gm__ float* u, __gm__ float* z, __gm__ float* dp,
              unsigned rows, unsigned width, float limit, unsigned core, unsigned cores)
{
    unsigned lane = threadIdx.x % 32;
    for (unsigned r = (threadIdx.x / 32) * cores + core; r < rows; r += cores * warps) {
        float p = prob ? prob[r] : 1.0f;
        float sum = 0;
        for (unsigned i = lane; i < width; i += 32) {
            uint64_t off = uint64_t(r) * 2 * width + i;
            uint64_t idx = uint64_t(r) * width + i;
            float g = saved ? bf(saved, off) : __uint_as_float(uint32_t(roundBf(recomputed[off])) << 16);
            float v = saved ? bf(saved, off + width) :
                      __uint_as_float(uint32_t(roundBf(recomputed[off + width])) << 16);
            float a = fminf(g, limit), b = fmaxf(-limit, fminf(v, limit));
            float sig = 1.0f / (1.0f + expf(-a));
            float silu = a * sig, act = silu * b;
            float d = du[idx];
            if (u) u[idx] = p * act;
            sum += d * act;
            z[off] = g <= limit ? d * p * b * sig * (1.0f + a * (1.0f - sig)) : 0;
            z[off + width] = fabsf(v) <= limit ? d * p * silu : 0;
        }
        float dot = asc_reduce_add(sum);
        if (dp && lane < 8) dp[uint64_t(r) * 8 + lane] = lane ? 0 : dot;
    }
}

__simt_vf__ __aicore__ __launch_bounds__(threads)
void gatherProb(__gm__ float* dp, __gm__ float* probGrad, uint64_t count, unsigned core, unsigned cores)
{
    uint64_t start = core * threads + threadIdx.x;
    for (uint64_t i = start; i < count; i += cores * threads) probGrad[i] = dp[i * 8];
}

// V4 reads all TopK contributions with one strided MTE2 per stripe.
// Keep the sum in registers and convert once, after adding the shared path.
constexpr unsigned stripe = 256;
__simd_vf__ inline void sumRoutes(__ubuf__ float* src, __ubuf__ uint16_t* dst, unsigned count)
{
    auto mask = asc_create_mask_b32(PAT_ALL);
    for (unsigned j = 0; j < stripe; j += 64) {
        vector_float sum, x;
        asc_loadalign(sum, src + j);
        for (unsigned i = 1; i < count; ++i) {
            asc_loadalign(x, src + i * stripe + j);
            asc_add(sum, sum, x, mask);
        }
        vector_bfloat16_t bf16;
        asc_float2bfloat16_rn(bf16, sum, mask, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(dst + j),
                            reinterpret_cast<vector_float&>(bf16), mask);
    }
}

__aicore__ inline void combine(__gm__ float* dx, __gm__ float* shared, __gm__ uint16_t* out,
                               unsigned rows, unsigned h, unsigned topk, unsigned core, unsigned cores)
{
    constexpr unsigned bytes = stripe * sizeof(float);
    constexpr unsigned bank = 34 * bytes;  // <=32 routed inputs + shared + output
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    unsigned slot = 0;
    for (uint64_t i = core * stripe; i < uint64_t(rows) * h; i += cores * stripe, slot ^= 1) {
        auto ev = slot ? EVENT_ID1 : EVENT_ID0;
        auto src = reinterpret_cast<__ubuf__ float*>(slot * bank);
        auto dst = reinterpret_cast<__ubuf__ uint16_t*>(src + 33 * stripe);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
        asc_copy_gm2ub_align(src, dx + i / h * topk * h + i % h, topk, bytes,
                             0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             uint64_t(h) * sizeof(float), bytes);
        if (shared) asc_copy_gm2ub(src + topk * stripe, shared + i, bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
        asc_sync_wait(PIPE_MTE2, PIPE_V, ev);
        sumRoutes(src, dst, topk + (shared != nullptr));
        asc_sync_notify(PIPE_V, PIPE_MTE3, ev);
        asc_sync_wait(PIPE_V, PIPE_MTE3, ev);
        asc_copy_ub2gm(out + i, dst, stripe * sizeof(uint16_t));
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
    }
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

__simt_vf__ __aicore__ __launch_bounds__(threads)
void clearReturns(__gm__ float* dx, __gm__ float* dp, uint64_t routes, unsigned h, unsigned core, unsigned cores)
{
    uint64_t start = core * threads + threadIdx.x;
    for (uint64_t i = start; i < routes * h; i += cores * threads) dx[i] = 0;
    for (uint64_t i = start; i < routes; i += cores * threads) dp[i * 8] = 0;
}

// Add one FP32 weight contribution to its owner's buffer.
__simd_vf__ inline void addBlock(__ubuf__ float* a, __ubuf__ float* b, unsigned count)
{
    auto mask = asc_create_mask_b32(PAT_ALL);
    for (unsigned i = 0; i < count; i += 64) {
        vector_float x, y;
        asc_loadalign(x, a + i);
        asc_loadalign(y, b + i);
        asc_add(x, x, y, mask);
        asc_storealign(a + i, x, mask);
    }
}

__aicore__ inline void addWeight(__gm__ float* dst, __gm__ float* src, uint64_t count, unsigned core, unsigned cores)
{
    constexpr unsigned block = 8192;
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    unsigned slot = 0;
    for (uint64_t i = core * block; i < count; i += cores * block, slot ^= 1) {
        auto a = reinterpret_cast<__ubuf__ float*>(slot * 2 * block * sizeof(float));
        auto b = a + block;
        auto ev = slot ? EVENT_ID1 : EVENT_ID0;
        unsigned n = count - i < block ? count - i : block;
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
        asc_copy_gm2ub(a, dst + i, n * 4);
        asc_copy_gm2ub(b, src + i, n * 4);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        addBlock(a, b, n);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm(dst + i, a, n * 4);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
    }
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}
} // namespace megamoegrad
