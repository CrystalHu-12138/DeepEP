#pragma once

#include <ascend/sync.hpp>
#include <scheduler/mega_moe_grad.hpp>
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
    return __asc_cvt_float_to_fp8(x * __uint_as_float((254u - e) << 23), __ASC_SATFINITE, __ASC_E4M3);
}

__simt_callee__ __aicore__ inline float decode_fp8(uint8_t q, uint8_t sf)
{
    uint32_t mag = q & 127;
    float x = mag < 8 ? float(mag) * (1.0f / 512) : __uint_as_float((mag + 960u) << 20);
    return ldexpf(q & 128 ? -x : x, int(sf) - 127);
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
template <bool kWeightGrad>
__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void vf_pack(__gm__ uint8_t* src, __gm__ uint8_t* sf,
                                                                   __gm__ uint8_t* dst, Format format, uint32_t lines,
                                                                   uint32_t depth, uint32_t pitch, uint32_t tile,
                                                                   uint32_t core_idx, uint32_t num_aic)
{
    constexpr uint32_t kTileK = 128, kGroupsPerTile = kTileK / kMxGroupSize;
    constexpr uint32_t kWorkers = kWeightGrad ? kNumThreads : kNumWarps;
    const uint32_t steps = kWeightGrad ? layout::BLOCK_M / kTileK : (depth + kTileK - 1) / kTileK;
    const uint32_t groups = steps * kGroupsPerTile;
    const uint32_t padded = (lines + tile - 1) / tile * tile;
    const uint32_t lane = threadIdx.x % kWarpSize;
    const uint32_t worker_idx = kWeightGrad ? threadIdx.x : threadIdx.x / kWarpSize;
    for (uint32_t task = core_idx * kWorkers + worker_idx; task < padded * groups; task += num_aic * kWorkers) {
        const uint32_t line = kWeightGrad ? task % padded : task / groups;
        const uint32_t g = kWeightGrad ? task / padded : task % groups;
        const uint32_t l = line % tile, j = g % kGroupsPerTile;
        const uint64_t tile_idx = uint64_t(line / tile) * steps + g / kGroupsPerTile;
        auto out = dst + tile_idx * tile * (kTileK + kGroupsPerTile);
        // L1 scale layout [line / 16, K / 64, 16, 2], following the NZ data.
        const uint32_t s = tile * kTileK + ((l / 16 * (kGroupsPerTile / 2) + j / 2) * 16 + l % 16) * 2 + j % 2;
        if constexpr (kWeightGrad) {
            float values[kMxGroupSize];
            float amax = 0;
#pragma unroll
            for (uint32_t i = 0; i < kMxGroupSize; ++i) {
                uint32_t k = g * kMxGroupSize + i;
                float x = 0;
                if (k < depth && line < lines) {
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
            bool valid = line < lines && k < depth;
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

// F5, U1 and P1 share dU and the activation. dP never divides by P.
// A recomputed FP32 first layer follows the same BF16 save boundary.
__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void vf_activation_backward(
    __gm__ uint16_t* saved, __gm__ float* recomputed, __gm__ float* du, __gm__ float* prob, __gm__ float* u,
    __gm__ float* z, __gm__ float* dp, uint32_t rows, uint32_t width, float limit, uint32_t core_idx, uint32_t num_aic)
{
    uint32_t lane = threadIdx.x % 32;
    for (uint32_t r = (threadIdx.x / 32) * num_aic + core_idx; r < rows; r += num_aic * kNumWarps) {
        float p = prob ? prob[r] : 1.0f;
        float sum = 0;
        for (uint32_t i = lane; i < width; i += 32) {
            uint64_t off = uint64_t(r) * 2 * width + i;
            uint64_t idx = uint64_t(r) * width + i;
            float g = saved ? load_bf16(saved, off) : __uint_as_float(uint32_t(round_bf16(recomputed[off])) << 16);
            float v = saved ? load_bf16(saved, off + width)
                            : __uint_as_float(uint32_t(round_bf16(recomputed[off + width])) << 16);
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

__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void vf_gather_prob_grad(__gm__ float* dp,
                                                                               __gm__ float* prob_grad, uint64_t count,
                                                                               uint32_t core_idx, uint32_t num_aic)
{
    uint64_t start = core_idx * kNumThreads + threadIdx.x;
    for (uint64_t i = start; i < count; i += num_aic * kNumThreads) prob_grad[i] = dp[i * 8];
}

// V4 reads all TopK contributions with one strided MTE2 per stripe.
// Keep the sum in registers and convert once, after adding the shared path.
constexpr uint32_t kStripeElements = 256;
__simd_vf__ inline void vf_sum_routes(__ubuf__ float* src, __ubuf__ uint16_t* dst, uint32_t count)
{
    auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint32_t j = 0; j < kStripeElements; j += 64) {
        vector_float sum, x;
        asc_loadalign(sum, src + j);
        for (uint32_t i = 1; i < count; ++i) {
            asc_loadalign(x, src + i * kStripeElements + j);
            asc_add(sum, sum, x, mask);
        }
        vector_bfloat16_t bf16;
        asc_float2bfloat16_rn(bf16, sum, mask, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(dst + j), reinterpret_cast<vector_float&>(bf16), mask);
    }
}

__aicore__ inline void combine(__gm__ float* dx, __gm__ float* shared, __gm__ uint16_t* out, uint32_t rows, uint32_t h,
                               uint32_t topk, uint32_t core_idx, uint32_t num_aic)
{
    constexpr uint32_t bytes = kStripeElements * sizeof(float);
    constexpr uint32_t bank = 34 * bytes;  // <=32 routed inputs + shared + output
    kUbEmpty.notify(0);
    kUbEmpty.notify(1);
    uint32_t slot = 0;
    for (uint64_t i = core_idx * kStripeElements; i < uint64_t(rows) * h; i += num_aic * kStripeElements, slot ^= 1) {
        auto src = reinterpret_cast<__ubuf__ float*>(slot * bank);
        auto dst = reinterpret_cast<__ubuf__ uint16_t*>(src + 33 * kStripeElements);
        kUbEmpty.wait(slot);
        asc_copy_gm2ub_align(src, dx + i / h * topk * h + i % h, topk, bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, uint64_t(h) * sizeof(float), bytes);
        if (shared) asc_copy_gm2ub(src + topk * kStripeElements, shared + i, bytes);
        kInputFull.notify(slot);
        kInputFull.wait(slot);
        vf_sum_routes(src, dst, topk + (shared != nullptr));
        kOutputFull.notify(slot);
        kOutputFull.wait(slot);
        asc_copy_ub2gm(out + i, dst, kStripeElements * sizeof(uint16_t));
        kUbEmpty.notify(slot);
    }
    kUbEmpty.wait(0);
    kUbEmpty.wait(1);
}

__simt_vf__ __aicore__ __launch_bounds__(kNumThreads) void vf_clear_returns(__gm__ float* dx, __gm__ float* dp,
                                                                            uint64_t routes, uint32_t h,
                                                                            uint32_t core_idx, uint32_t num_aic)
{
    uint64_t start = core_idx * kNumThreads + threadIdx.x;
    for (uint64_t i = start; i < routes * h; i += num_aic * kNumThreads) dx[i] = 0;
    for (uint64_t i = start; i < routes; i += num_aic * kNumThreads) dp[i * 8] = 0;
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

__aicore__ inline void add_weight(__gm__ float* dst, __gm__ float* src, uint64_t count, uint32_t core_idx,
                                  uint32_t num_aic)
{
    constexpr uint32_t block = 8192;
    kUbEmpty.notify(0);
    kUbEmpty.notify(1);
    uint32_t slot = 0;
    for (uint64_t i = core_idx * block; i < count; i += num_aic * block, slot ^= 1) {
        auto a = reinterpret_cast<__ubuf__ float*>(slot * 2 * block * sizeof(float));
        auto b = a + block;
        uint32_t n = count - i < block ? count - i : block;
        kUbEmpty.wait(slot);
        asc_copy_gm2ub(a, dst + i, n * 4);
        asc_copy_gm2ub(b, src + i, n * 4);
        kInputFull.notify(0);
        kInputFull.wait(0);
        vf_add_block(a, b, n);
        kOutputFull.notify(0);
        kOutputFull.wait(0);
        asc_copy_ub2gm(dst + i, a, n * 4);
        kUbEmpty.notify(slot);
    }
    kUbEmpty.wait(0);
    kUbEmpty.wait(1);
}
}  // namespace deep_ep::mega_moe_grad::simd

namespace deep_ep::mega_moe_grad::pipeline {

using simd::Format;

// U1 has no dU dependency. F5 consumes one C3 column, produces both
// Gate and Up stripes and keeps only its local P1 dot product.
template <bool kBackward>
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_stripe(__gm__ uint16_t* gate, __gm__ float* prob,
                                                             __gm__ Panel* panel, __gm__ float* temp, uint32_t rows,
                                                             uint32_t j, float limit)
{
    uint32_t lane = threadIdx.x % 32;
    for (uint32_t r = threadIdx.x / 32; r < rows; r += 8) {
        float p = prob ? prob[r] : 1.0f, sum = 0;
        for (uint32_t col = lane; col < B; col += 32) {
            uint32_t idx = r * 2 * I + j * B + col;
            float g = simd::load_bf16(gate, idx), v = simd::load_bf16(gate, idx + I);
            float a = fminf(g, limit), b = fmaxf(-limit, fminf(v, limit));
            float sig = 1.0f / (1.0f + expf(-a)), silu = a * sig;
            if constexpr (kBackward) {
                float d = panel->du[r][j * B + col];
                sum += d * (silu * b);
                temp[r * B + col] = g <= limit ? d * p * b * sig * (1.0f + a * (1.0f - sig)) : 0;
                temp[B * B + r * B + col] = fabsf(v) <= limit ? d * p * silu : 0;
            } else {
                temp[r * B + col] = p * (silu * b);
            }
        }
        if constexpr (kBackward) {
            float dot = asc_reduce_add(sum);
            if (!lane && prob) panel->partial[j][r] = dot;
        }
    }
}

template <bool kDx>
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_output(__gm__ Panel* panel, uint32_t rows)
{
    uint32_t t = threadIdx.x;
    if constexpr (kDx) {
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t i = t; i < H; i += B) panel->wire[r][i] = simd::round_bf16(panel->dx[r][i]);
    } else if (t < rows) {
        float sum = 0;
        for (uint32_t j = 0; j < J; ++j) sum += panel->partial[j][t];
        panel->dp[t] = sum;
    }
}

template <bool kDw>
__aicore__ inline void pack(uint64_t src, __gm__ uint8_t* dst, Format fmt, uint32_t lines, uint32_t depth,
                            uint32_t tile, uint32_t idx = 0, uint32_t workers = 1, uint64_t sf = 0)
{
    asc_vf_call<simd::vf_pack<kDw>>(cce::dim3(256), get_ptr<uint8_t>(src), get_ptr<uint8_t>(sf), dst, fmt, lines, depth,
                                    uint32_t(sizeof(Panel::pair[0])), tile, idx, workers);
}

template <bool kBackward>
__aicore__ inline void stripe(const KernelArgs& a, const Expert& e, uint32_t b, uint32_t j)
{
    auto s = e.state;
    auto p = e.panels + b;
    auto tmp = &get_ptr<Arena>(a.scratch)->temp[block_idx][0][0];
    uint32_t n = e.count(b);
    asc_vf_call<vf_stripe<kBackward>>(cce::dim3(256), e.gate + b * B * 2 * I,
                                      e.shared ? get_ptr<float>(0) : e.prob + b * B, p, tmp, n, j,
                                      a.config.activation_clamp);
    flush();
    if constexpr (!kBackward) {
        pack<true>(addr(tmp), p->us[j], Format::kFloat, B, n, 128);
        flush();
        if (last(&s->block[b].us, J)) publish(&s->us, b);
    } else {
        for (uint32_t h = 0; h < 2; ++h) {
            auto src = addr(tmp + h * B * B);
            pack<false>(src, p->zh[j + h * J], Format::kFloat, n, B, B);
            pack<true>(src, p->zs[j + h * J], Format::kFloat, B, n, B);
        }
        flush();
        publish(&s->filled[j], b);
        publish(&s->block[b].z, j);
    }
}

__aicore__ inline void pack_input(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b, uint32_t idx)
{
    auto p = e.panels + b;
    uint32_t n = e.count(b);
    uint64_t pair = e.shared ? w.pair.address(a.local_base(), b * B) : addr(&p->pair[0][0]);
    uint64_t d = pair + layout::mx_bytes(H);
    pack<false>(d, p->d, Format::kPair, n, H, B, idx, kPackShards);
    pack<true>(d, p->ds, Format::kPair, H, n, B, idx, kPackShards);
    pack<true>(e.shared ? a.x + b * B * H * 2 : pair, p->xs, e.shared ? Format::kBfloat16 : Format::kPair, H, n, 128,
               idx, kPackShards);
    flush();
    if (last(&e.state->block[b].packed, kPackShards)) publish(&e.state->input, b);
}

template <bool kDown>
__aicore__ inline bool pack_weight(const KernelArgs& a, const Workspace& w, const Expert& e)
{
    auto s = e.state;
    const uint32_t idx = block_idx;
    if (e.replica && !w.weight_ready.load(a.local_base(), 2 * (e.slot - L) + !kDown)) return false;
    asc_sync_data_barrier(DSB_DDR);
    uint64_t base = w.weights.address(a.local_base(), e.slot);
    auto data = e.shared ? (kDown ? a.shared_w2 : a.shared_w1) : base + (kDown ? w.expert.w2 : 0);
    auto sf = e.shared ? (kDown ? a.shared_sf2 : a.shared_sf1) : base + (kDown ? w.expert.sf2 : w.expert.sf1);
    pack<false>(data, kDown ? e.packed->w2 : e.packed->w1, sf ? Format::kWeight : Format::kBfloat16, kDown ? I : H,
                kDown ? H : 2 * I, B, idx, e.workers, sf);
    flush();
    last(kDown ? &s->packed2 : &s->packed1, e.workers);
    return true;
}

struct VectorQueue {
    uint32_t us = 0, packed = 0, z = 0;
    bool w2 = false, w1 = false, dp = false, dx = false;

    __aicore__ bool issue(const KernelArgs& a, const Workspace& w, const Expert& e, bool& finished)
    {
        auto s = e.state;
        const uint32_t core = block_idx;
        const bool output = !e.shared && core < e.blocks;
        Stripes u(e.blocks * J, us, e.workers), inputs(e.blocks * kPackShards, packed, e.workers);
        Stripes grad(e.blocks * J, z, e.workers);
        finished = !(u.pending | inputs.pending | grad.pending) && w2 && w1 && (!output || (dp && dx));
        if (finished) return false;
        if (output && !dp && load(&s->block[core].z) == all(J)) {
            asc_sync_data_barrier(DSB_DDR);
            asc_vf_call<vf_output<false>>(cce::dim3(256), e.panels + core, e.count(core));
            flush();
            publish(&s->dp, core);
            dp = true;
            return true;
        }
        if (output && !dx && complete(&s->block[core].dx)) {
            asc_sync_data_barrier(DSB_DDR);
            asc_vf_call<vf_output<true>>(cce::dim3(256), e.panels + core, e.count(core));
            flush();
            publish(&s->dx, core);
            dx = true;
            return true;
        }
        if (u.pending) {
            uint32_t i = u.next();
            us |= 1u << (i / e.workers);
            stripe<false>(a, e, i / J, i % J);
            return true;
        }
        while (grad.pending) {
            uint32_t i = grad.next();
            if (load(&s->block[i / J].du[i % J])) {
                z |= 1u << (i / e.workers);
                asc_sync_data_barrier(DSB_DDR);
                stripe<true>(a, e, i / J, i % J);
                return true;
            }
        }
        uint32_t pairs = e.shared ? all(e.blocks) : load(&s->pairs);
        while (inputs.pending) {
            uint32_t i = inputs.next();
            if (pairs & (1u << (i / kPackShards))) {
                packed |= 1u << (i / e.workers);
                asc_sync_data_barrier(DSB_DDR);
                pack_input(a, w, e, i / kPackShards, i % kPackShards);
                return true;
            }
        }
        if (!w2 && pack_weight<true>(a, w, e)) {
            w2 = true;
            return true;
        }
        if (!w1 && pack_weight<false>(a, w, e)) {
            w1 = true;
            return true;
        }
        return false;
    }
};

}  // namespace deep_ep::mega_moe_grad::pipeline
