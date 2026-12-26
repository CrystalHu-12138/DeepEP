#pragma once

#include <scheduler/token256.hpp>
#include <simd/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad::token256 {

using simd::Format;

// U1 has no dU dependency. F5 consumes one C3 column, produces both
// Gate and Up stripes and keeps only its local P1 dot product.
template <bool kBackward>
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_stripe(__gm__ uint16_t* gate, __gm__ float* prob, __gm__ Panel* panel,
                                                             __gm__ float* temp, uint32_t rows, uint32_t j, float limit) {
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
            if (!lane && prob)
                panel->partial[j][r] = dot;
        }
    }
}

template <bool kDx>
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_output(__gm__ Panel* panel, uint32_t rows) {
    uint32_t t = threadIdx.x;
    if constexpr (kDx) {
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t i = t; i < H; i += B)
                panel->wire[r][i] = simd::round_bf16(panel->dx[r][i]);
    } else if (t < rows) {
        float sum = 0;
        for (uint32_t j = 0; j < J; ++j)
            sum += panel->partial[j][t];
        panel->dp[t] = sum;
    }
}

template <bool kDw>
__aicore__ inline void pack(uint64_t src, __gm__ uint8_t* dst, Format fmt, uint32_t lines, uint32_t depth, uint32_t tile,
                            uint32_t idx = 0, uint32_t workers = 1, uint64_t sf = 0) {
    asc_vf_call<simd::vf_pack<kDw, true>>(cce::dim3(256), get_ptr<uint8_t>(src), get_ptr<uint8_t>(sf), dst, fmt, lines, depth,
                                          uint32_t(sizeof(Panel::pair[0])), tile, idx, workers);
}

template <bool kBackward>
__aicore__ inline void stripe(const KernelArgs& a, const Expert& e, uint32_t b, uint32_t j) {
    auto s = e.state;
    auto p = e.panels + b;
    auto tmp = &get_ptr<Arena>(a.scratch)->temp[block_idx][0][0];
    uint32_t n = e.count(b);
    asc_vf_call<vf_stripe<kBackward>>(cce::dim3(256), e.gate + b * B * 2 * I, e.shared ? get_ptr<float>(0) : e.prob + b * B, p, tmp,
                                      n, j, a.config.activation_clamp);
    flush();
    if constexpr (!kBackward) {
        pack<true>(addr(tmp), p->us[j], Format::kFloat, B, n, 128);
        flush();
        if (last(&s->block[b].us, J))
            publish(&s->us, b);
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

__aicore__ inline void pack_input(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b, uint32_t idx) {
    auto p = e.panels + b;
    uint32_t n = e.count(b);
    uint64_t pair = e.shared ? w.pair.address(a.local_base(), b * B) : addr(&p->pair[0][0]);
    uint64_t d = pair + layout::mx_bytes(H);
    pack<false>(d, p->d, Format::kPair, n, H, B, idx, kPackShards);
    pack<true>(d, p->ds, Format::kPair, H, n, B, idx, kPackShards);
    pack<true>(e.shared ? a.x + b * B * H * 2 : pair, p->xs, e.shared ? Format::kBfloat16 : Format::kPair, H, n, 128, idx,
               kPackShards);
    flush();
    if (last(&e.state->block[b].packed, kPackShards))
        publish(&e.state->input, b);
}

template <bool kDown>
__aicore__ inline bool pack_weight(const KernelArgs& a, const Workspace& w, const Expert& e) {
    auto s = e.state;
    const uint32_t idx = block_idx;
    if (e.replica && !w.weight_ready.load(a.local_base(), 2 * (e.slot - L) + !kDown))
        return false;
    asc_sync_data_barrier(DSB_DDR);
    uint64_t base = w.weights.address(a.local_base(), e.slot);
    auto data = e.shared ? (kDown ? a.shared_w2 : a.shared_w1) : base + (kDown ? w.expert.w2 : 0);
    auto sf = e.shared ? (kDown ? a.shared_sf2 : a.shared_sf1) : base + (kDown ? w.expert.sf2 : w.expert.sf1);
    pack<false>(data, kDown ? e.packed->w2 : e.packed->w1, sf ? Format::kWeight : Format::kBfloat16, kDown ? I : H,
                kDown ? H : 2 * I, B, idx, P, sf);
    flush();
    last(kDown ? &s->packed2 : &s->packed1, P);
    return true;
}

struct VectorQueue {
    uint32_t us = 0, packed = 0, z = 0;
    bool w2 = false, w1 = false, dp = false, dx = false;

    __aicore__ bool issue(const KernelArgs& a, const Workspace& w, const Expert& e, bool& finished) {
        auto s = e.state;
        const uint32_t core = block_idx;
        const bool output = !e.shared && core < e.blocks;
        Stripes u(e.blocks * J, us), inputs(e.blocks * kPackShards, packed), grad(e.blocks * J, z);
        finished = !(u.pending | inputs.pending | grad.pending) && w2 && w1 && (!output || (dp && dx));
        if (finished)
            return false;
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
            us |= 1u << (i / P);
            stripe<false>(a, e, i / J, i % J);
            return true;
        }
        while (grad.pending) {
            uint32_t i = grad.next();
            if (load(&s->block[i / J].du[i % J])) {
                z |= 1u << (i / P);
                asc_sync_data_barrier(DSB_DDR);
                stripe<true>(a, e, i / J, i % J);
                return true;
            }
        }
        uint32_t pairs = e.shared ? all(e.blocks) : load(&s->pairs);
        while (inputs.pending) {
            uint32_t i = inputs.next();
            if (pairs & (1u << (i / kPackShards))) {
                packed |= 1u << (i / P);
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

} // namespace deep_ep::mega_moe_grad::token256
