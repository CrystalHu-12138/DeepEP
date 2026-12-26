#pragma once

#include <ascend/token256.hpp>
#include <comm/token256.hpp>
#include <simd/token256.hpp>

namespace deep_ep::mega_moe_grad::token256 {

// Scan S, R0..R7, H0..H7. Skip blocked slots, including a slot whose
// final tiles are still executing on other cores. No global issue barrier.
template <typename Queue>
__aicore__ inline void compute(const KernelArgs& a, const Workspace& w) {
    Queue queues[2 * L + 1]{};
    uint32_t done = 0;
    uint64_t start = asc_get_system_cycle();
    while (done != all(2 * L + 1)) {
        bool progress = false;
        for (uint32_t i = 0; i <= 2 * L; ++i) {
            if (done & (1u << i))
                continue;
            Expert e(a, w, i ? (i - 1 + L) % (2 * L) : kShared);
            auto s = e.state;
            if (!e.blocks) {
                done |= 1u << i;
                continue;
            }
            if (!e.shared && !load(&s->pairs) && !(e.replica && w.weight_ready.load(a.local_base(), 2 * (e.slot - L))))
                continue;
            bool finished = false;
            if constexpr (__is_same(Queue, CubeQueue))
                progress = run_tile(e, queues[i], finished);
            else
                progress = queues[i].issue(a, w, e, finished);
            if (finished)
                done |= 1u << i;
            if (progress)
                break;
        }
        if (progress)
            start = asc_get_system_cycle();
        else if (expired(a, w, start))
            return;
    }
}

__aicore__ inline void run(const KernelArgs& a, const Workspace& w) {
    if ASC_IS_AIC {
        compute<CubeQueue>(a, w);
    }
    if ASC_IS_AIV {
        if (asc_get_sub_block_id())
            compute<VectorQueue>(a, w);
        else
            communicate(a, w);
    }
}

// Same symmetric row stride as the generic FP32 path, but A7 writes
// only H BF16 values. The shared branch stays in FP32 until V4.
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_combine(__gm__ uint16_t* dx, __gm__ Panel* shared, __gm__ uint16_t* out,
                                                              uint32_t core) {
    for (uint32_t i = core * B + threadIdx.x; i < T * H; i += P * B) {
        uint32_t t = i / H, col = i % H;
        float sum = shared[t / B].dx[t % B][col];
        for (uint32_t k = 0; k < 8; ++k)
            sum += simd::load_bf16(dx, (t * 8 + k) * 2 * H + col);
        out[i] = simd::round_bf16(sum);
    }
}

__aicore__ inline void reduce(const KernelArgs& a, const Workspace& w) {
    const uint32_t core = block_idx;
    Expert shared(a, w, kShared);
    asc_vf_call<vf_combine>(cce::dim3(256), get_ptr<uint16_t>(w.dx.address(a.local_base())), shared.panels, get_ptr<uint16_t>(a.dx),
                            core);
    if (a.config.accumulate_weight_grad) {
        for (uint32_t j = 0; j <= L; ++j) {
            Expert e(a, w, j == L ? kShared : j);
            if (!e.blocks)
                continue;
            constexpr uint32_t n = H * I;
            simd::add_weight(e.shared ? get_ptr<float>(a.shared_dw1) : get_ptr<float>(a.dw1) + 2 * j * n, e.dw1, 2 * n, core, P);
            simd::add_weight(e.shared ? get_ptr<float>(a.shared_dw2) : get_ptr<float>(a.dw2) + j * n, e.dw2, n, core, P);
        }
    }
}

} // namespace deep_ep::mega_moe_grad::token256
