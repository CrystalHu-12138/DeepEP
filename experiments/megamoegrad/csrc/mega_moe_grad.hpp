#pragma once

#include <ascend/gemm.hpp>
#include <comm/metadata.hpp>
#include <scheduler/mega_moe_grad.hpp>
#include <simd/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad::pipeline {

#if MEGAMOEGRAD_DATA_FLAG >= 2
#ifndef MEGAMOEGRAD_DW_TRIPLE
#define MEGAMOEGRAD_DW_TRIPLE 0
#endif
// Same physical AIV0 owns the local accumulation and all remote additions
// to k. A completed bit is private to this lane, including the final drain.
template <typename Timer>
__aicore__ inline bool reduce_shard(const KernelArgs& a, const Workspace& w, Timer& timer,
                                    uint32_t idx, uint32_t k, bool final)
{
    using W = layout::Wire;
    const auto base = a.local_base();
    const auto key = idx * W::shards + k;
    if (w.arena.reduced.load(a.scratch, key)) return false;
    const uint32_t home = w.home_expert.load(base, idx);
    const auto slot = w.bank * a.config.num_return_slots + idx;
    if (!final) {
        if (!w.confirmed.load(base, slot * W::shards + k)) return false;
        for (uint32_t p = 0; p < idx; ++p)
            if (w.home_expert.load(base, p) == home && !w.arena.reduced.load(a.scratch, p * W::shards + k))
                return false;
        Expert e(a, w, home);
        // ZeroEmpty may still be running on AIV1. Defer those homes to Join.
        if (!e.blocks || !Returns::dw_ready(e, k < W::boundary ? kDw2 : kDw1,
                                            k < W::boundary ? k / W::down : (k - W::boundary) / W::up)) return false;
    }
    const auto src = w.grad_rx.address(base, slot) + W::offset(k);
    timer.begin();
    asc_sync_data_barrier(DSB_DDR);
#if MEGAMOEGRAD_DIRECT
    const bool arrived = w.confirmed.load(base, slot * W::shards + k) != 0;
#else
    const bool arrived = asc_load_dev(get_ptr<uint32_t>(src + W::size(k) + 508)) == 0xff000000u;
#endif
    timer.end(timing::kDwProbe, home, idx, k);
    if (!arrived) {
        if (final) asc_atomic_or(w.status.get_ptr(base), layout::kPeerTimeout);
        return false;
    }
    timer.begin();
    const auto dst = k < W::boundary ? a.dw2 + 4ull * W::n * home + k * W::small
                                    : a.dw1 + 8ull * W::n * home + (k - W::boundary) * W::large;
    simd::add_weight<MEGAMOEGRAD_DW_TRIPLE>(get_ptr<float>(dst), get_ptr<float>(src), W::size(k) / 4, 0, 1);
    flush();
    w.arena.reduced.store(a.scratch, 1u, key);
    asc_sync_data_barrier(DSB_DDR);
    timer.end(timing::kDwShardReduce, home, idx, k | (MEGAMOEGRAD_DW_TRIPLE ? 512u : 0u));
    return true;
}
#endif

// Scan shared, then up to eight replica/home pairs per window. Skip blocked slots, including a slot whose
// final tiles are still executing on other cores. No global issue barrier.
template <typename Queue, typename Timer>
__aicore__ inline void compute(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    const uint32_t local = a.config.num_local_experts;
    for (uint32_t first = 0; first < local; first += kSlotsPerWindow) {
        const uint32_t count = local - first < kSlotsPerWindow ? local - first : kSlotsPerWindow;
        Queue queues[2 * kSlotsPerWindow + 1]{};
        PendingFix pending;
        uint32_t done = first ? 1 : 0;
        uint64_t start = asc_get_system_cycle();
        bool helped = false;
#if MEGAMOEGRAD_DATA_FLAG >= 2
        uint32_t probe = 0;
        using W = layout::Wire;
        const uint32_t per_core = (W::shards + W::workers - 1 - block_idx) / W::workers;
        const uint32_t candidates = a.config.accumulate_weight_grad ? 0 : per_core * w.num_contributors.load(a.local_base());
#endif
        while (done != all(2 * count + 1) || helped) {
            bool progress = false;
            // Once this core has issued the current C3 tiles, feed the
            // vector pipeline from a bounded number of upcoming experts.
            // A missed probe always falls through to the normal ready scan.
            uint32_t ahead = 0, oldest = 0;
#if MEGAMOEGRAD_C3_LEAD
            if constexpr (__is_same(Queue, CubeQueue)) {
                oldest = __builtin_ctz(~done);
                if (oldest < 2 * count && queues[oldest].initialized && !queues[oldest].c3.bits)
                    ahead = 2 * count - oldest < MEGAMOEGRAD_C3_LEAD ? 2 * count - oldest : MEGAMOEGRAD_C3_LEAD;
#if MEGAMOEGRAD_C5_GUARD
                // Keep one C3 producer ahead. Only open the second slot once
                // this core has issued its oldest expert's remaining C5 tiles.
                if (ahead > 1 && queues[oldest].c5.bits) ahead = 1;
#endif
            }
#endif
            for (uint32_t scan = 0; scan <= 2 * count + ahead; ++scan) {
                const bool lookahead = scan < ahead;
                const uint32_t i = lookahead ? oldest + 1 + scan : scan - ahead;
                if (done & (1u << i)) continue;
                if constexpr (__is_same(Queue, CubeQueue)) {
                    if (lookahead && queues[i].initialized && !queues[i].c3.bits) continue;
                }
                Expert e(a, w, i ? first + (i <= count ? local + i - 1 : i - count - 1) : 2 * local);
#if MEGAMOEGRAD_EXPERT_PULL
                if constexpr (__is_same(Queue, VectorQueue)) {
                    e.workers = e.vectors;
                    if (block_idx >= e.workers) {
                        done |= 1u << i;
                        continue;
                    }
                }
#endif
                auto s = e.state;
                if (!e.blocks) {
                    done |= 1u << i;
                    continue;
                }
                if (!e.shared && !load(&s->pairs) &&
                    !(e.replica && w.weight_ready.load(a.local_base(), 2 * (e.slot - local))))
                    continue;
                bool finished = false;
                if constexpr (__is_same(Queue, CubeQueue))
                    progress = run_tile(e, queues[i], finished, timer, pending, lookahead,
                                        Timer::kEnabled && lookahead && scan == 1);
                else
                    progress = queues[i].issue(a, w, e, finished, timer);
                if (finished) done |= 1u << i;
                if (progress) break;
            }
            // AIV0 keeps all original jobs. Help only when no regular vector
            // task can issue, and never wait for a particular block.
#if !MEGAMOEGRAD_EXPERT_PULL
            if constexpr (__is_same(Queue, VectorQueue)) {
                for (uint32_t i = 1; !progress && i <= 2 * count; ++i) {
                    auto& inputs = queues[i].inputs;
                    if (!inputs.bits) continue;
                    Expert e(a, w, first + (i <= count ? local + i - 1 : i - count - 1));
                    progress = issue_routed_input(inputs, a, w, e, timer);
                }
                // Prefer replica stripes that can unlock a home. Neither
                // queue waits for readiness here, AIV0 can finish alone.
                helped = false;
                for (uint32_t i = 1; !progress && i <= 2 * count; ++i) {
                    auto& jobs = queues[i].dx_help;
                    if (!jobs.bits) continue;
                    Expert e(a, w, first + (i <= count ? local + i - 1 : i - count - 1));
                    helped = assist_dx(jobs, a, w, e, timer);
                    progress = helped;
                }
            }
#endif
#if MEGAMOEGRAD_DATA_FLAG >= 2
            if constexpr (__is_same(Queue, VectorQueue)) {
                if (!progress && candidates) {
                    progress = reduce_shard(a, w, timer, probe / per_core, block_idx + W::workers * (probe % per_core), false);
                    if (++probe == candidates) probe = 0;
                }
            }
#endif
            if constexpr (__is_same(Queue, CubeQueue)) {
                if (!progress) pending.finish(timer);
            }
            if (progress)
                start = asc_get_system_cycle();
            else if (expired(a, w, start))
                return;
        }
        if constexpr (__is_same(Queue, CubeQueue)) pending.finish(timer);
#if MEGAMOEGRAD_DW_SWEEP
        if constexpr (__is_same(Queue, VectorQueue)) {
            // AIV0 retains its own shards through Join. Use the time
            // before SyncReturns to consume confirmed contributions.
            // One ordered pass, skipping any writer still in flight.
            if (first + count == local && candidates) {
                if constexpr (Timer::kEnabled) {
                    timer.begin();
                    timer.end(timing::kDwSweep, timing::kGlobal, candidates, per_core);
                }
                for (uint32_t i = 0; i < candidates; ++i)
                    reduce_shard(a, w, timer, i / per_core, block_idx + W::workers * (i % per_core), false);
            }
        }
#endif
#if MEGAMOEGRAD_URMA && MEGAMOEGRAD_URMA_DX_BATCH && MEGAMOEGRAD_PREP_DX
        if constexpr (__is_same(Queue, VectorQueue)) {
            if (first + count == local) precast_homes(a, w, timer);
        }
#endif
    }
}

template <typename Timer>
__aicore__ inline void run(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    if ASC_IS_AIC {
#if MEGAMOEGRAD_DGRAD_CORES
        if constexpr (Timer::kEnabled) {
            timer.begin();
            timer.end(timing::kMatrixTeam, timing::kGlobal, MEGAMOEGRAD_DGRAD_CORES,
                      uint32_t(block_idx >= MEGAMOEGRAD_DGRAD_CORES) | (MEGAMOEGRAD_SHARED_TEAM << 1));
        }
#endif
        compute<CubeQueue>(a, w, timer);
    }
    if ASC_IS_AIV {
#if MEGAMOEGRAD_EXPERT_PULL
        if (asc_get_sub_block_id()) {
            communicate(a, w, timer);
#if MEGAMOEGRAD_DATA_FLAG
        } else {
            if (block_idx >= w.send_begin) post_experts(a, w, timer);
            // The QP belongs to AIV1 after release. The same AIV0 may
            // immediately process local routed vectors with its private UB.
            if (block_idx < w.vectors) compute<VectorQueue>(a, w, timer);
#else
        } else if (block_idx >= w.vectors) {
            pull_expert(a, w, timer);
        } else {
            compute<VectorQueue>(a, w, timer);
#endif
        }
#else
        if (asc_get_sub_block_id())
            compute<VectorQueue>(a, w, timer);
        else
            communicate(a, w, timer);
#endif
    }
}

// A7 writes H BF16 values into each FP32-strided return slot. Shared dX stays FP32 until V4.
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_combine(__gm__ uint16_t* dx, __gm__ float* shared,
                                                              uint64_t stride, __gm__ uint16_t* out, uint32_t core,
                                                              uint32_t workers, uint32_t tokens, uint32_t h,
                                                              uint32_t topk)
{
    for (uint64_t i = core * B + threadIdx.x; i < uint64_t(tokens) * h; i += workers * B) {
        uint32_t t = i / h, col = i % h;
        float sum = shared ? shared[t / B * stride + t % B * h + col] : 0.0f;
        for (uint32_t k = 0; k < topk; ++k) sum += simd::load_bf16(dx, (uint64_t(t) * topk + k) * 2 * h + col);
        out[i] = simd::round_bf16(sum);
    }
}

template <typename Timer>
__aicore__ inline void reduce(const KernelArgs& a, const Workspace& w, Timer& timer, uint32_t core, uint32_t workers)
{
    const uint32_t local = a.config.num_local_experts;
    Expert shared(a, w, 2 * local);
    if (a.config.num_tokens) {
        timer.begin();
        auto dx = get_ptr<uint16_t>(w.dx.address(a.local_base()));
        auto initial = get_ptr<float>(shared.blocks ? shared.panel(0).du : 0);
        auto out = get_ptr<uint16_t>(a.dx);
        const uint64_t stride = shared.stride / sizeof(float);
        const auto& c = a.config;
        if (c.num_topk == 8 && c.hidden % 64 == 0) {
            simd::combine8(dx, initial, stride, out, core, workers, c.num_tokens, c.hidden);
            timer.end(timing::kCombine, timing::kGlobal, 1);
        } else {
            asc_vf_call<vf_combine>(cce::dim3(B), dx, initial, stride, out, core, workers, c.num_tokens, c.hidden,
                                    c.num_topk);
            timer.issue(timing::kCombine);
        }
    }
}

template <typename Timer>
__aicore__ inline void accumulate(const KernelArgs& a, const Workspace& w, Timer& timer, uint32_t core, uint32_t workers)
{
    const auto local = a.config.num_local_experts;
    if (a.config.accumulate_weight_grad) {
        for (uint32_t j = 0; j <= local; ++j) {
            Expert e(a, w, j == local ? 2 * local : j);
            if (!e.blocks) continue;
            uint64_t n = uint64_t(e.h) * e.width;
#if MEGAMOEGRAD_DATA_FLAG >= 2
            if (!e.shared) {
                using W = layout::Wire;
                for (uint32_t k = core; k < W::shards; k += workers) {
                    const auto off = (k < W::boundary ? k : k - W::boundary) * W::size(k) / 4;
                    auto dst = k < W::boundary ? get_ptr<float>(a.dw2) + j * n : get_ptr<float>(a.dw1) + 2 * j * n;
                    timer.begin();
                    simd::add_weight(dst + off, (k < W::boundary ? e.dw2 : e.dw1) + off, W::size(k) / 4, 0, 1);
                    flush();
                    timer.end(k < W::boundary ? timing::kAddDw2 : timing::kAddDw1, j, k);
                }
                continue;
            }
#endif
            if (e.dw1) {
                timer.begin();
                simd::add_weight(e.shared ? get_ptr<float>(a.shared_dw1) : get_ptr<float>(a.dw1) + 2 * j * n, e.dw1,
                                 2 * n, core, workers);
                timer.issue(timing::kAddDw1, e.trace_slot());
            }
            if (e.dw2) {
                timer.begin();
                simd::add_weight(e.shared ? get_ptr<float>(a.shared_dw2) : get_ptr<float>(a.dw2) + j * n, e.dw2, n,
                                 core, workers);
                timer.issue(timing::kAddDw2, e.trace_slot());
            }
        }
    }
}

}  // namespace deep_ep::mega_moe_grad::pipeline

namespace deep_ep::mega_moe_grad {

#if MEGAMOEGRAD_URMA
// Up to eight peers. The generation vector is zeroed at runtime creation. Cells
// 0..7 retain the barrier protocol. Each typed cell has one source rank.
constexpr uint32_t kDwBase = 8, kDxBase = 16;

template <typename Timer>
__aicore__ inline void publish_returns(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    const auto base = a.local_base();
    const auto rank = a.config.rank_idx;
    const auto epoch = w.generations.load(base, rank);
#if !MEGAMOEGRAD_EXPERT_PULL
    const uint32_t dx = w.return_masks.load(base) & ~(1u << rank);
#endif
    const uint32_t dw = w.return_masks.load(base, 2);
    // SyncReturns now drains local groups only. Every QP owner has already
    // quieted; neither store below certifies an unconfirmed WQE.
    timer.begin();
    for (uint32_t p = 0; p < a.config.num_ranks; ++p)
        if (dw & (1u << p)) w.generations.store(a.peers[p], epoch, kDwBase + rank);
    asc_sync_data_barrier(DSB_DDR);
    timer.end(timing::kPublishDw, timing::kGlobal, dw, uint32_t(epoch));
#if !MEGAMOEGRAD_EXPERT_PULL
    timer.begin();
    for (uint32_t p = 0; p < a.config.num_ranks; ++p)
        if (dx & (1u << p)) w.generations.store(a.peers[p], epoch, kDxBase + rank);
    asc_sync_data_barrier(DSB_DDR);
    timer.end(timing::kPublishDx, timing::kGlobal, dx, uint32_t(epoch));
#endif
}

template <typename Timer>
__aicore__ inline bool await_returns(const KernelArgs& a, const Workspace& w, Timer& timer,
                                     uint32_t channel, uint32_t sources, int32_t slot)
{
    timer.begin();
    const auto base = a.local_base();
    const auto epoch = w.generations.load(base, a.config.rank_idx);
    const auto start = asc_get_system_cycle();
    bool ok = true;
    for (uint32_t mask = sources; mask && ok; mask &= mask - 1) {
        const auto index = channel + __builtin_ctz(mask);
        while (w.generations.load(base, index) != epoch) {
            if (uint64_t(asc_get_system_cycle()) - start > comm::kPeerTimeoutCycles) {
                asc_atomic_or(w.status.get_ptr(base), layout::kPeerTimeout);
                ok = false;
                break;
            }
        }
    }
    asc_sync_data_barrier(DSB_DDR);
    timer.end(channel == kDwBase ? timing::kWaitDw : timing::kWaitDx, slot, sources, uint32_t(epoch));
    return ok;
}
#endif

template <typename Timer>
__aicore__ inline void reduce_gradients(const KernelArgs& args, const Workspace& workspace, Timer& timer)
{
    const auto& config = workspace.config;
    const auto base = args.local_base();
#if MEGAMOEGRAD_EXPERT_PULL
    const uint32_t core_idx = block_idx, workers = config.num_aic;
    if (asc_get_sub_block_id()) {
#if MEGAMOEGRAD_URMA
        if (!await_returns(args, workspace, timer, kDxBase, workspace.return_masks.load(base, 1), timing::kGlobal))
            return;
#endif
        timer.begin();
        asc_vf_call<simd::vf_gather_prob_grad>(cce::dim3(simd::kNumThreads), workspace.dp.get_ptr(base),
                                               get_ptr<float>(args.dp), uint64_t(config.num_tokens) * config.num_topk,
                                               core_idx, workers);
        pipeline::flush();
        timer.end(timing::kGatherDp);
        pipeline::reduce(args, workspace, timer, core_idx, workers);
        return;
    }
#else
    const uint32_t core_idx = block_idx * 2 + asc_get_sub_block_id();
    const uint32_t workers = 2 * config.num_aic;
#if !MEGAMOEGRAD_URMA
    timer.begin();
    asc_vf_call<simd::vf_gather_prob_grad>(cce::dim3(simd::kNumThreads), workspace.dp.get_ptr(base),
                                           get_ptr<float>(args.dp), uint64_t(config.num_tokens) * config.num_topk,
                                           core_idx, workers);
    pipeline::flush();
    timer.end(timing::kGatherDp);
    pipeline::reduce(args, workspace, timer, core_idx, workers);
#endif
#endif
    pipeline::accumulate(args, workspace, timer, core_idx, workers);
    const uint32_t count = workspace.num_contributors.load(base);
    const uint64_t n = workspace.weight_elements;
    // Each core owns the same FP32 stripes throughout the reduction.
    // Slots are ordered by (compute rank, replica index), never arrival time.
    for (uint32_t idx = 0; idx < count; ++idx) {
        const uint32_t home = workspace.home_expert.load(base, idx);
#if MEGAMOEGRAD_URMA
        const auto writer = workspace.arena.target.load(args.scratch, idx) / config.num_local_experts;
        if (!await_returns(args, workspace, timer, kDwBase, 1u << writer, home)) return;
#endif
#if MEGAMOEGRAD_DATA_FLAG >= 2
        for (uint32_t k = core_idx; k < layout::Wire::shards; k += workers)
            pipeline::reduce_shard(args, workspace, timer, idx, k, true);
#else
        auto grad = workspace.dw.get_ptr(base, idx);
        timer.begin();
        simd::add_weight(get_ptr<float>(args.dw1) + home * 2 * n, grad, 2 * n, core_idx, workers);
        timer.issue(timing::kReduceDw1, home, idx);
        timer.begin();
        simd::add_weight(get_ptr<float>(args.dw2) + home * n, grad + 2 * n, n, core_idx, workers);
        timer.issue(timing::kReduceDw2, home, idx);
#endif
    }
#if MEGAMOEGRAD_URMA && !MEGAMOEGRAD_EXPERT_PULL
    if (!await_returns(args, workspace, timer, kDxBase, workspace.return_masks.load(base, 1), timing::kGlobal))
        return;
    timer.begin();
    asc_vf_call<simd::vf_gather_prob_grad>(cce::dim3(simd::kNumThreads), workspace.dp.get_ptr(base),
                                           get_ptr<float>(args.dp), uint64_t(config.num_tokens) * config.num_topk,
                                           core_idx, workers);
    pipeline::flush();
    timer.end(timing::kGatherDp);
    pipeline::reduce(args, workspace, timer, core_idx, workers);
#endif
}

}  // namespace deep_ep::mega_moe_grad
