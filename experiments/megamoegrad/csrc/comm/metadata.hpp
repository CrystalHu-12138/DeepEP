#pragma once

#include <comm/mega_moe_grad.hpp>
#include <simd/mega_moe_grad.hpp>
#include <simd/mx_pair.hpp>

namespace deep_ep::mega_moe_grad::comm {

// Forward already grouped the rows. Locate each run directly without
// sorting, exchanging counts or reading any routing data back to the host.
__simt_callee__ __aicore__ inline uint32_t lower_bound(__gm__ layout::SourceRow* rows, uint32_t n, uint32_t slot)
{
    uint32_t lo = 0;
    while (lo < n) {
        uint32_t m = lo + (n - lo) / 2;
        if (rows[m].slot < slot)
            lo = m + 1;
        else
            n = m;
    }
    return lo;
}

__simt_vf__ __aicore__ __launch_bounds__(simd::kNumThreads) void vf_find_expert_runs(
    __gm__ layout::SourceRow* rows, __gm__ int32_t* plan, __gm__ uint32_t* starts, __gm__ uint32_t* requests,
    __gm__ uint32_t* error, uint32_t n, uint32_t num_local_experts, uint32_t rank_idx, uint32_t num_ranks,
    uint32_t core_idx, uint32_t num_aic, __gm__ uint32_t* visited, uint32_t num_max_tokens_per_rank)
{
    for (uint32_t t = core_idx * simd::kNumThreads + threadIdx.x; t < num_ranks * num_max_tokens_per_rank;
         t += simd::kNumThreads * num_aic)
        visited[t] = 0;
    for (uint32_t s = core_idx * simd::kNumThreads + threadIdx.x; s <= 2 * num_local_experts;
         s += simd::kNumThreads * num_aic) {
        uint32_t begin = lower_bound(rows, n, s);
        starts[s] = begin;
        if (s < num_local_experts || s == 2 * num_local_experts) continue;
        uint32_t j = s - num_local_experts;
        int g = plan ? plan[rank_idx * num_local_experts + j] : -1;
        bool active = begin < n && rows[begin].slot == s;
        bool invalid = g < -1 || (active && g == -1);
        if (g >= 0) {
            invalid |= uint32_t(g) >= num_ranks * num_local_experts || uint32_t(g) / num_local_experts == rank_idx;
            for (uint32_t k = 0; k < j; ++k) invalid |= plan[rank_idx * num_local_experts + k] == g;
        }
        if (invalid) asc_atomic_or(error, layout::kInvalidReplica);
        requests[j] = active && !invalid ? uint32_t(g) + 1 : 0;
    }
}

__simt_vf__ __aicore__ __launch_bounds__(simd::kNumThreads) void vf_bind_rows(
    __gm__ layout::SourceRow* rows, __gm__ float* prob, __gm__ float* aligned, __gm__ uint32_t* lengths,
    __gm__ uint32_t* error, uint32_t n, uint32_t num_local_experts, uint32_t num_topk, uint32_t num_ranks,
    uint32_t core_idx, uint32_t num_aic, __gm__ uint32_t* visited, uint32_t num_max_tokens_per_rank)
{
    for (uint32_t i = core_idx * simd::kNumThreads + threadIdx.x; i < n; i += num_aic * simd::kNumThreads) {
        auto& r = rows[i];
        if (r.slot >= 2 * num_local_experts || (i && r.slot < rows[i - 1].slot) || r.src_rank_idx >= num_ranks ||
            r.token_idx >= lengths[r.src_rank_idx] || r.topk_idx >= num_topk) {
            asc_atomic_or(error, layout::kInvalidRoute);
        } else {
            uint32_t bit = 1u << r.topk_idx;
            if (asc_atomic_or(visited + r.src_rank_idx * num_max_tokens_per_rank + r.token_idx, bit) & bit)
                asc_atomic_or(error, layout::kDuplicateRoute);
            if (aligned) aligned[i] = prob[uint64_t(r.token_idx) * num_topk + r.topk_idx];
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(simd::kNumThreads) void vf_zero_empty(__gm__ uint32_t* starts,
                                                                               __gm__ float* w1, __gm__ float* w2,
                                                                               uint32_t slots, uint64_t elements,
                                                                               uint32_t core_idx, uint32_t num_aic)
{
    for (uint32_t s = 0; s < slots; ++s) {
        if (starts && starts[s] != starts[s + 1]) continue;
        for (uint64_t j = core_idx * simd::kNumThreads + threadIdx.x; j < elements; j += num_aic * simd::kNumThreads) {
            uint64_t i = s * elements + j;
            if (w1) w1[2 * i] = w1[2 * i + 1] = 0;
            if (w2) w2[i] = 0;
        }
    }
}

// Owner scans active requests in rank/replica order. Unused plan entries
// cannot consume a return slot. The plan barrier publishes both endpoints.
__aicore__ inline void bind_plan(const KernelArgs& a, const Workspace& w)
{
    auto base = a.local_base();
    uint32_t count = 0, local = a.config.num_local_experts;
    const auto& c = a.config;
    bool eligible = a.gate && c.num_ranks > 1 && !(c.hidden % 256) && !(c.intermediate_hidden % 256)
                    && w.weight_elements / (256 * 128) >= c.num_aic;
    for (uint32_t peer = 0; peer < a.config.num_ranks; ++peer) {
        if (peer == a.config.rank_idx) continue;
        for (uint32_t j = 0; j < local; ++j) {
            uint32_t g = w.replica_request.load(a.peers[peer], j);
            if (!g || (g - 1) / local != a.config.rank_idx) continue;
            if (count >= a.config.num_return_slots) {
                w.error.store(base, w.error.load(base) | layout::kNoReturnSlot);
                return;
            }
            auto owner = &w.arena.slot.get_ptr(a.scratch, (g - 1) % local)->owner;
            if (asc_atomic_add(owner, 1u)) eligible = false;
            w.home_expert.store(base, (g - 1) % local, count);
            w.return_slot.store(a.peers[peer], count, j);
            w.arena.target.store(a.scratch, peer * local + j, count++);
        }
    }
    w.owner_vote.store(base, uint32_t(eligible));
    w.num_contributors.store(base, count);
}

__simt_vf__ __aicore__ __launch_bounds__(256) void vf_clear_queues(__gm__ uint32_t* queue, uint64_t words,
                                                                   uint32_t core, uint32_t workers)
{
    for (uint64_t i = core * 256 + threadIdx.x; i < words; i += workers * 256) queue[i] = 0;
}

__aicore__ inline bool make_pair(__gm__ uint16_t* x, __gm__ uint16_t* dy, __gm__ uint8_t* out, uint32_t rows,
                                 uint32_t h, uint32_t pitch, uint32_t worker, uint32_t workers)
{
    const bool use_simd = simd::pair_simd(rows, h, pitch, workers);
    if (use_simd)
        simd::make_pair_rows(x, dy, out, rows, h, pitch, worker, workers);
    else
        asc_vf_call<simd::vf_make_pair>(cce::dim3(simd::kNumThreads), x, dy, out, rows, h, pitch, worker, workers);
    return use_simd;
}

template <typename Timer>
__aicore__ inline bool build_metadata(const KernelArgs& args, Workspace& workspace, Timer& timer)
{
    const auto& config = workspace.config;
    const auto base = args.local_base();
    const uint32_t core_idx = block_idx;
    if ASC_IS_AIV {
        if (core_idx == 0 && asc_get_sub_block_id() == 0) {
            timer.begin();
            workspace.status.store(base, 0);
            workspace.num_tokens.store(base, config.num_tokens);
            workspace.error.store(base, 0);
            workspace.num_contributors.store(base, 0);
            workspace.pipelined.store(base, 0);
            for (uint32_t i = 0; i < 2 * config.num_local_experts; ++i) workspace.weight_ready.store(base, 0, i);
            timer.end(timing::kInitMetadata);
        }
    }
    sync_groups();

    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            timer.begin();
            asc_vf_call<vf_find_expert_runs>(cce::dim3(simd::kNumThreads), get_ptr<layout::SourceRow>(args.rows),
                                             get_ptr<int32_t>(args.plan), workspace.expert_start.get_ptr(base),
                                             workspace.replica_request.get_ptr(base), workspace.error.get_ptr(base),
                                             config.num_rows, config.num_local_experts, config.rank_idx,
                                             config.num_ranks, core_idx, config.num_aic,
                                             get_ptr<uint32_t>(args.scratch), config.num_max_tokens_per_rank);
            timer.issue(timing::kFindRuns);
        }
        timer.begin();
        asc_vf_call<simd::vf_clear_returns>(
            cce::dim3(simd::kNumThreads), workspace.dx.get_ptr(base), workspace.dp.get_ptr(base),
            uint64_t(config.num_tokens) * config.num_topk, config.hidden, 2 * core_idx + asc_get_sub_block_id(), 2 * config.num_aic);
        timer.issue(timing::kClearReturns);
    }
    if (!sync_peers(args, workspace, timer, timing::kSyncRoutes)) return false;
    const uint32_t workers = 2 * config.num_aic;
    uint32_t worker = 0;
    bool pair_simd = false;
    if ASC_IS_AIV {
        if (core_idx == 0 && !asc_get_sub_block_id()) {
            timer.begin();
            for (uint32_t i = 0; i < config.num_ranks; ++i)
                workspace.peer_tokens.store(base, workspace.num_tokens.load(args.peers[i]), i);
            timer.end(timing::kExchangeLengths);
        }
        worker = 2 * core_idx + asc_get_sub_block_id();
        timer.begin();
        pair_simd = make_pair(get_ptr<uint16_t>(args.x), get_ptr<uint16_t>(args.dy), workspace.pair.get_ptr(base),
                              config.num_tokens, config.hidden, uint32_t(workspace.pair.stride_bytes), worker, workers);
    }
    // Timestamp at the existing group drain, before waiting for other lanes.
    asc_sync();
    if ASC_IS_AIV {
        timer.end(timing::kMakePair, timing::kGlobal, pair_simd ? worker | timing::kPanelSimd : worker, workers);
    }
    sync_groups<true>();
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            timer.begin();
            asc_vf_call<vf_bind_rows>(
                cce::dim3(simd::kNumThreads), get_ptr<layout::SourceRow>(args.rows), get_ptr<float>(args.prob),
                get_ptr<float>(args.row_prob ? 0 : workspace.arena.probs.address(args.scratch)),
                workspace.peer_tokens.get_ptr(base), workspace.error.get_ptr(base), config.num_rows,
                config.num_local_experts, config.num_topk, config.num_ranks, core_idx, config.num_aic,
                get_ptr<uint32_t>(args.scratch), config.num_max_tokens_per_rank);
            timer.issue(timing::kBindRows);
        }
    }
    // The visited bitmap aliases the control area until all row checks finish.
    sync_groups();
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            timer.begin();
            asc_vf_call<vf_clear_queues>(cce::dim3(256), get_ptr<uint32_t>(args.scratch),
                                         workspace.arena.control_bytes / sizeof(uint32_t), core_idx, config.num_aic);
            timer.issue(timing::kClearQueues);
        }
    }
    sync_groups();
    if ASC_IS_AIV {
        if (!core_idx && asc_get_sub_block_id()) {
            timer.begin();
            bind_plan(args, workspace);
            timer.end(timing::kBindPlan);
        }
    }
    // All ranks agree on the error path before using addresses derived from rows.
    if (!sync_peers(args, workspace, timer, timing::kSyncPlan)) return false;
    if ASC_IS_AIV {
        if (core_idx == 0 && asc_get_sub_block_id() == 0) {
            timer.begin();
            uint32_t status = 0;
            uint32_t agreed = 1;
            for (uint32_t peer_idx = 0; peer_idx < config.num_ranks; ++peer_idx) {
                status |= workspace.error.load(args.peers[peer_idx]);
                agreed &= workspace.owner_vote.load(args.peers[peer_idx]);
            }
            workspace.owner_vote.store(base, agreed, 1);
            workspace.status.store(base, status);
            workspace.pipelined.store(base, !status);
            timer.end(timing::kExchangeStatus);
        }
    }
    sync_groups();
    if (workspace.status.load(base)) return false;
    workspace.owner_pack = workspace.owner_vote.load(base, 1) != 0;
    if ASC_IS_AIV {
        if (!config.accumulate_weight_grad && asc_get_sub_block_id()) {
            timer.begin();
            asc_vf_call<vf_zero_empty>(cce::dim3(simd::kNumThreads), workspace.expert_start.get_ptr(base),
                                       get_ptr<float>(args.dw1), get_ptr<float>(args.dw2), config.num_local_experts,
                                       workspace.weight_elements, core_idx, config.num_aic);
            timer.issue(timing::kZeroEmpty);
            if (config.shared_intermediate_hidden && !config.num_tokens) {
                timer.begin();
                asc_vf_call<vf_zero_empty>(cce::dim3(simd::kNumThreads), get_ptr<uint32_t>(0),
                                           get_ptr<float>(args.shared_dw1), get_ptr<float>(args.shared_dw2), 1u,
                                           uint64_t(config.hidden) * config.shared_intermediate_hidden, core_idx,
                                           config.num_aic);
                timer.issue(timing::kZeroEmpty, timing::kSharedSlot);
            }
        }
    }
    return true;
}
}  // namespace deep_ep::mega_moe_grad::comm
