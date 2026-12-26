#pragma once

#include <comm/mega_moe_grad.hpp>
#include <simd/mega_moe_grad.hpp>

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
    uint32_t core_idx, uint32_t num_aic, __gm__ uint32_t* visited, uint32_t num_max_tokens_per_rank,
    __gm__ uint32_t* eligible)
{
    for (uint32_t t = core_idx * simd::kNumThreads + threadIdx.x; t < num_ranks * num_max_tokens_per_rank;
         t += simd::kNumThreads * num_aic)
        visited[t] = 0;
    for (uint32_t s = core_idx * simd::kNumThreads + threadIdx.x; s <= 2 * num_local_experts;
         s += simd::kNumThreads * num_aic) {
        uint32_t begin = lower_bound(rows, n, s);
        starts[s] = begin;
        if (eligible && s < 2 * num_local_experts && n - begin > pipeline::kMaxBlocks * pipeline::B &&
            rows[begin + pipeline::kMaxBlocks * pipeline::B].slot == s)
            asc_atomic_and(eligible, 0u);
        if (s < num_local_experts || s == 2 * num_local_experts) continue;
        uint32_t j = s - num_local_experts;
        int g = plan ? plan[rank_idx * num_local_experts + j] : -1;
        bool active = begin < n && rows[begin].slot == s;
        if (eligible && !active && g >= 0) asc_atomic_and(eligible, 0u);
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

// All ranks read the same saved placement table. The prefix for an owner
// gives both endpoints the same A68 index without a remote request table.
__simt_vf__ __aicore__ __launch_bounds__(256) void vf_bind_plan(__gm__ int32_t* plan, __gm__ uint32_t* home,
                                                                __gm__ uint32_t* returns, __gm__ uint32_t* count,
                                                                __gm__ uint32_t* target, __gm__ uint32_t* error,
                                                                uint32_t rank, uint32_t capacity, uint32_t num_ranks)
{
    using namespace pipeline;
    for (uint32_t i = threadIdx.x; i < num_ranks * L; i += 256) {
        const int32_t g = plan[i];
        if (g < 0) continue;
        const uint32_t owner = uint32_t(g) / L;
        if (owner != rank && i / L != rank) continue;
        uint32_t idx = 0;
        for (uint32_t j = 0; j < i; ++j) idx += plan[j] >= 0 && uint32_t(plan[j]) / L == owner;
        if (idx >= capacity) {
            asc_atomic_or(error, layout::kNoReturnSlot);
            continue;
        }
        if (i / L == rank) returns[i % L] = idx;
        if (owner == rank) {
            home[idx] = uint32_t(g) % L;
            target[idx] = i;
            asc_atomic_max(count, idx + 1);
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(256) void vf_clear_queues(__gm__ uint32_t* queue, uint32_t core,
                                                                   uint32_t workers)
{
    for (uint32_t i = core * 256 + threadIdx.x; i < sizeof(pipeline::Queues) / 4; i += workers * 256) queue[i] = 0;
}

__aicore__ inline bool build_metadata(const KernelArgs& args, const Workspace& workspace, const LocalWorkspace& scratch)
{
    const auto& config = workspace.config;
    const auto base = args.local_base();
    const uint32_t core_idx = block_idx;
    if ASC_IS_AIV {
        if (core_idx == 0 && asc_get_sub_block_id() == 0) {
            workspace.status.store(base, 0);
            workspace.num_tokens.store(base, config.num_tokens);
            workspace.error.store(base, 0);
            workspace.num_contributors.store(base, 0);
            workspace.eligible.store(base, pipeline::eligible(args));
            if (pipeline::eligible(args))
                for (uint32_t i = 0; i < 2 * pipeline::L; ++i) workspace.weight_ready.store(base, 0, i);
        }
    }
    sync_groups();

    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            asc_vf_call<vf_find_expert_runs>(
                cce::dim3(simd::kNumThreads), get_ptr<layout::SourceRow>(args.rows), get_ptr<int32_t>(args.plan),
                workspace.expert_start.get_ptr(base), workspace.replica_request.get_ptr(base),
                workspace.error.get_ptr(base), config.num_rows, config.num_local_experts, config.rank_idx,
                config.num_ranks, core_idx, config.num_aic, get_ptr<uint32_t>(scratch.pairs),
                config.num_max_tokens_per_rank,
                pipeline::eligible(args) ? workspace.eligible.get_ptr(base) : get_ptr<uint32_t>(0));
            asc_vf_call<simd::vf_clear_returns>(
                cce::dim3(simd::kNumThreads), workspace.dx.get_ptr(base), workspace.dp.get_ptr(base),
                uint64_t(config.num_tokens) * config.num_topk, config.hidden, core_idx, config.num_aic);
        }
    }
    if (!sync_peers(args, workspace)) return false;
    // Negotiate one transport format, including on ranks with an empty slot.
    if ASC_IS_AIV {
        if (core_idx == 0 && !asc_get_sub_block_id()) {
            bool use_pipeline = workspace.eligible.load(base);
            for (uint32_t i = 0; i < config.num_ranks; ++i) {
                workspace.peer_tokens.store(base, workspace.num_tokens.load(args.peers[i]), i);
                use_pipeline = use_pipeline && workspace.eligible.load(args.peers[i]);
            }
            workspace.pipelined.store(base, use_pipeline);
        }
    }
    sync_groups();
    const bool pipelined = workspace.pipelined.load(base);
    if ASC_IS_AIV {
        if (asc_get_sub_block_id() == 0) {
            if (!pipelined) distribute_weights(args, workspace);
        } else {
            asc_vf_call<simd::vf_make_pair>(cce::dim3(simd::kNumThreads), get_ptr<uint16_t>(args.x),
                                            get_ptr<uint16_t>(args.dy), workspace.pair.get_ptr(base), config.num_tokens,
                                            config.hidden, uint32_t(workspace.pair.stride_bytes), core_idx,
                                            config.num_aic);
        }
    }
    sync_groups();
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            asc_vf_call<vf_bind_rows>(cce::dim3(simd::kNumThreads), get_ptr<layout::SourceRow>(args.rows),
                                      get_ptr<float>(args.prob), get_ptr<float>(args.row_prob ? 0 : scratch.probs),
                                      workspace.peer_tokens.get_ptr(base), workspace.error.get_ptr(base),
                                      config.num_rows, config.num_local_experts, config.num_topk, config.num_ranks,
                                      core_idx, config.num_aic, get_ptr<uint32_t>(scratch.pairs),
                                      config.num_max_tokens_per_rank);
        }
    }
    if (pipelined) {
        sync_groups();
        if ASC_IS_AIV {
            if (asc_get_sub_block_id())
                asc_vf_call<vf_clear_queues>(cce::dim3(256), get_ptr<uint32_t>(args.scratch), core_idx, config.num_aic);
        }
        sync_groups();
        if ASC_IS_AIV {
            if (!core_idx && asc_get_sub_block_id())
                asc_vf_call<vf_bind_plan>(
                    cce::dim3(256), get_ptr<int32_t>(args.plan), workspace.home_expert.get_ptr(base),
                    workspace.return_slot.get_ptr(base), workspace.num_contributors.get_ptr(base),
                    get_ptr<pipeline::Arena>(args.scratch)->queues.target, workspace.error.get_ptr(base),
                    config.rank_idx, config.num_return_slots, config.num_ranks);
        }
    }
    // All ranks agree on the error path before using addresses derived from rows.
    if (!sync_peers(args, workspace)) return false;
    if ASC_IS_AIV {
        if (core_idx == 0 && asc_get_sub_block_id() == 0) {
            uint32_t status = 0;
            for (uint32_t peer_idx = 0; peer_idx < config.num_ranks; ++peer_idx)
                status |= workspace.error.load(args.peers[peer_idx]);
            workspace.status.store(base, status);
        }
    }
    sync_groups();
    if (workspace.status.load(base)) return false;
    if ASC_IS_AIV {
        if (!config.accumulate_weight_grad && asc_get_sub_block_id()) {
            asc_vf_call<vf_zero_empty>(cce::dim3(simd::kNumThreads), workspace.expert_start.get_ptr(base),
                                       get_ptr<float>(args.dw1), get_ptr<float>(args.dw2), config.num_local_experts,
                                       workspace.weight_elements, core_idx, config.num_aic);
            if (config.shared_intermediate_hidden && !config.num_tokens)
                asc_vf_call<vf_zero_empty>(cce::dim3(simd::kNumThreads), get_ptr<uint32_t>(0),
                                           get_ptr<float>(args.shared_dw1), get_ptr<float>(args.shared_dw2), 1u,
                                           uint64_t(config.hidden) * config.shared_intermediate_hidden, core_idx,
                                           config.num_aic);
        }
    }
    return true;
}
}  // namespace deep_ep::mega_moe_grad::comm
