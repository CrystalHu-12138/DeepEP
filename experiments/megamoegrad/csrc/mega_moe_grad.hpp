#pragma once

#include <ascend/gemm.hpp>
#include <comm/metadata.hpp>
#include <scheduler/mega_moe_grad.hpp>
#include <simd/mega_moe_grad.hpp>
#include <token256.hpp>

namespace deep_ep::mega_moe_grad {

using sched::ExpertCursor;
using sched::ExpertTask;
using sched::Task;

__aicore__ inline void run_comm(Task task, const KernelArgs& args, const Workspace& workspace, const LocalWorkspace& scratch,
                                const ExpertCursor& cursor, const ExpertCursor& next, const ExpertTask& expert) {
    using comm::Transfer;
    switch (task) {
        case Task::kGetPair:
            comm::transfer<Transfer::kGetPair>(args, workspace, 0, expert.pair, workspace.pair.stride_bytes, cursor.begin,
                                               cursor.num_rows);
            break;
        case Task::kPrefetchPair:
            comm::transfer<Transfer::kGetPair>(args, workspace, 0, expert.next_pair, workspace.pair.stride_bytes, next.begin,
                                               next.num_rows);
            break;
        case Task::kPutDp:
            comm::transfer<Transfer::kPutDp>(args, workspace, scratch.dp, 0, workspace.dp.stride_bytes, cursor.begin,
                                             cursor.num_rows);
            break;
        case Task::kPutDx:
            comm::transfer<Transfer::kPutDx>(args, workspace, expert.dx, 0, workspace.dx.stride_bytes, cursor.begin,
                                             cursor.num_rows);
            break;
        case Task::kPutWeightGrad: {
            const auto base = args.local_base();
            const uint32_t num_local_experts = workspace.config.num_local_experts;
            const uint32_t replica_idx = cursor.slot - num_local_experts;
            const uint32_t owner = (workspace.replica_request.load(base, replica_idx) - 1) / num_local_experts;
            const uint32_t slot_idx = workspace.return_slot.load(base, replica_idx);
            comm::transfer<Transfer::kWindow>(args, workspace, scratch.replica, workspace.dw.address(args.peers[owner], slot_idx),
                                              workspace.dw.stride_bytes);
            break;
        }
        default:
            break;
    }
}

__aicore__ inline void run_cube(Task task, const layout::Config& config, const LocalWorkspace& scratch, const ExpertTask& expert) {
    const uint32_t hidden = config.hidden, width = expert.intermediate_hidden;
    auto weights = get_ptr<uint8_t>(scratch.weight);
    switch (task) {
        case Task::kDownDgrad:
            gemm<DX>(get_ptr<uint8_t>(scratch.d), weights, get_ptr<float>(scratch.du), expert.aligned_m, width, hidden,
                     config.num_aic);
            break;
        case Task::kRecompute:
            gemm<DX>(get_ptr<uint8_t>(scratch.xh), weights, get_ptr<float>(scratch.gate), expert.aligned_m, 2 * width, hidden,
                     config.num_aic);
            break;
        case Task::kGateUpDgrad:
            gemm<DX>(get_ptr<uint8_t>(scratch.zh), weights, get_ptr<float>(expert.dx), expert.aligned_m, hidden, 2 * width,
                     config.num_aic);
            break;
        case Task::kDownWgrad:
            gemm<DW>(get_ptr<uint8_t>(scratch.us), get_ptr<uint8_t>(scratch.ds), get_ptr<float>(expert.dw2), width, hidden,
                     expert.aligned_k, config.num_aic);
            break;
        case Task::kGateUpWgrad:
            gemm<DW>(get_ptr<uint8_t>(scratch.xs), get_ptr<uint8_t>(scratch.zs), get_ptr<float>(expert.dw1), hidden, 2 * width,
                     expert.aligned_k, config.num_aic);
            break;
        default:
            break;
    }
}

struct PackTask {
    uint64_t src, dst;
    simd::Format format;
    uint32_t lines, depth, tile;
    uint64_t sf = 0;

    template <bool kWeightGrad>
    __aicore__ void run(const Workspace& workspace) const {
        asc_vf_call<simd::vf_pack<kWeightGrad>>(cce::dim3(simd::kNumThreads), get_ptr<uint8_t>(src), get_ptr<uint8_t>(sf),
                                                get_ptr<uint8_t>(dst), format, lines, depth, uint32_t(workspace.pair.stride_bytes),
                                                tile, uint32_t(block_idx), workspace.config.num_aic);
    }
};

__aicore__ inline void run_vector(Task task, const Workspace& workspace, const LocalWorkspace& scratch, const ExpertTask& expert) {
    using simd::Format;
    const auto& config = workspace.config;
    const uint32_t core_idx = block_idx, hidden = config.hidden, width = expert.intermediate_hidden, rows = expert.num_rows;
    const uint64_t dy = expert.pair + layout::mx_bytes(hidden);
    switch (task) {
        case Task::kPackW2:
            PackTask{expert.w2, scratch.weight, expert.sf2 ? Format::kWeight : Format::kBfloat16, width, hidden, TILE_N, expert.sf2}
                .run<false>(workspace);
            break;
        case Task::kPackW1Transposed:
            PackTask{expert.w1, scratch.weight, expert.sf1 ? Format::kWeightTransposed : Format::kBfloat16Transposed,
                     2 * width, hidden,         TILE_N,
                     expert.sf1}
                .run<false>(workspace);
            break;
        case Task::kPackW1:
            PackTask{expert.w1, scratch.weight, expert.sf1 ? Format::kWeight : Format::kBfloat16, hidden, 2 * width,
                     TILE_N,    expert.sf1}
                .run<false>(workspace);
            break;
        case Task::kPackDy:
            PackTask{dy, scratch.d, Format::kPair, rows, hidden, DX_M}.run<false>(workspace);
            break;
        case Task::kPackX:
            PackTask{expert.pair, scratch.xh, Format::kPair, rows, hidden, DX_M}.run<false>(workspace);
            break;
        case Task::kPackZ:
            PackTask{scratch.z, scratch.zh, Format::kFloat, rows, 2 * width, DX_M}.run<false>(workspace);
            break;
        case Task::kPackDyTokens:
            PackTask{dy, scratch.ds, Format::kPair, hidden, rows, TILE_N}.run<true>(workspace);
            break;
        case Task::kPackXTokens:
            PackTask{expert.x, scratch.xs, expert.is_shared ? Format::kBfloat16 : Format::kPair, hidden, rows, DW_M}.run<true>(
                workspace);
            break;
        case Task::kPackUTokens:
            PackTask{scratch.u, scratch.us, Format::kFloat, width, rows, DW_M}.run<true>(workspace);
            break;
        case Task::kPackZTokens:
            PackTask{scratch.z, scratch.zs, Format::kFloat, 2 * width, rows, TILE_N}.run<true>(workspace);
            break;
        case Task::kActivationGrad:
            asc_vf_call<simd::vf_activation_backward>(cce::dim3(simd::kNumThreads), get_ptr<uint16_t>(expert.gate),
                                                      get_ptr<float>(scratch.gate), get_ptr<float>(scratch.du),
                                                      get_ptr<float>(expert.prob), get_ptr<float>(expert.dw2_out ? scratch.u : 0),
                                                      get_ptr<float>(scratch.z), get_ptr<float>(expert.is_shared ? 0 : scratch.dp),
                                                      rows, width, config.activation_clamp, core_idx, config.num_aic);
            break;
        case Task::kAddDw1:
            simd::add_weight(get_ptr<float>(expert.dw1_out), get_ptr<float>(expert.dw1), uint64_t(hidden) * 2 * width, core_idx,
                             config.num_aic);
            break;
        case Task::kAddDw2:
            simd::add_weight(get_ptr<float>(expert.dw2_out), get_ptr<float>(expert.dw2), uint64_t(hidden) * width, core_idx,
                             config.num_aic);
            break;
        default:
            break;
    }
}

__aicore__ inline void run_experts(const KernelArgs& args, const Workspace& workspace, const LocalWorkspace& scratch) {
    ExpertCursor cursor{workspace.config.shared_intermediate_hidden ? -1 : 0};
    if (!cursor.advance(workspace, args.local_base()))
        return;
    uint32_t stage_idx = 0;
    bool first_block = true;
    for (;;) {
        auto next = cursor;
        const bool has_next = next.advance(workspace, args.local_base());
        ExpertTask expert(args, workspace, scratch, cursor, first_block, has_next && next.slot >= 0, stage_idx);
        while (expert.pending) {
            const sched::ReadyTasks ready(expert.pending);
            if ASC_IS_AIC {
                run_cube(ready.cube, workspace.config, scratch, expert);
            }
            if ASC_IS_AIV {
                if (asc_get_sub_block_id() == 0)
                    run_comm(ready.comm, args, workspace, scratch, cursor, next, expert);
                else
                    run_vector(ready.vector, workspace, scratch, expert);
            }
            sync_groups();
            expert.pending &= ~(ready.cube | ready.vector | ready.comm);
        }
        if (!has_next)
            break;
        stage_idx ^= 1;
        first_block = false;
        cursor = next;
    }
}

__aicore__ inline void reduce_gradients(const KernelArgs& args, const Workspace& workspace, const LocalWorkspace& scratch) {
    const auto& config = workspace.config;
    const auto base = args.local_base();
    const uint32_t core_idx = block_idx;
    if (config.num_tokens) {
        asc_vf_call<simd::vf_gather_prob_grad>(cce::dim3(simd::kNumThreads), workspace.dp.get_ptr(base), get_ptr<float>(args.dp),
                                               uint64_t(config.num_tokens) * config.num_topk, core_idx, config.num_aic);
        if (workspace.tiled.load(base))
            token256::reduce(args, workspace);
        else
            simd::combine(workspace.dx.get_ptr(base), get_ptr<float>(config.shared_intermediate_hidden ? scratch.shared_dx : 0),
                          get_ptr<uint16_t>(args.dx), config.num_tokens, config.hidden, config.num_topk, core_idx, config.num_aic);
    }
    const uint32_t count = workspace.num_contributors.load(base);
    const uint64_t n = workspace.weight_elements;
    // Each core owns the same FP32 stripes throughout the reduction.
    // Slots are ordered by (compute rank, replica index), never arrival time.
    for (uint32_t idx = 0; idx < count; ++idx) {
        const uint32_t home = workspace.home_expert.load(base, idx);
        auto grad = workspace.dw.get_ptr(base, idx);
        simd::add_weight(get_ptr<float>(args.dw1) + home * 2 * n, grad, 2 * n, core_idx, config.num_aic);
        simd::add_weight(get_ptr<float>(args.dw2) + home * n, grad + 2 * n, n, core_idx, config.num_aic);
    }
}

} // namespace deep_ep::mega_moe_grad
