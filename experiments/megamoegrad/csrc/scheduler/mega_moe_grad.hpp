#pragma once

#include <layout/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad::sched {

// Slot -1 visits the optional shared expert before the physical slots.
// All blocks start on a token-scale boundary. Only the last K slice is padded.
struct ExpertCursor {
    int32_t slot;
    uint32_t begin = 0, offset = 0, num_rows = 0;

    __aicore__ bool advance(const Workspace& workspace, uint64_t base) {
        const auto& config = workspace.config;
        offset += num_rows;
        for (; slot < int32_t(2 * config.num_local_experts); ++slot, offset = 0) {
            const uint32_t first = slot < 0 ? 0 : workspace.expert_start.load(base, slot);
            const uint32_t end = slot < 0 ? config.num_tokens : workspace.expert_start.load(base, slot + 1);
            begin = first + offset;
            if (begin >= end)
                continue;
            num_rows = end - begin < layout::BLOCK_M ? end - begin : layout::BLOCK_M;
            return true;
        }
        return false;
    }
};

enum Task : uint32_t {
    kNone = 0,
    kGetPair = 1u,
    kPrefetchPair = 2u,
    kPutDp = 4u,
    kPutDx = 8u,
    kPutWeightGrad = 16u,
    kPackW2 = 1u << 5,
    kPackDy = 1u << 6,
    kPackDyTokens = 1u << 7,
    kPackXTokens = 1u << 8,
    kPackX = 1u << 9,
    kPackW1Transposed = 1u << 10,
    kActivationGrad = 1u << 11,
    kPackZ = 1u << 12,
    kPackW1 = 1u << 13,
    kPackUTokens = 1u << 14,
    kPackZTokens = 1u << 15,
    kAddDw1 = 1u << 16,
    kAddDw2 = 1u << 17,
    kDownDgrad = 1u << 18,
    kRecompute = 1u << 19,
    kGateUpDgrad = 1u << 20,
    kDownWgrad = 1u << 21,
    kGateUpWgrad = 1u << 22
};

// Every participant derives the same ready set from completed work.
// A bit remains pending until its producer pipeline and all groups join.
__aicore__ inline Task pick(uint32_t pending, Task task, uint32_t dependencies = 0) {
    return (pending & task) && !(pending & dependencies) ? task : kNone;
}

struct ReadyTasks {
    Task comm, vector, cube;
    __aicore__ explicit ReadyTasks(uint32_t pending) {
        comm = pick(pending, kGetPair);
        if (!comm)
            comm = pick(pending, kPutDp, kActivationGrad);
        if (!comm)
            comm = pick(pending, kPutDx, kGateUpDgrad);
        if (!comm)
            comm = pick(pending, kPrefetchPair);
        if (!comm)
            comm = pick(pending, kPutWeightGrad, kDownWgrad | kGateUpWgrad | kAddDw1 | kAddDw2);

        cube = pick(pending, kDownDgrad, kPackDy | kPackW2);
        if (!cube)
            cube = pick(pending, kRecompute, kPackX | kPackW1Transposed);
        if (!cube)
            cube = pick(pending, kGateUpDgrad, kPackZ | kPackW1);
        if (!cube)
            cube = pick(pending, kDownWgrad, kPackDyTokens | kPackUTokens);
        if (!cube)
            cube = pick(pending, kGateUpWgrad, kPackXTokens | kPackZTokens);

        vector = pick(pending, kPackW2);
        if (!vector)
            vector = pick(pending, kPackDy, kGetPair);
        if (!vector)
            vector = pick(pending, kPackX, kGetPair);
        if (!vector)
            vector = pick(pending, kPackW1Transposed, kDownDgrad);
        if (!vector)
            vector = pick(pending, kActivationGrad, kDownDgrad | kRecompute);
        if (!vector)
            vector = pick(pending, kPackZ, kActivationGrad);
        if (!vector)
            vector = pick(pending, kPackW1, kDownDgrad | kRecompute);
        if (!vector)
            vector = pick(pending, kPackDyTokens, kGetPair);
        if (!vector)
            vector = pick(pending, kPackUTokens, kActivationGrad);
        if (!vector)
            vector = pick(pending, kPackXTokens, kGetPair);
        if (!vector)
            vector = pick(pending, kPackZTokens, kActivationGrad);
        if (!vector)
            vector = pick(pending, kAddDw2, kDownWgrad);
        if (!vector)
            vector = pick(pending, kAddDw1, kGateUpWgrad);
    }
};

struct ExpertTask {
    bool is_shared, is_replica;
    uint32_t intermediate_hidden, num_rows, aligned_m, aligned_k, pending;
    uint64_t pair, next_pair, gate, prob, dx, x;
    uint64_t w1, w2, sf1, sf2, dw1, dw2, dw1_out, dw2_out;

    __aicore__ ExpertTask(const KernelArgs& args, const Workspace& workspace, const LocalWorkspace& scratch,
                          const ExpertCursor& cursor, bool first_block, bool prefetch, uint32_t stage_idx) {
        const auto& config = workspace.config;
        const auto base = args.local_base();
        is_shared = cursor.slot < 0;
        is_replica = cursor.slot >= int32_t(config.num_local_experts);
        intermediate_hidden = is_shared ? config.shared_intermediate_hidden : config.intermediate_hidden;
        num_rows = cursor.num_rows;
        aligned_m = layout::aligned(num_rows, 64);
        aligned_k = layout::aligned(num_rows, 128);
        const uint64_t stage_bytes = layout::BLOCK_M * workspace.pair.stride_bytes;
        pair = is_shared ? workspace.pair.address(base, cursor.begin) : scratch.pairs + stage_idx * stage_bytes;
        next_pair = scratch.pairs + (stage_idx ^ 1) * stage_bytes;
        gate = is_shared ? args.shared_gate : args.gate;
        if (gate)
            gate += uint64_t(cursor.begin) * 2 * intermediate_hidden * sizeof(uint16_t);
        prob = is_shared ? 0 : (args.row_prob ? args.row_prob : scratch.probs) + cursor.begin * sizeof(float);
        const uint64_t offset = uint64_t(cursor.begin) * config.hidden;
        dx = is_shared ? scratch.shared_dx + offset * sizeof(float) : scratch.dx;
        x = is_shared ? args.x + offset * sizeof(uint16_t) : pair;
        w1 = is_shared ? args.shared_w1 : workspace.weights.address(base, cursor.slot);
        w2 = is_shared ? args.shared_w2 : w1 + workspace.expert.w2;
        sf1 = is_shared ? args.shared_sf1 : w1 + workspace.expert.sf1;
        sf2 = is_shared ? args.shared_sf2 : w1 + workspace.expert.sf2;

        // Later K slices accumulate into the same destination. Replica results
        // stay local until both weight gradients have consumed the final slice.
        const uint64_t dw2_bytes = uint64_t(config.hidden) * intermediate_hidden * sizeof(float);
        if (is_shared) {
            dw1_out = args.shared_dw1;
            dw2_out = args.shared_dw2;
        } else if (is_replica) {
            dw1_out = scratch.replica;
            dw2_out = scratch.replica + 2 * dw2_bytes;
        } else {
            dw1_out = args.dw1 + cursor.slot * 2 * dw2_bytes;
            dw2_out = args.dw2 + cursor.slot * dw2_bytes;
        }
        const bool accumulate = cursor.offset || (!is_replica && config.accumulate_weight_grad);
        dw1 = accumulate ? scratch.partial : dw1_out;
        dw2 = accumulate ? scratch.partial + 2 * dw2_bytes : dw2_out;
        pending = kPackDy | kPackW2 | kDownDgrad | kActivationGrad | kPackZ | kPackW1 | kGateUpDgrad;
        if (first_block && !is_shared)
            pending |= kGetPair;
        if (prefetch)
            pending |= kPrefetchPair;
        if (!is_shared)
            pending |= kPutDp | kPutDx;
        if (!gate)
            pending |= kPackX | kPackW1Transposed | kRecompute;
        if (dw1_out)
            pending |= kPackXTokens | kPackZTokens | kGateUpWgrad | (accumulate ? kAddDw1 : kNone);
        if (dw2_out)
            pending |= kPackDyTokens | kPackUTokens | kDownWgrad | (accumulate ? kAddDw2 : kNone);
        if (is_replica && cursor.begin + num_rows == workspace.expert_start.load(base, cursor.slot + 1))
            pending |= kPutWeightGrad;
    }
};

} // namespace deep_ep::mega_moe_grad::sched
