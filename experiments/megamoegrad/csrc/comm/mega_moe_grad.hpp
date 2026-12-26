#pragma once

#include <ascend/sync.hpp>
#include <layout/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad::comm {

constexpr uint32_t kCopyStageBytes = 32 * 1024;
constexpr uint64_t kPeerTimeoutCycles = 30'000'000'000ull;
enum class Transfer : uint32_t { kWindow, kGetPair, kPutDx, kPutDp };

// AIV0 stripes contiguous weight windows across groups. For A12, A5 and
// A7 each group owns entire rows and resolves the forward route on device.
template <Transfer kOp>
__aicore__ inline void transfer(const KernelArgs& args, const Workspace& workspace, uint64_t src, uint64_t dst, uint64_t num_bytes,
                                uint32_t row_begin = 0, uint32_t num_rows = 1) {
    constexpr bool kWindow = kOp == Transfer::kWindow;
    const auto& config = workspace.config;
    const uint32_t core_idx = block_idx;
    const uint32_t step = kWindow ? config.num_aic * kCopyStageBytes : kCopyStageBytes;
    uint32_t stage_idx = 0;
    kUbEmpty.notify(0);
    kUbEmpty.notify(1);
    for (uint32_t row_idx = kWindow ? 0 : core_idx; row_idx < num_rows; row_idx += config.num_aic) {
        uint64_t from = src, to = dst;
        if constexpr (!kWindow) {
            auto row = get_ptr<layout::SourceRow>(args.rows) + row_begin + row_idx;
            const auto peer = args.peers[asc_load_dev(&row->src_rank_idx)];
            const uint64_t token_idx = asc_load_dev(&row->token_idx);
            if constexpr (kOp == Transfer::kGetPair) {
                from = workspace.pair.address(peer, token_idx);
                to += row_idx * num_bytes;
            } else {
                const uint64_t route_idx = token_idx * config.num_topk + asc_load_dev(&row->topk_idx);
                from += row_idx * num_bytes;
                to = kOp == Transfer::kPutDx ? workspace.dx.address(peer, route_idx) : workspace.dp.address(peer, route_idx);
            }
        }
        for (uint64_t offset = kWindow ? core_idx * kCopyStageBytes : 0; offset < num_bytes; offset += step) {
            const uint32_t bytes = num_bytes - offset < kCopyStageBytes ? num_bytes - offset : kCopyStageBytes;
            auto ub = reinterpret_cast<__ubuf__ uint8_t*>(stage_idx * kCopyStageBytes);
            kUbEmpty.wait(stage_idx);
            asc_copy_gm2ub(ub, get_ptr<uint8_t>(from + offset), bytes);
            kCopyFull.notify(stage_idx);
            kCopyFull.wait(stage_idx);
            asc_copy_ub2gm(get_ptr<uint8_t>(to + offset), ub, bytes);
            kUbEmpty.notify(stage_idx);
            stage_idx ^= 1;
        }
    }
    kUbEmpty.wait(0);
    kUbEmpty.wait(1);
}

// Each peer is the only writer of its generation. A faster rank may
// already have published the next generation by the time we poll.
__aicore__ inline bool sync_peers(const KernelArgs& args, const Workspace& workspace) {
    sync_groups();
    const auto& config = workspace.config;
    if (config.num_ranks == 1)
        return true;
    const auto base = args.local_base();
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            const auto generation = workspace.generations.load(base, config.rank_idx) + 1;
            for (uint32_t peer_idx = 0; peer_idx < config.num_ranks; ++peer_idx)
                workspace.generations.store(args.peers[peer_idx], generation, config.rank_idx);
            asc_sync_data_barrier(DSB_DDR);
            const uint64_t start = asc_get_system_cycle();
            for (uint32_t peer_idx = 0; peer_idx < config.num_ranks; ++peer_idx) {
                while (workspace.generations.load(base, peer_idx) < generation) {
                    if (uint64_t(asc_get_system_cycle()) - start > kPeerTimeoutCycles) {
                        workspace.status.store(base, layout::kPeerTimeout);
                        break;
                    }
                }
            }
            asc_sync_data_barrier(DSB_DDR);
        }
    }
    sync_groups();
    return !(workspace.status.load(base) & layout::kPeerTimeout);
}

// W assigns one A68 slot per active (compute rank, replica) in rank order.
__aicore__ inline void distribute_weights(const KernelArgs& args, const Workspace& workspace) {
    const auto& config = workspace.config;
    const auto base = args.local_base();
    uint32_t count = 0;
    for (uint32_t peer_idx = 0; peer_idx < config.num_ranks; ++peer_idx) {
        const auto peer = args.peers[peer_idx];
        if (block_idx == 0)
            workspace.peer_tokens.store(base, workspace.num_tokens.load(peer), peer_idx);
        if (peer_idx == config.rank_idx)
            continue;
        for (uint32_t j = 0; j < config.num_local_experts; ++j) {
            const uint32_t request = workspace.replica_request.load(peer, j);
            if (!request || (request - 1) / config.num_local_experts != config.rank_idx)
                continue;
            if (count == config.num_return_slots) {
                if (block_idx == 0)
                    workspace.error.store(base, workspace.error.load(base) | layout::kNoReturnSlot);
                return;
            }
            const uint32_t home = (request - 1) % config.num_local_experts;
            if (block_idx == 0) {
                workspace.home_expert.store(base, home, count);
                workspace.return_slot.store(peer, count, j);
            }
            transfer<Transfer::kWindow>(args, workspace, workspace.weights.address(base, home),
                                        workspace.weights.address(peer, config.num_local_experts + j),
                                        workspace.weights.stride_bytes);
            ++count;
        }
    }
    if (block_idx == 0)
        workspace.num_contributors.store(base, count);
}
} // namespace deep_ep::mega_moe_grad::comm
