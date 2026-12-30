#pragma once

#include <comm/mega_moe_grad.hpp>
#include <simd/mega_moe_grad.hpp>
#include <simd/mx_pair.hpp>

namespace deep_ep::mega_moe_grad::comm {

#if MEGAMOEGRAD_CLEAR_TILES
// Only the BF16 prefix of each FP32-strided destination is consumed.
__simd_vf__ inline void zero_dx_tile(__ubuf__ float* data)
{
    auto mask = asc_create_mask_b32(PAT_ALL);
    auto zero = asc_duplicate_scalar(0.0f);
    for (uint32_t i = 0; i < 16 * 1792; i += 64) asc_storealign(data + i, zero, mask);
}

__aicore__ inline void clear_dx_tiles(__gm__ float* dst, uint64_t routes, uint32_t lane, uint32_t workers)
{
    constexpr uint32_t bytes = 3584 * 2;
    auto ub = reinterpret_cast<__ubuf__ float*>(16384);
    zero_dx_tile(ub);
    kOutputFull.notify(0);
    kOutputFull.wait(0);
    for (uint64_t r = lane; r < routes; r += 16 * workers) {
        uint32_t n = routes - r >= 16 * workers ? 16 : 1 + (routes - r - 1) / workers;
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dst + r * 3584),
                             reinterpret_cast<__ubuf__ uint8_t*>(ub), n, bytes,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, workers * 2 * bytes, bytes);
    }
}
#endif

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
    uint32_t core_idx, uint32_t num_aic, __gm__ uint32_t* visited, uint32_t num_max_tokens_per_rank,
    __gm__ uint32_t* destinations
#if MEGAMOEGRAD_ADMIT
    , __gm__ layout::Admission* seal
#endif
    )
{
    for (uint32_t i = core_idx * simd::kNumThreads + threadIdx.x; i < n; i += num_aic * simd::kNumThreads) {
        auto& r = rows[i];
        if (r.slot >= 2 * num_local_experts || (i && r.slot < rows[i - 1].slot) || r.src_rank_idx >= num_ranks ||
#if MEGAMOEGRAD_ADMIT
            r.token_idx >= num_max_tokens_per_rank || r.topk_idx >= num_topk) {
#else
            r.token_idx >= lengths[r.src_rank_idx] || r.topk_idx >= num_topk) {
#endif
            asc_atomic_or(error, layout::kInvalidRoute);
        } else {
#if MEGAMOEGRAD_URMA
            // First row in each source run, including unsorted/repeated runs.
            if (num_ranks <= 8 && (!i || rows[i-1].src_rank_idx != r.src_rank_idx))
                asc_atomic_or(destinations, 1u << r.src_rank_idx);
#endif
            uint32_t bit = 1u << r.topk_idx;
            auto prior = asc_atomic_or(visited + r.src_rank_idx * num_max_tokens_per_rank + r.token_idx, bit);
#if MEGAMOEGRAD_ADMIT
            // Apply the real length only after the single plan rendezvous.
            // Out-of-length duplicates must never produce kDuplicateRoute.
            if (prior & bit) asc_atomic_min(seal->duplicate + r.src_rank_idx, r.token_idx);
#else
            if (prior & bit) asc_atomic_or(error, layout::kDuplicateRoute);
            if (aligned) aligned[i] = prob[uint64_t(r.token_idx) * num_topk + r.topk_idx];
#endif
        }
    }
}

#if MEGAMOEGRAD_ADMIT
// Exactly one warp owns each source. The first occupied token in each
// descending residue class is its maximum, even with gaps or dropped rows.
__simt_vf__ __aicore__ __launch_bounds__(32) void vf_seal_limit(
    __gm__ uint32_t* visited, uint32_t capacity, __gm__ uint32_t* limit)
{
    uint32_t bound = 0;
    for (uint32_t i = threadIdx.x; i < capacity; i += 32) {
        if (visited[capacity - 1 - i]) {
            bound = capacity - i;
            break;
        }
    }
    const auto value = asc_reduce_max(bound);
    if (!threadIdx.x) *limit = value;
}
#endif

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

#if MEGAMOEGRAD_URMA
// EP8-only header cells. The consumer alone owns its release stamp.
// A source never posts a late acknowledgment into another rank's next call.
constexpr uint32_t kPlanInbox = 24, kReleased = 32, kStaleConsumer = 64;

template <typename Timer>
__aicore__ inline void snapshot_plan(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    const auto base = a.local_base();
    const auto rank = a.config.rank_idx;
    timer.begin();
    asc_sync_data_barrier(DSB_DDR);
    // SyncRoutes already advanced the sender by one. Previous local
    // reductions must have released each destination before its next use.
    const auto previous = w.generations.load(base, rank) - 1;
    const auto dx = w.return_masks.load(base);
    const auto local = a.config.num_local_experts;
    uint32_t destinations = dx | (1u << rank);
    uint32_t status = w.error.load(base);
    if (!status) {
        for (uint32_t j = 0; j < local; ++j) {
            const auto g = w.replica_request.load(base, j);
            if (g) destinations |= 1u << ((g - 1) / local);
        }
        const auto count = w.num_contributors.load(base);
        for (uint32_t i = 0; i < count; ++i)
            destinations |= 1u << (w.arena.target.load(a.scratch, i) / local);
    }
    // Single check, never spin here. Stale state joins the normal
    // pre-launch error OR, so no rank can begin remote data writes.
    for (uint32_t mask = destinations; mask; mask &= mask - 1)
        if (w.generations.load(a.peers[__builtin_ctz(mask)], kReleased) != previous)
            status |= kStaleConsumer;
    timer.end(timing::kCheckReuse, timing::kGlobal, destinations, uint32_t(previous));

    timer.begin();
    const uint64_t vote = !status && w.owner_vote.load(base);
    const uint64_t packet = status | (vote << 32) | (uint64_t(dx) << 33);
    for (uint32_t p = 0; p < a.config.num_ranks; ++p)
        w.generations.store(a.peers[p], packet, kPlanInbox + rank);
    asc_sync_data_barrier(DSB_DDR);
    timer.end(timing::kPlanSnapshot, timing::kGlobal, dx, status);
}

template <typename Timer>
__aicore__ inline void release_local(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    timer.begin();
    const auto base = a.local_base();
    const auto epoch = w.generations.load(base, a.config.rank_idx);
    const auto status = w.status.load(base);
    // A timeout/stale generation poisons this workspace until reinitialization.
    // Ordinary rejected plans performed no data exchange and may advance.
    if (!(status & (layout::kPeerTimeout | kStaleConsumer))) {
        asc_sync_data_barrier(DSB_DDR);
        w.generations.store(base, epoch, kReleased);
        asc_sync_data_barrier(DSB_DDR);
    }
    timer.end(timing::kReleaseLocal, timing::kGlobal, status, uint32_t(epoch));
}
#endif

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
#if MEGAMOEGRAD_EXPERT_PULL
    eligible = false;
#endif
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

#if MEGAMOEGRAD_ADMIT
#include "admission.hpp"
#endif

template <typename Timer>
__aicore__ inline bool build_metadata(const KernelArgs& args, Workspace& workspace, Timer& timer)
{
    const auto& config = workspace.config;
    const auto base = args.local_base();
    const uint32_t core_idx = block_idx;
#if MEGAMOEGRAD_ADMIT
    auto visited = get_ptr<uint32_t>(workspace.arena.temp.address(args.scratch));
    const auto previous = workspace.generations.load(base, config.rank_idx);
    const uint32_t bank = previous & 1;
#if MEGAMOEGRAD_DATA_FLAG
    workspace.bank = bank;
    // Clear before the admission seal. No sender may post before SyncPlan.
    if ASC_IS_AIV {
        if (!asc_get_sub_block_id()) {
            timer.begin();
            using W = layout::Wire;
            if (core_idx < 8) {
                auto dst = workspace.wire_rx.address(base, bank * 8 + core_idx);
                asc_store_dev(get_ptr<uint32_t>(dst + W::w2 - 4), 0u);
                asc_store_dev(get_ptr<uint32_t>(dst + W::weight - 4), 0u);
            }
#if MEGAMOEGRAD_DATA_FLAG >= 2
            for (uint32_t i = 0; i < config.num_return_slots; ++i) {
                auto slot = bank * config.num_return_slots + i;
                for (uint32_t k = core_idx; k < W::shards; k += W::workers) {
                    auto dst = workspace.grad_rx.address(base, slot) + W::offset(k);
                    asc_store_dev(get_ptr<uint32_t>(dst + W::size(k) + 508), 0u);
                    workspace.confirmed.store(base, 0, slot * W::shards + k);
                }
            }
#endif
            asc_sync_data_barrier(DSB_DDR);
            timer.end(timing::kFlagReset, timing::kGlobal, bank, uint32_t(previous));
        }
    }
#endif
    auto seal = workspace.seals.get_ptr(base, bank);
    // A slow peer can still be reading our preceding MakePair payload.
    if (bank) workspace.pair.offset = workspace.pair_alt.offset;
#else
    auto visited = get_ptr<uint32_t>(args.scratch);
#endif
    if ASC_IS_AIV {
        if (core_idx == 0 && asc_get_sub_block_id() == 0) {
            timer.begin();
            workspace.status.store(base, 0);
#if MEGAMOEGRAD_ADMIT
            for (uint32_t p = 0; p < config.num_ranks; ++p) {
                asc_store_dev(seal->duplicate + p, ~0u);
            }
#endif
            workspace.num_tokens.store(base, config.num_tokens);
#if MEGAMOEGRAD_URMA
            workspace.return_masks.store(base, 0);
            workspace.error.store(base, pipeline::connected(config) ? 0u : 32u);
#else
            workspace.error.store(base, 0);
#endif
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
                                             visited, config.num_max_tokens_per_rank);
            timer.issue(timing::kFindRuns);
        }
        uint32_t clear_h = config.hidden;
#if MEGAMOEGRAD_CLEAR_TILES
        if (clear_h == 3584 && config.num_tokens) {
            timer.begin();
            clear_dx_tiles(workspace.dx.get_ptr(base), uint64_t(config.num_tokens) * config.num_topk,
                           2 * core_idx + asc_get_sub_block_id(), 2 * config.num_aic);
            timer.issue(timing::kClearDxTiles, timing::kGlobal, 16, clear_h);
            clear_h = 0;  // Keep dP clearing in the SIMT task. The existing group sync drains both.
        }
#endif
        timer.begin();
        asc_vf_call<simd::vf_clear_returns>(
            cce::dim3(simd::kNumThreads), workspace.dx.get_ptr(base), workspace.dp.get_ptr(base),
            uint64_t(config.num_tokens) * config.num_topk, clear_h, 2 * core_idx + asc_get_sub_block_id(), 2 * config.num_aic);
        timer.issue(timing::kClearReturns);
    }
#if MEGAMOEGRAD_ADMIT
    sync_groups();
#else
    if (!sync_peers(args, workspace, timer, timing::kSyncRoutes)) return false;
#endif
#if MEGAMOEGRAD_PAIR_BIND
    // AIV0 writes the local pair payload while AIV1 binds row metadata.
    // Both must complete at the existing barrier before sealing the route.
    const uint32_t workers = config.num_aic;
#else
    const uint32_t workers = 2 * config.num_aic;
#endif
    uint32_t worker = 0;
    bool pair_simd = false;
    if ASC_IS_AIV {
#if !MEGAMOEGRAD_ADMIT
        if (core_idx == 0 && !asc_get_sub_block_id()) {
            timer.begin();
            for (uint32_t i = 0; i < config.num_ranks; ++i)
                workspace.peer_tokens.store(base, workspace.num_tokens.load(args.peers[i]), i);
            timer.end(timing::kExchangeLengths);
        }
#endif
#if MEGAMOEGRAD_PAIR_BIND
        if (!asc_get_sub_block_id()) {
        worker = core_idx;
#else
        worker = 2 * core_idx + asc_get_sub_block_id();
#endif
        timer.begin();
        pair_simd = make_pair(get_ptr<uint16_t>(args.x), get_ptr<uint16_t>(args.dy), workspace.pair.get_ptr(base),
                              config.num_tokens, config.hidden, uint32_t(workspace.pair.stride_bytes), worker, workers);
#if MEGAMOEGRAD_PAIR_BIND
        }
#endif
    }
#if !MEGAMOEGRAD_PAIR_BIND
    // Timestamp at the existing group drain, before waiting for other lanes.
    asc_sync();
    if ASC_IS_AIV {
        timer.end(timing::kMakePair, timing::kGlobal, pair_simd ? worker | timing::kPanelSimd : worker, workers);
    }
    sync_groups<true>();
#endif
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            timer.begin();
            asc_vf_call<vf_bind_rows>(
                cce::dim3(simd::kNumThreads), get_ptr<layout::SourceRow>(args.rows), get_ptr<float>(args.prob),
                get_ptr<float>(args.row_prob ? 0 : workspace.arena.probs.address(args.scratch)),
                workspace.peer_tokens.get_ptr(base), workspace.error.get_ptr(base), config.num_rows,
                config.num_local_experts, config.num_topk, config.num_ranks, core_idx, config.num_aic,
                visited, config.num_max_tokens_per_rank,
                workspace.return_masks.get_ptr(base)
#if MEGAMOEGRAD_ADMIT
                , seal
#endif
                );
#if !MEGAMOEGRAD_ADMIT
            timer.issue(timing::kBindRows);
#endif
        }
    }
#if MEGAMOEGRAD_ADMIT
    asc_sync();
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) timer.end(timing::kBindRows, timing::kGlobal, core_idx, config.num_aic);
#if MEGAMOEGRAD_PAIR_BIND
        else timer.end(timing::kMakePair, timing::kGlobal, pair_simd ? worker | timing::kPanelSimd : worker, workers);
#endif
    }
    sync_groups<true>();
    if ASC_IS_AIV {
        if (!asc_get_sub_block_id()) {
            for (uint32_t p = core_idx; p < config.num_ranks; p += config.num_aic) {
                timer.begin();
                asc_vf_call<vf_seal_limit>(cce::dim3(32), visited + uint64_t(p) * config.num_max_tokens_per_rank,
                                           config.num_rows ? config.num_max_tokens_per_rank : 0, seal->limit + p);
                if constexpr (Timer::kEnabled) {
                    asc_sync();
                    asc_sync_data_barrier(DSB_DDR);
                    timer.end(timing::kSealLimit, timing::kGlobal, p, asc_load_dev(seal->limit + p));
                }
            }
        }
    }
#else
    sync_groups();
#endif
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()) {
            timer.begin();
            asc_vf_call<vf_clear_queues>(cce::dim3(256), get_ptr<uint32_t>(args.scratch),
                                         workspace.arena.control_bytes / sizeof(uint32_t), core_idx, config.num_aic);
            timer.issue(timing::kClearQueues);
        }
    }
    sync_groups();
#if MEGAMOEGRAD_ADMIT
    if (!admit(args, workspace, timer, previous, bank)) return false;
#if MEGAMOEGRAD_PAIR_CACHE
    // The admitted seal bounds every subsequent gather. Any lane can
    // consume any stripe, including one copied by a different lane.
    if ASC_IS_AIV {
        if (asc_get_sub_block_id() && cache_pair(workspace) && !workspace.status.load(base)) {
            timer.begin();
            const uint32_t peer = config.rank_idx ^ 1u;
            const uint32_t rows = asc_load_dev(seal->limit + peer);
#if MEGAMOEGRAD_PAIR_CACHE == 3
            // The last eight QPs may still be owned by AIV0 for weights.
            // AIV1 reads into disjoint stripes on the remaining QPs, using
            // the local symmetric address of the admitted source bank.
            const uint32_t readers = config.num_aic - 8;
            if (core_idx < readers) {
                const uint32_t begin = uint64_t(rows) * core_idx / readers;
                const uint32_t end = uint64_t(rows) * (core_idx + 1) / readers;
                if (end > begin) {
                    const uint64_t pitch = workspace.pair.stride_bytes;
                    aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                        workspace.tx_weight.get_ptr(base) + begin * pitch, workspace.pair.get_ptr(base, begin),
                        nullptr, (end - begin) * pitch, peer, core_idx, 0);
                    timer.end(timing::kPairGet, timing::kGlobal, peer, end - begin);
                    timer.begin();
                    pipeline::finish_writes(peer);
                }
            }
#else
            transfer<Transfer::kWindow>(args, workspace, workspace.pair.address(args.peers[peer]),
                                        workspace.tx_weight.address(base), rows * workspace.pair.stride_bytes);
            asc_sync();
            asc_sync_data_barrier(DSB_DDR);
#endif
            timer.end(timing::kPairCache, timing::kGlobal, peer, rows);
#if MEGAMOEGRAD_PAIR_CACHE >= 2
            // Only AIV1 reads the copy. Let AIC and AIV0 proceed to
            // shared compute and URMA while the last stripes arrive.
            // sent belongs to the legacy send_weight path, is cleared by
            // vf_clear_queues, and is unused by DATA_FLAG expert pull.
            timer.begin();
            auto ready = workspace.arena.sent.get_ptr(args.scratch);
            asc_atomic_add(ready, 1u);
            while (asc_load_dev(ready) < config.num_aic) {}
            asc_sync_data_barrier(DSB_DDR);
            timer.end(timing::kPairWait, timing::kGlobal, peer, rows);
#endif
        }
    }
#if MEGAMOEGRAD_PAIR_CACHE == 1
    if (cache_pair(workspace)) {
        timer.begin();
        sync_groups();
        timer.end(timing::kPairWait, timing::kGlobal, config.rank_idx ^ 1u, 0);
    }
#endif
#endif
#else
    if ASC_IS_AIV {
        if (!core_idx && asc_get_sub_block_id()) {
            timer.begin();
            bind_plan(args, workspace);
            timer.end(timing::kBindPlan);
#if MEGAMOEGRAD_URMA
            if (config.num_ranks <= 8) snapshot_plan(args, workspace, timer);
#endif
        }
    }
    // All ranks agree on the error path before using addresses derived from rows.
    if (!sync_peers(args, workspace, timer, timing::kSyncPlan)) return false;
    if ASC_IS_AIV {
        if (core_idx == 0 && asc_get_sub_block_id() == 0) {
            timer.begin();
            uint32_t status = 0;
            uint32_t agreed = 1;
#if MEGAMOEGRAD_URMA
            uint32_t dx_from = 0;
#endif
            for (uint32_t peer_idx = 0; peer_idx < config.num_ranks; ++peer_idx) {
#if MEGAMOEGRAD_URMA
                if (config.num_ranks <= 8) {
                    auto packet = workspace.generations.load(base, kPlanInbox + peer_idx);
                    status |= uint32_t(packet);
                    agreed &= uint32_t(packet >> 32) & 1u;
                    if (peer_idx != config.rank_idx && ((packet >> 33) & (1u << config.rank_idx)))
                        dx_from |= 1u << peer_idx;
                    continue;
                }
#endif
                status |= workspace.error.load(args.peers[peer_idx]);
                agreed &= workspace.owner_vote.load(args.peers[peer_idx]);
            }
            workspace.owner_vote.store(base, agreed, 1);
            workspace.status.store(base, status);
            workspace.pipelined.store(base, !status);
            timer.end(timing::kExchangeStatus);
#if MEGAMOEGRAD_URMA
            if (!status) {
                timer.begin();
                uint32_t dw_to = 0;
                for (uint32_t j = 0; j < config.num_local_experts; ++j) {
                    auto g = workspace.replica_request.load(base, j);
                    if (g) dw_to |= 1u << ((g - 1) / config.num_local_experts);
                }
                workspace.return_masks.store(base, dx_from, 1);
                workspace.return_masks.store(base, dw_to, 2);
                timer.end(timing::kReturnPlan, timing::kGlobal, dx_from, dw_to);
            }
#endif
        }
    }
    sync_groups();
#endif
    if (workspace.status.load(base)) return false;
#if MEGAMOEGRAD_ADMIT && !MEGAMOEGRAD_EXPERT_PULL
    if constexpr (Timer::kEnabled) timer.begin();
#endif
#if MEGAMOEGRAD_EXPERT_PULL
    timer.begin();
    workspace.owner_pack = false;
    for (uint32_t j = 0; j < config.num_local_experts; ++j)
        if (workspace.replica_request.load(base, j)) workspace.pull_mask |= 1u << j;
#if MEGAMOEGRAD_DATA_FLAG
    // Keep blocking SQ completions off the vector pack critical path.
    const uint32_t sends = workspace.num_contributors.load(base);
    workspace.send_begin = config.num_aic - (sends < 8 ? sends : 8);
#if MEGAMOEGRAD_OVERLAP
    workspace.vectors = config.num_aic;
#else
    workspace.vectors = workspace.send_begin;
#endif
#else
    workspace.vectors = config.num_aic - __builtin_popcount(workspace.pull_mask);
#endif
    timer.end(timing::kPullPlan, timing::kGlobal, workspace.pull_mask, workspace.vectors);
#if MEGAMOEGRAD_ADMIT
    timer.begin();
#endif
#else
    workspace.owner_pack = workspace.owner_vote.load(base, 1) != 0;
#endif
#if MEGAMOEGRAD_ADMIT
    // Observe the actual workspace each AIC/AIV takes into pipeline::run.
    // Pair starts at a 512-byte boundary; bits 0 and 1 encode mode and bank.
    if constexpr (Timer::kEnabled) {
        const auto offset = workspace.pair.offset;
        const uint32_t flags = uint32_t(workspace.owner_pack) | (uint32_t(offset == workspace.pair_alt.offset) << 1);
        timer.end(timing::kUsePlan, timing::kGlobal, uint32_t(offset) | flags, uint32_t(offset >> 32));
    }
#endif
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
