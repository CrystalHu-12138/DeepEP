// Included inside comm. Only the admitted URMA build uses this protocol.
__aicore__ inline __gm__ uint32_t* requests(__gm__ layout::Admission* record)
{
    return reinterpret_cast<__gm__ uint32_t*>(record + 1);
}

template <class Timer>
__aicore__ inline void seal_routes(const KernelArgs& a, const Workspace& w, Timer& timer,
                                   uint64_t previous, uint32_t bank)
{
    const auto base = a.local_base();
    const auto& c = a.config;
    auto local = w.seals.get_ptr(base, bank);
    timer.begin();
    asc_sync_data_barrier(DSB_DDR);
    const auto released = w.generations.load(base, kReleased);
    // Every rank is its own mandatory reuse target. OR of all self
    // checks is the same as OR of all destination checks, without racing
    // a peer still consuming the previous call.
    const uint32_t error = w.error.load(base) | (released == previous ? 0u : kStaleConsumer);
    asc_store_dev(&local->released, released);
    timer.end(timing::kCheckReuse, timing::kGlobal, 1u << c.rank_idx, uint32_t(released));
    timer.begin();
    asc_store_dev(&local->tokens, c.num_tokens);
    asc_store_dev(&local->error, error);
    asc_store_dev(&local->capacity, c.num_return_slots);
    const uint32_t eligible = a.gate && !(c.hidden % 256) && !(c.intermediate_hidden % 256) &&
                              w.weight_elements / (256 * 128) >= c.num_aic;
#if MEGAMOEGRAD_EXPERT_PULL
    asc_store_dev(&local->eligible, 0u);
#else
    asc_store_dev(&local->eligible, eligible);
#endif
    for (uint32_t j = 0; j < c.num_local_experts; ++j)
        asc_store_dev(requests(local) + j, w.replica_request.load(base, j));
    asc_store_dev(&local->epoch, previous + 1);
    asc_sync_data_barrier(DSB_DDR);
    timer.end(timing::kSealRoutes, timing::kGlobal, bank, uint32_t(previous + 1));
}

// Each lane reads a different immutable record into private local GM.
// The next invocation uses the other bank. Reuse two calls later cannot
// start until this reader has entered the intervening SyncPlan.
template <class Timer>
__aicore__ inline void gather_routes(const KernelArgs& a, const Workspace& w, Timer& timer, uint32_t bank)
{
    for (uint32_t peer = block_idx; peer < a.config.num_ranks; peer += a.config.num_aic) {
        timer.begin();
        auto src = w.seals.address(a.peers[peer], bank);
        auto dst = w.gathered.address(a.local_base(), peer);
        auto ub = reinterpret_cast<__ubuf__ uint8_t*>(16384);
        for (uint64_t i = 0; i < w.seals.stride_bytes; i += kCopyStageBytes) {
            const auto left = w.seals.stride_bytes - i;
            const uint32_t bytes = left < kCopyStageBytes ? left : kCopyStageBytes;
            asc_copy_gm2ub(ub, get_ptr<uint8_t>(src + i), bytes);
            kCopyFull.notify(0);
            kCopyFull.wait(0);
            asc_copy_ub2gm(get_ptr<uint8_t>(dst + i), ub, bytes);
            kUbEmpty.notify(0);
            kUbEmpty.wait(0);
        }
        pipeline::flush();
        timer.end(timing::kGetSeal, timing::kGlobal, peer, bank);
    }
}

template <class Timer>
__aicore__ inline void replay_routes(const KernelArgs& a, const Workspace& w, Timer& timer, uint64_t previous)
{
    const auto base = a.local_base();
    const uint32_t rank = a.config.rank_idx, local = a.config.num_local_experts;
    uint32_t status = 0, agreed = 1, dx_from = 0, dw_to = 0;
    uint32_t length[8]{}, count[8]{}, capacity[8]{};
    timer.begin();
    for (uint32_t p = 0; p < a.config.num_ranks; ++p) {
        auto s = w.gathered.get_ptr(base, p);
        if (asc_load_dev(&s->epoch) != previous + 1 || asc_load_dev(&s->released) != previous)
            status |= kStaleConsumer;
        length[p] = asc_load_dev(&s->tokens);
        capacity[p] = asc_load_dev(&s->capacity);
        w.peer_tokens.store(base, length[p], p);
        status |= asc_load_dev(&s->error);
        agreed &= asc_load_dev(&s->eligible);
    }
    timer.end(timing::kExchangeLengths);
    timer.begin();
    // Keep the vote private. A posted GM clear followed by LD_DEV may
    // observe the preceding call and split the packed/raw weight format.
    uint64_t seen = 0;
    // Reproduce every owner's order locally. No post-barrier remote
    // return_slot store may race a producer issuing its first write.
    for (uint32_t p = 0; p < a.config.num_ranks; ++p) {
        auto s = w.gathered.get_ptr(base, p);
        for (uint32_t j = 0; j < local; ++j) {
            const auto request = asc_load_dev(requests(s) + j);
            if (!request) continue;
            const uint32_t g = request - 1, owner = g / local;
            if (owner >= a.config.num_ranks || owner == p) { status |= layout::kInvalidReplica; continue; }
            if (count[owner] >= capacity[owner]) { status |= layout::kNoReturnSlot; continue; }
            const auto idx = count[owner]++;
            if (g < 64) {
                const auto bit = uint64_t(1) << g;
                if (seen & bit) agreed = 0;
                seen |= bit;
            } else if (agreed) {
                // Larger expert IDs use the same immutable request prefix.
                // No temporary GM, no truncation or modulo aliasing.
                for (uint32_t q = 0; q <= p && agreed; ++q) {
                    auto prior = requests(w.gathered.get_ptr(base, q));
                    for (uint32_t k = 0; k < (q == p ? j : local); ++k)
                        if (asc_load_dev(prior + k) == request) { agreed = 0; break; }
                }
            }
            if (owner == rank) {
                asc_atomic_add(&w.arena.slot.get_ptr(a.scratch, g % local)->owner, 1u);
                w.home_expert.store(base, g % local, idx);
                w.arena.target.store(a.scratch, p * local + j, idx);
            }
            if (p == rank) {
                w.return_slot.store(base, idx, j);
                dw_to |= 1u << owner;
            }
        }
    }
    w.num_contributors.store(base, count[rank]);
    timer.end(timing::kBindPlan);
    timer.begin();
    for (uint32_t p = 0; p < a.config.num_ranks; ++p) {
        auto s = w.gathered.get_ptr(base, p);
        for (uint32_t src = 0; src < a.config.num_ranks; ++src) {
            const auto limit = asc_load_dev(s->limit + src);
            if (limit > length[src]) status |= layout::kInvalidRoute;
            if (asc_load_dev(s->duplicate + src) < length[src]) status |= layout::kDuplicateRoute;
            if (limit && src == rank && p != rank) dx_from |= 1u << p;
        }
    }
    timer.end(timing::kAdmit, timing::kGlobal, status, !status && agreed);
    timer.begin();
    w.owner_vote.store(base, !status && agreed, 1);
    w.status.store(base, status);
    w.pipelined.store(base, !status);
    timer.end(timing::kExchangeStatus);
    if (!status) {
        timer.begin();
        w.return_masks.store(base, dx_from, 1);
        w.return_masks.store(base, dw_to, 2);
        timer.end(timing::kReturnPlan, timing::kGlobal, dx_from, dw_to);
    }
}

template <class Timer>
__aicore__ inline bool admit(const KernelArgs& a, const Workspace& w, Timer& timer, uint64_t previous, uint32_t bank)
{
    if ASC_IS_AIV {
        if (!block_idx && asc_get_sub_block_id()) seal_routes(a, w, timer, previous, bank);
    }
    if (!sync_peers(a, w, timer, timing::kSyncPlan)) return false;
    if ASC_IS_AIV {
        if (!asc_get_sub_block_id()) gather_routes(a, w, timer, bank);
    }
    sync_groups();
    if ASC_IS_AIV {
        if (!block_idx && !asc_get_sub_block_id()) replay_routes(a, w, timer, previous);
    }
    sync_groups();
    return true;
}
