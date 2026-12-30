#pragma once

#if MEGAMOEGRAD_URMA
#include "shmem.h"
#if defined(ACLSHMEM_RELAY_SUPPORT) || (defined(__NPU_ARCH__) && __NPU_ARCH__ != 3510)
#error "USR-001 requires non-relay dav-3510 UDMA"
#endif
#endif
#include <ascend/sync.hpp>
#include <scheduler/mega_moe_grad.hpp>
#include <simd/mega_moe_grad.hpp>

#ifndef MEGAMOEGRAD_PAIR_DX
#define MEGAMOEGRAD_PAIR_DX 0
#endif
#ifndef MEGAMOEGRAD_DX_PREFETCH
#define MEGAMOEGRAD_DX_PREFETCH 0
#endif
#ifndef MEGAMOEGRAD_DW_CREDITS
#define MEGAMOEGRAD_DW_CREDITS 4
#endif
#ifndef MEGAMOEGRAD_WAVE
#define MEGAMOEGRAD_WAVE 2
#endif

namespace deep_ep::mega_moe_grad::comm {

constexpr uint32_t kCopyStageBytes = 32 * 1024;
constexpr uint64_t kPeerTimeoutCycles = 30'000'000'000ull;
enum class Transfer : uint32_t { kWindow, kGetPair, kPutDx, kPull };

#if MEGAMOEGRAD_PAIR_CACHE
// Direct flag posts leave the legacy weight staging window unused.
__aicore__ inline bool cache_pair(const Workspace& w)
{
    return w.config.num_ranks == 2 && w.config.num_return_slots != 0 &&
           w.pair.stride_bytes * w.config.num_max_tokens_per_rank <=
               w.tx_weight.stride_bytes * w.config.num_local_experts;
}
#endif

// AIV0 stripes contiguous weight windows across groups. For A12 and
// A7 each group owns entire rows and resolves the forward route on device.
template <Transfer kOp>
__aicore__ inline void transfer(const KernelArgs& args, const Workspace& workspace, uint64_t src, uint64_t dst,
                                uint64_t num_bytes, uint32_t row_begin = 0, uint32_t num_rows = 1, uint32_t shift = 0,
                                uint32_t* next = nullptr, uint64_t dp = 0)
{
    constexpr bool pull = kOp == Transfer::kPull;
    constexpr bool kWindow = kOp == Transfer::kWindow || pull;
    const auto& config = workspace.config;
    const uint32_t core_idx = pull ? 0 : kWindow ? uint32_t(block_idx) >> shift : block_idx;
    const uint32_t step = kWindow && !pull ? (config.num_aic >> shift) * kCopyStageBytes : kCopyStageBytes;
    uint32_t stage_idx = next ? *next : 2;
    if (stage_idx == 2) {
        kUbEmpty.notify(0);
        kUbEmpty.notify(1);
        stage_idx = 0;
    }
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
                to = workspace.dx.address(peer, route_idx);
                if (dp) asc_store_dev(get_ptr<uint32_t>(workspace.dp.address(peer, route_idx)),
                                      asc_load_dev(get_ptr<uint32_t>(dp) + row_idx));
            }
        }
        for (uint64_t offset = kWindow ? core_idx * kCopyStageBytes : 0; offset < num_bytes; offset += step) {
            const uint32_t bytes = num_bytes - offset < kCopyStageBytes ? num_bytes - offset : kCopyStageBytes;
            auto ub = reinterpret_cast<__ubuf__ uint8_t*>(16384 + stage_idx * kCopyStageBytes);
            kUbEmpty.wait(stage_idx);
            asc_copy_gm2ub(ub, get_ptr<uint8_t>(from + offset), bytes);
            kCopyFull.notify(stage_idx);
            kCopyFull.wait(stage_idx);
            asc_copy_ub2gm(get_ptr<uint8_t>(to + offset), ub, bytes);
            kUbEmpty.notify(stage_idx);
            stage_idx ^= 1;
        }
    }
    if (next) {
        *next = stage_idx;
    } else {
        kUbEmpty.wait(0);
        kUbEmpty.wait(1);
    }
}

// Each peer is the only writer of its generation. A faster rank may
// already have published the next generation by the time we poll.
template <typename Timer>
__aicore__ inline bool sync_peers(const KernelArgs& args, const Workspace& workspace, Timer& timer, timing::Stage stage)
{
    timer.begin();
    sync_groups();
    const auto& config = workspace.config;
    if (config.num_ranks == 1) {
        timer.end(stage);
        return true;
    }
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
    timer.end(stage);
    return !(workspace.status.load(base) & layout::kPeerTimeout);
}

}  // namespace deep_ep::mega_moe_grad::comm

namespace deep_ep::mega_moe_grad::pipeline {

using comm::Transfer;
using comm::transfer;

#if MEGAMOEGRAD_URMA
// Missing/self QP entries have a null queue state and quiet would return
// immediately. Reject the whole generation through the existing status vote.
__aicore__ inline bool connected(const layout::Config& c)
{
    auto info = aclshmemi_udma_qp_info_fetch();
    if (!info || info->qp_num != MEGAMOEGRAD_QPS || c.num_aic != info->qp_num ||
        c.num_ranks < 2 || c.num_ranks > 8) return false;
    auto table = aclshmemi_udma_active_table(info);
    if (!table->sq_ptr) return false;
    auto sq = reinterpret_cast<__gm__ aclshmemi_udma_wq_ctx_t*>(table->sq_ptr);
    for (uint32_t pe = 0; pe < c.num_ranks; ++pe) {
        if (pe == c.rank_idx) continue;
        for (uint32_t qp = 0; qp < MEGAMOEGRAD_QPS; ++qp)
            if (!sq[pe * MEGAMOEGRAD_QPS + qp].state_addr
#if MEGAMOEGRAD_URMA_DX_BATCH
                || sq[pe * MEGAMOEGRAD_QPS + qp].depth <= 2 * ((B + MEGAMOEGRAD_QPS - 1) / MEGAMOEGRAD_QPS)
#if MEGAMOEGRAD_MIX_QP
                   + MEGAMOEGRAD_DW_CREDITS
#endif
#endif
            ) return false;
    }
    return true;
}

// The SDK translates a symmetric *local* destination. Each AIV0 owns
// block_idx across all peers, including any shared Clos SQ/CQ.
__aicore__ inline void post_write(uint64_t dst, uint64_t src, uint32_t bytes, uint32_t pe)
{
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(get_ptr<uint8_t>(dst), get_ptr<uint8_t>(src),
                                               nullptr, bytes, pe, block_idx, 0);
}

__aicore__ inline void finish_writes(uint32_t pe)
{
    aclshmemx_udma_qp_quiet(pe, block_idx);
    asc_sync_data_barrier(DSB_DDR);
}
#endif

#if MEGAMOEGRAD_DATA_FLAG
// Direct-mode SHMEM maintains sq_head, cqe_cnt and cq_tail through cached
// scalar accesses. Quiet retires WQEs but does not hand off this cache line.
// Clean and invalidate on the outgoing owner before releasing the SQ.
template <typename Timer>
__aicore__ inline void release_qps(const KernelArgs& a, Timer& timer)
{
    timer.begin();
    auto table = aclshmemi_udma_active_table(aclshmemi_udma_qp_info_fetch());
    auto sq = reinterpret_cast<__gm__ aclshmemi_udma_wq_ctx_t*>(table->sq_ptr);
    for (uint32_t p = 0; p < a.config.num_ranks; ++p) {
        if (p == a.config.rank_idx) continue;
        auto state = sq[p * MEGAMOEGRAD_QPS + block_idx].state_addr;
        dcci_cachelines(get_ptr<uint8_t>(state), sizeof(aclshmemi_udma_queue_state_t));
    }
    asc_sync_data_barrier(DSB_DDR);
    timer.end(timing::kQpRelease, timing::kGlobal, block_idx, asc_get_sub_block_id());
}

// AIV0 has exclusive ownership of SQ[block_idx] until the local handoff.
// All MTE staging is local. The only network payloads here are URMA puts.
template <typename Timer>
__aicore__ inline void post_experts(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    using W = layout::Wire;
    const auto base = a.local_base();
    const auto count = w.num_contributors.load(base);
    for (uint32_t i = block_idx - w.send_begin; i < count; i += W::workers - w.send_begin) {
        const auto target = w.arena.target.load(a.scratch, i);
        const auto pe = target / 8, j = target % 8, home = w.home_expert.load(base, i);
        const auto src = w.weights.address(base, home);
        const auto dst = w.wire_rx.address(base, w.bank * 8 + j);
        for (uint32_t part = 0; part < 2; ++part) {
            timer.begin();
            const uint32_t off = part ? W::w2 : 0, bytes = part ? 2 * W::n : W::n;
            const uint32_t size = bytes + bytes / 32 + 512;
#if MEGAMOEGRAD_DIRECT
            // Both input planes already live in the registered symmetric window.
            // Keep the receiver's contiguous layout and publish only after Quiet.
            post_write(dst + off, src + (part ? 0 : w.expert.w2), bytes, pe);
            timer.end(timing::kWeightPost, home, target, part);
            timer.begin();
            post_write(dst + off + bytes, src + (part ? w.expert.sf1 : w.expert.sf2), bytes / 32, pe);
            timer.end(timing::kWeightScalePost, home, target, part);
#else
            const auto tx = w.wire_tx.address(base, i) + off;
            transfer<Transfer::kPull>(a, w, src + (part ? 0 : w.expert.w2), tx, bytes);
            transfer<Transfer::kPull>(a, w, src + (part ? w.expert.sf1 : w.expert.sf2), tx + bytes, bytes / 32);
            asc_store_dev(get_ptr<uint32_t>(tx + size - 4), 0xff000000u);
            flush();
            timer.end(timing::kWeightStage, home, target, part);
            timer.begin();
            post_write(dst + off, tx, size, pe);
            timer.end(timing::kWeightPost, home, target, part);
#endif
            timer.begin();
            finish_writes(pe);
#if MEGAMOEGRAD_DIRECT
            const auto remote = w.wire_rx.address(a.peers[pe], w.bank * 8 + j);
            asc_store_dev(get_ptr<uint32_t>(remote + off + size - 4), 0xff000000u);
            asc_sync_data_barrier(DSB_DDR);
#endif
            w.weight_ready.store(a.peers[pe], 1u, 2 * j + part);
            timer.end(timing::kWeightConfirm, home, target, part);
        }
    }
    asc_sync_data_barrier(DSB_DDR);
    if (block_idx >= w.send_begin) {
        release_qps(a, timer);
        w.arena.qp_ready.store(a.scratch, 1u, block_idx);
    }
}
#endif

// Every AIV0 owns a disjoint stripe. Only the last completion publishes
// both the weight and its scale to the remote AIV1 queue.
template <typename Timer>
__aicore__ inline void send_weight(const KernelArgs& a, const Workspace& w, uint32_t j, uint32_t part, Timer& timer)
{
    const auto base = a.local_base();
    const uint32_t local = a.config.num_local_experts;
    const auto& q = w.arena;
    uint32_t count = w.num_contributors.load(base);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t target = q.target.load(a.scratch, i);
        if (target % local != j) continue;
        uint64_t peer = a.peers[target / local];
        const uint32_t home = w.home_expert.load(base, i);
        uint64_t src = w.weights.address(base, home), dst = w.weights.address(peer, local + j);
        uint64_t data = part ? 0 : w.expert.w2, sf = part ? w.expert.sf1 : w.expert.sf2;
        uint64_t bytes = part ? 2 * w.weight_elements : w.weight_elements;
        if (w.owner_pack) {
            const auto& c = a.config;
            const uint64_t offset = part ? mx_bytes(w.weight_elements) : 0;
            const uint64_t packed = q.packed.address(a.scratch, home) + offset;
            simd::pack_mx_weight(get_ptr<uint8_t>(src + data), get_ptr<uint8_t>(src + sf),
                                 get_ptr<uint8_t>(packed), part ? c.hidden : c.intermediate_hidden,
                                 part ? 2 * c.intermediate_hidden : c.hidden, block_idx, c.num_aic,
#if MEGAMOEGRAD_URMA
                                 w.tx_weight.get_ptr(base, home) + offset, &timer,
#else
                                 get_ptr<uint8_t>(dst + offset), &timer,
#endif
                                 part ? timing::kOwnerTileW1 : timing::kOwnerTileW2, home, target);
            flush();
            timer.end(part ? timing::kOwnerDrainW1 : timing::kOwnerDrainW2, home, target / local, j);
#if MEGAMOEGRAD_URMA
            timer.begin();
            constexpr uint32_t tile = 256 * 128 * 33 / 32;
            const uint32_t pe = target / local;
            const uint64_t stage = w.tx_weight.address(base, home) + offset;
            const uint64_t remote = w.weights.address(base, local + j) + offset;
            for (uint64_t pos = block_idx * tile; pos < layout::mx_bytes(bytes); pos += c.num_aic * tile)
                post_write(remote + pos, stage + pos, tile, pe);
            finish_writes(pe);
            timer.end(part ? timing::kUrmaW1 : timing::kUrmaW2, home, pe, j);
#endif
            auto s = q.slot.get_ptr(a.scratch, home);
            // Exactly one destination per requested home, so the home
            // completion count also elects the unique remote publisher.
            if (last(part ? &s->packed1 : &s->packed2, c.num_aic)) {
                timer.begin();
                w.weight_ready.store(peer, 1, 2 * j + part);
                timer.end(part ? timing::kOwnerPublishW1 : timing::kOwnerPublishW2, home, target / local, j);
            }
            continue;
        }
        timer.begin();
#if MEGAMOEGRAD_URMA
        const uint64_t remote = w.weights.address(base, local + j);
        const uint32_t pe = target / local;
        for (uint64_t pos = block_idx * 32768; pos < bytes; pos += a.config.num_aic * 32768) {
            uint32_t n = bytes - pos < 32768 ? bytes - pos : 32768;
            post_write(remote + data + pos, src + data + pos, n, pe);
            post_write(remote + sf + pos / 32, src + sf + pos / 32, n / 32, pe);
        }
        finish_writes(pe);
#else
        transfer<Transfer::kWindow>(a, w, src + data, dst + data, bytes);
        transfer<Transfer::kWindow>(a, w, src + sf, dst + sf, bytes / 32);
#endif
        flush();
        if (last(q.sent.get_ptr(a.scratch, 2 * i + part), a.config.num_aic))
            w.weight_ready.store(peer, 1, 2 * j + part);
#if MEGAMOEGRAD_URMA
        timer.end(part ? timing::kUrmaRawW1 : timing::kUrmaRawW2, home, target / local, j);
#else
        timer.end(part ? timing::kSendW1 : timing::kSendW2, home, target / local, j);
#endif
    }
}

template <typename Timer>
__aicore__ inline void dispatch(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b, Timer& timer,
                                bool cast_open = false)
{
    timer.begin();
#if MEGAMOEGRAD_GATHER
    // At most ceil(256 / 28) rows of 7,392 bytes. Each worker loads
    // independent peer records before waiting once for the entire stripe.
    constexpr uint32_t pitch = 2 * (3584 + 3584 / 32);
    static_assert(16384 + ((B + MEGAMOEGRAD_QPS - 1) / MEGAMOEGRAD_QPS) * pitch <= 128 * 1024);
    auto ub = reinterpret_cast<__ubuf__ uint8_t*>(16384);
    auto rows = get_ptr<layout::SourceRow>(a.rows) + e.first + b * B;
    uint32_t n = 0;
    for (uint32_t r = block_idx; r < e.count(b); r += e.workers) {
        const auto peer = a.peers[load(&rows[r].src_rank_idx)];
        const auto token = load(&rows[r].token_idx);
        auto from = w.pair.address(peer, token);
#if MEGAMOEGRAD_PAIR_CACHE
        if (comm::cache_pair(w) && peer != a.local_base())
            from = w.tx_weight.address(a.local_base()) + token * w.pair.stride_bytes;
#endif
        asc_copy_gm2ub(ub + n * pitch, get_ptr<uint8_t>(from), pitch);
        ++n;
    }
    if (n) {
        kCopyFull.notify();
        kCopyFull.wait();
        auto dst = get_ptr<uint8_t>(e.panel(b).pair + uint64_t(block_idx) * pitch);
        asc_copy_ub2gm_align(dst, ub, n, pitch, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             e.workers * pitch, pitch);
    }
#else
    transfer<Transfer::kGetPair>(a, w, 0, e.panel(b).pair, w.pair.stride_bytes, e.first + b * B, e.count(b));
#endif
    flush();
    if (last(&e.block[b].arrived, e.workers)) asc_atomic_add(&e.state->pairs, 1u);
#if MEGAMOEGRAD_GATHER
    if constexpr (Timer::kEnabled) b |= timing::kBatchGet;
#endif
    timer.end(timing::kGetPair, e.slot, b | (cast_open ? timing::kCastOpen : 0), e.count(b));
}

// Only grouped dW uses these persistent credits. Its GM sources and remote
// slots stay live until SyncReturns, independently of home slot admission.
struct DwPipe {
    uint32_t next = 2;
#if MEGAMOEGRAD_URMA
    // One communication lane owns each SQ. In pull mode dW reads immutable
    // GM, so local input packing and MTE dispatch may overlap its completion.
    uint32_t pending_peers = 0;
#if MEGAMOEGRAD_MIX_QP
    bool crossed_dx = false;
#endif
#if MEGAMOEGRAD_EXPERT_PULL
    static constexpr uint32_t capacity = MEGAMOEGRAD_DW_CREDITS;
    static_assert(capacity == 4 || capacity == 8);
    uint32_t credits = 0, outstanding = 0; // four bits per peer
#if MEGAMOEGRAD_DATA_FLAG >= 2
    // Track exactly the WQEs covered by each peer Quiet. Do not publish a
    // group-wide flag when a different SQ still has an outstanding shard.
    uint64_t notice[capacity]{};
    uint32_t destination[capacity]{}, shard[capacity]{};
    __aicore__ void remember(uint32_t peer, uint64_t address, uint32_t key)
    {
        notice[outstanding] = address;
        destination[outstanding] = peer;
        shard[outstanding] = key;
    }
#endif
#endif

    template <typename Timer>
    __aicore__ void retire(uint32_t peer, uint32_t count, Timer& timer)
    {
#if MEGAMOEGRAD_MIX_QP
        crossed_dx = false;
#endif
        timer.begin();
        finish_writes(peer);
        timer.end(timing::kUrmaDwQuiet, timing::kGlobal, peer, count);
#if MEGAMOEGRAD_DATA_FLAG >= 2
        uint32_t keep = 0;
        for (uint32_t i = 0; i < outstanding; ++i) {
            if (destination[i] == peer) {
                timer.begin();
                asc_store_dev(get_ptr<uint32_t>(notice[i]), 1u);
                timer.end(timing::kDwConfirm, timing::kGlobal, peer, shard[i]);
            } else {
                notice[keep] = notice[i];
                destination[keep] = destination[i];
                shard[keep++] = shard[i];
            }
        }
        asc_sync_data_barrier(DSB_DDR);
#endif
        pending_peers &= ~(1u << peer);
#if MEGAMOEGRAD_EXPERT_PULL
        credits &= ~(15u << (4 * peer));
        outstanding -= count;
#endif
    }

    template <typename Timer>
    __aicore__ void posted(uint32_t peer, Timer& timer)
    {
        const uint32_t bit = 1u << peer;
#if MEGAMOEGRAD_EXPERT_PULL
        pending_peers |= bit;
        credits += 1u << (4 * peer);
#if MEGAMOEGRAD_DIRECT
        // The oldest destination had the longest time to make progress.
        peer = destination[0];
#endif
        if (++outstanding == capacity) retire(peer, (credits >> (4 * peer)) & 15u, timer);
#else
        if (pending_peers & bit) retire(peer, 2, timer);
        else pending_peers |= bit;
#endif
    }

    template <typename Timer>
    __aicore__ void finish_pending(Timer& timer)
    {
        while (pending_peers) {
            const auto peer = __builtin_ctz(pending_peers);
#if MEGAMOEGRAD_EXPERT_PULL
            retire(peer, (credits >> (4 * peer)) & 15u, timer);
#else
            retire(peer, 1, timer);
#endif
        }
    }

    template <typename Timer>
    __aicore__ void before_row(bool dx, Timer& timer)
    {
#if MEGAMOEGRAD_MIX_QP
        // dW reads registered, immutable GM. It owns no UB bank or dX
        // staging buffer. Delay its quiet by at most one dX task. A dX
        // quiet does not publish any of the outstanding dW flags.
        if (!pending_peers) return;
        if (!crossed_dx) {
            crossed_dx = dx;
            if constexpr (Timer::kEnabled) {
                timer.begin();
                timer.end(timing::kDwOverlap, timing::kGlobal, pending_peers, outstanding);
            }
            return;
        }
#endif
        finish_pending(timer);
    }
#endif

    __aicore__ void drain()
    {
        if (next == 2) return;
        kUbEmpty.wait(0);
        kUbEmpty.wait(1);
        flush();
        next = 2;
    }
};

struct DxRouteCache {
    uint32_t peer[10], route[10];  // At most ceil(256 / 28) rows per lane.
};

// The winner owns both CastDx UB slots until MTE3 drains. Read the final C5
// row once, run the original conversion, and write only the BF16 route bytes.
template <uint32_t Rows, bool Inspect = false, typename Probe = int, uint32_t Bank = 0, bool Precast = false>
__aicore__ inline void stream_dx_rows(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b,
                                      uint64_t dp, Probe* probe = nullptr, uint64_t stage = 0,
                                      DxRouteCache* routes = nullptr)
{
    static_assert(Rows == 1 || Rows == 2);
    constexpr uint32_t chunk = 8192;
    auto rows = get_ptr<layout::SourceRow>(a.rows) + e.first + b * B;
    auto src = get_ptr<float>(e.panel(b).du);
    kUbEmpty.notify(0);
    kUbEmpty.notify(1);
    uint32_t slot = 0;
    const uint32_t step = Rows * e.workers;
    for (uint32_t r = block_idx; r < B; r += step, slot ^= 1) {
        auto x = reinterpret_cast<__ubuf__ float*>(16384 + slot * chunk * 6);
        auto y = reinterpret_cast<__ubuf__ bfloat16_t*>(x + chunk);
        const uint32_t n = Rows == 2 && r + e.workers < B ? 2 : 1;
        // Prime both UB slots once. Subsequent iterations refill the slot
        // released by MTE3 while the vector pipe converts the current rows.
        constexpr bool ahead = MEGAMOEGRAD_DX_PREFETCH && !Precast;
        for (uint32_t lead = ahead && r != uint32_t(block_idx); lead <= uint32_t(ahead); ++lead) {
            const auto row = r + lead * step;
            if (row >= B) break;
            const auto bank = slot ^ lead;
            auto buf = reinterpret_cast<__ubuf__ float*>(16384 + bank * chunk * 6);
            kUbEmpty.wait(bank);
            auto from = src + uint64_t(row) * e.h;
            if (Rows == 2 && row + e.workers < B) {
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(buf), reinterpret_cast<__gm__ uint8_t*>(from),
                                     2, e.h * 4, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     e.workers * e.h * 4, e.h * 4);
            } else {
                asc_copy_gm2ub(buf, from, e.h * 4);
            }
            kInputFull.notify(bank);
        }
        kInputFull.wait(slot);
        vf_dx_block(x, y, n * e.h);
        // Rows in a pair can target unrelated peers. Reuse the slot only
        // after all original row PUTs, including the odd last row.
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t i = r + j * e.workers;
            if constexpr (Precast) {
                if (!j) {
                    kOutputFull.notify(slot);
                    kOutputFull.wait(slot);
                }
                asc_copy_ub2gm(get_ptr<bfloat16_t>(stage + uint64_t(i) * e.h * 2), y + j * e.h, e.h * 2);
                continue;
            }
            const uint32_t rank = load(&rows[i].src_rank_idx);
            const uint64_t peer = a.peers[rank];
            const uint64_t route = uint64_t(load(&rows[i].token_idx)) * a.config.num_topk + load(&rows[i].topk_idx);
#if MEGAMOEGRAD_REUSE_ROUTES
            if (routes) {
                const uint32_t index = i / e.workers;
                routes->peer[index] = rank;
                routes->route[index] = uint32_t(route);
            }
#endif
            if (dp) asc_store_dev(get_ptr<uint32_t>(w.dp.address(peer, route)), load(get_ptr<uint32_t>(dp) + i));
            if (!j) {
                kOutputFull.notify(slot);
                kOutputFull.wait(slot);
            }
#if MEGAMOEGRAD_URMA
            auto to = peer == a.local_base() ? w.dx.address(peer, route)
                                             : w.tx_dx.address(a.local_base(), block_idx + Bank * e.workers) + uint64_t(i) * e.h * 2;
            asc_copy_ub2gm(get_ptr<bfloat16_t>(to), y + j * e.h, e.h * 2);
#else
            asc_copy_ub2gm(get_ptr<bfloat16_t>(w.dx.address(peer, route)), y + j * e.h, e.h * 2);
#endif
            if constexpr (Inspect) {
                if (!j && r == uint32_t(block_idx)) probe->first_put();
            }
        }
        kUbEmpty.notify(slot);
    }
    kUbEmpty.wait(0);
    kUbEmpty.wait(1);
}

template <bool Timed = true, typename Clock = void>
__aicore__ inline uint32_t send(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t part, uint32_t i,
                            uint32_t owner, uint32_t shift, uint32_t* next, bool joint = false, Clock* clock = nullptr)
{
    const auto base = a.local_base();
    if (part == kDp) {
        // A5 is a single FP32 per inverse route. Do not send line padding.
        auto rows = get_ptr<layout::SourceRow>(a.rows) + e.first + i * B;
        auto src = get_ptr<uint32_t>(e.panel(i).dp);
        for (uint32_t r = block_idx; r < e.count(i); r += e.workers) {
            uint64_t peer = a.peers[load(&rows[r].src_rank_idx)];
            uint32_t route = load(&rows[r].token_idx) * a.config.num_topk + load(&rows[r].topk_idx);
            asc_store_dev(get_ptr<uint32_t>(w.dp.address(peer, route)), load(src + r));
        }
    } else if (part == kDx) {
        const auto p = e.panel(i);
#if MEGAMOEGRAD_REUSE_ROUTES
        DxRouteCache cached;
        auto saved = e.stream_dx(i) && e.workers >= 28 ? &cached : nullptr;
        if (e.stride_dx(i)) stream_dx_rows<2>(a, w, e, i, joint ? p.dp : 0, (int*)nullptr, 0, saved);
        else if (e.stream_dx(i)) stream_dx_rows<1>(a, w, e, i, joint ? p.dp : 0, (int*)nullptr, 0, saved);
#else
        if (e.stride_dx(i)) stream_dx_rows<2>(a, w, e, i, joint ? p.dp : 0);
        else if (e.stream_dx(i)) stream_dx_rows<1>(a, w, e, i, joint ? p.dp : 0);
#endif
#if MEGAMOEGRAD_URMA
        const bool stream = e.stream_dx(i);
        const auto rows = get_ptr<layout::SourceRow>(a.rows) + e.first + i * B;
        const auto stage = w.tx_dx.address(base, block_idx);
        const uint32_t bytes = e.h * 2;
        if (!stream) {
            // Tail/unfused path has already converted BF16 in the private panel.
            for (uint32_t r = block_idx; r < e.count(i); r += e.workers) {
                uint32_t pe = load(&rows[r].src_rank_idx);
                uint32_t route = load(&rows[r].token_idx) * a.config.num_topk + load(&rows[r].topk_idx);
                uint64_t to = pe == a.config.rank_idx ? w.dx.address(base, route) : stage + r * bytes;
                auto ub = reinterpret_cast<__ubuf__ uint8_t*>(16384);
                asc_copy_gm2ub(ub, get_ptr<uint8_t>(p.pair + r * bytes), bytes);
                kCopyFull.notify(0);
                kCopyFull.wait(0);
                asc_copy_ub2gm(get_ptr<uint8_t>(to), ub, bytes);
                kUbEmpty.notify(0);
                kUbEmpty.wait(0);
                if (joint) asc_store_dev(get_ptr<uint32_t>(w.dp.address(a.peers[pe], route)), load(get_ptr<uint32_t>(p.dp) + r));
            }
        }
        flush();
#if MEGAMOEGRAD_DATA_FLAG >= 2 && (MEGAMOEGRAD_QPS == 28 || MEGAMOEGRAD_MIX_QP)
        if constexpr (Timed && !__is_same(Clock, void)) {
            clock->end(timing::kDxCastStage, e.slot, i, e.count(i) | (MEGAMOEGRAD_DX_PREFETCH && stream ? 512u : 0u));
            clock->begin();
        }
#endif
        uint32_t peers = 0, count = 0;
#if MEGAMOEGRAD_URMA_DX_BATCH
        // Cast and tail DMA have drained. Borrow 64 bytes per owned row
        // from slot zero, never the low 16 KiB. connected() verifies depth.
        auto buf = reinterpret_cast<__ubuf__ uint8_t*>(16384);
        aclshmemx_submit_state_t batch{};
        const uint32_t n = e.count(i);
#if MEGAMOEGRAD_REUSE_ROUTES
        uint32_t pos = 0;
        uint32_t next_pe = block_idx >= n ? a.config.rank_idx : saved ? saved->peer[0] : load(&rows[block_idx].src_rank_idx);
#else
        uint32_t next_pe = block_idx < n ? load(&rows[block_idx].src_rank_idx) : a.config.rank_idx;
#endif
        uint32_t submits = 0;
#endif
        for (uint32_t r = block_idx; r < e.count(i); r += e.workers) {
#if MEGAMOEGRAD_URMA_DX_BATCH
            const uint32_t pe = next_pe;
#if MEGAMOEGRAD_REUSE_ROUTES
            const uint32_t current = pos++;
            next_pe = r + e.workers >= n ? a.config.rank_idx :
                      saved ? saved->peer[pos] : load(&rows[r + e.workers].src_rank_idx);
#else
            next_pe = r + e.workers < n ? load(&rows[r + e.workers].src_rank_idx) : a.config.rank_idx;
#endif
#else
            uint32_t pe = load(&rows[r].src_rank_idx);
#endif
            if (pe == a.config.rank_idx) continue;
#if MEGAMOEGRAD_REUSE_ROUTES
            uint32_t route = saved ? saved->route[current] :
                             load(&rows[r].token_idx) * a.config.num_topk + load(&rows[r].topk_idx);
#else
            uint32_t route = load(&rows[r].token_idx) * a.config.num_topk + load(&rows[r].topk_idx);
#endif
#if MEGAMOEGRAD_URMA_DX_BATCH
            auto dst = w.dx.get_ptr(base, route);
            auto src = get_ptr<uint8_t>(stage + r * bytes);
            // Only contiguous runs in the original row order share a submission.
            // The local sentinel also forces the final remote run to close.
            if (pe == next_pe) {
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3>(reinterpret_cast<__gm__ uint8_t*>(dst), src,
                    buf, bytes, pe, block_idx, 0, aclshmemx_defer_t(batch));
            } else {
                if (batch.pending_count)
                    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3>(reinterpret_cast<__gm__ uint8_t*>(dst), src,
                        buf, bytes, pe, block_idx, 0, aclshmemx_submit_t(batch));
                else
                    post_write(w.dx.address(base, route), stage + r * bytes, bytes, pe);
                if constexpr (Timed) ++submits;
            }
#else
            post_write(w.dx.address(base, route), stage + r * bytes, bytes, pe);
#endif
            peers |= 1u << pe;
            if constexpr (Timed) ++count;
        }
#if MEGAMOEGRAD_DATA_FLAG >= 2 && (MEGAMOEGRAD_QPS == 28 || MEGAMOEGRAD_MIX_QP)
        if constexpr (Timed && !__is_same(Clock, void)) {
            uint32_t flags = peers;
#if MEGAMOEGRAD_REUSE_ROUTES
            if (saved) flags |= 256u;
#endif
#if MEGAMOEGRAD_PRIVATE_ROWS
            flags |= 512u;
#endif
#if MEGAMOEGRAD_DEFER_DP
            flags |= 1024u;
#endif
            clock->end(timing::kDxPostStage, e.slot, i, flags);
            clock->begin();
        }
#endif
        for (uint32_t mask = peers; mask; mask &= mask - 1) finish_writes(__builtin_ctz(mask));
        if constexpr (!Timed) return 0;
#if MEGAMOEGRAD_URMA_DX_BATCH
        return (peers << 24) | (count << 16) | (1u << 13) | (submits << 9);
#else
        return (peers << 24) | (count << 16);
#endif
#else
        else transfer<Transfer::kPutDx>(a, w, p.pair, 0, e.h * 2, e.first + i * B, e.count(i), 0, nullptr, joint ? p.dp : 0);
#endif
    } else {
        uint64_t dst = w.dw.address(a.peers[owner], w.return_slot.load(base, e.slot - e.local));
        const uint64_t bytes = 128ull * (part == kDw2 ? e.h : 2 * e.width) * sizeof(float);
        uint64_t offset = (part == kDw2 ? 2 * w.weight_elements * sizeof(float) : 0) + i * bytes;
#if MEGAMOEGRAD_URMA
        // All columns retired. Partition the full 128-row window into adjacent
        // contiguous ranges, one WQE per worker, retaining grouped ownership.
        uint32_t workers = e.workers >> shift, worker = block_idx >> shift;
        uint64_t lo = (bytes / 32 * worker / workers) * 32;
        uint64_t hi = (bytes / 32 * (worker + 1) / workers) * 32;
        uint64_t remote = w.dw.address(base, w.return_slot.load(base, e.slot - e.local));
        post_write(remote + offset + lo, addr(e.dw1) + offset + lo, hi - lo, owner);
        if (!next) finish_writes(owner);
#else
        transfer<Transfer::kWindow>(a, w, addr(e.dw1) + offset, dst + offset, bytes, 0, 1, shift, next);
#endif
    }
    if (!next) flush();
    return 0;
}

// The first reservation wins. A dX owner can include dP unless AIV0
// reserved dP earlier. Later reservations must inspect the dX completion
// mask to learn whether that owner actually returned both results.
struct RowStripe {
    __gm__ uint32_t *claimed, *sent;
    uint32_t dx, dp;

    __aicore__ RowStripe(const Expert& e, uint32_t b)
    {
        claimed = e.block[b].row_claim + (block_idx >> 4);
        sent = e.block[b].row_sent + (block_idx >> 4);
        dx = 1u << (block_idx & 15);
        dp = dx << 16;
    }

    template <typename Timer>
    __aicore__ void put_dx(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b,
                           bool joint, bool assist, Timer& timer) const
    {
        asc_sync_data_barrier(DSB_DDR);
        timer.begin();
        const auto tx = send<Timer::kEnabled>(a, w, e, kDx, b, 0, 0, nullptr, joint, &timer);
        uint32_t coord = b | (assist ? timing::kDxAssist : 0) | (joint ? timing::kJointDp : 0);
        if constexpr (Timer::kEnabled) {
            if (e.stream_dx(b)) coord |= timing::kDxStream;
            if (e.stride_dx(b)) coord |= timing::kDxStride;
        }
#if MEGAMOEGRAD_URMA
        timer.end(timing::kUrmaDx, e.slot, coord, e.count(b) | tx);
#else
        timer.end(timing::kPutDx, e.slot, coord, e.count(b));
#endif
#if !MEGAMOEGRAD_PRIVATE_ROWS
        asc_atomic_or(sent, dx | (joint ? dp : 0));
#endif
    }
};

__aicore__ inline uint32_t pending_row(const Window& job, uint32_t b)
{
    const uint32_t offset = b - job.start;
    return offset < 32 ? job.bits & (1u << offset) : 0;
}

template <typename Timer>
__aicore__ inline bool assist_dx(Window& jobs, const KernelArgs& a, const Workspace& w, const Expert& e, Timer& timer)
{
    for (uint32_t mask = jobs.bits; mask; mask &= mask - 1) {
        const uint32_t b = jobs.index(mask);
        if (load(&e.block[b].dx) != kDxShards) continue;
        jobs.pop(mask);
        RowStripe stripe(e, b);
        const uint32_t prior = asc_atomic_or(stripe.claimed, stripe.dx);
        if (prior & stripe.dx) return false;
        const bool joint = !(prior & stripe.dp) && load(&e.block[b].dp);
        stripe.put_dx(a, w, e, b, joint, true, timer);
        return true;
    }
    return false;
}

// Private to one AIV0 and one replica window. At the last home opening
// every replica has released its inputs. Its dW queues can only shrink.
struct DwOrder {
    static_assert(kSlotsPerWindow <= 8);
    uint32_t count = 0, cursor = 0, down = 0, up = 0;

    template <typename Lane>
    __aicore__ void open(const Lane* queue, uint32_t slots)
    {
        count = slots;
        cursor = (block_idx >> 2) % slots;
        for (uint32_t j = 0; j < slots; ++j) {
            if (queue[j].jobs[kDw2].bits) down |= 1u << j;
            if (queue[j].jobs[kDw1].bits) up |= 1u << j;
        }
    }
};

#if MEGAMOEGRAD_URMA && MEGAMOEGRAD_URMA_DX_BATCH
// Only full single-peer stripes are candidates. The local and mixed cases
// retain the general path. The forward row plan is immutable.
__aicore__ inline uint32_t stripe_peer(const KernelArgs& a, const Expert& e, uint32_t b)
{
    auto row = get_ptr<layout::SourceRow>(a.rows) + e.first + b * B;
    const auto pe = load(&row[block_idx].src_rank_idx);
    if (pe == a.config.rank_idx) return pe;
    for (uint32_t i = block_idx + e.workers; i < B; i += e.workers)
        if (load(&row[i].src_rank_idx) != pe) return a.config.rank_idx;
    return pe;
}

#if MEGAMOEGRAD_PREP_DX
// The ordinary path only uses rows congruent to block_idx modulo 32 in
// each private bank. Give each full home block a different unused residue.
// Full blocks occupy disjoint intervals of B rows, even across ragged slots.
__aicore__ inline uint64_t precast_base(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b)
{
    const uint32_t id = e.first / B + b;
    const uint32_t row = block_idx ^ (1 + id % 31);
    return w.tx_dx.address(a.local_base(), block_idx + 32 * (id / 31)) +
           uint64_t(row) * e.h * 2 - uint64_t(block_idx) * e.h * 2;
}

template <typename Timer>
__aicore__ inline void precast_homes(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    if (a.config.num_aic != 32) return;
    for (uint32_t s = 0; s < a.config.num_local_experts; ++s) {
        Expert e(a, w, s);
        if (e.first / B >= 62) return;
        for (uint32_t b = 0; b < e.rows / B && e.first / B + b < 62; ++b) {
            if (!e.stride_dx(b)) continue;
            RowStripe stripe(e, b);
            timer.begin();
            if (load(&e.block[b].dx) != kDxShards || !load(&e.block[b].dp) ||
                (load(stripe.claimed) & (stripe.dx | stripe.dp)) ||
                stripe_peer(a, e, b) == a.config.rank_idx) {
                timer.end(timing::kDxPrecast, s, b, 0);
                continue;
            }
            asc_sync_data_barrier(DSB_DDR);
            stream_dx_rows<2, false, int, 0, true>(a, w, e, b, 0, nullptr, precast_base(a, w, e, b));
            flush();
            timer.end(timing::kDxPrecast, s, b, 1);
            // Racing a fallback is harmless. Neither path ever rewrites
            // this stripe before SyncReturns, including if it goes unused.
            asc_atomic_or(&e.block[b].prepared, 1u << block_idx);
        }
    }
}
#endif

template <uint32_t Bank, typename Timer>
__aicore__ inline void prepare_post(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b,
                                    uint32_t peer, Timer& timer)
{
    // row_claim covers both results. C5 and dP are already retired.
    asc_sync_data_barrier(DSB_DDR);
    timer.begin();
    const auto base = a.local_base();
    auto stage = w.tx_dx.address(base, block_idx + Bank * e.workers);
    auto rows = get_ptr<layout::SourceRow>(a.rows) + e.first + b * B;
    uint32_t tag = peer | (Bank << 8);
#if MEGAMOEGRAD_PREP_DX
    if (load(&e.block[b].prepared) & (1u << block_idx)) {
        asc_sync_data_barrier(DSB_DDR);
        stage = precast_base(a, w, e, b);
        auto src = get_ptr<uint32_t>(e.panel(b).dp);
        for (uint32_t i = block_idx; i < B; i += e.workers) {
            uint64_t route = uint64_t(load(&rows[i].token_idx)) * a.config.num_topk + load(&rows[i].topk_idx);
            asc_store_dev(get_ptr<uint32_t>(w.dp.address(a.peers[peer], route)), load(src + i));
        }
        if constexpr (Timer::kEnabled) tag |= 1u << 10;
    } else
#endif
        stream_dx_rows<2, false, int, Bank>(a, w, e, b, e.panel(b).dp);
    flush();
    timer.end(timing::kDxPrepare, e.slot, b, tag);

    timer.begin();
    auto buf = reinterpret_cast<__ubuf__ uint8_t*>(16384);
    aclshmemx_submit_state_t batch{};
    // The SDK drains its UB-to-SQ copy at submit. Payload remains in
    // registered GM until quiet, so the next conversion can reuse UB.
    for (uint32_t i = block_idx; i < B; i += e.workers) {
        auto route = load(&rows[i].token_idx) * a.config.num_topk + load(&rows[i].topk_idx);
        auto dst = get_ptr<uint8_t>(w.dx.address(base, route));
        auto src = get_ptr<uint8_t>(stage + uint64_t(i) * e.h * 2);
        if (i + e.workers < B)
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3>(dst, src, buf, e.h * 2, peer, block_idx, 0,
                                                        aclshmemx_defer_t(batch));
        else
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3>(dst, src, buf, e.h * 2, peer, block_idx, 0,
                                                        aclshmemx_submit_t(batch));
    }
    timer.end(timing::kDxSubmit, e.slot, b, tag);
}

template <typename Timer>
__aicore__ inline void confirm_dx(const Expert& e, uint32_t b, uint32_t peer, uint32_t bank, Timer& timer)
{
    timer.begin();
    finish_writes(peer);
    RowStripe stripe(e, b);
    asc_atomic_or(stripe.sent, stripe.dx | stripe.dp);
    if constexpr (Timer::kEnabled) {
        const auto coord = b | timing::kDxStream | timing::kDxStride | timing::kJointDp;
        const auto info = B | (1u << 9) | (1u << 13) | (1u << 14) | (bank << 15)
                        | (((B + e.workers - 1 - block_idx) / e.workers) << 16) | (1u << (24 + peer));
        timer.end(timing::kUrmaDx, e.slot, coord, info);
    }
}
#endif

// Only the owning AIV0 consumes these private pending windows.
struct Returns {
    Window inputs;
    Window jobs[4];
    uint32_t dw_peer = 0, dw_first = 0, dw_shift = 0;
    // Sentinel keeps legacy dW1 mapping on all non-URMA/small-grid paths.
    uint32_t wide_first = 8;
    bool initialized = false;

    // Call after complete() initializes the sliding windows. PutDx for
    // every block implies C5 retirement, hence all readers of the packed
    // W1/W2 alias are done. C4/C6 and PutDw use separate panel/dW storage.
    // A sibling reservation never retires either result. A joint post-flush
    // acknowledgement can retire both pending windows on this core.
    __aicore__ bool can_open_home() const
    {
        return !(inputs.bits | jobs[kDp].bits | jobs[kDx].bits);
    }

    __aicore__ bool has_dw() const { return jobs[kDw1].bits | jobs[kDw2].bits; }

#if MEGAMOEGRAD_EARLY_DW
    // Only probe a ready head. The normal return pass still owns every miss.
    // FIX writes immutable registered storage, independent of input UB use.
    template <typename Timer>
    __aicore__ bool post_ready_dw(const KernelArgs& a, const Workspace& w, const Expert& e,
                                  Timer& timer, DwPipe& pipe)
    {
        for (uint32_t op = 0; op < 2; ++op) {
            const uint32_t part = op ? kDw1 : kDw2;
            const auto mask = jobs[part].bits;
            if (mask && dw_ready(e, part, dw_index(part, mask))) {
                submit(a, w, e, timer, part, mask, &pipe);
                return true;
            }
        }
        return false;
    }
#endif

    // A sent pair can only originate in put_dx after its flush. Only this
    // AIV0 consumes these private windows. No result bit is ever cleared in GM.
    __aicore__ uint32_t acknowledge(const Expert& e, bool consume)
    {
        auto& x = jobs[kDx];
        auto& p = jobs[kDp];
        uint32_t confirmed = 0;
        for (uint32_t mask = x.bits & p.bits; mask; mask &= mask - 1) {
            RowStripe stripe(e, __builtin_ctz(mask));
            const uint32_t both = stripe.dx | stripe.dp;
            if ((load(stripe.sent) & both) == both) confirmed |= mask & -mask;
        }
        if (consume && confirmed) {
            asc_sync_data_barrier(DSB_DDR);
            x.bits &= ~confirmed;
            p.bits &= ~confirmed;
        }
        return confirmed;
    }

    // Only packed weights alias the home. Each readiness shard follows the
    // last C5 weight read. Replica dX and dP keep their private panels
    // and their own pending jobs until the normal send/ack paths finish.
    __aicore__ bool casts_ready(const KernelArgs& a, const Expert& e) const
    {
        if (!initialized || !dw_shift || inputs.bits || !e.replica || !help_dx(a, e) ||
            e.blocks > 32 || e.rows % B || can_open_home()) return false;
        for (uint32_t b = e.blocks; b > 0; --b) {
            if (load(&e.block[b-1].dx) != kDxShards || !load(&e.block[b-1].dp)) return false;
        }
        asc_sync_data_barrier(DSB_DDR);
        return true;
    }

    __aicore__ bool complete(const KernelArgs& a, const Workspace& w, const Expert& e)
    {
        if (!e.blocks) return true;
        if (!initialized) {
#if MEGAMOEGRAD_ROTATE_PACK
            inputs.init((e.blocks * kPackShards + e.workers - 1 - pack_owner(e)) / e.workers);
#else
            inputs.split(e.blocks * kPackShards, e.workers);
#endif
            jobs[kDp].init(e.blocks);
            jobs[kDx].init(e.blocks);
            if (e.replica) {
                dw_peer = (w.replica_request.load(a.local_base(), e.slot - e.local) - 1) / e.local;
                // A whole 128-row window belongs to (peer + 2*slot + row) % 4.
                // Compact only this group's jobs. Keep the full-width path for
                // small grids and windows shorter than one full-grid DMA round.
#if MEGAMOEGRAD_DATA_FLAG >= 2
                constexpr uint32_t minimum_ranks = 2; // wire offsets require the grouped 8/4 partition
#else
                constexpr uint32_t minimum_ranks = 4;
#endif
                if (a.config.num_ranks >= minimum_ranks && e.workers >= 16 && !(e.workers & 3) && e.h >= 64 * e.workers &&
                    2 * e.width >= 64 * e.workers) {
                    dw_shift = 2;
                    dw_first = (uint32_t(block_idx) - dw_peer - 2 * e.slot) & 3;
                }
                const uint32_t bias = (1u << dw_shift) - 1 - dw_first;
                jobs[kDw2].init((e.width / 128 + bias) >> dw_shift);
#if MEGAMOEGRAD_URMA
                // One 128-row dW1 window is 1024*width bytes. Four
                // contiguous ranges, each <= 256 MiB per QP put.
                if (dw_shift && e.workers == 32 && e.h >= 8 * 128 && e.width <= (1u << 20)) {
                    wide_first = (uint32_t(block_idx) - 4 * e.slot) & 7;
                    jobs[kDw1].init((e.h / 128 + 7 - wide_first) >> 3);
                } else
#endif
                {
                    jobs[kDw1].init((e.h / 128 + bias) >> dw_shift);
                }
            }
            initialized = true;
        }
        return !(inputs.bits | jobs[kDp].bits | jobs[kDx].bits | jobs[kDw1].bits | jobs[kDw2].bits);
    }

    template <typename Timer>
    __aicore__ bool issue_input(const KernelArgs& a, const Workspace& w, const Expert& e, Timer& timer,
                                DwPipe* pipe = nullptr)
    {
        return issue_routed_input(inputs, a, w, e, timer, pipe);
    }

    __aicore__ static bool dw_ready(const Expert& e, uint32_t part, uint32_t i)
    {
        const uint32_t cols = part == kDw2 ? e.q : 2 * e.j;
        const uint32_t first = part == kDw2 ? 0 : 2 * e.j * e.q;
        return pipeline::complete(e.dw_done + first + i * cols, cols);
    }

    __aicore__ uint32_t dw_index(uint32_t part, uint32_t mask) const
    {
        if (part == kDw1 && wide_first < 8) return wide_first + (jobs[part].index(mask) << 3);
        return dw_first + (jobs[part].index(mask) << dw_shift);
    }

    template <typename Timer>
    __aicore__ bool issue_rows(const KernelArgs& a, const Workspace& w, const Expert& e, Timer& timer,
                               uint32_t part, uint32_t b, DwPipe* pipe)
    {
        const uint32_t x = pending_row(jobs[kDx], b), p = pending_row(jobs[kDp], b);
        const bool dx = x && (part == kDx || load(&e.block[b].dx) == kDxShards);
        const bool dp = p && (part == kDp || load(&e.block[b].dp));
        RowStripe stripe(e, b);
#if MEGAMOEGRAD_PRIVATE_ROWS
        // Pull excludes sibling sends. This QP owner alone consumes its
        // pending bits, and only after the same flush and URMA completion.
        constexpr uint32_t prior = 0;
#else
        const uint32_t prior = asc_atomic_or(stripe.claimed, (dx ? stripe.dx : 0) | (dp ? stripe.dp : 0));
#endif
        if (prior & stripe.dx) {
            const uint32_t done = load(stripe.sent);
            if (!(done & stripe.dx)) return false;
            asc_sync_data_barrier(DSB_DDR);
            if (dx) jobs[kDx].pop(x);
            if (!dp) return true;
            if (done & stripe.dp) {
                jobs[kDp].pop(p);
                return true;
            }
        } else if (dx) {
            // Only a local send reuses AIV0's UB. A sibling acknowledgement
            // above leaves both dW credits and the next slot intact.
#if MEGAMOEGRAD_URMA
            if (pipe) pipe->before_row(true, timer);
#endif
            if (pipe) pipe->drain();
#if MEGAMOEGRAD_URMA && MEGAMOEGRAD_URMA_DX_BATCH && !MEGAMOEGRAD_MIX_QP
            // Never hold the first stripe waiting for another producer.
            // Only the current URMA sender owns these two row bits. Restrict
            // pairing to adjacent joint heads, within both pending masks.
            if (dp && !e.shared && ((!e.replica && e.workers == 32) || MEGAMOEGRAD_PAIR_DX) &&
                b + 1 < e.rows / B &&
                e.stride_dx(b) && x == (jobs[kDx].bits & -jobs[kDx].bits) &&
                p == (jobs[kDp].bits & -jobs[kDp].bits)) {
                const auto x2 = pending_row(jobs[kDx], b + 1), p2 = pending_row(jobs[kDp], b + 1);
                if (x2 && p2 && load(&e.block[b + 1].dx) == kDxShards && load(&e.block[b + 1].dp)) {
                    const auto first = stripe_peer(a, e, b);
                    const auto second = stripe_peer(a, e, b + 1);
                    RowStripe other(e, b + 1);
                    if (first != second && first != a.config.rank_idx && second != a.config.rank_idx &&
                        !(load(other.claimed) & (other.dx | other.dp))) {
                        asc_atomic_or(other.claimed, other.dx | other.dp);
                        prepare_post<0>(a, w, e, b, first, timer);
                        prepare_post<1>(a, w, e, b + 1, second, timer);
                        confirm_dx(e, b, first, 0, timer);
                        confirm_dx(e, b + 1, second, 1, timer);
                        jobs[kDx].pop(x);
                        jobs[kDx].pop(x2);
                        jobs[kDp].pop(p);
                        jobs[kDp].pop(p2);
                        return true;
                    }
                }
            }
#endif
            stripe.put_dx(a, w, e, b, dp, false, timer);
            jobs[kDx].pop(x);
            if (dp) jobs[kDp].pop(p);
            return true;
        }
        // dP won first or dX was already sent alone. Keep scalar A5.
        submit(a, w, e, timer, kDp, p, pipe);
        return true;
    }

    template <typename Timer>
    __aicore__ void submit(const KernelArgs& a, const Workspace& w, const Expert& e, Timer& timer, uint32_t part,
                           uint32_t mask, DwPipe* pipe, uint32_t decision = 0, uint32_t elapsed = 0)
    {
        auto& job = jobs[part];
        const bool weight = part == kDw2 || part == kDw1;
        const uint32_t i = weight ? dw_index(part, mask) : job.index(mask);
        auto next = weight && dw_shift && pipe ? &pipe->next : nullptr;
#if MEGAMOEGRAD_URMA
        if (pipe && !next) {
            if (weight) pipe->finish_pending(timer);
            else pipe->before_row(part == kDx, timer);
        }
#endif
        if (pipe && !next) pipe->drain();
        const bool continued = next && *next != 2;
        asc_sync_data_barrier(DSB_DDR);
        timer.begin();
        const bool wide = part == kDw1 && wide_first < 8;
#if MEGAMOEGRAD_DATA_FLAG >= 2
        uint32_t tx = 0;
        if (weight) {
            using W = layout::Wire;
            const bool up = part == kDw1;
            const uint32_t k = (up ? W::boundary + i * W::up : i * W::down) + (block_idx >> (wide ? 3 : 2));
            const uint32_t j = e.slot - e.local, size = W::size(k);
            const auto base = a.local_base();
            const auto slot = w.bank * a.config.num_return_slots + w.return_slot.load(base, j);
            const auto dst = w.grad_rx.address(base, slot) + W::offset(k);
            const auto raw = up ? addr(e.dw1) + (k - W::boundary) * size : addr(e.dw2) + k * size;
#if MEGAMOEGRAD_DIRECT
            // FIX has retired every column and tx_dw is registered. The
            // existing per-shard confirmation follows this QP's completion.
            post_write(dst, raw, size, dw_peer);
#else
            const auto src = w.grad_tx.address(base, j) + W::offset(k);
            transfer<Transfer::kPull>(a, w, raw, src, size);
            asc_store_dev(get_ptr<uint32_t>(src + size + 508), 0xff000000u);
            flush();
            timer.end(timing::kDwStage, e.slot, k, dw_peer);
            timer.begin();
            post_write(dst, src, size + 512, dw_peer);
#endif
            const auto key = slot * W::shards + k;
            pipe->remember(dw_peer, w.confirmed.address(a.peers[dw_peer], key), key);
        } else
            tx = send<Timer::kEnabled>(a, w, e, part, i, dw_peer, dw_shift, next, false, &timer);
#else
        const auto tx = send<Timer::kEnabled>(a, w, e, part, i, dw_peer, wide ? 3 : dw_shift, next);
#endif
#if !MEGAMOEGRAD_URMA
        if constexpr (Timer::kEnabled) {
            // Keep the per-window completion timestamp. Only the timed
            // entry waits on MTE3 here, without consuming either UB credit.
            if (next) {
                constexpr PipeEvent<PIPE_MTE3, PIPE_S> done{0};
                done.notify();
                done.wait();
            }
        }
        constexpr uint32_t stages[] = {timing::kPutDw2, timing::kPutDp, timing::kPutDx, timing::kPutDw1};
#endif
        const uint32_t route = timing::kDwRoute | (wide ? timing::kDwWide : 0) | (dw_shift ? timing::kDwGroup : 0) |
                               (continued ? timing::kDwContinue : 0) | (dw_peer << 8) | 128;
        uint32_t coord = i;
        if constexpr (Timer::kEnabled) {
            coord |= elapsed;
            if (part == kDx && e.stream_dx(i)) coord |= timing::kDxStream;
            if (part == kDx && e.stride_dx(i)) coord |= timing::kDxStride;
        }
#if MEGAMOEGRAD_URMA
        constexpr uint32_t transport[] = {timing::kUrmaDw2, timing::kPutDp, timing::kUrmaDx, timing::kUrmaDw1};
        if (next) {
            // Popping a job means issued only. The registered FIX source is
            // immutable until SyncRetire and has no alias with the home.
            timer.issue(transport[part], e.slot, coord, route | decision);
            pipe->posted(dw_peer, timer);
        } else {
            timer.end(transport[part], e.slot, coord, weight ? (route | decision) : e.count(i) | tx);
        }
#else
        timer.end(stages[part], e.slot, coord, weight ? (route | decision) : e.count(i));
#endif
        job.pop(mask);
    }

    // The caller has proved the primary ready. Check at most one other
    // GM readiness vector, never wait for it and never cross the window.
    template <typename Timer>
    __aicore__ void interleave(const KernelArgs& a, const Workspace& w, const Expert& e, Timer& timer,
                               uint32_t part, uint32_t mask, uint32_t ahead, uint32_t& diverted,
                               DwPipe* pipe, uint32_t* pending, DwOrder& order)
    {
        uint64_t start = 0;
        if constexpr (Timer::kEnabled) start = asc_get_system_cycle();
        auto& live = part == kDw2 ? order.down : order.up;
        const uint32_t i = order.count - 1 - ahead;
        uint32_t candidates = diverted < 2 ? live & ~all(i + 1) : 0;
        uint32_t decision = 0, elapsed = 0;
        if constexpr (Timer::kEnabled)
            decision = timing::kDwQueue | (dw_peer << 14) | (diverted == 2 ? timing::kDwForced : 0);
        while (candidates) {
            const uint32_t later = candidates & ~all(order.cursor);
            const uint32_t j = __builtin_ctz(later ? later : candidates);
            candidates &= ~(1u << j);
            auto& next = this[j - i];
            if constexpr (Timer::kEnabled) decision += 1u << 23;
            if (next.dw_peer == dw_peer) continue;
            if constexpr (Timer::kEnabled) decision |= (j - i) << 20;
            const uint32_t bits = next.jobs[part].bits;
            if (!next.initialized || next.inputs.bits || !bits) break;
            Expert other(a, w, e.slot + j - i);
            if (!dw_ready(other, part, next.dw_index(part, bits))) break;
            if constexpr (Timer::kEnabled) elapsed = selection_time(start);
            next.submit(a, w, other, timer, part, bits, pipe, decision, elapsed);
            if (!next.jobs[part].bits) live &= ~(1u << j);
            if (pending && !next.has_dw()) *pending &= ~(1u << j);
            order.cursor = j + 1 == order.count ? 0 : j + 1;
            ++diverted;
            return;
        }
        if constexpr (Timer::kEnabled) elapsed = selection_time(start);
        submit(a, w, e, timer, part, mask, pipe, decision, elapsed);
        if (!jobs[part].bits) live &= ~(1u << i);
        diverted = 0;
    }

    __aicore__ static uint32_t selection_time(uint64_t start)
    {
        const uint64_t units = (uint64_t(asc_get_system_cycle()) - start) >> 5;
        return uint32_t(units < 127 ? units : 127) << 25;
    }

    template <typename Timer>
    __aicore__ bool issue_return(const KernelArgs& a, const Workspace& w, const Expert& e, Timer& timer,
                                 uint32_t replicas_ahead, uint32_t& diverted, DwPipe* pipe = nullptr,
                                 uint32_t* pending_dw = nullptr, DwOrder* order = nullptr)
    {
        for (uint32_t part = 0; part < 4; ++part) {
            auto& job = jobs[part];
            for (uint32_t mask = job.bits; mask; mask &= mask - 1) {
                const bool weight = part == kDw2 || part == kDw1;
                if (weight) {
                    if (!dw_ready(e, part, dw_index(part, mask))) continue;
                    if constexpr (kDwQueue) {
                        if (order && order->count && dw_shift) {
                            interleave(a, w, e, timer, part, mask, replicas_ahead, diverted, pipe, pending_dw, *order);
                            return true;
                        }
                    }
                    // Interleave four physical core groups, identical on every
                    // rank. Probe one forward slot only, falling back to parity
                    // near the window end. Never wrap into a home or next window.
                    const uint32_t group = block_idx & 3u;
                    const uint32_t delta = group <= replicas_ahead ? group : (group & 1u);
                    Returns* next = delta && replicas_ahead ? this + delta : nullptr;
                    if (diverted < 2 && next && a.config.num_ranks > 2 && next->initialized && !next->inputs.bits &&
                        next->jobs[part].bits && next->dw_peer != dw_peer) {
                        Expert other(a, w, e.slot + delta);
                        const uint32_t bits = next->jobs[part].bits;
                        if (dw_ready(other, part, next->dw_index(part, bits))) {
                            next->submit(a, w, other, timer, part, bits, pipe);
                            if (pending_dw && !next->has_dw())
                                *pending_dw &= ~(1u << ((other.slot - other.local) % kSlotsPerWindow));
                            ++diverted;
                            return true;
                        }
                    }
                    diverted = 0;
                } else {
                    const uint32_t i = job.index(mask);
#if MEGAMOEGRAD_DEFER_DP
                    // The private dX owner can consume an already-ready dP
                    // using the same route. Leave tails and late dP independent.
                    if (part == kDp && i < e.rows / B && pending_row(jobs[kDx], i) && help_dx(a, e))
                        continue;
#endif
                    if (part == kDp ? !load(&e.block[i].dp) : load(&e.block[i].dx) != kDxShards) continue;
                    if (help_dx(a, e) && i < e.rows / B) {
                        if (issue_rows(a, w, e, timer, part, i, pipe)) return true;
                        continue;
                    }
                }
                submit(a, w, e, timer, part, mask, pipe);
                return true;
            }
        }
        return false;
    }
};

__aicore__ inline bool expired(const KernelArgs& a, const Workspace& w, uint64_t start)
{
    if (uint64_t(asc_get_system_cycle()) - start < comm::kPeerTimeoutCycles) return false;
    w.status.store(a.local_base(), layout::kPeerTimeout);
    return true;
}

__aicore__ inline uint32_t weight_slot(uint32_t ordinal, uint32_t core, uint32_t local)
{
    const uint32_t alternate = ordinal ^ (core & 1u);
    return alternate < local ? alternate : ordinal;
}

// One read-only sample if dW ends before admission, then one consuming
// pass after every home is open and no input remains. Never spin on sent.
template <typename Timer>
__aicore__ inline bool ack_homes(const KernelArgs& a, const Workspace& w, Timer& timer, Returns* home,
                                 uint32_t first, uint32_t count, uint32_t& done, bool consume)
{
    bool progress = false;
    for (uint32_t i = 0; i < count; ++i) {
        auto& r = home[i];
        auto& x = r.jobs[kDx];
        auto& p = r.jobs[kDp];
        const uint32_t pending = x.bits | p.bits;
        if constexpr (!Timer::kEnabled) {
            if (!(x.bits & p.bits)) continue;
        }
        if constexpr (Timer::kEnabled) timer.begin();
        Expert e(a, w, first + i);
        if (!r.initialized || !help_dx(a, e) || e.rows % B || e.blocks > 32 || x.start || p.start) {
            if constexpr (Timer::kEnabled)
                timer.end(consume ? timing::kAckSkip : timing::kAckEarlySkip, e.slot, x.remaining(), p.remaining());
            continue;
        }
        const uint32_t both = r.acknowledge(e, consume);
        if constexpr (Timer::kEnabled)
            timer.end(consume ? timing::kAckHome : timing::kAckEarly, e.slot, pending, both);
        if (consume && both) {
            if (r.can_open_home()) done |= 1u << (count + i);
            progress = true;
        }
    }
    return progress;
}

#if MEGAMOEGRAD_EXPERT_PULL
// One physical AIV0 per active replica, including plans with holes. Pull
// immutable ND planes from the owner. Publish each layer only after scale
// and data MTE3 completion. The last R AIV0s never own a compute shard.
template <typename Timer>
__aicore__ inline void pull_expert(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    auto mask = w.pull_mask;
    for (uint32_t i = w.vectors; i < block_idx; ++i) mask &= mask - 1;
    const uint32_t j = __builtin_ctz(mask), local = a.config.num_local_experts;
    const auto base = a.local_base();
    const auto g = w.replica_request.load(base, j) - 1;
    const auto src = w.weights.address(a.peers[g / local], g % local);
    const auto dst = w.weights.address(base, local + j);
    for (uint32_t part = 0; part < 2; ++part) {
        timer.begin();
        const auto offset = part ? 0 : w.expert.w2;
        const auto sf = part ? w.expert.sf1 : w.expert.sf2;
        const auto bytes = part ? 2 * w.weight_elements : w.weight_elements;
        transfer<Transfer::kPull>(a, w, src + offset, dst + offset, bytes);
        transfer<Transfer::kPull>(a, w, src + sf, dst + sf, bytes / 32);
        flush();
        w.weight_ready.store(base, 1, 2*j + part);
        timer.end(part ? timing::kPullW1 : timing::kPullW2, local+j, g / local, g % local);
    }
}
#endif

template <typename Timer>
__aicore__ inline void communicate(const KernelArgs& a, const Workspace& w, Timer& timer)
{
    const uint32_t local = a.config.num_local_experts;
#if !MEGAMOEGRAD_EXPERT_PULL
    for (uint32_t ordinal = 0; ordinal < local; ++ordinal) {
        // Opposite issue orders for neighboring replica weight destinations.
        // Keep dispatch and physical DMA ownership fixed. The last worker
        // still publishes each weight together with its exponent array.
        const uint32_t j = weight_slot(ordinal, block_idx, local);
        Expert e(a, w, local + ordinal);
        send_weight(a, w, j, 0, timer);
        if (e.blocks) dispatch(a, w, e, 0, timer);
        send_weight(a, w, j, 1, timer);
        for (uint32_t b = 1; b < e.blocks; ++b) dispatch(a, w, e, b, timer);
    }
#endif
    for (uint32_t first = 0; first < local; first += kSlotsPerWindow) {
        const uint32_t count = local - first < kSlotsPerWindow ? local - first : kSlotsPerWindow;
        Returns queue[2 * kSlotsPerWindow]{};
        DwOrder order;
        DwPipe pipe;
#if MEGAMOEGRAD_EXPERT_PULL
        // Each wave advances one panel per active replica. Probe the oldest
        // owned shard after dispatch, without waiting for the other 31 lanes.
        // The same queues retain late shards for the ordinary ready scan.
        static_assert(kSlotsPerWindow == 8);
#if MEGAMOEGRAD_DATA_FLAG
        // Disjoint packed weights and panels allow homes in the first wave.
        uint32_t initial = w.pull_mask;
        for (uint32_t j = 0; j < local; ++j)
            if (Expert(a, w, j).blocks) initial |= 1u << (j + count);
#if MEGAMOEGRAD_OVERLAP
        // Complete a group of experts to admit C4/C6 before the last
        // expert's input arrives. Rotate the first panel by rank to spread
        // simultaneous reads, retaining original row and accumulation order.
#if MEGAMOEGRAD_EARLY_DW
        uint32_t cursor = block_idx;
        bool acquired = block_idx < w.send_begin;
#endif
        constexpr uint32_t width = MEGAMOEGRAD_WAVE;
        static_assert(width && width <= 16 && (width & (width - 1)) == 0);
        if constexpr (Timer::kEnabled) {
            timer.begin();
            timer.end(timing::kDispatchPlan, timing::kGlobal, width, initial);
        }
        for (uint32_t first_slot = 0; first_slot < 2 * count; first_slot += width) {
            uint32_t mask = initial & (((1u << width) - 1u) << first_slot);
            for (uint32_t wave = 0; mask; ++wave) {
                for (uint32_t todo = mask; todo; todo &= todo - 1) {
                    const uint32_t j = __builtin_ctz(todo);
                    Expert e(a, w, j < count ? local + j : j - count);
                    if (!e.blocks) {
                        mask &= ~(1u << j);
                        continue;
                    }
                    auto& q = queue[j];
                    if (!wave) q.complete(a, w, e);
                    const auto b = (wave + a.config.rank_idx) % e.blocks;
                    dispatch(a, w, e, b, timer);
                    if (q.inputs.bits) q.issue_input(a, w, e, timer, &pipe);
#if MEGAMOEGRAD_EARLY_DW
                    if (!acquired && w.arena.qp_ready.load(a.scratch, block_idx)) {
                        asc_sync_data_barrier(DSB_DDR);
                        acquired = true;
                    }
                    if (first_slot && acquired) {
                        const auto limit = first_slot < count ? first_slot : count;
                        // Round-robin over previously dispatched replicas.
                        // At most two head probes per panel, no readiness wait.
                        for (uint32_t n = 0; n < 2; ++n) {
                            const uint32_t r = cursor++ % limit;
                            if (!queue[r].has_dw()) continue;
                            Expert old(a, w, local + r);
                            if (queue[r].post_ready_dw(a, w, old, timer, pipe)) break;
                        }
                    }
#endif
                    if (wave + 1 == e.blocks) mask &= ~(1u << j);
                }
            }
        }
#else
        for (uint32_t b = 0, mask = initial; mask; ++b) {
#endif
#else
        for (uint32_t b = 0, mask = w.pull_mask; mask; ++b) {
#endif
#if !MEGAMOEGRAD_OVERLAP
            for (uint32_t todo = mask; todo; todo &= todo - 1) {
                const uint32_t j = __builtin_ctz(todo);
                Expert e(a, w, j < count ? local + j : j - count);
                dispatch(a, w, e, b, timer);
                auto& q = queue[j];
                if (!b) q.complete(a, w, e);
                if (q.inputs.bits && q.inputs.at(q.inputs.bits, e.workers) / kPackShards <= b)
                    q.issue_input(a, w, e, timer, &pipe);
                if (b + 1 == e.blocks) mask &= ~(1u << j);
            }
        }
#endif
#endif
        uint32_t done = 0, opened = 0;
        uint32_t diverted = 0;
        // Only replicas are unlocked initially. Drop exhausted inputs from the
        // priority scan so long dW tails do not repeatedly probe every slot.
        uint32_t pending = all(count), burst = 0;
#if MEGAMOEGRAD_DATA_FLAG
        opened = all(count);
        pending = initial;
        bool qp_owned = block_idx < w.send_begin;
#endif
        // Include unopened replicas until complete() has initialized them
        // or certified an empty slot. A diversion can retire another bit.
        uint32_t pending_dw = all(count), passes = 0, attempts = 0, misses = 0;
        bool sampled = false, batched = false, timed_out = false;
#if MEGAMOEGRAD_EXPERT_PULL && MEGAMOEGRAD_URMA
        bool dx_drained = false;
#endif
        uint64_t start = asc_get_system_cycle();
#if MEGAMOEGRAD_EXPERT_PULL && MEGAMOEGRAD_URMA
        while (done != all(2 * count) || !dx_drained) {
#else
        while (done != all(2 * count)) {
#endif
            if constexpr (Timer::kEnabled && kHomeAck) passes += !pending_dw;
            bool progress = false;
            // After two preferred packs allow one pass in original slot order.
            // A missing stripe never prevents another slot from returning data.
            for (uint32_t mask = burst < 2 ? pending : 0; mask; mask &= mask - 1) {
                const uint32_t i = __builtin_ctz(mask);
                Expert e(a, w, first + (i < count ? local + i : i - count));
                auto& q = queue[i];
                if (!q.complete(a, w, e)) progress = q.issue_input(a, w, e, timer, &pipe);
                if (!q.inputs.bits) pending &= ~(1u << i);
                if (progress) break;
            }
            burst = progress ? burst + 1 : 0;
            const uint32_t waiting = all(count) & ~opened;
            if (!progress && waiting) {
                const uint32_t i = __builtin_ctz(waiting);
                if (queue[i].dw_shift && !queue[i].inputs.bits) {
                    Expert replica(a, w, local + first + i);
                    if (queue[i].casts_ready(a, replica)) {
                        Expert home(a, w, first + i);
#if MEGAMOEGRAD_URMA && !MEGAMOEGRAD_EXPERT_PULL
                        if (home.blocks) pipe.finish_pending(timer);
#endif
                        if (home.blocks) pipe.drain();
                        for (uint32_t b = 0; b < home.blocks; ++b) dispatch(a, w, home, b, timer, true);
                        opened |= 1u << i;
                        pending |= 1u << (count + i);
                        progress = true;
                    }
                }
            }
            for (uint32_t i = 0; !progress && i < 2 * count; ++i) {
                if ((done & (1u << i)) || (i >= count && !(opened & (1u << (i - count))))) continue;
                Expert e(a, w, first + (i < count ? local + i : i - count));
                const bool complete = queue[i].complete(a, w, e);
                if (i < count && !(opened & (1u << i)) && queue[i].can_open_home()) {
                    Expert home(a, w, first + i);
#if MEGAMOEGRAD_URMA && !MEGAMOEGRAD_EXPERT_PULL
                    if (home.blocks) pipe.finish_pending(timer);
#endif
                    if (home.blocks) pipe.drain();
                    for (uint32_t b = 0; b < home.blocks; ++b) dispatch(a, w, home, b, timer);
                    opened |= 1u << i;
                    pending |= 1u << (count + i);
                    progress = true;
                }
                if (complete) {
                    done |= 1u << i;
                    progress = true;
                } else if (!progress) {
                    const uint32_t ahead = i < count ? count - 1 - i : 0;
                    progress = queue[i].issue_input(a, w, e, timer, &pipe);
                    if (!progress) {
#if MEGAMOEGRAD_DATA_FLAG
                        if (!qp_owned) {
                            if (!w.arena.qp_ready.load(a.scratch, block_idx)) continue;
                            asc_sync_data_barrier(DSB_DDR);
                            qp_owned = true;
                        }
#endif
                        progress = queue[i].issue_return(a, w, e, timer, ahead, diverted, &pipe,
                                                         kHomeAck ? &pending_dw : nullptr,
                                                         kDwQueue && i < count ? &order : nullptr);
                        if constexpr (Timer::kEnabled && kHomeAck) {
                            if (!pending_dw && i >= count) {
                                ++attempts;
                                misses += !progress;
                            }
                        }
                    }
                }
                if (!queue[i].inputs.bits) pending &= ~(1u << i);
                if constexpr (kHomeAck) {
                    if (i < count && !queue[i].has_dw()) pending_dw &= ~(1u << i);
                }
            }
            if constexpr (kDwQueue) {
                if (!order.count && count > 1 && opened == all(count)) order.open(queue, count);
            }
#if MEGAMOEGRAD_URMA
            // In pull mode drain at the credit limit, before row sends,
            // before the final ack or on exit. Never wait for future posts.
#if MEGAMOEGRAD_EXPERT_PULL
            if (!pending_dw) pipe.finish_pending(timer);
#else
            if (!progress || !pending_dw) pipe.finish_pending(timer);
#endif
#if MEGAMOEGRAD_EXPERT_PULL
            // A full 4K destination is one 16x256-token completion window.
            // Out-of-order expert rows cannot certify a smaller dense prefix.
            // Count all AIV1s, even owners without remote rows. Row jobs pop
            // after quiet/MTE completion; dW may still have work in flight.
            if (!dx_drained && opened == all(count) && (!pending || done == all(2*count))) {
                bool ready = true;
                for (uint32_t i = 0; i < 2*count && ready; ++i)
                    ready = (done & (1u << i)) || (queue[i].initialized && queue[i].can_open_home());
                if (ready) {
                    timer.begin();
                    flush();
                    const auto base = a.local_base();
                    auto shared = w.arena.slot.get_ptr(a.scratch, 2*local);
                    const bool publish = last(&shared->owner, a.config.num_aic);
                    timer.end(timing::kDxPrefix, timing::kGlobal, a.config.num_tokens, publish);
                    if (publish) {
                        timer.begin();
                        const auto rank = a.config.rank_idx;
                        const auto epoch = w.generations.load(base, rank);
                        const auto peers = w.return_masks.load(base) & ~(1u << rank);
                        asc_sync_data_barrier(DSB_DDR);
                        for (uint32_t p = 0; p < a.config.num_ranks; ++p)
                            if (peers & (1u << p)) w.generations.store(a.peers[p], epoch, 16 + rank);
                        asc_sync_data_barrier(DSB_DDR);
                        timer.end(timing::kPublishDx, timing::kGlobal, peers, uint32_t(epoch));
                    }
                    dx_drained = true;
                }
            }
#endif
#endif
#if !MEGAMOEGRAD_PRIVATE_ROWS
            if (kHomeAck && !pending_dw && !batched) {
                if (!pending && opened == all(count)) {
                    progress |= ack_homes(a, w, timer, queue + count, first, count, done, true);
                    batched = true;
                } else if constexpr (Timer::kEnabled) {
                    if (!sampled) ack_homes(a, w, timer, queue + count, first, count, done, false);
                    sampled = true;
                }
            }
#endif
            if (progress)
                start = asc_get_system_cycle();
            else if (expired(a, w, start)) {
                timed_out = true;
                break;
            }
        }
#if MEGAMOEGRAD_URMA
        pipe.finish_pending(timer);
#endif
        if constexpr (Timer::kEnabled && kHomeAck) {
            timer.begin();
            timer.end(timing::kAckScans, first, passes, misses);
            timer.begin();
            const uint32_t live = pipe.next != 2;
            pipe.drain();
            timer.end(timing::kAckDrain, first, attempts, live);
        } else pipe.drain();
        if (timed_out) return;
    }
#if MEGAMOEGRAD_DATA_FLAG
    release_qps(a, timer);
#endif
}

}  // namespace deep_ep::mega_moe_grad::pipeline
