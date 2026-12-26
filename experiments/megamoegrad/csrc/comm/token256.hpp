#pragma once

#include <comm/mega_moe_grad.hpp>
#include <scheduler/token256.hpp>

namespace deep_ep::mega_moe_grad::token256 {

using comm::Transfer;
using comm::transfer;

// Every AIV0 owns a disjoint stripe. Only the last completion publishes
// both the weight and its scale to the remote AIV1 queue.
__aicore__ inline void send_weight(const KernelArgs& a, const Workspace& w, uint32_t j, uint32_t part) {
    const auto base = a.local_base();
    auto q = &get_ptr<Arena>(a.scratch)->queues;
    uint32_t count = w.num_contributors.load(base);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t target = load(&q->target[i]);
        if (target % L != j)
            continue;
        uint64_t peer = a.peers[target / L];
        uint64_t src = w.weights.address(base, w.home_expert.load(base, i)), dst = w.weights.address(peer, L + j);
        uint64_t data = part ? 0 : w.expert.w2, sf = part ? w.expert.sf1 : w.expert.sf2;
        uint64_t bytes = part ? 2 * H * I : H * I;
        transfer<Transfer::kWindow>(a, w, src + data, dst + data, bytes);
        transfer<Transfer::kWindow>(a, w, src + sf, dst + sf, bytes / 32);
        flush();
        if (last(&q->weights[i][part], P))
            w.weight_ready.store(peer, 1, 2 * j + part);
    }
}

__aicore__ inline void dispatch(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t b) {
    transfer<Transfer::kGetPair>(a, w, 0, addr(&e.panels[b].pair[0][0]), w.pair.stride_bytes, e.first + b * B, e.count(b));
    flush();
    if (last(&e.state->block[b].arrived, P))
        publish(&e.state->pairs, b);
}

__aicore__ inline void send(const KernelArgs& a, const Workspace& w, const Expert& e, uint32_t part, uint32_t i) {
    const auto base = a.local_base();
    if (part == kDp) {
        // A5 is a single FP32 per inverse route. Do not send line padding.
        auto rows = get_ptr<layout::SourceRow>(a.rows) + e.first + i * B;
        auto src = get_ptr<uint32_t>(addr(e.panels[i].dp));
        for (uint32_t r = block_idx; r < e.count(i); r += P) {
            uint64_t peer = a.peers[load(&rows[r].src_rank_idx)];
            uint32_t route = load(&rows[r].token_idx) * a.config.num_topk + load(&rows[r].topk_idx);
            asc_store_dev(get_ptr<uint32_t>(w.dp.address(peer, route)), load(src + r));
        }
    } else if (part == kDx) {
        transfer<Transfer::kPutDx>(a, w, addr(&e.panels[i].wire[0][0]), 0, H * 2, e.first + i * B, e.count(i));
    } else {
        uint32_t j = e.slot - L, owner = (w.replica_request.load(base, j) - 1) / L;
        uint64_t dst = w.dw.address(a.peers[owner], w.return_slot.load(base, j));
        constexpr uint32_t bytes = 128 * H * sizeof(float);
        uint64_t offset = (part == kDw2 ? 2ull * I * H * sizeof(float) : 0) + i * bytes;
        transfer<Transfer::kWindow>(a, w, addr(e.dw1) + offset, dst + offset, bytes);
    }
    flush();
}

// Each AIV0 keeps its own acknowledgements. A missing part does not
// prevent other ready rows or slots from using this core's DMA banks.
struct Returns {
    uint32_t sent[4] = {};

    __aicore__ bool complete(const Expert& e) const {
        return !e.blocks || (sent[kDp] == all(e.blocks) && sent[kDx] == all(e.blocks) &&
                             (!e.replica || (sent[kDw2] == all(M2) && sent[kDw1] == all(M1))));
    }

    __aicore__ bool issue(const KernelArgs& a, const Workspace& w, const Expert& e) {
        for (uint32_t part = 0; part < 4; ++part) {
            const bool weight = part == kDw2 || part == kDw1;
            if (weight && !e.replica)
                continue;
            uint32_t ready = weight ? all(part == kDw2 ? M2 : M1) : load(part == kDp ? &e.state->dp : &e.state->dx);
            ready &= ~sent[part];
            while (ready) {
                uint32_t i = __builtin_ctz(ready);
                ready &= ready - 1;
                if (weight && !token256::complete(part == kDw2 ? &e.state->dw2[i] : &e.state->dw1[i]))
                    continue;
                asc_sync_data_barrier(DSB_DDR);
                send(a, w, e, part, i);
                sent[part] |= 1u << i;
                return true;
            }
        }
        return false;
    }
};

__aicore__ inline bool expired(const KernelArgs& a, const Workspace& w, uint64_t start) {
    if (uint64_t(asc_get_system_cycle()) - start < comm::kPeerTimeoutCycles)
        return false;
    w.status.store(a.local_base(), layout::kPeerTimeout);
    return true;
}

__aicore__ inline void communicate(const KernelArgs& a, const Workspace& w) {
    for (uint32_t j = 0; j < L; ++j) {
        Expert e(a, w, L + j);
        send_weight(a, w, j, 0);
        if (e.blocks)
            dispatch(a, w, e, 0);
        send_weight(a, w, j, 1);
        for (uint32_t b = 1; b < e.blocks; ++b)
            dispatch(a, w, e, b);
    }
    Returns queue[2 * L]{};
    uint32_t done = 0;
    uint64_t start = asc_get_system_cycle();
    while (done != all(2 * L)) {
        bool progress = false;
        for (uint32_t i = 0; i < 2 * L; ++i) {
            if ((done & (1u << i)) || (i >= L && !(done & (1u << (i - L)))))
                continue;
            Expert e(a, w, (i + L) % (2 * L));
            if (queue[i].complete(e)) {
                if (i < L) {
                    Expert home(a, w, i);
                    for (uint32_t b = 0; b < home.blocks; ++b)
                        dispatch(a, w, home, b);
                }
                done |= 1u << i;
                progress = true;
            } else {
                progress = queue[i].issue(a, w, e);
            }
            if (progress)
                break;
        }
        if (progress)
            start = asc_get_system_cycle();
        else if (expired(a, w, start))
            return;
    }
}

} // namespace deep_ep::mega_moe_grad::token256
