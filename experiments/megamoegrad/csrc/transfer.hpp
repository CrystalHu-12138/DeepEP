#pragma once
#include "layout.hpp"

namespace megamoegrad {
enum Copy { WINDOW, GET_PAIR, PUT_DX, PUT_DP };

// Called exclusively by AIV0. Contiguous A34/A68 windows stripe across
// groups. Each routed row has one owner for A12, A5 and A7.
__aicore__ inline void transfer(const Args& a, const Layout& l, Copy op, Addr src, Addr dst,
                                uint64_t bytes, unsigned begin = 0, unsigned rows = 1)
{
    constexpr unsigned chunk = 32 * 1024;
    unsigned slot = 0, core = block_idx;
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    for (unsigned row = op == WINDOW ? 0 : core; row < rows; row += a.cores) {
        Addr from = src, to = dst;
        if (op != WINDOW) {
            Addr info = a.rows + uint64_t(begin + row) * sizeof(Row);
            Addr base = a.peers[load(info + 4)];
            uint64_t token = load(info + 8);
            if (op == GET_PAIR) {
                from = base + l.pair + token * l.pitch;
                to += row * bytes;
            } else {
                from += row * bytes;
                to = base + (op == PUT_DX ? l.dx : l.dp) + (token * a.topk + load(info + 12)) * bytes;
            }
        }
        for (uint64_t i = op == WINDOW ? core * chunk : 0; i < bytes; i += op == WINDOW ? a.cores * chunk : chunk) {
            unsigned n = bytes - i < chunk ? bytes - i : chunk;
            auto ev = slot ? EVENT_ID1 : EVENT_ID0;
            auto ub = reinterpret_cast<__ubuf__ uint8_t*>(slot * chunk);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
            asc_copy_gm2ub(ub, ptr<uint8_t>(from + i), n);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
            asc_copy_ub2gm(ptr<uint8_t>(to + i), ub, n);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
            slot ^= 1;
        }
    }
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

// Persistent, monotone generations. A faster peer may have published the
// next generation already. Flags are initialized once when the window is
// established, never cleared while another rank can access them.
__aicore__ inline bool rendezvous(const Args& a)
{
    join();
    if (a.world == 1) return true;
    if ASC_IS_AIV {
        if (block_idx == 0 && asc_get_sub_block_id() == 0) {
            auto flags = ptr<uint64_t>(a.peers[a.rank]);
            uint64_t gen = asc_load_dev(flags + a.rank) + 1;
            for (unsigned p = 0; p < a.world; ++p)
                asc_store_dev(ptr<uint64_t>(a.peers[p]) + a.rank, gen);
            asc_sync_data_barrier(DSB_DDR);
            uint64_t start = asc_get_system_cycle();
            for (unsigned p = 0; p < a.world; ++p) {
                while (asc_load_dev(flags + p) < gen) {
                    if (uint64_t(asc_get_system_cycle()) - start > 30'000'000'000ull) {
                        store(a.peers[a.rank] + Layout::status, 16);
                        break;
                    }
                }
            }
            asc_sync_data_barrier(DSB_DDR);
        }
    }
    join();
    return !(load(a.peers[a.rank] + Layout::status) & 16);
}

// Each W assigns its own receive slots in deterministic (E, column) order.
// Only E knows which replicas are active. Return each ordinal directly to E.
__aicore__ inline void distribute(const Args& a, const Layout& l)
{
    Addr self = a.peers[a.rank];
    unsigned count = 0;
    for (unsigned p = 0; p < a.world; ++p) {
        Addr peer = a.peers[p];
        if (block_idx == 0) store(self + Layout::lengths + 4 * p, load(peer + Layout::tokens));
        if (p == a.rank) continue;
        for (unsigned j = 0; j < a.local; ++j) {
            unsigned req = load(peer + l.requests + j * 4);
            if (!req || (req - 1) / a.local != a.rank) continue;
            if (count == a.returns) {
                if (block_idx == 0) store(self + Layout::error, load(self + Layout::error) | 4);
                return;
            }
            unsigned home = (req - 1) % a.local;
            if (block_idx == 0) {
                store(self + l.homes + 4 * count, home);
                store(peer + l.targets + 4 * j, count);
            }
            transfer(a, l, WINDOW, self + Layout::weights + home * l.stride,
                     peer + Layout::weights + (a.local + j) * l.stride, l.stride);
            ++count;
        }
    }
    if (block_idx == 0) store(self + Layout::incoming, count);
}
} // namespace megamoegrad
