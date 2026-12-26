#pragma once
#include "c_api/asc_simd.h"

namespace megamoegrad {
// A12, A7 and A5 use the same forward row order. Addresses are valid
// in the submitting rank's mapped peer window for the whole microbatch.
struct Route {
    uint64_t pair, dx, dp;
};

__aicore__ inline void transfer(unsigned op, __gm__ uint8_t* src, __gm__ uint8_t* dst,
                                __gm__ Route* routes, uint64_t bytes, unsigned rows,
                                unsigned core, unsigned cores)
{
    constexpr unsigned chunk = 32 * 1024;
    unsigned slot = 0;
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    // Contiguous A34/A68 windows stripe across cores. For routed copies
    // each core owns complete rows, including the dP return line.
    for (unsigned row = op == 1 ? 0 : core; row < rows; row += cores) {
        auto from = src;
        auto to = dst;
        if (op == 2) {
            from = reinterpret_cast<__gm__ uint8_t*>(routes[row].pair);
            to += row * bytes;
        } else if (op == 3) {
            from += row * bytes;
            to = reinterpret_cast<__gm__ uint8_t*>(routes[row].dx);
        } else if (op == 4) {
            from += row * bytes;
            to = reinterpret_cast<__gm__ uint8_t*>(routes[row].dp);
        }
        for (uint64_t i = op == 1 ? core * chunk : 0; i < bytes; i += op == 1 ? cores * chunk : chunk) {
            unsigned n = bytes - i < chunk ? bytes - i : chunk;
            auto ev = slot ? EVENT_ID1 : EVENT_ID0;
            auto ub = reinterpret_cast<__ubuf__ uint8_t*>(slot * chunk);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
            asc_copy_gm2ub(ub, from + i, n);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
            asc_copy_ub2gm(to + i, ub, n);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);
            slot ^= 1;
        }
    }
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}
} // namespace megamoegrad
