#pragma once

#include <c_api/asc_simd.h>

namespace deep_ep::mega_moe_grad {

template <pipe_t kSrc, pipe_t kDst>
struct PipeEvent {
    uint32_t base;

    __aicore__ void notify(uint32_t stage_idx = 0) const { asc_sync_notify(kSrc, kDst, static_cast<event_t>(base + stage_idx)); }
    __aicore__ void wait(uint32_t stage_idx = 0) const { asc_sync_wait(kSrc, kDst, static_cast<event_t>(base + stage_idx)); }
};

// L0 and L1 use distinct credits. Vector and communication use private UB.
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1Full{2};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1Empty{2};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kUbEmpty{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kCopyFull{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kInputFull{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kOutputFull{0};

// All groups, including groups without a tail tile, retire the same issue.
template <bool Drained = false>
__aicore__ inline void sync_groups() {
    constexpr uint32_t kCubeDone = 0, kVectorDone = 1, kAllVectors = 2;
    if constexpr (!Drained) asc_sync();
    if ASC_IS_AIC {
        asc_sync_block_arrive(PIPE_FIX, kCubeDone);
        asc_sync_block_wait(PIPE_S, kVectorDone);
    }
    if ASC_IS_AIV {
        asc_sync_block_wait(PIPE_S, kCubeDone);
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_inter_arrive(PIPE_MTE3, kAllVectors);
        asc_sync_inter_wait(PIPE_S, kAllVectors);
        asc_sync_block_arrive(PIPE_MTE3, kVectorDone);
    }
}
} // namespace deep_ep::mega_moe_grad
