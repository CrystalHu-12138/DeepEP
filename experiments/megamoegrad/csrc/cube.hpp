#pragma once

#include "c_api/asc_simd.h"

namespace megamoegrad {
constexpr uint16_t DX_M = 64;
constexpr uint16_t DW_M = 128;
constexpr uint16_t TILE_N = 256;
constexpr uint16_t TILE_K = 128;
constexpr uint32_t L0_SLOT_BYTES = 32 * 1024;
static_assert((2 * DX_M + DW_M) * TILE_N * 4 <= 256 * 1024, "L0C overflow");

enum Grad { DX, DW };

// One E8M0 per 32 reduction elements. Packed L1 bytes for A and B respectively:
// [M/16, K/64, 16, 2] and [N/16, K/64, 16, 2]. Align both bases to 32 bytes.
// DW reduces over tokens: supply token-axis scales even though both loads transpose.
struct MxScale {
    __cbuf__ fp8_e8m0_t* a;
    __cbuf__ fp8_e8m0_t* b;
};

// Persistent AIC registers. Set once after asc_init(), then restore only the
// register changed by another stage. No implicit writes in init() or matmul().
namespace cube_config {
__aicore__ inline void refreshMmad()
{
    asc_set_mmad_direction_n();
}

__aicore__ inline void refreshFixpipe()
{
    // One NZ matrix. Inter-matrix strides are unused; GM row stride is per store.
    asc_set_l0c_copy_nz_para(1, 0, 0);
}

// Per-instruction fields, independent of the persistent register state.
constexpr auto KEEP = asc_unit_flag_mode::ENABLE_KEEP;
constexpr auto UPDATE = asc_unit_flag_mode::ENABLE_UPDATE;
constexpr bool DISABLE_GEMV = true;
constexpr bool USE_BIAS = false;

constexpr int8_t UB_SUB_BLOCK = 0;  // Ignored in dual-destination mode.
constexpr auto UB_SPLIT = asc_dual_dst_mode::DUAL_DST_SPLIT_M;
constexpr auto GM_CACHE = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
constexpr auto QUANT = asc_quant_mode::NoQuant;
constexpr auto RELU = asc_relu_pre_mode::NONE;
constexpr bool CHANNEL_SPLIT = false;
constexpr bool NZ2ND = true;
constexpr bool NZ2DN = false;
constexpr bool CLIP_RELU = false;
}  // namespace cube_config

// One instance per AIC. Owns L0A/B, L0C and M <-> MTE1 events 0/1.
// Pair init() and drain() once per stream of tiles. Configure the AIC separately.
// Input: packed NZ L1 tiles, zero-padded by the caller. W is stored [H,D].
// DX: dY[M,K] @ W[N,K]^T. DW: X[K,M]^T @ dY[K,N].
// Output: raw INT32 (INT8) or FP32 (floating point) accumulators.
// The caller owns L1 readiness, destination lifetime and FIX completion.
struct Cube {
private:
    unsigned slot;

    // Keep dxSlot (0/1) fixed from first to last. DW owns a separate resident tile.
    template <Grad G, class Acc, bool MX = false, class A, class B>
    __aicore__ inline __cc__ Acc* reduce(__cbuf__ A* a, __cbuf__ B* b, bool first, bool last, unsigned dxSlot,
                                         MxScale scales = {})
    {
        using namespace cube_config;
        constexpr uint16_t M = G == DX ? DX_M : DW_M;
        constexpr uint16_t N = TILE_N;
        constexpr uint16_t K = TILE_K;
        constexpr uint16_t C0 = 32 / sizeof(A);
        constexpr uint16_t K0 = K / sizeof(A);  // 8-bit: 128, BF16/FP16: 64
        static_assert(sizeof(A) == sizeof(B) && sizeof(A) <= 2 && sizeof(Acc) == 4, "Invalid types");
        static_assert(M % 32 == 0 && N % 32 == 0 && K0 % 32 == 0, "Unaligned NZ tile");
        static_assert(M * K0 * sizeof(A) <= L0_SLOT_BYTES && N * K0 * sizeof(B) <= L0_SLOT_BYTES, "L0 overflow");
        auto c = reinterpret_cast<__cc__ Acc*>((G == DX ? dxSlot : 2u) * DX_M * N * sizeof(Acc));

        for (uint16_t k = 0; k < K; k += K0) {
            const event_t ev = slot ? EVENT_ID1 : EVENT_ID0;
            auto la = reinterpret_cast<__ca__ A*>(slot * L0_SLOT_BYTES);
            auto lb = reinterpret_cast<__cb__ B*>(slot * L0_SLOT_BYTES);
            asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
            if constexpr (G == DX) {
                asc_copy_l12l0a(la, a + k * M, 0, 0, M / 16, K0 / C0, M / 16, M / 16);
                asc_copy_l12l0b(lb, b + k * N, 0, 0, N / 16, K0 / C0, N / 16, N / 16);
            } else {
                asc_copy_l12l0a_transpose(la, a, k / 16, 0, K0 / 16, M / C0, K / 16, M / 16);
                asc_copy_l12l0b_transpose(lb, b, k / 16, 0, K0 / 16, N / C0, K / 16, N / 16);
            }
            if constexpr (MX) {
                static_assert(sizeof(A) == 1 && K0 == K && K % 64 == 0, "Expected a full MXFP8 K tile");
                // MMAD_MX addresses each scale buffer at the data bank byte offset / 16.
                const uint64_t mx = slot * (L0_SLOT_BYTES / 16);
                constexpr uint16_t pairs = K / 64;
                asc_copy_l12l0a_mx(mx, scales.a, 0, 0, M / 16, pairs, pairs, pairs);
                asc_copy_l12l0b_mx(mx, scales.b, 0, 0, N / 16, pairs, pairs, pairs);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
            asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
            const auto flag = last && k + K0 == K ? UPDATE : KEEP;
            if constexpr (MX) {
                asc_mmad_mx(c, la, lb, M, K0, N, flag, DISABLE_GEMV, USE_BIAS, first);
            } else {
                asc_mmad(c, la, lb, M, K0, N, flag, DISABLE_GEMV, USE_BIAS, first && k == 0);
            }
            asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
            slot ^= 1;
        }
        return c;
    }

    // UnitFlag pairs the last MMAD and full-tile FIX. Each AIV receives ND [M/2,N].
    template <Grad G, class Acc>
    __aicore__ inline void store(__cc__ Acc* c, __ubuf__ Acc* ub)
    {
        using namespace cube_config;
        constexpr uint16_t M = G == DX ? DX_M : DW_M;
        asc_copy_l0c2ub(ub, c, TILE_N, M, TILE_N, M, UB_SUB_BLOCK, UB_SPLIT, UPDATE, QUANT, RELU, CHANNEL_SPLIT, NZ2ND,
                        NZ2DN, CLIP_RELU);
    }

    // Full ND tile to GM. ld is the destination row stride in elements (>= TILE_N).
    template <Grad G, class Acc>
    __aicore__ inline void store(__cc__ Acc* c, __gm__ Acc* gm, uint32_t ld)
    {
        using namespace cube_config;
        constexpr uint16_t M = G == DX ? DX_M : DW_M;
        asc_copy_l0c2gm(gm, c, TILE_N, M, ld, M, GM_CACHE, UPDATE, QUANT, RELU, CHANNEL_SPLIT, NZ2ND, NZ2DN, CLIP_RELU);
    }

public:
    __aicore__ inline void init()
    {
        slot = 0;
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    template <Grad G, class A, class B, class Acc>
    __aicore__ inline void matmul(__cbuf__ A* a, __cbuf__ B* b, __ubuf__ Acc* ub, bool first, bool last,
                                  unsigned dxSlot = 0)
    {
        auto c = reduce<G, Acc>(a, b, first, last, dxSlot);
        if (last) store<G>(c, ub);
    }

    template <Grad G, class A, class B, class Acc>
    __aicore__ inline void matmul(__cbuf__ A* a, __cbuf__ B* b, __gm__ Acc* gm, uint32_t ld, bool first, bool last,
                                  unsigned dxSlot = 0)
    {
        auto c = reduce<G, Acc>(a, b, first, last, dxSlot);
        if (last) store<G>(c, gm, ld);
    }

    template <Grad G, class A, class B>
    __aicore__ inline void matmulMx(__cbuf__ A* a, __cbuf__ B* b, MxScale scales, __ubuf__ float* ub, bool first,
                                    bool last, unsigned dxSlot = 0)
    {
        auto c = reduce<G, float, true>(a, b, first, last, dxSlot, scales);
        if (last) store<G>(c, ub);
    }

    template <Grad G, class A, class B>
    __aicore__ inline void matmulMx(__cbuf__ A* a, __cbuf__ B* b, MxScale scales, __gm__ float* gm, uint32_t ld,
                                    bool first, bool last, unsigned dxSlot = 0)
    {
        auto c = reduce<G, float, true>(a, b, first, last, dxSlot, scales);
        if (last) store<G>(c, gm, ld);
    }

    // Only releases the M -> MTE1 events. Synchronize FIX with the consumer separately.
    __aicore__ inline void drain()
    {
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
};
}  // namespace megamoegrad
