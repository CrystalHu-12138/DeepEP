#pragma once

#include <ascend/sync.hpp>

namespace deep_ep::mega_moe_grad {
constexpr uint16_t DX_M = 64;
constexpr uint16_t DW_M = 128;
constexpr uint16_t TILE_N = 256;
constexpr uint16_t TILE_K = 128;
constexpr uint32_t kL0StageBytes = 32 * 1024;
static_assert((2 * DX_M + DW_M) * TILE_N * 4 <= 256 * 1024, "L0C overflow");

enum Grad { DX, DW, DX256, DW256 };
template <Grad G>
constexpr uint16_t kTileM = G == DW ? DW_M : (G == DX ? DX_M : 256);
static_assert(kTileM<DX256> * TILE_N * sizeof(float) == 256 * 1024);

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
__aicore__ inline void refresh_mmad() {
    asc_set_mmad_direction_n();
}

__aicore__ inline void refresh_fixpipe() {
    // One NZ matrix. Inter-matrix strides are unused; GM row stride is per store.
    asc_set_l0c_copy_nz_para(1, 0, 0);
}

// Per-instruction fields, independent of the persistent register state.
constexpr auto kKeep = asc_unit_flag_mode::ENABLE_KEEP;
constexpr auto kUpdate = asc_unit_flag_mode::ENABLE_UPDATE;
constexpr bool kDisableGemv = true;
constexpr bool kUseBias = false;

constexpr int8_t kUbSubBlock = 0; // Ignored in dual-destination mode.
constexpr auto kUbSplit = asc_dual_dst_mode::DUAL_DST_SPLIT_M;
constexpr auto kGmCache = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
constexpr auto kQuant = asc_quant_mode::NoQuant;
constexpr auto kRelu = asc_relu_pre_mode::NONE;
constexpr bool kChannelSplit = false;
constexpr bool NZ2ND = true;
constexpr bool NZ2DN = false;
constexpr bool kClipRelu = false;
} // namespace cube_config

// One instance per AIC. Owns L0A/B, L0C and M <-> MTE1 events 0/1.
// Pair init() and drain() once per stream of tiles. Configure the AIC separately.
// Input: packed NZ L1 tiles, zero-padded by the caller. W is stored [H,D].
// DX: dY[M,K] @ W[N,K]^T. DW: X[K,M]^T @ dY[K,N].
// Output: raw INT32 (INT8) or FP32 (floating point) accumulators.
// The caller owns L1 readiness, destination lifetime and FIX completion.
struct Cube {
private:
    uint32_t slot;

    // Keep dx_slot (0/1) fixed from first to last. DW owns a separate resident tile.
    template <Grad G, typename Acc, bool MX = false, typename A, typename B>
    __aicore__ inline __cc__ Acc* reduce(__cbuf__ A* a, __cbuf__ B* b, bool first, bool last, uint32_t dx_slot,
                                         MxScale scales = {}) {
        using namespace cube_config;
        constexpr uint16_t M = kTileM<G>;
        constexpr uint16_t N = TILE_N;
        constexpr uint16_t K = TILE_K;
        constexpr uint16_t C0 = 32 / sizeof(A);
        constexpr uint16_t K0 = K / sizeof(A); // 8-bit: 128, BF16/FP16: 64
        static_assert(sizeof(A) == sizeof(B) && sizeof(A) <= 2 && sizeof(Acc) == 4, "Invalid types");
        static_assert(M % 32 == 0 && N % 32 == 0 && K0 % 32 == 0, "Unaligned NZ tile");
        static_assert(M * K0 * sizeof(A) <= kL0StageBytes && N * K0 * sizeof(B) <= kL0StageBytes, "L0 overflow");
        // A full 256-row Dgrad owns L0C until its GM FIX completes.
#if MEGAMOEGRAD_FIX_PAIR
        const uint32_t bank = M == 256 ? 0 : (G == DX ? dx_slot : 2u * dx_slot);
#else
        const uint32_t bank = M == 256 ? 0 : (G == DX ? dx_slot : 2u);
#endif
        auto c = reinterpret_cast<__cc__ Acc*>(bank * DX_M * N * sizeof(Acc));

        for (uint16_t k = 0; k < K; k += K0) {
            auto la = reinterpret_cast<__ca__ A*>(slot * kL0StageBytes);
            auto lb = reinterpret_cast<__cb__ B*>(slot * kL0StageBytes);
            kL0Empty.wait(slot);
            if constexpr (G != DW && G != DW256) {
                asc_copy_l12l0a(la, a + k * M, 0, 0, M / 16, K0 / C0, M / 16, M / 16);
                asc_copy_l12l0b(lb, b + k * N, 0, 0, N / 16, K0 / C0, N / 16, N / 16);
            } else {
                asc_copy_l12l0a_transpose(la, a, k / 16, 0, K0 / 16, M / C0, K / 16, M / 16);
                asc_copy_l12l0b_transpose(lb, b, k / 16, 0, K0 / 16, N / C0, K / 16, N / 16);
            }
            if constexpr (MX) {
                static_assert(sizeof(A) == 1 && K0 == K && K % 64 == 0, "Expected a full MXFP8 K tile");
                // MMAD_MX addresses each scale buffer at the data bank byte offset / 16.
                const uint64_t mx = slot * (kL0StageBytes / 16);
                constexpr uint16_t pairs = K / 64;
                asc_copy_l12l0a_mx(mx, scales.a, 0, 0, M / 16, pairs, pairs, pairs);
                asc_copy_l12l0b_mx(mx, scales.b, 0, 0, N / 16, pairs, pairs, pairs);
            }
            kL0Full.notify(slot);
            kL0Full.wait(slot);
            const auto flag = last && k + K0 == K ? kUpdate : kKeep;
            if constexpr (MX) {
                asc_mmad_mx(c, la, lb, M, K0, N, flag, kDisableGemv, kUseBias, first);
            } else {
                asc_mmad(c, la, lb, M, K0, N, flag, kDisableGemv, kUseBias, first && k == 0);
            }
            kL0Empty.notify(slot);
            slot ^= 1;
        }
        return c;
    }

    // UnitFlag pairs the last MMAD and full-tile FIX. Each AIV receives ND [M/2,N].
    template <Grad G, typename Acc>
    __aicore__ inline void store(__cc__ Acc* c, __ubuf__ Acc* ub) {
        using namespace cube_config;
        constexpr uint16_t M = kTileM<G>;
        static_assert(G != DX256, "Full Dgrad tiles use GM FIX");
        asc_copy_l0c2ub(ub, c, TILE_N, M, TILE_N, M, kUbSubBlock, kUbSplit, kUpdate, kQuant, kRelu, kChannelSplit, NZ2ND, NZ2DN,
                        kClipRelu);
    }

    // Full ND tile to GM. ld is the destination row stride in elements (>= TILE_N).
    template <Grad G, typename Acc>
    __aicore__ inline void store(__cc__ Acc* c, __gm__ Acc* gm, uint32_t ld) {
        using namespace cube_config;
        constexpr uint16_t M = kTileM<G>;
        asc_copy_l0c2gm(gm, c, TILE_N, M, ld, M, kGmCache, kUpdate, kQuant, kRelu, kChannelSplit, NZ2ND, NZ2DN, kClipRelu);
    }

public:
    __aicore__ inline void init() {
        slot = 0;
        kL0Empty.notify(0);
        kL0Empty.notify(1);
    }

    template <Grad G, typename A, typename B, typename Acc>
    __aicore__ inline void matmul(__cbuf__ A* a, __cbuf__ B* b, __ubuf__ Acc* ub, bool first, bool last, uint32_t dx_slot = 0) {
        auto c = reduce<G, Acc>(a, b, first, last, dx_slot);
        if (last)
            store<G>(c, ub);
    }

    template <Grad G, typename A, typename B, typename Acc>
    __aicore__ inline void matmul(__cbuf__ A* a, __cbuf__ B* b, __gm__ Acc* gm, uint32_t ld, bool first, bool last,
                                  uint32_t dx_slot = 0) {
        auto c = reduce<G, Acc>(a, b, first, last, dx_slot);
        if (last)
            store<G>(c, gm, ld);
    }

    template <Grad G, typename A, typename B>
    __aicore__ inline void matmul_mx(__cbuf__ A* a, __cbuf__ B* b, MxScale scales, __ubuf__ float* ub, bool first, bool last,
                                     uint32_t dx_slot = 0) {
        auto c = reduce<G, float, true>(a, b, first, last, dx_slot, scales);
        if (last)
            store<G>(c, ub);
    }

    template <Grad G, typename A, typename B>
    __aicore__ inline void matmul_mx(__cbuf__ A* a, __cbuf__ B* b, MxScale scales, __gm__ float* gm, uint32_t ld, bool first,
                                     bool last, uint32_t dx_slot = 0) {
        auto c = reduce<G, float, true>(a, b, first, last, dx_slot, scales);
        if (last)
            store<G>(c, gm, ld);
    }

    // Only releases the M -> MTE1 events. Synchronize FIX with the consumer separately.
    __aicore__ inline void drain() {
        kL0Empty.wait(0);
        kL0Empty.wait(1);
    }
};
} // namespace deep_ep::mega_moe_grad
