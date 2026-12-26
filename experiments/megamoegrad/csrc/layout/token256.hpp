#pragma once

#include <layout/mega_moe_grad.hpp>

namespace deep_ep::mega_moe_grad::token256 {

constexpr uint32_t H = 3584, I = 1792, T = 4096, B = 256, P = 32, L = 8;
constexpr uint32_t J = I / B, Q = H / B, M2 = I / 128, M1 = H / 128;
constexpr uint32_t kShared = 2 * L, kMaxBlocks = 32, kPackShards = 8;
constexpr uint32_t kWeightTiles = M2 * Q + M1 * 2 * J;
constexpr uint32_t kBalancedBlocks = T * 8 / (2 * L * B);
__aicore__ constexpr uint32_t tiles(uint32_t blocks) { return kWeightTiles + blocks * (J + Q); }
__aicore__ constexpr uint32_t steps(uint32_t blocks) { return blocks * (kWeightTiles + J * (H / 128) + Q * (2 * I / 128)); }
static_assert(16 * tiles(8) + tiles(16) == 13020 && 16 * steps(8) + steps(16) == 169344);
static_assert(H == 2 * I && Q == 14 && J == 7 && M1 <= 32);
static_assert(kBalancedBlocks == 8 && P == 32 && kMaxBlocks == P);

enum Part : uint32_t { kDw2, kDp, kDx, kDw1 };

// Cube completion words have one writer each. AIV masks are only
// synchronization metadata. They never contain numerical values.
struct Columns {
    uint32_t done[Q];
};
struct Block {
    uint32_t arrived, packed, us, z, du[J];
    Columns dx;
};
struct Slot {
    Block block[kMaxBlocks];
    uint32_t pairs, input, us, packed2, packed1, filled[J], dp, dx;
    Columns dw2[M2], dw1[M1];
};
struct Queues {
    Slot slot[2 * L + 1];
    uint32_t target[P * L];
    uint32_t weights[P * L][2];
};

// Each DW operand is block-major. Within a block every output stripe
// stores two consecutive physical K=128 tiles, including their MX scales.
struct Panel {
    // A7 follows all pair readers. C5 follows all F5 readers of dU.
    union {
        uint8_t pair[B][2 * layout::mx_bytes(H)];
        uint16_t wire[B][H];
    };
    uint8_t d[layout::mx_bytes(B * H)], ds[layout::mx_bytes(B * H)], xs[layout::mx_bytes(B * H)];
    uint8_t us[J][layout::mx_bytes(B * B)], zh[2 * J][layout::mx_bytes(B * B)], zs[2 * J][layout::mx_bytes(B * B)];
    union {
        float du[B][I];
        float dx[B][H];
    };
    float partial[J][B], dp[B];
};
struct PackedWeights {
    uint8_t w2[layout::mx_bytes(H * I)], w1[layout::mx_bytes(2 * H * I)];
};
struct Gradients {
    float dw1[H][2 * I], dw2[I][H];
};
struct Arena {
    Queues queues;
    alignas(512) PackedWeights weights[L + 1];
    float temp[P][2][B * B];
    Gradients replica[L];
};
static_assert(sizeof(Panel) % 512 == 0 && sizeof(Arena) % 512 == 0);
static_assert(sizeof(Gradients) == 3 * H * I * sizeof(float));
static_assert(sizeof(Panel::pair[0]) == layout::aligned(2 * layout::mx_bytes(H), 32));

// Capacity only, also usable by the host allocator. Route positions
// and the actual set of active experts are determined in the kernel.
constexpr uint64_t capacity(uint32_t rows, bool accumulate) {
    return sizeof(Arena) + (accumulate ? (L + 1) * sizeof(Gradients) : 0) + (uint64_t(rows) / B + 2 * L + T / B) * sizeof(Panel);
}

__host__ __aicore__ inline bool eligible(const KernelArgs& a) {
    const auto& c = a.config;
    return c.num_aic == P && c.num_ranks == P && c.num_tokens == T && c.num_topk == 8 && c.num_local_experts == L &&
           c.hidden == H && c.intermediate_hidden == I && c.shared_intermediate_hidden == I && a.plan && a.gate && a.shared_gate &&
           a.shared_dw1 && a.shared_dw2;
}

template <typename T>
__aicore__ inline uint64_t addr(__gm__ T* p) {
    return reinterpret_cast<uint64_t>(p);
}

struct Expert {
    uint32_t slot, first, rows, blocks;
    bool shared, replica;
    __gm__ Slot* state;
    __gm__ Panel* panels;
    __gm__ PackedWeights* packed;
    __gm__ uint16_t* gate;
    __gm__ float* prob;
    __gm__ float* dw1;
    __gm__ float* dw2;

    __aicore__ Expert(const KernelArgs& a, const Workspace& w, uint32_t s)
        : slot(s), shared(s == kShared), replica(s >= L && s < kShared) {
        auto arena = get_ptr<Arena>(a.scratch);
        auto partial = reinterpret_cast<__gm__ Gradients*>(arena + 1);
        auto data = reinterpret_cast<__gm__ Panel*>(partial + (a.config.accumulate_weight_grad ? L + 1 : 0));
        first = shared ? 0 : w.expert_start.load(a.local_base(), s);
        rows = shared ? T : w.expert_start.load(a.local_base(), s + 1) - first;
        blocks = (rows + B - 1) / B;
        // One extra panel per physical slot absorbs the unaligned tail.
        panels = data + (shared ? 0 : T / B + first / B + s);
        state = &arena->queues.slot[s];
        // H_i cannot publish its first A12 block until all P communication
        // workers have retired R_i, including both sets of dW strips.
        packed = &arena->weights[shared ? L : s % L];
        gate = get_ptr<uint16_t>(shared ? a.shared_gate : a.gate) + first * 2ull * I;
        prob = shared ? nullptr : get_ptr<float>(a.row_prob) + first;
        if (replica || a.config.accumulate_weight_grad) {
            auto out = replica ? &arena->replica[s - L] : &partial[shared ? L : s];
            dw1 = &out->dw1[0][0];
            dw2 = &out->dw2[0][0];
        } else {
            dw1 = get_ptr<float>(shared ? a.shared_dw1 : a.dw1 + s * 2ull * H * I * 4);
            dw2 = get_ptr<float>(shared ? a.shared_dw2 : a.dw2 + s * 1ull * H * I * 4);
        }
    }

    __aicore__ uint32_t count(uint32_t b) const { return rows - b * B < B ? rows - b * B : B; }
};

} // namespace deep_ep::mega_moe_grad::token256
