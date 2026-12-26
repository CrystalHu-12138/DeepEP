#pragma once

#include <cstdint>
#include <c_api/asc_simd.h>

namespace deep_ep::mega_moe_grad::layout {

constexpr uint32_t BLOCK_M = 256;
constexpr uint32_t kNumMaxRanks = 64;
constexpr uint32_t kBufferAlignmentBytes = 512;
constexpr uint32_t kReturnLineBytes = 32;
constexpr uint32_t kNumPairStages = 2;
constexpr uint32_t kInvalidRoute = 1, kInvalidReplica = 2, kNoReturnSlot = 4, kDuplicateRoute = 8, kPeerTimeout = 16;

struct Config {
    uint32_t hidden, intermediate_hidden, num_local_experts, num_max_tokens_per_rank, num_topk;
    uint32_t num_return_slots, rank_idx, num_ranks, num_aic;
    uint32_t num_tokens, num_rows, shared_intermediate_hidden, accumulate_weight_grad;
    float activation_clamp;
};

// Forward row order is immutable for the lifetime of the microbatch.
struct SourceRow {
    uint32_t slot, src_rank_idx, token_idx, topk_idx;
};

struct KernelArgs {
    uint64_t x, dy, dx, dp, dw1, dw2, rows, row_prob, prob, plan, gate, shared_gate;
    uint64_t shared_w1, shared_w2, shared_sf1, shared_sf2, shared_dw1, shared_dw2, scratch;
    uint64_t peers[kNumMaxRanks];
    Config config;

    __aicore__ uint64_t local_base() const
    {
        return peers[config.rank_idx];
    }
};
static_assert(sizeof(KernelArgs) == 720 && sizeof(SourceRow) == 16);

__host__ __aicore__ constexpr uint64_t aligned(uint64_t n, uint32_t alignment = kBufferAlignmentBytes)
{
    return (n + alignment - 1) & ~(uint64_t(alignment) - 1);
}

__host__ __aicore__ constexpr uint64_t mx_bytes(uint64_t num_elements)
{
    return num_elements + num_elements / 32;
}

template <typename T>
__aicore__ inline __gm__ T* get_ptr(uint64_t addr)
{
    return reinterpret_cast<__gm__ T*>(addr);
}

// All peer windows share byte offsets. The entry stride stays in bytes
// even for records containing both element data and scale factors.
template <typename T>
struct Buffer {
    uint64_t offset, stride_bytes;

    __host__ __aicore__ constexpr Buffer(uint64_t& next_offset, uint64_t count, uint64_t stride = sizeof(T),
                                         uint32_t alignment = kBufferAlignmentBytes)
        : offset(aligned(next_offset, alignment)), stride_bytes(stride)
    {
        next_offset = offset + count * stride;
    }

    __aicore__ uint64_t address(uint64_t base, uint64_t idx = 0) const
    {
        return base + offset + idx * stride_bytes;
    }

    __aicore__ __gm__ T* get_ptr(uint64_t base, uint64_t idx = 0) const
    {
        return layout::get_ptr<T>(address(base, idx));
    }

    __aicore__ T load(uint64_t base, uint64_t idx = 0) const
    {
        return asc_load_dev(get_ptr(base, idx));
    }

    __aicore__ void store(uint64_t base, T value, uint64_t idx = 0) const
    {
        asc_store_dev(get_ptr(base, idx), value);
    }
};

struct ExpertWeights {
    uint64_t w2, sf1, sf2, stride_bytes;

    __host__ __aicore__ constexpr explicit ExpertWeights(uint64_t elements)
        : w2(aligned(2 * elements)),
          sf1(w2 + aligned(elements)),
          sf2(sf1 + aligned(elements / 16)),
          stride_bytes(sf2 + aligned(elements / 32))
    {
    }
};

struct Workspace {
    Config config;
    uint64_t next_offset = 0;

    // Fixed ABI: peer generations at 0, status at 512, weight slots at 1024.
    Buffer<uint64_t> generations{next_offset, kNumMaxRanks};
    Buffer<uint32_t> status{next_offset, 1};
    Buffer<uint32_t> error{next_offset, 1, 4, 32};
    Buffer<uint32_t> num_contributors{next_offset, 1, 4, 32};
    Buffer<uint32_t> num_tokens{next_offset, 1, 4, 32};
    Buffer<uint32_t> eligible{next_offset, 1, 4, 32};
    Buffer<uint32_t> pipelined{next_offset, 1, 4, 32};
    Buffer<uint32_t> weight_ready{next_offset, 16, 4, 32};
    Buffer<uint32_t> peer_tokens{next_offset, kNumMaxRanks, 4, 256};
    uint64_t weight_elements = uint64_t(config.hidden) * config.intermediate_hidden;
    ExpertWeights expert{weight_elements};
    Buffer<uint8_t> weights{next_offset, 2 * config.num_local_experts, expert.stride_bytes};

    // A12, A7, A5 and A68. Every return slot has a single writer.
    uint64_t num_routes = uint64_t(config.num_max_tokens_per_rank) * config.num_topk;
    Buffer<uint8_t> pair{next_offset, config.num_max_tokens_per_rank, aligned(2 * mx_bytes(config.hidden), 32)};
    Buffer<float> dx{next_offset, num_routes, config.hidden * sizeof(float)};
    Buffer<float> dp{next_offset, num_routes, kReturnLineBytes};
    Buffer<float> dw{next_offset, config.num_return_slots, 3 * weight_elements * sizeof(float)};

    Buffer<uint32_t> expert_start{next_offset, 2 * config.num_local_experts + 1};
    Buffer<uint32_t> replica_request{next_offset, config.num_local_experts};
    Buffer<uint32_t> return_slot{next_offset, config.num_local_experts};
    Buffer<uint32_t> home_expert{next_offset, config.num_return_slots};

    __host__ __aicore__ constexpr explicit Workspace(const Config& config) : config(config) {}
};

// These views are also exposed by the Python SymBuffer.
static_assert(Workspace(Config{}).generations.offset == 0);
static_assert(Workspace(Config{}).status.offset == 512);
static_assert(Workspace(Config{}).pipelined.offset == 672);
static_assert(Workspace(Config{}).weights.offset == 1024);

// The local arena is reused across routed and shared blocks. W2, W1^T
// and W1 use the same packed bank at disjoint points of the dependency graph.
struct LocalWorkspace {
    uint64_t pairs, weight, d, ds, xh, xs, us, zh, zs, gate, du, u, z, dx, dp;
    uint64_t shared_dx, partial, replica, probs;

    __host__ __aicore__ LocalWorkspace(uint64_t base, const Workspace& workspace)
    {
        const auto& config = workspace.config;
        const uint64_t width = config.intermediate_hidden > config.shared_intermediate_hidden
                                   ? config.intermediate_hidden
                                   : config.shared_intermediate_hidden;
        const uint64_t x = BLOCK_M * uint64_t(config.hidden), y = BLOCK_M * width, w = config.hidden * width;
        pairs = base;
        weight = pairs + kNumPairStages * BLOCK_M * workspace.pair.stride_bytes;
        d = weight + mx_bytes(2 * w);
        ds = d + mx_bytes(x);
        xh = ds + mx_bytes(x);
        xs = xh + mx_bytes(x);
        us = xs + mx_bytes(x);
        zh = us + mx_bytes(y);
        zs = zh + mx_bytes(2 * y);
        gate = zs + mx_bytes(2 * y);
        du = gate + 2 * y * sizeof(float);
        u = du + y * sizeof(float);
        z = u + y * sizeof(float);
        dx = z + 2 * y * sizeof(float);
        dp = dx + x * sizeof(float);
        shared_dx = dp + BLOCK_M * kReturnLineBytes;
        partial = shared_dx + (config.shared_intermediate_hidden
                                   ? aligned(config.num_tokens, BLOCK_M) * config.hidden * sizeof(float)
                                   : 0);
        replica = partial + 3 * w * sizeof(float);
        probs = replica + (config.num_ranks > 1 ? workspace.dw.stride_bytes : 0);
        // The lane bitmap overlays the arena only during metadata binding.
        const uint64_t mask_end = base + sizeof(uint32_t) * config.num_max_tokens_per_rank * config.num_ranks;
        if (probs < mask_end) probs = mask_end;
    }
};

}  // namespace deep_ep::mega_moe_grad::layout

namespace deep_ep::mega_moe_grad {
using layout::get_ptr;
using layout::KernelArgs;
using layout::LocalWorkspace;
using layout::Workspace;
}  // namespace deep_ep::mega_moe_grad

namespace deep_ep::mega_moe_grad::pipeline {

// The balanced grid uses 32 groups. EP size and active workers are independent.
constexpr uint32_t H = 3584, I = 1792, B = layout::BLOCK_M, L = 8;
constexpr uint32_t kGridGroups = 32, kMaxGroups = 64;
constexpr uint32_t J = I / B, Q = H / B, M2 = I / 128, M1 = H / 128;
constexpr uint32_t kShared = 2 * L, kMaxBlocks = 32, kPackShards = 8;
constexpr uint32_t kWeightTiles = M2 * Q + M1 * 2 * J;
constexpr uint32_t kBalancedBlocks = 8, kSharedBlocks = 16;
__host__ __aicore__ constexpr uint32_t tiles(uint32_t blocks)
{
    return kWeightTiles + blocks * (J + Q);
}
__host__ __aicore__ constexpr uint32_t steps(uint32_t blocks)
{
    return blocks * (kWeightTiles + J * (H / 128) + Q * (2 * I / 128));
}
static_assert(16 * tiles(8) + tiles(16) == 13020 && 16 * steps(8) + steps(16) == 169344);
static_assert(H == 2 * I && Q == 14 && J == 7 && M1 <= 32);
static_assert(kBalancedBlocks == 8 && kMaxBlocks == kGridGroups);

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
    uint32_t target[layout::kNumMaxRanks * L];
    uint32_t weights[layout::kNumMaxRanks * L][2];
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
    float temp[kMaxGroups][2][B * B];
    Gradients replica[L];
};
static_assert(sizeof(Panel) % 512 == 0 && sizeof(Arena) % 512 == 0);
static_assert(sizeof(Gradients) == 3 * H * I * sizeof(float));
static_assert(sizeof(Panel::pair[0]) == layout::aligned(2 * layout::mx_bytes(H), 32));

// Capacity only, also usable by the host allocator. Route positions
// and the actual set of active experts are determined in the kernel.
__host__ __aicore__ constexpr uint32_t blocks_for(uint32_t rows)
{
    return (rows + B - 1) / B;
}

constexpr uint64_t capacity(const layout::Config& c)
{
    const uint64_t panels = uint64_t(c.num_rows) / B + 2 * L + blocks_for(c.num_tokens);
    return sizeof(Arena) + (c.accumulate_weight_grad ? (L + 1) * sizeof(Gradients) : 0) + panels * sizeof(Panel);
}

__host__ __aicore__ inline bool eligible(const KernelArgs& a)
{
    const auto& c = a.config;
    if (!c.num_tokens || !c.num_rows) return false;
    return c.num_aic >= kMaxBlocks && c.num_aic <= kMaxGroups && c.num_tokens <= kMaxBlocks * B &&
           c.num_local_experts == L && c.hidden == H && c.intermediate_hidden == I &&
           c.shared_intermediate_hidden == I && a.plan && a.row_prob && a.gate && a.shared_gate && a.shared_dw1 &&
           a.shared_dw2;
}

template <typename T>
__aicore__ inline uint64_t addr(__gm__ T* p)
{
    return reinterpret_cast<uint64_t>(p);
}

struct Expert {
    uint32_t slot, first, rows, blocks, workers;
    bool shared, replica;
    __gm__ Slot* state;
    __gm__ Panel* panels;
    __gm__ PackedWeights* packed;
    __gm__ uint16_t* gate;
    __gm__ float* prob;
    __gm__ float* dw1;
    __gm__ float* dw2;

    __aicore__ Expert(const KernelArgs& a, const Workspace& w, uint32_t s)
        : slot(s), workers(a.config.num_aic), shared(s == kShared), replica(s >= L && s < kShared)
    {
        auto arena = get_ptr<Arena>(a.scratch);
        auto partial = reinterpret_cast<__gm__ Gradients*>(arena + 1);
        auto data = reinterpret_cast<__gm__ Panel*>(partial + (a.config.accumulate_weight_grad ? L + 1 : 0));
        first = shared ? 0 : w.expert_start.load(a.local_base(), s);
        rows = shared ? a.config.num_tokens : w.expert_start.load(a.local_base(), s + 1) - first;
        blocks = blocks_for(rows);
        // One extra panel per physical slot absorbs the unaligned tail.
        panels = data + (shared ? 0 : blocks_for(a.config.num_tokens) + first / B + s);
        state = &arena->queues.slot[s];
        // H_i cannot publish its first A12 block until all communication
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

    __aicore__ uint32_t count(uint32_t b) const
    {
        return rows - b * B < B ? rows - b * B : B;
    }
};

}  // namespace deep_ep::mega_moe_grad::pipeline
