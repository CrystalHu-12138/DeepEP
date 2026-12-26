#pragma once

#include <cstdint>
#include <c_api/asc_simd.h>

namespace deep_ep::mega_moe_grad::layout {

constexpr uint32_t BLOCK_M = 512;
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

    __aicore__ uint64_t local_base() const { return peers[config.rank_idx]; }
};
static_assert(sizeof(KernelArgs) == 720 && sizeof(SourceRow) == 16);

__aicore__ constexpr uint64_t aligned(uint64_t n, uint32_t alignment = kBufferAlignmentBytes) {
    return (n + alignment - 1) & ~(uint64_t(alignment) - 1);
}

__aicore__ constexpr uint64_t mx_bytes(uint64_t num_elements) {
    return num_elements + num_elements / 32;
}

template <typename T>
__aicore__ inline __gm__ T* get_ptr(uint64_t addr) {
    return reinterpret_cast<__gm__ T*>(addr);
}

// All peer windows share byte offsets. The entry stride stays in bytes
// even for records containing both element data and scale factors.
template <typename T>
struct Buffer {
    uint64_t offset, stride_bytes;

    __aicore__ constexpr Buffer(uint64_t& next_offset, uint64_t count, uint64_t stride = sizeof(T),
                                uint32_t alignment = kBufferAlignmentBytes)
        : offset(aligned(next_offset, alignment)), stride_bytes(stride) {
        next_offset = offset + count * stride;
    }

    __aicore__ uint64_t address(uint64_t base, uint64_t idx = 0) const { return base + offset + idx * stride_bytes; }

    __aicore__ __gm__ T* get_ptr(uint64_t base, uint64_t idx = 0) const { return layout::get_ptr<T>(address(base, idx)); }

    __aicore__ T load(uint64_t base, uint64_t idx = 0) const { return asc_load_dev(get_ptr(base, idx)); }

    __aicore__ void store(uint64_t base, T value, uint64_t idx = 0) const { asc_store_dev(get_ptr(base, idx), value); }
};

struct ExpertWeights {
    uint64_t w2, sf1, sf2, stride_bytes;

    __aicore__ constexpr explicit ExpertWeights(uint64_t elements)
        : w2(aligned(2 * elements)), sf1(w2 + aligned(elements)), sf2(sf1 + aligned(elements / 16)),
          stride_bytes(sf2 + aligned(elements / 32)) {}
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
    Buffer<uint32_t> tiled{next_offset, 1, 4, 32};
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

    __aicore__ constexpr explicit Workspace(const Config& config) : config(config) {}
};

// These views are also exposed by the Python SymBuffer.
static_assert(Workspace(Config{}).generations.offset == 0);
static_assert(Workspace(Config{}).status.offset == 512);
static_assert(Workspace(Config{}).tiled.offset == 672);
static_assert(Workspace(Config{}).weights.offset == 1024);

// The local arena is reused across routed and shared blocks. W2, W1^T
// and W1 use the same packed bank at disjoint points of the dependency graph.
struct LocalWorkspace {
    uint64_t pairs, weight, d, ds, xh, xs, us, zh, zs, gate, du, u, z, dx, dp;
    uint64_t shared_dx, partial, replica, probs;

    __aicore__ LocalWorkspace(uint64_t base, const Workspace& workspace) {
        const auto& config = workspace.config;
        const uint64_t width = config.intermediate_hidden > config.shared_intermediate_hidden ? config.intermediate_hidden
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
        partial =
            shared_dx + (config.shared_intermediate_hidden ? aligned(config.num_tokens, 64) * config.hidden * sizeof(float) : 0);
        replica = partial + 3 * w * sizeof(float);
        probs = replica + (config.num_ranks > 1 ? workspace.dw.stride_bytes : 0);
        // The lane bitmap overlays the arena only during metadata binding.
        const uint64_t mask_end = base + sizeof(uint32_t) * config.num_max_tokens_per_rank * config.num_ranks;
        if (probs < mask_end)
            probs = mask_end;
    }
};

} // namespace deep_ep::mega_moe_grad::layout

namespace deep_ep::mega_moe_grad {
using layout::get_ptr;
using layout::KernelArgs;
using layout::LocalWorkspace;
using layout::Workspace;
} // namespace deep_ep::mega_moe_grad
