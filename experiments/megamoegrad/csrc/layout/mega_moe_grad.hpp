#pragma once

#ifndef MEGAMOEGRAD_QPS
#define MEGAMOEGRAD_QPS 32
#endif

#include <cstdint>
#include <c_api/asc_simd.h>

#ifndef MEGAMOEGRAD_DX_STRIDE
#define MEGAMOEGRAD_DX_STRIDE 1
#endif

namespace deep_ep::mega_moe_grad::layout {

constexpr uint32_t BLOCK_M = 256;
constexpr uint32_t kNumMaxRanks = 64;
constexpr uint32_t kBufferAlignmentBytes = 512;
constexpr uint32_t kReturnLineBytes = 32;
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

#if MEGAMOEGRAD_ADMIT
// EP8, followed by one request word per local expert. No remote writer.
struct Admission {
    uint64_t epoch, released;
    uint32_t tokens, error, eligible, capacity;
    uint32_t limit[8], duplicate[8];
};
#endif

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

#if MEGAMOEGRAD_DATA_FLAG
// EP8 H3584/I1792. The last byte is the high byte of an aligned uint32.
struct Wire {
    static constexpr uint32_t n = 3584 * 1792, w2 = n + n / 32 + 512, weight = 3 * (w2 - 512) + 1024;
    // The 28-core grid uses four groups of seven for both matrices.
    // On 32 cores retain the original eight-way W2 and four-way W1 splits.
    static constexpr uint32_t workers = MEGAMOEGRAD_QPS, down = workers / 4, up = workers == 28 ? down : 4;
    static constexpr uint32_t boundary = 14 * down, shards = boundary + 28 * up;
    static constexpr uint32_t small = 128 * 3584 * 4 / down, large = 128 * 3584 * 4 / up;
    static constexpr uint32_t dw = 12 * n + shards * 512;
    static_assert((workers == 28 || workers == 32) && small * down == large * up);
    __host__ __aicore__ static constexpr uint32_t size(uint32_t k) { return k < boundary ? small : large; }
    __host__ __aicore__ static constexpr uint32_t offset(uint32_t k) {
        return k < boundary ? 8 * n + (k + 28 * up) * 512 + k * small : (k - boundary) * (large + 512);
    }
};
#endif
struct Workspace {
    Config config;
    uint64_t next_offset = 0;

    // Fixed ABI: peer generations at 0, status at 512, weight slots at 1024.
    Buffer<uint64_t> generations{next_offset, kNumMaxRanks};
    Buffer<uint32_t> status{next_offset, 1};
    Buffer<uint32_t> error{next_offset, 1, 4, 32};
    Buffer<uint32_t> num_contributors{next_offset, 1, 4, 32};
    Buffer<uint32_t> num_tokens{next_offset, 1, 32, 32};
    // Former padding before byte 672. Vote stays immutable after SyncPlan.
    Buffer<uint32_t> owner_vote{next_offset, 2, 4, 32};
    Buffer<uint32_t> pipelined{next_offset, 1, 4, 32};
    // EP8 return dependency masks in header padding. Header offsets stay fixed.
    Buffer<uint32_t> return_masks{next_offset, 3, 4, 32};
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
    Buffer<uint32_t> weight_ready{next_offset, 2 * config.num_local_experts, 4, 32};

#if MEGAMOEGRAD_URMA
    // Registered send buffers. No remote access to private Arena.
    Buffer<float> tx_dw{next_offset, config.num_local_experts, 12 * weight_elements};
    Buffer<uint8_t> tx_weight{next_offset, config.num_local_experts, 3 * mx_bytes(weight_elements)};
#if MEGAMOEGRAD_DATA_FLAG
    Buffer<uint8_t> wire_tx{next_offset, config.num_return_slots, Wire::weight};
    Buffer<uint8_t> wire_rx{next_offset, 2 * config.num_local_experts, Wire::weight};
#if MEGAMOEGRAD_DATA_FLAG >= 2
    Buffer<uint8_t> grad_tx{next_offset, config.num_local_experts, Wire::dw};
    Buffer<uint8_t> grad_rx{next_offset, 2 * config.num_return_slots, Wire::dw};
    Buffer<uint32_t> confirmed{next_offset, 2 * config.num_return_slots * Wire::shards, 4, 32};
#endif
#endif
    Buffer<uint8_t> tx_dx{next_offset, 2 * config.num_aic, 256ull * config.hidden * 2};
#if MEGAMOEGRAD_ADMIT
    Buffer<uint8_t> pair_alt{next_offset, config.num_max_tokens_per_rank, pair.stride_bytes};
    Buffer<Admission> seals{next_offset, 2, aligned(sizeof(Admission) + 4ull * config.num_local_experts, 32)};
    Buffer<Admission> gathered{next_offset, 8, seals.stride_bytes};
#endif
#endif

    __host__ __aicore__ constexpr explicit Workspace(const Config& config) : config(config) {}
};

// These views are also exposed by the Python SymBuffer.
static_assert(Workspace(Config{}).generations.offset == 0);
static_assert(Workspace(Config{}).status.offset == 512);
static_assert(Workspace(Config{}).pipelined.offset == 672);
static_assert(Workspace(Config{}).return_masks.offset == 704);
static_assert(Workspace(Config{}).peer_tokens.offset == 768);
static_assert(Workspace(Config{}).weights.offset == 1024);

}  // namespace deep_ep::mega_moe_grad::layout

namespace deep_ep::mega_moe_grad {
using layout::get_ptr;
using layout::KernelArgs;

}  // namespace deep_ep::mega_moe_grad

namespace deep_ep::mega_moe_grad::pipeline {

// Only the reference quota table depends on this model shape. One window
// covers up to eight replica/home pairs regardless of the actual expert count.
constexpr uint32_t kSlotsPerWindow = 8;
constexpr uint32_t H = 3584, I = 1792, B = layout::BLOCK_M, L = 8;
constexpr uint32_t kGridGroups = 32;
static_assert(kSlotsPerWindow * 2 + 1 <= 32);
constexpr uint32_t J = I / B, Q = H / B, M2 = I / 128, M1 = H / 128;
constexpr uint32_t kShared = 2 * L, kPackShards = 8;
constexpr uint32_t kDxShards = 4;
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

enum Part : uint32_t { kDw2, kDp, kDx, kDw1 };

using layout::aligned;
using layout::Buffer;
using layout::mx_bytes;

__host__ __aicore__ constexpr uint32_t blocks_for(uint32_t rows)
{
    return (rows + B - 1) / B;
}

// Every Cube completion word has exactly one writer. Vector completion counts
// cover all blocks, independently of the size of a worker's local pending mask.
struct Slot {
    uint32_t pairs, input, us, packed2, packed1, transposed, owner;
};
struct Block {
    uint32_t arrived, packed, us, z, dp, dx;
    uint32_t claimed[kPackShards];  // AIV0 and its idle AIV1 each try a shard at most once.
    // Each 16-core bank packs dX ownership and standalone dP reservations.
    uint32_t row_claim[2], row_sent[2];
#if MEGAMOEGRAD_PREP_DX && MEGAMOEGRAD_URMA_DX_BATCH
    uint32_t prepared;  // One bit per worker, cleared by ClearQueues before SyncPlan.
#endif
};

// All panels in a slot share the same physical stride. Each Wgrad stripe
// carries two adjacent K=128 slices. Pair and dU storage become free before A7 and C5.
struct Panel {
    uint64_t pair, d, ds, xs, us, zh, zs, du, partial, dp, xh, gate, end;

    __host__ __aicore__ Panel(uint64_t base, uint64_t h, uint64_t width, bool recompute)
    {
        const uint64_t x = B * h, y = B * width;
        pair = base;
        d = pair + B * aligned(2 * mx_bytes(h), 32);
        ds = d + mx_bytes(x);
        xs = ds + mx_bytes(x);
        us = xs + mx_bytes(x);
        zh = us + mx_bytes(y);
        zs = zh + mx_bytes(2 * y);
        du = zs + mx_bytes(2 * y);
        partial = du + (x > y ? x : y) * sizeof(float);
        dp = partial + width * sizeof(float);
        xh = dp + B * sizeof(float);
        gate = xh + (recompute ? mx_bytes(x) : 0);
        end = gate + (recompute ? 2 * y * sizeof(float) : 0);
    }
};

// Only capacities are needed on the host. Device-side expert_start determines
// the panel offsets and all routing decisions. Single admission scans the
// visited bitmap during queue clearing and retires it before temp is used.
struct Arena {
    uint64_t next = 0;
    uint64_t h, i, local, shared, width, slots, routed, panels, n;
    Buffer<Slot> slot{next, slots};
    Buffer<Block> block{next, panels};
    Buffer<uint32_t> columns{next, panels, (3 * width + h) / B * 4};
    Buffer<uint32_t> filled{next, slots, width / B * 4};
#if MEGAMOEGRAD_DATA_FLAG
    Buffer<uint32_t> qp_ready{next, 32, 4, 32};
    Buffer<uint32_t> reduced{next, layout::Wire::shards * 64};
    Buffer<uint32_t> dw_done{next, 2 * local, 3 * n / (128 * B) * 4};
#else
    Buffer<uint32_t> dw_done{next, local, 3 * n / (128 * B) * 4};
#endif
    Buffer<uint32_t> target, sent;
    uint64_t control_bytes = next;
    Buffer<float> temp;
    Buffer<uint8_t> packed, packed_shared;
    Buffer<float> replica, partial, partial_shared;
    Buffer<uint8_t> data, shared_data;
    Buffer<float> probs;

    __host__ __aicore__ Arena(const KernelArgs& a, const layout::Config& c)
        : h(c.hidden),
          i(c.intermediate_hidden),
          local(c.num_local_experts),
          shared(c.shared_intermediate_hidden),
          width(i > shared ? i : shared),
          slots(2 * local + 1),
          routed(uint64_t(c.num_rows) / B + (c.num_rows < 2 * local ? c.num_rows : 2 * local)),
          panels(routed + (shared ? blocks_for(c.num_tokens) : 0)),
          n(h * i),
          target(next, c.num_return_slots),
          sent(next, 2ull * c.num_return_slots),
          temp(next, c.num_aic, 2 * B * B * sizeof(float)),
#if MEGAMOEGRAD_DATA_FLAG
          packed(next, 2 * local, mx_bytes(n * (a.gate ? 3 : 5))),
#else
          packed(next, local, mx_bytes(n * (a.gate ? 3 : 5))),
#endif
          packed_shared(next, shared ? 1 : 0, mx_bytes(h * shared * (a.shared_gate ? 3 : 5))),
          replica(next, c.num_ranks > 1 ? local : 0, 3 * n * sizeof(float)),
          partial(next, c.accumulate_weight_grad ? local : 0, 3 * n * sizeof(float)),
          partial_shared(next, c.accumulate_weight_grad ? 1 : 0, 3 * h * shared * sizeof(float)),
          data(next, routed, Panel(0, h, i, !a.gate).end),
          shared_data(next, shared ? blocks_for(c.num_tokens) : 0, Panel(0, h, shared, !a.shared_gate).end),
          probs(next, a.row_prob ? 0 : c.num_rows)
    {
        const uint64_t visited = uint64_t(c.num_max_tokens_per_rank) * c.num_ranks * sizeof(uint32_t);
#if MEGAMOEGRAD_ADMIT
        // Keep the bitmap outside [0,control_bytes) for the limit readers.
        if (next < temp.offset + visited) next = aligned(temp.offset + visited);
#else
        if (probs.offset < visited) {
            probs.offset = aligned(visited);
            next = probs.offset + (a.row_prob ? 0 : uint64_t(c.num_rows) * sizeof(float));
        }
#endif
    }
};

}  // namespace deep_ep::mega_moe_grad::pipeline

namespace deep_ep::mega_moe_grad {
struct Workspace : layout::Workspace {
    pipeline::Arena arena;
#if MEGAMOEGRAD_EXPERT_PULL
    uint32_t pull_mask = 0;
    uint32_t vectors = 0;
    uint32_t send_begin = 0;
    uint32_t bank = 0;
#endif
    bool owner_pack = false;
    __aicore__ explicit Workspace(const KernelArgs& a) : layout::Workspace(a.config), arena(a, a.config) {}
};
}  // namespace deep_ep::mega_moe_grad

namespace deep_ep::mega_moe_grad::pipeline {

template <typename T>
__aicore__ inline uint64_t addr(__gm__ T* p)
{
    return reinterpret_cast<uint64_t>(p);
}

struct Expert {
#if MEGAMOEGRAD_EXPERT_PULL
    uint32_t vectors;
#endif
    uint32_t slot, local, first, rows, blocks, workers, h, width, j, q;
    bool shared, replica, recompute;
    uint64_t panels, stride, w2, w1, wt, flags, flag_stride;
    __gm__ Slot* state;
    __gm__ Block* block;
    __gm__ uint32_t *filled, *dw_done;
    __gm__ uint16_t* gate;
    __gm__ float *prob, *dw1, *dw2;

    __aicore__ Expert(const KernelArgs& a, const Workspace& w, uint32_t s)
        : slot(s),
          local(a.config.num_local_experts),
          workers(a.config.num_aic),
          h(a.config.hidden),
          shared(s == 2 * local),
          replica(s >= local && s < 2 * local)
    {
        const auto& r = w.arena;
#if MEGAMOEGRAD_EXPERT_PULL
        vectors = w.vectors;
#if MEGAMOEGRAD_OVERLAP
        if (shared) vectors = w.send_begin;
#endif
#endif
        const auto base = a.scratch;
        width = shared ? a.config.shared_intermediate_hidden : a.config.intermediate_hidden;
        j = width / B;
        q = h / B;
        first = shared ? 0 : w.expert_start.load(a.local_base(), s);
        rows = shared ? (width ? a.config.num_tokens : 0) : w.expert_start.load(a.local_base(), s + 1) - first;
        blocks = blocks_for(rows);
        // Each preceding nonempty slot consumes at most one extra tail panel.
        // Its count is bounded by both the preceding rows and the slot index.
        uint32_t offset = shared ? 0 : first / B + (s < first ? s : first);
        panels = shared ? r.shared_data.address(base) : r.data.address(base, offset);
        stride = shared ? r.shared_data.stride_bytes : r.data.stride_bytes;
        if (!shared && r.shared) offset += blocks_for(a.config.num_tokens);
        state = r.slot.get_ptr(base, s);
        block = r.block.get_ptr(base, offset);
        flags = r.columns.address(base, offset);
        flag_stride = r.columns.stride_bytes;
        filled = r.filled.get_ptr(base, s);
#if MEGAMOEGRAD_DATA_FLAG
        dw_done = shared ? nullptr : r.dw_done.get_ptr(base, s);
        w2 = shared ? r.packed_shared.address(base) : r.packed.address(base, s);
#else
        dw_done = replica ? r.dw_done.get_ptr(base, s - local) : nullptr;
        w2 = shared ? r.packed_shared.address(base) : r.packed.address(base, s % local);
#endif
        uint64_t n = uint64_t(h) * width;
        // Only the internal A34 replica slots change format. Original input
        // views stay ND. The packed home survives until SyncRetire.
        if (replica && w.owner_pack) w2 = w.weights.address(a.local_base(), s);
        w1 = w2 + mx_bytes(n);
        wt = w1 + mx_bytes(2 * n);
        auto saved = shared ? a.shared_gate : a.gate;
        recompute = !saved;
        gate = saved ? get_ptr<uint16_t>(saved + uint64_t(first) * 4 * width) : nullptr;
        prob = shared ? nullptr : get_ptr<float>(a.row_prob ? a.row_prob : r.probs.address(base)) + first;
        if (replica || a.config.accumulate_weight_grad) {
            dw1 = replica
#if MEGAMOEGRAD_URMA
                  ? w.tx_dw.get_ptr(a.local_base(), s - local)
#else
                  ? r.replica.get_ptr(base, s - local)
#endif
                  : shared ? r.partial_shared.get_ptr(base)
                           : r.partial.get_ptr(base, s);
            dw2 = dw1 + 2 * n;
        } else {
            dw1 = get_ptr<float>(shared ? a.shared_dw1 : a.dw1 + s * 2 * n * 4);
            dw2 = get_ptr<float>(shared ? a.shared_dw2 : a.dw2 + s * n * 4);
        }
        if (shared && !a.shared_dw1) dw1 = nullptr;
        if (shared && !a.shared_dw2) dw2 = nullptr;
    }

    __aicore__ Panel panel(uint32_t b) const
    {
        return Panel(panels + b * stride, h, width, recompute);
    }
    __aicore__ __gm__ uint32_t* done(uint32_t b) const
    {
        return get_ptr<uint32_t>(flags + b * flag_stride);
    }
    __aicore__ int32_t trace_slot() const
    {
        return shared ? -1 : int32_t(slot);
    }
    __aicore__ uint32_t count(uint32_t b) const
    {
        return rows - b * B < B ? rows - b * B : B;
    }
    // C5 writes a private FP32 panel, retained through SyncReturns. Both
    // potential senders must make exactly the same staging decision.
    __aicore__ bool stream_dx(uint32_t b) const
    {
        return !shared && count(b) == B && workers <= 32 && h <= 8192 && !(h % 256);
    }
    __aicore__ bool stride_dx(uint32_t b) const
    {
        return MEGAMOEGRAD_DX_STRIDE && h <= 4096 && stream_dx(b);
    }
};

}  // namespace deep_ep::mega_moe_grad::pipeline
