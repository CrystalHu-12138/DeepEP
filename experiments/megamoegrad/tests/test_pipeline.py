"""Run the actual tile scheduler on the CPU with simulated device completion words."""

from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MOCK = """
#pragma once
#include <cstdint>
#define __host__
#define __gm__
#define __aicore__
#define ASC_IS_AIV (false)
constexpr unsigned DSB_DDR = 0;
uint32_t block_idx;
unsigned asc_get_sub_block_id() { return 0; }
uint64_t asc_get_system_cycle() { return 0; }
bool busy;
void asc_sync() { busy = false; }
void asc_sync_data_barrier(unsigned) {}
template <class T> T asc_load_dev(T* p) { return *p; }
template <class T> void asc_store_dev(T* p, T value) { *p = value; }
unsigned asc_atomic_add(unsigned* p, unsigned n) { auto v = *p; *p += n; return v; }
"""

CHECK = """
#include <scheduler/mega_moe_grad.hpp>
#include <cassert>
#include <set>
#include <tuple>
#include <vector>
using namespace deep_ep::mega_moe_grad;
using namespace deep_ep::mega_moe_grad::pipeline;

// Keep each pack busy until the real pipeline flush retires it.
enum class Format { kPair, kBfloat16, kWeight, kWeightTransposed, kBfloat16Transposed };
bool simd_path;
uint64_t original_x;
template<bool Dw, class... T> void pack(T...) { busy = true; simd_path = false; }
namespace simd {
    template<class... T> void pack_mx_weight(T...) { busy = simd_path = true; }
    void pack_bf16_weight(uint16_t* src, uint8_t*, unsigned lines, unsigned depth, unsigned core, unsigned workers) {
        assert(uint64_t(src) == (lines == 256 ? 512 : 1024));
        assert(depth == (lines == 256 ? 1024 : 256) && core < workers);
        busy = simd_path = true;
    }
    void pack_bf16_tokens(uint16_t* x, uint8_t*, unsigned, unsigned, unsigned) {
        assert(uint64_t(x) == original_x);
        busy = simd_path = true;
    }
    template<class... T> void pack_mx_dy(T...) { busy = simd_path = true; }
    template<unsigned Tile, bool Single = false, class... T> void pack_mx_tokens(T...) { busy = simd_path = true; }
}
struct PackTimer {
    bool full;
    std::vector<unsigned> stages;
    void begin() { assert(!busy); }
    void end(unsigned stage, int slot, unsigned x, unsigned y) {
        assert(!busy && bool(x & timing::kPanelSimd) == simd_path);
        assert((x & ~timing::kPanelSimd) <= 1 && y < kPackShards);
        if (stage == timing::kPackDyTokens || stage == timing::kPackXTokens)
            assert(simd_path == (slot != -1 || stage == timing::kPackDyTokens || full));
        stages.push_back(stage);
    }
};
// PACK_INPUT
// PACK_WEIGHT

struct WeightTimer {
    std::vector<std::pair<unsigned, unsigned>> stages;
    void begin() { assert(!busy); }
    void end(unsigned stage, int slot, unsigned path = 0) {
        assert(!busy && slot == -1 && bool(path) == simd_path);
        stages.emplace_back(stage, path);
    }
};

void check_shared_weights(unsigned workers, unsigned sf, bool recompute) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = 256;
    c.intermediate_hidden = c.shared_intermediate_hidden = 512;
    c.num_local_experts = c.num_tokens = c.num_max_tokens_per_rank = c.num_ranks = 1;
    c.num_aic = workers;
    a.shared_gate = recompute ? 0 : 512;
    a.shared_w1 = 512;
    a.shared_w2 = 1024;
    a.shared_sf1 = sf & 1 ? 2048 : 0;
    a.shared_sf2 = sf & 2 ? 4096 : 0;
    Workspace w(a);
    std::vector<uint32_t> controls(w.arena.control_bytes / 4);
    a.scratch = uint64_t(controls.data());
    Expert e(a, w, 2);
    for (block_idx = 0; block_idx < workers; ++block_idx) {
        WeightTimer timer;
        assert(pack_weight<true>(a, w, e, timer));
        assert(pack_weight<false>(a, w, e, timer));
        WeightTimer expected;
        expected.stages.emplace_back(timing::kPackW2, a.shared_sf2 ? workers <= 4 : workers <= 16 ? 2 : 0);
        if (recompute) expected.stages.emplace_back(timing::kPackW1Transposed, 0);
        expected.stages.emplace_back(timing::kPackW1, a.shared_sf1 ? workers <= 8 : workers <= 32 ? 2 : 0);
        assert(timer.stages == expected.stages);
    }
    assert(e.state->packed1 == workers && e.state->packed2 == workers);
    assert(e.state->transposed == (recompute ? workers : 0));
}

void check(unsigned h, unsigned i, unsigned local, unsigned rows, unsigned workers, bool saved, bool shared) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = h;
    c.intermediate_hidden = i;
    c.shared_intermediate_hidden = shared ? i : 0;
    c.num_local_experts = local;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = rows;
    c.num_aic = workers;
    c.num_ranks = 2;
    a.gate = a.shared_gate = saved ? 512 : 0;
    a.shared_dw1 = 512;  // The other shared gradient is frozen.
    Workspace w(a);
    std::vector<uint32_t> controls(w.arena.control_bytes / 4);
    std::vector<uint32_t> starts(2 * local + 1);
    starts.back() = rows;
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(starts.data()) - w.expert_start.offset;
    Expert e(a, w, shared ? 2 * local : 2 * local - 1);
    const auto blocks = (rows + 255) / 256;
    assert(e.blocks == blocks && e.count(blocks - 1) == rows - (blocks - 1) * 256);
    assert(e.panel(blocks - 1).end <= a.scratch + w.arena.next);
    assert(e.panel(0).end == e.panels + e.stride && e.stride % 512 == 0);
    assert(e.dw1 && bool(e.dw2) == !shared);
    for (unsigned mask = shared ? 0 : 3; mask < 4; ++mask) {
        Expert input = e;
        input.dw1 = mask & 1 ? e.dw1 : nullptr;
        input.dw2 = mask & 2 ? (shared ? e.dw1 : e.dw2) : nullptr;
        std::vector<unsigned> stages{timing::kPackDy};
        if (!saved) stages.push_back(timing::kPackX);
        if (input.dw2) stages.push_back(timing::kPackDyTokens);
        if (input.dw1) stages.push_back(timing::kPackXTokens);
        for (unsigned b = 0; b < std::min(blocks, 2u); ++b) {
            for (unsigned s = 0; s < kPackShards; ++s) {
                original_x = a.x + uint64_t(b) * B * h * 2;
                PackTimer timer{e.count(b) == B};
                pack_input(a, w, input, b, s, timer);
                assert(timer.stages == stages && !busy);
                assert(e.block[b].packed == s + 1 && e.state->input == (s + 1 == kPackShards));
            }
            e.block[b].packed = e.state->input = 0;
        }
    }
    using Key = std::tuple<Op, unsigned, unsigned>;
    std::set<Key> expected;
    auto add = [&](Op op, unsigned m, unsigned n) {
        for (unsigned x = 0; x < m; ++x)
            for (unsigned y = 0; y < n; ++y) expected.emplace(op, x, y);
    };
    add(Op::C3, blocks, i / 256);
    if (!saved) add(Op::Gate, blocks, 2 * i / 256);
    add(Op::C5, blocks, h / 256);
    if (!shared) add(Op::C4, i / 128, h / 256);
    add(Op::C6, h / 128, 2 * i / 256);
    std::vector<CubeQueue> queues(workers);
    Tile tile{};
    bool done = false;
    for (block_idx = 0; block_idx < workers; ++block_idx)
        assert(!queues[block_idx].pick(e, tile, done));
    e.state->packed1 = e.state->packed2 = e.state->transposed = workers;
    // Make the tail eligible first. No weight tile can start before all input packs complete.
    e.block[blocks - 1].packed = kPackShards;
    for (block_idx = 0; block_idx < workers; ++block_idx) {
        while (queues[block_idx].pick(e, tile, done)) {
            assert(tile.m == blocks - 1 && (tile.op == Op::C3 || tile.op == Op::Gate));
            assert(expected.erase({tile.op, tile.m, tile.n}) == 1);
            retire(e, tile);
        }
    }
    for (unsigned b = 0; b < blocks; ++b) {
        e.block[b].packed = kPackShards;
        e.block[b].z = e.j;
    }
    for (unsigned j = 0; j < e.j; ++j) e.filled[j] = blocks;
    e.state->input = e.state->us = blocks;
    for (block_idx = 0; block_idx < workers; ++block_idx) {
        while (queues[block_idx].pick(e, tile, done)) {
            assert(expected.erase({tile.op, tile.m, tile.n}) == 1);
            retire(e, tile);
        }
        assert(done);
    }
    assert(expected.empty());
    if (!shared) {
        assert(complete(e.dw_done, 3 * (h / 128) * (i / 256)));
        for (unsigned b = 0; b < blocks; ++b) assert(complete(e.done(b) + 3 * e.j, e.q));
    }
}

void check_sparse_layout() {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = 768;
    c.intermediate_hidden = 256;
    c.shared_intermediate_hidden = 512;
    c.num_tokens = 257;
    c.num_local_experts = 9;
    c.num_ranks = 2;
    c.num_max_tokens_per_rank = 8193;
    c.accumulate_weight_grad = 1;
    c.num_aic = 3;
    a.shared_dw1 = a.shared_dw2 = 512;
    for (unsigned scale : {0u, 1u, 257u, 8193u}) {
        uint32_t starts[19]{};
        for (unsigned i = 0; i < 18; ++i)
            starts[i + 1] = starts[i] + (i % 4 ? 0 : i == 8 ? scale : 1);
        c.num_rows = starts[18];
        Workspace w(a);
        a.peers[0] = uint64_t(starts) - w.expert_start.offset;
        std::vector<uint32_t> controls(w.arena.control_bytes / 4);
        a.scratch = uint64_t(controls.data());
        uint64_t end = w.arena.data.address(a.scratch);
        auto* last = w.arena.block.get_ptr(a.scratch, blocks_for(c.num_tokens));
        for (unsigned i = 0; i < 18; ++i) {
            Expert e(a, w, i);
            if (!e.blocks) continue;
            assert(e.panels >= end && e.block >= last);
            end = e.panel(e.blocks - 1).end;
            last = e.block + e.blocks;
        }
        Expert shared(a, w, 18);
        assert(end <= shared.panels && shared.width == 512);
        assert(last <= w.arena.block.get_ptr(a.scratch, w.arena.panels));
        assert(shared.panel(shared.blocks - 1).end <= w.arena.probs.address(a.scratch));
        assert(w.arena.probs.offset + c.num_rows * 4 <= w.arena.next);
    }
}

int main() {
    for (unsigned workers : {1u, 4u, 8u, 16u, 32u, 64u})
        for (unsigned sf = 0; sf < 4; ++sf)
            for (bool recompute : {false, true}) check_shared_weights(workers, sf, recompute);
    check_sparse_layout();
    check(3584, 1792, 8, 2048, 32, true, false);
    check(3584, 1792, 8, 4096, 32, true, true);
    for (unsigned workers : {1u, 3u, 32u, 64u}) {
        check(256, 256, 1, 3, workers, false, false);
        check(768, 512, 9, 8193, workers, false, false);
        check(256, 768, 3, 16385, workers, false, true);
        check(512, 256, 5, 257, workers, true, false);
        check(512, 256, 5, 257, workers, true, true);
    }
}
"""


class PipelineTest(unittest.TestCase):
    def test_scheduler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c_api").mkdir()
            (root / "c_api/asc_simd.h").write_text(MOCK)
            source = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
            start = source.index("template <typename Timer>\n__aicore__ inline void pack_input(")
            pack_input = source[start : source.index("\n}", start) + 2]
            start = source.index("template <bool kDown, typename Timer>\n__aicore__ inline bool pack_weight(")
            pack_weight = source[start : source.index("\n}", start) + 2]
            exe = root / "queue"
            subprocess.run(
                ["c++", "-std=c++17", "-I", tmp, "-I", ROOT / "csrc", "-x", "c++", "-", "-o", exe],
                input=CHECK.replace("// PACK_INPUT", pack_input).replace("// PACK_WEIGHT", pack_weight),
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
