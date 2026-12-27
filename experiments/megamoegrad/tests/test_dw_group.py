"""Run the production dW queues, DMA address loops and timing boundaries on a CPU."""

from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .test_pipeline import MOCK, ROOT
else:
    from test_pipeline import MOCK, ROOT


CHECK = """
#include <c_api/asc_simd.h>
#include <algorithm>
#include <cassert>
#include <vector>
#define __ubuf__
void sync_groups() {}
struct Credits {
    bool ready[2]{};
    void notify(unsigned i) { assert(i < 2 && !ready[i]); ready[i] = true; }
    void wait(unsigned i) { assert(i < 2 && ready[i]); ready[i] = false; }
    bool empty() const { return !ready[0] && !ready[1]; }
} kUbEmpty, kCopyFull;
struct Copy { uint64_t src, dst; };
std::vector<Copy> copies;
uint64_t bank[2];
bool active;
unsigned fences, next_slot;
constexpr unsigned PIPE_MTE3 = 0, PIPE_S = 1;
template<unsigned Src, unsigned Dst> struct PipeEvent {
    unsigned id;
    void notify() const { assert(active && busy && !id && kCopyFull.empty()); }
    void wait() const { ++fences; busy = false; }
};
constexpr unsigned chunk = 32768;
void asc_copy_gm2ub(uint8_t* ub, uint8_t* from, unsigned bytes) {
    assert(active && bytes == chunk && (uint64_t(ub) == 16384 || uint64_t(ub) == 16384 + chunk));
    assert(uint64_t(ub) == 16384 + next_slot * chunk);
    next_slot ^= 1;
    busy = true;
    bank[(uint64_t(ub) - 16384) / chunk] = uint64_t(from);
}
void asc_copy_ub2gm(uint8_t* to, uint8_t* ub, unsigned bytes) {
    assert(active && busy && bytes == chunk);
    copies.push_back({bank[(uint64_t(ub) - 16384) / chunk], uint64_t(to)});
}
#include <comm/mega_moe_grad.hpp>
using namespace deep_ep::mega_moe_grad;
using namespace deep_ep::mega_moe_grad::pipeline;

template<bool Timed> struct Trace {
    static constexpr bool kEnabled = Timed;
    const KernelArgs& a;
    const Workspace& w;
    unsigned groups;
    std::vector<bool> seen;
    unsigned total = 0, continued = 0;
    bool live = false;
    void begin() {
        assert(busy == (live && !Timed) && !active && copies.empty());
        if (!live) next_slot = 0;
        active = true;
    }
    void end(unsigned stage, unsigned slot, unsigned row, unsigned route) {
        assert(active && kCopyFull.empty() && busy == (groups == 4 && !Timed));
        assert(bool(route & timing::kDwContinue) == live);
        continued += live;
        route &= ~timing::kDwContinue;
        live = groups == 4;
        assert(kUbEmpty.ready[0] == live && kUbEmpty.ready[1] == live);
        const bool down = stage == timing::kPutDw2;
        assert(down || stage == timing::kPutDw1);
        Expert e(a, w, slot);
        const unsigned j = e.slot - e.local, peer = a.config.num_ranks - 1 - j % (a.config.num_ranks - 1);
        const unsigned size = e.workers / groups;
        assert(row < (down ? e.width : e.h) / 128 && e.replica);
        assert((route & ~timing::kDwGroup) == (timing::kDwRoute | 128 | (peer << 8)));
        assert(bool(route & timing::kDwGroup) == (groups == 4));
        assert((peer + 2 * slot + row) % groups == block_idx % groups);
        const unsigned chunks = (down ? e.h : 2 * e.width) / 64;
        const uint64_t n = w.weight_elements;
        const uint64_t offset = (down ? 8 * n : 0) + uint64_t(row) * chunks * chunk;
        unsigned k = 0;
        for (unsigned i = block_idx / groups; i < chunks; i += size) {
            const uint64_t pos = offset + uint64_t(i) * chunk;
            assert(copies.at(k).src == w.arena.replica.address(a.scratch, j) + pos);
            assert(copies.at(k).dst == w.dw.address(a.peers[peer], e.local - j - 1) + pos);
            const auto index = (j * 12 * n + pos) / chunk;
            assert(!seen.at(index));
            seen[index] = true;
            ++k;
        }
        assert(copies.size() == k);
        copies.clear();
        active = false;
        ++total;
    }
};

template<bool Timed = true>
void check(unsigned h, unsigned width, unsigned workers, unsigned ranks, unsigned groups) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = h;
    c.intermediate_hidden = width;
    c.num_local_experts = c.num_return_slots = 8;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = 8 * B;
    c.num_aic = workers;
    c.num_ranks = ranks;
    Workspace w(a);
    std::vector<uint32_t> controls(w.arena.control_bytes / 4);
    std::vector<uint32_t> meta((w.weight_ready.offset - w.expert_start.offset) / 4);
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(meta.data()) - w.expert_start.offset;
    for (unsigned r = 1; r < ranks; ++r) a.peers[r] = uint64_t(r) << 40;
    for (unsigned j = 0; j < 8; ++j) {
        meta[9 + j] = (j + 1) * B;
        w.replica_request.store(a.local_base(), (ranks - 1 - j % (ranks - 1)) * 8 + j + 1, j);
        w.return_slot.store(a.local_base(), 7 - j, j);
    }
    Trace<Timed> t{a, w, groups, std::vector<bool>(8 * 12 * w.weight_elements / chunk)};
    fences = 0;
    for (block_idx = 0; block_idx < workers; ++block_idx) {
        DwPipe pipe;
        auto drain = [&] {
            pipe.drain();
            assert(!busy && pipe.next == 2 && kUbEmpty.empty() && kCopyFull.empty());
            t.live = false;
        };
        Returns q[8]{};
        uint32_t diverted = 0;
        for (unsigned j = 0; j < 8; ++j) {
            Expert e(a, w, 8 + j);
            assert(!q[j].complete(a, w, e));
            q[j].inputs.init(0);
            // Withhold one column per physical window, varying its position.
            for (unsigned part : {kDw1, kDw2}) {
                const unsigned rows = (part == kDw2 ? width : h) / 128;
                const unsigned cols = part == kDw2 ? e.q : 2 * e.j;
                auto flags = e.dw_done + (part == kDw2 ? 0 : 2 * e.j * e.q);
                std::fill_n(flags, rows * cols, 1u);
                for (unsigned i = 0; i < rows; ++i) flags[i * cols + (block_idx + i) % cols] = 0;
            }
        }
        for (unsigned j = 0; j < 8; ++j)
            assert(!q[j].issue_return(a, w, Expert(a, w, 8 + j), t, 7 - j, diverted, &pipe));
        for (unsigned j = 0; j < 8; ++j) {
            Expert e(a, w, 8 + j);
            std::fill_n(e.dw_done, 6 * e.j * e.q, 1u);
            // No alternate can take an unready window from another slot.
            assert(q[j].issue_return(a, w, e, t, 7 - j, diverted, &pipe) && !diverted);
        }
        drain();
        for (unsigned j = 0; j < 8; ++j) {
            Expert e(a, w, 8 + j);
            while (q[j].jobs[kDw1].bits || q[j].jobs[kDw2].bits)
                assert(q[j].issue_return(a, w, e, t, 7 - j, diverted, &pipe));
            assert(!q[j].can_open_home());
            q[j].jobs[kDp].pop(1);
            assert(!q[j].can_open_home());
            q[j].jobs[kDx].pop(1);
            assert(q[j].can_open_home() && q[j].complete(a, w, e));
        }
        drain();
    }
    assert(fences == (groups == 4 && Timed ? t.total : 0));
    assert(t.continued == (groups == 4 ? t.total - workers * 2 : 0));
    assert(t.total == (width + h) / 128 * 8 * (workers / groups));
    assert(std::all_of(t.seen.begin(), t.seen.end(), [](bool bit){return bit;}));
}

int main() {
    check(3584, 1792, 32, 8, 4);
    check<false>(3584, 1792, 32, 8, 4);
    check<false>(3584, 1792, 31, 8, 1);
    check<false>(3328, 1792, 32, 8, 4);
    check(3584, 1792, 32, 2, 1);
    check(3584, 1792, 31, 8, 1);
    check(16640, 1280, 16, 5, 4);  // A compacted window exceeds 32 private jobs.
    check(256, 256, 32, 8, 1);
}
"""


class DwGroupTest(unittest.TestCase):
    def test_physical_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, body in (("c_api/asc_simd.h", MOCK), ("ascend/sync.hpp", ""), ("simd/mega_moe_grad.hpp", "")):
                path = root / name
                path.parent.mkdir()
                path.write_text(body)
            exe = root / "dw"
            subprocess.run(
                ["c++", "-std=c++17", "-I", tmp, "-I", ROOT / "csrc", "-x", "c++", "-", "-o", exe],
                input=CHECK,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
