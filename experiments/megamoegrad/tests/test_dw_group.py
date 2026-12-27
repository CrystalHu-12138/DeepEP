"""Exercise grouped dW and joint or independent dX/dP through the real queues and DMA address loops."""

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
} ub_empty[2], copy_full[2], kInputFull, kOutputFull;
#define kUbEmpty ub_empty[sub_block]
#define kCopyFull copy_full[sub_block]
struct Copy { uint64_t src, dst; };
std::vector<Copy> copies;
std::vector<Copy> stores;
uint64_t bank[2];
bool active;
unsigned fences, next_slot[2];
constexpr unsigned PIPE_MTE3 = 0, PIPE_S = 1;
template<unsigned Src, unsigned Dst> struct PipeEvent {
    unsigned id;
    void notify() const { assert(active && busy && !id && kCopyFull.empty()); }
    void wait() const { ++fences; busy = false; }
};
void asc_store_dev(unsigned* p, unsigned value) {
    if (!active) { *p = value; return; }
    stores.push_back({value, uint64_t(p)});
    busy = true;
}
constexpr unsigned chunk = 32768;
unsigned expected_bytes = chunk;
void asc_copy_gm2ub(uint8_t* ub, uint8_t* from, unsigned bytes) {
    assert(active && bytes == expected_bytes && (uint64_t(ub) == 16384 || uint64_t(ub) == 16384 + chunk));
    assert(uint64_t(ub) == 16384 + next_slot[sub_block] * chunk);
    next_slot[sub_block] ^= 1;
    busy = true;
    bank[(uint64_t(ub) - 16384) / chunk] = uint64_t(from);
}
void asc_copy_ub2gm(uint8_t* to, uint8_t* ub, unsigned bytes) {
    assert(active && busy && bytes == expected_bytes);
    copies.push_back({bank[(uint64_t(ub) - 16384) / chunk], uint64_t(to)});
}
using bfloat16_t = uint16_t;
unsigned input_slot, converted, taken, src_stride, read_count;
void asc_copy_gm2ub(float* ub, float* from, unsigned bytes) {
    assert(active && bytes==expected_bytes*2 && bytes<=chunk);
    assert(!taken && !converted);
    ++read_count;
    taken=1;
    src_stride=0;
    input_slot=next_slot[sub_block];
    assert(uint64_t(ub)==16384+input_slot*49152);
    assert(!kUbEmpty.ready[input_slot] && kInputFull.empty() && kOutputFull.empty());
    next_slot[sub_block]^=1;
    busy=true;
    bank[input_slot]=uint64_t(from);
}
enum class asc_load_l2_cache_mode { NORMAL_FIRST_VICTIM };
void asc_copy_gm2ub_align(uint8_t* ub, uint8_t* from, unsigned n, unsigned bytes, unsigned l, unsigned r,
                          bool pad, asc_load_l2_cache_mode, unsigned step, unsigned pitch) {
    assert(n==2 && bytes<=chunk/2 && pitch==bytes && !l && !r && !pad && step%bytes==0);
    asc_copy_gm2ub(reinterpret_cast<float*>(ub),reinterpret_cast<float*>(from),bytes);
    taken=2;
    src_stride=step;
}
void vf_dx_block(float* x,bfloat16_t* y,unsigned h) {
    assert(active && busy && h*2==taken*expected_bytes && kInputFull.empty());
    assert(uint64_t(y)==uint64_t(x)+32768 && !converted);
    converted=h;
}
void asc_copy_ub2gm(bfloat16_t* to,bfloat16_t* ub,unsigned bytes) {
    assert(active && busy && taken && bytes==expected_bytes && kOutputFull.empty() && !kUbEmpty.ready[input_slot]);
    unsigned i=converted*2/bytes-taken;
    assert(i<2 && uint64_t(ub)==16384+input_slot*49152+32768+i*bytes);
    copies.push_back({bank[input_slot]+i*src_stride,uint64_t(to)});
    if (!--taken) converted=0;
}
namespace deep_ep::mega_moe_grad::simd {
template<class... Args> void pack_mx_weight(Args...) { assert(false); }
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
    bool dx[4*B]{};
    unsigned total = 0, continued = 0;
    unsigned queued = 0, hits = 0, misses = 0, forced = 0;
    bool live = false;
    void begin() {
        read_count=0;
        const bool reuse = !sub_block && !kUbEmpty.empty();
        assert(busy == (reuse && !Timed) && !active && copies.empty());
        if (!reuse) next_slot[sub_block] = 0;
        active = true;
    }
    void end(unsigned stage, unsigned slot, unsigned row, unsigned route) {
        if (stage == timing::kPutDx) {
            assert(active && !busy && kUbEmpty.empty() && kCopyFull.empty());
            if (!sub_block) live = false;
            Expert e(a, w, slot);
            const unsigned b = row & ~(timing::kDxAssist|timing::kDxStream|timing::kJointDp|timing::kDxStride);
            const bool stream=e.h<=8192 && e.workers<=32;
            assert(bool(row & timing::kDxStream)==(Timed && stream));
            assert(bool(row & timing::kDxStride)==(Timed && e.stride_dx(b)));
            assert((slot == 0 || slot == 8) && b < 2 && route == B && bool(row & timing::kDxAssist) == bool(sub_block));
            unsigned k = 0;
            for (unsigned i = block_idx; i < B; i += e.workers) {
                const unsigned r = e.first + b * B + i, peer = r % a.config.num_ranks;
                assert(r < 4*B);
                auto src=stream ? e.panel(b).du+i*4*e.h : e.panel(b).pair+i*2*e.h;
                assert(!dx[r] && copies.at(k).src==src);
                assert(copies.at(k).dst == w.dx.address(a.peers[peer], r * 8 + r % 8));
                dx[r] = true;
                ++k;
            }
            assert(copies.size() == k && !taken && read_count==(stream ? (e.stride_dx(b) ? (k+1)/2 : k) : 0));
            copies.clear();
            active = false;
            return;
        }
        assert(!sub_block && expected_bytes == chunk);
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
        if (route & timing::kDwQueue) {
            assert(Timed && kDwQueue && groups == 4);
            const unsigned primary = (route >> 14) & 63, distance = (route >> 20) & 7;
            const unsigned visits = (route >> 23) & 7;
            const bool hit = primary != peer;
            assert(!distance || visits);
            if (hit) assert(distance && j >= distance);
            assert(primary == a.config.num_ranks - 1 - (hit ? j - distance : j) % (a.config.num_ranks - 1));
            ++queued;
            hits += hit;
            misses += distance && !hit;
            forced += bool(route & timing::kDwForced);
            route &= ~((1u << 28) - (1u << 14));
            row &= (1u << 25) - 1;
        }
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
    const bool mixed = h * 2 <= chunk && workers <= 32;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = (mixed ? 11 : 8) * B;
    c.num_topk = 8;
    c.num_aic = workers;
    c.num_ranks = ranks;
    a.gate = 512;
    Workspace w(a);
    std::vector<uint32_t> controls(w.arena.control_bytes / 4);
    std::vector<uint32_t> meta((w.weight_ready.offset - w.expert_start.offset) / 4);
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(meta.data()) - w.expert_start.offset;
    std::vector<layout::SourceRow> rows(4 * B);
    a.rows = uint64_t(rows.data());
    if (mixed) {
        for (unsigned i = 0; i < rows.size(); ++i) rows[i] = {i < 2*B ? 0u : 8u, i % ranks, i, i % 8};
        std::fill_n(meta.begin()+1, 8, 2 * B);
    }
    for (unsigned r = 1; r < ranks; ++r) a.peers[r] = uint64_t(r) << 40;
    for (unsigned j = 0; j < 8; ++j) {
        meta[9 + j] = meta[8] + (j + 1 + mixed) * B;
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
            for (unsigned b = 0; b < e.blocks; ++b) e.block[b].dx = 0;
            // Withhold one column per physical window, varying its position.
            for (unsigned part : {kDw1, kDw2}) {
                const unsigned rows = (part == kDw2 ? width : h) / 128;
                const unsigned cols = part == kDw2 ? e.q : 2 * e.j;
                auto flags = e.dw_done + (part == kDw2 ? 0 : 2 * e.j * e.q);
                std::fill_n(flags, rows * cols, 1u);
                for (unsigned i = 0; i < rows; ++i) flags[i * cols + (block_idx + i) % cols] = 0;
            }
        }
        DwOrder order;
        if (!mixed) order.open(q, 8);
        for (unsigned j = 0; j < 8; ++j)
            assert(!q[j].issue_return(a, w, Expert(a, w, 8 + j), t, 7 - j, diverted, &pipe));
        for (unsigned j = 0; j < 8; ++j) {
            Expert e(a, w, 8 + j);
            std::fill_n(e.dw_done, 6 * e.j * e.q, 1u);
            // No alternate can take an unready window from another slot.
            assert(q[j].issue_return(a, w, e, t, 7 - j, diverted, &pipe, nullptr, &order) && !diverted);
        }
        // Interleave one stripe on each lane between real replica dW sends.
        // Neither a send nor a sibling acknowledgement can spend the dW budget.
        if (mixed) {
            // Same queue, grouped dW2 drained, dW1 pending. The dX claimant
            // still owns original physical rows, including on the fallback.
            Expert replica(a, w, 8);
            auto& rep = q[0];
            while (rep.jobs[kDw2].bits) assert(rep.issue_return(a,w,replica,t,0,diverted,&pipe));
            rep.jobs[kDp].init(0);
            Window extra{};
            extra.init(2);
            diverted = 1;
            expected_bytes = h * 2;
            for (unsigned b = 0; b < 2; ++b) {
                replica.block[b].dx = kDxShards;
                sub_block = 1;
                if ((block_idx+b)%2) assert(assist_dx(extra,a,w,replica,t));
                assert(!rep.can_open_home());
                sub_block = 0;
                assert(rep.issue_return(a,w,replica,t,0,diverted,&pipe) && diverted == 1);
                // AIV1 can assist without consuming either of AIV0's credits.
                const bool held = groups == 4 && !b && (block_idx % 2);
                assert((pipe.next != 2) == held && t.live == held);
                assert(kUbEmpty.ready[0] == held && kUbEmpty.ready[1] == held);
                sub_block = 1;
                if (!((block_idx+b)%2)) assert(!assist_dx(extra,a,w,replica,t));
                sub_block = 0;
            }
            assert(rep.can_open_home() && !rep.complete(a,w,replica) && !extra.bits);
            Expert home(a, w, 0);
            assert(help_dx(a, home));
            Returns r{};
            assert(!r.complete(a, w, home));
            r.inputs.init(0);
            r.jobs[kDp].init(0);
            // The home is open. Start the next replica dW1 stripe before
            // interleaving the home dX, keeping both AIV credit pools separate.
            expected_bytes = chunk;
            assert(rep.issue_return(a,w,replica,t,0,diverted,&pipe));
            Window helper{};
            helper.init(2);
            diverted = 1;
            expected_bytes = h * 2;
            for (unsigned b = 0; b < 2; ++b) {
                home.block[b].dx = kDxShards;
                sub_block = 1;
                if ((block_idx + b) % 2) assert(assist_dx(helper, a, w, home, t));
                sub_block = 0;
                assert(r.issue_return(a, w, home, t, 0, diverted, &pipe) && diverted == 1);
                const bool held = groups == 4 && !b && (block_idx % 2);
                assert((pipe.next != 2) == held && t.live == held);
                assert(kUbEmpty.ready[0] == held && kUbEmpty.ready[1] == held);
                sub_block = 1;
                if (!((block_idx + b) % 2)) assert(!assist_dx(helper, a, w, home, t));
                sub_block = 0;
            }
            assert(r.complete(a, w, home) && !helper.bits);
            expected_bytes = chunk;
            diverted = 0;
        } else drain();
        if (mixed) order.open(q, 8);
        uint32_t pending = all(8);
        for (unsigned j = 0; j < 8; ++j) {
            Expert e(a, w, 8 + j);
            while (q[j].has_dw()) {
                assert(q[j].issue_return(a, w, e, t, 7 - j, diverted, &pipe, &pending, &order));
                if (!q[j].has_dw()) pending &= ~(1u << j);
                assert(diverted <= 2);
                if (groups == 4 && kDwQueue) for (unsigned k = j; k < 8; ++k) {
                    assert(bool(pending & (1u << k)) == q[k].has_dw());
                    assert(bool(order.up & (1u << k)) == bool(q[k].jobs[kDw1].bits));
                    assert(bool(order.down & (1u << k)) == bool(q[k].jobs[kDw2].bits));
                }
            }
            if (mixed && !j) {
                assert(q[j].complete(a, w, e));
                continue;
            }
            assert(!q[j].can_open_home());
            q[j].jobs[kDp].pop(1);
            assert(!q[j].can_open_home());
            q[j].jobs[kDx].pop(1);
            assert(q[j].can_open_home() && q[j].complete(a, w, e));
        }
        drain();
    }
    assert(fences == (groups == 4 && Timed ? t.total : 0));
    if (Timed && kDwQueue && groups == 4) {
        assert(t.queued && t.hits && t.forced);
        if (!mixed) assert(t.misses && t.queued == t.total);
    } else assert(!t.queued);
    assert(t.continued == (groups == 4 ? t.total - workers * (mixed ? 3 : 2) : 0));
    assert(t.total == (width + h) / 128 * 8 * (workers / groups));
    for (bool sent : t.dx) assert(sent == mixed);
    assert(std::all_of(t.seen.begin(), t.seen.end(), [](bool bit){return bit;}));
}

struct RowTrace {
    static constexpr bool kEnabled = true;
    const KernelArgs& a;
    const Workspace& w;
    const Expert& e;
    unsigned dx = 0, dp = 0, joint = 0;
    void begin() {
        assert(!active && !busy && copies.empty() && stores.empty());
        assert(kUbEmpty.empty() && kCopyFull.empty());
        next_slot[sub_block] = 0;
        active = true;
    }
    void end(unsigned stage, unsigned slot, unsigned x, unsigned n) {
        assert(active && !busy && kUbEmpty.empty() && kCopyFull.empty());
        const bool put_x = stage == timing::kPutDx;
        const bool both = x & timing::kJointDp;
        const unsigned b = x & ~(timing::kDxAssist | timing::kJointDp | timing::kDxStream | timing::kDxStride);
        assert(bool(x & timing::kDxStream) == (put_x && e.stream_dx(b)));
        assert(bool(x & timing::kDxStride) == (put_x && e.stride_dx(b)));
        assert(slot == e.slot && b < 3 && n == e.count(b));
        assert(put_x || (stage == timing::kPutDp && !both && !sub_block));
        assert(bool(x & timing::kDxAssist) == bool(sub_block));
        assert(!both || (n == B && e.block[b].dp && e.block[b].dx == kDxShards));
        if (put_x) { assert(!(dx & (1u<<b))); dx |= 1u<<b; }
        if (!put_x || both) { assert(!(dp & (1u<<b))); dp |= 1u<<b; }
        joint += both;
        unsigned k = 0;
        for (unsigned r = block_idx; r < n; r += e.workers, ++k) {
            unsigned i = b*B+r, route = (i^7)*8 + (5*i)%8;
            uint64_t peer = a.peers[(i*3+2)%8];
            if (put_x) {
                assert(copies.at(k).src == (e.stream_dx(b) ? e.panel(b).du + r*4*e.h : e.panel(b).pair + r*2*e.h));
                assert(copies.at(k).dst == w.dx.address(peer,route));
            }
            if (!put_x || both) {
                assert(stores.at(k).src == (0x80000000u ^ (i*0x9e3779b9u)));
                assert(stores.at(k).dst == w.dp.address(peer,route));
            }
        }
        assert(copies.size() == (put_x ? k : 0) && stores.size() == (!put_x || both ? k : 0));
        copies.clear();
        stores.clear();
        active = false;
    }
};

void check_joint(unsigned slot, unsigned workers) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = H;
    c.intermediate_hidden = I;
    c.num_aic = workers;
    c.num_local_experts = 1;
    c.num_ranks = c.num_topk = 8;
    c.num_rows = 2*B+13;
    c.num_max_tokens_per_rank = 3*B;
    a.gate = 512;
    Workspace w(a);
    std::vector<unsigned> controls(w.arena.control_bytes/4), words(3*B);
    std::vector<layout::SourceRow> rows(c.num_rows);
    unsigned starts[] = {0, slot ? 0u : c.num_rows, c.num_rows};
    a.scratch = uint64_t(controls.data());
    a.rows = uint64_t(rows.data());
    a.peers[0] = uint64_t(starts)-w.expert_start.offset;
    for (unsigned i = 1; i < 8; ++i) a.peers[i] = uint64_t(i)<<40;
    for (unsigned i = 0; i < rows.size(); ++i) {
        rows[i] = {slot,(i*3+2)%8,i^7,(5*i)%8};
        words[i] = 0x80000000u ^ (i*0x9e3779b9u);
    }
    Expert e(a,w,slot);
    // Only the source dP words need backing storage. dX uses address probes.
    e.panels = uint64_t(words.data()) - (e.panel(0).dp-e.panels);
    e.stride = B*sizeof(unsigned);
    expected_bytes = H*2;
    for (unsigned mode = 0; mode < 3; ++mode) {
        std::fill(controls.begin(), controls.end(), 0u);
        for (block_idx = 0; block_idx < workers; ++block_idx) {
            Returns q{};
            q.initialized = true;
            q.jobs[kDx].init(3);
            q.jobs[kDp].init(3);
            Window extra{};
            extra.init(2);
            unsigned budget = 1;
            RowTrace t{a,w,e};
            DwPipe pipe;
            auto issue = [&] { return q.issue_return(a,w,e,t,0,budget,&pipe); };
            auto arm = [&] {
                if (workers != 32 || pipe.next != 2) return;
                // Leave a grouped dW write outstanding in slot zero on AIV0.
                assert(!sub_block && !busy && !active && kUbEmpty.empty());
                active = true;
                next_slot[0] = 0;
                expected_bytes = chunk;
                transfer<Transfer::kWindow>(a,w,1ull<<42,1ull<<44,(workers/4)*chunk,0,1,2,&pipe.next);
                assert(copies.size() == 1 && busy && pipe.next == 1);
                copies.clear();
                active = false;
                expected_bytes = H*2;
            };
            for (unsigned b = 0; b < 3; ++b) e.block[b].dx = e.block[b].dp = 0;
            for (unsigned b = 0; b < 3; ++b) {
                const bool helper = b < 2 && ((block_idx+b)%2);
                e.block[b].dp = mode != 1;
                e.block[b].dx = kDxShards - (mode == 2);
                if (mode == 2) {
                    arm();
                    assert(issue() && !q.can_open_home() && pipe.next == 2 && !busy);
                    e.block[b].dx = kDxShards;
                }
                arm();
                if (helper) {
                    sub_block = 1;
                    assert(assist_dx(extra,a,w,e,t));
                    sub_block = 0;
                }
                assert(issue());
                const bool held = workers == 32 && helper;
                assert(pipe.next == (held ? 1u : 2u) && busy == held);
                assert(kUbEmpty.ready[0] == held && kUbEmpty.ready[1] == held);
                if (mode == 1 || (!mode && b == 2)) {
                    assert(!q.can_open_home());
                    e.block[b].dp = 1;
                    assert(issue() && pipe.next == 2 && !busy);
                }
                if (b < 2 && !helper) assert(!assist_dx(extra,a,w,e,t));
            }
            assert(q.can_open_home() && q.complete(a,w,e) && budget == 1);
            assert(pipe.next == 2 && !busy);
            assert(t.dx == 7 && t.dp == 7 && t.joint == (mode ? 0u : 2u));
        }
    }
}

int main() {
    check(3584, 1792, 32, 8, 4);
    check(8192, 1792, 32, 8, 4);
    check(8448, 1792, 32, 8, 4);
    check<false>(3584, 1792, 32, 8, 4);
    check<false>(3584, 1792, 31, 8, 1);
    check<false>(3328, 1792, 32, 8, 4);
    check(3584, 1792, 32, 2, 1);
    check(3584, 1792, 31, 8, 1);
    check(16640, 1280, 16, 5, 4);  // A compacted window exceeds 32 private jobs.
    check(256, 256, 32, 8, 1);
    check_joint(0,32);
    check_joint(1,32);
    check_joint(1,13);
}
"""


class DwGroupTest(unittest.TestCase):
    def test_physical_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
            helpers = "namespace deep_ep::mega_moe_grad::pipeline {\n"
            for func in ("help_pack", "help_dx"):
                start = source.index(f"__aicore__ inline bool {func}(")
                helpers += source[start : source.index("\n}", start) + 2] + "\n"
            for name, body in (("c_api/asc_simd.h", MOCK), ("ascend/sync.hpp", ""), ("simd/mega_moe_grad.hpp", helpers + "}")):
                path = root / name
                path.parent.mkdir()
                path.write_text(body)
            exe = root / "dw"
            for enabled, queue in ((1, 1), (0, 1), (1, 0)):
                subprocess.run(
                    ["c++", "-std=c++17", f"-DMEGAMOEGRAD_DX_STRIDE={enabled}", f"-DMEGAMOEGRAD_DW_QUEUE={queue}",
                     "-I", tmp,
                     "-I", ROOT / "csrc", "-x", "c++", "-", "-o", exe], input=CHECK, text=True, check=True,
                )
                subprocess.run([exe], check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
