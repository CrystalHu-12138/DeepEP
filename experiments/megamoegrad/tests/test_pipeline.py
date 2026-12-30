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
thread_local uint32_t block_idx;
unsigned sub_block;
unsigned asc_get_sub_block_id() { return sub_block; }
uint64_t asc_get_system_cycle() { return 0; }
bool lane_busy[2];
#define busy lane_busy[sub_block]
void asc_sync() { busy = false; }
void asc_sync_data_barrier(unsigned) {}
template <class T> T asc_load_dev(T* p) { return *p; }
// A sibling thread may publish completion bits with asc_atomic_or.
unsigned asc_load_dev(unsigned* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
template <class T> void asc_store_dev(T* p, T value) { *p = value; }
unsigned asc_atomic_add(unsigned* p, unsigned n) { auto v = *p; *p += n; return v; }
unsigned asc_atomic_or(unsigned* p, unsigned n) { return __atomic_fetch_or(p,n,__ATOMIC_SEQ_CST); }
"""

CHECK = """
#include <scheduler/mega_moe_grad.hpp>
#include <algorithm>
#include <atomic>
#include <thread>
#include <cassert>
#include <set>
#include <tuple>
#include <vector>
using namespace deep_ep::mega_moe_grad;
using namespace deep_ep::mega_moe_grad::pipeline;

// Keep each pack busy until the real pipeline flush retires it.
enum class Format { kPair, kBfloat16, kWeight, kWeightTransposed, kBfloat16Transposed };
bool simd_path;
bool single_slot;
uint64_t original_x;
template<bool Dw, class... T> void pack(T...) { busy = true; simd_path = false; }
namespace simd {
    template<class... T> void pack_mx_weight(T...) { busy = simd_path = true; }
    void pack_bf16_weight(uint16_t* src, uint8_t*, unsigned lines, unsigned depth, unsigned core, unsigned workers) {
        const bool w1 = lines == 256 || lines == H;
        assert(uint64_t(src) == (w1 ? 512 : 1024));
        assert(depth == (lines == H || lines == I ? H : w1 ? 1024 : 256) && core < workers);
        busy = simd_path = true;
    }
    void pack_bf16_tokens(uint16_t* x, uint8_t*, unsigned, unsigned, unsigned, bool = false) {
        assert(uint64_t(x) == original_x);
        busy = simd_path = true;
    }
    template<class... T> void pack_mx_dy(T...) { busy = simd_path = true; }
    template<unsigned Tile, bool Single = false, class... T> void pack_mx_tokens(T...) {
        busy = simd_path = true;
        single_slot = Single;
    }
}
struct PackTimer {
    static constexpr bool kEnabled = true;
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

void check_shared_weights(unsigned workers, unsigned sf, bool recompute, bool full_size = false) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = full_size ? H : 256;
    c.intermediate_hidden = c.shared_intermediate_hidden = full_size ? I : 512;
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
        const unsigned tiles = full_size ? 196 : 4;
        expected.stages.emplace_back(timing::kPackW2, a.shared_sf2 ? workers <= tiles : workers <= 4 * tiles ? 2 : 0);
        if (recompute) expected.stages.emplace_back(timing::kPackW1Transposed, 0);
        expected.stages.emplace_back(timing::kPackW1, a.shared_sf1 ? workers <= 2 * tiles : workers <= 8 * tiles ? 2 : 0);
        assert(timer.stages == expected.stages);
    }
    assert(e.state->packed1 == workers && e.state->packed2 == workers);
    assert(e.state->transposed == (recompute ? workers : 0));
}

// Real private return queues, dispatch and DMA replaced by completion words.
namespace deep_ep::mega_moe_grad::pipeline {
constexpr unsigned PIPE_MTE3 = 0, PIPE_S = 1;
bool pipe_live, inject_joint, stall_joint;
template<unsigned Src, unsigned Dst> struct PipeEvent {
    unsigned id;
    void notify() const { assert(pipe_live); }
    void wait() const { assert(pipe_live); }
};
struct DwPipe {
    unsigned next = 2;
    void drain() {
        assert((next != 2) == pipe_live);
        pipe_live = false;
        next = 2;
    }
};
struct CommTimer {
    static constexpr bool kEnabled = false;
    std::vector<std::pair<unsigned, unsigned>> events;
    std::vector<std::pair<unsigned, unsigned>> coords;
    unsigned returned[18]{};
    bool dp[18]{}, dx[18]{};
    void begin() { assert(!busy); }
    void end(unsigned stage, unsigned slot, unsigned x = 0, unsigned y = 0) {
        assert(!busy);
        if (stage != timing::kPutDw1 && stage != timing::kPutDw2) assert(!pipe_live);
        if (stage == timing::kPackDyTokens || stage == timing::kPackXTokens) assert(single_slot == bool(sub_block));
        events.emplace_back(stage, slot);
        coords.emplace_back(x, y);
        if (stage == timing::kPutDp || (stage == timing::kPutDx && (x & timing::kJointDp))) dp[slot] = true;
        if (stage == timing::kPutDx) dx[slot] = true;
        if (stage == timing::kPutDw1) ++returned[slot];
    }
};
std::vector<unsigned> weights;
void send_weight(const KernelArgs&, const Workspace&, unsigned j, unsigned part, CommTimer&) {
    weights.push_back(2 * j + part);
}
void dispatch(const KernelArgs& a, const Workspace& w, const Expert& e, unsigned b, CommTimer& timer, bool early=false) {
    assert(!pipe_live);
    if (e.blocks > 1) {
        assert(early == !e.replica && !e.block[b].arrived);
        if (early) {
            Expert rep(a,w,e.slot+e.local);
            assert(!timer.dx[rep.slot] && !timer.dp[rep.slot]);
            for (unsigned i = 0; i < rep.blocks; ++i)
                assert(rep.block[i].dx == kDxShards && rep.block[i].dp);
        } else std::fill_n(e.dw_done, 6*e.q*e.j, 1u);
        e.block[b].arrived = e.workers;
        e.block[b].dx = kDxShards;
        // Hold the first reduction until dW starts to exercise drain on GetPair.
        e.block[b].dp = !e.replica || b != 0;
        if (inject_joint && !e.replica && b+1<e.blocks) {
            const unsigned bit=1u<<(block_idx&15);
            e.block[b].row_claim[block_idx/16]=bit;
            e.block[b].row_sent[block_idx/16]=bit|(bit<<16);
        }
        if (stall_joint && !e.replica && b+1==e.blocks)
            e.block[b].row_claim[block_idx/16]=1u<<(block_idx&15);
        timer.end(timing::kGetPair,e.slot,b | (early ? timing::kCastOpen : 0),e.count(b));
        return;
    }
    assert(!early);
    assert(b == 0 && !e.block[b].arrived);
    if (!e.replica) {
        const auto rep = e.slot + e.local;
        assert(timer.dp[rep] && timer.dx[rep]);
        assert(Expert(a, w, rep).block[0].packed == unsigned(block_idx < kPackShards));
        // Replica 1 receives its final dX shard during the first dW1 return.
        // All other homes can open with both dW1 windows still outstanding.
        if (a.config.num_ranks == 2) assert(timer.returned[rep] == (e.slot == 1 ? 1u : 0u));
    }
    const bool delayed = e.slot == e.local + 1 && e.h == B;
    e.block[b].arrived = e.workers - delayed;
    e.block[b].dx = kDxShards - delayed;
    e.block[b].dp = 1;
    if (e.replica) std::fill_n(e.dw_done, 6 * e.q * e.j, 1u);
    timer.end(timing::kGetPair, e.slot, b, e.count(b));
}
template<bool Timed = true, typename Clock = void>
uint32_t send(const KernelArgs& a, const Workspace& w, const Expert& e, unsigned part, unsigned i,
          unsigned, unsigned shift, unsigned* next, bool joint = false, Clock* = nullptr) {
    if (next) {
        assert((part == kDw1 || part == kDw2) && shift == 2 && e.replica && (*next != 2) == pipe_live);
        *next = 1;
        pipe_live = true;
    } else assert(!pipe_live);
    if (joint) assert(part == kDx && e.block[i].dp && e.block[i].dx == kDxShards);
    if (shift) {
        assert(shift == 2 && e.replica);
        if (e.blocks > 1 && part == kDw2) e.block[0].dp = 1;
        return 0;
    }
    if (e.slot == e.local && part == kDw2 && i == 0)
        Expert(a, w, e.local + 1).block[0].arrived = e.workers;
    if (e.slot == e.local + 1 && part == kDw1 && i == 0)
        e.block[0].dx = kDxShards;
    return 0;
}
unsigned idle_scans;
bool force_timeout;
bool expired(const KernelArgs&, const Workspace&, uint64_t) {
    assert(idle_scans);
    --idle_scans;
    return force_timeout;
}
// RETURNS
// COMMUNICATE
namespace cce { unsigned dim3(unsigned n) { return n; } }
constexpr int vf_reduce_dp = 0;
template<int Fn, typename... T> void asc_vf_call(T...) { assert(false); }
template<typename... T> void reduce_dp_rows(T...) { assert(false); }
template<typename... T> void cast_dx(T...) { assert(false); }
template<bool Grad, typename... T> void stripe(T...) { assert(false); }
// VECTOR_QUEUE
// COMPUTE
}

void check_pack_lanes(unsigned rows, unsigned workers, bool saved, bool replica, unsigned ranks) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = H;
    c.intermediate_hidden = B;
    c.num_local_experts = 1;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = rows;
    c.num_aic = workers;
    c.num_ranks = ranks;
    a.gate = saved ? 512 : 0;
    a.dw1 = a.dw2 = 512;
    Workspace w(a);
    std::vector<uint32_t> controls(w.arena.control_bytes / 4);
    std::vector<uint32_t> starts((w.weight_ready.offset - w.expert_start.offset) / 4 + 2);
    starts[1] = replica ? 0u : rows;
    starts[2] = rows;
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(starts.data()) - w.expert_start.offset;
    w.replica_request.store(a.local_base(), 1u, 0);
    Expert e(a, w, replica);
    const bool enabled = saved && workers >= 8 && ranks > 1 && rows >= 2 * B;
    assert(help_pack(a, e) == enabled);
    for (unsigned round = 0; round < 3; ++round) {
        std::fill(controls.begin(), controls.end(), 0u);
        for (unsigned b = 0; b < e.blocks; ++b) e.block[b].arrived = workers - (b == 0);
        std::set<std::pair<unsigned, unsigned>> seen;
        for (block_idx = 0; block_idx < workers; ++block_idx) {
            Returns q{};
            assert(!q.complete(a, w, e));
            Window other;
            if (enabled) other.split(rows / B * kPackShards, workers);
            CommTimer t[2];
            auto issue = [&](unsigned lane) {
                sub_block = lane;
                return lane ? issue_routed_input(other, a, w, e, t[1]) : q.issue_input(a, w, e, t[0]);
            };
            unsigned order = round == 2 ? block_idx % 2 : round;
            e.block[0].arrived = workers - 1;
            issue(order);
            issue(1 - order);
            for (auto& log : t) for (auto [x, y] : log.coords)
                assert((x & ~(timing::kPanelSimd | timing::kPackAssist)) != 0);
            e.block[0].arrived = workers;
            for (unsigned lane : {order, 1 - order}) {
                while ((lane ? other : q.inputs).bits) issue(lane);
                auto& log = t[lane];
                const unsigned stride = saved ? 3 : 4;
                assert(log.events.size() % stride == 0);
                for (unsigned i = 0; i < log.events.size(); i += stride) {
                    auto [x, shard] = log.coords[i];
                    const unsigned b = x & ~(timing::kPanelSimd | timing::kPackAssist);
                    assert(b < e.blocks && (b * kPackShards + shard) % workers == block_idx);
                    assert(!lane || (enabled && b < rows / B));
                    assert(seen.emplace(b, shard).second);
                    assert(log.events[i].first == timing::kPackDy);
                    for (unsigned k = i; k < i + stride; ++k) {
                        assert(bool(log.coords[k].first & timing::kPackAssist) == bool(lane));
                        assert(log.coords[k].second == shard);
                    }
                }
            }
            assert(!q.can_open_home());
        }
        assert(seen.size() == e.blocks * kPackShards && e.state->input == e.blocks);
        for (unsigned b = 0; b < e.blocks; ++b) {
            assert(e.block[b].packed == kPackShards);
            for (auto n : e.block[b].claimed) assert(n == (enabled && b < rows / B ? 2u : 0u));
        }
    }
    if (replica && enabled && rows == 8 * B && workers == 32) {
        // AIV1 has claimed (0,0) but has not finished its writes. AIV0 must
        // drop the duplicate without publishing the eighth completion.
        std::fill(controls.begin(), controls.end(), 0u);
        block_idx = sub_block = 0;
        e.block[0].arrived = workers;
        e.block[0].packed = kPackShards - 1;
        e.block[0].claimed[0] = 1;
        e.state->packed2 = workers;
        Returns r{};
        assert(!r.complete(a, w, e));
        CommTimer t;
        assert(!r.issue_input(a, w, e, t) && t.events.empty() && !r.can_open_home());
        assert(e.block[0].packed == kPackShards - 1 && e.state->input == 0);
        CubeQueue cube;
        Tile tile{};
        bool done = false;
        assert(!cube.pick(e, tile, done) && !done);
        sub_block = 1;
        pack_input(a, w, e, 0, 0, t);
        assert(e.block[0].packed == kPackShards && e.state->input == 1);
        assert(cube.pick(e, tile, done) && tile.op == Op::C3 && tile.m == 0);
    }
    // On core 31 the four-block slot has no activation, dP or dX work.
    // Exercise the real second pass after W2 and W1 have both issued.
    if (enabled && rows == 4 * B && workers == 32) {
        for (unsigned i = 0; i < 2; ++i) w.weight_ready.store(a.local_base(),1,i);
        std::fill(controls.begin(), controls.end(), 0u);
        for (unsigned b = 0; b < e.blocks; ++b) e.block[b].arrived = workers;
        e.state->pairs = e.blocks;
        CommTimer t;
        block_idx = 31;
        sub_block = 1;
        idle_scans = 1;
        compute<VectorQueue>(a, w, t);
        assert(idle_scans == 0 && t.events.size() == 5);
        assert(t.events[0].first == timing::kPackW2 && t.events[1].first == timing::kPackW1);
        assert(t.events[2].first == timing::kPackDy && (t.coords[2].first & timing::kPackAssist));
        assert(e.block[3].packed == 1);
        // On a fresh pass the input is already taken. Three ready full
        // blocks drain even after vector completion, the fourth never waits.
        std::fill(controls.begin(), controls.end(), 0u);
        for (unsigned b = 0; b < e.blocks; ++b) {
            e.block[b].arrived = workers;
            e.block[b].dx = kDxShards - (b == 1);
        }
        e.block[3].claimed[7] = 1;
        e.state->pairs = e.blocks;
        CommTimer late;
        idle_scans = 2;
        compute<VectorQueue>(a,w,late);
        assert(late.events.size() == 5);
        for (unsigned i = 2; i < 5; ++i) {
            assert(late.events[i].first == timing::kPutDx);
            assert(late.events[i].second == unsigned(replica));
            assert(late.coords[i].first == (timing::kDxAssist | (i == 2 ? 0 : i-1)));
        }
        assert(!e.block[1].row_claim[1]);
    }
    sub_block = 0;
}

struct SampleTimer : CommTimer {
    static constexpr bool kEnabled = true;
    void end(unsigned stage, unsigned slot, unsigned x = 0, unsigned y = 0) {
        if (stage>=timing::kAckEarly && stage<=timing::kAckEarlySkip) {
            events.emplace_back(stage,slot);
            coords.emplace_back(x,y);
        } else CommTimer::end(stage,slot,x,y);
    }
};

struct { unsigned x; } threadIdx;
// CLEAR_BODY

void check_home_ack(unsigned rows, unsigned workers, bool saved) {
    KernelArgs a{};
    auto& c=a.config;
    c.num_aic=workers;
    c.num_local_experts=1;
    c.num_ranks=4;
    c.hidden=2048;
    c.intermediate_hidden=1024;
    c.num_rows=c.num_tokens=c.num_max_tokens_per_rank=rows;
    a.gate=saved ? 512 : 0;
    Workspace w(a);
    unsigned starts[]={0,rows,rows};
    a.peers[0]=uint64_t(starts)-w.expert_start.offset;
    std::vector<unsigned> controls(w.arena.control_bytes/4,~0u);
    a.scratch=uint64_t(controls.data());
    Expert e(a,w,0);
    for (unsigned generation=0;generation<3;++generation) {
        for (unsigned core=0;core<workers;++core)
            for (threadIdx.x=0;threadIdx.x<256;++threadIdx.x)
                vf_clear_queues(controls.data(),controls.size(),core,workers);
        for (block_idx=0;block_idx<workers;++block_idx) {
            Returns home{};
            home.initialized=true;
            home.jobs[kDx].init(e.blocks);
            home.jobs[kDp].init(e.blocks);
            const bool eligible=help_dx(a,e) && rows%B==0 && e.blocks<=32;
            unsigned done=0, mask=0;
            SampleTimer t;
            assert(!ack_homes(a,w,t,&home,0,1,done,false));
            assert(!done && t.events[0].first==(eligible?timing::kAckEarly:timing::kAckEarlySkip));
            if (!eligible) {
                assert(!ack_homes(a,w,t,&home,0,1,done,true));
                assert(t.events[1].first==timing::kAckSkip && t.coords[1]==std::make_pair(e.blocks,e.blocks));
                continue;
            }
            assert(!t.coords.front().second);
            std::vector<unsigned> claims;
            for (unsigned b=0;b<e.blocks;++b) {
                RowStripe s(e,b);
                assert(!(*s.sent & (s.dx|s.dp)));
                *s.claimed |= s.dx;
                unsigned mode=generation==2 ? 0 : (b+block_idx+generation)%4;
                if (mode==0) { *s.sent |= s.dx | s.dp; mask |= 1u<<b; }
                if (mode==1) *s.sent |= s.dx;
                if (mode==2) *s.claimed |= s.dp;
                claims.push_back(*s.claimed);
            }
            assert(!ack_homes(a,w,t,&home,0,1,done,false) && !done);
            assert(t.coords.back()==std::make_pair(all(e.blocks),mask));
            assert(ack_homes(a,w,t,&home,0,1,done,true)==bool(mask));
            assert(done==(mask==all(e.blocks)?2u:0u));
            assert(home.jobs[kDx].bits==(all(e.blocks)^mask) && home.jobs[kDp].bits==home.jobs[kDx].bits);
            assert(!ack_homes(a,w,t,&home,0,1,done,true));
            unsigned individual=0;
            for (unsigned b=0;b<e.blocks;++b) {
                RowStripe s(e,b);
                assert(*s.claimed==claims[b]);
                e.block[b].dp=1;
                e.block[b].dx=kDxShards;
                if (!(*s.sent & s.dx)) *s.sent |= s.dx | s.dp;
                if (!(*s.sent & s.dp)) ++individual;
            }
            unsigned budget=0;
            CommTimer fallback;
            while (!home.can_open_home()) assert(home.issue_return(a,w,e,fallback,0,budget));
            assert(fallback.events.size()==individual);
            for (auto task:fallback.events) assert(task.first==timing::kPutDp);
        }
    }
    block_idx=0;
}

void check_dx_contention(unsigned blocks=512) {
    KernelArgs a{};
    auto& c = a.config;
    c.num_aic = 32;
    c.num_local_experts = 1;
    c.num_ranks = 8;
    c.hidden = H;
    c.intermediate_hidden = B;
    c.num_rows = blocks * B;
    a.gate = 512;
    Workspace w(a);
    std::vector<unsigned> controls(w.arena.control_bytes/4);
    unsigned starts[] = {0, c.num_rows, c.num_rows};
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(starts) - w.expert_start.offset;
    Expert e(a,w,0);
    for (unsigned b = 0; b < e.blocks; ++b) {
        e.block[b].dx = kDxShards;
        e.block[b].dp = 1;
    }
    std::vector<unsigned> wins[2] = {std::vector<unsigned>(e.blocks),std::vector<unsigned>(e.blocks)};
    std::atomic<bool> start{false};
    std::vector<std::thread> lanes;
    for (unsigned i = 0; i < 64; ++i) lanes.emplace_back([&,i] {
        block_idx = i/2;
        CommTimer t;
        while (!start.load()) std::this_thread::yield();
        if (i % 2) {
            Window help{};
            help.init(e.blocks);
            while (help.bits) assist_dx(help,a,w,e,t);
        } else {
            Returns q{};
            unsigned diverted = 1;
            assert(!q.complete(a,w,e));
            q.inputs.init(0);
            unsigned done=0;
            if (kHomeAck) ack_homes(a,w,t,&q,0,1,done,true);
            assert(!done || q.can_open_home());
            while (!q.complete(a,w,e)) {
                assert(!q.can_open_home());
                if (!q.issue_return(a,w,e,t,0,diverted)) std::this_thread::yield();
            }
            assert(q.can_open_home() && diverted == 1);
        }
        for (unsigned j = 0; j < t.events.size(); ++j) {
            const auto [x,n] = t.coords[j];
            const unsigned b = x & ~(timing::kJointDp | timing::kDxAssist);
            assert(t.events[j].first == timing::kPutDx && n == B && b < e.blocks);
            assert((x & timing::kJointDp) && bool(x & timing::kDxAssist) == bool(i%2));
            assert(!(asc_atomic_or(&wins[i%2][b],1u << block_idx) & (1u << block_idx)));
        }
    });
    start.store(true);
    for (auto& lane : lanes) lane.join();
    for (unsigned b = 0; b < e.blocks; ++b) {
        assert(e.block[b].row_sent[0] == ~0u && e.block[b].row_sent[1] == ~0u);
        assert((wins[0][b] ^ wins[1][b]) == ~0u);
    }
}

void check_dx_lanes(unsigned rows, unsigned workers, bool saved, bool replica, unsigned ranks) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = H;
    c.intermediate_hidden = B;
    c.num_local_experts = 1;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = rows;
    c.num_aic = workers;
    c.num_ranks = ranks;
    a.gate = saved ? 512 : 0;
    a.dw1 = a.dw2 = 512;
    Workspace w(a);
    std::vector<unsigned> controls(w.arena.control_bytes / 4);
    unsigned starts[] = {0, replica ? 0u : rows, rows};
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(starts) - w.expert_start.offset;
    Expert e(a,w,replica);
    bool enabled = saved && ranks > 1 && workers >= 8 && workers <= 32 && rows >= 2*B;
    assert(help_dx(a,e) == enabled);
    assert(e.stream_dx(e.blocks-1)==(workers<=32 && rows%B==0));
    if (e.stream_dx(0)) {
        auto flags=e.done(0)+3*e.j;
        sub_block=1;
        for (block_idx=0;block_idx<kDxShards;++block_idx) {
            VectorQueue q{};
            q.initialized=q.w1=q.w2=true;
            q.dx.split(kDxShards,e.workers);
            bool finished=false;
            CommTimer t;
            std::fill_n(flags,e.q,1u);
            flags[e.q-1]=0;
            assert(!q.issue(a,w,e,finished,t) && !finished && e.block[0].dx==block_idx);
            flags[e.q-1]=1;
            assert(q.issue(a,w,e,finished,t) && e.block[0].dx==block_idx+1);
            assert(t.events.size()==1 && t.events[0].first==timing::kDxReady);
            assert(t.coords[0].second==block_idx && !e.block[0].row_sent[0] && !e.block[0].row_sent[1]);
        }
        sub_block=0;
        std::fill(controls.begin(),controls.end(),0u);
    }
    if (enabled && replica && rows % B == 0 && e.blocks <= 32) {
        Returns probe{};
        probe.initialized = true;
        probe.dw_shift = 2;
        probe.jobs[kDx].init(e.blocks);
        probe.jobs[kDp].init(e.blocks);
        for (unsigned b = 0; b < e.blocks; ++b) {
            e.block[b].dx = kDxShards;
            e.block[b].dp = 1;
        }
        assert(probe.casts_ready(a,e) && !probe.can_open_home() && !probe.complete(a,w,e));
        for (unsigned b = 0; b < e.blocks; ++b) {
            e.block[b].dx--;
            assert(!probe.casts_ready(a,e));
            e.block[b].dx++;
            e.block[b].dp = 0;
            assert(!probe.casts_ready(a,e));
            e.block[b].dp = 1;
        }
        probe.inputs.init(1);
        assert(!probe.casts_ready(a,e));
        probe.inputs.pop(1);
        // Early admission releases the weights only. Neither stripe can
        // retire while the sibling still owns the unfinished dX write.
        block_idx = workers-1;
        RowStripe pending(e,0);
        asc_atomic_or(pending.claimed,pending.dx);
        unsigned budget = 0;
        CommTimer t;
        assert(probe.casts_ready(a,e));
        while (probe.issue_return(a,w,e,t,0,budget)) assert(!probe.complete(a,w,e));
        assert(probe.jobs[kDx].bits == 1 && probe.jobs[kDp].bits == 1);
        assert(probe.casts_ready(a,e) && !probe.can_open_home());
        sub_block = 1;
        pending.put_dx(a,w,e,0,true,true,t);
        sub_block = 0;
        assert(probe.issue_return(a,w,e,t,0,budget));
        assert(probe.complete(a,w,e) && probe.can_open_home() && !probe.casts_ready(a,e));
        assert(t.events.size() == e.blocks);
        for (auto [x,n] : t.coords) assert(n == B && (x & timing::kJointDp));
    }
    unsigned seed = 17;
    for (unsigned trial = 0; trial < 12; ++trial) {
        std::fill(controls.begin(), controls.end(), 0u);
        std::vector<unsigned> seen(rows);
        for (block_idx = 0; block_idx < workers; ++block_idx) {
            Window helper{};
            if (enabled) helper.init(rows/B);
            Returns r{};
            r.initialized = true;
            r.jobs[kDx].init(e.blocks);
            CommTimer logs[2];
            unsigned budget = 1;
            for (unsigned b = 0; b < e.blocks; ++b) e.block[b].dx = kDxShards-1;
            for (unsigned step = 0; step < 10*e.blocks && !r.complete(a, w, e); ++step) {
                if (step < e.blocks) e.block[e.blocks-1-step].dx = kDxShards;
                seed = seed*1664525u + 1013904223u;
                sub_block = trial == 0 || step >= 3*e.blocks ? 0 : trial == 1 ? 1 : seed >> 31;
                if (sub_block) assist_dx(helper,a,w,e,logs[1]);
                else r.issue_return(a,w,e,logs[0],0,budget);
                assert(budget == 1 && r.can_open_home() == r.complete(a, w, e));
            }
            assert(r.complete(a, w, e));
            sub_block = 1;
            while (helper.bits) assert(!assist_dx(helper,a,w,e,logs[1]));
            assert(logs[0].events.size()+logs[1].events.size() == e.blocks);
            if (!enabled || !trial) assert(logs[1].events.empty());
            if (enabled && trial == 1) assert(logs[1].events.size() == rows/B);
            std::set<unsigned> unique;
            for (unsigned lane : {0u,1u}) for (auto [coord,n] : logs[lane].coords) {
                unsigned b = coord & ~timing::kDxAssist;
                assert(bool(coord & timing::kDxAssist) == bool(lane));
                assert(b < e.blocks && unique.insert(b).second && n == e.count(b));
                if (lane) {
                    RowStripe stripe(e,b);
                    assert(n == B && (*stripe.sent & stripe.dx) && !(*stripe.sent & stripe.dp));
                }
                for (unsigned i = block_idx; i < n; i += workers) ++seen[b*B+i];
            }
        }
        for (auto hits : seen) assert(hits == 1);
    }
    if (enabled) {
        // A delayed AIV1 never authorizes a duplicate or an early AIV0 exit.
        block_idx = workers-1;
        sub_block = 0;
        RowStripe stripe(e,0);
        *stripe.claimed = *stripe.sent = 0;
        Returns r{};
        r.initialized = true;
        r.jobs[kDx].init(1);
        CommTimer t;
        unsigned budget = 0;
        assert(!asc_atomic_or(stripe.claimed,stripe.dx));
        for (unsigned i = 0; i < 128; ++i) {
            assert(!r.issue_return(a,w,e,t,0,budget));
            assert(!r.can_open_home() && !r.complete(a, w, e));
        }
        // A different core's completion cannot release this stripe.
        asc_atomic_or(stripe.sent,stripe.dx == 1 ? 2u : 1u);
        assert(!r.issue_return(a,w,e,t,0,budget) && !r.can_open_home());
        if (replica) {
            r.inputs.init(1);
            r.jobs[kDp].init(1);
            r.jobs[kDw1].init(1);
            r.jobs[kDw2].init(1);
        }
        asc_atomic_or(stripe.sent,stripe.dx);
        assert(r.issue_return(a,w,e,t,0,budget) && t.events.empty());
        if (replica) {
            assert(!r.can_open_home());
            r.inputs.pop(1);
            assert(!r.can_open_home());
            e.block[0].dp = 1;
            assert(r.issue_return(a,w,e,t,0,budget) && t.dp[e.slot]);
            assert(r.can_open_home() && !r.complete(a, w, e));
            std::fill_n(e.dw_done,e.q,1u);
            assert(r.issue_return(a,w,e,t,0,budget) && !r.complete(a, w, e));
            std::fill_n(e.dw_done+2*e.j*e.q,2*e.j,1u);
            assert(r.issue_return(a,w,e,t,0,budget));
        }
        assert(r.complete(a, w, e));
        // AIV0 cannot issue a standalone dP until the in-flight owner
        // confirms which results it actually sent.
        for (bool joint : {false,true}) {
            *stripe.claimed = stripe.dx;
            *stripe.sent = 0;
            e.block[0].dp = 1;
            Returns q{};
            q.initialized = true;
            q.jobs[kDx].init(1);
            q.jobs[kDp].init(1);
            CommTimer log;
            DwPipe held{1};
            pipe_live = true;
            for (unsigned n = 0; n < 32; ++n)
                assert(!q.issue_return(a,w,e,log,0,budget,&held) && !q.can_open_home() && log.events.empty() && pipe_live);
            asc_atomic_or(stripe.sent,stripe.dx | (joint ? stripe.dp : 0));
            assert(q.issue_return(a,w,e,log,0,budget,&held) && q.can_open_home() && q.complete(a,w,e));
            assert(log.events.size() == !joint && log.dp[e.slot] == !joint);
            assert(pipe_live == joint && held.next == (joint ? 1u : 2u));
            held.drain();
        }
        // AIV1 can finish a dP result beyond AIV0's current sliding window.
        if (e.blocks > 32) {
            RowStripe later(e,32);
            *later.claimed = *later.sent = 0;
            e.block[0].dp = 0;
            e.block[32].dp = 1;
            Returns q{};
            q.initialized = true;
            q.jobs[kDp].init(33);
            q.jobs[kDx].init(33);
            q.jobs[kDx].start = 32;
            q.jobs[kDx].bits = 1;
            Window helper = q.jobs[kDx];
            CommTimer log;
            sub_block = 1;
            assert(assist_dx(helper,a,w,e,log));
            sub_block = 0;
            assert(q.issue_return(a,w,e,log,0,budget) && !q.jobs[kDx].bits && !q.can_open_home());
            while (!q.jobs[kDp].start) q.jobs[kDp].pop(q.jobs[kDp].bits);
            assert(q.issue_return(a,w,e,log,0,budget) && q.complete(a,w,e));
            assert(log.events.size() == 1 && (log.coords.front().first & timing::kJointDp));
        }
    }
    sub_block = 0;
}

void check_peer_rotation(unsigned count, bool single_owner = false) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = 3584;
    c.intermediate_hidden = 1792;
    c.num_local_experts = 8;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = count * B;
    c.num_aic = 32;
    c.num_ranks = 8;
    Workspace w(a);
    std::vector<uint32_t> controls(w.arena.control_bytes / 4);
    std::vector<uint32_t> meta((w.return_slot.offset - w.expert_start.offset) / 4);
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(meta.data()) - w.expert_start.offset;
    for (unsigned j = 0; j <= 8; ++j) meta[8 + j] = std::min(j, count) * B;
    Expert e(a, w, 8);
    const unsigned stride = 2 * e.j * e.q;
    for (unsigned part : {kDw2, kDw1}) {
        const unsigned n = (part == kDw2 ? e.width : e.h) / 128;
        const unsigned cols = part == kDw2 ? e.q : 2 * e.j;
        const unsigned base = part == kDw2 ? 0 : stride;
        const unsigned stage = part == kDw2 ? timing::kPutDw2 : timing::kPutDw1;
        std::set<std::tuple<unsigned, unsigned, unsigned>> chunks;
        for (block_idx = 0; block_idx < 32; ++block_idx) {
            Returns q[8]{};
            for (unsigned j = 0; j < count; ++j) {
                q[j].initialized = true;
                q[j].dw_peer = single_owner ? 7 : 7 - j % 7;
                q[j].jobs[part].init(n);
                std::fill_n(Expert(a, w, 8 + j).dw_done + base, n * cols, 1u);
            }
            unsigned offset = block_idx % 4;
            if (offset >= count) offset = block_idx % 2;
            if (single_owner) offset = 0;
            unsigned probe = offset ? offset : 1;
            Expert other(a, w, 8 + probe);
            CommTimer timer;
            uint32_t diverted = 0, pending_dw = all(count);
            auto issue = [&] {
                auto sent = q[0].issue_return(a, w, e, timer, count-1, diverted, nullptr, &pending_dw);
                for (unsigned k=1;k<count;++k) assert(bool(pending_dw & (1u<<k))==q[k].has_dw());
                return sent;
            };
            // The alternate must not promote an unready primary or skip
            // a missing column. Equal owners and pending packs also fall back.
            std::fill_n(e.dw_done + base, n * cols, 0u);
            assert(!issue() && timer.events.empty());
            std::fill_n(e.dw_done + base, n * cols, 1u);
            other.dw_done[base + cols - 1] = 0;
            assert(issue() && !diverted);
            other.dw_done[base + cols - 1] = 1;
            q[probe].dw_peer = 7;
            assert(issue() && !diverted);
            q[probe].dw_peer = single_owner ? 7 : 7 - probe;
            q[probe].inputs.init(1);
            assert(issue() && !diverted);
            q[probe].inputs.pop(1);
            assert(issue() && diverted == bool(offset));
            assert(timer.events.back().second == 8 + offset);
            // The second candidate lacks one column. Serve the primary
            // immediately and start a fresh two-alternate budget.
            other.dw_done[base + 2 * cols - 1] = 0;
            assert(issue() && !diverted && timer.events.back().second == 8);
            other.dw_done[base + 2 * cols - 1] = 1;
            for (unsigned pick = 1; pick <= 2; ++pick) {
                assert(issue() && diverted == (offset ? pick : 0));
                assert(timer.events.back().second == 8 + offset);
                if (offset) assert(timer.coords.back().first == pick);
            }
            assert(issue() && !diverted && timer.events.back().second == 8);
            for (unsigned j = 0; j < count; ++j) {
                Expert current(a, w, 8 + j);
                while (q[j].jobs[part].bits) {
                    const unsigned before = diverted;
                    assert(q[j].issue_return(a, w, current, timer, count - 1 - j, diverted,nullptr,&pending_dw));
                    for (unsigned k=j+1;k<count;++k) assert(bool(pending_dw & (1u<<k))==q[k].has_dw());
                    const bool primary = timer.events.back().second == 8 + j;
                    assert(diverted == (primary ? 0 : before + 1) && diverted <= 2);
                    assert(!single_owner || primary);
                    assert(timer.events.size() <= count * n);
                }
            }
            assert(timer.events.size() == count * n);
            for (unsigned i = 0; i < count * n; ++i) {
                auto [kind, slot] = timer.events[i];
                auto [window, rows] = timer.coords[i];
                assert(kind == stage && slot >= 8 && slot < 8 + count && window < n);
                assert(rows == (timing::kDwRoute | 128 | ((single_owner ? 7 : 7 - (slot - 8) % 7) << 8)));
                // Reconstruct the unchanged 32 KiB physical stripe mapping.
                for (unsigned chunk = block_idx; chunk < 56; chunk += 32)
                    assert(chunks.emplace(slot, window, chunk).second);
            }
        }
        assert(chunks.size() == count * n * 56);
    }
}

void check_pipe_probes() {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = H;
    c.intermediate_hidden = I;
    c.num_aic = 32;
    c.num_local_experts = 1;
    c.num_ranks = 8;
    c.num_rows = 8 * B;
    a.gate = 512;
    Workspace w(a);
    std::vector<unsigned> controls(w.arena.control_bytes / 4);
    std::vector<unsigned> meta((w.return_slot.offset - w.expert_start.offset) / 4);
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(meta.data()) - w.expert_start.offset;
    meta[2] = c.num_rows;
    w.replica_request.store(a.local_base(), 2u, 0);
    Expert e(a,w,1);
    std::fill_n(e.dw_done,6*e.j*e.q,1u);
    block_idx = sub_block = 0;
    Returns q{};
    assert(!q.complete(a,w,e) && q.inputs.bits == 3);
    CommTimer t;
    DwPipe pipe;
    unsigned budget = 0;
    auto send_dw = [&](bool continued) {
        assert(q.issue_return(a,w,e,t,0,budget,&pipe) && pipe_live);
        assert(t.events.back().first == timing::kPutDw2);
        assert(bool(t.coords.back().second & timing::kDwContinue) == continued);
    };
    send_dw(false);
    // Core 0 has two candidate packs, neither arrived.
    assert(!q.issue_input(a,w,e,t,&pipe) && pipe_live && q.inputs.bits == 3);
    send_dw(true);
    // AIV1 won the first one. Skipping it must not consume a DMA credit.
    e.block[0].arrived = e.workers;
    e.block[0].claimed[0] = 1;
    assert(!q.issue_input(a,w,e,t,&pipe) && pipe_live && q.inputs.bits == 2);
    assert(t.events.size() == 2 && !e.block[0].packed);
    send_dw(true);
    // AIV0 actually packs block four, then starts a fresh dW chain.
    e.block[4].arrived = e.workers;
    assert(q.issue_input(a,w,e,t,&pipe) && !pipe_live && !q.inputs.bits);
    assert(t.events.size() == 6 && t.events[3].first == timing::kPackDy && e.block[4].packed == 1);
    send_dw(false);
    pipe.drain();
}

// The budget follows the worker, even if dP/dX intervene and the next
// eligible weight part changes. Use monotonically arriving done flags.
void check_mixed_returns() {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = c.intermediate_hidden = B;
    c.num_local_experts = 2;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = 2 * B;
    c.num_aic = 32;
    c.num_ranks = 3;
    Workspace w(a);
    std::vector<uint32_t> controls(w.arena.control_bytes / 4);
    std::vector<uint32_t> meta((w.return_slot.offset - w.expert_start.offset) / 4);
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(meta.data()) - w.expert_start.offset;
    meta[3] = B;
    meta[4] = 2 * B;
    w.replica_request.store(a.local_base(), 3u, 0);
    w.replica_request.store(a.local_base(), 6u, 1);
    block_idx = 1;
    Expert primary(a, w, 2), next(a, w, 3);
    Returns q[2]{};
    assert(!q[0].complete(a, w, primary) && !q[1].complete(a, w, next));
    q[0].inputs.pop(1);
    q[1].inputs.pop(1);
    std::fill_n(primary.dw_done + 2, 4, 1u);
    std::fill_n(next.dw_done, 6, 1u);
    CommTimer timer;
    uint32_t diverted = 0;
    auto expect = [&](unsigned stage, unsigned slot, unsigned budget) {
        assert(q[0].issue_return(a, w, primary, timer, 1, diverted));
        assert(timer.events.back() == std::make_pair(stage, slot) && diverted == budget);
    };
    expect(timing::kPutDw1, 3, 1);
    primary.block[0].dp = 1;
    primary.block[0].dx = kDxShards;
    expect(timing::kPutDp, 2, 1);
    expect(timing::kPutDx, 2, 1);
    expect(timing::kPutDw1, 3, 2);
    std::fill_n(primary.dw_done, 2, 1u);
    expect(timing::kPutDw2, 2, 0);
    expect(timing::kPutDw2, 3, 1);
}

void check_cast_joint(unsigned workers) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = 2048;
    c.intermediate_hidden = 1024;
    c.num_local_experts = 1;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = 5*B;
    c.num_aic = workers;
    c.num_ranks = 4;
    a.gate = a.dw1 = a.dw2 = 512;
    Workspace w(a);
    std::vector<unsigned> meta((w.return_slot.offset-w.expert_start.offset)/4);
    a.peers[0] = uint64_t(meta.data()) - w.expert_start.offset;
    meta[1] = 3*B;
    meta[2] = 5*B;
    w.replica_request.store(a.local_base(),2,0);
    for (block_idx = 0; block_idx < workers; ++block_idx) {
        std::vector<unsigned> controls(w.arena.control_bytes/4);
        a.scratch = uint64_t(controls.data());
        CommTimer t;
        weights.clear();
        communicate(a,w,t);
        assert(!pipe_live);
        unsigned opens = 0, joint[2]{};
        bool dw_started = false;
        for (unsigned i = 0; i < t.events.size(); ++i) {
            auto [stage,s] = t.events[i];
            const auto x = t.coords[i].first;
            if (stage == timing::kPutDw2) dw_started = true;
            if (stage == timing::kGetPair && !s) {
                assert(dw_started && !joint[1] && x == (timing::kCastOpen | opens));
                ++opens;
            }
            assert(stage != timing::kPutDp);
            if (stage == timing::kPutDx) {
                assert(opens == 3 && x == (timing::kJointDp | joint[s]));
                ++joint[s];
            }
        }
        assert(joint[0] == 3 && joint[1] == 2);
        std::fill(controls.begin(),controls.end(),0u);
        inject_joint=true;
        SampleTimer report;
        communicate(a,w,report);
        inject_joint=false;
        unsigned batches=0, drains=0, fallback=0;
        bool after_dw=false;
        for (unsigned i=0;i<report.events.size();++i) {
            auto [stage,s]=report.events[i];
            if (stage==timing::kAckHome) {
                ++batches;
                after_dw=true;
                assert(report.coords[i]==std::make_pair(7u,3u));
            } else if (stage==timing::kAckDrain) {
                ++drains;
                assert(report.coords[i].first==1);
            } else if (stage==timing::kPutDx && !s) {
                ++fallback;
                assert((report.coords[i].first & 255)==2);
            } else if (stage==timing::kPutDw1 || stage==timing::kPutDw2) assert(!after_dw);
        }
        assert(fallback==1 && batches==kHomeAck && drains==kHomeAck && !pipe_live);
        // A claim without a matching send must time out and drain the same credits.
        std::fill(controls.begin(),controls.end(),0u);
        inject_joint=stall_joint=force_timeout=true;
        idle_scans=1;
        SampleTimer stalled;
        communicate(a,w,stalled);
        assert(!idle_scans && !pipe_live);
        if (kHomeAck) {
            assert(stalled.events.back().first==timing::kAckDrain);
            assert(stalled.coords.back().first>=1 && stalled.coords[stalled.coords.size()-2].second>=1);
        }
        inject_joint=stall_joint=force_timeout=false;
    }
}

// Exercise the real outer progress loop with a full window and a singleton
// tail. The delayed arrival and dX completions come from send() above.
template<class Log> void check_peer_progress(bool grouped) {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = grouped ? 3584 : B;
    c.intermediate_hidden = grouped ? 1792 : B;
    c.num_local_experts = 9;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = 18 * B;
    c.num_aic = 32;
    c.num_ranks = 8;
    a.gate = a.dw1 = a.dw2 = 512;
    Workspace w(a);
    std::vector<uint32_t> meta((w.return_slot.offset - w.expert_start.offset) / 4);
    a.peers[0] = uint64_t(meta.data()) - w.expert_start.offset;
    for (unsigned i = 0; i <= 18; ++i) meta[i] = i * B;
    for (unsigned i = 0; i < 9; ++i)
        w.replica_request.store(a.local_base(), (7 - i % 7) * 9 + i + 1, i);
    unsigned marked = 0;
    for (block_idx = 0; block_idx < 32; ++block_idx) {
        std::vector<uint32_t> controls(w.arena.control_bytes / 4);
        a.scratch = uint64_t(controls.data());
        Log timer;
        weights.clear();
        communicate(a, w, timer);
        assert(!pipe_live);
        assert(weights.size() == 18);
        for (unsigned i = 0; i < 18; ++i)
            assert(weights[i] == 2 * weight_slot(i / 2, block_idx, 9) + i % 2);
        std::set<std::tuple<unsigned, unsigned, unsigned>> sent;
        std::set<std::pair<unsigned, unsigned>> tokens;
        unsigned opened = 0;
        for (unsigned i = 0; i < timer.events.size(); ++i) {
            auto [stage, slot] = timer.events[i];
            if (stage == timing::kGetPair && slot < 8) ++opened;
            if (stage == timing::kPutDx || stage == timing::kPutDp) {
                const unsigned flags = stage == timing::kPutDx && Log::kEnabled ?
                    timing::kDxStream | (MEGAMOEGRAD_DX_STRIDE ? timing::kDxStride : 0u) : 0u;
                assert(timer.coords[i] == std::make_pair(flags, unsigned(B)));
                assert(tokens.emplace(stage, slot).second);
            }
            if (stage != timing::kPutDw1 && stage != timing::kPutDw2) continue;
            auto [x, rows] = timer.coords[i];
            const unsigned peer = 7 - (slot - 9) % 7;
            assert(slot >= 9 && slot < 18);
            assert(bool(rows & timing::kDwQueue) == (Log::kEnabled && kDwQueue && grouped && opened == 8 && slot < 17));
            if (rows & timing::kDwQueue) {
                ++marked;
                rows &= ~((1u << 28) - (1u << 14));
                x &= (1u << 25) - 1;
            }
            assert((rows & ~timing::kDwContinue) == (timing::kDwRoute | 128 | (peer << 8) | (grouped ? timing::kDwGroup : 0)));
            if (rows & timing::kDwContinue) {
                assert(grouped && i);
                const auto prev = timer.events[i-1].first;
                assert(prev == timing::kPutDw1 || prev == timing::kPutDw2);
            }
            assert(sent.emplace(stage, slot, x).second);
        }
        for (unsigned slot = 9; slot < 18; ++slot)
            for (unsigned stage : {timing::kPutDw1, timing::kPutDw2}) {
                const unsigned rows = (stage == timing::kPutDw1 ? c.hidden : c.intermediate_hidden) / 128;
                for (unsigned x = 0; x < rows; ++x)
                    if (!grouped || (7 - (slot - 9) % 7 + 2 * slot + x) % 4 == block_idx % 4)
                        assert(sent.erase({stage, slot, x}) == 1);
            }
        assert(sent.empty() && tokens.size() == 36);
        assert(opened == 8);
        for (unsigned i = 0; i < 18; ++i) {
            assert(timer.dp[i] && timer.dx[i]);
            assert(Expert(a, w, i).block[0].packed == unsigned(block_idx < kPackShards));
        }
    }
    // Some lanes drain their dW before the final home opens.
    assert(bool(marked) == (Log::kEnabled && kDwQueue && grouped));
}

void check_pack_first(unsigned local) {
    block_idx = 0;
    KernelArgs a{};
    auto& c = a.config;
    c.hidden = c.intermediate_hidden = B;
    c.num_local_experts = local;
    c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = 2 * local * B;
    c.num_aic = kPackShards;
    c.num_ranks = 2;
    a.gate = a.dw1 = a.dw2 = 512;
    Workspace w(a);
    std::vector<uint32_t> controls(w.arena.control_bytes / 4);
    std::vector<uint32_t> starts((w.return_slot.offset - w.expert_start.offset) / 4);
    for (unsigned i = 0; i <= 2 * local; ++i) starts[i] = i * B;
    a.scratch = uint64_t(controls.data());
    a.peers[0] = uint64_t(starts.data()) - w.expert_start.offset;
    for (unsigned j = 0; j < local; ++j) w.replica_request.store(a.local_base(), local + j + 1, j);
    CommTimer timer;
    weights.clear();
    communicate(a, w, timer);
    assert(local == a.config.num_local_experts);
    assert(weights.size() == 2 * local);
    for (unsigned i = 0; i < local; ++i) {
        unsigned j = i;
        if (block_idx % 2) {
            if (i % 2) --j;
            else if (i + 1 < local) ++j;
        }
        assert(weights[2*i] == 2*j && weights[2*i+1] == 2*j+1);
    }
    const auto& log = timer.events;
    // Skip the missing stripe in replica 1, then yield to a ready return
    // before replica 3. The first return releases the missing stripe.
    for (unsigned i = 0; i < local; ++i)
        assert(log.at(i) == std::make_pair(unsigned(timing::kGetPair), local+i));
    assert(log.at(local) == std::make_pair(unsigned(timing::kPackDy), local));
    assert(log.at(local+3) == std::make_pair(unsigned(timing::kPackDy), local + 2));
    assert(log.at(local+6) == std::make_pair(unsigned(timing::kPutDw2), local));
    assert(log.at(local+7) == std::make_pair(unsigned(timing::kPackDy), local + 1));
    // Home 0's input overtakes the independent dW1 returns of replica 0.
    auto find_event = [&](unsigned stage, unsigned slot) {
        return std::find(log.begin(), log.end(), std::make_pair(stage, slot));
    };
    assert(find_event(timing::kPutDx, local) < find_event(timing::kPackDy, 0));
    assert(find_event(timing::kPackXTokens, 0) < find_event(timing::kPutDw1, local));
    for (unsigned s = 0; s < 2 * local; ++s) {
        Expert e(a, w, s);
        assert(e.block[0].packed == 1);
        assert(timer.returned[s] == (e.replica ? 2u : 0u));
        std::vector<unsigned> stages;
        for (auto [stage, slot] : log) if (slot == s) stages.push_back(stage);
        std::vector<unsigned> expected{timing::kGetPair, timing::kPackDy, timing::kPackDyTokens, timing::kPackXTokens};
        if (e.replica) expected.insert(expected.end(), {timing::kPutDw2, timing::kPutDw2});
        expected.insert(expected.end(), {timing::kPutDp, timing::kPutDx});
        if (e.replica) expected.insert(expected.end(), {timing::kPutDw1, timing::kPutDw1});
        if (s == local + 1) std::swap(expected[7], expected[8]);
        assert(stages == expected);
    }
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
    check_home_ack(8*B,32,true);
    check_home_ack(32*B,32,true);
    check_home_ack(8*B,13,true);
    check_home_ack(8*B,32,false);
    check_home_ack(4*B+1,16,true);
    check_home_ack(33*B,16,true);
    check_home_ack(8*B,33,true);
    check_dx_contention(32);
    check_dx_contention();
    check_dx_lanes(8*B,32,true,false,8);
    check_dx_lanes(35*B+1,13,true,false,5);
    check_dx_lanes(8*B,32,true,true,8);
    check_dx_lanes(35*B+1,13,true,true,5);
    check_dx_lanes(2*B,32,false,true,8);
    check_dx_lanes(B+1,32,true,true,8);
    check_dx_lanes(2*B,32,false,false,8);
    check_dx_lanes(2*B,33,true,false,8);
    check_dx_lanes(B+1,32,true,false,8);
    check_dx_lanes(2*B,32,true,false,1);
    check_pack_lanes(8 * B, 32, true, true, 8);
    check_pack_lanes(4 * B, 32, true, true, 8);
    check_pack_lanes(4 * B, 32, true, false, 8);
    check_pack_lanes(35 * B + 1, 8, true, true, 2);
    check_pack_lanes(8 * B + 1, 13, true, false, 5);
    check_pack_lanes(8 * B, 32, false, true, 8);
    check_pack_lanes(8 * B, 3, true, true, 8);
    check_pack_lanes(8 * B, 32, true, false, 1);
    for (unsigned n = 1; n <= 33; ++n) {
        for (unsigned core = 0; core < 32; ++core) {
            std::set<unsigned> slots;
            for (unsigned i = 0; i < n; ++i) {
                auto j = weight_slot(i, core, n);
                assert(j < n && j/2 == i/2 && slots.insert(j).second);
                if ((i/2)*2 + 1 < n) assert((i != j) == bool(core % 2));
            }
        }
    }
    for (bool grouped : {false,true}) {
        check_peer_progress<CommTimer>(grouped);
        check_peer_progress<SampleTimer>(grouped);
    }
    for (unsigned workers : {16u,20u,32u}) check_cast_joint(workers);
    check_pipe_probes();
    check_mixed_returns();
    check_peer_rotation(8, true);
    for (unsigned count = 2; count <= 8; ++count) check_peer_rotation(count);
    for (unsigned local : {4u, 8u, 9u}) check_pack_first(local);
    Returns r{};
    assert(r.can_open_home());
    r.jobs[kDw1].init(28);
    r.jobs[kDw2].init(14);
    assert(r.can_open_home());
    for (auto pending : {&r.inputs, &r.jobs[kDp], &r.jobs[kDx]}) {
        pending->init(65);
        for (unsigned n = 0; n < 65; ++n) {
            assert(!r.can_open_home());
            pending->pop(pending->bits);
        }
        assert(r.can_open_home());
    }
    for (unsigned workers : {1u, 4u, 8u, 16u, 32u, 64u})
        for (unsigned sf = 0; sf < 4; ++sf)
            for (bool recompute : {false, true}) check_shared_weights(workers, sf, recompute);
    check_sparse_layout();
    check_shared_weights(32, 0, false, true);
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
    def test_wide_grid_32(self):
        # Run the production picker and retirement code for every routed slot.
        check = CHECK.split("// Keep each pack busy")[0] + """
int main() {
    unsigned counts[32]{};
    for (unsigned slot = 0; slot < 16; ++slot) {
        KernelArgs a{};
        auto& c = a.config;
        c.hidden = 3584;
        c.intermediate_hidden = 1792;
        c.num_local_experts = 8;
        c.num_rows = c.num_tokens = c.num_max_tokens_per_rank = 2048;
        c.num_aic = 32;
        c.num_ranks = 2;
        a.gate = 512;
        a.dw1 = a.dw2 = 512;
        Workspace w(a);
        std::vector<uint32_t> control(w.arena.control_bytes / 4);
        std::vector<uint32_t> starts(17);
        starts[slot + 1] = 2048;
        a.scratch = uint64_t(control.data());
        a.peers[0] = uint64_t(starts.data()) - w.expert_start.offset;
        Expert e(a, w, slot);
        assert(wide_wgrad(e) && e.blocks == 8);
        e.state->input = e.state->us = e.blocks;
        for (unsigned j = 0; j < e.j; ++j) e.filled[j] = e.blocks;
        for (block_idx = 0; block_idx < 32; ++block_idx) {
            CubeQueue queue;
            Tile t{};
            bool done = false;
            while (queue.pick(e, t, done)) {
                assert(t.op == Op::C4 || t.op == Op::C6);
                unsigned offset = t.op == Op::C4 ? 0 : 196;
                assert(t.m % 2 == 0 && t.m < (offset ? 28 : 14) && t.n < 14);
                auto flag = e.dw_done + offset + t.m * 14 + t.n;
                assert(!flag[0] && !flag[14]);
                retire(e, t);
                assert(flag[0] && flag[14]);
                ++counts[block_idx];
            }
        }
        assert(complete(e.dw_done, 588));
    }
    for (auto n : counts) assert(n == 147);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c_api").mkdir()
            (root / "c_api/asc_simd.h").write_text(MOCK)
            exe = root / "wide"
            subprocess.run(["c++", "-std=c++17", "-DMEGAMOEGRAD_QPS=32", "-DMEGAMOEGRAD_WIDE_DW=1",
                            "-DMEGAMOEGRAD_DATA_FLAG=2",
                            "-I", tmp, "-I", ROOT / "csrc", "-x", "c++", "-", "-o", exe],
                           input=check, text=True, check=True)
            subprocess.run([exe], check=True, timeout=15)

    def test_scheduler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c_api").mkdir()
            (root / "c_api/asc_simd.h").write_text(MOCK)
            source = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
            start = source.index("template <typename Timer>\n__aicore__ inline void pack_input(")
            end = source.index("template <bool kDown, typename Timer>\n__aicore__ inline bool pack_weight(")
            pack_input = source[start:end]
            start = end
            pack_weight = source[start : source.index("\n}", start) + 2]
            comm = (ROOT / "csrc/comm/mega_moe_grad.hpp").read_text()
            returns = comm[comm.index("struct RowStripe {") : comm.index("__aicore__ inline bool expired")]
            start = comm.index("template <typename Timer>\n__aicore__ inline void communicate(")
            communicate = comm[start : comm.index("\n}", start) + 2]
            communicate = comm[comm.index("__aicore__ inline uint32_t weight_slot"):start] + communicate
            start = source.index("struct VectorQueue {")
            returns = source[source.index("__aicore__ inline bool help_dx("):start] + returns
            check = CHECK.replace("// RETURNS", returns).replace("// COMMUNICATE", communicate)
            metadata = (ROOT / "csrc/comm/metadata.hpp").read_text()
            pos = metadata.index("void vf_clear_queues(")
            check = check.replace("// CLEAR_BODY", metadata[pos:metadata.index("\n}",pos)+2])
            check = check.replace("// VECTOR_QUEUE", source[start : source.index("\n};", start) + 3])
            kernel = (ROOT / "csrc/mega_moe_grad.hpp").read_text()
            start = kernel.index("template <typename Queue, typename Timer>")
            gemm = (ROOT / "csrc/ascend/gemm.hpp").read_text()
            pos = gemm.index("struct PendingFix {")
            pending = gemm[pos:gemm.index("\n};", pos)+3]
            check = check.replace("// COMPUTE", pending + "\n" + kernel[start : kernel.index("\n}", start) + 2])
            exe = root / "queue"
            for ack, queue in ((0, 1), (1, 1), (1, 0)):
                subprocess.run(
                    ["c++", "-std=c++17", "-pthread", f"-DMEGAMOEGRAD_HOME_ACK={ack}",
                     f"-DMEGAMOEGRAD_DW_QUEUE={queue}",
                     "-I", tmp, "-I", ROOT / "csrc", "-x", "c++", "-", "-o", exe],
                    input=check.replace("// PACK_INPUT", pack_input).replace("// PACK_WEIGHT", pack_weight),
                    text=True,
                    check=True,
                )
                subprocess.run([exe], check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
