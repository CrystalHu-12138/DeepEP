"""CPU replay of EP8 admission with skew, malformed records and late releases."""
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    from .test_pipeline import ROOT, MOCK
except ImportError:
    from test_pipeline import ROOT, MOCK


class Admission(unittest.TestCase):
    def test_skew(self):
        # Each rank seals, enters the gate, then reads / consumes and releases.
        # Gates use >=. An arrival for g+1 may replace g before a slow check.
        def safe(banks):
            seen = set()
            def visit(state):
                if state in seen:
                    return True
                seen.add(state)
                for rank,pc in enumerate(state):
                    gen,phase = divmod(pc,3)
                    if gen==5:
                        continue
                    if phase==1 and min(state)<3*gen+1:
                        continue
                    if phase==2 and any(other>=3*(gen+banks)+1 for other in state):
                        return False
                    nxt = list(state)
                    nxt[rank] += 1
                    if not visit(tuple(nxt)):
                        return False
                return True
            return visit((0,0,0))
        self.assertFalse(safe(1))
        self.assertTrue(safe(2))

    def test_mixed_format_signature(self):
        # uradmitfix21. Model only: a writer with a different format from
        # its owner contributes zero. Infer the mode partition from two
        # observations, then check the six held-out ranks and both halves.
        from fractions import Fraction

        def bf(units, multiplier):
            x = Fraction((8+units)*multiplier,128)
            step = Fraction(2)**(x.numerator.bit_length()-x.denominator.bit_length()-7)
            return float(step*round(x/step))

        def units(rank, token, modes):
            j = token//8%8
            total = 0
            for k in range(1,8):
                p = (rank+token+k)%8
                owner = (p-1-j%7)%8
                if ((modes>>p) ^ (modes>>owner)) & 1:
                    continue
                total += (2 if k==1 else 1) * (1<<((owner+2*j+j//2)%4))
            return total

        first = [1.5234375,2.46875,2.109375,2.34375,2.46875,2.21875,2.34375,3.28125]
        again = [3.625,4.5625,4.6875,4.9375]*2
        modes = [m for m in range(256) if all(bf(units(r,64,m),15)==first[r] for r in (1,3))]
        self.assertEqual(modes,[0x48,0xb7])
        for r in range(8):
            self.assertEqual(bf(units(r,64,modes[0]),15),first[r])
            self.assertEqual(bf(units(r,64,255),15),again[r])
            diff = sum(bf(units(r,t,modes[0]),h)!=bf(units(r,t,255),h)
                       for t in range(64,128) for h in (15,12))
            self.assertEqual(diff*1792*32,7340032)

    def test_records(self):
        src = (ROOT/"csrc/comm/admission.hpp").read_text()
        meta = (ROOT/"csrc/comm/metadata.hpp").read_text()
        start = meta.index("void vf_bind_rows(")
        fold = meta.index("void vf_seal_limit(")
        code = """
#define MEGAMOEGRAD_ADMIT 1
#define MEGAMOEGRAD_URMA 1
#include <scheduler/mega_moe_grad.hpp>
#include <cassert>
#include <cstring>
#include <vector>
using namespace deep_ep::mega_moe_grad;
namespace simd { constexpr unsigned kNumThreads=256; }
struct { unsigned x; } threadIdx;
unsigned peak;
unsigned asc_reduce_max(unsigned x){ return peak=x>peak?x:peak; }
void asc_atomic_min(unsigned* p,unsigned x){ if(x<*p)*p=x; }
struct T { void begin(){} void end(unsigned,int=-2,unsigned=0,unsigned=0){} };
constexpr uint32_t kReleased=32,kStaleConsumer=64;
""" + meta[start:meta.index("\n}",start)+2] + "\n" + meta[fold:meta.index("\n}",fold)+2] + """
void fold(unsigned* data,unsigned n,unsigned* limit){
    peak=0;
    for(unsigned lane=32;lane;--lane){
        threadIdx.x=lane-1;
        vf_seal_limit(data,n,limit);
    }
}
""" + src[:src.index("// Each lane")] + src[
            src.rindex("template",0,src.index("void replay_routes")):src.index("\n}",src.index("void replay_routes"))+2] + """
int main(){
    KernelArgs a{};
    auto& c=a.config;
    c.num_ranks=8; c.num_aic=1; c.num_local_experts=c.num_return_slots=2;
    c.hidden=c.intermediate_hidden=256; c.num_tokens=4; c.num_max_tokens_per_rank=8;
    c.num_topk=2; a.gate=1;
    Workspace w(a);
    std::vector<uint8_t> gm(w.next_offset),scratch(w.arena.control_bytes);
    uint64_t base=uint64_t(gm.data()), prev=1ull<<32;
    a.scratch=uint64_t(scratch.data());
    T t;
    assert(w.arena.temp.offset>=w.arena.control_bytes);
    assert(w.arena.temp.offset+8*8*4<=w.arena.next);
    for(unsigned cap:{1u,3u,31u,32u,33u,97u,4096u}){
        std::vector<unsigned> bits(cap+2,0);
        bits.front()=bits.back()=~0u;
        for(unsigned n=0;n<=cap;++n){
            if(n) bits[n]=1u<<(n%32);
            unsigned limit=~0u;
            fold(bits.data()+1,cap,&limit);
            assert(limit==n);
            if(n && n%19) bits[n]=0;
        }
        unsigned zero=1;
        fold(nullptr,0,&zero);
        assert(!zero);
    }
    assert(w.pair_alt.offset>=w.pair.offset+8*w.pair.stride_bytes);
    for(unsigned p=0;p<8;++p){
        c.rank_idx=p; a.peers[p]=base;
        w.generations.store(base,prev,kReleased);
        w.replica_request.store(base,2*((p+1)%8)+1,0);
        auto s=w.seals.get_ptr(base,0);
        for(auto& x:s->duplicate)x=~0u;
        if(p==7){
            layout::SourceRow rows[]={{0,1,4,0},{0,1,4,0},{0,2,1,0},{0,2,1,0},{0,3,7,0}};
            unsigned visited[64]={},error=0,mask=0;
            for(threadIdx.x=0;threadIdx.x<5;++threadIdx.x)
                vf_bind_rows(rows,nullptr,nullptr,nullptr,&error,5,2,2,8,0,1,visited,8,&mask,s);
            for(unsigned src=0;src<8;++src) fold(visited+src*8,8,&s->limit[src]);
            assert(!error && mask==14 && s->duplicate[1]==4 && s->limit[3]==8);
        }
        seal_routes(a,w,t,prev,0);
        // A fast publisher starts g+1 while g is still awaiting its last reader.
        w.generations.store(base,prev+1,kReleased);
        w.replica_request.store(base,0,0);
        seal_routes(a,w,t,prev+1,1);
        assert(s->epoch==prev+1 && requests(s)[0]==2*((p+1)%8)+1);
        memcpy(w.gathered.get_ptr(base,p),s,w.seals.stride_bytes);
    }
    auto rec=[&](unsigned p){return w.gathered.get_ptr(base,p);};
    auto check=[&](unsigned status,unsigned vote){
        for(c.rank_idx=0;c.rank_idx<8;++c.rank_idx){
            memset(scratch.data(),0,scratch.size());
            replay_routes(a,w,t,prev);
            assert(w.status.load(base)==status && w.owner_vote.load(base,1)==vote);
            if(!status && vote){
                assert(w.return_masks.load(base,2)==(1u<<((c.rank_idx+1)%8)));
                assert(w.return_masks.load(base,1)==((14>>c.rank_idx&1)?128:0));
                assert(w.num_contributors.load(base)==1 && w.return_slot.load(base,0)==0);
            }
        }
    };
    check(layout::kInvalidRoute|layout::kDuplicateRoute,0);
    rec(7)->duplicate[2]=~0u;
    check(layout::kInvalidRoute,0);
    rec(7)->duplicate[1]=~0u; rec(1)->tokens=5; rec(3)->tokens=8;
    check(0,1);
    rec(4)->released=0; check(64,0); rec(4)->released=prev;
    rec(6)->epoch=1; check(64,0); rec(6)->epoch=prev+1;
    rec(5)->error=32; check(32,0); rec(5)->error=0;
    rec(3)->eligible=0; check(0,0); rec(3)->eligible=1;
    requests(rec(3))[1]=1; check(0,0);
    rec(0)->capacity=1; check(layout::kNoReturnSlot,0);
    requests(rec(3))[1]=7; check(layout::kInvalidReplica,0);
    // Every writer visits a different lane of the same token. Repeat it
    // across core stripes, keeping out-of-length duplicates distinct.
    for(unsigned cap:{33u,4096u}){
        std::vector<unsigned> bits(8*cap+2,0);
        bits.front()=bits.back()=123;
        unsigned err=0,dest=0;
        layout::Admission seal{};
        for(auto& v:seal.duplicate) v=~0u;
        std::vector<layout::SourceRow> rows;
        for(unsigned i=0;i<32768;++i) rows.push_back({0,i%8,cap-1,(i/8)%32});
        rows[256]={0,0,1,31}; rows[512]={0,0,1,31};
        rows[768]={0,1,cap,0};
        for(unsigned core=32;core;--core) for(threadIdx.x=0;threadIdx.x<256;++threadIdx.x)
            vf_bind_rows(rows.data(),nullptr,nullptr,nullptr,&err,rows.size(),8,32,8,core-1,32,
                         bits.data()+1,cap,&dest,&seal);
        assert(err==layout::kInvalidRoute && dest==255 && bits.front()==123 && bits.back()==123);
        for(unsigned p=0;p<8;++p){
            fold(bits.data()+1+p*cap,cap,&seal.limit[p]);
            assert(seal.limit[p]==cap && seal.duplicate[p]==(p?cap-1:1));
        }
    }
    // Reuse the production replay across changing layouts and votes.
    // Poison every non-input byte: replay must never rely on old GM state.
    for(unsigned local : {8u,9u}){
        c.num_local_experts=c.num_return_slots=local;
        Workspace v(a);
        gm.resize(v.next_offset);
        scratch.resize(v.arena.control_bytes);
        a.scratch=uint64_t(scratch.data());
        base=uint64_t(gm.data());
        for(auto& peer:a.peers) peer=base;
        for(unsigned r=0;r<8;++r){
            c.rank_idx=r;
            memset(gm.data(),(0x48>>r&1)?0:255,gm.size());
            for(unsigned p=0;p<8;++p){
                auto q=v.gathered.get_ptr(base,p);
                memset(q,0,v.gathered.stride_bytes);
                q->epoch=prev+1; q->released=prev; q->eligible=1; q->capacity=local;
                if(local==8){
                    for(unsigned j=0;j<8;++j) requests(q)[j]=((p+7-j%7)%8)*8+j+1;
                } else if(!p){
                    requests(q)[0]=65; // g=64
                    requests(q)[1]=64; // g=63
                }
            }
            for(unsigned step=0;step<3;++step){
                memset(scratch.data(),0,scratch.size());
                if(local==9) requests(v.gathered.get_ptr(base,1))[0]=step==1?65:1;
                replay_routes(a,v,t,prev);
                assert(!v.status.load(base));
                assert(v.owner_vote.load(base,1)==(local==8 || step!=1));
            }
        }
        // EP2 must ignore all six inactive seal records, including poisoned
        // duplicate and length fields. Exercise both directions with L slots.
        c.num_ranks=2;
        for(unsigned r=0;r<2;++r){
            c.rank_idx=r;
            memset(gm.data(),255,gm.size());
            memset(scratch.data(),0,scratch.size());
            for(unsigned p=0;p<2;++p){
                auto q=v.gathered.get_ptr(base,p);
                memset(q,0,v.gathered.stride_bytes);
                q->epoch=prev+1; q->released=prev; q->eligible=1; q->capacity=local;
                for(unsigned j=0;j<local;++j) requests(q)[j]=(1-p)*local+j+1;
            }
            replay_routes(a,v,t,prev);
            assert(!v.status.load(base) && v.num_contributors.load(base)==local);
            for(unsigned j=0;j<local;++j){
                assert(v.home_expert.load(base,j)==j && v.return_slot.load(base,j)==j);
                assert(v.arena.target.load(a.scratch,j)==(1-r)*local+j);
            }
        }
        c.num_ranks=8;
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"c_api").mkdir()
            (path/"c_api/asc_simd.h").write_text(MOCK)
            subprocess.run(["c++","-std=c++17","-I",tmp,"-I",ROOT/"csrc","-x","c++","-","-o",path/"test"],
                           input=code,text=True,check=True)
            subprocess.run([path/"test"],check=True,timeout=5)
