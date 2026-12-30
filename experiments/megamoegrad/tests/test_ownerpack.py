"""CPU exercise of real owner binding, stripe publication and replica acceptance."""
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .test_pipeline import MOCK, ROOT
else:
    from test_pipeline import MOCK, ROOT

CPP = r"""
#include <scheduler/mega_moe_grad.hpp>
#include <cassert>
#include <vector>
using namespace deep_ep::mega_moe_grad;
using namespace deep_ep::mega_moe_grad::pipeline;
enum class Transfer { kWindow };
template<Transfer op,class... T> void transfer(T...) { assert(false); }
enum class Format { kWeight, kWeightTransposed, kBfloat16, kBfloat16Transposed };
template<bool A,class... T> void pack(T...) { assert(false); }
unsigned published, drained, accepted;
uint64_t input_addr, scale_addr, home_addr, peer_addr;
struct Log {
    void begin() { assert(!busy); }
    void end(unsigned stage,int slot,unsigned x=0,unsigned y=0) {
        assert(!busy);
        if(stage==timing::kAcceptW2 || stage==timing::kAcceptW1) {
            assert(slot==2);
            ++accepted;
        } else {
            assert(slot==1 && x==1 && y==0);
            if(stage==timing::kOwnerDrainW2 || stage==timing::kOwnerDrainW1) ++drained;
            else {
                assert(stage==timing::kOwnerPublishW2 || stage==timing::kOwnerPublishW1);
                assert(drained==32);
                ++published;
            }
        }
    }
};
namespace simd {
    void pack_mx_weight(uint8_t* in,uint8_t* sf,uint8_t* dst,unsigned lines,unsigned depth,
                        unsigned c,unsigned workers,uint8_t* peer,Log*,timing::Stage stage,unsigned home,unsigned target) {
        assert(uint64_t(in)==input_addr && uint64_t(sf)==scale_addr);
        assert(uint64_t(dst)==home_addr && uint64_t(peer)==peer_addr);
        assert(c==block_idx && workers==32 && home==1 && target==2);
        assert(uint64_t(lines)*depth==(stage==timing::kOwnerTileW2?1ull:2ull)*H*I);
        busy=true;
    }
    template<class... T> void pack_mx_weight(T...) { assert(false); }
    template<class... T> void pack_bf16_weight(T...) { assert(false); }
}
// CODE
int main() {
    KernelArgs a{};
    auto& c=a.config;
    c.num_ranks=3; c.num_local_experts=2; c.num_return_slots=3;
    c.num_aic=32; c.hidden=H; c.intermediate_hidden=I; c.num_rows=2*B;
    a.gate=512;
    Workspace w(a);
    assert(w.owner_vote.offset==640 && w.pipelined.offset==672 && w.weights.offset==1024);
    std::vector<unsigned> control(w.arena.control_bytes/4);
    std::vector<unsigned> meta[3];
    for(unsigned r=0;r<3;++r) {
        meta[r].resize((w.next_offset-w.expert_start.offset)/4);
        a.peers[r]=uint64_t(meta[r].data())-w.expert_start.offset;
    }
    // Remap the few header fields touched by bind_plan to backed memory.
    w.owner_vote.offset=w.expert_start.offset+32;
    w.num_contributors.offset=w.expert_start.offset+40;
    assert(w.num_contributors.offset+4 <= w.replica_request.offset);
    a.scratch=uint64_t(control.data());
    w.replica_request.store(a.peers[1],2,0);
    bind_plan(a,w);
    assert(w.owner_vote.load(a.local_base()) && w.num_contributors.load(a.local_base())==1);
    w.owner_pack=true;
    auto b=a; b.config.rank_idx=1;
    std::vector<unsigned> dest(w.arena.control_bytes/4);
    b.scratch=uint64_t(dest.data());
    w.expert_start.store(b.local_base(),B,3);
    Expert replica(b,w,2), home(a,w,1);
    assert(!home.blocks && replica.blocks==1);
    assert(replica.w2==w.weights.address(b.local_base(),2));
    assert(replica.w1+mx_bytes(2*w.weight_elements)==w.weights.address(b.local_base(),3));
    assert(w.expert.stride_bytes%512==0 && mx_bytes(w.weight_elements)%512==0);
    Log log;
    for(unsigned part:{0u,1u}) {
        published=drained=accepted=0;
        auto base=w.weights.address(a.local_base(),1);
        input_addr=base+(part?0:w.expert.w2);
        scale_addr=base+(part?w.expert.sf1:w.expert.sf2);
        home_addr=part?home.w1:home.w2;
        peer_addr=part?replica.w1:replica.w2;
        for(unsigned k=0;k<32;++k) {
            block_idx=(k*17+5)%32;
            assert(!(part?pack_weight<false>(b,w,replica,log):pack_weight<true>(b,w,replica,log)));
            send_weight(a,w,0,part,log);
            assert(w.weight_ready.load(b.local_base(),part)==unsigned(k==31));
            assert(part?pack_weight<false>(a,w,home,log):pack_weight<true>(a,w,home,log));
        }
        for(block_idx=0;block_idx<32;++block_idx)
            assert(part?pack_weight<false>(b,w,replica,log):pack_weight<true>(b,w,replica,log));
        assert(accepted==32 && published==1);
        assert((part?home.state->packed1:home.state->packed2)==32);
        assert((part?replica.state->packed1:replica.state->packed2)==32);
    }
    for(bool duplicate:{true,false}) {
        std::fill(control.begin(),control.end(),0);
        w.replica_request.store(a.peers[2],duplicate?2:0,1);
        a.gate=duplicate?512:0;
        bind_plan(a,w);
        assert(!w.owner_vote.load(a.local_base()));
    }
}
"""


class OwnerTest(unittest.TestCase):
    def test_plan(self):
        def function(file, begin):
            source=(ROOT/"csrc"/file).read_text()
            i=source.index(begin)
            return source[i:source.index("\n}",i)+2]
        code="\n".join([function("comm/metadata.hpp","__aicore__ inline void bind_plan("),
                       function("comm/mega_moe_grad.hpp","template <typename Timer>\n__aicore__ inline void send_weight("),
                       function("simd/mega_moe_grad.hpp","template <bool kDown, typename Timer>\n__aicore__ inline bool pack_weight(")])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"c_api").mkdir()
            (root/"c_api/asc_simd.h").write_text(MOCK)
            exe=root/"owner"
            subprocess.run(["c++","-std=c++17","-I",root,"-I",ROOT/"csrc","-x","c++","-","-o",exe],
                           input=CPP.replace("// CODE",code),text=True,check=True)
            subprocess.run([exe],check=True,timeout=15)


if __name__=="__main__":
    unittest.main()
