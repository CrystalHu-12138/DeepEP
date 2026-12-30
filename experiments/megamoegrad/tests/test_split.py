"""Offline typed-return protocol tests. Never imports the NPU runtime."""
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    from .test_pipeline import ROOT, MOCK
    from .runner.check_usr001 import check_split, verify_epochs, timer
except ImportError:
    from test_pipeline import ROOT, MOCK
    from runner.check_usr001 import check_split, verify_epochs, timer


class Split(unittest.TestCase):
    def test_device_helpers(self):
        text=(ROOT/"csrc/mega_moe_grad.hpp").read_text()
        i=text.index("constexpr uint32_t kDwBase")
        code=text[i:text.index("#endif\n\ntemplate <typename Timer>\n__aicore__ inline void reduce_gradients",i)]
        meta=(ROOT/"csrc/comm/metadata.hpp").read_text()
        j=meta.index("constexpr uint32_t kPlanInbox")
        code+=meta[j:meta.index("#endif",j)]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"c_api").mkdir()
            (path/"c_api/asc_simd.h").write_text(MOCK.replace("asc_get_system_cycle() { return 0; }",
                "asc_get_system_cycle() { static uint64_t t; return ++t; }"))
            cpp="""
#include <scheduler/mega_moe_grad.hpp>
#include <cassert>
using namespace deep_ep::mega_moe_grad;
namespace comm { constexpr uint64_t kPeerTimeoutCycles=10; }
struct T { void begin(){} void end(unsigned,int,unsigned,unsigned){} };
""" + code + """
int main(){
    KernelArgs a{};
    auto& c=a.config;
    c.num_ranks=8; c.num_aic=32; c.num_local_experts=c.num_return_slots=8;
    c.hidden=3584; c.intermediate_hidden=1792; c.num_tokens=4096;
    Workspace w(a);
    alignas(512) uint64_t mem[8][128]{};
    for(unsigned r=0;r<8;++r) a.peers[r]=uint64_t(mem[r]);
    T t;
    w.replica_request.offset=800; // back only the required metadata
    c.rank_idx=3;
    auto base=a.local_base();
    w.owner_vote.store(base,1);
    w.replica_request.store(base,5*8+1,0);
    w.return_masks.store(base,1<<2);
    mem[3][3]=1;
    snapshot_plan(a,w,t);
    for(auto& peer:mem) assert(peer[kPlanInbox+3]==((1ull<<32)|(4ull<<33)));
    mem[3][3]=2;
    release_local(a,w,t);
    assert(mem[3][kReleased]==2);
    // Fast rank overwrites mutable metadata. Its old inbox stays immutable.
    w.error.store(base,layout::kInvalidRoute);
    w.owner_vote.store(base,0);
    assert(mem[2][kPlanInbox+3]==((1ull<<32)|(4ull<<33)));
    w.error.store(base,0);
    // Only one of two actual consumers has released this generation.
    mem[3][3]=3;
    mem[5][kReleased]=2;
    snapshot_plan(a,w,t);
    for(auto& peer:mem) assert(uint32_t(peer[kPlanInbox+3])==kStaleConsumer);
    mem[2][kReleased]=2;
    snapshot_plan(a,w,t);
    for(auto& peer:mem) assert(peer[kPlanInbox+3]==(4ull<<33));
    // An unrelated slow consumer (rank 7) must not be polled.
    assert(!mem[7][kReleased]);
    mem[3][3]=4;
    w.status.store(base,layout::kPeerTimeout);
    release_local(a,w,t);
    assert(mem[3][kReleased]==2);
    w.status.store(base,layout::kInvalidRoute);
    release_local(a,w,t);
    assert(mem[3][kReleased]==4);
    w.status.store(base,0);
    for(uint64_t gen=0;gen<30;++gen){
        uint64_t epoch=(1ull<<32)+2+2*gen;
        for(unsigned r=0;r<8;++r) mem[r][r]=epoch;
        c.rank_idx=3;
        w.return_masks.store(a.local_base(),(1<<3)|(1<<2));
        w.return_masks.store(a.local_base(),1<<5,2);
        publish_returns(a,w,t);
        for(unsigned r=0;r<8;++r) {
            assert((mem[r][kDwBase+3]==epoch)==(r==5));
            assert((mem[r][kDxBase+3]==epoch)==(r==2));
        }
        c.rank_idx=5;
        assert(await_returns(a,w,t,kDwBase,8,0));
        assert(await_returns(a,w,t,kDxBase,0,-2));
        assert(!await_returns(a,w,t,kDxBase,8,-2));
        c.rank_idx=2;
        assert(await_returns(a,w,t,kDxBase,8,-2));
        mem[2][kDxBase+3]=epoch-(1ull<<32);
        assert(!await_returns(a,w,t,kDxBase,8,-2));
        assert(w.status.load(a.local_base())==layout::kPeerTimeout);
    }
}
"""
            subprocess.run(["c++","-std=c++17","-I",tmp,"-I",ROOT/"csrc","-x","c++","-","-o",path/"test"],
                           input=cpp,text=True,check=True)
            subprocess.run([path/"test"],check=True,timeout=5)

    def test_epochs(self):
        result=[[dict(split_epoch=(0xfffffffe+i*2)&0xffffffff,
                      release_epoch=(0xfffffffe+i*2)&0xffffffff, reuse_epoch=(0xfffffffc+i*2)&0xffffffff,
                      dw_publish_mask=1<<((r+1)%8),dw_wait_mask=1<<((r-1)%8),
                      dx_publish_mask=1<<((r+2)%8),dx_wait_mask=1<<((r-2)%8))
                 for i in range(30)] for r in range(8)]
        verify_epochs(result)
        for field in ("dw_publish_mask","dx_publish_mask","split_epoch","release_epoch","reuse_epoch"):
            result[4][12][field]^=1
            with self.assertRaises(ValueError):
                verify_epochs(result)
            result[4][12][field]^=1

        for rank in result:
            for i,d in enumerate(rank):
                d.update(single_admit=True, split_epoch=i, release_epoch=i, reuse_epoch=(i-1)&0xffffffff,
                         admit_bank=(i-1)&1, plan_lanes=96, admit_owner=1, pair_offset=512+512*((i-1)&1))
        verify_epochs(result)
        for field in ("admit_bank","plan_lanes","admit_owner","pair_offset"):
            result[3][22][field]^=1
            with self.assertRaises(ValueError):
                verify_epochs(result)
            result[3][22][field]^=1
        result[3][22]["single_admit"]=False
        with self.assertRaises(ValueError):
            verify_epochs(result)

    def test_trace(self):
        for admit in (False,True):
            self.trace(admit)

    def trace(self,admit):
        ids={s:i for i,s in timer.NAMES.items()}
        raw=np.zeros((96,52,4),dtype=np.uint64)
        raw[:,0]=timer.PROTOCOL,0,1,1000
        raw[:,1,1]=range(96)
        raw[:,1,2]=1
        writers={i:(min(7,i+1),i) for i in range(8)}
        replicas={8+i:p for i,(p,j) in writers.items()}
        for lane in range(96):
            def put(stage,slot=-2,x=0,y=0):
                i=int(raw[lane,0,1])
                t=10*i+10+(10 if admit and lane%3==1 and i else 0)
                raw[lane,i+2]=t,t+4,((slot&0xffffffff)<<32)|ids[stage],(y<<32)|x
                raw[lane,0,1]+=1
            if admit and lane%3:
                put("MakePair",-2,2*(lane//3)+lane%3-1,64)
            if admit and lane%3==2:
                put("BindRows",-2,lane//3,32)
                put("ClearQueues")
            if admit and lane%3==1 and lane//3<8:
                put("SealLimit",-2,lane//3,4096)
            if lane==2 and admit:
                put("CheckReuse",-2,1,1)
                put("SealRoutes",-2,1,2)
            elif lane==2:
                put("SyncRoutes")
                put("CheckReuse",-2,255,0)
                put("PlanSnapshot",-2,255,0)
            put("SyncPlan")
            if admit and lane%3==1 and lane//3<8:
                put("GetSeal",-2,lane//3,1)
            if admit and lane==1:
                put("ExchangeLengths")
                put("BindPlan")
                put("Admit",-2,0,1)
                put("ExchangeStatus")
            if lane==1:
                put("ReturnPlan",-2,254,254)
            if admit:
                put("UsePlan",-2,2328529920|3)
            put("SyncReturns")
            if lane==1:
                put("PublishDw",-2,254,2)
                put("PublishDx",-2,254,2)
            if lane%3:
                for i in range(8):
                    put("WaitDw",i,1<<writers[i][0],2)
                    put("ReduceDw1",i,i)
                    put("ReduceDw2",i,i)
                put("WaitDx",-2,254,2)
                put("GatherDp")
                put("Combine")
            put("JoinReturns")
            if lane==1:
                put("ReleaseLocal",-2,0,2)
            put("SyncRetire")
        events=timer.decode(raw)
        self.assertEqual(check_split(events,0,writers,replicas,admit)["dw_waits"],512)
        if admit:
            use = next(e for e in events if e.stage=="UsePlan")
            self.assertEqual(timer._details(use)["pair_offset"],2328529920)
            for lane in ("AIC","AIV0","AIV1"):
                for bit in (1,2,512):
                    with self.assertRaises(ValueError):
                        check_split([e._replace(x=e.x^bit) if e.stage=="UsePlan" and e.core==7 and e.lane==lane
                                     else e for e in events],0,writers,replicas,True)
            for stage in ("BindRows","SealLimit","UsePlan","SealRoutes","Admit","GetSeal","SyncPlan","BindPlan"):
                with self.assertRaises(ValueError):
                    check_split([e for e in events if e.stage!=stage],0,writers,replicas,True)
            for stage in ("SealLimit","BindRows"):
                with self.assertRaises(ValueError):
                    check_split([e._replace(start_cycle=1) if e.stage==stage else e for e in events],
                                0,writers,replicas,True)
            for stage in ("SealLimit","BindRows","GetSeal","Admit","SealRoutes"):
                with self.assertRaises(ValueError):
                    check_split([e._replace(y=0) if e.stage==stage else e for e in events],0,writers,replicas,True)
            with self.assertRaises(ValueError):
                check_split(events+[events[0]._replace(stage="SyncRoutes")],0,writers,replicas,True)
            with self.assertRaises(ValueError):
                check_split([e._replace(end_cycle=999) if e.stage=="MakePair" else e
                             for e in events],0,writers,replicas,True)
            raw[1,5,3]=7
            with self.assertRaises(ValueError):
                timer.decode(raw)
            return
        for stage in ("WaitDw","PublishDw","WaitDx","PublishDx","JoinReturns","CheckReuse","PlanSnapshot","ReleaseLocal"):
            with self.assertRaises(ValueError):
                check_split([e for e in events if e.stage!=stage],0,writers,replicas)
        with self.assertRaises(ValueError):
            check_split([e._replace(y=1) if e.stage=="WaitDw" else e for e in events],0,writers,replicas)
        raw[1,7,3]=1
        with self.assertRaises(ValueError):
            timer.decode(raw)


if __name__=="__main__":
    unittest.main()
