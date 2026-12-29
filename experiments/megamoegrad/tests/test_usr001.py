"""Offline URMA stripe, queue ownership, registration and decoder checks."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from .test_dw_group import CHECK, ROOT, MOCK
    from .. import timer
else:
    from test_dw_group import CHECK, ROOT, MOCK
    sys.path.insert(0, str(ROOT))
    import timer

SHMEM = """
struct aclshmemi_udma_wq_ctx_t { uint64_t state_addr; unsigned depth=64; };
struct Info { unsigned qp_num; uint64_t sq_ptr; };
aclshmemi_udma_wq_ctx_t sq[256];
Info info{32, uint64_t(sq)};
Info* aclshmemi_udma_qp_info_fetch() { return &info; }
Info* aclshmemi_udma_active_table(Info* p) { return p; }
struct Write { uint64_t dst, src; unsigned n, peer, qp; };
std::vector<Write> writes;
unsigned pending, submissions, staged;
struct aclshmemx_submit_state_t { unsigned pending_count=0; };
struct aclshmemx_defer_t { aclshmemx_submit_state_t& state;
    explicit aclshmemx_defer_t(aclshmemx_submit_state_t& s):state(s){} };
struct aclshmemx_submit_t { aclshmemx_submit_state_t& state;
    explicit aclshmemx_submit_t(aclshmemx_submit_state_t& s):state(s){} };
template<class T, unsigned pipe, class Action>
void aclshmemx_udma_qp_put_nbi(T* d,T* s,T* buf,unsigned n,unsigned pe,unsigned qp,unsigned id,Action action) {
    assert(pipe==PIPE_MTE3 && uint64_t(buf)==16384 && id==0 && qp==block_idx && pe && !busy);
    if(staged) assert(writes.back().peer==pe);
    assert(action.state.pending_count==staged && staged<8);
    writes.push_back({uint64_t(d),uint64_t(s),n,pe,qp});
    action.state.pending_count=++staged;
    if constexpr(std::is_same_v<Action,aclshmemx_submit_t>) {
        assert(staged>=2);
        action.state.pending_count=staged=0;
        pending|=1u<<pe;
        ++submissions;
    }
}
template<class T, unsigned pipe>
void aclshmemx_udma_qp_put_nbi(T* d, T* s, void*, unsigned n, unsigned pe, unsigned qp, unsigned) {
    assert(!staged && pipe==PIPE_S && pe && pe<8 && qp==block_idx && !sub_block);
    ++submissions;
    writes.push_back({uint64_t(d),uint64_t(s),n,pe,qp});
    pending |= 1u << pe;
}
void aclshmemx_udma_qp_quiet(unsigned pe, unsigned qp) {
    assert(!staged && qp==block_idx && (pending & (1u << pe)));
    pending &= ~(1u << pe);
}
"""

BODY = """
int main() {
    KernelArgs a{};
    auto& c = a.config;
    c.hidden=3584; c.intermediate_hidden=1792;
    c.num_local_experts=c.num_return_slots=c.num_ranks=c.num_topk=8;
    c.num_aic=32; c.num_rows=c.num_tokens=c.num_max_tokens_per_rank=4096;
    a.gate=512;
    Workspace w(a);
    assert(!connected(c));
    for (unsigned i=32;i<256;++i) sq[i].state_addr=1;
    assert(connected(c));
    sq[36].depth=16;
    assert(connected(c)==!MEGAMOEGRAD_URMA_DX_BATCH);
    sq[36].depth=17;
    assert(connected(c));
    sq[36].depth=64;
    sq[255].state_addr=0;
    assert(!connected(c));
    std::vector<uint32_t> controls(w.arena.control_bytes/4);
    std::vector<uint32_t> meta((w.weight_ready.offset-w.expert_start.offset)/4);
    a.scratch=uint64_t(controls.data());
    a.peers[0]=uint64_t(meta.data())-w.expert_start.offset;
    for(unsigned i=1;i<8;++i) a.peers[i]=uint64_t(i)<<40;
    for(unsigned j=0;j<8;++j) {
        meta[9+j]=(j+1)*B;
        w.return_slot.store(a.local_base(),7-j,j);
    }
    for(unsigned j=0;j<8;++j) {
        Expert e(a,w,8+j);
        unsigned peer=1+j%7;
        for(unsigned part:{kDw1,kDw2}) {
            const uint64_t start=part==kDw2 ? 8*w.weight_elements : 0;
            for(unsigned i=0;i<(part==kDw2?14:28);++i) {
                uint64_t pos=start+i*128ull*3584*4;
                for(block_idx=(peer+2*j+i)%4;block_idx<32;block_idx+=4) {
                    send(a,w,e,part,i,peer,2,nullptr);
                    auto t=writes.back();
                    assert(!pending && t.peer==peer && t.n==224*1024);
                    assert(t.src==w.tx_dw.address(a.local_base(),j)+pos);
                    assert(t.dst==w.dw.address(a.local_base(),7-j)+pos);
                    pos+=t.n;
                }
                assert(pos==start+(i+1)*128ull*3584*4);
            }
        }
    }
    assert(writes.size()==2688);
    // Exercise the production window initializer, ownership, submit and
    // same-peer double retirement with the registered address mock.
    struct WideLog {
        enum { kEnabled=true };
        unsigned outstanding=0;
        void begin() {}
        void issue(unsigned stage,int slot,unsigned row,unsigned route) {
            assert(slot>=8 && (route&timing::kDwGroup));
            bool wide=stage==timing::kUrmaDw1;
            assert(wide==bool(route&timing::kDwWide));
            unsigned peer=(route>>8)&63;
            assert(block_idx%(wide?8:4)==((wide?4*slot:peer+2*slot)+row)%(wide?8:4));
            assert(++outstanding<=2);
        }
        void end(unsigned stage,int slot,unsigned peer,unsigned n) {
            assert(stage==timing::kUrmaDwQuiet && n==outstanding && !pending);
            outstanding=0;
        }
    } wide_log;
    writes.clear();
    for(block_idx=0;block_idx<32;++block_idx) {
        unsigned up=0;
        for(unsigned j=0;j<8;++j) {
            unsigned peer=1+j%7;
            w.replica_request.store(a.local_base(),peer*8+1,j);
            Expert e(a,w,8+j);
            Returns r{};
            DwPipe credits;
            assert(!r.complete(a,w,e));
            assert(r.dw_shift==2 && r.wide_first<8 && r.dw_peer==peer);
            for(unsigned part:{kDw1,kDw2}) {
                unsigned groups=part==kDw1?8:4;
                unsigned bytes=part==kDw1?448*1024:224*1024;
                for(unsigned x=0;x<(part==kDw1?28:14);++x) {
                    if(block_idx%groups!=((part==kDw1?4*e.slot:peer+2*e.slot)+x)%groups) continue;
                    unsigned mask=r.jobs[part].bits;
                    assert(mask && r.dw_index(part,mask)==x);
                    auto flags=e.dw_done+(part==kDw1?2*e.j*e.q:0)+14*x;
                    std::fill_n(flags,14,1u);
                    for(unsigned col=0;col<14;++col) {
                        flags[col]=0;
                        assert(!r.dw_ready(e,part,x));
                        flags[col]=1;
                    }
                    assert(r.dw_ready(e,part,x));
                    r.submit(a,w,e,wide_log,part,mask,&credits);
                    auto t=writes.back();
                    uint64_t pos=(part==kDw1?0:8*w.weight_elements)+x*1792ull*1024+block_idx/groups*bytes;
                    assert(t.n==bytes && t.peer==peer && t.qp==block_idx);
                    assert(t.src==w.tx_dw.address(a.local_base(),j)+pos);
                    assert(t.dst==w.dw.address(a.local_base(),7-j)+pos);
                    up+=part==kDw1;
                }
                assert(!r.jobs[part].bits);
            }
            credits.finish_pending(wide_log);
            assert(!wide_log.outstanding && !pending && !r.has_dw());
        }
        assert(up==28);
    }
    assert(writes.size()==1792);
    struct DepthLog {
        enum { kEnabled = true };
        unsigned singles=0, pairs=0, posts=0;
        void begin() {}
        void issue(unsigned stage, int slot, unsigned coord, unsigned route) {
            assert(stage==timing::kUrmaDw1 && slot>=8 && coord<28 && (route&timing::kDwGroup));
            ++posts;
        }
        void end(unsigned stage,int slot,unsigned peer,unsigned count) {
            assert(stage==timing::kUrmaDwQuiet && slot==-2 && !(pending & (1u<<peer)));
            assert(count==1 || count==2);
            count==2 ? ++pairs : ++singles;
        }
    };

    block_idx=0;
    DwPipe pipe;
    DepthLog log2;
    Returns queues[7]{};
    auto submit = [&](unsigned peer) {
        Expert e(a,w,7+peer);
        auto& q=queues[peer-1];
        if (!q.dw_shift) {
            q.dw_peer=peer;
            q.dw_shift=2;
            q.dw_first=(0u-peer-2*e.slot)&3;
            q.jobs[kDw1].init(7);
        }
        auto bits=q.jobs[kDw1].bits;
        q.submit(a,w,e,log2,kDw1,bits,&pipe);
        assert(pending==pipe.pending_peers);
    };
    for(unsigned pe=1;pe<=7;++pe) submit(pe);
    assert(pending==254);
    for(unsigned pe:{7u,1u,3u}) submit(pe);
    assert(log2.pairs==3 && !log2.singles);
    pipe.finish_pending(log2);
    pipe.finish_pending(log2);
    assert(!pending && log2.singles==4 && log2.posts==10);
    struct Log {
        void begin() {}
        void end(unsigned, unsigned, unsigned, unsigned) { assert(!pending); }
    } log;
    w.num_contributors.offset=w.expert_start.offset+32;
    w.num_contributors.store(a.local_base(),1);
    w.home_expert.store(a.local_base(),3,0);
    w.arena.target.store(a.scratch,8+4,0);
    std::vector<unsigned> ready(16*8);
    a.peers[1]=uint64_t(ready.data())-w.weight_ready.offset;
    for(bool packed:{false,true}) {
        w.owner_pack=packed;
        for(unsigned part:{0u,1u}) {
            w.weight_ready.store(a.peers[1],0,8+part);
            uint64_t total=0;
            for(unsigned k=0;k<32;++k) {
                block_idx=(k*17+5)%32;
                writes.clear();
                send_weight(a,w,4,part,log);
                assert(w.weight_ready.load(a.peers[1],8+part)==(k==31));
                unsigned t=block_idx;
                for(auto v:writes) {
                    assert(v.peer==1 && v.qp==block_idx);
                    if(packed) {
                        auto pos=(part?mx_bytes(w.weight_elements):0)+uint64_t(t)*33792;
                        assert(v.n==33792 && v.src==w.tx_weight.address(a.local_base(),3)+pos);
                        assert(v.dst==w.weights.address(a.local_base(),12)+pos);
                        t+=32;
                    } else {
                        assert(v.dst-v.src==9*w.expert.stride_bytes);
                    }
                    total+=v.n;
                }
            }
            assert(total==mx_bytes(w.weight_elements)*(part+1));
        }
    }
    meta[8]=0;
    std::vector<layout::SourceRow> rows(B);
    for(unsigned i=0;i<B;++i) rows[i]={8,i/32,i,i%8};
    a.rows=uint64_t(rows.data());
    Expert e(a,w,8);
    active=true;
    expected_bytes=7168;
    // Same physical owner, including a dW left open on the dX target.
    // quiet must separate the two protocols in both directions.
    for(auto& row:rows) row.src_rank_idx=5;
    block_idx=0;
    submit(5);
    submit(2);
    assert(pending==36);
    struct Transition : DepthLog {
        unsigned dx=0;
        void end(unsigned stage,int slot,unsigned x,unsigned y) {
            if(stage==timing::kUrmaDx) {
                assert(singles==2 && !pending && !staged && slot==8);
                assert((y>>24)==32 && ((y>>16)&255)==8);
                ++dx;
            } else DepthLog::end(stage,slot,x,y);
        }
    } transition;
    Returns rowq{};
    rowq.jobs[kDx].init(1);
    submissions=0;
    rowq.submit(a,w,e,transition,kDx,1,&pipe);
    assert(transition.dx==1 && !pipe.pending_peers);
    assert(submissions==(MEGAMOEGRAD_URMA_DX_BATCH?1:8));
    submit(5);
    submit(5);
    assert(!pending && !staged && log2.pairs==4);
    for(unsigned i=0;i<B;++i) rows[i].src_rank_idx=i/32;
    for(block_idx=0;block_idx<32;++block_idx) {
        writes.clear();
        auto tag=send(a,w,e,kDx,0,0,0,nullptr);
        assert(tag==(MEGAMOEGRAD_URMA_DX_BATCH?0xfe072e00u:0xfe070000u) && !pending && writes.size()==7);
        for(auto t:writes) {
            auto i=t.peer*32+block_idx;
            assert(t.dst==w.dx.address(a.local_base(),i*8+i%8));
            assert(t.src==w.tx_dx.address(a.local_base(),block_idx)+i*7168);
            assert(t.n==7168);
        }
    }
    for(unsigned len:{1,31,32,33,127,225,255,256}) for(unsigned pattern=0;pattern<4;++pattern) {
        meta[9]=len;
        Expert panel(a,w,8);
        const unsigned mixed[]={1,1,0,1,2,2,2,3};
        for(unsigned i=0;i<B;++i)
            rows[i].src_rank_idx=pattern==0?0:pattern==1?5:pattern==2?mixed[i/32]:(i/32+i)%8;
        for(block_idx=0;block_idx<32;++block_idx) {
            next_slot[0]=submissions=0;
            writes.clear();
            auto tag=send(a,w,panel,kDx,0,0,0,nullptr);
            unsigned runs=0, mask=0, prev=0, count=0;
            for(unsigned i=block_idx;i<len;i+=32) {
                unsigned pe=rows[i].src_rank_idx;
                if(pe) {
                    auto t=writes.at(count++);
                    assert(t.peer==pe && t.n==7168 && t.qp==block_idx);
                    assert(t.dst==w.dx.address(a.local_base(),i*8+i%8));
                    assert(t.src==w.tx_dx.address(a.local_base(),block_idx)+i*7168);
                    runs+=pe!=prev;
                    mask|=1u<<pe;
                }
                prev=pe;
            }
            assert(!pending && !staged && writes.size()==count);
            assert(submissions==(MEGAMOEGRAD_URMA_DX_BATCH?runs:count));
            assert(tag==((mask<<24)|(count<<16)|(MEGAMOEGRAD_URMA_DX_BATCH?8192|(runs<<9):0)));
            next_slot[0]=submissions=0;
            writes.clear();
            assert(send<false>(a,w,panel,kDx,0,0,0,nullptr)==0);
            assert(!pending && !staged && writes.size()==count);
            assert(submissions==(MEGAMOEGRAD_URMA_DX_BATCH?runs:count));
        }
    }
#if MEGAMOEGRAD_URMA_DX_BATCH
    struct PairLog {
        enum { kEnabled=true };
        unsigned at=0, retired=0;
        void issue(unsigned,int,unsigned,unsigned) { assert(false); }
        void begin() {}
        void end(unsigned id,int slot,unsigned x,unsigned y) {
            if (id==timing::kUrmaDwQuiet) {
                assert(!at && !staged && y==1 && (x==1 || x==2));
                ++retired;
                return;
            }
            assert(retired==2);
            if (id==timing::kDxPrepare) assert((at==0 && !pending) || (at==2 && pending==2));
            if (id==timing::kDxSubmit) assert((at==1 && pending==2) || (at==3 && pending==6));
            if (id==timing::kUrmaDx) assert((at==0 && !pending) || (at==4 && pending==4) || (at==5 && !pending));
            ++at;
        }
    };
    rows.resize(2*B);
    a.rows=uint64_t(rows.data());
    for(unsigned j=1;j<=8;++j) meta[j]=2*B;
    Expert home(a,w,0);
    std::vector<unsigned> words(2*B);
    home.panels=uint64_t(words.data())-(home.panel(0).dp-home.panels);
    home.stride=B*sizeof(unsigned);
    for(unsigned gen=0;gen<4;++gen) for(unsigned mode=0;mode<6;++mode) {
        for(unsigned r=0;r<2*B;++r)
            rows[r]={0,r<B?1u:mode==1?1u:mode==2?0u:mode==3&&r>=2*B-32?3u:2u,r,r%8};
        for(unsigned i=0;i<2;++i) {
            home.block[i]={};
            home.block[i].dp=!(mode==4 && i);
            home.block[i].dx=kDxShards-(mode==5 && i);
        }
        for(block_idx=0;block_idx<32;++block_idx) {
            PairLog trace;
#if MEGAMOEGRAD_PREP_DX
            if (gen && mode==0) {
                struct Produce {
                    unsigned n=0;
                    void begin() {}
                    void end(unsigned stage,unsigned s,unsigned b,unsigned ok) {
                        assert(stage==timing::kDxPrecast && !s && b==n++ && ok);
                    }
                } producer;
                copies.clear(); stores.clear(); writes.clear();
                sub_block=1;
                precast_homes(a,w,producer);
                sub_block=0;
                assert(producer.n==2 && copies.size()==16 && stores.empty() && writes.empty());
                for(unsigned i=0;i<16;++i) {
                    unsigned b=i/8;
                    assert(copies[i].dst==w.tx_dx.address(a.local_base(),block_idx)+
                                         ((block_idx^(1+b))+(i%8)*32)*7168);
                    assert(home.block[b].prepared & (1u<<block_idx));
                    // Model one or both publishers losing the race to the AIV0 load.
                    if (i%8==7 && !(gen & (1u<<b))) home.block[b].prepared &= ~(1u<<block_idx);
                }
            }
#endif
            next_slot[0]=submissions=0;
            writes.clear();
            stores.clear();
            Returns q{};
            q.jobs[kDx].init(2);
            q.jobs[kDp].init(2);
            DwPipe pipe;
            // Pending dW on both forthcoming dX peers must drain first.
            for (unsigned pe:{1u,2u}) {
                post_write(4096,8192,224*1024,pe);
                pipe.posted(pe,trace);
            }
            submissions=0;
            writes.clear();
            assert(q.issue_rows(a,w,home,trace,kDp,0,&pipe));
            assert(!pipe.pending_peers && trace.retired==2);
            assert(!pending && !staged && trace.at==(mode?1u:6u));
            assert(q.jobs[kDx].bits==(mode?2u:0u) && q.jobs[kDp].bits==q.jobs[kDx].bits);
            assert(submissions==(mode?1u:2u) && writes.size()==8*submissions && stores.size()==writes.size());
            for(unsigned i=0;i<writes.size();++i) {
                unsigned bank=i/8, r=block_idx+(i%8)*32, route=(r+bank*B)*8+r%8;
                auto src=w.tx_dx.address(a.local_base(),block_idx+bank*32)+r*7168;
#if MEGAMOEGRAD_PREP_DX
                if (!mode && (gen & (1u<<bank)))
                    src=w.tx_dx.address(a.local_base(),block_idx)+((block_idx^(1+bank))+(i%8)*32)*7168;
#endif
                assert(writes[i].src==src);
                assert(writes[i].dst==w.dx.address(a.local_base(),route) && writes[i].peer==1+bank);
                RowStripe ack(home,bank);
                assert((*ack.sent&(ack.dx|ack.dp))==(ack.dx|ack.dp));
            }
        }
    }
#endif
}
"""


class TestUrma(unittest.TestCase):
    def test_sends(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"shmem.h").write_text(SHMEM)
            for f, text in (("c_api/asc_simd.h", MOCK), ("ascend/sync.hpp", ""),
                            ("simd/mega_moe_grad.hpp", "namespace deep_ep::mega_moe_grad::pipeline {"
                             "template<class... T> bool help_dx(T...){return true;}}")):
                (root/f).parent.mkdir(exist_ok=True)
                (root/f).write_text(text)
            code = CHECK.split("template<bool Timed> struct Trace")[0] + BODY
            code = code.replace("pack_mx_weight(Args...) { assert(false); }", "pack_mx_weight(Args...) {}")
            # Tail copies reuse just the first UB slot after each completed copy.
            code = code.replace("next_slot[sub_block] ^= 1;", "next_slot[sub_block] = 0;")
            for batch, prep in ((0,0), (1,0), (1,1)):
                subprocess.run(["c++", "-std=c++17", "-DMEGAMOEGRAD_URMA=1",
                                f"-DMEGAMOEGRAD_PREP_DX={prep}",
                                f"-DMEGAMOEGRAD_URMA_DX_BATCH={batch}", "-I", tmp, "-I", ROOT/"csrc",
                                "-x", "c++", "-", "-o", root/"test"], input=code, text=True, check=True)
                subprocess.run([root/"test"], check=True)

    def test_wide_routes(self):
        if __package__:
            from .runner import check_usr001 as audit
        else:
            from runner import check_usr001 as audit
        raw=np.zeros((96,130,4),dtype=np.uint64)
        raw[:,0]=timer.PROTOCOL,0,100,3000
        raw[:,1,1]=range(96)
        raw[:,1,2]=1
        peers={8+j:1+j%7 for j in range(8)}
        producers=[]
        for slot,peer in peers.items():
            for stage,count in (("GateUpWgrad",28),("DownWgrad",14)):
                for x in range(count):
                    for col in range(14):
                        producers.append(timer.Event(0,"pipeline",0,"AIC",len(producers),
                                                     stage,slot,x,col,110,125,True))
        for core in range(32):
            lane=3*core+1
            seq=[]
            for slot,peer in peers.items():
                pending=0
                for stage,count,groups in ((0x10173,28,8),(0x10174,14,4)):
                    first=4*slot if groups==8 else peer+2*slot
                    route=timer.DW_ROUTE|timer.DW_GROUP|(peer<<8)|128
                    if groups==8:
                        route |= timer.DW_WIDE
                    for row in range((core-first)%groups,count,groups):
                        seq.append(((slot<<32)|timer.ISSUE|stage,(route<<32)|row))
                        pending+=1
                        if pending==2:
                            seq.append(((0xfffffffe<<32)|0x10177,(pending<<32)|peer))
                            pending=0
                if pending:
                    seq.append(((0xfffffffe<<32)|0x10177,(pending<<32)|peer))
            for i,(tag,coords) in enumerate(seq):
                raw[lane,i+2]=200+10*i,205+10*i,tag,coords
            raw[lane,0,1]=len(seq)
        events=timer.decode(raw.view(np.int64))
        stats=audit.check_wide(events+producers,peers)
        self.assertEqual((stats["dw_bytes"],stats["dw1_writes"],stats["dw2_writes"]),
                         (616562688,896,896))
        if __package__:
            from .runner.check_ownerpack import return_profile
        else:
            from runner.check_ownerpack import return_profile
        dx=[timer.Event(0,"pipeline",i%32,"AIV0",i,"PutDx",i//256,
                        1+i%7,256,150,160,joint_dp=True) for i in range(3584)]
        profile=return_profile(events+dx,0)
        self.assertEqual(profile["bytes"],822198272)
        self.assertEqual(profile["milestones_us"][100],stats["dw_confirmed_us"][100])
        self.assertEqual(stats["dw_confirmed_bytes_by_peer"],[0,154140672]+[77070336]*6)
        self.assertEqual(audit.check_depth(events)["completed_by_peer"],[0,448]+[224]*6)
        self.assertLess(stats["dw_confirmed_us"][90],stats["dw_confirmed_us"][100])
        for bad in (events+producers[1:],events+producers+[events[2]],
                    [e for e in events if e.stage!="UrmaDwQuiet"]+producers,
                    events+[producers[0]._replace(end_cycle=2900)]+producers[1:]):
            with self.assertRaises(ValueError):
                audit.check_wide(bad,peers)
        # Wide queue decision fields coexist with the signed top bit.
        y=timer.DW_QUEUE | (peers[8]<<14) | timer.DW_FORCED
        raw[1,2,3]=np.uint64(int(raw[1,2,3])|(y<<32)|(5<<25))
        first=next(e for e in timer.decode(raw) if e.stage=="PutDw1")
        self.assertEqual((first.dw_groups,first.dw_workers,first.dw_forced,first.dw_select_cycles),
                         (8,4,True,160))
        self.assertEqual(timer._details(first)["implementation"],"group8")
        raw[1,2,3]=np.uint64(int(raw[1,2,3])|1)
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_depth(self):
        if __package__:
            from .runner import check_usr001 as audit
        else:
            from runner import check_usr001 as audit
        raw = np.zeros((96, 8, 4), dtype=np.uint64)
        raw[:,0] = timer.PROTOCOL,0,100,900
        raw[:,1,1] = range(96)
        raw[:,1,2] = 1
        def post(peer, row):
            return ((8 << 32) | timer.ISSUE | 0x10173,
                    ((timer.DW_ROUTE | timer.DW_GROUP | (peer << 8) | 128) << 32) | row)
        def quiet(peer, count):
            return ((0xfffffffe << 32) | 0x10177, (count << 32) | peer)
        seq = [post(4,0),post(3,1),post(4,4),quiet(4,2),quiet(3,1)]
        raw[1,0,1] = len(seq) + 1
        raw[1,7] = 160,165,0x10172,(0x80082300 << 32) | timer.DX_STREAM | 1
        for i,(tag,xy) in enumerate(seq):
            raw[1,i+2] = 110+i*10,115+i*10,tag,xy
        events = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        audit.check_dx(events[-1], 0, True)
        self.assertEqual(timer._details(events[-1])["dx_submits"], 1)
        self.assertEqual(timer._details(events[-2])["completed_windows"],1)
        stats = audit.check_depth(events)
        self.assertEqual((stats["paired"],stats["peak_outstanding"],stats["dw_quiets"]),(1,3,2))
        for bad in (events[:-2], events[1:], events[:3]+events, events[:3]+events[3:][::-1],
                    events[:1]+[events[0]._replace(stage="PutDx")]+events[1:]):
            with self.assertRaises(ValueError):
                audit.check_depth(bad)

    def test_precast_addresses(self):
        for core in range(32):
            original={(bank, i) for bank in range(2) for i in range(core,256,32)}
            spare={(idx//31, i^(1+idx%31)) for idx in range(62) for i in range(core,256,32)}
            self.assertFalse(original & spare)
            self.assertEqual(len(spare), 62*8)
            self.assertEqual(len(spare|original), 512)

    def test_pair_timer(self):
        if __package__:
            from .runner.check_usr001 import check_buffers
        else:
            from runner.check_usr001 import check_buffers
        raw=np.zeros((96,8,4),dtype=np.uint64)
        raw[:,0]=timer.PROTOCOL,0,100,900
        raw[:,1,1]=range(96)
        raw[:,1,2]=1
        for bank in range(2):
            b=bank+1
            for shard in range(4):
                lane=3*(4*b+shard)+2
                raw[lane,0,1]=1
                raw[lane,2]=110,120,0x1001d,(shard<<32)|b
            raw[3*b+2,0,1]=1
            raw[3*b+2,2]=130,140,0x1000d,b
            for i in (0,1):
                t=200+20*bank+i*10
                raw[1,2+2*bank+i]=t,t+8,0x10178+i,((bank*256+7-bank)<<32)|b
            y=((128>>bank)<<24) | (8<<16) | (bank<<15) | 0x6300
            raw[1,6+bank]=240+bank*10,248+bank*10,0x10172,(y<<32)|timer.JOINT_DP|timer.DX_STREAM|timer.DX_STRIDE|b
        raw[1,0,1]=6
        events=timer.decode(raw)
        stats=check_buffers(events)
        raw[2,0,1]=2
        raw[2,2]=150,159,0x1017a,(1<<32)|1
        raw[2,3]=160,170,0x1017a,(1<<32)|2
        raw[1,2:4,3] |= np.uint64(1<<42)
        cached=timer.decode(raw)
        summary=check_buffers(cached,True)
        self.assertEqual((summary["precast_hits"],summary["precast_unused"]),(1,1))
        for bad in ([e for e in cached if e.stage!="DxPrecast"],
                    [e._replace(end_cycle=209) if e.stage=="DxPrecast" else e for e in cached],
                    [e._replace(dx_precast=False) if e.stage=="DxSubmit" else e for e in cached],
                    [e._replace(start_cycle=110) if e.stage=="DxPrecast" else e for e in cached]):
            with self.assertRaises(ValueError):
                check_buffers(bad,True)
        with self.assertRaises(ValueError):
            check_buffers(cached)
        self.assertEqual((stats["dx_pairs"],stats["dx_overlap_candidate_cycles"]),(1,8))
        self.assertEqual([e.dx_bank for e in events if e.stage=="PutDx"],[0,1])
        for bad in ([e for e in events if e.stage!="DxSubmit"],
                    [e._replace(peer_mask=128) if e.dx_bank==1 else e for e in events],
                    [e._replace(end_cycle=300) if e.stage=="DxReady" else e for e in events]):
            with self.assertRaises(ValueError):
                check_buffers(bad)

    def test_timer(self):
        raw = np.zeros((96, 5, 4), dtype=np.uint64)
        raw[:,0] = timer.PROTOCOL,0,100,900
        raw[:,1,1] = range(96)
        raw[:,1,2] = 1
        raw[1,0,1] = 3
        raw[1,2] = 120,135,0x10170,(2<<32)|1
        raw[1,3] = 140,170,0x10172,(0xfe070100<<32)|timer.DX_STREAM|timer.JOINT_DP
        raw[1,4] = 180,200,0x10173|(8<<32),(timer.DW_ROUTE|timer.DW_GROUP|1024|128)<<32
        w,x,d = [e for e in timer.decode(raw) if e.transport_stage]
        self.assertEqual((w.stage,x.stage,d.stage),("UrmaW2","PutDx","PutDw1"))
        self.assertEqual((x.remote_rows,x.peer_mask,x.y,x.joint_dp,d.dw_peer),(7,254,256,True,4))
        self.assertEqual(timer._details(x)["qp"],0)
        self.assertEqual((x.dx_batch, x.dx_submits), (False, 7))
        raw[1,3,3] = (0x80082300<<32) | 1
        event = next(e for e in timer.decode(raw) if e.stage == "PutDx")
        self.assertEqual((event.dx_batch, event.dx_submits, event.y), (True, 1, 256))
        if __package__:
            from .runner.check_usr001 import check_dx
        else:
            from runner.check_usr001 import check_dx
        check_dx(event, 0, True)
        for bad in (event._replace(dx_batch=False), event._replace(peer_mask=4), event._replace(dx_submits=2)):
            with self.assertRaises(ValueError):
                check_dx(bad, 0, True)
        for bad in (0x80082100, 0x80083300, 0x80082301, 0x80080300):
            raw[1,3,3] = bad << 32
            with self.assertRaises(ValueError):
                timer.decode(raw)
        raw[1,3,3] = 0xff080100<<32
        with self.assertRaises(ValueError):
            timer.decode(raw)


if __name__ == "__main__":
    unittest.main()
