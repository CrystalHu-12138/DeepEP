"""Replay the fused C5 read, RNE conversion and routed store on CPU."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

if __package__:
    from . import check_dx_stride as probe
    from .test_combine import MOCK, ROOT
else:
    import check_dx_stride as probe
    from test_combine import MOCK, ROOT


TYPES = r"""
using bfloat16_t = uint16_t;
using vector_bfloat16_t = vector_uint16_t;
constexpr unsigned ASC_POSITION_EVEN = 0;
void asc_float2bfloat16_rn(vector_bfloat16_t& bf, vector_float v, vector_bool, unsigned pos) {
    assert(pos==ASC_POSITION_EVEN);
    bf.fill(0);
    for(unsigned i=0;i<64;++i) {
        unsigned bits=__float_as_uint(v[i]);
        const unsigned tail=bits&65535;
        bf[2*i]=(bits>>16)+(tail>32768 || (tail==32768 && (bits&65536)));
    }
}
void asc_pack_to_low(vector_uint16_t& dst, vector_uint32_t src) { dst=asc_pack_to_low(src); }
namespace layout { struct SourceRow { unsigned src_rank_idx,token_idx,topk_idx; }; }
struct KernelArgs { uint64_t rows, peers[8]; struct { unsigned num_topk=8; } config; };
struct Expert {
    unsigned first, h, workers;
    uint64_t du;
    Expert panel(unsigned b) const { assert(b==1); return *this; }
};
unsigned* dp_out;
void asc_store_dev(unsigned* p, unsigned x) { assert(*p==0xa55aa55a); *p=x; }
struct Workspace {
    struct Dp {
        unsigned h;
        uint64_t address(uint64_t base,uint64_t index) const {
            auto peer=(reinterpret_cast<uint16_t*>(base)-output)/(64*h);
            return uint64_t(dp_out+8*(peer*32+index));
        }
    };
    unsigned h;
    uint64_t address(uint64_t base,uint64_t index) const { return base+4*h*index; }
    Workspace& dx=*this;
    Dp dp{h};
};
template<class T> T* get_ptr(uint64_t p) { return reinterpret_cast<T*>(p); }
unsigned load(unsigned* p) { return *p; }
unsigned block_idx;
"""

CHECK = r"""
int main() {
    std::mt19937 random(1203);
    for(unsigned h : {256u,3584u,4096u,4352u,8192u}) for(bool joint : {false,true}) for(bool paired : {false,true}) {
        if (paired && h>4096) continue;
        std::vector<unsigned> prob(B), received(B*8,0xa55aa55a);
        for(unsigned i=0;i<B;++i) prob[i]=i*0x9e3779b9u;
        prob[0]=0x80000000u; prob[1]=0x7fc12345u;
        dp_out=received.data();
        std::vector<float> input(B*h);
        for(auto& v:input) v=int(random())*0x1p-24f;
        input[0]=1.00390625f; input[1]=-1.01171875f; input[2]=-0.f;
        std::vector<layout::SourceRow> rows(2*B+5);
        std::vector<uint16_t> got(2*B*h,0xa55a);
        KernelArgs a{};
        a.rows=uint64_t(rows.data());
        Workspace w{h};
        Expert e{5,h,h==3584?32u:13u,uint64_t(input.data())};
        for (unsigned p=0;p<8;++p) a.peers[p]=uint64_t(got.data()+p*64*h);
        for (unsigned r=0;r<B;++r) {
            unsigned index=(r*71+37)%B;
            rows[5+B+r]={index/32,index%32/8,index%8};
        }
        memset(ub,0xcd,sizeof(ub));
        output=got.data();
        writes.assign(got.size(),0);
        for(block_idx=0;block_idx<e.workers;++block_idx) {
            DxRouteCache cache{};
            auto saved=e.workers>=28 ? &cache : nullptr;
            if(paired) stream_dx_rows<2>(a,w,e,1,joint ? uint64_t(prob.data()) : 0,(int*)nullptr,0,saved);
            else stream_dx_rows<1>(a,w,e,1,joint ? uint64_t(prob.data()) : 0,(int*)nullptr,0,saved);
            if(saved) for(unsigned r=block_idx;r<B;r+=e.workers) {
                unsigned index=(r*71+37)%B;
                assert(saved->peer[r/e.workers]==index/32);
                assert(saved->route[r/e.workers]==index%32);
            }
            for(auto ev:{kUbEmpty,kInputFull,kOutputFull}) for(bool bit:ev.set) assert(!bit);
        }
        for(unsigned r=0;r<B;++r) {
            auto k=((r*71+37)%B)*2*h;
            for(unsigned j=0;j<8;++j)
                assert(received[((r*71+37)%B)*8+j]==(joint && !j ? prob[r] : 0xa55aa55a));
            for(unsigned i=0;i<h;++i) {
                assert(writes[k+i]==1 && got[k+i]==simd::round_bf16(input[r*h+i]));
                assert(!writes[k+h+i] && got[k+h+i]==0xa55a);
            }
        }
        for (unsigned i=0;i<sizeof(ub);++i)
            if(i<16384 || i>=112*1024) assert(ub[i]==0xcd);
    }
}
"""


class StreamTest(unittest.TestCase):
    def test_probe(self):
        for h, workers, joint in probe.CASES:
            data, dp, meta, gold = probe.prepare(h, workers, joint)
            routes = meta[128:].reshape(256, 4)
            self.assertEqual(list(meta[:2]), [0, 256])
            actual = np.full_like(gold, 0xA5)
            peers = actual[probe.GUARD : -probe.GUARD].reshape(2, -1)
            for r, (_, peer, t, k) in enumerate(routes):
                index = int(t) * 8 + int(k)
                x = peers[peer, : 128 * 4 * h].view("<u2").reshape(128, 2 * h)
                # CPU bit decomposition is independent of the add-and-shift reference.
                bits = data[r].view("<u4")
                low, high = bits & 65535, bits >> 16
                x[index, :h] = high + ((low > 32768) | ((low == 32768) & ((high & 1) > 0)))
                if joint:
                    peers[peer, 128 * 4 * h :].reshape(128, 32)[index, :4] = dp[r]
            np.testing.assert_array_equal(actual, gold)
            outputs = np.tile(actual, (8, 1))
            outputs[0, 0] ^= 1
            outputs[7, -1] ^= 1
            self.assertEqual([r["differences"] for r in probe.compare(outputs, gold)], [1, 0, 0, 0, 0, 0, 0, 1])
            raw = np.zeros((3 * workers, 8, 4), dtype=np.int64)
            raw[:, 0] = probe.timer.PROTOCOL, 0, 100, 900
            raw[:, 1, 1] = range(len(raw))
            raw[:, 1, 2] = 1
            for lane in range(len(raw)):
                if lane % 3 == 0:
                    continue
                raw[lane, 0, 1] = 6
                for j in range(6):
                    tag = ((1 + j // 3) << 32) | (0x30200 + j % 3)
                    raw[lane, 2 + j] = 120 + 10 * j, 125 + 10 * j, tag, h + (int(joint) << 32) if j % 3 else 0
            self.assertEqual(len(probe.decode(raw, h, workers, joint)), 12)
            raw[1, 2, 2] += 1
            with self.assertRaises(ValueError):
                probe.decode(raw, h, workers, joint)

    def test_routes(self):
        source = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
        helpers = source[source.index("__simt_callee__") : source.index("// Smallest power")]
        convert = source[source.index("__simd_vf__ inline void vf_dx_block") : source.index("// AIV1 owns this UB")]
        comm = (ROOT / "csrc/comm/mega_moe_grad.hpp").read_text()
        body = comm[comm.index("struct DxRouteCache") : comm.index("template <bool Timed = true,")]
        body = body.replace("*>(16384 + ", "*>(ub + 16384 + ")
        code = "#define MEGAMOEGRAD_REUSE_ROUTES 1\n" + MOCK + "namespace simd {\n" + helpers + "}\n" + TYPES + convert + body + CHECK
        for prefetch in (0, 1):
            with self.subTest(prefetch=prefetch):
                self.run_stream(f"#define MEGAMOEGRAD_DX_PREFETCH {prefetch}\n" + code)

    def run_stream(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "stream"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-I", ROOT / "tests", "-x", "c++", "-", "-o", exe],
                input=code,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
