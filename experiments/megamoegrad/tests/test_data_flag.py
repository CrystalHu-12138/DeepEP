"""CPU verification of the device wire offsets, bank boundaries and shard owners."""
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .test_pipeline import ROOT, MOCK
else:
    from test_pipeline import ROOT, MOCK


CHECK = r"""
#include <scheduler/mega_moe_grad.hpp>
#include <cassert>
#include <vector>
#include <algorithm>
using namespace deep_ep::mega_moe_grad;
using W = layout::Wire;
int main() {
#if MEGAMOEGRAD_DGRAD_CORES
    using namespace deep_ep::mega_moe_grad::pipeline;
    for (uint32_t d=10; d<=16; ++d) for (uint32_t s=0; s<16; ++s) {
        for (uint32_t n : {56,112,196,392}) {
            std::vector<uint32_t> seen(n);
            for (block_idx=0; block_idx<28; ++block_idx) {
                TileRange t{};
                const uint32_t first = n<196 ? 0 : d;
                t.partition(n,first,n<196 ? d : 28-d,s);
                while (t.bits) {
                    auto index=t.at(t.bits,28);
                    assert(index<n && !seen[index]++);
                    t.pop(t.bits);
                }
            }
            for (auto n:seen) assert(n==1);
        }
    }
    block_idx=0;
#endif
    layout::KernelArgs a{};
    a.config = {3584,1792,8,4096,8,56,0,8,W::workers,4096,32768};
    Workspace w(a);
    assert(w.arena.packed.address(0,15)+w.arena.packed.stride_bytes<=w.arena.packed_shared.offset);
    assert(w.arena.dw_done.address(0,15)+w.arena.dw_done.stride_bytes<=w.arena.control_bytes);
    assert(W::w2==6623744 && W::weight==19870720);
    for (auto b : {w.wire_tx,w.wire_rx,w.grad_rx,w.grad_tx})
        assert(b.offset%512==0 && b.stride_bytes%512==0);
    assert(w.wire_rx.address(0,16)<=w.grad_tx.offset);
    assert(w.grad_rx.address(0,112)<=w.confirmed.offset);
    for(unsigned pe=0;pe<8;pe++) for(unsigned j=8;j<16;j++) {
        unsigned seen[W::shards]{};
        for(unsigned core=0;core<W::workers;core++) {
            for(unsigned m=(core-pe-2*j)&3;m<14;m+=4) ++seen[m*W::down+(core>>2)];
            if(W::workers==28) {
                for(unsigned m=(core-pe-2*j)&3;m<28;m+=4) ++seen[98+m*7+(core>>2)];
            } else {
                for(unsigned m=(core-4*j)&7;m<28;m+=8) ++seen[112+m*4+(core>>3)];
            }
        }
        unsigned pos=0;
        for(unsigned i=0;i<W::shards;i++) {
            auto k=(i+W::boundary)%W::shards;
            assert(seen[k]==1 && W::offset(k)==pos && pos%512==0);
            assert(W::size(k)==(W::workers==28?262144:(k<112?229376:458752)));
            pos+=W::size(k)+512;
        }
        assert(pos==W::dw && pos==12*W::n+W::shards*512);
    }
}
"""


class WireTest(unittest.TestCase):
    def test_layout(self):
        for grid in (28, 32):
            with self.subTest(grid=grid):
                self.check_layout(grid)

    def check_layout(self, grid):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c_api").mkdir()
            (root / "c_api/asc_simd.h").write_text(MOCK)
            subprocess.run(["c++", "-std=c++17", "-DMEGAMOEGRAD_URMA=1", "-DMEGAMOEGRAD_ADMIT=1",
                            f"-DMEGAMOEGRAD_QPS={grid}",
                            f"-DMEGAMOEGRAD_DGRAD_CORES={14 if grid==28 else 0}",
                            "-DMEGAMOEGRAD_EXPERT_PULL=1", "-DMEGAMOEGRAD_DATA_FLAG=2",
                            "-I", tmp, "-I", ROOT / "csrc", "-x", "c++", "-", "-o", root / "wire"],
                           input=CHECK, text=True, check=True)
            subprocess.run([root / "wire"], check=True)


if __name__ == "__main__":
    unittest.main()
