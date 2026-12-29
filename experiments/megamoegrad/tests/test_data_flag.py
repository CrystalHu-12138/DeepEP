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
#include <layout/mega_moe_grad.hpp>
#include <cassert>
#include <vector>
#include <algorithm>
using namespace deep_ep::mega_moe_grad;
using W = layout::Wire;
int main() {
    layout::KernelArgs a{};
    a.config = {3584,1792,8,4096,8,56,0,8,32,4096,32768};
    Workspace w(a);
    assert(w.arena.packed.address(0,15)+w.arena.packed.stride_bytes<=w.arena.packed_shared.offset);
    assert(w.arena.dw_done.address(0,15)+w.arena.dw_done.stride_bytes<=w.arena.control_bytes);
    assert(W::w2==6623744 && W::weight==19870720);
    for (auto b : {w.wire_tx,w.wire_rx,w.grad_rx,w.grad_tx})
        assert(b.offset%512==0 && b.stride_bytes%512==0);
    assert(w.wire_rx.address(0,16)<=w.grad_tx.offset);
    assert(w.grad_rx.address(0,112)<=w.confirmed.offset);
    for(unsigned pe=0;pe<8;pe++) for(unsigned j=8;j<16;j++) {
        unsigned seen[224]{};
        for(unsigned core=0;core<32;core++) {
            for(unsigned m=(core-pe-2*j)&3;m<14;m+=4) ++seen[m*8+(core>>2)];
            for(unsigned m=(core-4*j)&7;m<28;m+=8) ++seen[112+m*4+(core>>3)];
        }
        unsigned pos=0;
        for(unsigned i=0;i<224;i++) {
            auto k=(i+112)%224;
            assert(seen[k]==1 && W::offset(k)==pos && pos%512==0);
            assert(W::size(k)==(k<112?229376:458752));
            pos+=W::size(k)+512;
        }
        assert(pos==W::dw && pos==12*W::n+112*1024);
    }
}
"""


class WireTest(unittest.TestCase):
    def test_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c_api").mkdir()
            (root / "c_api/asc_simd.h").write_text(MOCK)
            subprocess.run(["c++", "-std=c++17", "-DMEGAMOEGRAD_URMA=1", "-DMEGAMOEGRAD_ADMIT=1",
                            "-DMEGAMOEGRAD_EXPERT_PULL=1", "-DMEGAMOEGRAD_DATA_FLAG=2",
                            "-I", tmp, "-I", ROOT / "csrc", "-x", "c++", "-", "-o", root / "wire"],
                           input=CHECK, text=True, check=True)
            subprocess.run([root / "wire"], check=True)


if __name__ == "__main__":
    unittest.main()
