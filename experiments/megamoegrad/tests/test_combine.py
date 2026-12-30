"""Run the device Combine loops on CPU against the original SIMT implementation."""

from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MOCK = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include "mx_weight_mock.hpp"
#define __gm__
#define __aicore__
#define __simt_callee__
#define __simt_vf__
#define __launch_bounds__(n)
namespace layout { constexpr unsigned BLOCK_M = 256; }
constexpr unsigned B = layout::BLOCK_M, PAT_VL64 = 64;
struct { unsigned x; } threadIdx;
uint32_t __float_as_uint(float x) { uint32_t v; memcpy(&v, &x, 4); return v; }
float __uint_as_float(uint32_t x) { float v; memcpy(&v, &x, 4); return v; }
using vector_float = Vec<float>;
void asc_loadalign(vector_float& v, float* p) { memcpy(v.data(), p, 256); }
void asc_add(vector_float& dst, vector_float x, vector_float y, vector_bool mask) { dst = asc_add(x, y, mask); }
vector_uint16_t asc_loadalign_unpack(uint16_t* p) {
    return map_lanes<vector_uint16_t>([&](unsigned i) { return i % 2 ? 0xffff : p[i / 2]; });
}
vector_uint16_t asc_pack_to_low(vector_uint32_t x) {
    return map_lanes<vector_uint16_t>([&](unsigned i) { return i < 64 ? x[i] : 0; });
}
void asc_copy_gm2ub(float* dst, float* src, unsigned n) { memcpy(dst, src, n); }
uint16_t* output;
std::vector<unsigned> writes;
void asc_copy_ub2gm(uint16_t* dst, uint16_t* src, unsigned n) {
    for (unsigned i = 0; i < n / 2; ++i) assert(++writes.at(dst - output + i) == 1);
    memcpy(dst, src, n);
}
enum { PIPE_MTE2, PIPE_S };
unsigned drains;
Event scalar;
template <int Src, int Dst> struct PipeEvent {
    unsigned id;
    void notify() const {
        for (auto e : {kUbEmpty, kInputFull, kOutputFull})
            for (unsigned i = 0; i < 8; ++i) assert(e.set[i] == (i < 2));
        scalar.notify(id);
    }
    void wait() const { scalar.wait(id); ++drains; }
};
"""

CHECK = r"""
void check(unsigned tokens, unsigned h, unsigned workers, bool shared) {
    std::mt19937 rng(h + tokens);
    unsigned stride = B * h + 512;
    std::vector<float> initial((tokens + B - 1) / B * stride);
    for (auto& x : initial) x = int(rng()) * 0x1p-23f;
    std::vector<uint16_t> dx(tokens * 8 * 2 * h, 0x7fc0), got(tokens * h), expected(tokens * h);
    for (unsigned r = 0; r < tokens * 8; ++r)
        for (unsigned i = 0; i < h; ++i)
            dx[r * 2 * h + i] = i >= 4 && r % 11 ? simd::round_bf16(int(rng()) * 0x1p-24f) : 0;
    // Two opposite tie parities, ordered cancellation, and two half-ULPs.
    initial[0] = 1.f; initial[1] = -1.0078125f; initial[2] = 0x1p24f; initial[3] = 1.f;
    dx[0] = 0x3b80; dx[1] = 0xbb80;
    dx[2] = 0x3f80; dx[2 * h + 2] = 0xcb80;
    dx[3] = dx[2 * h + 3] = 0x3b80;
    auto p = shared ? initial.data() : nullptr;
    for (threadIdx.x = 0; threadIdx.x < B; ++threadIdx.x)
        vf_combine(dx.data(), p, stride, expected.data(), 0, 1, tokens, h, 8);
    output = got.data();
    writes.assign(got.size(), 0);
    memset(ub, 0xcd, sizeof(ub));
    drains = 0;
    for (unsigned core = workers; core--;)
        simd::combine8(dx.data(), p, stride, output, core, workers, tokens, h);
    assert(drains == workers && got == expected);
    for (auto n : writes) assert(n == 1);
    for (unsigned i = 0; i < 16 * 1024; ++i) assert(ub[i] == 0xcd);
    if (shared) assert(got[0] == 0x3f80 && got[1] == 0xbf82 && got[2] == 0 && got[3] == 0x3f81);
}
int main() {
    // Keep both dW event indices live throughout every Combine call.
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull}) { e->notify(0); e->notify(1); }
    for (bool shared : {false, true}) {
        check(1, 256, 8, shared);
        check(17, 1856, 3, shared);
        check(257, 3584, 64, shared);
        check(13, 4096, 1, shared);
    }
}
"""


class CombineTest(unittest.TestCase):
    def test_clear_dx_prefix(self):
        src = (ROOT / "csrc/comm/metadata.hpp").read_text()
        start = src.index("__simd_vf__ inline void zero_dx_tile")
        body = src[start:src.index("#endif", start)].replace("*>(16384)", "*>(::ub + 16384)")
        ops = r"""
void asc_storealign(float* p, vector_float x, vector_bool) { memcpy(p, x.data(), 256); }
enum class asc_store_l2_cache_mode { NORMAL_FIRST_VICTIM };
void asc_copy_ub2gm_align(uint8_t* dst, uint8_t* src, unsigned n, unsigned bytes,
                         asc_store_l2_cache_mode, unsigned out_step, unsigned in_step) {
    assert(n > 0 && n <= 16);
    for (unsigned i = 0; i < n; ++i) memcpy(dst + i*out_step, src + i*in_step, bytes);
}
"""
        check = r"""
int main() {
    for (unsigned lanes : {56,64}) for (unsigned rows : {0,1,65,1023,1024,1031}) {
        std::vector<float> dst((rows + 1) * 3584, 7.0f);
        memset(ub, 0xff, sizeof(ub));
        for (unsigned i = 0; i < lanes; ++i) clear_dx_tiles(dst.data(), rows, i, lanes);
        for (unsigned i = 0; i < dst.size(); ++i)
            assert(dst[i] == (i / 3584 < rows && i % 3584 < 1792 ? 0.0f : 7.0f));
        for (bool bit : kOutputFull.set) assert(!bit);
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "clear"
            subprocess.run(
                ["c++", "-I", ROOT / "tests", "-std=c++17", "-O2", "-fno-strict-aliasing", "-x", "c++", "-", "-o", exe],
                input=MOCK + ops + body + check, text=True, check=True,
            )
            subprocess.run([exe], check=True, timeout=15)

    def test_dw_reduction_slots(self):
        src = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
        start = src.index("// Add one FP32 weight")
        body = src[start:src.index("}  // namespace", start)].replace("*>(16384 + slot", "*>(ub + 16384 + slot")
        block = next(line for line in src.splitlines() if line.startswith("constexpr uint32_t kDwBlock"))
        ops = r"""
void asc_storealign(float* p, vector_float x, vector_bool) { memcpy(p, x.data(), 256); }
void asc_copy_ub2gm(float* dst, float* src, unsigned n) { memcpy(dst, src, n); }
"""
        check = r"""
int main() {
    for (unsigned n : {64, 4096, 8192, 57344, 65536, 114688}) {
        std::vector<float> dst(n + 64), src(n), gold(n + 64);
        for (unsigned i = 0; i < n; ++i) {
            dst[i] = i * 0.25f;
            src[i] = float(int(i % 177) - 80);
            gold[i] = dst[i] + src[i];
        }
        auto baseline = dst;
        add_weight(baseline.data(), src.data(), n, 0, 1);
        add_weight<true>(dst.data(), src.data(), n, 0, 1);
        assert(dst == gold && baseline == gold);
        for (auto e : {kUbEmpty, kInputFull, kOutputFull})
            for (bool bit : e.set) assert(!bit);
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "reduce"
            subprocess.run(
                ["c++", "-I", ROOT / "tests", "-std=c++17", "-O2", "-fno-strict-aliasing", "-x", "c++", "-", "-o", exe],
                input=MOCK + ops + block + body + check, text=True, check=True,
            )
            subprocess.run([exe], check=True, timeout=15)

    def test_bitwise_and_slot_isolation(self):
        src = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
        helpers = src[src.index("__simt_callee__") : src.index("// Smallest power")]
        body = src[src.index("constexpr uint32_t kDwBlock") : src.index("// Add one FP32 weight")]
        body = body.replace("*>(base + slot * bytes)", "*>(ub + base + slot * bytes)")
        pipeline = (ROOT / "csrc/mega_moe_grad.hpp").read_text()
        original = pipeline[
            pipeline.index("// A7 writes") : pipeline.index("template <typename Timer>\n__aicore__ inline void reduce(")
        ]
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "combine"
            subprocess.run(
                ["c++", "-I", ROOT / "tests", "-std=c++17", "-O2", "-fno-strict-aliasing", "-x", "c++", "-", "-o", exe],
                input=MOCK + "namespace simd {\n" + helpers + body + "}\n" + original + CHECK,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
