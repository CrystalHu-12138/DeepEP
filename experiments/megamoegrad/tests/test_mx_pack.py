"""Run the device pack loops on CPU with a two-pass SIMT max reduction."""

from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MOCK = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#define __gm__
#define __aicore__
#define __simt_callee__
#define __simt_vf__
#define __launch_bounds__(n)
#define __ASC_SATFINITE 0
#define __ASC_E4M3 0
namespace layout { constexpr unsigned BLOCK_M = 256; }
struct { unsigned x; } threadIdx;
uint32_t __float_as_uint(float x) { uint32_t v; memcpy(&v, &x, 4); return v; }
float __uint_as_float(uint32_t x) { float v; memcpy(&v, &x, 4); return v; }
// Fingerprint the FP32 input to the unchanged CANN conversion intrinsic.
uint8_t __asc_cvt_float_to_fp8(float x, int, int) {
    uint32_t u = __float_as_uint(x);
    return (u ^ (u >> 8) ^ (u >> 16) ^ (u >> 24)) & 255;
}
std::vector<float> maxima;
unsigned cursor;
float asc_reduce_max(float x) {
    if (cursor == maxima.size()) maxima.push_back(0);
    float& m = maxima.at(cursor++);
    return m = fmaxf(m, x);
}
"""

CHECK = r"""
float reference(unsigned q, unsigned sf) {
    unsigned mag = q & 127;
    float x = mag < 8 ? float(mag) / 512 : __uint_as_float((mag + 960u) << 20);
    return std::ldexp(q & 128 ? -x : x, int(sf) - 127);
}

void check(unsigned lines, unsigned depth, unsigned tile, unsigned cores) {
    std::mt19937 rng(lines * depth + cores);
    std::vector<uint8_t> src(lines * depth), sf(src.size() / 32);
    for (auto& v : src) v = rng();
    for (auto& v : sf) v = rng();
    std::vector<uint8_t> expected(src.size() + sf.size());
    for (unsigned r = 0; r < lines; ++r) {
        for (unsigned k = 0; k < depth; k += 32) {
            float a[32], mx = 0;
            for (unsigned i = 0; i < 32; ++i) {
                a[i] = reference(src[r * depth + k + i], sf[r / 32 * depth + k + i]);
                mx = fmaxf(mx, fabsf(a[i]));
            }
            unsigned e = get_scale_exponent(mx);
            auto p = expected.data() + ((r / tile) * (depth / 128) + k / 128) * tile * 132;
            unsigned l = r % tile, j = k / 32 % 4;
            p[tile * 128 + (l / 16 * 2 + j / 2) * 32 + l % 16 * 2 + j % 2] = e;
            for (unsigned i = 0; i < 32; ++i)
                p[(j * tile + l) * 32 + i] = encode_fp8(a[i], e);
        }
    }
    for (bool full : {false, true}) {
        std::vector<uint8_t> out(expected.size(), 0xa5);
        for (unsigned c = 0; c < cores; ++c) {
            for (unsigned w = 0; w < 8; ++w) {
                maxima.clear();
                for (unsigned i = 0; i < 64; ++i) {
                    cursor = 0;
                    threadIdx.x = 32 * w + i % 32;
                    auto run = full ? vf_pack<false, true> : vf_pack<false>;
                    run(src.data(), sf.data(), out.data(), Format::kWeight, lines, depth, 0, tile, c, cores);
                }
            }
        }
        assert(out == expected);
    }
}

template<bool dw, unsigned tile>
void check_stripe() {
    std::vector<float> src(256 * 256);
    std::mt19937 rng(17);
    for (auto& f : src) f = int(rng()) * 0x1p-27f;
    std::vector<uint8_t> expected(256 * 264, 0), actual(expected.size(), 0xa5);
    for (int variant = 0; variant < 2; ++variant) {
        auto run = variant ? vf_pack<dw, false, tile> : vf_pack<dw>;
        for (unsigned w = 0; w < 8; ++w) {
            maxima.clear();
            for (unsigned t = 0; t < (dw ? 32 : 64); ++t) {
                cursor = 0;
                threadIdx.x = w * 32 + t % 32;
                run(reinterpret_cast<uint8_t*>(src.data()), nullptr, (variant ? actual : expected).data(),
                    Format::kFloat, 256, 256, 0, tile, 0, 1);
            }
        }
    }
    assert(expected == actual);
}

int main() {
    check_stripe<true,128>();
    check_stripe<true,256>();
    check_stripe<false,256>();
    for (unsigned q = 0; q < 256; ++q)
        for (unsigned sf = 0; sf < 256; ++sf)
            assert(__float_as_uint(decode_fp8(q, sf)) == __float_as_uint(reference(q, sf)));
    check(128, 128, 128, 1);
    check(256, 256, 256, 64);
    check(512, 768, 256, 3);
    check(1792, 3584, 256, 32);
    check(3584, 3584, 256, 32);
}
"""


class MxPackTest(unittest.TestCase):
    def test_fp8_and_weight_layout(self):
        source = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
        body = source[source.index("constexpr uint32_t kNumThreads") : source.index("void vf_gather_prob_grad")]
        body = body[: body.rindex("__simt_vf__")]
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "pack"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", exe],
                input=MOCK + body + CHECK,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
