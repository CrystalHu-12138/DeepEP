"""Compare the saved BF16 SIMD U producer to the actual SIMT stripe on CPU."""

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
#include "mx_weight_mock.hpp"
#define __aicore__
#define __gm__
#define __simt_callee__
#define __simt_vf__
#define __launch_bounds__(n)
constexpr unsigned B = 256;
struct { unsigned x; } threadIdx;
uint32_t __float_as_uint(float x) { uint32_t v; memcpy(&v, &x, 4); return v; }
float __uint_as_float(uint32_t u) { float v; memcpy(&v, &u, 4); return v; }
float asc_reduce_add(float) { assert(false); return 0; }
// CANN simt_api/math_functions_impl.h explicitly handles NaN before __fminf.
float simt_min(float x, float y) { return std::isnan(x) ? y : std::fmin(x,y); }
#define fminf simt_min
using vector_float = Vec<float>;
vector_uint16_t asc_loadalign_unpack(uint16_t* p) {
    return map_lanes<vector_uint16_t>([&](unsigned i) { return i % 2 ? 0xbeef : p[i / 2]; });
}
vector_float asc_loadalign_brc_elem(float* p) { return asc_duplicate_scalar(*p); }
vector_bool asc_le(vector_float a, vector_float b, vector_bool) {
    return map_lanes<vector_bool>([&](unsigned i) { return i < 64 && a[i] <= b[i]; });
}
vector_float asc_neg(vector_float x, vector_bool) {
    return map_lanes<vector_float>([&](unsigned i) { return -x[i]; });
}
vector_float asc_exp(vector_float x, vector_bool) {
    return map_lanes<vector_float>([&](unsigned i) { return expf(x[i]); });
}
vector_float asc_div(vector_float a, vector_float b, vector_bool) {
    return map_lanes<vector_float>([&](unsigned i) { return a[i] / b[i]; });
}
vector_float asc_mul(vector_float a, vector_float b, vector_bool) {
    return map_lanes<vector_float>([&](unsigned i) { return a[i] * b[i]; });
}
void asc_storealign(float* p, vector_float x, vector_bool) { memcpy(p, x.data(), 256); }
void asc_copy_gm2ub(float* dst, float* src, unsigned n) { memcpy(dst, src, n); }
void asc_copy_ub2gm(float* dst, float* src, unsigned n) { memcpy(dst, src, n); }
"""

CHECK = r"""
void check(unsigned width, unsigned j, bool shared, float limit) {
    std::mt19937 rng(width + j);
    std::vector<uint16_t> gate(B * 2 * width, 0x7fc0);
    std::vector<float> prob(B), expected(B * B), actual(B * B + 2, -43.f);
    for (unsigned r = 0; r < B; ++r) {
        prob[r] = r % 17 ? int(rng()) * 0x1p-31f : 0.f;
        for (unsigned c = 0; c < B; ++c) {
            unsigned i = r * 2 * width + j * B + c, code = r * B + c;
            gate[i] = width == B ? code : simd::round_bf16(int(rng()) * 0x1p-26f);
            gate[i + width] = width == B ? code * 31337u + 7 : simd::round_bf16(int(rng()) * 0x1p-30f);
        }
    }
    auto p = shared ? nullptr : prob.data();
    for (threadIdx.x = 0; threadIdx.x < B; ++threadIdx.x)
        vf_stripe<false>(gate.data(), nullptr, p, nullptr, nullptr, expected.data(), B, width, j, limit);
    memset(ub, 0xa5, sizeof(ub));
    simd::activation(gate.data(), p, actual.data() + 1, width, j, limit);
    assert(!memcmp(expected.data(), actual.data() + 1, B * B * sizeof(float)));
    assert(actual.front() == -43.f && actual.back() == -43.f);
    for (unsigned i = 0; i < sizeof(ub); ++i)
        if (i < 16384 || i >= 81 * 1024) assert(ub[i] == 0xa5);
    for (auto e : {kUbEmpty, kInputFull, kOutputFull})
        for (unsigned i = 0; i < 8; ++i) assert(e.set[i] == (i < 4));
}
int main() {
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull})
        for (unsigned i = 0; i < 4; ++i) e->notify(i);
    for (float limit : {INFINITY, 1.f, 2.71828f}) {
        for (bool shared : {false, true}) {
            check(256, 0, shared, limit);
            for (unsigned j : {0u, 3u, 6u}) check(1792, j, shared, limit);
        }
    }
}
"""


class ActivationTest(unittest.TestCase):
    def test_saved_stripe_bitwise(self):
        src = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
        helpers = src[src.index("__simt_callee__") : src.index("// Smallest power")]
        stripe = src[src.index("// U1 has no dU") : src.index("void vf_cast_dx")]
        stripe = stripe[: stripe.rindex("__simt_vf__")]
        header = (ROOT / "csrc/simd/activation.hpp").read_text()
        body = header[header.index("__simd_callee__") : header.rindex("}  // namespace")]
        body = body.replace("*>(base)", "*>(ub + base)").replace(
            "*>(slots + slot * bytes)", "*>(ub + slots + slot * bytes)"
        )
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "activation"
            subprocess.run(
                [
                    "c++",
                    "-I",
                    ROOT / "tests",
                    "-std=c++17",
                    "-O2",
                    "-ffp-contract=off",
                    "-fno-strict-aliasing",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    exe,
                ],
                input=MOCK + "namespace simd {\n" + helpers + body + "}\n" + stripe + CHECK,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
