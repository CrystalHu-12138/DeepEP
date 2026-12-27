"""Compare both compiled SIMT stripe bodies, including pre-reduction dP lane order."""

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
constexpr unsigned B = 256;
struct { unsigned x; } threadIdx;
float __uint_as_float(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
uint32_t __float_as_uint(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
unsigned row;
float lanes[B][32];
float asc_reduce_add(float x) {
    // Run lane zero last. Check each input to REDUX separately from the CPU sum.
    auto values = lanes[row];
    row += 8;
    unsigned lane = threadIdx.x % 32;
    values[lane] = x;
    if (lane) return 0;
    float sum = 0;
    for (unsigned i = 0; i < 32; ++i) sum += values[i];
    return sum;
}
"""

CHECK = r"""
template<bool backward>
void check(unsigned width, unsigned j, bool shared, bool sweep) {
    std::mt19937 rng(width + j);
    std::vector<uint16_t> gate(B * 2 * width, 0x7fc0);
    std::vector<float> du(B * width), prob(B);
    for (auto& x : du) x = int(rng()) * 0x1p-30f;
    for (unsigned r = 0; r < B; ++r) {
        prob[r] = r % 17 ? int(rng()) * 0x1p-31f : 0;
        for (unsigned c = 0; c < B; ++c) {
            unsigned i = r * 2 * width + j * B + c, code = r * B + c;
            gate[i] = sweep ? code : simd::round_bf16(int(rng()) * 0x1p-26f);
            gate[i + width] = sweep ? (code * 31337u + 7) : simd::round_bf16(int(rng()) * 0x1p-30f);
        }
    }
    std::vector<float> out[2], dp[2];
    float reference[B][32]{};
    for (unsigned fast = 0; fast < 2; ++fast) {
        out[fast].assign((backward ? 2 : 1) * B * B, fast ? -1.f : 1.f);
        dp[fast].assign(width, -7.f);
        auto vf = fast ? vf_stripe<backward, true> : vf_stripe<backward>;
        for (unsigned tid = B; tid--;) {
            threadIdx.x = tid;
            row = tid / 32;
            vf(gate.data(), nullptr, shared ? nullptr : prob.data(), du.data(), dp[fast].data(), out[fast].data(),
               B, width, j, INFINITY);
        }
        if (!fast) memcpy(reference, lanes, sizeof(lanes));
        if (shared || !backward) for (auto x : dp[fast]) assert(x == -7.f);
    }
    assert(!memcmp(out[0].data(), out[1].data(), out[0].size() * sizeof(float)));
    assert(!memcmp(reference, lanes, sizeof(lanes)));
    assert(!memcmp(dp[0].data(), dp[1].data(), width * sizeof(float)));
}
int main() {
    for (bool shared : {false, true}) {
        check<false>(256, 0, shared, true);
        check<true>(256, 0, shared, true);
        for (unsigned j : {0u, 3u, 6u}) {
            check<false>(1792, j, shared, false);
            check<true>(1792, j, shared, false);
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
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "activation"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-x", "c++", "-", "-o", exe],
                input=MOCK + "namespace simd {\n" + helpers + "}\n" + stripe + CHECK,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
