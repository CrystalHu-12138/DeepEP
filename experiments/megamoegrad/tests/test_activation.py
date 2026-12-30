"""Compare compiled SIMD and SIMT stripes, including pre-reduction dP lane order."""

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


SIMD = r"""
#include "mx_weight_mock.hpp"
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
void asc_storealign(float* p, vector_float x, vector_bool mask) {
    for (unsigned i = 0; i < 64; ++i) if (mask[i]) p[i] = x[i];
}
void asc_copy_gm2ub(float* dst, float* src, unsigned n) { memcpy(dst, src, n); }
void asc_copy_ub2gm(float* dst, float* src, unsigned n) { memcpy(dst, src, n); }
"""

GRAD_MOCK = r"""
constexpr int PAT_VL32 = 32;
vector_float asc_loadalign(float* p) {
    vector_float v;
    memcpy(v.data(), p, 256);
    return v;
}
vector_float asc_gather(vector_float x, vector_uint32_t k) {
    return map_lanes<vector_float>([&](unsigned i) { return x.at(k[i]); });
}
vector_float asc_abs(vector_float x, vector_bool) {
    return map_lanes<vector_float>([&](unsigned i) { return fabsf(x[i]); });
}
vector_float asc_fma(vector_float x, vector_float y, vector_float z, vector_bool m) {
    return map_lanes<vector_float>([&](unsigned i) { return m[i] ? std::fma(x[i], y[i], z[i]) : 0.f; });
}
namespace cce { using dim3 = unsigned; }
bool drained, visible;
float* staging;
struct Copy { float *dst, *src; unsigned bytes; };
std::vector<Copy> pending[2];
unsigned current, z_writes, lane_writes;
// Only read the UB source when the matching MTE3 credit is consumed.
void wait_slot(unsigned event) {
    assert(event == 4 || event == 5);
    kUbEmpty.wait(event);
    current = event - 4;
    auto& q = pending[current];
    for (auto t : q) memcpy(t.dst, t.src, t.bytes);
    q.clear();
}
void queue_copy(float* dst, float* src, unsigned n) {
    if (n == 4096) {
        assert(dst == staging + lane_writes * 1024 && current == 1);
        ++lane_writes;
    } else {
        assert(n == 8192);
        ++z_writes;
    }
    pending[current].push_back({dst, src, n});
}
constexpr int DSB_DDR = 1;
void asc_sync() {
    assert(pending[0].empty() && pending[1].empty());
    for (auto e : {kUbEmpty, kInputFull, kOutputFull})
        for (unsigned i = 4; i < 8; ++i) assert(!e.set[i]);
    drained = true;
}
void asc_sync_data_barrier(int kind) {
    assert(drained && kind == DSB_DDR);
    visible = true;
}
template<auto F>
void asc_vf_call(unsigned threads, float* sums, float* partial) {
    assert(visible && sums == staging && threads == B);
    for (unsigned tid = B; tid--;) {
        threadIdx.x = tid;
        row = tid / 32;
        F(sums, partial);
    }
}
"""

CHECK_GRAD = r"""
void check_grad(unsigned width, unsigned j, float limit, bool shared) {
    std::mt19937 rng(125 + width + j);
    std::vector<uint16_t> gate(B * 2 * width);
    std::vector<float> du(B * width), prob(B), expected(2 * B * B), actual(2 * B * B + 2, -43.f);
    std::vector<float> ref_dp(width + 2, -17.f), out_dp(width + 2, -17.f);
    for (auto& d : du) d = int(rng()) * 0x1p-30f;
    for (auto& g : gate) g = simd::round_bf16(int(rng()) * 0x1p-28f);
    for (unsigned r = 0; r < B; ++r) {
        prob[r] = r % 17 ? int(rng()) * 0x1p-31f : 0.f;
        auto g = gate.data() + r * 2 * width + j * B;
        for (unsigned c = 0; c < 4; ++c) {
            g[c] = g[c + width] = (c & 1 ? 0x8000 : 0) | (c & 2 ? 0x3f80 : 0);
        }
    }
    auto p = shared ? nullptr : prob.data();
    auto vf = std::isinf(limit) ? vf_stripe<true, true> : vf_stripe<true>;
    for (unsigned tid = B; tid--;) {
        threadIdx.x = tid;
        row = tid / 32;
        vf(gate.data(), nullptr, p, du.data(), ref_dp.data() + 1, expected.data(), B, width, j, limit);
    }
    float reference[B][32];
    memcpy(reference, lanes, sizeof(lanes));
    memset(lanes, 0xa5, sizeof(lanes));
    memset(ub, 0x55, sizeof(ub));
    constexpr unsigned tile = B * 264 / sizeof(float);
    std::vector<float> zh(2 * (width / B) * tile + 2, -19.f);
    staging = zh.data() + 1 + j * tile;
    drained = visible = false;
    z_writes = lane_writes = 0;
    simd::activation_grad(gate.data(), p, du.data(), actual.data() + 1, staging, width, j, limit);
    asc_sync();
    assert(z_writes == 64 && lane_writes == (shared ? 0u : 8u));
    asc_sync_data_barrier(DSB_DDR);
    if (!shared) simd::grad_dot(staging, out_dp.data() + 1, j);
    if (!shared) assert(!memcmp(reference, staging, sizeof(reference)));
    for (unsigned i = 0; i < zh.size(); ++i)
        if (shared || i <= j * tile || i > j * tile + B * 32) assert(zh[i] == -19.f);
    assert(!memcmp(expected.data(), actual.data() + 1, expected.size() * sizeof(float)));
    assert(actual.front() == -43.f && actual.back() == -43.f);
    if (!shared) assert(!memcmp(reference, lanes, sizeof(lanes)));
    assert(!memcmp(ref_dp.data(), out_dp.data(), out_dp.size() * sizeof(float)));
    for (unsigned i = 0; i < sizeof(ub); ++i)
        if (i < (shared ? 25 : 16) * 1024 || i >= 89 * 1024) assert(ub[i] == 0x55);
    for (auto e : {kUbEmpty, kInputFull, kOutputFull})
        for (unsigned i = 0; i < 8; ++i) assert(e.set[i] == (i < 4));
}
int main() {
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull})
        for (unsigned i = 0; i < 4; ++i) e->notify(i);
    for (float limit : {INFINITY, 1.f, 2.71828f})
        for (bool shared : {false, true}) {
            check_grad(256, 0, limit, shared);
            for (unsigned j : {0u, 3u, 6u}) check_grad(1792, j, limit, shared);
        }
}
"""

CHECK_SIMD = r"""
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
        self.run_check(CHECK)

    def test_saved_simd_bitwise(self):
        self.run_check(CHECK_SIMD, SIMD)

    def test_saved_grad_simd_bitwise(self):
        self.run_check(CHECK_GRAD, SIMD + GRAD_MOCK, grad=True)

    def test_gate_dma_bitwise(self):
        self.run_check(CHECK_SIMD, SIMD, gate_dma=True)
        self.run_check(CHECK_GRAD, SIMD + GRAD_MOCK, grad=True, gate_dma=True)

    def run_check(self, check, mock="", grad=False, gate_dma=False):
        src = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
        helpers = src[src.index("__simt_callee__") : src.index("// Smallest power")]
        stripe = src[src.index("// U1 has no dU") : src.index("void vf_cast_dx")]
        stripe = stripe[: stripe.rindex("__simt_vf__")]
        header = (ROOT / "csrc/simd/activation.hpp").read_text()
        body = header[header.index("__simd_callee__") : header.rindex("}  // namespace")]
        if grad:
            # Bisheng -O3 emits FFMA for these two expressions. Contract only
            # these sites on the CPU, independently of the host compiler/ISA.
            for expr, fma in (
                ("sum += d * (silu * b)", "sum = std::fma(d, silu * b, sum)"),
                ("1.0f + a * (1.0f - sig)", "std::fma(a, 1.0f - sig, 1.0f)"),
            ):
                self.assertEqual(stripe.count(expr), 1)
                stripe = stripe.replace(expr, fma)
            header = (ROOT / "csrc/simd/activation_grad.hpp").read_text()
            grad_body = header[header.index("template <bool Shared, uint16_t Rows>") : header.rindex("}  // namespace")]
            body += grad_body.replace("asc_copy_ub2gm(", "queue_copy(").replace("kUbEmpty.wait(", "wait_slot(")
        body = body.replace("*>(base)", "*>(ub + base)").replace(
            "*>(slots + slot * bytes)", "*>(ub + slots + slot * bytes)"
        )
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "activation"
            subprocess.run(
                [
                    "c++",
                    f"-DMEGAMOEGRAD_GATE_DMA={int(gate_dma)}",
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
                input=MOCK + mock + "namespace simd {\n" + helpers + (body if mock else "") + "}\n" + stripe + check,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
