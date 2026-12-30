"""Compare SIMD and SIMT MXFP8 weight, pair and activation packing on CPU."""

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
// 950 DT SIMT returns 0x7f for either infinity even with SATFINITE.
uint8_t __asc_cvt_float_to_fp8(float x, int, int) {
    if (!std::isfinite(x)) return 0x7f;
    unsigned sign = std::signbit(x) ? 128 : 0;
    x = fabsf(x);
    if (x >= 448) return sign | 126;
    if (x < 0x1p-6f) return sign | unsigned(std::nearbyint(x * 512));
    unsigned u = __float_as_uint(x);
    return sign | (((u + 0x7ffff + ((u >> 20) & 1)) >> 20) - 960);
}
std::vector<float> maxima;
unsigned cursor;
float asc_reduce_max(float x) {
    if (cursor == maxima.size()) maxima.push_back(0);
    float& m = maxima.at(cursor++);
    return m = fmaxf(m, x);
}
"""

PANEL_MOCK = r"""
using vector_float = Vec<float>;
constexpr unsigned PAT_VL64 = 64, PAT_VL8 = 8;
enum class asc_position_quarter_mode {
    DISPERSE_FIRST_QUARTER, DISPERSE_SECOND_QUARTER, DISPERSE_THIRD_QUARTER, DISPERSE_FOURTH_QUARTER
};
enum class asc_store_l2_cache_mode { NORMAL_FIRST_VICTIM };
void asc_copy_ub2gm_align(uint8_t* dst, uint8_t* src, unsigned n, unsigned bytes, asc_store_l2_cache_mode,
                          unsigned dst_stride, unsigned src_stride) {
    for (unsigned i = 0; i < n; ++i) memcpy(dst + i * dst_stride, src + i * src_stride, bytes);
}
vector_uint8_t asc_loadalign(uint8_t* ptr) {
    vector_uint8_t v;
    memcpy(v.data(), ptr, 256);
    return v;
}
vector_uint32_t asc_gather(uint32_t* src, vector_uint32_t index, vector_bool mask) {
    return map_lanes<vector_uint32_t>([&](unsigned i) { return mask[i] ? src[index[i]] : 0; });
}
void asc_loadalign_deintlv(vector_float& even, vector_float& odd, float* x) {
    for (unsigned i = 0; i < 64; ++i) {
        even[i] = x[2 * i];
        odd[i] = x[2 * i + 1];
    }
}
template<class V>
void asc_deintlv(V& even, V& odd, V a, V b) {
    unsigned half = a.size() / 2;
    for (unsigned i = 0; i < a.size(); ++i) {
        auto& v = i < half ? a : b;
        even[i] = v[2 * (i % half)];
        odd[i] = v[2 * (i % half) + 1];
    }
}
vector_uint32_t asc_reduce_max_datablock(vector_uint32_t x, vector_bool mask) {
    vector_uint32_t peaks{};
    for (unsigned i = 0; i < 64; ++i)
        if (mask[i]) peaks[i / 8] = std::max(peaks[i / 8], x[i]);
    return peaks;
}
vector_float asc_loadalign(float* ptr) {
    vector_float v;
    memcpy(v.data(), ptr, 256);
    return v;
}
vector_float asc_mul(vector_float a, vector_float b, vector_bool m) {
    return map_lanes<vector_float>([&](unsigned i) { return m[i] ? a[i] * b[i] : 0; });
}
template<class Quarter>
vector_uint8_t asc_float2e4m3_rn_sat(vector_float x, vector_bool mask, Quarter) {
    vector_uint8_t out{};
    for (unsigned i = 0; i < 64; ++i)
        if (mask[i]) {
            // Independent E4M3 round-to-nearest-even using the target binade.
            float a = std::min(std::fabs(x[i]), 448.f);
            int e = a < 0x1p-6f ? -6 : std::ilogb(a);
            unsigned code = (e + 6) * 8 + unsigned(std::nearbyint(std::ldexp(a, 3 - e)));
            out[4 * i + unsigned(Quarter::value)] = code | (std::signbit(x[i]) ? 128 : 0);
        }
    return out;
}
vector_uint16_t asc_pack_to_low(vector_uint32_t x) {
    return map_lanes<vector_uint16_t>([&](unsigned i) { return i < 64 ? x[i] : 0; });
}
"""

CHECK = r"""
float reference(unsigned q, unsigned sf) {
    unsigned mag = q & 127;
    float x = mag < 8 ? float(mag) / 512 : __uint_as_float((mag + 960u) << 20);
    return std::ldexp(q & 128 ? -x : x, int(sf) - 127);
}

void check_mx_overflow() {
    unsigned counts[2]{};
    for (unsigned q = 0; q < 256; ++q) for (unsigned sf = 0; sf < 256; ++sf) {
        // Independent E4M3 normal exponent (bias 7) plus E8M0 (bias 127).
        const int exponent = int((q & 127) >> 3) - 7 + int(sf) - 127;
        float x = decode_fp8(q, sf);
        assert(std::isinf(x) == (exponent > 127));
        if (exponent <= 127) continue;
        assert(std::signbit(x) == (q >= 128));
        assert(get_scale_exponent(fabsf(x)) == 247);
        assert(encode_fp8(x, 247) == (q < 128 ? 0x7e : 0xfe));
        ++counts[q >> 7];
    }
    assert(counts[0] == 360 && counts[1] == 360);
    for (unsigned u : {0x7fc00001u, 0xffc00001u}) {
        auto x = __uint_as_float(u);
        assert(encode_fp8(x, 127) == __asc_cvt_float_to_fp8(x, __ASC_SATFINITE, __ASC_E4M3));
    }
}

void check(unsigned lines, unsigned depth, unsigned tile, unsigned cores, bool sweeping = false) {
    std::mt19937 rng(lines * depth + cores);
    std::vector<uint8_t> src(lines * depth), sf(src.size() / 32);
    for (auto& v : src) v = rng();
    for (auto& v : sf) v = rng();
    if (sweeping) {
        // Every E4M3 byte at each of 256 scales as a group peak. Exercise
        // both parities, mixed magnitudes, signed zero and rounding ties.
        for (unsigned k=0; k<depth; ++k) {
            for (unsigned r=0; r<lines; ++r) {
                sf[r/32*depth+k] = k/32;
                unsigned col = k % 32;
                src[r*depth+k] = col == (r % 32) ? r : (r & 128) | std::min(col, r & 127u);
            }
        }
    }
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
    if (tile == 256) {
        std::vector<uint8_t> out(expected.size(), 0xa5);
        for (unsigned c = 0; c < cores; ++c)
            deep_ep::mega_moe_grad::simd::pack_mx_weight(src.data(), sf.data(), out.data(), lines, depth, c, cores);
        assert(out == expected);
        struct Trace {
            unsigned t, step;
            void begin() {}
            void issue(unsigned stage,unsigned home,unsigned tile,unsigned target) {
                assert(stage==1 && home==5 && target==17 && tile==t);
                t+=step;
            }
        };
        std::vector<uint8_t> peer(expected.size()+1024,0x56);
        std::fill(out.begin(),out.end(),0xcc);
        for(unsigned c=0;c<cores;++c) {
            Trace timer{c,cores};
            deep_ep::mega_moe_grad::simd::pack_mx_weight(src.data(),sf.data(),out.data(),lines,depth,c,cores,
                    peer.data()+512,&timer,1,5,17);
            assert(timer.t >= expected.size()/33792);
        }
        assert(out==expected && !memcmp(out.data(),peer.data()+512,out.size()));
        for(unsigned i=0;i<512;++i) assert(peer[i]==0x56 && peer[512+out.size()+i]==0x56);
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
void check_stripe(bool sweep = false) {
    std::vector<float> src(256 * 256);
    std::mt19937 rng(17);
    for (auto& f : src) f = int(rng()) * 0x1p-27f;
    if (sweep) {
        // Test every finite exponent across the exact scale carry boundary.
        const unsigned mantissa[] = {0, 1, 0x5fffff, 0x600000, 0x600001, 0x7fffff};
        for (unsigned row = 0; row < 256; ++row) {
            for (unsigned col = 0; col < 256; ++col) {
                unsigned g = row / 32;
                float peak = __uint_as_float((col % 255 << 23) | mantissa[g % 6]);
                float value = row % 32 == col % 32 ? peak : std::ldexp(peak, -int(row % 23));
                if (g == 6) value = 0;
                if (g == 7) value = row % 32 == 0 ? 448.f : (row % 2 ? 1.0625f : 1.1875f);
                if (col == 255 && g < 6 && row % 32 == 31) value = INFINITY;
                src[dw ? row * 256 + col : col * 256 + row] = (row + col) % 2 ? -value : value;
            }
        }
    }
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
    {
        // U uses 128-column tiles and Z uses 256. Poison unused UB and both
        // output guards, and keep unrelated events live through repeated use.
        for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull}) {
            e->notify(0);
            e->notify(1);
        }
        for (unsigned poison : {0x55, 0xaa}) {
            memset(ub, poison, sizeof(ub));
            std::vector<uint8_t> result(expected.size() + 64, poison);
            deep_ep::mega_moe_grad::simd::pack_mx_panel<tile, !dw>(src.data(), result.data() + 32);
            assert(!memcmp(expected.data(), result.data() + 32, expected.size()));
            for (unsigned i = 0; i < 32; ++i)
                assert(result[i] == poison && result[32 + expected.size() + i] == poison);
            for (unsigned i = 0; i < sizeof(ub); ++i)
                if (i < 16 * 1024 || i >= 120 * 1024) assert(ub[i] == poison);
            for (auto e : {kUbEmpty, kInputFull, kOutputFull})
                for (unsigned i = 0; i < 8; ++i) assert(e.set[i] == (i < 2));
        }
        for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull}) {
            e->wait(0);
            e->wait(1);
        }
    }
}

void check_dy(unsigned hidden, unsigned shards, unsigned padding = 0) {
    const unsigned width = hidden + hidden / 32, pitch = ((2 * width + 31) & ~31u) + padding;
    std::mt19937 rng(hidden + shards);
    std::vector<uint8_t> pair(256 * pitch);
    for (auto& v : pair) v = rng();
    auto src = pair.data() + width;
    // Every exponent byte occurs for each group. No decoding, including 0 and 255.
    for (unsigned r = 0; r < 256; ++r)
        for (unsigned j = 0; j < hidden / 32; ++j) src[r * pitch + hidden + j] = r + 17 * j;
    std::vector<uint8_t> expected(256 * width, 0), out(expected.size() + 64, 0xa5);
    for (unsigned s = 0; s < shards; ++s)
        for (unsigned i = 0; i < 256; ++i) {
            threadIdx.x = i;
            vf_pack<false>(src, nullptr, expected.data(), Format::kPair, 256, hidden, pitch, 256, s, shards);
        }
    // Keep the communication and token events live while reusing both dY slots.
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull}) {
        e->notify(0);
        e->notify(1);
    }
    memset(ub, 0x5a, sizeof(ub));
    for (unsigned s = shards; s--;) {
        deep_ep::mega_moe_grad::simd::pack_mx_dy(src, out.data() + 32, hidden, pitch, s, shards);
        for (auto e : {kUbEmpty, kInputFull, kOutputFull})
            for (unsigned i = 0; i < 8; ++i) assert(e.set[i] == (i < 2));
        for (unsigned i = 0; i < sizeof(ub); ++i)
            if (i < 16 * 1024 || i >= 89 * 1024) assert(ub[i] == 0x5a);
        for (unsigned i = 0; i < expected.size(); ++i) {
            unsigned tile = i / (256 * 132), offset = i % (256 * 132);
            unsigned part = offset < 256 * 128 ? (offset / 4096) % 2 : (offset - 256 * 128) / 512;
            unsigned owner = (tile + part * (hidden / 128)) % shards;
            assert(out[32 + i] == (owner >= s ? expected[i] : 0xa5));
        }
    }
    for (unsigned i = 0; i < 32; ++i) assert(out[i] == 0xa5 && out[32 + expected.size() + i] == 0xa5);
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull}) {
        e->wait(0);
        e->wait(1);
    }
}

void check_bf16_weight(unsigned lines, unsigned depth, unsigned cores, bool sweep = false) {
    std::mt19937 rng(lines * depth + cores);
    std::vector<uint16_t> src(lines * depth);
    const uint16_t ties[] = {0x43e0, 0x3f88, 0x3f98, 0x3a80, 0x3b40, 0, 0x0080, 0x3c70};
    for (unsigned i = 0; i < src.size(); ++i) {
        const unsigned group = i / 32, sign = (i & 1) << 15;
        if (sweep) {
            const unsigned peak = std::min(group, 0x7f80u);
            src[i] = sign | (i % 32 < 2 ? peak : rng() % (peak + 1));
        } else if (group % 11 == 0) {
            src[i] = sign;
        } else if (group % 11 == 1) {
            src[i] = sign | ties[(i / 2) % 8];
        } else {
            src[i] = round_bf16(int(rng()) * 0x1p-31f);
        }
    }
    // Run the actual fallback twice per warp so asc_reduce_max has seen all lanes.
    std::vector<uint8_t> expected(lines * depth / 32 * 33, 0x5a), out(expected.size() + 64, 0xa5);
    for (unsigned c = 0; c < cores; ++c) {
        for (unsigned w = 0; w < 8; ++w) {
            maxima.clear();
            for (unsigned i = 0; i < 64; ++i) {
                cursor = 0;
                threadIdx.x = 32 * w + i % 32;
                vf_pack<false>(reinterpret_cast<uint8_t*>(src.data()), nullptr, expected.data(),
                               Format::kBfloat16, lines, depth, 0, 256, c, cores);
            }
        }
    }
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull})
        for (unsigned i = 0; i < 8; ++i) if (i != 2 && i != 3) e->notify(i);
    const std::vector<uint8_t> before(ub, ub + sizeof(ub));
    for (unsigned c = cores; c--;) {
        deep_ep::mega_moe_grad::simd::pack_bf16_weight(src.data(), out.data() + 32, lines, depth, c, cores);
        for (auto e : {kUbEmpty, kInputFull, kOutputFull})
            for (unsigned i = 0; i < 8; ++i) assert(e.set[i] == (i != 2 && i != 3));
        for (unsigned i = 0; i < sizeof(ub); ++i)
            if (i < 16384 || i >= 16384 + 2 * 64 * 388) assert(ub[i] == before[i]);
        if (lines <= 512) {
            for (unsigned i = 0; i < expected.size(); ++i) {
                unsigned tile = i / (256 * 132), pos = i % (256 * 132);
                unsigned quarter = pos < 32768 ? (pos / 2048) % 4 : (pos - 32768) / 256;
                assert(out[32 + i] == ((tile * 4 + quarter) % cores >= c ? expected[i] : 0xa5));
            }
        }
    }
    assert(!memcmp(out.data() + 32, expected.data(), expected.size()));
    for (unsigned i = 0; i < 32; ++i) assert(out[i] == 0xa5 && out[32 + expected.size() + i] == 0xa5);
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull})
        for (unsigned i = 0; i < 8; ++i) if (i != 2 && i != 3) e->wait(i);
}

void check_bf16_tokens(unsigned hidden, unsigned shards, bool sweep = false, unsigned width = 128) {
    std::mt19937 rng(hidden + shards);
    std::vector<uint16_t> src(256 * hidden);
    const uint16_t ties[] = {0x43e0, 0x3f88, 0x3f98, 0x3a80, 0x3b40, 0x0000, 0x0080, 0x3c70};
    for (unsigned r = 0; r < 256; ++r) {
        for (unsigned c = 0; c < hidden; ++c) {
            unsigned sign = (r & 1) << 15;
            unsigned code = (r / 32) * hidden + c;
            auto& x = src[r * hidden + c];
            if (sweep) {
                // Every finite BF16 magnitude occurs as a group peak of both signs.
                unsigned peak = std::min(code, 0x7f80u);
                x = sign | ((r % 32 < 2) ? peak : rng() % (peak + 1));
            } else if (c % 32 == 0) {
                x = sign;
            } else if (c % 32 == 1) {
                x = sign | ties[(r / 2) % 8];
            } else {
                x = round_bf16(int(rng()) * 0x1p-28f);
            }
        }
    }
    std::vector<uint8_t> expected(hidden * 264), out(expected.size() + 64, 0xa5);
    for (unsigned s = 0; s < shards; ++s)
        for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
            vf_pack<true>(reinterpret_cast<uint8_t*>(src.data()), nullptr, expected.data(),
                          Format::kBfloat16, hidden, 256, 0, width, s, shards);

    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull})
        for (unsigned i = 0; i < 8; ++i) if (i != 4) e->notify(i);
    const std::vector<uint8_t> before(ub, ub + sizeof(ub));
    for (unsigned s = shards; s--;) {
        deep_ep::mega_moe_grad::simd::pack_bf16_tokens(src.data(), out.data() + 32, hidden, s, shards, width == 256);
        for (auto e : {kUbEmpty, kInputFull, kOutputFull})
            for (unsigned i = 0; i < 8; ++i) assert(e.set[i] == (i != 4));
        for (unsigned i = 0; i < sizeof(ub); ++i)
            if (i < 16384 || i >= 16384 + 128 * 388) assert(ub[i] == before[i]);
        for (unsigned i = 0; i < expected.size(); ++i) {
            unsigned tile = i / (width * 132), byte = i % (width * 132);
            unsigned strip = byte < width * 128 ? byte / (128 * 128) : (byte - width * 128) / (128 * 4);
            unsigned owner = (tile / 2 * (width / 128) + strip + (tile % 2) * (hidden / 128)) % shards;
            assert(out[32 + i] == (owner >= s ? expected[i] : 0xa5));
        }
    }
    for (unsigned i = 0; i < 32; ++i) assert(out[i] == 0xa5 && out[32 + expected.size() + i] == 0xa5);
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull})
        for (unsigned i = 0; i < 8; ++i) if (i != 4) e->wait(i);
}

template<unsigned Tile>
void check_tokens(unsigned hidden, unsigned rows, unsigned shards) {
    unsigned width = hidden + hidden / 32;
    unsigned pitch = (2 * width + 31) & ~31u;
    std::mt19937 rng(rows * hidden + Tile);
    std::vector<uint8_t> pair(pitch * rows);
    for (auto& v : pair) v = rng();
    auto src = pair.data() + (Tile == 256 ? width : 0);
    for (unsigned r = 0; r < rows; ++r) {
        auto p = src + r * pitch;
        // Include signed zero, isolated extrema and close exponents.
        p[0] = (r % 2) << 7;
        if (r < 32) for (unsigned c = 0; c < hidden / 32; ++c) p[hidden + c] = 119 + rng() % 17;
    }
    std::vector<uint8_t> expected(hidden * 264, 0x5a), actual(expected.size(), 0xa5);
    for (unsigned s = 0; s < shards; ++s) {
        for (unsigned i = 0; i < 256; ++i) {
            threadIdx.x = i;
            vf_pack<true>(src, nullptr, expected.data(), Format::kPair, hidden, rows, pitch, Tile, s, shards);
        }
    }
    memset(ub, 0xcd, sizeof(ub));
    for (unsigned s = shards; s--;) {
        deep_ep::mega_moe_grad::simd::pack_mx_tokens<Tile>(src, actual.data(), hidden, rows, pitch, s, shards);
    }
    assert(expected == actual);
    memset(ub, 0xcd, sizeof(ub));
    memset(actual.data(), 0xcd, actual.size());
    for (unsigned s = shards; s--;) {
        deep_ep::mega_moe_grad::simd::pack_mx_tokens<Tile, true>(src, actual.data(), hidden, rows, pitch, s, shards);
        for (unsigned i = 96 * 1024; i < sizeof(ub); ++i) assert(ub[i] == 0xcd);
        for (unsigned i = 0; i < 16384; ++i) assert(ub[i] == 0xcd);
    }
    assert(expected == actual);
}

void check_pair(unsigned rows, unsigned h, unsigned workers, bool sweep = false) {
    namespace simd = deep_ep::mega_moe_grad::simd;
    const unsigned record = h + h / 32, pitch = (2 * record + 31) & ~31u;
    assert(simd::pair_simd(rows, h, pitch, workers));
    assert(!simd::pair_simd(rows, h, pitch + 32, workers));
    assert(!simd::pair_simd(rows, h, pitch, rows + 1));
    std::mt19937 rng(rows + h);
    std::vector<uint16_t> x(rows * h), dy(rows * h);
    const uint16_t ties[] = {0x43e0, 0x3f88, 0x3f98, 0x3a80, 0x3b40, 0, 0x0080, 0x3c70};
    for (auto src : {&x, &dy}) {
        for (unsigned i = 0; i < src->size(); ++i) {
            unsigned g = i / 32, sign = (i & 1) << 15;
            if (sweep) {
                unsigned peak = std::min(g, 0x7f80u);
                (*src)[i] = sign | (i % 32 < 2 ? peak : rng() % (peak + 1));
            } else if (g % 19 == 0) {
                (*src)[i] = sign;
            } else if (g % 19 == 1) {
                (*src)[i] = sign | ties[(i / 2) % 8];
            } else {
                (*src)[i] = round_bf16(int(rng()) * (src == &x ? 0x1p-32f : 0x1p-20f));
            }
        }
    }
    std::vector<uint8_t> ref(rows * pitch, 0x5a), out(ref.size() + 64, 0xa5);
    for (unsigned c = 0; c < workers; ++c)
        for (unsigned w = 0; w < 8; ++w) {
            maxima.clear();
            // The second pass sees all warp maxima.
            for (unsigned i = 0; i < 64; ++i) {
                cursor = 0;
                threadIdx.x = 32 * w + i % 32;
                vf_make_pair(x.data(), dy.data(), ref.data(), rows, h, pitch, c, workers);
            }
        }
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull})
        for (unsigned i = 0; i < 8; ++i) if (i != 2 && i != 3) e->notify(i);
    memset(ub, 0xcd, sizeof(ub));
    for (unsigned c = workers; c--;) {
        simd::make_pair_rows(x.data(), dy.data(), out.data() + 32, rows, h, pitch, c, workers);
        for (auto e : {kUbEmpty, kInputFull, kOutputFull})
            for (unsigned i = 0; i < 8; ++i) assert(e.set[i] == (i != 2 && i != 3));
        for (unsigned r = 0; r < rows && rows < 100; ++r)
            for (unsigned i = r * pitch; i < (r + 1) * pitch; ++i)
                assert(out[32 + i] == (r % workers >= c ? ref[i] : 0xa5));
    }
    assert(!memcmp(ref.data(), out.data() + 32, ref.size()));
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned i = 2 * record; i < pitch; ++i) assert(!out[32 + r * pitch + i]);
    for (unsigned i = 0; i < 32; ++i) assert(out[i] == 0xa5 && out[32 + ref.size() + i] == 0xa5);
    for (unsigned i = 0; i < sizeof(ub); ++i)
        if (i < 16 * 1024 || i >= 96 * 1024) assert(ub[i] == 0xcd);
    for (auto e : {&kUbEmpty, &kInputFull, &kOutputFull})
        for (unsigned i = 0; i < 8; ++i) if (i != 2 && i != 3) e->wait(i);
}

int main() {
    check_mx_overflow();
    assert(!deep_ep::mega_moe_grad::simd::pair_simd(64, 6912, 14272, 64));
    assert(!deep_ep::mega_moe_grad::simd::pair_simd(64, 128, 288, 64));
    check_pair(11, 256, 4);
    check_pair(17, 512, 6);
    check_pair(23, 768, 6);
    check_pair(65, 6656, 64);
    check_pair(1024, 1024, 8, true);
    check_pair(257, 3584, 64);
    // Keep the live UB contents and event state between these producer changes.
    check_pair(4096, 3584, 64);
    check_bf16_weight(1792, 3584, 32);
    check_bf16_tokens(3584, 8);
    check_bf16_weight(3584, 3584, 32);
    check_bf16_weight(256, 128, 4);
    check_bf16_weight(512, 768, 7);
    check_bf16_weight(1024, 1024, 3, true);
    check_bf16_tokens(256, 8);
    check_bf16_tokens(768, 3);
    check_bf16_tokens(4096, 1, true);
    check_bf16_tokens(3584, 8, true, 256);
    check_bf16_tokens(768, 3, false, 256);
    check_dy(256, 8);
    check_dy(768, 3, 64);
    check_dy(3584, 8);
    check_dy(3584, 1, 32);
    for (unsigned n : {1u, 31u, 32u, 33u, 127u, 128u, 129u, 255u, 256u}) {
        check_tokens<128>(256, n, 8);
        check_tokens<256>(768, n, 3);
    }
    for (unsigned n : {255u, 256u}) {
        check_tokens<128>(3584, n, 8);
        check_tokens<256>(3584, n, 8);
    }
    check_stripe<true,128>();
    check_stripe<true,256>();
    check_stripe<true,128>(true);
    check_stripe<true,256>(true);
    check_stripe<false,256>();
    check_stripe<false,256>(true);
    for (unsigned q = 0; q < 256; ++q)
        for (unsigned sf = 0; sf < 256; ++sf)
            assert(__float_as_uint(decode_fp8(q, sf)) == __float_as_uint(reference(q, sf)));
    check(128, 128, 128, 1);
    check(256, 256, 256, 64);
    check(512, 768, 256, 3);
    check(256, 8192, 256, 5, true);
    check(1792, 3584, 256, 32);
    check(3584, 3584, 256, 32);
}
"""


class MxPackTest(unittest.TestCase):
    def test_fp8_and_weight_layout(self):
        source = (ROOT / "csrc/simd/mega_moe_grad.hpp").read_text()
        body = source[source.index("constexpr uint32_t kNumThreads") : source.index("void vf_gather_prob_grad")]
        body = body[: body.rindex("__simt_vf__")]
        mx = (ROOT / "csrc/simd/mx_weight.hpp").read_text()
        mx = mx[mx.index("namespace deep_ep") :].replace(
            "reinterpret_cast<__ubuf__ uint8_t*>(16384 + slot * 2 * bytes)", "ub + 16384 + slot * 2 * bytes"
        )
        tokens = (ROOT / "csrc/simd/mx_tokens.hpp").read_text()
        mx += tokens[tokens.index("namespace deep_ep") :].replace(
            "reinterpret_cast<__ubuf__ uint8_t*>(16384 + slot * bytes)", "ub + 16384 + slot * bytes"
        )
        mock_simd = (ROOT / "tests/mx_weight_mock.hpp").read_text()
        for header in ("mx_panel.hpp", "mx_dy.hpp", "mx_pair.hpp", "mx_bf16.hpp"):
            panel = (ROOT / "csrc/simd" / header).read_text()
            mx += (
                panel[panel.index("namespace deep_ep") :]
                .replace("reinterpret_cast<__ubuf__ uint8_t*>(base + slot * bytes)", "ub + base + slot * bytes")
                .replace("reinterpret_cast<__ubuf__ uint8_t*>(base)", "ub + base")
            )
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "pack"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-x", "c++", "-", "-o", exe],
                input=MOCK + mock_simd + PANEL_MOCK + mx + body + CHECK,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
