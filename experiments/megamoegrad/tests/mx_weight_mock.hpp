// CPU model of the C API subset in the MX packers and Combine, including masked zeroing,
// block reduction, strided NZ stores and DMA. No CANN install needed.
#include <array>
#define __ubuf__
#define __simd_callee__
#define __simd_vf__
template <class T>
using Vec = std::array<T, 256 / sizeof(T)>;
using vector_uint8_t = Vec<uint8_t>;
using vector_int8_t = Vec<int8_t>;
using vector_uint16_t = Vec<uint16_t>;
using vector_int16_t = Vec<int16_t>;
using vector_uint32_t = Vec<uint32_t>;
using vector_bool = std::array<bool, 256>;
constexpr int PAT_ALL = 256, PAT_VL128 = 128, PAT_VL4 = 4;

template <class R, class F>
R map_lanes(F f)
{
    R r;
    for (unsigned i = 0; i < r.size(); ++i) r[i] = f(i);
    return r;
}
vector_bool asc_create_mask_b8(unsigned n)
{
    return map_lanes<vector_bool>([&](unsigned i) { return i < n; });
}
#define asc_create_mask_b16 asc_create_mask_b8
#define asc_create_mask_b32 asc_create_mask_b8
template <class T>
Vec<T> asc_arange(T x)
{
    return map_lanes<Vec<T>>([&](int i) { return x + i; });
}
template <class T>
void asc_arange(Vec<T>& v, int x)
{
    v = asc_arange(T(x));
}
template <class T>
Vec<T> asc_duplicate_scalar(T x)
{
    Vec<T> v;
    v.fill(x);
    return v;
}
template <class T>
Vec<T> asc_select(const Vec<T>& x, const Vec<T>& y, const vector_bool& m)
{
    return map_lanes<Vec<T>>([&](unsigned i) { return m[i] ? x[i] : y[i]; });
}
template <class T>
Vec<T> asc_gather(const Vec<T>& x, const Vec<T>& idx)
{
    return map_lanes<Vec<T>>([&](unsigned i) { return x.at(idx[i]); });
}
#define OP(name, type, expr)                                                     \
    template <class T>                                                           \
    Vec<T> name(const Vec<T>& x, type y, const vector_bool& m)                   \
    {                                                                            \
        return map_lanes<Vec<T>>([&](unsigned i) { return m[i] ? (expr) : 0; }); \
    }
OP(asc_add, const Vec<T>&, x[i] + y[i])
OP(asc_sub, const Vec<T>&, x[i] - y[i])
OP(asc_max, const Vec<T>&, std::max(x[i], y[i]))
OP(asc_and, const Vec<T>&, x[i] & y[i])
OP(asc_or, const Vec<T>&, x[i] | y[i])
OP(asc_add_scalar, unsigned, x[i] + y)
OP(asc_max_scalar, unsigned, std::max(unsigned(x[i]), y))
OP(asc_shiftleft_scalar, unsigned, x[i] << y)
OP(asc_shiftright_scalar, unsigned, x[i] >> y)
#undef OP
#define CMP(name, type, expr)                                                                      \
    template <class T>                                                                             \
    vector_bool name(const Vec<T>& x, type y, const vector_bool& m)                                \
    {                                                                                              \
        return map_lanes<vector_bool>([&](unsigned i) { return i < x.size() && m[i] && (expr); }); \
    }
CMP(asc_eq_scalar, unsigned, x[i] == y)
CMP(asc_ne_scalar, unsigned, x[i] != y)
CMP(asc_ge_scalar, unsigned, x[i] >= y)
CMP(asc_ge, const Vec<T>&, x[i] >= y[i])
#undef CMP
vector_uint16_t asc_reduce_max_datablock(const vector_uint16_t& x, const vector_bool&)
{
    vector_uint16_t out{};
    for (unsigned i = 0; i < 128; ++i) out[i / 16] = std::max(out[i / 16], x[i]);
    return out;
}
vector_uint8_t asc_pack_to_low(const vector_uint16_t& x)
{
    vector_uint8_t out{};
    for (unsigned i = 0; i < 128; ++i) out[i] = x[i];
    return out;
}
vector_uint8_t asc_loadalign_unpack(uint8_t* p)
{
    vector_uint8_t out{};
    for (unsigned i = 0; i < 128; ++i) out[2 * i] = p[i];
    return out;
}
vector_uint16_t asc_loadalign(uint16_t* p)
{
    vector_uint16_t out;
    memcpy(out.data(), p, 256);
    return out;
}
vector_uint8_t asc_loadalign_brc_datablock(uint8_t* p)
{
    return map_lanes<vector_uint8_t>([&](unsigned i) { return p[i % 32]; });
}
constexpr int VST_VLD = 0;
void asc_mem_bar(int) {}
void asc_storealign(uint16_t* p, const vector_uint16_t& x, const vector_bool& m)
{
    for (unsigned i = 0; i < 128; ++i)
        if (m[i]) p[i] = x[i];
}
void asc_storealign(uint16_t* p, const vector_uint16_t& x, unsigned stride, int, const vector_bool& m)
{
    for (unsigned i = 0; i < 128; ++i)
        if (m[i]) p[i / 16 * stride * 16 + i % 16] = x[i];
}
void asc_scatter(uint16_t* p, const vector_uint16_t& x, const vector_uint16_t& idx, const vector_bool& m)
{
    for (unsigned i = 0; i < 128; ++i)
        if (m[i]) p[idx[i]] = x[i];
}
void asc_storealign(uint8_t* p, const vector_uint8_t& x, unsigned stride, int, const vector_bool& m)
{
    for (unsigned i = 0; i < 256; ++i)
        if (m[i]) p[i / 32 * stride * 32 + i % 32] = x[i];
}
enum class asc_load_l2_cache_mode { NORMAL_FIRST_VICTIM };
void asc_copy_gm2ub_align(uint8_t* dst, uint8_t* src, int rows, int width, int, int, bool, asc_load_l2_cache_mode,
                          unsigned in_stride, unsigned out_stride)
{
    for (int i = 0; i < rows; ++i) memcpy(dst + i * out_stride, src + i * in_stride, width);
}
void asc_copy_ub2gm(uint8_t* dst, uint8_t* src, unsigned size)
{
    memcpy(dst, src, size);
}
struct Event {
    bool set[8]{};
    void notify(unsigned i)
    {
        assert(i < 8 && !set[i]);
        set[i] = true;
    }
    void wait(unsigned i)
    {
        assert(i < 8 && set[i]);
        set[i] = false;
    }
} kUbEmpty, kInputFull, kOutputFull;
alignas(256) uint8_t ub[248 * 1024];
