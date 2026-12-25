// Optional C++ evaluator for 3D tensor-product Chebyshev interpolants.
// Plain CPython C API and buffer protocol, no other dependency.
//
// One portable driver (dense_range) blocks the batch and walks the coefficient
// rows. The inner loops live in small micro-kernels collected in an Ops table:
// AVX2+FMA when CPUID and XGETBV allow it, otherwise SSE2 on x86-64 or plain
// loops elsewhere. Functions compiled for AVX2 are only reached through that
// table, so the module loads on machines without AVX2.
//
// Sums run from the highest degree down. The coefficients decay, so adding the
// largest terms last keeps the float32 rounding error near one ulp of the result
// instead of growing with the number of terms.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define NG_X64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define NG_X64 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define NG_AVX2
#define NG_INLINE __forceinline
#else
#define NG_AVX2 __attribute__((target("avx2,fma")))
#define NG_INLINE inline __attribute__((always_inline))
#endif

namespace {

#define NG_STR_IMPL(x) #x
#define NG_STR(x) NG_STR_IMPL(x)
#if defined(__clang__)
const char* const kCompiler = "Clang " __clang_version__;
#elif defined(_MSC_VER)
const char* const kCompiler = "MSVC " NG_STR(_MSC_FULL_VER);
#elif defined(__GNUC__)
const char* const kCompiler = "GCC " __VERSION__;
#else
const char* const kCompiler = "unknown";
#endif

bool detect_avx2_fma() {
#if NG_X64
    unsigned a = 0, b = 0, c = 0, d = 0;
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    c = static_cast<unsigned>(r[2]);
#else
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid(1, a, b, c, d);
#endif
    const unsigned need = (1u << 27) | (1u << 28) | (1u << 12);  // OSXSAVE, AVX, FMA
    if ((c & need) != need) return false;
#if defined(_MSC_VER)
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    b = static_cast<unsigned>(r[1]);
#else
    unsigned lo = 0, hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 6) != 6) return false;
    __cpuid_count(7, 0, a, b, c, d);
#endif
    (void)a; (void)d;
    return (b & (1u << 5)) != 0;
#else
    return false;
#endif
}

const bool kHasAvx2 = detect_avx2_fma();

// 64-byte aligned array. Throws std::bad_alloc, which guarded() turns into a
// MemoryError: a failed allocation must never leave the output unwritten.
template <class T>
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(size_t n) : raw_(new unsigned char[n * sizeof(T) + 63]), size_(n) {
        const auto address = reinterpret_cast<uintptr_t>(raw_.get());
        data_ = reinterpret_cast<T*>((address + 63) & ~static_cast<uintptr_t>(63));
    }
    T* get() { return data_; }
    const T* get() const { return data_; }
    size_t size() const { return size_; }

private:
    std::unique_ptr<unsigned char[]> raw_;
    T* data_ = nullptr;
    size_t size_ = 0;
};

struct Points {
    const char* data;
    Py_ssize_t row, col;
    float at(Py_ssize_t i, int axis) const {
        float v;
        std::memcpy(&v, data + i * row + axis * col, sizeof v);
        return v;
    }
};

struct Coeff {
    const float* data;
    int n[3];
};

// ---------------------------------------------------------------------------
// Micro-kernels. Arrays named t, r and acc hold one tile of `width` points per
// row and are at least 32-byte aligned.
// ---------------------------------------------------------------------------

struct Ops {
    int width;
    // t[k][p] = T_k(x[p]) and, if d is not null, d[k][p] = T_k'(x[p]).
    void (*basis)(const float* x, int n, float* t, float* d);
    // r[m][p] = sum_k c[m][k] * t[k][p] for 4 rows, or for 1 row.
    void (*rows4)(const float* const* c, int n, const float* t, float* r);
    // For each tile: rows4, then dot(r, u, 4, acc) straight from the registers.
    // Tiles of t, u and acc are t_step, u_step and width floats apart. Looping
    // here rather than in the caller saves the register spills of a call.
    void (*fold4)(const float* const* c, int n, int tiles, const float* t, size_t t_step,
                  const float* u, size_t u_step, float* acc);
    void (*rows1)(const float* c, int n, const float* t, float* r);
    // acc[p] += sum_{m<count} r[m][p] * t[m][p], from the last row to the first.
    void (*dot)(const float* r, const float* t, int count, float* acc);
};

template <int W>
void basis_portable(const float* x, int n, float* t, float* d) {
    double a[W], b[W], da[W], db[W], two[W];
    for (int p = 0; p < W; ++p) {
        two[p] = 2.0 * x[p];
        a[p] = 1.0; b[p] = x[p]; da[p] = 0.0; db[p] = 1.0;
        t[p] = 1.0f;
        if (d) d[p] = 0.0f;
    }
    for (int k = 1; k < n; ++k) {
        float* tk = t + static_cast<size_t>(k) * W;
        for (int p = 0; p < W; ++p) tk[p] = static_cast<float>(b[p]);
        if (d) {
            float* dk = d + static_cast<size_t>(k) * W;
            for (int p = 0; p < W; ++p) {
                dk[p] = static_cast<float>(db[p]);
                const double next = 2.0 * b[p] + two[p] * db[p] - da[p];
                da[p] = db[p];
                db[p] = next;
            }
        }
        for (int p = 0; p < W; ++p) {
            const double next = two[p] * b[p] - a[p];
            a[p] = b[p];
            b[p] = next;
        }
    }
}

template <int W>
void dot_portable(const float* r, const float* t, int count, float* acc) {
    for (int m = count - 1; m >= 0; --m)
        for (int p = 0; p < W; ++p) acc[p] += r[m * W + p] * t[m * W + p];
}

#if NG_X64

void rows1_sse2(const float* c, int n, const float* t, float* r) {
    __m128 a = _mm_setzero_ps(), b = a;
    for (int k = n - 1; k >= 0; --k) {
        const __m128 s = _mm_set1_ps(c[k]);
        a = _mm_add_ps(a, _mm_mul_ps(s, _mm_load_ps(t + 8 * k)));
        b = _mm_add_ps(b, _mm_mul_ps(s, _mm_load_ps(t + 8 * k + 4)));
    }
    _mm_store_ps(r, a);
    _mm_store_ps(r + 4, b);
}

template <bool Fold>
NG_INLINE void rows4_sse2(const float* const* c, int n, const float* t, const float* y, float* r) {
    __m128 a0 = _mm_setzero_ps(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
    const float *p = c[0], *q = c[1], *u = c[2], *v = c[3];
    for (int k = n - 1; k >= 0; --k) {
        const __m128 lo = _mm_load_ps(t + 8 * k), hi = _mm_load_ps(t + 8 * k + 4);
        __m128 s = _mm_set1_ps(p[k]);
        a0 = _mm_add_ps(a0, _mm_mul_ps(s, lo)); a1 = _mm_add_ps(a1, _mm_mul_ps(s, hi));
        s = _mm_set1_ps(q[k]);
        b0 = _mm_add_ps(b0, _mm_mul_ps(s, lo)); b1 = _mm_add_ps(b1, _mm_mul_ps(s, hi));
        s = _mm_set1_ps(u[k]);
        c0 = _mm_add_ps(c0, _mm_mul_ps(s, lo)); c1 = _mm_add_ps(c1, _mm_mul_ps(s, hi));
        s = _mm_set1_ps(v[k]);
        d0 = _mm_add_ps(d0, _mm_mul_ps(s, lo)); d1 = _mm_add_ps(d1, _mm_mul_ps(s, hi));
    }
    if (Fold) {
        const auto term = [y](__m128 v, int at) { return _mm_mul_ps(v, _mm_load_ps(y + at)); };
        __m128 lo = _mm_add_ps(_mm_load_ps(r), term(d0, 24)), hi = _mm_add_ps(_mm_load_ps(r + 4), term(d1, 28));
        lo = _mm_add_ps(lo, term(c0, 16)); hi = _mm_add_ps(hi, term(c1, 20));
        lo = _mm_add_ps(lo, term(b0, 8)); hi = _mm_add_ps(hi, term(b1, 12));
        _mm_store_ps(r, _mm_add_ps(lo, term(a0, 0)));
        _mm_store_ps(r + 4, _mm_add_ps(hi, term(a1, 4)));
        return;
    }
    _mm_store_ps(r, a0); _mm_store_ps(r + 4, a1);
    _mm_store_ps(r + 8, b0); _mm_store_ps(r + 12, b1);
    _mm_store_ps(r + 16, c0); _mm_store_ps(r + 20, c1);
    _mm_store_ps(r + 24, d0); _mm_store_ps(r + 28, d1);
}

void store4_sse2(const float* const* c, int n, const float* t, float* r) {
    rows4_sse2<false>(c, n, t, nullptr, r);
}

void fold4_sse2(const float* const* c, int n, int tiles, const float* t, size_t t_step,
                const float* u, size_t u_step, float* acc) {
    for (int i = 0; i < tiles; ++i) rows4_sse2<true>(c, n, t + i * t_step, u + i * u_step, acc + 8 * i);
}

const Ops kPortableOps = {8, basis_portable<8>, store4_sse2, fold4_sse2, rows1_sse2, dot_portable<8>};

NG_AVX2 void basis_avx2(const float* x, int n, float* t, float* d) {
    for (int p = 0; p < 24; p += 4) {
        const __m256d v = _mm256_cvtps_pd(_mm_load_ps(x + p));
        const __m256d two = _mm256_add_pd(v, v);
        __m256d a = _mm256_set1_pd(1.0), b = v, da = _mm256_setzero_pd(), db = a;
        _mm_store_ps(t + p, _mm256_cvtpd_ps(a));
        if (d) _mm_store_ps(d + p, _mm256_cvtpd_ps(da));
        for (int k = 1; k < n; ++k) {
            const size_t at = static_cast<size_t>(k) * 24 + p;
            _mm_store_ps(t + at, _mm256_cvtpd_ps(b));
            if (d) {
                _mm_store_ps(d + at, _mm256_cvtpd_ps(db));
                const __m256d next =
                    _mm256_fmadd_pd(two, db, _mm256_sub_pd(_mm256_add_pd(b, b), da));
                da = db;
                db = next;
            }
            const __m256d next = _mm256_fmsub_pd(two, b, a);
            a = b;
            b = next;
        }
    }
    _mm256_zeroupper();
}

// 4 rows by 24 points: 12 accumulators, 3 basis vectors, 1 broadcast.
template <bool Fold>
NG_AVX2 NG_INLINE void rows4_avx2(const float* const* c, int n, const float* t, const float* w, float* r) {
    const float *p = c[0], *q = c[1], *u = c[2], *v = c[3];
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, b0 = a0, b1 = a0, b2 = a0;
    __m256 c0 = a0, c1 = a0, c2 = a0, d0 = a0, d1 = a0, d2 = a0;
    for (Py_ssize_t k = n - 1; k >= 0; --k) {
        const __m256 x = _mm256_load_ps(t + 24 * k), y = _mm256_load_ps(t + 24 * k + 8),
                     z = _mm256_load_ps(t + 24 * k + 16);
        __m256 s = _mm256_broadcast_ss(p + k);
        a0 = _mm256_fmadd_ps(s, x, a0); a1 = _mm256_fmadd_ps(s, y, a1); a2 = _mm256_fmadd_ps(s, z, a2);
        s = _mm256_broadcast_ss(q + k);
        b0 = _mm256_fmadd_ps(s, x, b0); b1 = _mm256_fmadd_ps(s, y, b1); b2 = _mm256_fmadd_ps(s, z, b2);
        s = _mm256_broadcast_ss(u + k);
        c0 = _mm256_fmadd_ps(s, x, c0); c1 = _mm256_fmadd_ps(s, y, c1); c2 = _mm256_fmadd_ps(s, z, c2);
        s = _mm256_broadcast_ss(v + k);
        d0 = _mm256_fmadd_ps(s, x, d0); d1 = _mm256_fmadd_ps(s, y, d1); d2 = _mm256_fmadd_ps(s, z, d2);
    }
    if (Fold) {
        __m256 x = _mm256_fmadd_ps(d0, _mm256_load_ps(w + 72), _mm256_load_ps(r));
        __m256 y = _mm256_fmadd_ps(d1, _mm256_load_ps(w + 80), _mm256_load_ps(r + 8));
        __m256 z = _mm256_fmadd_ps(d2, _mm256_load_ps(w + 88), _mm256_load_ps(r + 16));
        x = _mm256_fmadd_ps(c0, _mm256_load_ps(w + 48), x);
        y = _mm256_fmadd_ps(c1, _mm256_load_ps(w + 56), y);
        z = _mm256_fmadd_ps(c2, _mm256_load_ps(w + 64), z);
        x = _mm256_fmadd_ps(b0, _mm256_load_ps(w + 24), x);
        y = _mm256_fmadd_ps(b1, _mm256_load_ps(w + 32), y);
        z = _mm256_fmadd_ps(b2, _mm256_load_ps(w + 40), z);
        _mm256_store_ps(r, _mm256_fmadd_ps(a0, _mm256_load_ps(w), x));
        _mm256_store_ps(r + 8, _mm256_fmadd_ps(a1, _mm256_load_ps(w + 8), y));
        _mm256_store_ps(r + 16, _mm256_fmadd_ps(a2, _mm256_load_ps(w + 16), z));
        return;
    }
    _mm256_store_ps(r, a0); _mm256_store_ps(r + 8, a1); _mm256_store_ps(r + 16, a2);
    _mm256_store_ps(r + 24, b0); _mm256_store_ps(r + 32, b1); _mm256_store_ps(r + 40, b2);
    _mm256_store_ps(r + 48, c0); _mm256_store_ps(r + 56, c1); _mm256_store_ps(r + 64, c2);
    _mm256_store_ps(r + 72, d0); _mm256_store_ps(r + 80, d1); _mm256_store_ps(r + 88, d2);
}

NG_AVX2 void rows1_avx2(const float* c, int n, const float* t, float* r) {
    __m256 a = _mm256_setzero_ps(), b = a, d = a;
    for (Py_ssize_t k = n - 1; k >= 0; --k) {
        const __m256 s = _mm256_broadcast_ss(c + k);
        a = _mm256_fmadd_ps(s, _mm256_load_ps(t + 24 * k), a);
        b = _mm256_fmadd_ps(s, _mm256_load_ps(t + 24 * k + 8), b);
        d = _mm256_fmadd_ps(s, _mm256_load_ps(t + 24 * k + 16), d);
    }
    _mm256_store_ps(r, a); _mm256_store_ps(r + 8, b); _mm256_store_ps(r + 16, d);
    _mm256_zeroupper();
}

NG_AVX2 void dot_avx2(const float* r, const float* t, int count, float* acc) {
    __m256 a = _mm256_load_ps(acc), b = _mm256_load_ps(acc + 8), d = _mm256_load_ps(acc + 16);
    for (Py_ssize_t m = 24 * (static_cast<Py_ssize_t>(count) - 1); m >= 0; m -= 24) {
        a = _mm256_fmadd_ps(_mm256_load_ps(r + m), _mm256_load_ps(t + m), a);
        b = _mm256_fmadd_ps(_mm256_load_ps(r + m + 8), _mm256_load_ps(t + m + 8), b);
        d = _mm256_fmadd_ps(_mm256_load_ps(r + m + 16), _mm256_load_ps(t + m + 16), d);
    }
    _mm256_store_ps(acc, a); _mm256_store_ps(acc + 8, b); _mm256_store_ps(acc + 16, d);
    _mm256_zeroupper();
}

NG_AVX2 void store4_avx2(const float* const* c, int n, const float* t, float* r) {
    rows4_avx2<false>(c, n, t, nullptr, r);
    _mm256_zeroupper();
}

NG_AVX2 void fold4_avx2(const float* const* c, int n, int tiles, const float* t, size_t t_step,
                        const float* u, size_t u_step, float* acc) {
    for (int i = 0; i < tiles; ++i)
        rows4_avx2<true>(c, n, t + i * t_step, u + i * u_step, acc + 24 * i);
    _mm256_zeroupper();
}

const Ops kAvx2Ops = {24, basis_avx2, store4_avx2, fold4_avx2, rows1_avx2, dot_avx2};

NG_AVX2 NG_INLINE float sum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

// One point: vectorise along the last axis. `row` is scratch for the row sums,
// `mask` selects the last 1 to 8 coefficients of a row.
NG_AVX2 float point_avx2(const Coeff& c, const float* tx, const float* ty, const float* tz,
                         float* row) {
    const int nx = c.n[0], ny = c.n[1], nz = c.n[2], body = (nz - 1) & ~7;
    alignas(32) int32_t lanes[8];
    for (int i = 0; i < 8; ++i) lanes[i] = i < nz - body ? -1 : 0;
    const __m256i mask = _mm256_load_si256(reinterpret_cast<const __m256i*>(lanes));
    const __m256 last = _mm256_loadu_ps(tz + body);
    float total = 0.0f;
    for (int i = nx - 1; i >= 0; --i) {
        const float* ci = c.data + static_cast<size_t>(i) * ny * nz;
        int j = 0;
        for (; j + 4 <= ny; j += 4) {
            const float *p = ci + static_cast<size_t>(j) * nz, *q = p + nz, *u = q + nz, *v = u + nz;
            __m256 a = _mm256_mul_ps(_mm256_maskload_ps(p + body, mask), last);
            __m256 b = _mm256_mul_ps(_mm256_maskload_ps(q + body, mask), last);
            __m256 d = _mm256_mul_ps(_mm256_maskload_ps(u + body, mask), last);
            __m256 e = _mm256_mul_ps(_mm256_maskload_ps(v + body, mask), last);
            for (int k = body - 8; k >= 0; k -= 8) {
                const __m256 t = _mm256_loadu_ps(tz + k);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(p + k), t, a);
                b = _mm256_fmadd_ps(_mm256_loadu_ps(q + k), t, b);
                d = _mm256_fmadd_ps(_mm256_loadu_ps(u + k), t, d);
                e = _mm256_fmadd_ps(_mm256_loadu_ps(v + k), t, e);
            }
            const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(d, e));
            _mm_storeu_ps(row + j, _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
        }
        for (; j < ny; ++j) {
            const float* p = ci + static_cast<size_t>(j) * nz;
            __m256 a = _mm256_mul_ps(_mm256_maskload_ps(p + body, mask), last);
            for (int k = body - 8; k >= 0; k -= 8)
                a = _mm256_fmadd_ps(_mm256_loadu_ps(p + k), _mm256_loadu_ps(tz + k), a);
            row[j] = sum8(a);
        }
        __m128 inner = _mm_setzero_ps();
        for (j = ny - 1; j >= 0; --j)
            inner = _mm_fmadd_ss(_mm_load_ss(row + j), _mm_load_ss(ty + j), inner);
        total += _mm_cvtss_f32(inner) * tx[i];
    }
    _mm256_zeroupper();
    return total;
}

#else  // not x86-64

void rows1_portable(const float* c, int n, const float* t, float* r) {
    float a[8] = {};
    for (int k = n - 1; k >= 0; --k)
        for (int p = 0; p < 8; ++p) a[p] += c[k] * t[8 * k + p];
    std::memcpy(r, a, sizeof a);
}

void rows4_portable(const float* const* c, int n, const float* t, float* r) {
    float a[32] = {};
    for (int k = n - 1; k >= 0; --k)
        for (int m = 0; m < 4; ++m)
            for (int p = 0; p < 8; ++p) a[8 * m + p] += c[m][k] * t[8 * k + p];
    std::memcpy(r, a, sizeof a);
}

void fold4_portable(const float* const* c, int n, int tiles, const float* t, size_t t_step,
                    const float* u, size_t u_step, float* acc) {
    float r[32];
    for (int i = 0; i < tiles; ++i) {
        rows4_portable(c, n, t + i * t_step, r);
        dot_portable<8>(r, u + i * u_step, 4, acc + 8 * i);
    }
}

const Ops kPortableOps = {8, basis_portable<8>, rows4_portable, fold4_portable, rows1_portable, dot_portable<8>};

#endif

// ---------------------------------------------------------------------------
// Dense evaluation of points [start, end). grad is null or has 3 floats per point.
// ---------------------------------------------------------------------------

void dense_range(const Coeff& c, const Points& pts, float* out, float* grad, Py_ssize_t start,
                 Py_ssize_t end, bool avx2) {
    if (start >= end) return;
#if NG_X64
    const Ops& ops = avx2 ? kAvx2Ops : kPortableOps;
#else
    const Ops& ops = kPortableOps;
    (void)avx2;
#endif
    const int nx = c.n[0], ny = c.n[1], nz = c.n[2], w = ops.width;
    const size_t cap = static_cast<size_t>(std::max({nx, ny, nz})) + 8;
#if NG_X64
    // A tile costs as much as about three single points.
    if (avx2 && !grad && end - start <= 3) {
        Buffer<float> scratch(4 * cap);
        float* t[3];
        for (int a = 0; a < 3; ++a) t[a] = scratch.get() + a * cap;
        std::fill_n(scratch.get(), 4 * cap, 0.0f);
        for (Py_ssize_t i = start; i < end; ++i) {
            for (int a = 0; a < 3; ++a) {
                const double x = pts.at(i, a);
                double u = 1.0, v = x;
                t[a][0] = 1.0f;
                for (int k = 1; k < c.n[a]; ++k) {
                    t[a][k] = static_cast<float>(v);
                    const double next = 2.0 * x * v - u;
                    u = v;
                    v = next;
                }
            }
            out[i] = point_avx2(c, t[0], t[1], t[2], scratch.get() + 3 * cap);
        }
        return;
    }
#endif
    // Several tiles share each pass over the coefficients, as many as keep the
    // z basis within 16 KiB of L1.
    const size_t tile_bytes = static_cast<size_t>(nz) * w * sizeof(float) * (grad ? 2 : 1);
    const int tiles = static_cast<int>(std::max<size_t>(1, std::min<size_t>(6, 16384 / tile_bytes)));
    const int kinds = grad ? 2 : 1, sums = grad ? 3 : 1, outs = grad ? 4 : 1;
    const size_t line = static_cast<size_t>(w) * tiles;
    const size_t y_step = static_cast<size_t>(ny) * w, z_step = static_cast<size_t>(nz) * w;
    size_t need = 0;
    for (int a = 0; a < 3; ++a) need += c.n[a] * line * kinds;
    const size_t total = need + line * (4 * sums + outs) + 7 * static_cast<size_t>(w);
    Buffer<float> scratch(total);
    float* next = scratch.get();
    const auto take = [&next](size_t n) { float* p = next; next += n; return p; };
    float* basis[3][2] = {};
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < kinds; ++k) basis[a][k] = take(c.n[a] * line);
    float* acc = take(line * 4 * sums);  // [i in group][value, d/dy, d/dz][tile][point]
    float* result = take(line * outs);   // [value, d/dx, d/dy, d/dz][tile][point]
    float* r = take(4 * static_cast<size_t>(w));
    float* coords = take(3 * static_cast<size_t>(w));

    for (Py_ssize_t base = start; base < end; base += static_cast<Py_ssize_t>(line)) {
        const Py_ssize_t count = std::min<Py_ssize_t>(static_cast<Py_ssize_t>(line), end - base);
        const int used = static_cast<int>((count + w - 1) / w);
        for (int t = 0; t < used; ++t) {
            for (int a = 0; a < 3; ++a) {
                float* x = coords + a * w;
                for (int p = 0; p < w; ++p) {
                    const Py_ssize_t i = static_cast<Py_ssize_t>(t) * w + p;
                    x[p] = i < count ? pts.at(base + i, a) : 0.0f;
                }
                const size_t at = static_cast<size_t>(t) * c.n[a] * w;
                ops.basis(x, c.n[a], basis[a][0] + at, grad ? basis[a][1] + at : nullptr);
            }
        }
        std::fill_n(result, line * outs, 0.0f);
        const auto tile_basis = [&](int axis, int kind, int t, int k) {
            return basis[axis][kind] + (static_cast<size_t>(t) * c.n[axis] + k) * w;
        };
        const auto tile_acc = [&](int g, int s, int t) {
            return acc + (static_cast<size_t>(g * sums + s) * tiles + t) * w;
        };
        // Groups of four i, highest first. ny % 4 leftover rows are gathered over
        // the group so that the four-row kernel handles them too.
        for (int top = nx; top > 0;) {
            const int group = top % 4 ? top % 4 : 4, i0 = top - group;
            top = i0;
            std::fill_n(acc, line * 4 * sums, 0.0f);
            const auto row = [&](int g, int j) {
                return c.data + (static_cast<size_t>(i0 + g) * ny + j) * nz;
            };
            const int whole = ny & ~3;
            for (int j = ny - 1; j >= whole; --j) {
                const float* rows[4];
                for (int g = 0; g < group; ++g) rows[g] = row(g, j);
                for (int t = 0; t < used; ++t) {
                    for (int k = 0; k < kinds; ++k) {
                        const float* tz = tile_basis(2, k, t, 0);
                        if (group == 4) ops.rows4(rows, nz, tz, r);
                        else for (int g = 0; g < group; ++g) ops.rows1(rows[g], nz, tz, r + g * w);
                        for (int g = 0; g < group; ++g) {
                            ops.dot(r + g * w, tile_basis(1, 0, t, j), 1, tile_acc(g, 2 * k, t));
                            if (grad && k == 0)
                                ops.dot(r + g * w, tile_basis(1, 1, t, j), 1, tile_acc(g, 1, t));
                        }
                    }
                }
            }
            for (int g = 0; g < group; ++g) {
                for (int j = whole - 4; j >= 0; j -= 4) {
                    const float* rows[4] = {row(g, j), row(g, j + 1), row(g, j + 2), row(g, j + 3)};
                    const float *tz = tile_basis(2, 0, 0, 0), *ty = tile_basis(1, 0, 0, j);
                    if (!grad) {
                        ops.fold4(rows, nz, used, tz, z_step, ty, y_step, tile_acc(g, 0, 0));
                        continue;
                    }
                    ops.fold4(rows, nz, used, tile_basis(2, 1, 0, 0), z_step, ty, y_step, tile_acc(g, 2, 0));
                    for (int t = 0; t < used; ++t) {
                        ops.rows4(rows, nz, tz + t * z_step, r);
                        ops.dot(r, ty + t * y_step, 4, tile_acc(g, 0, t));
                        ops.dot(r, tile_basis(1, 1, t, j), 4, tile_acc(g, 1, t));
                    }
                }
            }
            for (int g = group - 1; g >= 0; --g) {
                for (int t = 0; t < used; ++t) {
                    const float* tx = tile_basis(0, 0, t, i0 + g);
                    const auto into = [&](int o) { return result + (static_cast<size_t>(o) * tiles + t) * w; };
                    ops.dot(tile_acc(g, 0, t), tx, 1, into(0));
                    if (grad) {
                        ops.dot(tile_acc(g, 0, t), tile_basis(0, 1, t, i0 + g), 1, into(1));
                        ops.dot(tile_acc(g, 1, t), tx, 1, into(2));
                        ops.dot(tile_acc(g, 2, t), tx, 1, into(3));
                    }
                }
            }
        }
        std::memcpy(out + base, result, static_cast<size_t>(count) * sizeof(float));
        if (grad)
            for (Py_ssize_t i = 0; i < count; ++i)
                for (int a = 0; a < 3; ++a) grad[3 * (base + i) + a] = result[(a + 1) * line + i];
    }
}

// ---------------------------------------------------------------------------
// Threads and Python glue
// ---------------------------------------------------------------------------

// Run work(begin, end) over [0, count) on up to `threads` threads. An exception
// in any of them (only bad_alloc can occur) is reported as false.
template <class Work>
bool parallel(Py_ssize_t count, int threads, const Work& work) {
    const Py_ssize_t least = 512;
    const int parts = static_cast<int>(
        std::max<Py_ssize_t>(1, std::min<Py_ssize_t>(threads, count / least)));
    std::vector<char> failed;
    std::vector<std::thread> pool;
    try {
        failed.assign(static_cast<size_t>(parts), 0);
        pool.reserve(static_cast<size_t>(parts));
    } catch (...) {
        return false;
    }
    const auto run = [&](int part) {
        try {
            work(count * part / parts, count * (part + 1) / parts);
        } catch (...) {
            failed[static_cast<size_t>(part)] = 1;
        }
    };
    for (int part = 1; part < parts; ++part) {
        try {
            pool.emplace_back(run, part);
        } catch (...) {
            run(part);  // the system refused a thread: do its share here
        }
    }
    run(0);
    for (auto& thread : pool) thread.join();
    return std::none_of(failed.begin(), failed.end(), [](char f) { return f != 0; });
}

struct View {
    Py_buffer buffer{};
    bool held = false;
    ~View() { if (held) PyBuffer_Release(&buffer); }
    View() = default;
    View(const View&) = delete;
    View& operator=(const View&) = delete;

    bool open(PyObject* object, const char* name, char type, int ndim, int flags) {
        if (PyObject_GetBuffer(object, &buffer, flags | PyBUF_FORMAT) != 0) return false;
        held = true;
        const char* f = buffer.format ? buffer.format : "B";
        if (*f == '<' || *f == '=' || *f == '@') ++f;
        if (f[0] != type || f[1] != 0 || buffer.ndim != ndim) {
            PyErr_Format(PyExc_TypeError, "%s must be a %d-dimensional buffer of type '%c'", name, ndim, type);
            return false;
        }
        return true;
    }
    Py_ssize_t dim(int axis) const { return buffer.shape[axis]; }
};

constexpr int kRead = PyBUF_C_CONTIGUOUS;
constexpr int kWrite = PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;

bool open_coeff(View& view, PyObject* object, Coeff& c) {
    if (!view.open(object, "coeff", 'f', 3, kRead)) return false;
    for (int a = 0; a < 3; ++a) {
        if (view.dim(a) < 1 || view.dim(a) > 4096) {
            PyErr_SetString(PyExc_ValueError, "coeff needs between 1 and 4096 terms per axis");
            return false;
        }
        c.n[a] = static_cast<int>(view.dim(a));
    }
    c.data = static_cast<const float*>(view.buffer.buf);
    return true;
}

struct Query {
    View points, values, gradient;
    Points pts{};
    float* out = nullptr;
    float* grad = nullptr;
    Py_ssize_t count = 0;

    bool open(PyObject* p, PyObject* o, PyObject* g) {
        if (!points.open(p, "points", 'f', 2, PyBUF_STRIDES) || !values.open(o, "out", 'f', 1, kWrite))
            return false;
        count = points.dim(0);
        bool ok = points.dim(1) == 3 && values.dim(0) == count;
        if (g != Py_None) {
            if (!gradient.open(g, "gradient", 'f', 2, kWrite)) return false;
            ok = ok && gradient.dim(0) == count && gradient.dim(1) == 3;
            grad = static_cast<float*>(gradient.buffer.buf);
        }
        if (!ok) {
            PyErr_SetString(PyExc_ValueError, "need points (N, 3), out (N,) and gradient (N, 3)");
            return false;
        }
        pts = {static_cast<const char*>(points.buffer.buf), points.buffer.strides[0], points.buffer.strides[1]};
        out = static_cast<float*>(values.buffer.buf);
        return true;
    }
};

PyObject* py_evaluate(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* names[] = {"coeff", "points", "out", "gradient", "force_scalar", "num_threads", nullptr};
    PyObject *coeff, *points, *out, *gradient = Py_None;
    int scalar = 0, threads = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|Opi", const_cast<char**>(names), &coeff, &points,
                                     &out, &gradient, &scalar, &threads))
        return nullptr;
    View view;
    Coeff c{};
    Query q;
    if (!open_coeff(view, coeff, c) || !q.open(points, out, gradient)) return nullptr;
    bool ok = false;
    Py_BEGIN_ALLOW_THREADS
    ok = parallel(q.count, threads, [&](Py_ssize_t a, Py_ssize_t b) {
        dense_range(c, q.pts, q.out, q.grad, a, b, kHasAvx2 && !scalar);
    });
    Py_END_ALLOW_THREADS
    if (!ok) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

PyObject* py_info(PyObject*, PyObject*) {
    return Py_BuildValue("{s:O,s:O,s:s}", "avx2_fma", kHasAvx2 ? Py_True : Py_False, "x86_64",
                         NG_X64 ? Py_True : Py_False, "compiler", kCompiler);
}

PyMethodDef kMethods[] = {
    {"evaluate", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_evaluate)),
     METH_VARARGS | METH_KEYWORDS, "Evaluate values, and gradients if given, into caller-owned arrays."},
    {"info", py_info, METH_NOARGS, "Compiler and instruction-set information."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {PyModuleDef_HEAD_INIT, "_chebyshev", "Tensor-product Chebyshev kernels.", -1,
                       kMethods, nullptr, nullptr, nullptr, nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__chebyshev(void) { return PyModule_Create(&kModule); }
