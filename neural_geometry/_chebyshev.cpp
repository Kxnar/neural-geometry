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
    explicit Buffer(size_t n) { reserve(n); }
    void reserve(size_t n) {
        if (n <= cap_) {
            size_ = n;
            return;
        }
        std::unique_ptr<unsigned char[]> next(new unsigned char[n * sizeof(T) + 63]);
        const auto address = reinterpret_cast<uintptr_t>(next.get());
        raw_ = std::move(next);
        data_ = reinterpret_cast<T*>((address + 63) & ~static_cast<uintptr_t>(63));
        cap_ = n;
        size_ = n;
    }
    T* get() { return data_; }
    const T* get() const { return data_; }
    size_t size() const { return size_; }

private:
    std::unique_ptr<unsigned char[]> raw_;
    T* data_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
};

thread_local Buffer<float> tls_dense_scratch;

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

NG_AVX2 NG_INLINE void basis_avx2_inline(const float* x, int n, float* t, float* d) {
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
}

// 4 rows by 24 points: 12 accumulators, 3 basis vectors, 1 broadcast.
// Initializes from the highest degree k = n - 1 with mul, then accumulates downward.
template <int Mode>  // 0 = store to r, 1 = fold with w into acc0, 2 = fold with w into acc0 and dw into acc1
NG_AVX2 NG_INLINE void rows4_avx2_core(const float* const* c, int n, const float* t,
                                       const float* w, const float* dw, float* acc0, float* acc1) {
    const float *p = c[0], *q = c[1], *u = c[2], *v = c[3];
    Py_ssize_t k = n - 1;
    __m256 x = _mm256_load_ps(t + 24 * k), y = _mm256_load_ps(t + 24 * k + 8),
           z = _mm256_load_ps(t + 24 * k + 16);
    __m256 s = _mm256_broadcast_ss(p + k);
    __m256 a0 = _mm256_mul_ps(s, x), a1 = _mm256_mul_ps(s, y), a2 = _mm256_mul_ps(s, z);
    s = _mm256_broadcast_ss(q + k);
    __m256 b0 = _mm256_mul_ps(s, x), b1 = _mm256_mul_ps(s, y), b2 = _mm256_mul_ps(s, z);
    s = _mm256_broadcast_ss(u + k);
    __m256 c0 = _mm256_mul_ps(s, x), c1 = _mm256_mul_ps(s, y), c2 = _mm256_mul_ps(s, z);
    s = _mm256_broadcast_ss(v + k);
    __m256 d0 = _mm256_mul_ps(s, x), d1 = _mm256_mul_ps(s, y), d2 = _mm256_mul_ps(s, z);
    for (--k; k >= 0; --k) {
        x = _mm256_load_ps(t + 24 * k);
        y = _mm256_load_ps(t + 24 * k + 8);
        z = _mm256_load_ps(t + 24 * k + 16);
        s = _mm256_broadcast_ss(p + k);
        a0 = _mm256_fmadd_ps(s, x, a0); a1 = _mm256_fmadd_ps(s, y, a1); a2 = _mm256_fmadd_ps(s, z, a2);
        s = _mm256_broadcast_ss(q + k);
        b0 = _mm256_fmadd_ps(s, x, b0); b1 = _mm256_fmadd_ps(s, y, b1); b2 = _mm256_fmadd_ps(s, z, b2);
        s = _mm256_broadcast_ss(u + k);
        c0 = _mm256_fmadd_ps(s, x, c0); c1 = _mm256_fmadd_ps(s, y, c1); c2 = _mm256_fmadd_ps(s, z, c2);
        s = _mm256_broadcast_ss(v + k);
        d0 = _mm256_fmadd_ps(s, x, d0); d1 = _mm256_fmadd_ps(s, y, d1); d2 = _mm256_fmadd_ps(s, z, d2);
    }
    if constexpr (Mode == 0) {
        _mm256_store_ps(acc0, a0); _mm256_store_ps(acc0 + 8, a1); _mm256_store_ps(acc0 + 16, a2);
        _mm256_store_ps(acc0 + 24, b0); _mm256_store_ps(acc0 + 32, b1); _mm256_store_ps(acc0 + 40, b2);
        _mm256_store_ps(acc0 + 48, c0); _mm256_store_ps(acc0 + 56, c1); _mm256_store_ps(acc0 + 64, c2);
        _mm256_store_ps(acc0 + 72, d0); _mm256_store_ps(acc0 + 80, d1); _mm256_store_ps(acc0 + 88, d2);
    } else {
        auto fold_into = [&](const float* wt, float* dst) {
            __m256 f0 = _mm256_fmadd_ps(d0, _mm256_load_ps(wt + 72), _mm256_load_ps(dst));
            __m256 f1 = _mm256_fmadd_ps(d1, _mm256_load_ps(wt + 80), _mm256_load_ps(dst + 8));
            __m256 f2 = _mm256_fmadd_ps(d2, _mm256_load_ps(wt + 88), _mm256_load_ps(dst + 16));
            f0 = _mm256_fmadd_ps(c0, _mm256_load_ps(wt + 48), f0);
            f1 = _mm256_fmadd_ps(c1, _mm256_load_ps(wt + 56), f1);
            f2 = _mm256_fmadd_ps(c2, _mm256_load_ps(wt + 64), f2);
            f0 = _mm256_fmadd_ps(b0, _mm256_load_ps(wt + 24), f0);
            f1 = _mm256_fmadd_ps(b1, _mm256_load_ps(wt + 32), f1);
            f2 = _mm256_fmadd_ps(b2, _mm256_load_ps(wt + 40), f2);
            _mm256_store_ps(dst, _mm256_fmadd_ps(a0, _mm256_load_ps(wt), f0));
            _mm256_store_ps(dst + 8, _mm256_fmadd_ps(a1, _mm256_load_ps(wt + 8), f1));
            _mm256_store_ps(dst + 16, _mm256_fmadd_ps(a2, _mm256_load_ps(wt + 16), f2));
        };
        fold_into(w, acc0);
        if constexpr (Mode == 2) fold_into(dw, acc1);
    }
}

NG_AVX2 NG_INLINE void rows1_avx2_inline(const float* c, int n, const float* t, float* r) {
    Py_ssize_t k = n - 1;
    __m256 s = _mm256_broadcast_ss(c + k);
    __m256 a = _mm256_mul_ps(s, _mm256_load_ps(t + 24 * k));
    __m256 b = _mm256_mul_ps(s, _mm256_load_ps(t + 24 * k + 8));
    __m256 d = _mm256_mul_ps(s, _mm256_load_ps(t + 24 * k + 16));
    for (--k; k >= 0; --k) {
        s = _mm256_broadcast_ss(c + k);
        a = _mm256_fmadd_ps(s, _mm256_load_ps(t + 24 * k), a);
        b = _mm256_fmadd_ps(s, _mm256_load_ps(t + 24 * k + 8), b);
        d = _mm256_fmadd_ps(s, _mm256_load_ps(t + 24 * k + 16), d);
    }
    _mm256_store_ps(r, a); _mm256_store_ps(r + 8, b); _mm256_store_ps(r + 16, d);
}

NG_AVX2 NG_INLINE void dot1_avx2_inline(const float* r, const float* t, float* acc) {
    _mm256_store_ps(acc, _mm256_fmadd_ps(_mm256_load_ps(r), _mm256_load_ps(t), _mm256_load_ps(acc)));
    _mm256_store_ps(acc + 8, _mm256_fmadd_ps(_mm256_load_ps(r + 8), _mm256_load_ps(t + 8), _mm256_load_ps(acc + 8)));
    _mm256_store_ps(acc + 16, _mm256_fmadd_ps(_mm256_load_ps(r + 16), _mm256_load_ps(t + 16), _mm256_load_ps(acc + 16)));
}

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

#if NG_X64
// Dedicated AVX2 dense driver: zero indirect calls, single vzeroupper at exit,
// thread-local scratch reuse, and register-fused value+gradient folding.
NG_AVX2 void dense_range_avx2(const Coeff& c, const Points& pts, float* out, float* grad,
                              Py_ssize_t start, Py_ssize_t end) {
    if (start >= end) return;
    const int nx = c.n[0], ny = c.n[1], nz = c.n[2];
    constexpr int w = 24;
    if (!grad && end - start <= 3) {
        const size_t cap = static_cast<size_t>(std::max({nx, ny, nz})) + 8;
        tls_dense_scratch.reserve(4 * cap);
        float* t[3];
        for (int a = 0; a < 3; ++a) t[a] = tls_dense_scratch.get() + a * cap;
        std::fill_n(tls_dense_scratch.get(), 4 * cap, 0.0f);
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
            out[i] = point_avx2(c, t[0], t[1], t[2], tls_dense_scratch.get() + 3 * cap);
        }
        return;
    }

    const size_t tile_bytes = static_cast<size_t>(nz) * w * sizeof(float) * (grad ? 2 : 1);
    const int tiles = static_cast<int>(std::max<size_t>(1, std::min<size_t>(6, 16384 / tile_bytes)));
    const int kinds = grad ? 2 : 1, sums = grad ? 3 : 1, outs = grad ? 4 : 1;
    const size_t line = static_cast<size_t>(w) * tiles;
    const size_t y_step = static_cast<size_t>(ny) * w, z_step = static_cast<size_t>(nz) * w;
    size_t need = 0;
    for (int a = 0; a < 3; ++a) need += c.n[a] * line * kinds;
    const size_t total = need + line * (4 * sums + outs) + 7 * static_cast<size_t>(w);
    tls_dense_scratch.reserve(total);
    float* next = tls_dense_scratch.get();
    const auto take = [&next](size_t n) { float* p = next; next += n; return p; };
    float* basis[3][2] = {};
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < kinds; ++k) basis[a][k] = take(c.n[a] * line);
    float* acc = take(line * 4 * sums);
    float* result = take(line * outs);
    float* r = take(4 * static_cast<size_t>(w));
    float* coords = take(3 * static_cast<size_t>(w));

    const bool fast_contig = (pts.col == static_cast<Py_ssize_t>(sizeof(float))) &&
                             (pts.row == static_cast<Py_ssize_t>(3 * sizeof(float)));

    for (Py_ssize_t base = start; base < end; base += static_cast<Py_ssize_t>(line)) {
        const Py_ssize_t count = std::min<Py_ssize_t>(static_cast<Py_ssize_t>(line), end - base);
        const int used = static_cast<int>((count + w - 1) / w);
        for (int t = 0; t < used; ++t) {
            const Py_ssize_t off = static_cast<Py_ssize_t>(t) * w;
            const int take_n = static_cast<int>(std::min<Py_ssize_t>(w, count - off));
            float *cx = coords, *cy = coords + w, *cz = coords + 2 * w;
            if (fast_contig) {
                const float* pf = reinterpret_cast<const float*>(pts.data + (base + off) * pts.row);
                for (int p = 0; p < take_n; ++p) {
                    cx[p] = pf[3 * p]; cy[p] = pf[3 * p + 1]; cz[p] = pf[3 * p + 2];
                }
            } else {
                for (int p = 0; p < take_n; ++p) {
                    cx[p] = pts.at(base + off + p, 0);
                    cy[p] = pts.at(base + off + p, 1);
                    cz[p] = pts.at(base + off + p, 2);
                }
            }
            for (int p = take_n; p < w; ++p) cx[p] = cy[p] = cz[p] = 0.0f;
            for (int a = 0; a < 3; ++a) {
                const size_t at = static_cast<size_t>(t) * c.n[a] * w;
                basis_avx2_inline(coords + a * w, c.n[a], basis[a][0] + at,
                                  grad ? basis[a][1] + at : nullptr);
            }
        }
        std::fill_n(result, line * outs, 0.0f);
        const auto tile_basis = [&](int axis, int kind, int t, int k) {
            return basis[axis][kind] + (static_cast<size_t>(t) * c.n[axis] + k) * w;
        };
        const auto tile_acc = [&](int g, int s, int t) {
            return acc + (static_cast<size_t>(g * sums + s) * tiles + t) * w;
        };
        const int whole = ny & ~3;
        for (int top = nx; top > 0;) {
            const int group = top % 4 ? top % 4 : 4, i0 = top - group;
            top = i0;
            std::fill_n(acc, line * 4 * sums, 0.0f);
            const auto row = [&](int g, int j) {
                return c.data + (static_cast<size_t>(i0 + g) * ny + j) * nz;
            };
            for (int j = ny - 1; j >= whole; --j) {
                const float* rows[4];
                for (int g = 0; g < group; ++g) rows[g] = row(g, j);
                for (int t = 0; t < used; ++t) {
                    for (int k = 0; k < kinds; ++k) {
                        const float* tz = tile_basis(2, k, t, 0);
                        if (group == 4) rows4_avx2_core<0>(rows, nz, tz, nullptr, nullptr, r, nullptr);
                        else for (int g = 0; g < group; ++g) rows1_avx2_inline(rows[g], nz, tz, r + g * w);
                        const float* tyj = tile_basis(1, 0, t, j);
                        const float* dyj = grad ? tile_basis(1, 1, t, j) : nullptr;
                        for (int g = 0; g < group; ++g) {
                            dot1_avx2_inline(r + g * w, tyj, tile_acc(g, 2 * k, t));
                            if (grad && k == 0)
                                dot1_avx2_inline(r + g * w, dyj, tile_acc(g, 1, t));
                        }
                    }
                }
            }
            for (int g = 0; g < group; ++g) {
                const float* tz0 = tile_basis(2, 0, 0, 0);
                const float* dz0 = grad ? tile_basis(2, 1, 0, 0) : nullptr;
                for (int j = whole - 4; j >= 0; j -= 4) {
                    const float* rows[4] = {row(g, j), row(g, j + 1), row(g, j + 2), row(g, j + 3)};
                    const float* ty0 = tile_basis(1, 0, 0, j);
                    if (!grad) {
                        float* dst = tile_acc(g, 0, 0);
                        for (int t = 0; t < used; ++t)
                            rows4_avx2_core<1>(rows, nz, tz0 + t * z_step, ty0 + t * y_step, nullptr,
                                               dst + t * w, nullptr);
                        continue;
                    }
                    const float* dy0 = tile_basis(1, 1, 0, j);
                    float *dst_v = tile_acc(g, 0, 0), *dst_y = tile_acc(g, 1, 0), *dst_z = tile_acc(g, 2, 0);
                    for (int t = 0; t < used; ++t) {
                        rows4_avx2_core<1>(rows, nz, dz0 + t * z_step, ty0 + t * y_step, nullptr,
                                           dst_z + t * w, nullptr);
                        rows4_avx2_core<2>(rows, nz, tz0 + t * z_step, ty0 + t * y_step, dy0 + t * y_step,
                                           dst_v + t * w, dst_y + t * w);
                    }
                }
            }
            for (int g = group - 1; g >= 0; --g) {
                for (int t = 0; t < used; ++t) {
                    const float* tx = tile_basis(0, 0, t, i0 + g);
                    const auto into = [&](int o) { return result + (static_cast<size_t>(o) * tiles + t) * w; };
                    dot1_avx2_inline(tile_acc(g, 0, t), tx, into(0));
                    if (grad) {
                        dot1_avx2_inline(tile_acc(g, 0, t), tile_basis(0, 1, t, i0 + g), into(1));
                        dot1_avx2_inline(tile_acc(g, 1, t), tx, into(2));
                        dot1_avx2_inline(tile_acc(g, 2, t), tx, into(3));
                    }
                }
            }
        }
        std::memcpy(out + base, result, static_cast<size_t>(count) * sizeof(float));
        if (grad)
            for (Py_ssize_t i = 0; i < count; ++i)
                for (int a = 0; a < 3; ++a) grad[3 * (base + i) + a] = result[(a + 1) * line + i];
    }
    _mm256_zeroupper();
}
#endif

// ---------------------------------------------------------------------------
// Dense evaluation of points [start, end). grad is null or has 3 floats per point.
// ---------------------------------------------------------------------------

void dense_range(const Coeff& c, const Points& pts, float* out, float* grad, Py_ssize_t start,
                 Py_ssize_t end, bool avx2) {
    if (start >= end) return;
#if NG_X64
    if (avx2) {
        dense_range_avx2(c, pts, out, grad, start, end);
        return;
    }
#else
    (void)avx2;
#endif
    const Ops& ops = kPortableOps;
    const int nx = c.n[0], ny = c.n[1], nz = c.n[2], w = ops.width;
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
    tls_dense_scratch.reserve(total);
    float* next = tls_dense_scratch.get();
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
// Block table: the same polynomial, re-expanded on small blocks.
//
// Every axis is cut into blocks, and on each block the polynomial is written in
// Chebyshev polynomials of the block's own coordinates u in [-1, 1]. High local
// degrees are then tiny. |T_k(u)| <= 1 and |T_k'(u)| <= k^2 bound the effect of
// each dropped term everywhere in the block, so the terms to keep are chosen by a
// proven bound, not by sampling. A block that cannot meet the bound with 16 terms
// per axis, and any point outside the cube, goes to the dense kernel.
//
// Kept terms form rows over z: for b, then a, with a + b <= top, lanes floats
// each. Narrow blocks have a, b, c < 8 and wide blocks a, b, c < 16.
// ---------------------------------------------------------------------------

struct Block {
    const float* data;  // null: use the dense kernel
    int16_t top, lanes;
};

struct Axis {
    int blocks = 0, terms = 0, n = 0;
    Buffer<float> edges, mid, scale;  // blocks - 1 inner edges, centers, 1 / half width
    std::vector<double> change;       // [block][n][16]: old term to new terms
    std::vector<double> tail;         // [block][2]: bound on terms >= `terms`
};

struct Table {
    Axis axis[3];
    std::vector<Block> blocks;
    std::vector<Buffer<float>> slabs;
    bool gradient = false;
    int lanes = 8;
    size_t bytes = 0, wide = 0, dense = 0;
    double value_bound = 0, gradient_bound = 0;
};

// c[m x cols] = a[m x n] b[n x cols], cols a multiple of 4.
void product_portable(const double* a, size_t sa, const double* b, size_t sb, double* c, size_t sc,
                      int m, int n, int cols) {
    for (int i = 0; i < m; ++i) {
        double* out = c + i * sc;
        std::fill_n(out, cols, 0.0);
        for (int k = 0; k < n; ++k) {
            const double s = a[i * sa + k];
            const double* in = b + k * sb;
            for (int j = 0; j < cols; ++j) out[j] += s * in[j];
        }
    }
}

// Sums of |c| and k^2 |c| over the first and the last 8 of 16 terms.
void row_sums(const double* c, double* s) {
    for (int half = 0; half < 2; ++half) {
        double plain = 0, square = 0;
        for (int k = 8 * half; k < 8 * half + 8; ++k) {
            plain += std::fabs(c[k]);
            square += std::fabs(c[k]) * k * k;
        }
        s[2 * half] = plain;
        s[2 * half + 1] = square;
    }
}

#if NG_X64
NG_AVX2 void product_avx2(const double* a, size_t sa, const double* b, size_t sb, double* c,
                          size_t sc, int m, int n, int cols) {
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            __m256d v[8];
            __m256d p0 = _mm256_setzero_pd(), p1 = p0, q0 = p0, q1 = p0, r0 = p0, r1 = p0, s0 = p0, s1 = p0;
            const double *a0 = a + i * sa, *a1 = a0 + sa, *a2 = a1 + sa, *a3 = a2 + sa;
            for (int k = 0; k < n; ++k) {
                const __m256d x = _mm256_loadu_pd(b + k * sb + j), y = _mm256_loadu_pd(b + k * sb + j + 4);
                __m256d s = _mm256_broadcast_sd(a0 + k);
                p0 = _mm256_fmadd_pd(s, x, p0); p1 = _mm256_fmadd_pd(s, y, p1);
                s = _mm256_broadcast_sd(a1 + k);
                q0 = _mm256_fmadd_pd(s, x, q0); q1 = _mm256_fmadd_pd(s, y, q1);
                s = _mm256_broadcast_sd(a2 + k);
                r0 = _mm256_fmadd_pd(s, x, r0); r1 = _mm256_fmadd_pd(s, y, r1);
                s = _mm256_broadcast_sd(a3 + k);
                s0 = _mm256_fmadd_pd(s, x, s0); s1 = _mm256_fmadd_pd(s, y, s1);
            }
            v[0] = p0; v[1] = p1; v[2] = q0; v[3] = q1; v[4] = r0; v[5] = r1; v[6] = s0; v[7] = s1;
            for (int r = 0; r < 4; ++r) {
                _mm256_storeu_pd(c + (i + r) * sc + j, v[2 * r]);
                _mm256_storeu_pd(c + (i + r) * sc + j + 4, v[2 * r + 1]);
            }
        }
        for (; i < m; ++i) {
            __m256d x = _mm256_setzero_pd(), y = x;
            for (int k = 0; k < n; ++k) {
                const __m256d s = _mm256_broadcast_sd(a + i * sa + k);
                x = _mm256_fmadd_pd(s, _mm256_loadu_pd(b + k * sb + j), x);
                y = _mm256_fmadd_pd(s, _mm256_loadu_pd(b + k * sb + j + 4), y);
            }
            _mm256_storeu_pd(c + i * sc + j, x);
            _mm256_storeu_pd(c + i * sc + j + 4, y);
        }
    }
    _mm256_zeroupper();
    if (j < cols) product_portable(a, sa, b + j, sb, c + j, sc, m, n, cols - j);
}
#endif

// Smallest `top` for which everything outside a + b <= top and c < lanes stays
// within the tolerances, or -1. bound receives the value and gradient bounds.
int choose_top(const double* sums, const int* terms, const double* scale, const double* tail,
               double value_tol, double gradient_tol, int lanes, double* bound) {
    double diagonal[31][4] = {}, lost[4] = {tail[0], tail[1], tail[1], tail[1]};
    for (int a = 0; a < terms[0]; ++a) {
        for (int b = 0; b < terms[1]; ++b) {
            const double* s = sums + 4 * (static_cast<size_t>(a) * terms[1] + b);
            const bool inside = a < lanes && b < lanes;
            const double x = scale[0] * a * a, y = scale[1] * b * b, z = scale[2];
            double* kept = inside ? diagonal[a + b] : lost;
            kept[0] += s[0]; kept[1] += x * s[0]; kept[2] += y * s[0]; kept[3] += z * s[1];
            double* rest = lanes == 16 && inside ? kept : lost;
            rest[0] += s[2]; rest[1] += x * s[2]; rest[2] += y * s[2]; rest[3] += z * s[3];
        }
    }
    int top = 2 * (lanes - 1);
    const auto fits = [&](const double* v) {
        // 0.1 % covers the rounding of block edges and of the bound itself.
        return 1.001 * v[0] <= value_tol &&
               (gradient_tol <= 0 || 1.001 * std::max({v[1], v[2], v[3]}) <= gradient_tol);
    };
    if (!fits(lost)) return -1;
    for (; top > 0; --top) {
        double more[4];
        for (int m = 0; m < 4; ++m) more[m] = lost[m] + diagonal[top][m];
        if (!fits(more)) break;
        std::copy(more, more + 4, lost);
    }
    bound[0] = 1.001 * lost[0];
    bound[1] = 1.001 * std::max({lost[1], lost[2], lost[3]});
    return top;
}

inline int row_count(int top, int lanes) {
    int rows = 0;
    for (int b = 0; b < lanes && b <= top; ++b) rows += std::min(lanes - 1, top - b) + 1;
    return rows;
}

// Fill the table. Returns false if it would need more than max_bytes.
bool build_table(const Coeff& c, Table& table, double value_tol, double gradient_tol, size_t max_bytes) {
    const auto product = [](const double* a, size_t sa, const double* b, size_t sb, double* out,
                            size_t sc, int m, int n, int cols) {
#if NG_X64
        if (kHasAvx2) return product_avx2(a, sa, b, sb, out, sc, m, n, cols);
#endif
        product_portable(a, sa, b, sb, out, sc, m, n, cols);
    };
    const Axis &ax = table.axis[0], &ay = table.axis[1], &az = table.axis[2];
    const int nx = c.n[0], ny = c.n[1], nz = c.n[2], terms[3] = {ax.terms, ay.terms, az.terms};
    const size_t pad = (static_cast<size_t>(nz) + 3) & ~size_t(3), plane = ny * pad;
    const size_t qx = ax.terms, qy = ay.terms, rows = qx * qy;
    Buffer<double> full(nx * plane), one(qx * plane), two(rows * pad), three(rows * 16), sums(rows * 4);
    std::fill_n(full.get(), full.size(), 0.0);
    for (int i = 0; i < nx * ny; ++i)
        for (int k = 0; k < nz; ++k) full.get()[i * pad + k] = c.data[static_cast<size_t>(i) * nz + k];
    // change is stored [n][16]; the first two products need its transpose.
    const auto transpose = [](const Axis& axis, int block, std::vector<double>& out) {
        out.resize(static_cast<size_t>(axis.terms) * axis.n);
        const double* in = axis.change.data() + static_cast<size_t>(block) * axis.n * 16;
        for (int i = 0; i < axis.n; ++i)
            for (int t = 0; t < axis.terms; ++t) out[static_cast<size_t>(t) * axis.n + i] = in[16 * i + t];
    };
    std::vector<double> tx, ty;
    std::vector<float> slab;
    std::vector<size_t> offsets;
    table.blocks.reserve(static_cast<size_t>(ax.blocks) * ay.blocks * az.blocks);
    for (int i = 0; i < ax.blocks; ++i) {
        transpose(ax, i, tx);
        product(tx.data(), nx, full.get(), plane, one.get(), plane, ax.terms, nx, static_cast<int>(plane));
        slab.clear();
        offsets.clear();
        for (int j = 0; j < ay.blocks; ++j) {
            transpose(ay, j, ty);
            for (size_t a = 0; a < qx; ++a)
                product(ty.data(), ny, one.get() + a * plane, pad, two.get() + a * qy * pad, pad, ay.terms, ny,
                        static_cast<int>(pad));
            for (int k = 0; k < az.blocks; ++k) {
                product(two.get(), pad, az.change.data() + static_cast<size_t>(k) * nz * 16, 16, three.get(), 16,
                        static_cast<int>(rows), nz, 16);
                for (size_t r = 0; r < rows; ++r) row_sums(three.get() + 16 * r, sums.get() + 4 * r);
                const double scale[3] = {ax.scale.get()[i], ay.scale.get()[j], az.scale.get()[k]};
                double tail[2], bound[2] = {0, 0};
                for (int m = 0; m < 2; ++m)
                    tail[m] = ax.tail[2 * i + m] + ay.tail[2 * j + m] + az.tail[2 * k + m];
                int lanes = 8, top = choose_top(sums.get(), terms, scale, tail, value_tol, gradient_tol, 8, bound);
                if (top < 0) {
                    lanes = 16;
                    top = choose_top(sums.get(), terms, scale, tail, value_tol, gradient_tol, 16, bound);
                }
                offsets.push_back(slab.size());
                if (top < 0) {
                    ++table.dense;
                    table.blocks.push_back({nullptr, -1, 0});
                    continue;
                }
                table.value_bound = std::max(table.value_bound, bound[0]);
                table.gradient_bound = std::max(table.gradient_bound, bound[1]);
                table.wide += lanes == 16;
                table.lanes = std::max(table.lanes, lanes);
                table.blocks.push_back({c.data, static_cast<int16_t>(top), static_cast<int16_t>(lanes)});
                const size_t at = slab.size(), size = static_cast<size_t>(row_count(top, lanes)) * lanes;
                if ((at + size) * sizeof(float) + table.bytes > max_bytes) return false;
                slab.resize(at + size, 0.0f);
                float* out = slab.data() + at;
                for (int b = 0; b < lanes && b <= top; ++b)
                    for (int a = 0; a < lanes && a <= top - b; ++a, out += lanes)
                        if (static_cast<size_t>(a) < qx && static_cast<size_t>(b) < qy)
                            for (int m = 0; m < lanes; ++m)
                                out[m] = static_cast<float>(three.get()[(a * qy + b) * 16 + m]);
            }
        }
        Buffer<float> kept(slab.size());
        std::copy(slab.begin(), slab.end(), kept.get());
        const size_t first = table.blocks.size() - offsets.size();
        for (size_t m = 0; m < offsets.size(); ++m)
            if (table.blocks[first + m].data) table.blocks[first + m].data = kept.get() + offsets[m];
        table.bytes += slab.size() * sizeof(float);
        table.slabs.push_back(std::move(kept));
    }
    for (Axis& axis : table.axis) {
        std::vector<double>().swap(axis.change);
        std::vector<double>().swap(axis.tail);
    }
    return true;
}

// Local coordinates and bases of a group of points.
constexpr int kGroup = 128;
struct Group {
    alignas(64) float x[3][kGroup];              // global coordinates
    alignas(64) float mid[3][kGroup], scale[3][kGroup];
    alignas(64) int32_t index[3][kGroup];
    alignas(64) float t[2][16][kGroup], d[2][16][kGroup];  // axes x and y
    alignas(64) float tz[kGroup][16], dz[kGroup][16];
    const float* data[kGroup];
    int16_t top[kGroup];
    float value[kGroup], gradient[kGroup][3];
};

struct LocalOps {
    // Both work on the first `count` points, rounded up to a multiple of 16.
    void (*locate)(const Axis& axis, const float* x, int32_t* index, int count);
    void (*basis)(Group& g, int count, int lanes, bool gradient);
    // Evaluate the listed points, which share `top` and `lanes`.
    void (*narrow[15])(Group& g, const uint8_t* list, int count);
    void (*narrow_gradient[15])(Group& g, const uint8_t* list, int count);
    void (*wide)(Group& g, const uint8_t* list, int count, bool gradient);
};

void locate_portable(const Axis& axis, const float* x, int32_t* index, int count) {
    const float* edges = axis.edges.get();
    std::fill_n(index, count, 0);
    for (int m = 0; m + 1 < axis.blocks; ++m)
        for (int p = 0; p < count; ++p) index[p] += x[p] >= edges[m];
}

void basis_local_portable(Group& g, int count, int lanes, bool gradient) {
    alignas(64) float z[2][16][kGroup];
    for (int a = 0; a < 3; ++a) {
        float (*t)[kGroup] = a < 2 ? g.t[a] : z[0];
        float (*d)[kGroup] = a < 2 ? g.d[a] : z[1];
        float u[kGroup];
        for (int p = 0; p < count; ++p) {
            u[p] = (g.x[a][p] - g.mid[a][p]) * g.scale[a][p];
            t[0][p] = 1.0f; t[1][p] = u[p]; d[0][p] = 0.0f; d[1][p] = 1.0f;
        }
        for (int k = 2; k < lanes; ++k) {
            for (int p = 0; p < count; ++p) t[k][p] = 2.0f * u[p] * t[k - 1][p] - t[k - 2][p];
            if (gradient)
                for (int p = 0; p < count; ++p)
                    d[k][p] = 2.0f * (t[k - 1][p] + u[p] * d[k - 1][p]) - d[k - 2][p];
        }
    }
    for (int p = 0; p < count; ++p)
        for (int k = 0; k < lanes; ++k) {
            g.tz[p][k] = z[0][k][p];
            if (gradient) g.dz[p][k] = z[1][k][p];
        }
}

template <int L>
void point_portable(Group& g, const uint8_t* list, int count, bool gradient) {
    for (int m = 0; m < count; ++m) {
        const int p = list[m], top = g.top[p];
        const float* c = g.data[p];
        float inner[L][L] = {}, slope[L][L] = {};
        const int last = std::min(L - 1, top);
        for (int b = 0; b <= last; ++b)
            for (int a = 0; a <= std::min(L - 1, top - b); ++a, c += L)
                for (int k = 0; k < L; ++k) {
                    inner[a][k] += c[k] * g.t[1][b][p];
                    if (gradient) slope[a][k] += c[k] * g.d[1][b][p];
                }
        float v = 0, x = 0, y = 0, z = 0;
        for (int a = last; a >= 0; --a) {
            float row = 0, row_y = 0, row_z = 0;
            for (int k = L - 1; k >= 0; --k) {
                row += inner[a][k] * g.tz[p][k];
                if (gradient) {
                    row_y += slope[a][k] * g.tz[p][k];
                    row_z += inner[a][k] * g.dz[p][k];
                }
            }
            v += row * g.t[0][a][p];
            if (gradient) {
                x += row * g.d[0][a][p];
                y += row_y * g.t[0][a][p];
                z += row_z * g.t[0][a][p];
            }
        }
        g.value[p] = v;
        g.gradient[p][0] = x; g.gradient[p][1] = y; g.gradient[p][2] = z;
    }
}

template <int L, bool G>
void list_portable(Group& g, const uint8_t* list, int count) { point_portable<L>(g, list, count, G); }

#define NG_ALL15(f) {f, f, f, f, f, f, f, f, f, f, f, f, f, f, f}
const LocalOps kPortableLocal = {locate_portable, basis_local_portable, NG_ALL15((list_portable<8, false>)),
                                 NG_ALL15((list_portable<8, true>)), point_portable<16>};

#if NG_X64

NG_AVX2 void locate_avx2(const Axis& axis, const float* x, int32_t* index, int count) {
    const float* edges = axis.edges.get();
    for (int p = 0; p < count; p += 16) {
        const __m256 a = _mm256_load_ps(x + p), b = _mm256_load_ps(x + p + 8);
        __m256i i = _mm256_setzero_si256(), j = i;
        for (int m = 0; m + 1 < axis.blocks; ++m) {
            const __m256 e = _mm256_broadcast_ss(edges + m);
            i = _mm256_sub_epi32(i, _mm256_castps_si256(_mm256_cmp_ps(a, e, _CMP_GE_OQ)));
            j = _mm256_sub_epi32(j, _mm256_castps_si256(_mm256_cmp_ps(b, e, _CMP_GE_OQ)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(index + p), i);
        _mm256_store_si256(reinterpret_cast<__m256i*>(index + p + 8), j);
    }
    _mm256_zeroupper();
}

NG_AVX2 NG_INLINE void transpose8(__m256* r) {
    __m256 s[8], u[8];
    for (int i = 0; i < 8; i += 2) {
        s[i] = _mm256_unpacklo_ps(r[i], r[i + 1]);
        s[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        u[i] = _mm256_shuffle_ps(s[i], s[i + 2], 0x44);
        u[i + 1] = _mm256_shuffle_ps(s[i], s[i + 2], 0xEE);
        u[i + 2] = _mm256_shuffle_ps(s[i + 1], s[i + 3], 0x44);
        u[i + 3] = _mm256_shuffle_ps(s[i + 1], s[i + 3], 0xEE);
    }
    for (int i = 0; i < 4; ++i) {
        r[i] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x20);
        r[i + 4] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x31);
    }
}

NG_AVX2 void basis_local_avx2(Group& g, int count, int lanes, bool gradient) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    for (int p = 0; p < count; p += 8) {
        for (int a = 0; a < 3; ++a) {
            const __m256 u = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(g.x[a] + p), _mm256_load_ps(g.mid[a] + p)),
                                           _mm256_load_ps(g.scale[a] + p));
            const __m256 two = _mm256_add_ps(u, u);
            __m256 t[16], d[16];
            t[0] = one; t[1] = u; d[0] = zero; d[1] = one;
            for (int k = 2; k < lanes; ++k) t[k] = _mm256_fmsub_ps(two, t[k - 1], t[k - 2]);
            if (gradient)
                for (int k = 2; k < lanes; ++k)
                    d[k] = _mm256_fmadd_ps(two, d[k - 1], _mm256_sub_ps(_mm256_add_ps(t[k - 1], t[k - 1]), d[k - 2]));
            if (a < 2) {
                for (int k = 0; k < lanes; ++k) _mm256_store_ps(g.t[a][k] + p, t[k]);
                if (gradient)
                    for (int k = 0; k < lanes; ++k) _mm256_store_ps(g.d[a][k] + p, d[k]);
                continue;
            }
            for (int k = 0; k < lanes; k += 8) {
                transpose8(t + k);
                for (int m = 0; m < 8; ++m) _mm256_store_ps(g.tz[p + m] + k, t[k + m]);
                if (gradient) {
                    transpose8(d + k);
                    for (int m = 0; m < 8; ++m) _mm256_store_ps(g.dz[p + m] + k, d[k + m]);
                }
            }
        }
    }
    _mm256_zeroupper();
}

NG_AVX2 NG_INLINE void prefetch(const float* data, int rows) {
    for (int r = 0; r < rows; r += 2) _mm_prefetch(reinterpret_cast<const char*>(data + 8 * r), _MM_HINT_T0);
}

// Rows before row (b, a) of a narrow block.
constexpr int row_at(int top, int b, int a) {
    int rows = a;
    for (int i = 0; i < b; ++i) rows += (top - i < 7 ? top - i : 7) + 1;
    return rows;
}

constexpr int kAhead = 3;  // points to prefetch ahead

#define NG_TERM(A, B)                                                                             \
    if constexpr (Top >= (A) + (B)) {                                                             \
        constexpr int at = 8 * row_at(Top, B, A);                                                 \
        r##A = _mm256_fmadd_ps(_mm256_load_ps(c + at), y, r##A);                                  \
    }
#define NG_COLUMN(B)                                                                              \
    if constexpr (Top >= (B)) {                                                                   \
        const __m256 y = _mm256_broadcast_ss(ty + (B)*kGroup);                                    \
        NG_TERM(0, B) NG_TERM(1, B) NG_TERM(2, B) NG_TERM(3, B)                                   \
        NG_TERM(4, B) NG_TERM(5, B) NG_TERM(6, B) NG_TERM(7, B)                                   \
    }

template <int Top>
NG_AVX2 void narrow_avx2(Group& g, const uint8_t* list, int count) {
    constexpr int rows = row_at(Top, Top < 7 ? Top + 1 : 8, 0);
    for (int m = 0; m < count; ++m) {
        if (m + kAhead < count) prefetch(g.data[list[m + kAhead]], rows);
        const int p = list[m];
        const float *c = g.data[p], *tx = &g.t[0][0][p], *ty = &g.t[1][0][p];
        __m256 r0 = _mm256_setzero_ps(), r1 = r0, r2 = r0, r3 = r0, r4 = r0, r5 = r0, r6 = r0, r7 = r0;
        NG_COLUMN(7) NG_COLUMN(6) NG_COLUMN(5) NG_COLUMN(4)
        NG_COLUMN(3) NG_COLUMN(2) NG_COLUMN(1)
        const __m256 y = _mm256_broadcast_ss(ty);
        NG_TERM(0, 0) NG_TERM(1, 0) NG_TERM(2, 0) NG_TERM(3, 0)
        NG_TERM(4, 0) NG_TERM(5, 0) NG_TERM(6, 0) NG_TERM(7, 0)
        __m256 high = _mm256_mul_ps(r7, _mm256_broadcast_ss(tx + 7 * kGroup));
        high = _mm256_fmadd_ps(r6, _mm256_broadcast_ss(tx + 6 * kGroup), high);
        high = _mm256_fmadd_ps(r5, _mm256_broadcast_ss(tx + 5 * kGroup), high);
        high = _mm256_fmadd_ps(r4, _mm256_broadcast_ss(tx + 4 * kGroup), high);
        __m256 low = _mm256_fmadd_ps(r3, _mm256_broadcast_ss(tx + 3 * kGroup), high);
        low = _mm256_fmadd_ps(r2, _mm256_broadcast_ss(tx + 2 * kGroup), low);
        low = _mm256_fmadd_ps(r1, _mm256_broadcast_ss(tx + kGroup), low);
        low = _mm256_add_ps(r0, low);
        _mm_store_ss(g.value + p, _mm_set_ss(sum8(_mm256_mul_ps(low, _mm256_load_ps(g.tz[p])))));
    }
    _mm256_zeroupper();
}

#undef NG_TERM
#undef NG_COLUMN

// Four a at a time: value rows r and d/dy rows s share each load.
#define NG_TERM(A, I, B)                                                                          \
    if constexpr (Top >= First + (I) + (B)) {                                                     \
        constexpr int at = 8 * row_at(Top, B, First + (I));                                       \
        const __m256 v = _mm256_load_ps(c + at);                                                  \
        r##A = _mm256_fmadd_ps(v, y, r##A);                                                       \
        s##A = _mm256_fmadd_ps(v, e, s##A);                                                       \
    }
#define NG_COLUMN(B)                                                                              \
    if constexpr (Top >= First + (B)) {                                                           \
        const __m256 y = _mm256_broadcast_ss(ty + (B)*kGroup), e = _mm256_broadcast_ss(dy + (B)*kGroup); \
        NG_TERM(0, 0, B) NG_TERM(1, 1, B) NG_TERM(2, 2, B) NG_TERM(3, 3, B)                       \
    }

template <int Top, int First>
NG_AVX2 NG_INLINE void half_avx2(const float* c, const float* tx, const float* dx, const float* ty,
                                 const float* dy, __m256& v, __m256& vx, __m256& vy) {
    __m256 r0 = _mm256_setzero_ps(), r1 = r0, r2 = r0, r3 = r0, s0 = r0, s1 = r0, s2 = r0, s3 = r0;
    NG_COLUMN(7) NG_COLUMN(6) NG_COLUMN(5) NG_COLUMN(4)
    NG_COLUMN(3) NG_COLUMN(2) NG_COLUMN(1) NG_COLUMN(0)
    const auto at = [](const float* t, int i) { return t + static_cast<size_t>(First + i) * kGroup; };
    __m256 t = _mm256_broadcast_ss(at(tx, 3));
    v = _mm256_fmadd_ps(r3, t, v); vy = _mm256_fmadd_ps(s3, t, vy);
    t = _mm256_broadcast_ss(at(tx, 2));
    v = _mm256_fmadd_ps(r2, t, v); vy = _mm256_fmadd_ps(s2, t, vy);
    t = _mm256_broadcast_ss(at(tx, 1));
    v = _mm256_fmadd_ps(r1, t, v); vy = _mm256_fmadd_ps(s1, t, vy);
    t = _mm256_broadcast_ss(at(tx, 0));
    v = _mm256_fmadd_ps(r0, t, v); vy = _mm256_fmadd_ps(s0, t, vy);
    vx = _mm256_fmadd_ps(r3, _mm256_broadcast_ss(at(dx, 3)), vx);
    vx = _mm256_fmadd_ps(r2, _mm256_broadcast_ss(at(dx, 2)), vx);
    vx = _mm256_fmadd_ps(r1, _mm256_broadcast_ss(at(dx, 1)), vx);
    vx = _mm256_fmadd_ps(r0, _mm256_broadcast_ss(at(dx, 0)), vx);
}

#undef NG_TERM
#undef NG_COLUMN

NG_AVX2 NG_INLINE void store_gradient(Group& g, int p, __m256 v, __m256 vx, __m256 vy, __m256 vz) {
    const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(v, vx), _mm256_hadd_ps(vy, vz));
    alignas(16) float out[4];
    _mm_store_ps(out, _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
    std::memcpy(g.value + p, out, sizeof(float));
    std::memcpy(g.gradient[p], out + 1, 3 * sizeof(float));
}

template <int Top>
NG_AVX2 void narrow_gradient_avx2(Group& g, const uint8_t* list, int count) {
    constexpr int rows = row_at(Top, Top < 7 ? Top + 1 : 8, 0);
    for (int m = 0; m < count; ++m) {
        if (m + kAhead < count) prefetch(g.data[list[m + kAhead]], rows);
        const int p = list[m];
        const float *tx = &g.t[0][0][p], *ty = &g.t[1][0][p], *dx = &g.d[0][0][p], *dy = &g.d[1][0][p];
        __m256 v = _mm256_setzero_ps(), vx = v, vy = v;
        half_avx2<Top, 4>(g.data[p], tx, dx, ty, dy, v, vx, vy);
        half_avx2<Top, 0>(g.data[p], tx, dx, ty, dy, v, vx, vy);
        const __m256 tz = _mm256_load_ps(g.tz[p]);
        store_gradient(g, p, _mm256_mul_ps(v, tz), _mm256_mul_ps(vx, tz), _mm256_mul_ps(vy, tz),
                       _mm256_mul_ps(v, _mm256_load_ps(g.dz[p])));
    }
    _mm256_zeroupper();
}

NG_AVX2 void wide_avx2(Group& g, const uint8_t* list, int count, bool gradient) {
    for (int m = 0; m < count; ++m) {
        const int p = list[m], top = g.top[p], last = std::min(15, top);
        const __m256 tz = _mm256_load_ps(g.tz[p]), tz1 = _mm256_load_ps(g.tz[p] + 8);
        const __m256 zero = _mm256_setzero_ps();
        const float* c = g.data[p];
        __m256 v0 = zero, v1 = zero, x0 = zero, x1 = zero, y0 = zero, y1 = zero;
        // Outer sum over b keeps two accumulators per kind and needs no array:
        // each b contributes (sum_a c T_a) T_b, and (sum_a c T_a') T_b, and so on.
        for (int b = 0; b <= last; ++b) {
            __m256 r0 = zero, r1 = zero, s0 = zero, s1 = zero;
            const int stop = std::min(15, top - b);
            for (int a = 0; a <= stop; ++a, c += 16) {
                const __m256 lo = _mm256_load_ps(c), hi = _mm256_load_ps(c + 8);
                const __m256 t = _mm256_broadcast_ss(&g.t[0][a][p]);
                r0 = _mm256_fmadd_ps(lo, t, r0); r1 = _mm256_fmadd_ps(hi, t, r1);
                if (gradient) {
                    const __m256 d = _mm256_broadcast_ss(&g.d[0][a][p]);
                    s0 = _mm256_fmadd_ps(lo, d, s0); s1 = _mm256_fmadd_ps(hi, d, s1);
                }
            }
            const __m256 t = _mm256_broadcast_ss(&g.t[1][b][p]);
            v0 = _mm256_fmadd_ps(r0, t, v0); v1 = _mm256_fmadd_ps(r1, t, v1);
            if (gradient) {
                const __m256 d = _mm256_broadcast_ss(&g.d[1][b][p]);
                x0 = _mm256_fmadd_ps(s0, t, x0); x1 = _mm256_fmadd_ps(s1, t, x1);
                y0 = _mm256_fmadd_ps(r0, d, y0); y1 = _mm256_fmadd_ps(r1, d, y1);
            }
        }
        const __m256 v = _mm256_fmadd_ps(v0, tz, _mm256_mul_ps(v1, tz1));
        if (gradient) {
            const __m256 z = _mm256_fmadd_ps(v0, _mm256_load_ps(g.dz[p]),
                                             _mm256_mul_ps(v1, _mm256_load_ps(g.dz[p] + 8)));
            store_gradient(g, p, v, _mm256_fmadd_ps(x0, tz, _mm256_mul_ps(x1, tz1)),
                           _mm256_fmadd_ps(y0, tz, _mm256_mul_ps(y1, tz1)), z);
        } else {
            _mm_store_ss(g.value + p, _mm_set_ss(sum8(v)));
        }
    }
    _mm256_zeroupper();
}

#define NG_EACH15(f) {f<0>, f<1>, f<2>, f<3>, f<4>, f<5>, f<6>, f<7>, f<8>, f<9>, f<10>, f<11>, f<12>, f<13>, f<14>}
const LocalOps kAvx2Local = {locate_avx2, basis_local_avx2, NG_EACH15(narrow_avx2),
                             NG_EACH15(narrow_gradient_avx2), wide_avx2};
#endif

// Load points into g.x and find their blocks. source[p] is the index of point p;
// outside[p] marks points beyond the cube and NaN, which the dense kernel takes.
void place(Group& g, const Table& table, const LocalOps& ops, const Points& pts, const Py_ssize_t* source,
           int count, bool* outside) {
    const int padded = (count + 15) & ~15;
    for (int p = 0; p < count; ++p) {
        const float x = pts.at(source[p], 0), y = pts.at(source[p], 1), z = pts.at(source[p], 2);
        const bool inside = std::fabs(x) <= 1.0f && std::fabs(y) <= 1.0f && std::fabs(z) <= 1.0f;
        outside[p] = !inside;
        g.x[0][p] = inside ? x : 0.0f;
        g.x[1][p] = inside ? y : 0.0f;
        g.x[2][p] = inside ? z : 0.0f;
    }
    for (int a = 0; a < 3; ++a) {
        for (int p = count; p < padded; ++p) g.x[a][p] = 0.0f;
        ops.locate(table.axis[a], g.x[a], g.index[a], padded);
    }
}

// Evaluate points [start, end) with the table.
void table_range(const Coeff& c, const Table& table, const Points& pts, float* out, float* grad,
                 Py_ssize_t start, Py_ssize_t end, bool avx2) {
#if NG_X64
    const LocalOps& ops = avx2 ? kAvx2Local : kPortableLocal;
#else
    const LocalOps& ops = kPortableLocal;
#endif
    Group g;
    bool outside[kGroup];
    Py_ssize_t source[kGroup];
    const size_t ky = table.axis[1].blocks, kz = table.axis[2].blocks, blocks = table.blocks.size();
    const auto block_of = [&](int p) { return (g.index[0][p] * ky + g.index[1][p]) * kz + g.index[2][p]; };
    std::vector<Py_ssize_t> left;  // points for the dense kernel

    // Visit large batches block by block, so that a block is fetched from memory
    // once per chunk instead of once per point.
    constexpr Py_ssize_t kChunk = 1 << 17;
    const bool sorted = end - start >= static_cast<Py_ssize_t>(blocks / 2);
    std::vector<uint32_t> key, order, first;
    if (sorted) {
        const size_t most = static_cast<size_t>(std::min(kChunk, end - start));
        key.resize(most);
        order.resize(most);
    }
    for (Py_ssize_t chunk = start; chunk < end; chunk += kChunk) {
        const Py_ssize_t size = std::min(kChunk, end - chunk);
        if (sorted) {
            first.assign(blocks + 1, 0);
            for (Py_ssize_t base = 0; base < size; base += kGroup) {
                const int count = static_cast<int>(std::min<Py_ssize_t>(kGroup, size - base));
                for (int p = 0; p < count; ++p) source[p] = chunk + base + p;
                place(g, table, ops, pts, source, count, outside);
                for (int p = 0; p < count; ++p) ++first[(key[base + p] = static_cast<uint32_t>(block_of(p))) + 1];
            }
            for (size_t b = 0; b < blocks; ++b) first[b + 1] += first[b];
            for (Py_ssize_t i = 0; i < size; ++i) order[first[key[i]]++] = static_cast<uint32_t>(i);
        }
        for (Py_ssize_t base = 0; base < size; base += kGroup) {
            const int count = static_cast<int>(std::min<Py_ssize_t>(kGroup, size - base));
            for (int p = 0; p < count; ++p) source[p] = chunk + (sorted ? order[base + p] : base + p);
            place(g, table, ops, pts, source, count, outside);
            // Bucket the points by block shape: each kernel then runs over a list.
            uint8_t bucket[kGroup], list[kGroup];
            int sizes[17] = {}, at[17] = {};
            for (int p = 0; p < count; ++p) {
                const Block& block = table.blocks[block_of(p)];
                g.data[p] = block.data;
                g.top[p] = block.top;
                bucket[p] = static_cast<uint8_t>(outside[p] || !block.data ? 16 : block.lanes == 16 ? 15 : block.top);
                ++sizes[bucket[p]];
            }
            for (int b = 1; b < 17; ++b) at[b] = at[b - 1] + sizes[b - 1];
            const int first_dense = at[16];
            for (int p = 0; p < count; ++p) list[at[bucket[p]]++] = static_cast<uint8_t>(p);
            const int padded = (count + 15) & ~15;
            for (int a = 0; a < 3; ++a) {
                const float *mid = table.axis[a].mid.get(), *scale = table.axis[a].scale.get();
                for (int p = 0; p < padded; ++p) {
                    g.mid[a][p] = mid[g.index[a][p]];
                    g.scale[a][p] = scale[g.index[a][p]];
                }
            }
            ops.basis(g, padded, table.lanes, grad != nullptr);
            for (int b = 0, from = 0; b < 16; from += sizes[b++]) {
                if (!sizes[b]) continue;
                if (b == 15) ops.wide(g, list + from, sizes[b], grad != nullptr);
                else (grad ? ops.narrow_gradient : ops.narrow)[b](g, list + from, sizes[b]);
            }
            for (int m = 0; m < first_dense; ++m) {
                const int p = list[m];
                out[source[p]] = g.value[p];
                if (grad)
                    for (int a = 0; a < 3; ++a) grad[3 * source[p] + a] = g.gradient[p][a] * g.scale[a][p];
            }
            for (int m = first_dense; m < count; ++m) left.push_back(source[list[m]]);
        }
    }
    if (left.empty()) return;
    const Py_ssize_t count = static_cast<Py_ssize_t>(left.size());
    std::vector<float> where(3 * left.size()), value(left.size()), slope(grad ? 3 * left.size() : 0);
    for (Py_ssize_t m = 0; m < count; ++m)
        for (int a = 0; a < 3; ++a) where[3 * m + a] = pts.at(left[m], a);
    const Points gathered{reinterpret_cast<const char*>(where.data()), 3 * sizeof(float), sizeof(float)};
    dense_range(c, gathered, value.data(), grad ? slope.data() : nullptr, 0, count, avx2);
    for (Py_ssize_t m = 0; m < count; ++m) {
        out[left[m]] = value[m];
        if (grad) std::copy_n(&slope[3 * m], 3, grad + 3 * left[m]);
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

const char* const kTableName = "neural_geometry._chebyshev.table";

void free_table(PyObject* capsule) {
    delete static_cast<Table*>(PyCapsule_GetPointer(capsule, kTableName));
}

// axes: three tuples (edges, mid, scale, change, tail), see block_axis in chebyshev.py.
bool open_axis(PyObject* tuple, Axis& axis, int n) {
    PyObject* item[5];
    if (!PyArg_ParseTuple(tuple, "OOOOO", item, item + 1, item + 2, item + 3, item + 4)) return false;
    View edges, mid, scale, change, tail;
    if (!edges.open(item[0], "edges", 'f', 1, kRead) || !mid.open(item[1], "mid", 'f', 1, kRead) ||
        !scale.open(item[2], "scale", 'f', 1, kRead) || !change.open(item[3], "change", 'd', 3, kRead) ||
        !tail.open(item[4], "tail", 'd', 2, kRead))
        return false;
    const Py_ssize_t blocks = mid.dim(0), terms = change.dim(1);
    if (blocks < 1 || blocks > 1024 || edges.dim(0) != blocks - 1 || scale.dim(0) != blocks ||
        change.dim(0) != blocks || terms < 1 || terms > 16 || change.dim(2) != n || tail.dim(0) != blocks ||
        tail.dim(1) != 2) {
        PyErr_SetString(PyExc_ValueError, "inconsistent block axis");
        return false;
    }
    axis.blocks = static_cast<int>(blocks);
    axis.terms = static_cast<int>(terms);
    axis.n = n;
    const auto copy = [](const View& from, Buffer<float>& to) {
        to = Buffer<float>(static_cast<size_t>(from.dim(0)));
        std::copy_n(static_cast<const float*>(from.buffer.buf), to.size(), to.get());
    };
    copy(edges, axis.edges); copy(mid, axis.mid); copy(scale, axis.scale);
    const double* in = static_cast<const double*>(change.buffer.buf);
    axis.change.assign(static_cast<size_t>(blocks) * n * 16, 0.0);
    for (Py_ssize_t b = 0; b < blocks; ++b)
        for (Py_ssize_t t = 0; t < terms; ++t)
            for (int i = 0; i < n; ++i) axis.change[(b * n + i) * 16 + t] = *in++;
    const double* bound = static_cast<const double*>(tail.buffer.buf);
    axis.tail.assign(bound, bound + 2 * blocks);
    return true;
}

PyObject* py_build(PyObject*, PyObject* args) {
    PyObject *coeff, *axes[3];
    double value_tol, gradient_tol;
    Py_ssize_t max_bytes;
    if (!PyArg_ParseTuple(args, "O(OOO)ddn", &coeff, axes, axes + 1, axes + 2, &value_tol, &gradient_tol, &max_bytes))
        return nullptr;
    View view;
    Coeff c{};
    if (!open_coeff(view, coeff, c)) return nullptr;
    std::unique_ptr<Table> table;
    bool fits = false, memory = true;
    try {
        table.reset(new Table);
        for (int a = 0; a < 3; ++a)
            if (!open_axis(axes[a], table->axis[a], c.n[a])) return nullptr;
        table->gradient = gradient_tol > 0;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
    Py_BEGIN_ALLOW_THREADS
    try {
        fits = build_table(c, *table, value_tol, gradient_tol, static_cast<size_t>(std::max<Py_ssize_t>(0, max_bytes)));
    } catch (const std::bad_alloc&) {
        memory = false;
    }
    Py_END_ALLOW_THREADS
    if (!memory) return PyErr_NoMemory();
    if (!fits) Py_RETURN_NONE;
    const Table& t = *table;
    PyObject* info = Py_BuildValue(
        "{s:n,s:n,s:n,s:n,s:d,s:d}", "blocks", static_cast<Py_ssize_t>(t.blocks.size()), "wide_blocks",
        static_cast<Py_ssize_t>(t.wide), "dense_blocks", static_cast<Py_ssize_t>(t.dense), "bytes",
        static_cast<Py_ssize_t>(t.bytes + t.blocks.size() * sizeof(Block)), "value_bound", t.value_bound,
        "gradient_bound", t.gradient_bound);
    if (!info) return nullptr;
    PyObject* capsule = PyCapsule_New(table.get(), kTableName, free_table);
    if (!capsule) {
        Py_DECREF(info);
        return nullptr;
    }
    table.release();
    return Py_BuildValue("NN", capsule, info);
}

PyObject* py_evaluate(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* names[] = {"coeff", "points", "out", "gradient", "force_scalar", "num_threads", "table", nullptr};
    PyObject *coeff, *points, *out, *gradient = Py_None, *capsule = Py_None;
    int scalar = 0, threads = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|OpiO", const_cast<char**>(names), &coeff, &points,
                                     &out, &gradient, &scalar, &threads, &capsule))
        return nullptr;
    View view;
    Coeff c{};
    Query q;
    if (!open_coeff(view, coeff, c) || !q.open(points, out, gradient)) return nullptr;
    const Table* table = nullptr;
    if (capsule != Py_None) {
        table = static_cast<const Table*>(PyCapsule_GetPointer(capsule, kTableName));
        if (!table) return nullptr;
        for (int a = 0; a < 3; ++a) {
            if (table->axis[a].n != c.n[a] || (q.grad && !table->gradient)) {
                PyErr_SetString(PyExc_ValueError, "the table was not built for this query");
                return nullptr;
            }
        }
    }
    bool ok = false;
    Py_BEGIN_ALLOW_THREADS
    ok = parallel(q.count, threads, [&](Py_ssize_t a, Py_ssize_t b) {
        if (table) table_range(c, *table, q.pts, q.out, q.grad, a, b, kHasAvx2 && !scalar);
        else dense_range(c, q.pts, q.out, q.grad, a, b, kHasAvx2 && !scalar);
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
    {"build_table", py_build, METH_VARARGS, "Re-expand on blocks; returns (table, info), or None if over max_bytes."},
    {"info", py_info, METH_NOARGS, "Compiler and instruction-set information."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {PyModuleDef_HEAD_INIT, "_chebyshev", "Tensor-product Chebyshev kernels.", -1,
                       kMethods, nullptr, nullptr, nullptr, nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__chebyshev(void) { return PyModule_Create(&kModule); }
