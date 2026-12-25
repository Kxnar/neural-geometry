// Optional C++ evaluator for 3D tensor-product Chebyshev interpolants.
// Plain CPython C API + buffer protocol; no third-party build or runtime dependencies.
// Compiles on MSVC (Windows x86-64), GCC/Clang (Linux/macOS x86-64), and non-x86 targets.
// Uses runtime CPUID + XGETBV dispatch so machines without AVX2+FMA run the scalar path.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define NG_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define NG_X86 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NG_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define NG_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define NG_TARGET_AVX2
#define NG_RESTRICT __restrict
#else
#define NG_TARGET_AVX2
#define NG_RESTRICT
#endif

namespace {

const char* compiler_info() {
#if defined(_MSC_VER)
#define NG_STR_IMPL(x) #x
#define NG_STR(x) NG_STR_IMPL(x)
    return "MSVC " NG_STR(_MSC_FULL_VER);
#undef NG_STR
#undef NG_STR_IMPL
#elif defined(__clang__)
    return "Clang " __clang_version__;
#elif defined(__GNUC__)
    return "GCC " __VERSION__;
#else
    return "Unknown";
#endif
}

bool detect_avx2_fma() {
#if NG_X86
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool has_osxsave = (info[2] & (1 << 27)) != 0;
    const bool has_avx = (info[2] & (1 << 28)) != 0;
    const bool has_fma = (info[2] & (1 << 12)) != 0;
    if (!has_osxsave || !has_avx || !has_fma) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    const bool has_osxsave = (ecx & (1u << 27)) != 0;
    const bool has_avx = (ecx & (1u << 28)) != 0;
    const bool has_fma = (ecx & (1u << 12)) != 0;
    if (!has_osxsave || !has_avx || !has_fma) return false;
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
#endif
#else
    return false;
#endif
}

const bool kHasAvx2Fma = detect_avx2_fma();

struct AlignedFloatBuf {
    float* ptr = nullptr;
    size_t cap = 0;

    AlignedFloatBuf() = default;
    ~AlignedFloatBuf() { reset(); }
    AlignedFloatBuf(const AlignedFloatBuf&) = delete;
    AlignedFloatBuf& operator=(const AlignedFloatBuf&) = delete;

    void reset() {
        if (ptr) {
#if defined(_MSC_VER)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0;
        }
    }

    bool ensure(size_t count) {
        if (count <= cap) return true;
        reset();
        const size_t bytes = ((count * sizeof(float) + 31u) / 32u) * 32u;
#if defined(_MSC_VER)
        ptr = static_cast<float*>(_aligned_malloc(bytes, 32));
#else
        void* p = nullptr;
        if (posix_memalign(&p, 32, bytes) == 0) {
            ptr = static_cast<float*>(p);
        }
#endif
        if (!ptr) return false;
        cap = bytes / sizeof(float);
        return true;
    }
};

thread_local AlignedFloatBuf tls_scratch;

inline float read_pt(const char* pts_bytes, Py_ssize_t s0, Py_ssize_t s1,
                     Py_ssize_t idx, int dim) {
    float v;
    std::memcpy(&v, pts_bytes + idx * s0 + dim * s1, sizeof(float));
    return v;
}

// ---------------------------------------------------------------------------
// Scalar / auto-vectorizable path (works on all CPUs, no AVX2 required)
// ---------------------------------------------------------------------------

void eval_basis_scalar(const double* coords, int n, int b, float* out, int stride) {
    if (n <= 0 || b <= 0) return;
    for (int p = 0; p < b; ++p) {
        const double x = coords[p];
        const double two_x = 2.0 * x;
        double t0 = 1.0;
        out[0 * stride + p] = 1.0f;
        if (n == 1) continue;
        double t1 = x;
        out[1 * stride + p] = static_cast<float>(t1);
        for (int k = 2; k < n; ++k) {
            const double t2 = two_x * t1 - t0;
            out[k * stride + p] = static_cast<float>(t2);
            t0 = t1;
            t1 = t2;
        }
    }
}

void eval_dense_scalar_range(
    const float* NG_RESTRICT coeff,
    int nx, int ny, int nz,
    const char* pts_bytes, Py_ssize_t s0, Py_ssize_t s1,
    float* NG_RESTRICT out,
    Py_ssize_t start, Py_ssize_t end) {

    constexpr int B = 32;
    double cx[B], cy[B], cz[B];
    const size_t needed = static_cast<size_t>(nx + ny + nz) * B;
    if (!tls_scratch.ensure(needed)) return;
    float* NG_RESTRICT tx = tls_scratch.ptr;
    float* NG_RESTRICT ty = tx + static_cast<size_t>(nx) * B;
    float* NG_RESTRICT tz = ty + static_cast<size_t>(ny) * B;
    alignas(32) float acc_i[B];
    alignas(32) float acc_out[B];
    alignas(32) float acc_ij[B];

    for (Py_ssize_t p0 = start; p0 < end; p0 += B) {
        const int b = static_cast<int>(std::min<Py_ssize_t>(B, end - p0));
        for (int p = 0; p < b; ++p) {
            cx[p] = static_cast<double>(read_pt(pts_bytes, s0, s1, p0 + p, 0));
            cy[p] = static_cast<double>(read_pt(pts_bytes, s0, s1, p0 + p, 1));
            cz[p] = static_cast<double>(read_pt(pts_bytes, s0, s1, p0 + p, 2));
        }
        for (int p = b; p < B; ++p) {
            cx[p] = 0.0; cy[p] = 0.0; cz[p] = 0.0;
        }
        eval_basis_scalar(cx, nx, B, tx, B);
        eval_basis_scalar(cy, ny, B, ty, B);
        eval_basis_scalar(cz, nz, B, tz, B);

        for (int p = 0; p < B; ++p) acc_out[p] = 0.0f;

        for (int i = 0; i < nx; ++i) {
            for (int p = 0; p < B; ++p) acc_i[p] = 0.0f;
            const float* c_i = coeff + static_cast<size_t>(i) * ny * nz;
            for (int j = 0; j < ny; ++j) {
                const float* c_ij = c_i + static_cast<size_t>(j) * nz;
                const float c0 = c_ij[0];
                const float* tz0 = tz;
                for (int p = 0; p < B; ++p) acc_ij[p] = c0 * tz0[p];
                for (int k = 1; k < nz; ++k) {
                    const float ck = c_ij[k];
                    const float* tzk = tz + static_cast<size_t>(k) * B;
                    for (int p = 0; p < B; ++p) {
                        acc_ij[p] += ck * tzk[p];
                    }
                }
                const float* tyj = ty + static_cast<size_t>(j) * B;
                for (int p = 0; p < B; ++p) {
                    acc_i[p] += acc_ij[p] * tyj[p];
                }
            }
            const float* txi = tx + static_cast<size_t>(i) * B;
            for (int p = 0; p < B; ++p) {
                acc_out[p] += acc_i[p] * txi[p];
            }
        }
        for (int p = 0; p < b; ++p) {
            out[p0 + p] = acc_out[p];
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 + FMA path (runtime dispatched only when kHasAvx2Fma is true)
// ---------------------------------------------------------------------------

#if NG_X86

NG_TARGET_AVX2
void eval_basis_avx2_tile(const float* NG_RESTRICT coords, int n, int b_tile,
                          float* NG_RESTRICT out) {
    if (n <= 0 || b_tile <= 0) return;
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256 one_f = _mm256_set1_ps(1.0f);

    for (int p = 0; p < b_tile; p += 8) {
        const __m128 x_lo_f = _mm_load_ps(coords + p);
        const __m128 x_hi_f = _mm_load_ps(coords + p + 4);
        const __m256d x0 = _mm256_cvtps_pd(x_lo_f);
        const __m256d x1 = _mm256_cvtps_pd(x_hi_f);
        const __m256d two_x0 = _mm256_mul_pd(two, x0);
        const __m256d two_x1 = _mm256_mul_pd(two, x1);

        _mm256_store_ps(out + p, one_f);
        if (n == 1) continue;
        _mm256_store_ps(out + b_tile + p, _mm256_load_ps(coords + p));

        __m256d t0_0 = one, t0_1 = one;
        __m256d t1_0 = x0,  t1_1 = x1;
        for (int k = 2; k < n; ++k) {
            const __m256d t2_0 = _mm256_fmsub_pd(two_x0, t1_0, t0_0);
            const __m256d t2_1 = _mm256_fmsub_pd(two_x1, t1_1, t0_1);
            const __m128 lo = _mm256_cvtpd_ps(t2_0);
            const __m128 hi = _mm256_cvtpd_ps(t2_1);
            _mm256_store_ps(out + static_cast<size_t>(k) * b_tile + p,
                            _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1));
            t0_0 = t1_0; t0_1 = t1_1;
            t1_0 = t2_0; t1_1 = t2_1;
        }
    }
}

NG_TARGET_AVX2
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

NG_TARGET_AVX2
void eval_dense_avx2_small_n(
    const float* NG_RESTRICT coeff,
    int nx, int ny, int nz,
    const char* pts_bytes, Py_ssize_t s0, Py_ssize_t s1,
    float* NG_RESTRICT out,
    Py_ssize_t start, Py_ssize_t end) {

    const int nz_pad = (nz + 7) & ~7;
    if (!tls_scratch.ensure(static_cast<size_t>(nz_pad) + nx + ny)) {
        eval_dense_scalar_range(coeff, nx, ny, nz, pts_bytes, s0, s1, out, start, end);
        return;
    }
    float* tz = tls_scratch.ptr;
    float* tx = tz + nz_pad;
    float* ty = tx + nx;

    auto fill_1d = [](double x, int n, float* dst) {
        if (n <= 0) return;
        dst[0] = 1.0f;
        if (n == 1) return;
        dst[1] = static_cast<float>(x);
        double t0 = 1.0, t1 = x;
        const double two_x = 2.0 * x;
        for (int k = 2; k < n; ++k) {
            const double t2 = two_x * t1 - t0;
            dst[k] = static_cast<float>(t2);
            t0 = t1;
            t1 = t2;
        }
    };

    const int nz_vec = nz & ~7;
    for (Py_ssize_t p = start; p < end; ++p) {
        fill_1d(static_cast<double>(read_pt(pts_bytes, s0, s1, p, 0)), nx, tx);
        fill_1d(static_cast<double>(read_pt(pts_bytes, s0, s1, p, 1)), ny, ty);
        fill_1d(static_cast<double>(read_pt(pts_bytes, s0, s1, p, 2)), nz, tz);
        for (int k = nz; k < nz_pad; ++k) tz[k] = 0.0f;

        float acc_out = 0.0f;
        for (int i = 0; i < nx; ++i) {
            const float* c_i = coeff + static_cast<size_t>(i) * ny * nz;
            float acc_i = 0.0f;
            int j = 0;
            for (; j + 3 < ny; j += 4) {
                const float* c0 = c_i + static_cast<size_t>(j + 0) * nz;
                const float* c1 = c_i + static_cast<size_t>(j + 1) * nz;
                const float* c2 = c_i + static_cast<size_t>(j + 2) * nz;
                const float* c3 = c_i + static_cast<size_t>(j + 3) * nz;
                __m256 s0v = _mm256_setzero_ps();
                __m256 s1v = _mm256_setzero_ps();
                __m256 s2v = _mm256_setzero_ps();
                __m256 s3v = _mm256_setzero_ps();
                for (int k = 0; k < nz_vec; k += 8) {
                    __m256 tk = _mm256_load_ps(tz + k);
                    s0v = _mm256_fmadd_ps(_mm256_loadu_ps(c0 + k), tk, s0v);
                    s1v = _mm256_fmadd_ps(_mm256_loadu_ps(c1 + k), tk, s1v);
                    s2v = _mm256_fmadd_ps(_mm256_loadu_ps(c2 + k), tk, s2v);
                    s3v = _mm256_fmadd_ps(_mm256_loadu_ps(c3 + k), tk, s3v);
                }
                float r0 = hsum256_ps(s0v);
                float r1 = hsum256_ps(s1v);
                float r2 = hsum256_ps(s2v);
                float r3 = hsum256_ps(s3v);
                for (int k = nz_vec; k < nz; ++k) {
                    const float tk = tz[k];
                    r0 += c0[k] * tk;
                    r1 += c1[k] * tk;
                    r2 += c2[k] * tk;
                    r3 += c3[k] * tk;
                }
                acc_i += r0 * ty[j + 0] + r1 * ty[j + 1] + r2 * ty[j + 2] + r3 * ty[j + 3];
            }
            for (; j < ny; ++j) {
                const float* c0 = c_i + static_cast<size_t>(j) * nz;
                __m256 s0v = _mm256_setzero_ps();
                for (int k = 0; k < nz_vec; k += 8) {
                    s0v = _mm256_fmadd_ps(_mm256_loadu_ps(c0 + k), _mm256_load_ps(tz + k), s0v);
                }
                float r0 = hsum256_ps(s0v);
                for (int k = nz_vec; k < nz; ++k) {
                    r0 += c0[k] * tz[k];
                }
                acc_i += r0 * ty[j];
            }
            acc_out += acc_i * tx[i];
        }
        out[p] = acc_out;
    }
}

// 5 rows x 16 points (2 YMMs) -> 10 accumulators + 2 Tz + 1 broadcast = 13 YMMs (zero spills!).
// 7 loads per 10 FMAs = 0.70 loads/FMA (FMA-port bound).
// Also 25 = 5*5 so zero remainder rows at n=25!
NG_TARGET_AVX2
inline void contract_5rows_16pts(
    const float* NG_RESTRICT c0,
    const float* NG_RESTRICT c1,
    const float* NG_RESTRICT c2,
    const float* NG_RESTRICT c3,
    const float* NG_RESTRICT c4,
    int nz,
    const float* NG_RESTRICT tz,  // contiguous stride 16
    const float* NG_RESTRICT ty,  // contiguous stride 16, starting at j
    __m256& acc0, __m256& acc1) {

    __m256 t0 = _mm256_load_ps(tz + 0);
    __m256 t1 = _mm256_load_ps(tz + 8);
    __m256 b;
    b = _mm256_broadcast_ss(c0); __m256 a00 = _mm256_mul_ps(b, t0), a01 = _mm256_mul_ps(b, t1);
    b = _mm256_broadcast_ss(c1); __m256 a10 = _mm256_mul_ps(b, t0), a11 = _mm256_mul_ps(b, t1);
    b = _mm256_broadcast_ss(c2); __m256 a20 = _mm256_mul_ps(b, t0), a21 = _mm256_mul_ps(b, t1);
    b = _mm256_broadcast_ss(c3); __m256 a30 = _mm256_mul_ps(b, t0), a31 = _mm256_mul_ps(b, t1);
    b = _mm256_broadcast_ss(c4); __m256 a40 = _mm256_mul_ps(b, t0), a41 = _mm256_mul_ps(b, t1);

    for (int k = 1; k < nz; ++k) {
        const float* tzk = tz + static_cast<size_t>(k) * 16;
        t0 = _mm256_load_ps(tzk + 0);
        t1 = _mm256_load_ps(tzk + 8);
        b = _mm256_broadcast_ss(c0 + k); a00 = _mm256_fmadd_ps(b, t0, a00); a01 = _mm256_fmadd_ps(b, t1, a01);
        b = _mm256_broadcast_ss(c1 + k); a10 = _mm256_fmadd_ps(b, t0, a10); a11 = _mm256_fmadd_ps(b, t1, a11);
        b = _mm256_broadcast_ss(c2 + k); a20 = _mm256_fmadd_ps(b, t0, a20); a21 = _mm256_fmadd_ps(b, t1, a21);
        b = _mm256_broadcast_ss(c3 + k); a30 = _mm256_fmadd_ps(b, t0, a30); a31 = _mm256_fmadd_ps(b, t1, a31);
        b = _mm256_broadcast_ss(c4 + k); a40 = _mm256_fmadd_ps(b, t0, a40); a41 = _mm256_fmadd_ps(b, t1, a41);
    }

    acc0 = _mm256_fmadd_ps(a00, _mm256_load_ps(ty + 0 * 16 + 0), acc0);
    acc1 = _mm256_fmadd_ps(a01, _mm256_load_ps(ty + 0 * 16 + 8), acc1);
    acc0 = _mm256_fmadd_ps(a10, _mm256_load_ps(ty + 1 * 16 + 0), acc0);
    acc1 = _mm256_fmadd_ps(a11, _mm256_load_ps(ty + 1 * 16 + 8), acc1);
    acc0 = _mm256_fmadd_ps(a20, _mm256_load_ps(ty + 2 * 16 + 0), acc0);
    acc1 = _mm256_fmadd_ps(a21, _mm256_load_ps(ty + 2 * 16 + 8), acc1);
    acc0 = _mm256_fmadd_ps(a30, _mm256_load_ps(ty + 3 * 16 + 0), acc0);
    acc1 = _mm256_fmadd_ps(a31, _mm256_load_ps(ty + 3 * 16 + 8), acc1);
    acc0 = _mm256_fmadd_ps(a40, _mm256_load_ps(ty + 4 * 16 + 0), acc0);
    acc1 = _mm256_fmadd_ps(a41, _mm256_load_ps(ty + 4 * 16 + 8), acc1);
}

// 4 rows x 24 points (3 YMMs) -> 12 accumulators + 3 Tz + 1 broadcast = 16 YMMs.
// Wait: let's test 4 rows x 24 pts AND 5 rows x 16 pts AND 3 rows x 32 pts!
NG_TARGET_AVX2
inline void contract_4rows_24pts(
    const float* NG_RESTRICT c0,
    const float* NG_RESTRICT c1,
    const float* NG_RESTRICT c2,
    const float* NG_RESTRICT c3,
    int nz,
    const float* NG_RESTRICT tz,  // stride 24
    const float* NG_RESTRICT ty,  // stride 24, starting at j
    float* NG_RESTRICT acc_i) {

    __m256 t0 = _mm256_load_ps(tz + 0);
    __m256 t1 = _mm256_load_ps(tz + 8);
    __m256 t2 = _mm256_load_ps(tz + 16);
    __m256 b;
    b = _mm256_broadcast_ss(c0);
    __m256 a00 = _mm256_mul_ps(b, t0), a01 = _mm256_mul_ps(b, t1), a02 = _mm256_mul_ps(b, t2);
    b = _mm256_broadcast_ss(c1);
    __m256 a10 = _mm256_mul_ps(b, t0), a11 = _mm256_mul_ps(b, t1), a12 = _mm256_mul_ps(b, t2);
    b = _mm256_broadcast_ss(c2);
    __m256 a20 = _mm256_mul_ps(b, t0), a21 = _mm256_mul_ps(b, t1), a22 = _mm256_mul_ps(b, t2);
    b = _mm256_broadcast_ss(c3);
    __m256 a30 = _mm256_mul_ps(b, t0), a31 = _mm256_mul_ps(b, t1), a32 = _mm256_mul_ps(b, t2);

    for (int k = 1; k < nz; ++k) {
        const float* tzk = tz + static_cast<size_t>(k) * 24;
        t0 = _mm256_load_ps(tzk + 0);
        t1 = _mm256_load_ps(tzk + 8);
        t2 = _mm256_load_ps(tzk + 16);
        b = _mm256_broadcast_ss(c0 + k);
        a00 = _mm256_fmadd_ps(b, t0, a00); a01 = _mm256_fmadd_ps(b, t1, a01); a02 = _mm256_fmadd_ps(b, t2, a02);
        b = _mm256_broadcast_ss(c1 + k);
        a10 = _mm256_fmadd_ps(b, t0, a10); a11 = _mm256_fmadd_ps(b, t1, a11); a12 = _mm256_fmadd_ps(b, t2, a12);
        b = _mm256_broadcast_ss(c2 + k);
        a20 = _mm256_fmadd_ps(b, t0, a20); a21 = _mm256_fmadd_ps(b, t1, a21); a22 = _mm256_fmadd_ps(b, t2, a22);
        b = _mm256_broadcast_ss(c3 + k);
        a30 = _mm256_fmadd_ps(b, t0, a30); a31 = _mm256_fmadd_ps(b, t1, a31); a32 = _mm256_fmadd_ps(b, t2, a32);
    }

    __m256 s0 = _mm256_load_ps(acc_i + 0);
    __m256 s1 = _mm256_load_ps(acc_i + 8);
    __m256 s2 = _mm256_load_ps(acc_i + 16);
    s0 = _mm256_fmadd_ps(a00, _mm256_load_ps(ty + 0 * 24 + 0), s0);
    s1 = _mm256_fmadd_ps(a01, _mm256_load_ps(ty + 0 * 24 + 8), s1);
    s2 = _mm256_fmadd_ps(a02, _mm256_load_ps(ty + 0 * 24 + 16), s2);
    s0 = _mm256_fmadd_ps(a10, _mm256_load_ps(ty + 1 * 24 + 0), s0);
    s1 = _mm256_fmadd_ps(a11, _mm256_load_ps(ty + 1 * 24 + 8), s1);
    s2 = _mm256_fmadd_ps(a12, _mm256_load_ps(ty + 1 * 24 + 16), s2);
    s0 = _mm256_fmadd_ps(a20, _mm256_load_ps(ty + 2 * 24 + 0), s0);
    s1 = _mm256_fmadd_ps(a21, _mm256_load_ps(ty + 2 * 24 + 8), s1);
    s2 = _mm256_fmadd_ps(a22, _mm256_load_ps(ty + 2 * 24 + 16), s2);
    s0 = _mm256_fmadd_ps(a30, _mm256_load_ps(ty + 3 * 24 + 0), s0);
    s1 = _mm256_fmadd_ps(a31, _mm256_load_ps(ty + 3 * 24 + 8), s1);
    s2 = _mm256_fmadd_ps(a32, _mm256_load_ps(ty + 3 * 24 + 16), s2);
    _mm256_store_ps(acc_i + 0, s0);
    _mm256_store_ps(acc_i + 8, s1);
    _mm256_store_ps(acc_i + 16, s2);
}

// Variant A: Tile-packed 16-pt blocks with 5-row microkernel (13 YMMs, zero spills, contiguous Tz!)
NG_TARGET_AVX2
void eval_dense_avx2_5x16(
    const float* NG_RESTRICT coeff,
    int nx, int ny, int nz,
    const char* pts_bytes, Py_ssize_t s0, Py_ssize_t s1,
    float* NG_RESTRICT out,
    Py_ssize_t start, Py_ssize_t end) {

    const Py_ssize_t total = end - start;
    if (total <= 0) return;
    if (total <= 3) {
        eval_dense_avx2_small_n(coeff, nx, ny, nz, pts_bytes, s0, s1, out, start, end);
        return;
    }

    // Group K_TILES of 16-pt tiles together so C rows are reused in L1 while all Tz tiles fit in L1.
    // 1 tile of Tz is nz * 16 * 4 bytes (1.6 KiB at n=25, 6.5 KiB at n=101).
    int k_tiles = 8;  // 128 pts -> 12.8 KiB Tz at n=25
    while (k_tiles > 1 && static_cast<size_t>(k_tiles) * nz * 64u > 16384u) {
        k_tiles >>= 1;
    }
    const int b_chunk = k_tiles * 16;

    const size_t tile_tx = static_cast<size_t>(nx) * 16;
    const size_t tile_ty = static_cast<size_t>(ny) * 16;
    const size_t tile_tz = static_cast<size_t>(nz) * 16;
    const size_t scratch_needed =
        static_cast<size_t>(b_chunk) * 5 +
        static_cast<size_t>(k_tiles) * (tile_tx + tile_ty + tile_tz);
    if (!tls_scratch.ensure(scratch_needed)) {
        eval_dense_scalar_range(coeff, nx, ny, nz, pts_bytes, s0, s1, out, start, end);
        return;
    }

    float* cx = tls_scratch.ptr;
    float* cy = cx + b_chunk;
    float* cz = cy + b_chunk;
    float* acc_i = cz + b_chunk;
    float* acc_out = acc_i + b_chunk;
    float* tx_all = acc_out + b_chunk;
    float* ty_all = tx_all + static_cast<size_t>(k_tiles) * tile_tx;
    float* tz_all = ty_all + static_cast<size_t>(k_tiles) * tile_ty;

    const bool fast_contig = (s1 == static_cast<Py_ssize_t>(sizeof(float))) &&
                             (s0 == static_cast<Py_ssize_t>(3 * sizeof(float)));

    for (Py_ssize_t p0 = start; p0 < end; p0 += b_chunk) {
        const int b = static_cast<int>(std::min<Py_ssize_t>(b_chunk, end - p0));
        const int n_tiles = (b + 15) / 16;
        const int b_pad = n_tiles * 16;

        if (fast_contig) {
            const float* pf = reinterpret_cast<const float*>(pts_bytes + p0 * s0);
            for (int p = 0; p < b; ++p) {
                cx[p] = pf[3 * p + 0];
                cy[p] = pf[3 * p + 1];
                cz[p] = pf[3 * p + 2];
            }
        } else {
            for (int p = 0; p < b; ++p) {
                cx[p] = read_pt(pts_bytes, s0, s1, p0 + p, 0);
                cy[p] = read_pt(pts_bytes, s0, s1, p0 + p, 1);
                cz[p] = read_pt(pts_bytes, s0, s1, p0 + p, 2);
            }
        }
        for (int p = b; p < b_pad; ++p) {
            cx[p] = 0.0f; cy[p] = 0.0f; cz[p] = 0.0f;
        }

        // Compute bases packed per 16-point tile (completely contiguous, zero power-of-2 stride!).
        for (int t = 0; t < n_tiles; ++t) {
            eval_basis_avx2_tile(cx + t * 16, nx, 16, tx_all + static_cast<size_t>(t) * tile_tx);
            eval_basis_avx2_tile(cy + t * 16, ny, 16, ty_all + static_cast<size_t>(t) * tile_ty);
            eval_basis_avx2_tile(cz + t * 16, nz, 16, tz_all + static_cast<size_t>(t) * tile_tz);
        }

        std::memset(acc_out, 0, static_cast<size_t>(b_pad) * sizeof(float));

        for (int i = 0; i < nx; ++i) {
            std::memset(acc_i, 0, static_cast<size_t>(b_pad) * sizeof(float));
            const float* c_i = coeff + static_cast<size_t>(i) * ny * nz;

            int j = 0;
            for (; j + 4 < ny; j += 5) {
                const float* c0 = c_i + static_cast<size_t>(j + 0) * nz;
                const float* c1 = c_i + static_cast<size_t>(j + 1) * nz;
                const float* c2 = c_i + static_cast<size_t>(j + 2) * nz;
                const float* c3 = c_i + static_cast<size_t>(j + 3) * nz;
                const float* c4 = c_i + static_cast<size_t>(j + 4) * nz;
                for (int t = 0; t < n_tiles; ++t) {
                    __m256 s0v = _mm256_load_ps(acc_i + t * 16 + 0);
                    __m256 s1v = _mm256_load_ps(acc_i + t * 16 + 8);
                    contract_5rows_16pts(
                        c0, c1, c2, c3, c4, nz,
                        tz_all + static_cast<size_t>(t) * tile_tz,
                        ty_all + static_cast<size_t>(t) * tile_ty + static_cast<size_t>(j) * 16,
                        s0v, s1v);
                    _mm256_store_ps(acc_i + t * 16 + 0, s0v);
                    _mm256_store_ps(acc_i + t * 16 + 8, s1v);
                }
            }
            for (; j < ny; ++j) {
                const float* c0 = c_i + static_cast<size_t>(j) * nz;
                for (int t = 0; t < n_tiles; ++t) {
                    const float* tz = tz_all + static_cast<size_t>(t) * tile_tz;
                    const float* ty = ty_all + static_cast<size_t>(t) * tile_ty + static_cast<size_t>(j) * 16;
                    __m256 b0 = _mm256_broadcast_ss(c0);
                    __m256 a0 = _mm256_mul_ps(b0, _mm256_load_ps(tz + 0));
                    __m256 a1 = _mm256_mul_ps(b0, _mm256_load_ps(tz + 8));
                    for (int k = 1; k < nz; ++k) {
                        const float* tzk = tz + static_cast<size_t>(k) * 16;
                        b0 = _mm256_broadcast_ss(c0 + k);
                        a0 = _mm256_fmadd_ps(b0, _mm256_load_ps(tzk + 0), a0);
                        a1 = _mm256_fmadd_ps(b0, _mm256_load_ps(tzk + 8), a1);
                    }
                    __m256 s0v = _mm256_fmadd_ps(a0, _mm256_load_ps(ty + 0), _mm256_load_ps(acc_i + t * 16 + 0));
                    __m256 s1v = _mm256_fmadd_ps(a1, _mm256_load_ps(ty + 8), _mm256_load_ps(acc_i + t * 16 + 8));
                    _mm256_store_ps(acc_i + t * 16 + 0, s0v);
                    _mm256_store_ps(acc_i + t * 16 + 8, s1v);
                }
            }

            for (int t = 0; t < n_tiles; ++t) {
                const float* txi = tx_all + static_cast<size_t>(t) * tile_tx + static_cast<size_t>(i) * 16;
                __m256 o0 = _mm256_fmadd_ps(_mm256_load_ps(acc_i + t * 16 + 0), _mm256_load_ps(txi + 0),
                                            _mm256_load_ps(acc_out + t * 16 + 0));
                __m256 o1 = _mm256_fmadd_ps(_mm256_load_ps(acc_i + t * 16 + 8), _mm256_load_ps(txi + 8),
                                            _mm256_load_ps(acc_out + t * 16 + 8));
                _mm256_store_ps(acc_out + t * 16 + 0, o0);
                _mm256_store_ps(acc_out + t * 16 + 8, o1);
            }
        }

        std::memcpy(out + p0, acc_out, static_cast<size_t>(b) * sizeof(float));
    }
}

// Variant B: Tile-packed 24-pt blocks with 4-row microkernel (7 loads / 12 FMAs = 0.583 loads/FMA).
// Uses tile-outer when C fits in L2 (nz*ny*nx*4 <= 192 KiB) so Tz/Ty/Tx live permanently in L1!
NG_TARGET_AVX2
void eval_dense_avx2_4x24(
    const float* NG_RESTRICT coeff,
    int nx, int ny, int nz,
    const char* pts_bytes, Py_ssize_t s0, Py_ssize_t s1,
    float* NG_RESTRICT out,
    Py_ssize_t start, Py_ssize_t end) {

    const Py_ssize_t total = end - start;
    if (total <= 0) return;
    if (total <= 3) {
        eval_dense_avx2_small_n(coeff, nx, ny, nz, pts_bytes, s0, s1, out, start, end);
        return;
    }

    int k_tiles = 6;  // 144 pts -> 14.4 KiB Tz at n=25
    while (k_tiles > 1 && static_cast<size_t>(k_tiles) * nz * 96u > 16384u) {
        k_tiles >>= 1;
    }
    const int b_chunk = k_tiles * 24;

    const size_t tile_tx = static_cast<size_t>(nx) * 24;
    const size_t tile_ty = static_cast<size_t>(ny) * 24;
    const size_t tile_tz = static_cast<size_t>(nz) * 24;
    const size_t scratch_needed =
        static_cast<size_t>(b_chunk) * 5 +
        static_cast<size_t>(k_tiles) * (tile_tx + tile_ty + tile_tz);
    if (!tls_scratch.ensure(scratch_needed)) {
        eval_dense_scalar_range(coeff, nx, ny, nz, pts_bytes, s0, s1, out, start, end);
        return;
    }

    float* cx = tls_scratch.ptr;
    float* cy = cx + b_chunk;
    float* cz = cy + b_chunk;
    float* acc_i = cz + b_chunk;
    float* acc_out = acc_i + b_chunk;
    float* tx_all = acc_out + b_chunk;
    float* ty_all = tx_all + static_cast<size_t>(k_tiles) * tile_tx;
    float* tz_all = ty_all + static_cast<size_t>(k_tiles) * tile_ty;

    const bool fast_contig = (s1 == static_cast<Py_ssize_t>(sizeof(float))) &&
                             (s0 == static_cast<Py_ssize_t>(3 * sizeof(float)));

    for (Py_ssize_t p0 = start; p0 < end; p0 += b_chunk) {
        const int b = static_cast<int>(std::min<Py_ssize_t>(b_chunk, end - p0));
        const int n_tiles = (b + 23) / 24;
        const int b_pad = n_tiles * 24;

        if (fast_contig) {
            const float* pf = reinterpret_cast<const float*>(pts_bytes + p0 * s0);
            for (int p = 0; p < b; ++p) {
                cx[p] = pf[3 * p + 0];
                cy[p] = pf[3 * p + 1];
                cz[p] = pf[3 * p + 2];
            }
        } else {
            for (int p = 0; p < b; ++p) {
                cx[p] = read_pt(pts_bytes, s0, s1, p0 + p, 0);
                cy[p] = read_pt(pts_bytes, s0, s1, p0 + p, 1);
                cz[p] = read_pt(pts_bytes, s0, s1, p0 + p, 2);
            }
        }
        for (int p = b; p < b_pad; ++p) {
            cx[p] = 0.0f; cy[p] = 0.0f; cz[p] = 0.0f;
        }

        for (int t = 0; t < n_tiles; ++t) {
            eval_basis_avx2_tile(cx + t * 24, nx, 24, tx_all + static_cast<size_t>(t) * tile_tx);
            eval_basis_avx2_tile(cy + t * 24, ny, 24, ty_all + static_cast<size_t>(t) * tile_ty);
            eval_basis_avx2_tile(cz + t * 24, nz, 24, tz_all + static_cast<size_t>(t) * tile_tz);
        }

        std::memset(acc_out, 0, static_cast<size_t>(b_pad) * sizeof(float));

        for (int i = 0; i < nx; ++i) {
            std::memset(acc_i, 0, static_cast<size_t>(b_pad) * sizeof(float));
            const float* c_i = coeff + static_cast<size_t>(i) * ny * nz;

            int j = 0;
            for (; j + 3 < ny; j += 4) {
                const float* c0 = c_i + static_cast<size_t>(j + 0) * nz;
                const float* c1 = c_i + static_cast<size_t>(j + 1) * nz;
                const float* c2 = c_i + static_cast<size_t>(j + 2) * nz;
                const float* c3 = c_i + static_cast<size_t>(j + 3) * nz;
                for (int t = 0; t < n_tiles; ++t) {
                    contract_4rows_24pts(
                        c0, c1, c2, c3, nz,
                        tz_all + static_cast<size_t>(t) * tile_tz,
                        ty_all + static_cast<size_t>(t) * tile_ty + static_cast<size_t>(j) * 24,
                        acc_i + t * 24);
                }
            }
            for (; j < ny; ++j) {
                const float* c0 = c_i + static_cast<size_t>(j) * nz;
                for (int t = 0; t < n_tiles; ++t) {
                    const float* tz = tz_all + static_cast<size_t>(t) * tile_tz;
                    const float* ty = ty_all + static_cast<size_t>(t) * tile_ty + static_cast<size_t>(j) * 24;
                    __m256 b0 = _mm256_broadcast_ss(c0);
                    __m256 a0 = _mm256_mul_ps(b0, _mm256_load_ps(tz + 0));
                    __m256 a1 = _mm256_mul_ps(b0, _mm256_load_ps(tz + 8));
                    __m256 a2 = _mm256_mul_ps(b0, _mm256_load_ps(tz + 16));
                    for (int k = 1; k < nz; ++k) {
                        const float* tzk = tz + static_cast<size_t>(k) * 24;
                        b0 = _mm256_broadcast_ss(c0 + k);
                        a0 = _mm256_fmadd_ps(b0, _mm256_load_ps(tzk + 0), a0);
                        a1 = _mm256_fmadd_ps(b0, _mm256_load_ps(tzk + 8), a1);
                        a2 = _mm256_fmadd_ps(b0, _mm256_load_ps(tzk + 16), a2);
                    }
                    _mm256_store_ps(acc_i + t * 24 + 0,  _mm256_fmadd_ps(a0, _mm256_load_ps(ty + 0),  _mm256_load_ps(acc_i + t * 24 + 0)));
                    _mm256_store_ps(acc_i + t * 24 + 8,  _mm256_fmadd_ps(a1, _mm256_load_ps(ty + 8),  _mm256_load_ps(acc_i + t * 24 + 8)));
                    _mm256_store_ps(acc_i + t * 24 + 16, _mm256_fmadd_ps(a2, _mm256_load_ps(ty + 16), _mm256_load_ps(acc_i + t * 24 + 16)));
                }
            }

            for (int t = 0; t < n_tiles; ++t) {
                const float* txi = tx_all + static_cast<size_t>(t) * tile_tx + static_cast<size_t>(i) * 24;
                _mm256_store_ps(acc_out + t * 24 + 0,  _mm256_fmadd_ps(_mm256_load_ps(acc_i + t * 24 + 0),  _mm256_load_ps(txi + 0),  _mm256_load_ps(acc_out + t * 24 + 0)));
                _mm256_store_ps(acc_out + t * 24 + 8,  _mm256_fmadd_ps(_mm256_load_ps(acc_i + t * 24 + 8),  _mm256_load_ps(txi + 8),  _mm256_load_ps(acc_out + t * 24 + 8)));
                _mm256_store_ps(acc_out + t * 24 + 16, _mm256_fmadd_ps(_mm256_load_ps(acc_i + t * 24 + 16), _mm256_load_ps(txi + 16), _mm256_load_ps(acc_out + t * 24 + 16)));
            }
        }

        std::memcpy(out + p0, acc_out, static_cast<size_t>(b) * sizeof(float));
    }
}

// Variant C: Tile-outer 16-pt blocks (single 16-pt tile at a time, acc_i & acc_out stay in registers!)
NG_TARGET_AVX2
void eval_dense_avx2_5x16_tileouter(
    const float* NG_RESTRICT coeff,
    int nx, int ny, int nz,
    const char* pts_bytes, Py_ssize_t s0, Py_ssize_t s1,
    float* NG_RESTRICT out,
    Py_ssize_t start, Py_ssize_t end) {

    const Py_ssize_t total = end - start;
    if (total <= 0) return;
    if (total <= 3) {
        eval_dense_avx2_small_n(coeff, nx, ny, nz, pts_bytes, s0, s1, out, start, end);
        return;
    }

    const size_t scratch_needed = 48 + static_cast<size_t>(nx + ny + nz) * 16;
    if (!tls_scratch.ensure(scratch_needed)) {
        eval_dense_scalar_range(coeff, nx, ny, nz, pts_bytes, s0, s1, out, start, end);
        return;
    }

    float* cx = tls_scratch.ptr;
    float* cy = cx + 16;
    float* cz = cy + 16;
    float* tx = cz + 16;
    float* ty = tx + static_cast<size_t>(nx) * 16;
    float* tz = ty + static_cast<size_t>(ny) * 16;

    const bool fast_contig = (s1 == static_cast<Py_ssize_t>(sizeof(float))) &&
                             (s0 == static_cast<Py_ssize_t>(3 * sizeof(float)));

    alignas(32) float out_tmp[16];

    for (Py_ssize_t p0 = start; p0 < end; p0 += 16) {
        const int b = static_cast<int>(std::min<Py_ssize_t>(16, end - p0));
        if (fast_contig) {
            const float* pf = reinterpret_cast<const float*>(pts_bytes + p0 * s0);
            for (int p = 0; p < b; ++p) {
                cx[p] = pf[3 * p + 0];
                cy[p] = pf[3 * p + 1];
                cz[p] = pf[3 * p + 2];
            }
        } else {
            for (int p = 0; p < b; ++p) {
                cx[p] = read_pt(pts_bytes, s0, s1, p0 + p, 0);
                cy[p] = read_pt(pts_bytes, s0, s1, p0 + p, 1);
                cz[p] = read_pt(pts_bytes, s0, s1, p0 + p, 2);
            }
        }
        for (int p = b; p < 16; ++p) {
            cx[p] = 0.0f; cy[p] = 0.0f; cz[p] = 0.0f;
        }

        eval_basis_avx2_tile(cx, nx, 16, tx);
        eval_basis_avx2_tile(cy, ny, 16, ty);
        eval_basis_avx2_tile(cz, nz, 16, tz);

        __m256 o0 = _mm256_setzero_ps();
        __m256 o1 = _mm256_setzero_ps();

        for (int i = 0; i < nx; ++i) {
            __m256 s0v = _mm256_setzero_ps();
            __m256 s1v = _mm256_setzero_ps();
            const float* c_i = coeff + static_cast<size_t>(i) * ny * nz;

            int j = 0;
            for (; j + 4 < ny; j += 5) {
                contract_5rows_16pts(
                    c_i + static_cast<size_t>(j + 0) * nz,
                    c_i + static_cast<size_t>(j + 1) * nz,
                    c_i + static_cast<size_t>(j + 2) * nz,
                    c_i + static_cast<size_t>(j + 3) * nz,
                    c_i + static_cast<size_t>(j + 4) * nz,
                    nz, tz, ty + static_cast<size_t>(j) * 16,
                    s0v, s1v);
            }
            for (; j < ny; ++j) {
                const float* c0 = c_i + static_cast<size_t>(j) * nz;
                __m256 b0 = _mm256_broadcast_ss(c0);
                __m256 a0 = _mm256_mul_ps(b0, _mm256_load_ps(tz + 0));
                __m256 a1 = _mm256_mul_ps(b0, _mm256_load_ps(tz + 8));
                for (int k = 1; k < nz; ++k) {
                    const float* tzk = tz + static_cast<size_t>(k) * 16;
                    b0 = _mm256_broadcast_ss(c0 + k);
                    a0 = _mm256_fmadd_ps(b0, _mm256_load_ps(tzk + 0), a0);
                    a1 = _mm256_fmadd_ps(b0, _mm256_load_ps(tzk + 8), a1);
                }
                const float* tyj = ty + static_cast<size_t>(j) * 16;
                s0v = _mm256_fmadd_ps(a0, _mm256_load_ps(tyj + 0), s0v);
                s1v = _mm256_fmadd_ps(a1, _mm256_load_ps(tyj + 8), s1v);
            }

            const float* txi = tx + static_cast<size_t>(i) * 16;
            o0 = _mm256_fmadd_ps(s0v, _mm256_load_ps(txi + 0), o0);
            o1 = _mm256_fmadd_ps(s1v, _mm256_load_ps(txi + 8), o1);
        }

        _mm256_store_ps(out_tmp + 0, o0);
        _mm256_store_ps(out_tmp + 8, o1);
        std::memcpy(out + p0, out_tmp, static_cast<size_t>(b) * sizeof(float));
    }
}

#endif  // NG_X86

void eval_dense_dispatch(
    const float* coeff, int nx, int ny, int nz,
    const char* pts_bytes, Py_ssize_t s0, Py_ssize_t s1,
    float* out, Py_ssize_t n_pts,
    int force_scalar, int num_threads, int variant) {

    if (n_pts <= 0) return;
    const bool use_avx2 = (!force_scalar) && kHasAvx2Fma;

    auto run_range = [=](Py_ssize_t a, Py_ssize_t b) {
#if NG_X86
        if (use_avx2) {
            if (variant == 1) {
                eval_dense_avx2_4x24(coeff, nx, ny, nz, pts_bytes, s0, s1, out, a, b);
            } else if (variant == 2) {
                eval_dense_avx2_5x16_tileouter(coeff, nx, ny, nz, pts_bytes, s0, s1, out, a, b);
            } else {
                eval_dense_avx2_5x16(coeff, nx, ny, nz, pts_bytes, s0, s1, out, a, b);
            }
            return;
        }
#endif
        eval_dense_scalar_range(coeff, nx, ny, nz, pts_bytes, s0, s1, out, a, b);
    };

    if (num_threads <= 1 || n_pts < 256) {
        run_range(0, n_pts);
        return;
    }

    const int n_workers = static_cast<int>(std::min<Py_ssize_t>(num_threads, (n_pts + 31) / 32));
    if (n_workers <= 1) {
        run_range(0, n_pts);
        return;
    }

    const Py_ssize_t chunk = ((n_pts + n_workers - 1) / n_workers + 31) & ~Py_ssize_t(31);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_workers - 1));
    Py_ssize_t cur = 0;
    for (int w = 0; w < n_workers - 1 && cur < n_pts; ++w) {
        Py_ssize_t nxt = std::min(cur + chunk, n_pts);
        workers.emplace_back(run_range, cur, nxt);
        cur = nxt;
    }
    if (cur < n_pts) {
        run_range(cur, n_pts);
    }
    for (auto& th : workers) {
        th.join();
    }
}

bool is_float32_format(const char* fmt) {
    return fmt != nullptr && (std::strcmp(fmt, "f") == 0 || std::strcmp(fmt, "<f") == 0 || std::strcmp(fmt, "=f") == 0);
}

PyObject* py_evaluate(PyObject* /*self*/, PyObject* args, PyObject* kwargs) {
    static const char* kwlist[] = {"coeff", "points", "out", "force_scalar", "num_threads", "variant", nullptr};
    PyObject* coeff_obj = nullptr;
    PyObject* points_obj = nullptr;
    PyObject* out_obj = nullptr;
    int force_scalar = 0;
    int num_threads = 1;
    int variant = 0;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|pii", const_cast<char**>(kwlist),
            &coeff_obj, &points_obj, &out_obj, &force_scalar, &num_threads, &variant)) {
        return nullptr;
    }
    if (num_threads < 1) {
        PyErr_SetString(PyExc_ValueError, "num_threads must be >= 1");
        return nullptr;
    }

    Py_buffer cbuf{}, pbuf{}, obuf{};
    if (PyObject_GetBuffer(coeff_obj, &cbuf, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        return nullptr;
    }
    if (PyObject_GetBuffer(points_obj, &pbuf, PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
        PyBuffer_Release(&cbuf);
        return nullptr;
    }
    if (PyObject_GetBuffer(out_obj, &obuf, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) != 0) {
        PyBuffer_Release(&pbuf);
        PyBuffer_Release(&cbuf);
        return nullptr;
    }

    auto release_all = [&]() {
        PyBuffer_Release(&obuf);
        PyBuffer_Release(&pbuf);
        PyBuffer_Release(&cbuf);
    };

    if (!is_float32_format(cbuf.format) || !is_float32_format(pbuf.format) || !is_float32_format(obuf.format)) {
        release_all();
        PyErr_SetString(PyExc_TypeError, "coeff, points, and out must be float32 buffers");
        return nullptr;
    }
    if (cbuf.ndim != 3 || cbuf.shape[0] < 1 || cbuf.shape[1] < 1 || cbuf.shape[2] < 1) {
        release_all();
        PyErr_SetString(PyExc_ValueError, "coeff must be a non-empty 3D C-contiguous float32 array");
        return nullptr;
    }
    if (pbuf.ndim != 2 || pbuf.shape[1] != 3) {
        release_all();
        PyErr_SetString(PyExc_ValueError, "points must have shape (N, 3)");
        return nullptr;
    }
    if (obuf.ndim != 1 || obuf.shape[0] != pbuf.shape[0]) {
        release_all();
        PyErr_SetString(PyExc_ValueError, "out must be a 1D C-contiguous float32 array of length N");
        return nullptr;
    }

    const int nx = static_cast<int>(cbuf.shape[0]);
    const int ny = static_cast<int>(cbuf.shape[1]);
    const int nz = static_cast<int>(cbuf.shape[2]);
    const Py_ssize_t n_pts = pbuf.shape[0];
    const float* coeff_ptr = static_cast<const float*>(cbuf.buf);
    const char* pts_bytes = static_cast<const char*>(pbuf.buf);
    const Py_ssize_t s0 = pbuf.strides[0];
    const Py_ssize_t s1 = pbuf.strides[1];
    float* out_ptr = static_cast<float*>(obuf.buf);

    Py_BEGIN_ALLOW_THREADS
    eval_dense_dispatch(coeff_ptr, nx, ny, nz, pts_bytes, s0, s1, out_ptr, n_pts, force_scalar, num_threads, variant);
    Py_END_ALLOW_THREADS

    release_all();
    Py_RETURN_NONE;
}

PyObject* py_info(PyObject* /*self*/, PyObject* /*args*/) {
    PyObject* dict = PyDict_New();
    if (!dict) return nullptr;
    PyDict_SetItemString(dict, "avx2_fma", PyBool_FromLong(kHasAvx2Fma ? 1 : 0));
    PyDict_SetItemString(dict, "x86", PyBool_FromLong(NG_X86));
    PyObject* comp = PyUnicode_FromString(compiler_info());
    PyDict_SetItemString(dict, "compiler", comp);
    Py_DECREF(comp);
    return dict;
}

PyMethodDef kMethods[] = {
    {"evaluate", reinterpret_cast<PyCFunction>(py_evaluate), METH_VARARGS | METH_KEYWORDS,
     "Evaluate 3D Chebyshev tensor on (N, 3) float32 points into (N,) float32 out buffer."},
    {"info", py_info, METH_NOARGS, "Return compiler and runtime SIMD capability information."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_chebyshev",
    "Optional C++ AVX2/FMA Chebyshev evaluator with scalar fallback.",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__chebyshev(void) {
    return PyModule_Create(&kModule);
}
