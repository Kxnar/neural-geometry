// Optional C++ kernels for adaptive piecewise Chebyshev fields: leaf lookup,
// evaluation and decoding (cpp/adaptive_field.hpp). Plain CPython C API and buffer protocol.
//
// Random points rarely share a leaf, so eight points are evaluated together by
// transposing the coefficient rows of their leaves. The AVX2 version is only
// reached after a CPUID check; elsewhere a scalar loop does the same work.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "adaptive_field.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define NG_X64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define NG_X64 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define NG_AVX2
#else
#define NG_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace {

constexpr int kMaxDegree = 12;
constexpr int kHead = 4;   // center and inverse half side in front of each row
constexpr int kTile = 64;  // points located before their rows are read

bool detect_avx2_fma() {
#if !NG_X64
    return false;
#elif defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const int need = (1 << 27) | (1 << 28) | (1 << 12);  // OSXSAVE, AVX, FMA
    if ((r[2] & need) != need || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

const bool kHasAvx2 = detect_avx2_fma();

struct Tree {
    const float* rows;     // nodes x stride: center, inverse half side, coefficients
    const int32_t* link;   // first child or -1
    const int32_t* top;    // node of each cell top_bits levels down
    Py_ssize_t nodes, stride;
    int degree, top_bits, depth;
};

// Same arithmetic as AdaptiveField.locate: doubles make the shift exact, so both
// sides agree on who owns a point on a face. NaN goes to the first cell.
inline int32_t grid(float x, double scale) {
    const double t = (static_cast<double>(x) + 1.0) * scale, last = 2 * scale - 1;
    return t > 0 ? static_cast<int32_t>(t < last ? t : last) : 0;
}

inline int32_t locate(const Tree& t, const float* p, double scale) {
    const int32_t x = grid(p[0], scale), y = grid(p[1], scale), z = grid(p[2], scale);
    int shift = t.depth - t.top_bits;
    int32_t node = t.top[((x >> shift) << (2 * t.top_bits)) | ((y >> shift) << t.top_bits) | (z >> shift)];
    while (shift-- > 0) {
        const int32_t child = t.link[node];
        if (child < 0) break;
        node = child + (((x >> shift) & 1) << 2 | ((y >> shift) & 1) << 1 | ((z >> shift) & 1));
    }
    return node;
}

inline void basis(float x, int degree, float* t) {
    t[0] = 1;
    t[1] = x;
    for (int k = 2; k <= degree; ++k) t[k] = 2 * x * t[k - 1] - t[k - 2];
}

// Coefficients are ordered by i, then j, then k with i + j + k <= degree. All sums
// run backwards, small terms first.
float evaluate_one(const float* row, const float* p, int degree, int terms) {
    float t[3][kMaxDegree + 1];
    for (int a = 0; a < 3; ++a) basis((p[a] - row[a]) * row[3], degree, t[a]);
    const float* c = row + kHead + terms;
    float value = 0;
    for (int i = degree; i >= 0; --i) {
        float plane = 0;
        for (int j = degree - i; j >= 0; --j) {
            float line = 0;
            for (int k = degree - i - j; k >= 0; --k) line += *--c * t[2][k];
            plane += line * t[1][j];
        }
        value += plane * t[0][i];
    }
    return value;
}

#if NG_X64
NG_AVX2 inline void transpose8(const float* const* row, Py_ssize_t at, __m256* out) {
    __m256 a[8], b[8];
    for (int q = 0; q < 4; ++q) {
        a[q] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(row[q] + at)),
                                    _mm_loadu_ps(row[q + 4] + at), 1);
        a[q + 4] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(row[q] + at + 4)),
                                        _mm_loadu_ps(row[q + 4] + at + 4), 1);
    }
    for (int h = 0; h < 8; h += 4) {
        b[0] = _mm256_unpacklo_ps(a[h], a[h + 1]);
        b[1] = _mm256_unpackhi_ps(a[h], a[h + 1]);
        b[2] = _mm256_unpacklo_ps(a[h + 2], a[h + 3]);
        b[3] = _mm256_unpackhi_ps(a[h + 2], a[h + 3]);
        out[h] = _mm256_shuffle_ps(b[0], b[2], 0x44);
        out[h + 1] = _mm256_shuffle_ps(b[0], b[2], 0xEE);
        out[h + 2] = _mm256_shuffle_ps(b[1], b[3], 0x44);
        out[h + 3] = _mm256_shuffle_ps(b[1], b[3], 0xEE);
    }
}

constexpr int kMaxTerms = (kMaxDegree + 1) * (kMaxDegree + 2) * (kMaxDegree + 3) / 6;

NG_AVX2 void evaluate_eight(const float* const* row, const float* p, int degree, int terms, float* out) {
    __m256 c[kHead + kMaxTerms + 8], t[3][kMaxDegree + 1];
    for (int at = 0; at < kHead + terms; at += 8) transpose8(row, at, c + at);
    for (int a = 0; a < 3; ++a) {
        const __m256 x = _mm256_setr_ps(p[a], p[a + 3], p[a + 6], p[a + 9], p[a + 12], p[a + 15],
                                        p[a + 18], p[a + 21]);
        const __m256 u = _mm256_mul_ps(_mm256_sub_ps(x, c[a]), c[3]), twice = _mm256_add_ps(u, u);
        t[a][0] = _mm256_set1_ps(1);
        t[a][1] = u;
        for (int k = 2; k <= degree; ++k) t[a][k] = _mm256_fmsub_ps(twice, t[a][k - 1], t[a][k - 2]);
    }
    const __m256* next = c + kHead + terms;
    __m256 value = _mm256_setzero_ps();
    for (int i = degree; i >= 0; --i) {
        __m256 plane = _mm256_setzero_ps();
        for (int j = degree - i; j >= 0; --j) {
            __m256 line = _mm256_setzero_ps();
            for (int k = degree - i - j; k > 0; --k) line = _mm256_fmadd_ps(*--next, t[2][k], line);
            line = _mm256_add_ps(line, *--next);
            plane = _mm256_fmadd_ps(line, t[1][j], plane);
        }
        value = _mm256_fmadd_ps(plane, t[0][i], value);
    }
    _mm256_storeu_ps(out, value);
}
#endif

void evaluate(const Tree& t, const float* p, float* out, Py_ssize_t count, bool simd) {
    const double scale = static_cast<double>(1 << t.depth) / 2;
    const int terms = (t.degree + 1) * (t.degree + 2) * (t.degree + 3) / 6;
    const float* row[kTile];
    for (Py_ssize_t start = 0; start < count; start += kTile) {
        const float* at_point = p + 3 * start;
        const int n = static_cast<int>(std::min<Py_ssize_t>(kTile, count - start));
        for (int i = 0; i < n; ++i) {
            row[i] = t.rows + locate(t, at_point + 3 * i, scale) * t.stride;
#if NG_X64
            for (Py_ssize_t at = 0; at < kHead + terms; at += 16)
                _mm_prefetch(reinterpret_cast<const char*>(row[i] + at), _MM_HINT_T0);
#endif
        }
        int i = 0;
#if NG_X64
        if (simd)
            for (; i + 8 <= n; i += 8) evaluate_eight(row + i, at_point + 3 * i, t.degree, terms, out + start + i);
#endif
        for (; i < n; ++i) out[start + i] = evaluate_one(row[i], at_point + 3 * i, t.degree, terms);
    }
    (void)simd;
}

struct View {
    Py_buffer buffer{};
    bool held = false;
    ~View() { if (held) PyBuffer_Release(&buffer); }
    View() = default;
    View(const View&) = delete;
    View& operator=(const View&) = delete;

    // size: bytes per item; kinds: accepted format characters.
    bool open(PyObject* object, const char* name, const char* kinds, Py_ssize_t size, int ndim,
              bool write = false) {
        const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (write ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(object, &buffer, flags) != 0) return false;
        held = true;
        const char* f = buffer.format ? buffer.format : "B";
        if (*f == '<' || *f == '=' || *f == '@') ++f;
        if (!*f || !std::strchr(kinds, *f) || f[1] || buffer.itemsize != size || buffer.ndim != ndim) {
            PyErr_Format(PyExc_TypeError, "%s has the wrong type or number of dimensions", name);
            return false;
        }
        return true;
    }
    Py_ssize_t dim(int axis) const { return buffer.shape[axis]; }
    template <class T> T* data() const { return static_cast<T*>(buffer.buf); }
};

PyObject* fail(const char* message) {
    PyErr_SetString(PyExc_ValueError, message);
    return nullptr;
}

// Reads every link once, so that evaluate can trust them.
PyObject* py_check(PyObject*, PyObject* args) {
    PyObject *a, *b;
    if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
    View link, top;
    if (!link.open(a, "link", "il", 4, 1) || !top.open(b, "top", "il", 4, 1)) return nullptr;
    const Py_ssize_t nodes = link.dim(0);
    const int32_t* v = link.data<const int32_t>();
    // Children come after their parent, so no walk can loop.
    for (Py_ssize_t i = 0; i < nodes; ++i)
        if (v[i] >= 0 && (v[i] <= i || v[i] > nodes - 8)) return fail("bad link");
    for (Py_ssize_t i = 0; i < top.dim(0); ++i)
        if (top.data<const int32_t>()[i] < 0 || top.data<const int32_t>()[i] >= nodes) return fail("bad table");
    Py_RETURN_NONE;
}

// evaluate(rows, link, top, degree, top_bits, depth, points, out, simd); link and
// top must have passed check.
PyObject* py_evaluate(PyObject*, PyObject* args) {
    PyObject *a, *b, *c, *p, *o;
    int simd;
    Tree t{};
    if (!PyArg_ParseTuple(args, "OOOiiiOOp", &a, &b, &c, &t.degree, &t.top_bits, &t.depth, &p, &o, &simd))
        return nullptr;
    View rows, link, top, points, out;
    if (!rows.open(a, "rows", "f", 4, 2) || !link.open(b, "link", "il", 4, 1) || !top.open(c, "top", "il", 4, 1) ||
        !points.open(p, "points", "f", 4, 2) || !out.open(o, "out", "f", 4, 1, true))
        return nullptr;
    if (t.degree < 1 || t.degree > kMaxDegree || t.top_bits < 0 || t.depth < t.top_bits || t.depth > 10)
        return fail("bad degree or depth");
    const Py_ssize_t used = kHead + (t.degree + 1) * (t.degree + 2) * (t.degree + 3) / 6;
    t.nodes = rows.dim(0);
    t.stride = rows.dim(1);
    if (t.nodes < 1 || t.stride % 8 || t.stride < used || link.dim(0) != t.nodes ||
        top.dim(0) != Py_ssize_t(1) << (3 * t.top_bits))
        return fail("inconsistent tree");
    if (points.dim(1) != 3 || out.dim(0) != points.dim(0)) return fail("need points (N, 3) and out (N,)");
    t.rows = rows.data<const float>();
    t.link = link.data<const int32_t>();
    t.top = top.data<const int32_t>();
    Py_BEGIN_ALLOW_THREADS
    evaluate(t, points.data<const float>(), out.data<float>(), points.dim(0), simd && kHasAvx2);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// symbols(state, words, at, context, slot, freq, start, out) -> new position in
// words, or -1 if they ran out. Symbol i is decoded by lane i % lanes.
PyObject* py_symbols(PyObject*, PyObject* args) {
    PyObject *s, *w, *c, *t, *f, *b, *o;
    Py_ssize_t at;
    if (!PyArg_ParseTuple(args, "OOnOOOOO", &s, &w, &at, &c, &t, &f, &b, &o)) return nullptr;
    View state, words, context, slot, freq, start, out;
    if (!state.open(s, "state", "QL", 8, 1, true) || !words.open(w, "words", "H", 2, 1) ||
        !context.open(c, "context", "qlL", 8, 1) || !slot.open(t, "slot", "B", 1, 2) ||
        !freq.open(f, "freq", "QL", 8, 2) || !start.open(b, "start", "QL", 8, 2) ||
        !out.open(o, "out", "ql", 8, 1, true))
        return nullptr;
    const Py_ssize_t lanes = state.dim(0), count = context.dim(0), rows = slot.dim(0), kinds = freq.dim(1);
    const uint64_t mass = static_cast<uint64_t>(slot.dim(1));
    int bits = 0;
    while (uint64_t(1) << bits < mass) ++bits;
    if (lanes < 1 || uint64_t(1) << bits != mass || bits > 16 || freq.dim(0) != rows || start.dim(0) != rows ||
        start.dim(1) != kinds || out.dim(0) != count || at < 0 || at > words.dim(0))
        return fail("inconsistent decoder tables");
    uint64_t* x = state.data<uint64_t>();
    Py_ssize_t bad = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0, lane = 0; i < count; ++i, lane = lane + 1 == lanes ? 0 : lane + 1) {
        const int64_t row = context.data<const int64_t>()[i];
        if (row < 0 || row >= rows) { bad = 1; break; }
        const uint64_t low = x[lane] & (mass - 1);
        const uint8_t symbol = slot.data<const uint8_t>()[row * static_cast<Py_ssize_t>(mass) + static_cast<Py_ssize_t>(low)];
        if (symbol >= kinds) { bad = 1; break; }
        const Py_ssize_t entry = row * kinds + symbol;
        uint64_t next = freq.data<const uint64_t>()[entry] * (x[lane] >> bits) + low - start.data<const uint64_t>()[entry];
        if (next < 65536) {
            if (at >= words.dim(0)) { bad = 2; break; }
            next = next << 16 | words.data<const uint16_t>()[at++];
        }
        x[lane] = next;
        out.data<int64_t>()[i] = symbol;
    }
    Py_END_ALLOW_THREADS
    if (bad == 1) return fail("context or symbol outside the tables");
    return PyLong_FromSsize_t(bad ? -1 : at);
}

// decode(blob) -> degree, first child of each node (int32) and its coefficients
// (float32, in nested order), the arrays as bytes.
PyObject* py_decode(PyObject*, PyObject* blob) {
    View bytes;
    if (PyObject_GetBuffer(blob, &bytes.buffer, PyBUF_SIMPLE) != 0) return nullptr;
    bytes.held = true;
    ng::AdaptiveField field;
    ng::Status status;
    Py_BEGIN_ALLOW_THREADS
    status = field.open(bytes.buffer.buf, static_cast<size_t>(bytes.buffer.len));
    Py_END_ALLOW_THREADS
    if (status.code == ng::Error::out_of_memory) return PyErr_NoMemory();
    if (!status) return fail(status.message);
    const auto& link = field.children();
    const auto& c = field.coefficients();
    return Py_BuildValue("iy#y#", field.degree(), reinterpret_cast<const char*>(link.data()),
                         static_cast<Py_ssize_t>(link.size() * sizeof link[0]),
                         reinterpret_cast<const char*>(c.data()), static_cast<Py_ssize_t>(c.size() * sizeof c[0]));
}

PyObject* py_avx2(PyObject*, PyObject*) { return PyBool_FromLong(kHasAvx2); }

PyMethodDef kMethods[] = {
    {"check", py_check, METH_VARARGS, "Raise ValueError unless all links and table entries are in range."},
    {"evaluate", py_evaluate, METH_VARARGS, "Evaluate a field at points into out."},
    {"symbols", py_symbols, METH_VARARGS, "Decode one rANS symbol per context entry."},
    {"decode", py_decode, METH_O, "Decode a file: degree, links and coefficients."},
    {"avx2", py_avx2, METH_NOARGS, "Whether the AVX2 path is available."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {PyModuleDef_HEAD_INIT, "_adaptive", "Adaptive Chebyshev kernels.", -1, kMethods,
                       nullptr, nullptr, nullptr, nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__adaptive(void) { return PyModule_Create(&kModule); }
