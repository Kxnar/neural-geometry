// Optional C++ AABB BVH for exact point-to-triangle unsigned distances.
// Plain CPython C API and buffer protocol, no other dependency.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {

struct Tri {
    double ax, ay, az;
    double bx, by, bz;
    double cx, cy, cz;
};

struct Node {
    double lx, ly, lz;
    double hx, hy, hz;
    int32_t left;   // if < 0, leaf covering [-left - 1, right)
    int32_t right;
};

inline double box_dist2(const Node& n, double px, double py, double pz) {
    double dx = (px < n.lx) ? (n.lx - px) : (px > n.hx ? px - n.hx : 0.0);
    double dy = (py < n.ly) ? (n.ly - py) : (py > n.hy ? py - n.hy : 0.0);
    double dz = (pz < n.lz) ? (n.lz - pz) : (pz > n.hz ? pz - n.hz : 0.0);
    return dx * dx + dy * dy + dz * dz;
}

inline double tri_dist2(double px, double py, double pz, const Tri& t) {
    double abx = t.bx - t.ax, aby = t.by - t.ay, abz = t.bz - t.az;
    double acx = t.cx - t.ax, acy = t.cy - t.ay, acz = t.cz - t.az;
    double apx = px - t.ax, apy = py - t.ay, apz = pz - t.az;

    double d1 = abx * apx + aby * apy + abz * apz;
    double d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0.0 && d2 <= 0.0) {
        return apx * apx + apy * apy + apz * apz;
    }

    double bpx = px - t.bx, bpy = py - t.by, bpz = pz - t.bz;
    double d3 = abx * bpx + aby * bpy + abz * bpz;
    double d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0.0 && d4 <= d3) {
        return bpx * bpx + bpy * bpy + bpz * bpz;
    }

    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double denom = d1 - d3;
        double v = (denom != 0.0) ? (d1 / denom) : 0.0;
        double dx = apx - v * abx, dy = apy - v * aby, dz = apz - v * abz;
        return dx * dx + dy * dy + dz * dz;
    }

    double cpx = px - t.cx, cpy = py - t.cy, cpz = pz - t.cz;
    double d5 = abx * cpx + aby * cpy + abz * cpz;
    double d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0.0 && d5 <= d6) {
        return cpx * cpx + cpy * cpy + cpz * cpz;
    }

    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double denom = d2 - d6;
        double w = (denom != 0.0) ? (d2 / denom) : 0.0;
        double dx = apx - w * acx, dy = apy - w * acy, dz = apz - w * acz;
        return dx * dx + dy * dy + dz * dz;
    }

    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double denom = (d4 - d3) + (d5 - d6);
        double w = (denom != 0.0) ? ((d4 - d3) / denom) : 0.0;
        double bcx = t.cx - t.bx, bcy = t.cy - t.by, bcz = t.cz - t.bz;
        double dx = bpx - w * bcx, dy = bpy - w * bcy, dz = bpz - w * bcz;
        return dx * dx + dy * dy + dz * dz;
    }

    double denom = va + vb + vc;
    if (denom <= 1e-30) {
        return apx * apx + apy * apy + apz * apz;
    }
    double inv = 1.0 / denom;
    double v = vb * inv;
    double w = vc * inv;
    double dx = apx - v * abx - w * acx;
    double dy = apy - v * aby - w * acy;
    double dz = apz - v * abz - w * acz;
    return dx * dx + dy * dy + dz * dz;
}

struct BVH {
    std::vector<Node> nodes;
    std::vector<Tri> tris;

    void build(const double* verts, const int32_t* faces, int64_t n_faces) {
        std::vector<Tri> raw(static_cast<size_t>(n_faces));
        std::vector<double> cx(static_cast<size_t>(n_faces));
        std::vector<double> cy(static_cast<size_t>(n_faces));
        std::vector<double> cz(static_cast<size_t>(n_faces));
        std::vector<int32_t> order(static_cast<size_t>(n_faces));

        for (int64_t i = 0; i < n_faces; ++i) {
            int64_t i0 = faces[3 * i + 0];
            int64_t i1 = faces[3 * i + 1];
            int64_t i2 = faces[3 * i + 2];
            Tri t{
                verts[3 * i0 + 0], verts[3 * i0 + 1], verts[3 * i0 + 2],
                verts[3 * i1 + 0], verts[3 * i1 + 1], verts[3 * i1 + 2],
                verts[3 * i2 + 0], verts[3 * i2 + 1], verts[3 * i2 + 2]
            };
            raw[static_cast<size_t>(i)] = t;
            cx[static_cast<size_t>(i)] = (t.ax + t.bx + t.cx) / 3.0;
            cy[static_cast<size_t>(i)] = (t.ay + t.by + t.cy) / 3.0;
            cz[static_cast<size_t>(i)] = (t.az + t.bz + t.cz) / 3.0;
            order[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        }

        nodes.clear();
        nodes.reserve(static_cast<size_t>(n_faces / 2 + 16));
        tris.clear();
        tris.reserve(static_cast<size_t>(n_faces));

        build_node(raw, cx, cy, cz, order, 0, static_cast<int32_t>(n_faces));
    }

    int32_t build_node(
        const std::vector<Tri>& raw,
        const std::vector<double>& cx,
        const std::vector<double>& cy,
        const std::vector<double>& cz,
        std::vector<int32_t>& order,
        int32_t lo,
        int32_t hi
    ) {
        Node nd;
        nd.lx = nd.ly = nd.lz = std::numeric_limits<double>::infinity();
        nd.hx = nd.hy = nd.hz = -std::numeric_limits<double>::infinity();
        for (int32_t i = lo; i < hi; ++i) {
            const Tri& t = raw[static_cast<size_t>(order[static_cast<size_t>(i)])];
            nd.lx = std::min({nd.lx, t.ax, t.bx, t.cx});
            nd.ly = std::min({nd.ly, t.ay, t.by, t.cy});
            nd.lz = std::min({nd.lz, t.az, t.bz, t.cz});
            nd.hx = std::max({nd.hx, t.ax, t.bx, t.cx});
            nd.hy = std::max({nd.hy, t.ay, t.by, t.cy});
            nd.hz = std::max({nd.hz, t.az, t.bz, t.cz});
        }
        int32_t idx = static_cast<int32_t>(nodes.size());
        nodes.push_back(nd);

        int32_t count = hi - lo;
        if (count <= 8) {
            int32_t start = static_cast<int32_t>(tris.size());
            for (int32_t i = lo; i < hi; ++i) {
                tris.push_back(raw[static_cast<size_t>(order[static_cast<size_t>(i)])]);
            }
            nodes[static_cast<size_t>(idx)].left = -start - 1;
            nodes[static_cast<size_t>(idx)].right = static_cast<int32_t>(tris.size());
            return idx;
        }

        double ex = nd.hx - nd.lx;
        double ey = nd.hy - nd.ly;
        double ez = nd.hz - nd.lz;
        const std::vector<double>* coord = &cx;
        if (ey >= ex && ey >= ez) {
            coord = &cy;
        } else if (ez >= ex && ez >= ey) {
            coord = &cz;
        }
        int32_t mid = lo + count / 2;
        std::nth_element(
            order.begin() + lo,
            order.begin() + mid,
            order.begin() + hi,
            [coord](int32_t a, int32_t b) {
                return (*coord)[static_cast<size_t>(a)] < (*coord)[static_cast<size_t>(b)];
            }
        );
        int32_t lchild = build_node(raw, cx, cy, cz, order, lo, mid);
        int32_t rchild = build_node(raw, cx, cy, cz, order, mid, hi);
        nodes[static_cast<size_t>(idx)].left = lchild;
        nodes[static_cast<size_t>(idx)].right = rchild;
        return idx;
    }

    double query_d2(double px, double py, double pz, double best_d2) const {
        if (nodes.empty()) {
            return best_d2;
        }
        int32_t stack[128];
        int sp = 0;
        if (box_dist2(nodes[0], px, py, pz) <= best_d2) {
            stack[sp++] = 0;
        }
        while (sp > 0) {
            const Node& nd = nodes[static_cast<size_t>(stack[--sp])];
            if (nd.left < 0) {
                int32_t start = -nd.left - 1;
                int32_t end = nd.right;
                for (int32_t i = start; i < end; ++i) {
                    double d2 = tri_dist2(px, py, pz, tris[static_cast<size_t>(i)]);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                    }
                }
            } else {
                int32_t lc = nd.left;
                int32_t rc = nd.right;
                double dl = box_dist2(nodes[static_cast<size_t>(lc)], px, py, pz);
                double dr = box_dist2(nodes[static_cast<size_t>(rc)], px, py, pz);
                if (dl < dr) {
                    if (dr <= best_d2 && sp < 127) stack[sp++] = rc;
                    if (dl <= best_d2 && sp < 127) stack[sp++] = lc;
                } else {
                    if (dl <= best_d2 && sp < 127) stack[sp++] = lc;
                    if (dr <= best_d2 && sp < 127) stack[sp++] = rc;
                }
            }
        }
        return best_d2;
    }
};

bool validate_mesh_buffers(
    const Py_buffer& vbuf,
    const Py_buffer& fbuf,
    int64_t& n_verts,
    int64_t& n_faces
) {
    if (vbuf.ndim != 2 || vbuf.shape[1] != 3 || vbuf.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "vertices must be contiguous float64 (V, 3)");
        return false;
    }
    if (fbuf.ndim != 2 || fbuf.shape[1] != 3 || fbuf.itemsize != sizeof(int32_t)) {
        PyErr_SetString(PyExc_ValueError, "faces must be contiguous int32 (F, 3)");
        return false;
    }
    n_verts = vbuf.shape[0];
    n_faces = fbuf.shape[0];
    if (n_verts <= 0 || n_faces <= 0) {
        PyErr_SetString(PyExc_ValueError, "mesh must be non-empty");
        return false;
    }
    const int32_t* faces = static_cast<const int32_t*>(fbuf.buf);
    for (int64_t i = 0; i < 3 * n_faces; ++i) {
        if (faces[i] < 0 || faces[i] >= n_verts) {
            PyErr_SetString(PyExc_ValueError, "face index out of range");
            return false;
        }
    }
    return true;
}

PyObject* py_unsigned_distance_grid(PyObject*, PyObject* args) {
    PyObject *v_obj = nullptr, *f_obj = nullptr, *out_obj = nullptr;
    Py_ssize_t n_py = 0;
    if (!PyArg_ParseTuple(args, "OOnO", &v_obj, &f_obj, &n_py, &out_obj)) {
        return nullptr;
    }
    if (n_py < 2) {
        PyErr_SetString(PyExc_ValueError, "n must be >= 2");
        return nullptr;
    }

    Py_buffer vbuf{}, fbuf{}, obuf{};
    if (PyObject_GetBuffer(v_obj, &vbuf, PyBUF_C_CONTIGUOUS | PyBUF_ND) != 0) return nullptr;
    if (PyObject_GetBuffer(f_obj, &fbuf, PyBUF_C_CONTIGUOUS | PyBUF_ND) != 0) {
        PyBuffer_Release(&vbuf);
        return nullptr;
    }
    if (PyObject_GetBuffer(out_obj, &obuf, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_ND) != 0) {
        PyBuffer_Release(&vbuf);
        PyBuffer_Release(&fbuf);
        return nullptr;
    }

    int64_t n_verts = 0, n_faces = 0;
    int64_t n = static_cast<int64_t>(n_py);
    bool ok = validate_mesh_buffers(vbuf, fbuf, n_verts, n_faces);
    if (ok && (obuf.ndim != 3 || obuf.shape[0] != n || obuf.shape[1] != n || obuf.shape[2] != n || obuf.itemsize != sizeof(float))) {
        PyErr_SetString(PyExc_ValueError, "out must be contiguous writable float32 (n, n, n)");
        ok = false;
    }

    if (ok) {
        const double* verts = static_cast<const double*>(vbuf.buf);
        const int32_t* faces = static_cast<const int32_t*>(fbuf.buf);
        float* out = static_cast<float*>(obuf.buf);

        Py_BEGIN_ALLOW_THREADS
        BVH bvh;
        bvh.build(verts, faces, n_faces);

        double h = 2.0 / static_cast<double>(n - 1);
        std::vector<double> axis(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            axis[static_cast<size_t>(i)] = -1.0 + static_cast<double>(i) * h;
        }
        axis[static_cast<size_t>(n - 1)] = 1.0;

        for (int64_t ix = 0; ix < n; ++ix) {
            double px = axis[static_cast<size_t>(ix)];
            for (int64_t iy = 0; iy < n; ++iy) {
                double py = axis[static_cast<size_t>(iy)];
                float* row = out + (ix * n + iy) * n;
                double prev_d = 1e100;
                if (iy > 0) {
                    prev_d = static_cast<double>(out[(ix * n + (iy - 1)) * n]);
                } else if (ix > 0) {
                    prev_d = static_cast<double>(out[((ix - 1) * n) * n]);
                }
                for (int64_t iz = 0; iz < n; ++iz) {
                    double pz = axis[static_cast<size_t>(iz)];
                    double bound = (prev_d < 1e50) ? (prev_d + h + 1e-7) : 1e100;
                    double best_d2 = (bound < 1e50) ? (bound * bound) : std::numeric_limits<double>::infinity();
                    double d2 = bvh.query_d2(px, py, pz, best_d2);
                    double d = std::sqrt(d2);
                    row[iz] = static_cast<float>(d);
                    prev_d = d;
                }
            }
        }
        Py_END_ALLOW_THREADS
    }

    PyBuffer_Release(&vbuf);
    PyBuffer_Release(&fbuf);
    PyBuffer_Release(&obuf);
    if (!ok) return nullptr;
    Py_RETURN_NONE;
}

PyObject* py_unsigned_distances(PyObject*, PyObject* args) {
    PyObject *v_obj = nullptr, *f_obj = nullptr, *p_obj = nullptr, *out_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &v_obj, &f_obj, &p_obj, &out_obj)) {
        return nullptr;
    }

    Py_buffer vbuf{}, fbuf{}, pbuf{}, obuf{};
    if (PyObject_GetBuffer(v_obj, &vbuf, PyBUF_C_CONTIGUOUS | PyBUF_ND) != 0) return nullptr;
    if (PyObject_GetBuffer(f_obj, &fbuf, PyBUF_C_CONTIGUOUS | PyBUF_ND) != 0) {
        PyBuffer_Release(&vbuf);
        return nullptr;
    }
    if (PyObject_GetBuffer(p_obj, &pbuf, PyBUF_C_CONTIGUOUS | PyBUF_ND) != 0) {
        PyBuffer_Release(&vbuf);
        PyBuffer_Release(&fbuf);
        return nullptr;
    }
    if (PyObject_GetBuffer(out_obj, &obuf, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_ND) != 0) {
        PyBuffer_Release(&vbuf);
        PyBuffer_Release(&fbuf);
        PyBuffer_Release(&pbuf);
        return nullptr;
    }

    int64_t n_verts = 0, n_faces = 0;
    bool ok = validate_mesh_buffers(vbuf, fbuf, n_verts, n_faces);
    int64_t n_pts = pbuf.shape[0];
    if (ok && (pbuf.ndim != 2 || pbuf.shape[1] != 3 || pbuf.itemsize != sizeof(double))) {
        PyErr_SetString(PyExc_ValueError, "points must be contiguous float64 (N, 3)");
        ok = false;
    }
    if (ok && (obuf.ndim != 1 || obuf.shape[0] != n_pts || obuf.itemsize != sizeof(double))) {
        PyErr_SetString(PyExc_ValueError, "out must be contiguous writable float64 (N,)");
        ok = false;
    }

    if (ok) {
        const double* verts = static_cast<const double*>(vbuf.buf);
        const int32_t* faces = static_cast<const int32_t*>(fbuf.buf);
        const double* pts = static_cast<const double*>(pbuf.buf);
        double* out = static_cast<double*>(obuf.buf);

        Py_BEGIN_ALLOW_THREADS
        BVH bvh;
        bvh.build(verts, faces, n_faces);
        for (int64_t i = 0; i < n_pts; ++i) {
            double d2 = bvh.query_d2(pts[3 * i + 0], pts[3 * i + 1], pts[3 * i + 2], std::numeric_limits<double>::infinity());
            out[i] = std::sqrt(d2);
        }
        Py_END_ALLOW_THREADS
    }

    PyBuffer_Release(&vbuf);
    PyBuffer_Release(&fbuf);
    PyBuffer_Release(&pbuf);
    PyBuffer_Release(&obuf);
    if (!ok) return nullptr;
    Py_RETURN_NONE;
}

PyMethodDef kMethods[] = {
    {"unsigned_distance_grid", py_unsigned_distance_grid, METH_VARARGS, "Exact unsigned distance on n^3 grid in [-1, 1]^3."},
    {"unsigned_distances", py_unsigned_distances, METH_VARARGS, "Exact unsigned distance at arbitrary (N, 3) float64 points."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_mesh_bvh",
    "Optional C++ AABB BVH for exact point-to-triangle unsigned distances.",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__mesh_bvh() {
    return PyModule_Create(&kModule);
}
