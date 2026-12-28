// Search curves with a bounding-volume hierarchy. Only the subdivision
// points of a curve are stored. Distances are to whole segments, not vertices.
function tree(items) {
    const lo = [Infinity, Infinity, Infinity],
        hi = lo.map((x) => -x);
    for (const { vertices } of items)
        for (const v of vertices) {
            for (let j = 0; j < 3; j++) {
                lo[j] = Math.min(lo[j], v[j]);
                hi[j] = Math.max(hi[j], v[j]);
            }
        }
    if (items.length <= 5) return { lo, hi, items };
    const span = hi.map((x, i) => x - lo[i]);
    const axis = span.indexOf(Math.max(...span));
    items.sort((a, b) => a.vertices[0][axis] - b.vertices[0][axis]);
    const mid = items.length >> 1;
    return { lo, hi, left: tree(items.slice(0, mid)), right: tree(items.slice(mid)) };
}

function bound({ lo, hi }, x, y, z) {
    const dx = Math.max(0, lo[0] - x, x - hi[0]);
    const dy = Math.max(0, lo[1] - y, y - hi[1]);
    const dz = Math.max(0, lo[2] - z, z - hi[2]);
    return dx * dx + dy * dy + dz * dz;
}

function nearest(node, x, y, z, best = Infinity) {
    if (node.items) {
        for (const item of node.items) best = Math.min(best, item.squared(x, y, z));
        return best;
    }
    const { left, right } = node;
    const a = bound(left, x, y, z),
        b = bound(right, x, y, z);
    if (Math.min(a, b) < best) best = nearest(a < b ? left : right, x, y, z, best);
    if (Math.max(a, b) < best) best = nearest(a < b ? right : left, x, y, z, best);
    return best;
}

const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function segment(a, b) {
    const d = sub(b, a),
        length2 = dot(d, d);
    return (x, y, z) => {
        x -= a[0];
        y -= a[1];
        z -= a[2];
        const t = Math.min(1, Math.max(0, (x * d[0] + y * d[1] + z * d[2]) / length2));
        return (x - t * d[0]) ** 2 + (y - t * d[1]) ** 2 + (z - t * d[2]) ** 2;
    };
}

function tube(curve, radius) {
    const points = Array.from({ length: 193 }, (_, i) => curve((i * Math.PI) / 96));
    const root = tree(
        points.slice(1).map((p, i) => ({ vertices: [p, points[i]], squared: segment(p, points[i]) }))
    );
    const distance = (x, y, z) => Math.sqrt(nearest(root, x, y, z)) - radius;
    distance.span = Math.max(...sub(root.hi, root.lo)) + 2 * radius;
    return distance;
}

const { sin, cos, sqrt, abs } = Math;
const ring = (x, y, z) => sqrt((sqrt(x * x + y * y) - 0.405) ** 2 + z * z) - 0.129;
export const formulas = {
    Knot: () =>
        tube(
            (t) => [
                0.238 * (sin(t) + 2 * sin(2 * t)),
                0.238 * (cos(t) - 2 * cos(2 * t)) + 0.09,
                -0.22 * sin(3 * t),
            ],
            0.16
        ),
    Links: () => (x, y, z) => Math.min(ring(x + 0.216, y, z), ring(x - 0.216, z, y)),
    Spring: () =>
        tube((t) => [0.49 * cos(4 * t), 1.28 * (t / (2 * Math.PI) - 0.5), 0.49 * sin(4 * t)], 0.119),
    Bloom: () => (x, y, z) => {
        const r = x * x + z * z;
        return sqrt(r + 1.5 * y * y) - 0.645 - (0.115 * cos(9 * Math.atan2(z, x)) * r) / (r + 0.065);
    },
    Block: () => (x, y, z) => {
        const a = abs(x) - 0.46,
            b = abs(y) - 0.46,
            c = abs(z) - 0.46;
        const cube =
            Math.min(0, Math.max(a, b, c)) -
            0.114 +
            sqrt(Math.max(a, 0) ** 2 + Math.max(b, 0) ** 2 + Math.max(c, 0) ** 2);
        return Math.max(cube, 0.331 - sqrt(Math.min(x * x + y * y, y * y + z * z, z * z + x * x)));
    },
};

// The scale for both scores is the longest axis of the original's bounds.
// Tubes use the actual segment endpoints, meshes are normalized on import.
export function objectSpan(name, sdf) {
    if (sdf.span) return sdf.span;
    if (name === 'Links') return 2 * (0.216 + 0.405 + 0.129);
    if (name === 'Block') return 2 * (0.46 + 0.114);
    if (name === 'Bloom') {
        // The maximum radial extent at each angle lies on y = 0.
        // Bracket the zero of the formula on each ray around the equator.
        const lo = [0, 0],
            hi = [0, 0];
        for (let i = 0; i < 2048; i++) {
            const a = (i * Math.PI) / 1024,
                x = cos(a),
                z = sin(a);
            let left = 0,
                right = 1;
            for (let j = 0; j < 20; j++) {
                const r = (left + right) / 2;
                if (sdf(r * x, 0, r * z) < 0) left = r;
                else right = r;
            }
            lo[0] = Math.min(lo[0], x * left);
            hi[0] = Math.max(hi[0], x * left);
            lo[1] = Math.min(lo[1], z * left);
            hi[1] = Math.max(hi[1], z * left);
        }
        return Math.max(...sub(hi, lo), (2 * 0.645) / sqrt(1.5));
    }
    throw Error('Missing shape dimensions.');
}

const MAX_FACES = 20000;
function check(condition, message = 'Broken mesh. Check the vertices and triangle indices.') {
    if (!condition) throw Error(message);
}

function triangles(file, bytes) {
    const faces = [];
    function add(a, b, c) {
        check(faces.length < MAX_FACES, 'Mesh too large. Use at most 20,000 triangles.');
        check(a && b && c);
        faces.push([a, b, c]);
    }
    const view = new DataView(bytes);
    const count = bytes.byteLength >= 84 ? view.getUint32(80, true) : 0;
    if (/\.stl$/i.test(file) && 84 + 50 * count === bytes.byteLength) {
        for (let i = 0; i < count; i++) {
            const vertex = (k) => [0, 4, 8].map((j) => view.getFloat32(96 + 50 * i + 12 * k + j, true));
            // The 4 MiB file cap already bounds binary STL at 83,884 faces.
            faces.push([vertex(0), vertex(1), vertex(2)]);
        }
    } else {
        const obj = /\.obj$/i.test(file);
        const text = new TextDecoder().decode(bytes);
        check(!text.includes('\0'));
        const vertices = [];
        for (const line of text.split(/\r?\n/)) {
            const [key, ...values] = line.split('#')[0].trim().split(/\s+/);
            if (key === (obj ? 'v' : 'vertex')) {
                check(values.length >= 3);
                vertices.push(values.slice(0, 3).map(Number));
                check(vertices.length <= 60000, 'Too many vertices. Simplify the mesh first.');
                if (!obj && vertices.length === 3) {
                    add(...vertices);
                    vertices.length = 0;
                }
            } else if (obj && key === 'f') {
                check(values.length >= 3);
                const polygon = values.map((s) => {
                    const i = Number(s.split('/')[0]);
                    return vertices[i < 0 ? vertices.length + i : i - 1];
                });
                for (let i = 2; i < polygon.length; i++) add(polygon[0], polygon[i - 1], polygon[i]);
            }
        }
        check(obj || !vertices.length);
    }
    check(faces.length, 'No triangles found. Choose an OBJ or STL surface.');
    return faces;
}

// Keep mesh data contiguous. A 4 MiB binary STL can contain 83,884
// triangles. Per-edge closures would stay live for every query.
function meshField(faces) {
    const count = faces.length;
    const order = Uint32Array.from(faces, (_, i) => i);
    const centers = new Float64Array(3 * count);
    // Each leaf holds complete triangles in its traversal order. The last
    // four entries store dot products used for the barycentric test.
    const stride = 16;
    const data = new Float64Array(stride * count);
    for (let i = 0; i < count; i++) {
        const [a, b, c] = faces[i];
        for (let j = 0; j < 3; j++) centers[3 * i + j] = a[j] + b[j] + c[j];
    }
    function build(first, end) {
        const lo = [Infinity, Infinity, Infinity],
            hi = [-Infinity, -Infinity, -Infinity];
        for (let i = first; i < end; i++)
            for (const v of faces[order[i]])
                for (let j = 0; j < 3; j++) {
                    lo[j] = Math.min(lo[j], v[j]);
                    hi[j] = Math.max(hi[j], v[j]);
                }
        if (end - first <= 4) {
            for (let i = first; i < end; i++) {
                const [a, b, c] = faces[order[i]];
                const u = sub(b, a),
                    v = sub(c, a);
                const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                const area = dot(n, n);
                check(area > 1e-24, 'Broken mesh. Remove zero-area triangles.');
                const at = i * stride;
                data.set(a, at);
                data.set(b, at + 3);
                data.set(c, at + 6);
                data.set(n, at + 9);
                data[at + 12] = dot(u, u);
                data[at + 13] = dot(u, v);
                data[at + 14] = dot(v, v);
                data[at + 15] = area;
            }
            return { lo, hi, begin: first * stride, end: end * stride };
        }
        const span = sub(hi, lo),
            axis = span.indexOf(Math.max(...span));
        order.subarray(first, end).sort((a, b) => centers[3 * a + axis] - centers[3 * b + axis]);
        const mid = (first + end) >> 1;
        return { lo, hi, left: build(first, mid), right: build(mid, end) };
    }
    const root = build(0, count);
    function segment2(i, j, x, y, z) {
        x -= data[i];
        y -= data[i + 1];
        z -= data[i + 2];
        const dx = data[j] - data[i],
            dy = data[j + 1] - data[i + 1],
            dz = data[j + 2] - data[i + 2];
        const t = Math.max(0, Math.min(1, (x * dx + y * dy + z * dz) / (dx * dx + dy * dy + dz * dz)));
        return (x - t * dx) ** 2 + (y - t * dy) ** 2 + (z - t * dz) ** 2;
    }
    function squared(i, x, y, z) {
        const dx = x - data[i],
            dy = y - data[i + 1],
            dz = z - data[i + 2];
        const s =
            dx * (data[i + 3] - data[i]) +
            dy * (data[i + 4] - data[i + 1]) +
            dz * (data[i + 5] - data[i + 2]);
        const t =
            dx * (data[i + 6] - data[i]) +
            dy * (data[i + 7] - data[i + 1]) +
            dz * (data[i + 8] - data[i + 2]);
        const l = data[i + 14] * s - data[i + 13] * t,
            m = data[i + 12] * t - data[i + 13] * s;
        if (l >= 0 && m >= 0 && l + m <= data[i + 15])
            return (data[i + 9] * dx + data[i + 10] * dy + data[i + 11] * dz) ** 2 / data[i + 15];
        return Math.min(
            segment2(i, i + 3, x, y, z),
            segment2(i + 3, i + 6, x, y, z),
            segment2(i + 6, i, x, y, z)
        );
    }
    function closest(node, x, y, z, best) {
        if (!node.left) {
            for (let i = node.begin; i < node.end; i += stride) best = Math.min(best, squared(i, x, y, z));
            return best;
        }
        const { left, right } = node;
        const a = bound(left, x, y, z),
            b = bound(right, x, y, z);
        if (Math.min(a, b) < best) best = closest(a < b ? left : right, x, y, z, best);
        if (Math.max(a, b) < best) best = closest(a < b ? right : left, x, y, z, best);
        return best;
    }
    // A half-open ray test handles shared edges once, even at vertices.
    function edge(p, q, y, z) {
        if (data[p + 2] > z === data[q + 2] > z) return false;
        if (data[p + 2] > data[q + 2]) [p, q] = [q, p];
        return (
            y < data[p + 1] + ((data[q + 1] - data[p + 1]) * (z - data[p + 2])) / (data[q + 2] - data[p + 2])
        );
    }
    function inside(node, x, y, z) {
        const { lo, hi } = node;
        if (x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) return 0;
        if (node.left) return inside(node.left, x, y, z) ^ inside(node.right, x, y, z);
        let parity = 0;
        for (let i = node.begin; i < node.end; i += stride) {
            const nx = data[i + 9];
            const side =
                (x - data[i]) * nx + (y - data[i + 1]) * data[i + 10] + (z - data[i + 2]) * data[i + 11];
            if (nx === 0 || side * nx >= 0) continue;
            parity ^= edge(i, i + 3, y, z) ^ edge(i + 3, i + 6, y, z) ^ edge(i + 6, i, y, z);
        }
        return parity;
    }
    return (x, y, z) => (inside(root, x, y, z) ? -1 : 1) * sqrt(closest(root, x, y, z, Infinity));
}

export function mesh(name, bytes) {
    check(/\.(obj|stl)$/i.test(name), 'Choose an OBJ or STL file.');
    check(bytes.byteLength <= 4 * 1024 * 1024, 'Mesh too large. Use a file under 4 MiB.');
    const faces = triangles(name, bytes);
    const edges = new Map(),
        vertices = new Set(faces.flat());
    const lo = [Infinity, Infinity, Infinity],
        hi = lo.map((x) => -x);
    for (const v of vertices)
        for (let j = 0; j < 3; j++) {
            check(Number.isFinite(v[j]));
            lo[j] = Math.min(lo[j], v[j]);
            hi[j] = Math.max(hi[j], v[j]);
        }
    const size = Math.max(...sub(hi, lo));
    check(
        Number.isFinite(size) && size > 0 && hi.every((x, i) => x > lo[i]),
        'Mesh has no volume. Use a closed solid.'
    );
    const span = 1.46;
    for (const v of vertices)
        for (let j = 0; j < 3; j++) v[j] = span * ((v[j] - lo[j]) / size - (0.5 * (hi[j] - lo[j])) / size);
    for (const face of faces)
        for (let j = 0; j < 3; j++) {
            const a = face[j].join(),
                b = face[(j + 1) % 3].join();
            const key = a < b ? a + ';' + b : b + ';' + a;
            edges.set(key, (edges.get(key) || 0) + 1);
        }
    check(
        [...edges.values()].every((n) => n === 2),
        'Open or non-manifold mesh. Each edge needs two triangles.'
    );
    const distance = meshField(faces);
    distance.span = span;
    distance.transform = { scale: size / span, center: lo.map((x, i) => x + (hi[i] - x) / 2) };
    return distance;
}
