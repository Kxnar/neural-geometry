export const PREVIEW = 42,
    DETAIL = 128;

export function lattice(n, start = 0, layers = n) {
    const points = new Float32Array(layers * n * n * 4);
    let at = 0;
    for (let z = start; z < start + layers; z++)
        for (let y = 0; y < n; y++)
            for (let x = 0; x < n; x++) {
                points[at++] = (2 * x) / (n - 1) - 1;
                points[at++] = (2 * y) / (n - 1) - 1;
                points[at++] = (2 * z) / (n - 1) - 1;
                at++;
            }
    return points;
}

export function evaluate(points, sdf) {
    const values = new Float32Array(points.length / 4);
    for (let i = 0; i < values.length; i++)
        values[i] = sdf(points[4 * i], points[4 * i + 1], points[4 * i + 2]);
    return values;
}

// Four 128² slices fit in a single inference batch. Avoid retaining a
// second full volume of xyz coordinates alongside each 8 MiB field.
export async function detail(predict, interruptible = false) {
    const values = new Float32Array(DETAIL ** 3);
    for (let z = 0; z < DETAIL; z += 4) {
        values.set(predict(lattice(DETAIL, z, 4)), z * DETAIL * DETAIL);
        // Let the worker handle export requests between source batches.
        if (interruptible) await new Promise((resolve) => setTimeout(resolve, 0));
    }
    if (!values.every(Number.isFinite)) throw Error('This field has values outside the display range.');
    return surface(DETAIL, values);
}

export function buffers({ vertices, faces, values }) {
    return [vertices.buffer, faces.buffer, values.buffer];
}

// A cell can contain more than one piece of surface. Join the crossings
// on each face, pairing around the inside corners in a checkerboard. Both
// cells sharing that face make the same choice. Edge id = 8 * axis + corner.
function contours(mask) {
    const groups = [];
    function join(a, b) {
        let pair = (1 << a) | (1 << b);
        for (let i = groups.length - 1; i >= 0; i--) if (groups[i] & pair) pair |= groups.splice(i, 1)[0];
        groups.push(pair);
    }
    for (let d = 0; d < 3; d++) {
        const i = (d + 1) % 3,
            j = (d + 2) % 3;
        for (const c of [0, 1 << d]) {
            const x = c | (1 << i),
                y = c | (1 << j);
            const corners = [c, x, x | y, y];
            const edges = [8 * i + c, 8 * j + x, 8 * i + y, 8 * j + c];
            const crossed = edges.filter(
                (_, k) => ((mask >> corners[k]) ^ (mask >> corners[(k + 1) % 4])) & 1
            );
            if (crossed.length === 2) join(...crossed);
            if (crossed.length === 4)
                for (let k = 0; k < 4; k++) if (mask & (1 << corners[k])) join(edges[(k + 3) % 4], edges[k]);
        }
    }
    return groups;
}
const pieces = Array.from({ length: 256 }, (_, mask) => contours(mask));

// A positive layer outside the sampled cube supplies the missing quads
// along a cut edge. Collapse just that layer onto the six boundary planes.
function touchesBoundary(n, values) {
    for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
            const a = i + n * j;
            if (
                values[a] < 0 ||
                values[a + n * n * (n - 1)] < 0 ||
                values[n * a] < 0 ||
                values[n * a + n - 1] < 0 ||
                values[i + n * n * j] < 0 ||
                values[i + n * n * j + n * (n - 1)] < 0
            )
                return true;
        }
    return false;
}

export function surface(n, values) {
    if (n !== DETAIL || !touchesBoundary(n, values)) return extract(n, values, 0);
    const m = n + 2,
        padded = new Float32Array(m ** 3).fill(1);
    for (let z = 0; z < n; z++)
        for (let y = 0; y < n; y++) {
            const at = n * (y + n * z);
            padded.set(values.subarray(at, at + n), 1 + m * (y + 1 + m * (z + 1)));
        }
    const { vertices, faces } = extract(m, padded, 1);
    return { vertices, faces, values, n };
}

function extract(n, values, pad) {
    const strides = [1, n, n * n];
    const offsets = [0, 1, n, n + 1, n * n, n * n + 1, n * n + n, n * n + n + 1];
    const indices = new Int32Array(values.length);
    const multiple = new Map();
    function index(start, d, corner) {
        return multiple.get(start)?.[8 * d + corner] ?? indices[start];
    }
    const vertices = [],
        faces = [];
    const h = 2 / (n - 1 - 2 * pad);
    const coord = (t) => Math.max(-1, Math.min(1, (t - pad) * h - 1));
    const radii = [2, 5, 9].map((r) => (r * 2) / ((PREVIEW - 1) * h));
    // Trilinear sampling keeps lighting continuous as a vertex moves.
    function sample(x, y, z) {
        x = Math.max(0, Math.min(n - 1.001, x));
        y = Math.max(0, Math.min(n - 1.001, y));
        z = Math.max(0, Math.min(n - 1.001, z));
        const i = x | 0,
            j = y | 0,
            k = z | 0;
        const base = i + n * (j + n * k);
        x -= i;
        y -= j;
        z -= k;
        let result = 0;
        for (let d = 0; d < 8; d++)
            result +=
                values[base + offsets[d]] * (d & 1 ? x : 1 - x) * (d & 2 ? y : 1 - y) * (d & 4 ? z : 1 - z);
        return result;
    }
    for (let z = 0; z < n - 1; z++)
        for (let y = 0; y < n - 1; y++)
            for (let x = 0; x < n - 1; x++) {
                const start = x + n * (y + n * z);
                let mask = 0;
                for (let i = 0; i < 8; i++) if (values[start + offsets[i]] < 0) mask |= 1 << i;
                if (mask === 0 || mask === 255) continue;
                // Bound work on dense oscillating or malformed fields.
                if (vertices.length > 7 * 400000)
                    throw Error('Too many surface crossings. Try a simpler field.');
                const ids = pieces[mask].length > 1 ? new Int32Array(24) : null;
                if (ids) multiple.set(start, ids);
                for (const piece of pieces[mask]) {
                    let hits = 0;
                    const p = [0, 0, 0],
                        normal = [0, 0, 0];
                    for (let d = 0; d < 3; d++) {
                        for (let i = 0; i < 8; i++) {
                            if (!(piece & (1 << (8 * d + i)))) continue;
                            if (ids) ids[8 * d + i] = vertices.length / 7;
                            const a = values[start + offsets[i]],
                                b = values[start + offsets[i] + strides[d]];

                            p[0] += i & 1;
                            p[1] += (i >> 1) & 1;
                            p[2] += i >> 2;
                            // Keep exact zeros from collapsing adjacent cells
                            // onto a single vertex after float32 rounding.
                            const t = a / (a - b);
                            p[d] += n >= DETAIL ? Math.max(0.001, Math.min(0.999, t)) : t;
                            hits++;
                        }
                    }
                    const u = x + p[0] / hits,
                        v0 = y + p[1] / hits,
                        w = z + p[2] / hits;
                    // Differentiate the field at the crossing. Averaging normals over
                    // irregularly spaced neighbours produces bands even on a round tube.
                    for (let d = 0; d < 3; d++) {
                        const at = (t) =>
                            sample(u + (d === 0 ? t : 0), v0 + (d === 1 ? t : 0), w + (d === 2 ? t : 0));
                        normal[d] = 8 * (at(1) - at(-1)) - (at(2) - at(-2));
                    }
                    const length = Math.hypot(...normal) || 1;
                    // A few concentric samples near the outward normal approximate
                    // occlusion at crossings. This only affects shading.
                    let visibility = 1;
                    for (const r of radii) {
                        const t = r / length;
                        const dist = sample(u + t * normal[0], v0 + t * normal[1], w + t * normal[2]);
                        visibility -= 0.21 * Math.max(0, Math.min(1, 1 - dist / (r * h)));
                    }
                    indices[start] = vertices.length / 7;
                    vertices.push(
                        coord(u),
                        coord(v0),
                        coord(w),
                        normal[0] / length,
                        normal[1] / length,
                        normal[2] / length,
                        visibility
                    );
                }
                // Quad around each crossing of the three leading edges.
                for (let d = 0; d < 3; d++) {
                    if (values[start] < 0 === values[start + strides[d]] < 0) continue;
                    const i = (d + 1) % 3,
                        j = (d + 2) % 3;
                    if (![x, y, z][i] || ![x, y, z][j]) continue;
                    const v = index(start, d, 0);
                    const a = index(start - strides[i], d, 1 << i);
                    const b = index(start - strides[i] - strides[j], d, (1 << i) | (1 << j));
                    const c = index(start - strides[j], d, 1 << j);
                    // Orient both triangles towards the positive side for STL.
                    if (values[start] < 0) faces.push(v, a, b, v, b, c);
                    else faces.push(v, c, b, v, b, a);
                }
            }
    return { vertices: new Float32Array(vertices), faces: new Uint32Array(faces), values, n };
}

export function surfacePoints(mesh, sdf) {
    const points = new Float32Array((mesh.vertices.length / 7) * 4);
    for (let i = 0; i < points.length; i += 4) {
        const k = (i / 4) * 7;
        points.set(mesh.vertices.subarray(k, k + 3), i);
        points[i + 3] = sdf(points[i], points[i + 1], points[i + 2]);
    }
    return points;
}

// Use the exact displayed triangles. The inverse normalization belongs
// to this tab and is never written into the .ngac stream.
export function stl({ vertices, faces }, transform) {
    if (!faces.length) throw Error('No surface to export on the 128³ grid.');
    if (transform) {
        vertices = vertices.slice();
        for (let i = 0; i < vertices.length; i += 7)
            for (let j = 0; j < 3; j++) {
                vertices[i + j] = transform.center[j] + vertices[i + j] * transform.scale;
                if (!Number.isFinite(vertices[i + j]))
                    throw Error('Source coordinates exceed the STL range.');
            }
    }
    const buffer = new ArrayBuffer(84 + 50 * (faces.length / 3));
    const view = new DataView(buffer);
    let at = 84;
    function write(value) {
        view.setFloat32(at, value, true);
        at += 4;
    }
    for (let i = 0; i < faces.length; i += 3) {
        const a = 7 * faces[i],
            b = 7 * faces[i + 1],
            c = 7 * faces[i + 2];
        const ux = vertices[b] - vertices[a],
            uy = vertices[b + 1] - vertices[a + 1],
            uz = vertices[b + 2] - vertices[a + 2];
        const vx = vertices[c] - vertices[a],
            vy = vertices[c + 1] - vertices[a + 1],
            vz = vertices[c + 2] - vertices[a + 2];
        const x = uy * vz - uz * vy,
            y = uz * vx - ux * vz,
            z = ux * vy - uy * vx;
        const length = Math.hypot(x, y, z);
        if (!length) throw Error('STL precision cannot resolve a triangle at this scale.');
        write(x / length);
        write(y / length);
        write(z / length);
        for (const index of [a, b, c]) {
            write(vertices[index]);
            write(vertices[index + 1]);
            write(vertices[index + 2]);
        }
        at += 2;
    }
    view.setUint32(80, (at - 84) / 50, true);
    return new Uint8Array(buffer, 0, at);
}
