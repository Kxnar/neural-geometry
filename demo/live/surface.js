export function lattice(n) {
    const points = new Float32Array(n ** 3 * 4);
    let at = 0;
    for (let z = 0; z < n; z++)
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
                for (let k = 0; k < 4; k++)
                    if (mask & (1 << corners[k])) join(edges[(k + 3) % 4], edges[k]);
        }
    }
    return groups;
}
const pieces = Array.from({ length: 256 }, (_, mask) => contours(mask));

export function surface(n, values) {
    const strides = [1, n, n * n];
    const offsets = [0, 1, n, n + 1, n * n, n * n + 1, n * n + n, n * n + n + 1];
    const indices = new Int32Array(values.length);
    const multiple = new Map();
    function index(start, d, corner) {
        return multiple.get(start)?.[8 * d + corner] ?? indices[start];
    }
    const vertices = [],
        faces = [];
    const h = 2 / (n - 1);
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
                            p[d] += a / (a - b);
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
                    for (const r of [2, 5, 9]) {
                        const t = r / length;
                        const dist = sample(u + t * normal[0], v0 + t * normal[1], w + t * normal[2]);
                        visibility -= 0.21 * Math.max(0, Math.min(1, 1 - dist / (r * h)));
                    }
                    indices[start] = vertices.length / 7;
                    vertices.push(
                        (x + p[0] / hits) * h - 1,
                        (y + p[1] / hits) * h - 1,
                        (z + p[2] / hits) * h - 1,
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

// Binary STL in the normalized model coordinates of the sampled field.
export function stl({ vertices, faces }) {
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
        if (!length) continue;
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
