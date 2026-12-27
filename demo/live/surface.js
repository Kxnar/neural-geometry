// One vertex per sign-changing cell, at the mean of its edge crossings.
// Connect four neighbouring cells around each crossing (surface nets).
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

export function surface(n, values) {
    const strides = [1, n, n * n];
    const offsets = [0, 1, n, n + 1, n * n, n * n + 1, n * n + n, n * n + n + 1];
    const indices = new Int32Array(values.length);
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
                let hits = 0;
                const p = [0, 0, 0],
                    normal = [0, 0, 0];
                for (let d = 0; d < 3; d++) {
                    for (let i = 0; i < 8; i++) {
                        if (i & (1 << d)) continue;
                        const a = values[start + offsets[i]],
                            b = values[start + offsets[i] + strides[d]];

                        if (a < 0 === b < 0) continue;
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
                normal[0] = sample(u + 1, v0, w) - sample(u - 1, v0, w);
                normal[1] = sample(u, v0 + 1, w) - sample(u, v0 - 1, w);
                normal[2] = sample(u, v0, w + 1) - sample(u, v0, w - 1);
                const length = Math.hypot(...normal) || 1;
                // A few concentric samples near the outward normal approximate
                // occlusion at crossings. This only affects shading.
                let visibility = 1;
                for (const r of [2, 5, 9]) {
                    const t = r / length;
                    const dist = sample(u + t * normal[0], v0 + t * normal[1], w + t * normal[2]);
                    visibility -= 0.21 * Math.max(0, Math.min(1, 1 - dist / (r * h)));
                }
                const v = (indices[start] = vertices.length / 7);
                vertices.push(
                    (x + p[0] / hits) * h - 1,
                    (y + p[1] / hits) * h - 1,
                    (z + p[2] / hits) * h - 1,
                    normal[0] / length,
                    normal[1] / length,
                    normal[2] / length,
                    visibility
                );
                for (let d = 0; d < 3; d++) {
                    if (values[start] < 0 === values[start + strides[d]] < 0) continue;
                    const i = (d + 1) % 3,
                        j = (d + 2) % 3;
                    if (![x, y, z][i] || ![x, y, z][j]) continue;
                    const a = indices[start - strides[i]],
                        b = indices[start - strides[i] - strides[j]];
                    const c = indices[start - strides[j]];
                    faces.push(v, a, b, v, b, c);
                }
            }
    // Average shading normals and visibility over one ring. The geometry
    // stays fixed, including holes and ridges in a partially trained field.
    const smooth = new Float32Array(vertices);
    const counts = new Uint8Array(vertices.length / 7).fill(1);
    for (let i = 0; i < faces.length; i += 3) {
        for (let j = 0; j < 3; j++) {
            const a = faces[i + j],
                b = faces[i + ((j + 1) % 3)];
            for (let k = 3; k < 7; k++) smooth[7 * a + k] += vertices[7 * b + k];
            counts[a]++;
        }
    }
    for (let i = 0; i < counts.length; i++) {
        for (let k = 3; k < 7; k++) smooth[7 * i + k] /= counts[i];
    }
    return { vertices: smooth, faces: new Uint32Array(faces) };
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
