// Browser port of adaptive_chebyshev.Tree (KINKED).
import { exponents, MAX_BYTES, INITIAL_STEP } from './ngac.js';
export const degree = 5;
const powers = exponents(degree);
const terms = powers.length;
const axis = [
    -0.9491079123427585, -0.7415311855993945, -0.4058451513773972, 0, 0.4058451513773972,
    0.7415311855993945, 0.9491079123427585,
];
const mass = [
    0.1294849661688697, 0.2797053914892766, 0.3818300505051189, 0.4179591836734694, 0.3818300505051189,
    0.2797053914892766, 0.1294849661688697,
];

function basis(x) {
    const t = [1, x];
    for (let i = 2; i <= degree; i++) t.push(2 * x * t[i - 1] - t[i - 2]);
    return t;
}
function design(x, y, z) {
    const a = basis(x),
        b = basis(y),
        c = basis(z);
    return powers.map(([i, j, k]) => a[i] * b[j] * c[k]);
}

// Solve the same weighted least squares as Tree once, on the unit cube.
function projector() {
    const samples = [];
    for (const grid of [axis, [-1, 0, 1]]) {
        for (const x of grid)
            for (const y of grid)
                for (const z of grid) {
                    const rim = grid !== axis;
                    if (rim && !x && !y && !z) continue;
                    const w = rim
                        ? 0
                        : (mass[axis.indexOf(x)] * mass[axis.indexOf(y)] * mass[axis.indexOf(z)]) / 8;
                    samples.push({ x, y, z, w, weight: rim ? 0.1 / 26 : 0.9 * w, row: design(x, y, z) });
                }
    }
    const gram = powers.map((_, i) =>
        powers.map((_, j) => samples.reduce((s, p) => s + p.w * p.row[i] * p.row[j], 0))
    );
    const inv = powers.map((_, i) => powers.map((_, j) => Number(i === j)));
    // The Gauss design has full rank, so the Gram matrix is positive definite.
    for (let i = 0; i < terms; i++) {
        const pivot = gram[i][i];
        for (let k = 0; k < terms; k++) {
            gram[i][k] /= pivot;
            inv[i][k] /= pivot;
        }
        for (let j = 0; j < terms; j++)
            if (j !== i) {
                const f = gram[j][i];
                for (let k = 0; k < terms; k++) {
                    gram[j][k] -= f * gram[i][k];
                    inv[j][k] -= f * inv[i][k];
                }
            }
    }
    for (const p of samples) p.project = inv.map((row) => p.w * dot(row, p.row));
    return samples;
}
function dot(a, b) {
    let result = 0;
    for (let i = 0; i < terms; i++) result += a[i] * b[i];
    return result;
}

const samples = projector();
const f = Math.fround;
// Preserve the original live allocation (79 splits at 64 KiB), even
// when the portable representation takes less room.
const leafCost = 1 + 4 + 2 * terms;

function cell(sdf, x, y, z, h) {
    const values = new Float32Array(samples.length);
    const exact = new Float64Array(terms);
    for (let i = 0; i < samples.length; i++) {
        const p = samples[i],
            value = f(sdf(f(x + h * p.x), f(y + h * p.y), f(z + h * p.z)));
        values[i] = value;
        for (let j = 0; j < terms; j++) exact[j] += p.project[j] * value;
    }
    const scale = f(Math.max(1e-12, ...exact.map(Math.abs)) / 32767);
    const q = Int16Array.from(exact, (t) => Math.round(t / scale));
    const coeff = Float64Array.from(q, (t) => t * scale);
    let error = 0;
    for (let i = 0; i < samples.length; i++) {
        const p = samples[i],
            miss = values[i] - f(dot(coeff, p.row));
        error += miss * miss * p.weight * (1 + (0.2 / (Math.abs(values[i]) + 0.01)) ** 2);
    }
    // Choose the initial precision from the scale used for split decisions.
    const fine = Math.max(0, Math.min(7, Math.ceil(Math.log2(INITIAL_STEP / scale))));
    return { x, y, z, h, exact, fine, error: error * h ** 3 };
}

export function allocate(sdf) {
    const root = cell(sdf, 0, 0, 0, 1);
    const leaves = [root];
    let size = 8 + leafCost;
    const cost = 1 + 7 * leafCost;
    // Every split costs the same. Refine the largest remaining weighted
    // distortion first, forcing the first two levels to avoid aliasing.
    while (size + cost <= MAX_BYTES) {
        let index = -1;
        for (let i = 0; i < leaves.length; i++) {
            const a = leaves[i],
                b = leaves[index];
            if (a.h <= 1 / 256) continue;
            const forced = a.h > 0.25;
            const bestForced = b && b.h > 0.25;
            if (!b || (forced && !bestForced) || (forced === bestForced && a.error > b.error)) index = i;
        }
        if (index < 0) break;
        const node = leaves.splice(index, 1)[0],
            h = node.h * 0.5;
        node.children = [];
        for (const i of [-h, h])
            for (const j of [-h, h])
                for (const k of [-h, h]) {
                    node.children.push(cell(sdf, node.x + i, node.y + j, node.z + k, h));
                }
        leaves.push(...node.children);
        size += cost;
    }
    return root;
}
