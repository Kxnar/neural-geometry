// Browser port of adaptive_chebyshev.Tree (KINKED).
import { exponents, MAX_BYTES, encoder } from './ngac.js';
export const degree = 5;
const powers = exponents(degree);
const terms = powers.length;
const axis = [
    -0.9491079123427585, -0.7415311855993945, -0.4058451513773972, 0, 0.4058451513773972, 0.7415311855993945,
    0.9491079123427585,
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
function cell(sdf, x, y, z, h) {
    const values = new Float32Array(samples.length);
    const exact = new Float64Array(terms);
    for (let i = 0; i < samples.length; i++) {
        const p = samples[i],
            value = f(sdf(f(x + h * p.x), f(y + h * p.y), f(z + h * p.z)));
        values[i] = value;
        for (let j = 0; j < terms; j++) exact[j] += p.project[j] * value;
    }
    // Integrate the projection error, giving more weight to the surface.
    // These are fitting samples only. No test points enter the allocation.
    let error = 0,
        emphasis = 0;
    for (let i = 0; i < samples.length; i++) {
        const p = samples[i],
            miss = values[i] - f(dot(exact, p.row));
        const weight = p.weight * (1 + (0.08 / (Math.abs(values[i]) + 0.01)) ** 2);
        error += miss * miss * weight;
        emphasis += weight;
    }
    // Larger cells and those near zero get finer residuals. Smaller cells
    // influence less volume, and need fewer bits to describe their detail.
    const fine = Math.max(0, Math.min(7, Math.round(Math.log2(4 * h * Math.sqrt(emphasis)))));
    return { x, y, z, h, exact, fine, error: h > 0.25 ? Infinity : error * h ** 3 };
}

export function allocate(sdf) {
    const root = cell(sdf, 0, 0, 0, 1);
    const leaves = [root],
        splits = [];
    const pack = encoder(degree, 2 ** -12);
    function refine() {
        let best = -1;
        for (let i = 0; i < leaves.length; i++) {
            const node = leaves[i];
            if (node.h > 1 / 256 && (best < 0 || node.error > leaves[best].error)) best = i;
        }
        if (best < 0 || leaves[best].error < 1e-16) return false;
        const node = leaves[best],
            h = node.h / 2;
        leaves[best] = leaves.at(-1);
        leaves.pop();
        const children = [];
        for (const dx of [-h, h])
            for (const dy of [-h, h])
                for (const dz of [-h, h]) children.push(cell(sdf, node.x + dx, node.y + dy, node.z + dz, h));
        leaves.push(...children);
        splits.push({ node, children });
        return true;
    }

    // Predict the next batch from measured sizes. Keep the best valid
    // prefix; when the budget is crossed, bracket it without refitting.
    const maxSplits = 640;
    let low = 0,
        high = maxSplits + 1,
        target = 100,
        best,
        previous = 0,
        prior = 0;
    let fitMs = 0,
        encodeMs = 0;
    for (let round = 0; round < 9; round++) {
        const start = performance.now();
        while (splits.length < target && refine()) {}
        const count = Math.min(target, splits.length);
        for (let i = 0; i < splits.length; i++)
            splits[i].node.children = i < count ? splits[i].children : null;
        const ready = performance.now();
        const bytes = pack(root);
        fitMs += ready - start;
        encodeMs += performance.now() - ready;
        const valid = bytes.length <= MAX_BYTES && (1 + 8 * count) * terms <= 16 * bytes.length + 4095;
        if (valid) {
            best = { bytes, leaves: 1 + 7 * count };
            low = count;
            if (count < target || count === maxSplits || bytes.length >= 0.992 * MAX_BYTES) break;
        } else high = count;
        if (high - low <= 1) break;
        if (high <= maxSplits) target = Math.floor((low + high) / 2);
        else {
            const cost = (bytes.length - previous) / Math.max(1, count - prior);
            target = Math.min(
                maxSplits,
                count + Math.max(1, Math.ceil((MAX_BYTES - bytes.length) / Math.max(cost, 100)))
            );
        }
        previous = bytes.length;
        prior = count;
    }
    if (!best) throw Error('Cannot fit this field in 64 KiB.');
    return { ...best, fitMs, encodeMs };
}
