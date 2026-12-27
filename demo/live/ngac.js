// Raw adaptive Chebyshev files. See docs/adaptive-format.md and
// neural_geometry/adaptive_chebyshev.py. Only the fitter is degree-specific.
export const MAX_BYTES = 65536;
export const INITIAL_STEP = 2 ** -15;
const HEADER = 24,
    LIMIT = 31,
    MASS = 16384,
    START = 65536,
    ROOT = 2 ** 20;
const thresholds = [1, 2, 3, 5, 8, 13, 21, 34, 60, 120, 400];

function check(ok, reason = 'damaged symbol stream') {
    if (!ok) throw Error('Cannot open this .ngac file (' + reason + ').');
}

function crc(bytes) {
    let value = -1;
    for (let i = 0; i < bytes.length; i++) {
        if (i >= 20 && i < HEADER) continue;
        value ^= bytes[i];
        for (let b = 0; b < 8; b++) value = (value >>> 1) ^ (value & 1 ? 0xedb88320 : 0);
    }
    return ~value >>> 0;
}

export function exponents(degree) {
    const powers = [];
    for (let d = 0; d <= degree; d++)
        for (let i = 0; i <= d; i++) for (let j = 0; j <= d - i; j++) powers.push([i, j, d - i - j]);
    return powers;
}

// Exact Chebyshev change of coordinates, T_k((t + side)/2).
function half(degree, side) {
    const m = Array.from({ length: degree + 1 }, () => new Float64Array(degree + 1));
    m[0][0] = 1;
    m[1][0] = side / 2;
    m[1][1] = 0.5;
    for (let k = 2; k <= degree; k++) {
        for (let l = 0; l <= k; l++) m[k][l] = side * m[k - 1][l] - m[k - 2][l];
        for (let l = 0; l < k; l++) {
            m[k][l + 1] += m[k - 1][l] / 2;
            m[k][Math.abs(l - 1)] += m[k - 1][l] / 2;
        }
    }
    return m;
}

function polynomialSpace(degree) {
    const powers = exponents(degree),
        terms = powers.length;
    const shell = [0];
    for (let i = 0; i <= degree; i++) shell.push(shell[i] + ((i + 1) * (i + 2)) / 2);
    const halves = [half(degree, -1), half(degree, 1)];
    const restrictions = Array.from({ length: 8 }, (_, child) => {
        const x = halves[child >> 2],
            y = halves[(child >> 1) & 1],
            z = halves[child & 1];
        const entries = [];
        // Preserve the multiplication and summation order of the Python reader.
        for (let src = 0; src < terms; src++) {
            const [i, j, k] = powers[src];
            for (let dst = 0; dst <= src; dst++) {
                const [a, b, c] = powers[dst];
                const factor = x[i][a] * y[j][b] * z[k][c];
                if (factor) entries.push(src, dst, factor);
            }
        }
        return entries;
    });
    return { degree, powers, terms, shell, restrictions };
}

function activity(total) {
    let i = 0;
    while (i < thresholds.length && total >= thresholds[i]) i++;
    return i;
}

function distribution(zero, one, tail) {
    const freq = new Uint16Array(63).fill(1),
        start = new Uint16Array(63);
    let rest = MASS - 63;
    const first = (rest * zero) >> 8;
    rest -= first;
    for (let m = 1; m <= LIMIT; m++) {
        const share = (rest * (m === 1 ? one : tail)) >> 9;
        freq[LIMIT + m] += share;
        freq[LIMIT - m] += share;
        rest -= 2 * share;
    }
    freq[LIMIT] += first + rest;
    for (let i = 1; i < 63; i++) start[i] = start[i - 1] + freq[i - 1];
    return { freq, start };
}

// np.rint rounds exact ties to even.
function modelByte(v) {
    const floor = Math.floor(v);
    return Math.min(255, v - floor === 0.5 ? floor + (floor & 1) : Math.round(v));
}

function statistics(count) {
    let n = 0,
        excess = 0;
    for (let s = 0; s < 63; s++) {
        n += count[s];
        excess += count[s] * Math.max(0, Math.abs(s - LIMIT) - 2);
    }
    const zero = count[LIMIT],
        one = count[LIMIT - 1] + count[LIMIT + 1];
    const more = n - zero - one;
    return [
        modelByte((256 * (zero + 0.05)) / (n + 0.1)),
        modelByte((256 * (one + 0.1)) / (n - zero + 0.2)),
        modelByte((256 * (more + 0.1)) / (more + excess + 0.2)),
    ];
}

function writer(degree) {
    const counts = Array(12 * (degree + 2) + 8);
    const contexts = [],
        symbols = [],
        positions = [],
        escapes = [];
    function next(context, index, value) {
        const s = LIMIT + Math.max(-LIMIT, Math.min(LIMIT, value));
        const count = (counts[context] ??= new Uint32Array(63));
        count[s]++;
        contexts.push(context);
        symbols.push(s);
        positions.push(index);
        let mag = Math.abs(value) - LIMIT;
        if (mag >= 0) {
            while (mag >= 128) {
                escapes.push((mag & 127) | 128);
                mag = Math.floor(mag / 128);
            }
            escapes.push(mag);
        }
        return value;
    }
    function finish(step) {
        const mask = new Uint8Array(Math.ceil(counts.length / 8)),
            models = [];
        const tables = counts.map((count, c) => {
            mask[c >> 3] |= 128 >> (c & 7);
            const params = statistics(count);
            models.push(...params);
            return distribution(...params);
        });
        const lanes = Math.min(64, Math.max(2, Math.floor(symbols.length / 2000)));
        const states = new Uint32Array(lanes).fill(START),
            words = [];
        // Each group starts on lane zero. Reversing both traversal and words
        // keeps the forward word order within each group of lanes.
        for (let i = symbols.length - 1; i >= 0; i--) {
            const lane = positions[i] % lanes,
                symbol = symbols[i];
            const { start, freq } = tables[contexts[i]],
                f = freq[symbol];
            let x = states[lane];
            if (x >= f * 2 ** 18) {
                words.push(x & 65535);
                x >>>= 16;
            }
            states[lane] = Math.floor(x / f) * MASS + (x % f) + start[symbol];
        }
        const size = lanes * 4 + words.length * 2;
        const bytes = new Uint8Array(HEADER + mask.length + models.length + escapes.length + size);
        const view = new DataView(bytes.buffer);
        bytes.set([0xac, degree, lanes, 0]);
        view.setFloat32(4, step, true);
        // The live fit uses growth = 0 and a per-node fine adjustment.
        view.setUint32(12, escapes.length, true);
        view.setUint32(16, size, true);
        let at = HEADER;
        for (const block of [mask, models, escapes]) {
            bytes.set(block, at);
            at += block.length;
        }
        for (const state of states) {
            view.setUint32(at, state, true);
            at += 4;
        }
        for (let i = words.length - 1; i >= 0; i--, at += 2) view.setUint16(at, words[i], true);
        view.setUint32(20, crc(bytes), true);
        return bytes;
    }
    return { next, finish };
}

function reader(bytes) {
    check(bytes.length <= MAX_BYTES, 'file exceeds 64 KiB');
    check(bytes.length >= HEADER, 'truncated header');
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const [magic, degree, lanes, spare] = bytes;
    check(magic === 0xac && degree >= 1 && degree <= 12 && lanes && !spare, 'invalid header');
    const step = view.getFloat32(4, true),
        growth = view.getFloat32(8, true);
    check(step > 0 && step < 1e6 && growth >= 0 && growth <= 8, 'invalid coefficient scale');
    check(view.getUint32(20, true) === crc(bytes), 'checksum mismatch');
    const contexts = 12 * (degree + 2) + 8;
    let at = HEADER + Math.ceil(contexts / 8);
    check(at <= bytes.length, 'missing statistics');
    const tables = Array(contexts);
    const used = (c) => bytes[HEADER + (c >> 3)] & (128 >> (c & 7));
    let count = 0;
    for (let c = 0; c < contexts; c++) if (used(c)) count++;
    const escapes = view.getUint32(12, true),
        size = view.getUint32(16, true);
    check(count && at + 3 * count + escapes + size === bytes.length, 'invalid section lengths');
    check(size >= 4 * lanes && !(size % 2), 'invalid symbol length');
    for (let c = 0; c < contexts; c++)
        if (used(c)) {
            tables[c] = distribution(bytes[at], bytes[at + 1], bytes[at + 2]);
            at += 3;
        }
    let escapeAt = at;
    const escapeEnd = at + escapes;
    at = escapeEnd;
    const states = new Uint32Array(lanes);
    for (let i = 0; i < lanes; i++, at += 4) states[i] = view.getUint32(at, true);
    function next(context, index) {
        const table = tables[context];
        check(table, 'missing symbol model');
        const { freq, start } = table,
            lane = index % lanes,
            x = states[lane],
            slot = x & (MASS - 1);
        let s = 0,
            end = 63;
        while (end > s + 1) {
            const mid = (end + s) >> 1;
            if (start[mid] <= slot) s = mid;
            else end = mid;
        }
        let state = freq[s] * (x >>> 14) + slot - start[s];
        if (state < START) {
            check(at + 2 <= bytes.length, 'missing symbol word');
            state = state * START + view.getUint16(at, true);
            at += 2;
        }
        states[lane] = state;
        const value = s - LIMIT;
        if (Math.abs(value) < LIMIT) return value;
        let magnitude = LIMIT;
        for (let shift = 0; shift < 42; shift += 7) {
            check(escapeAt < escapeEnd, 'truncated escape');
            const b = bytes[escapeAt++];
            magnitude += (b & 127) * 2 ** shift;
            if (b < 128) return Math.sign(value) * magnitude;
        }
        check(false, 'oversized escape');
    }
    function finish() {
        check(
            at === bytes.length && escapeAt === escapeEnd && states.every((x) => x === START),
            'invalid stream ending'
        );
    }
    return { degree, step, growth, next, finish };
}

// Both directions traverse the same breadth-first groups. In write mode
// next records a proposed integer. In read mode only the stream supplies it.
function traverse(space, step, growth, next, capacity, root) {
    const { terms, degree, shell, restrictions } = space;
    const coeff = root ? null : new Float32Array(terms * capacity);
    const link = root ? null : new Int32Array(capacity).fill(-1);
    let nodes = root ? [root] : null,
        first = 0,
        n = 1;
    let previous, above, inherited, parents;
    for (let depth = 0; depth <= 10; depth++) {
        check(first + n <= capacity, 'tree exceeds the coefficient limit');
        const built = new Float64Array(n * terms);
        const fine = new Uint8Array(n),
            parent = new Uint32Array(n),
            own = new Float64Array(n);
        for (let m = 0; m < n; m++) {
            const up = depth ? parents[m >> 3] : 0;
            const prior = depth ? inherited[up] : 0;
            const f = next(12 * (degree + 2) + prior, m, nodes?.[m].fine);
            check(f >= 0 && f <= 7, 'invalid precision');
            fine[m] = f;
            parent[m] = Math.min(ROOT, Math.floor((depth ? above[up] : ROOT) * 2 ** (f - prior)));
            if (depth) {
                const entries = restrictions[m & 7];
                for (let k = 0; k < entries.length; k += 3) {
                    built[m * terms + entries[k + 1]] += previous[up * terms + entries[k]] * entries[k + 2];
                }
            }
        }
        const base = step * 2 ** (growth * depth);
        for (let d = 0; d <= degree; d++) {
            let index = 0;
            for (let m = 0; m < n; m++) {
                const near = d ? Math.floor((parent[m] + 3 * own[m]) / 2) : parent[m];
                const context = 12 * (1 + d) + activity(near),
                    unit = base / (1 << fine[m]);
                for (let i = shell[d]; i < shell[d + 1]; i++) {
                    const k = m * terms + i;
                    const proposed = nodes ? Math.round((nodes[m].exact[i] - built[k]) / unit) : 0;
                    const q = next(context, index++, proposed);
                    built[k] += q * unit;
                    own[m] += Math.abs(q);
                }
            }
        }
        if (coeff) {
            coeff.set(built, first * terms);
            for (let k = first * terms; k < (first + n) * terms; k++)
                check(Number.isFinite(coeff[k]), 'coefficient out of range');
        }
        const split = [],
            children = [];
        if (depth < 10)
            for (let m = 0; m < n; m++) {
                const flag = next(activity(own[m]), m, nodes?.[m].children ? 1 : 0);
                check(flag === 0 || flag === 1, 'invalid split flag');
                if (flag) {
                    if (link) link[first + m] = first + n + 8 * split.length;
                    if (nodes) children.push(...nodes[m].children);
                    split.push(m);
                }
            }
        if (!split.length) break;
        previous = built;
        inherited = fine;
        above = own;
        parents = split;
        first += n;
        n = split.length * 8;
        if (nodes) nodes = children;
    }
    return { link, coeff };
}

export function encode(root, degree, limit = MAX_BYTES) {
    const space = polynomialSpace(degree);
    // Keep the fitted tree fixed. Only change precision if the packed
    // residuals for a complex input would overflow the file budget.
    for (let step = INITIAL_STEP; step <= 1; step *= 2) {
        const stream = writer(degree);
        traverse(space, step, 0, stream.next, Math.floor((16 * limit + 4095) / space.terms), root);
        const bytes = stream.finish(step);
        if (bytes.length <= limit) return bytes;
    }
    throw Error('Cannot fit this field in 64 KiB.');
}

export function decode(bytes) {
    const stream = reader(bytes);
    const space = polynomialSpace(stream.degree);
    const { terms, powers, degree } = space;
    const capacity = Math.floor((16 * bytes.length + 4095) / terms);
    const { link, coeff } = traverse(space, stream.step, stream.growth, stream.next, capacity);
    stream.finish();
    const basis = Array.from({ length: 3 }, () => new Float64Array(degree + 1));
    return (x, y, z) => {
        let node = 0;
        while (link[node] >= 0) {
            node = link[node] + 4 * (x >= 0) + 2 * (y >= 0) + (z >= 0);
            x = 2 * x - (x >= 0 ? 1 : -1);
            y = 2 * y - (y >= 0 ? 1 : -1);
            z = 2 * z - (z >= 0 ? 1 : -1);
        }
        for (let j = 0; j < 3; j++) {
            const t = basis[j];
            t[0] = 1;
            t[1] = j === 0 ? x : j === 1 ? y : z;
            for (let k = 2; k <= degree; k++) t[k] = 2 * t[1] * t[k - 1] - t[k - 2];
        }
        let result = 0;
        for (let i = 0; i < terms; i++) {
            const p = powers[i];
            result += coeff[node * terms + i] * basis[0][p[0]] * basis[1][p[1]] * basis[2][p[2]];
        }
        return result;
    };
}
