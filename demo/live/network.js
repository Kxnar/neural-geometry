export const WIDTH = 124,
    BATCH = 128,
    STEPS = 768,
    TEST = 4096;
const MIDDLE = WIDTH * 4,
    BIAS = MIDDLE + WIDTH ** 2,
    OUT = BIAS + WIDTH;
export const COUNT = OUT + WIDTH + 1;

export function random(seed) {
    return () => {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        return (seed >>> 0) / 4294967296;
    };
}

export function samples(rand, sdf, count) {
    const data = new Float32Array(4 * count);
    for (let i = 0; i < data.length; i += 4) {
        for (let j = 0; j < 3; ++j) data[i + j] = rand() * 2 - 1;
        data[i + 3] = sdf(data[i], data[i + 1], data[i + 2]);
    }
    return data;
}

// Same smooth starting surface on every shape. Three cosines approximate
// a sphere. The other units span low and high frequencies. All weights train.
export function initial() {
    const w = new Float32Array(COUNT),
        rand = random(314159);
    for (let j = 0; j < WIDTH; j++) {
        const limit = j < WIDTH / 2 ? 0.1 : 1 / 3;
        for (let i = 0; i < 4; i++) w[j * 4 + i] = (2 * rand() - 1) * limit;
        for (let i = 0; i < WIDTH; i++) {
            w[MIDDLE + WIDTH * j + i] = ((2 * rand() - 1) * Math.sqrt(6 / WIDTH)) / 30;
        }
        w[BIAS + j] = (2 * rand() - 1) / Math.sqrt(WIDTH);
        w[OUT + j] = (2 * rand() - 1) * 0.001;
    }
    for (let i = 0; i < 3; i++) {
        w.fill(0, i * 4, i * 4 + 3);
        w[4 * i + i] = 1.8 / 30;
        w[4 * i + 3] = Math.PI / 60;
        w.fill(0, MIDDLE + i * WIDTH, MIDDLE + (i + 1) * WIDTH);
        w[MIDDLE + i * WIDTH + i] = 0.85 / 30;
        w[BIAS + i] = 0;
        w[OUT + i] = -0.54;
    }
    w[COUNT - 1] = 1.02;
    return w;
}

export function encode(w) {
    const data = new Uint8Array(8 + w.byteLength);
    data.set([83, 73, 78, 69, 1, WIDTH, 2, 30]);
    new Float32Array(data.buffer, 8).set(w);
    return data;
}

export function adam(step, updates = step) {
    return [
        0.00024 * (0.55 + 0.45 * Math.cos((Math.PI * step) / STEPS)),
        1 / (1 - 0.9 ** updates),
        1 / (1 - 0.999 ** updates),
    ];
}

export async function cpu(bytes) {
    const { instance } = await WebAssembly.instantiate(bytes);
    const api = instance.exports;
    const array = (addr, n) => new Float32Array(api.memory.buffer, addr.value, n);
    const weights = array(api.weights, COUNT),
        points = array(api.points, 4 * 65536);
    const gradient = array(api.gradient, COUNT),
        results = array(api.results, 65536);
    weights.set(initial());
    // Bias correction starts with the first CPU update even on device loss.
    let updates = 0;
    return {
        weights,
        gradient,
        train(data, step) {
            points.set(data);
            api.backward();
            if (step) api.adam(...adam(step, ++updates));
        },
        predict(data) {
            const n = data.length / 4;
            const out = new Float32Array(n);
            for (let i = 0; i < n; i += results.length) {
                const size = Math.min(n - i, results.length);
                points.set(data.subarray(4 * i, 4 * (i + size)));
                api.predict(size);
                out.set(results.subarray(0, size), i);
            }
            return out;
        },
    };
}
