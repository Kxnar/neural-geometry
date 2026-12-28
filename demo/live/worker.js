import { cpu, encode, samples, random, TEST, BATCH, STEPS } from './network.js';
import { gpu } from './gpu.js';
import { formulas, mesh, objectSpan } from './shapes.js';
import { lattice, evaluate, surface, surfacePoints, detail, buffers, PREVIEW, DETAIL } from './surface.js';

let sdf, network, trainGPU, reference, test, grid;
let running = false,
    busy = false,
    step = 0,
    elapsed = 0;
const rand = random(7654);
let resolution = PREVIEW;
let fineReference;

function measure(values, points) {
    let sum = 0;
    for (let i = 0; i < values.length; i++) sum += (values[i] - points[4 * i + 3]) ** 2;
    return Math.sqrt(sum / values.length);
}
function errors(values, points = reference) {
    return values.map((v, i) => Math.abs(v - points[4 * i + 3]));
}
function snapshot() {
    const bytes = encode(network.weights);
    const values = network.predict(grid);
    const model = surface(resolution, values);
    const rms = measure(network.predict(test), test);
    const heat = errors(network.predict(reference));
    return { step, bytes, model, rms, heat };
}

async function prepare({ name, file, useGPU }) {
    if (file) {
        if (file.size > 4194304) throw Error('Mesh too large. Use a file under 4 MiB.');
        sdf = mesh(file.name, await file.arrayBuffer());
    } else sdf = formulas[name]();
    const wasm = fetch('./network.wasm')
        .then((r) => r.arrayBuffer())
        .then(cpu);
    grid = lattice(resolution);
    let model = surface(resolution, evaluate(grid, sdf));
    // An even grid misses the centre plane of a thin sheet. Try an odd
    // grid for all three previews before resorting to a full source pass.
    if (!model.faces.length) {
        resolution = PREVIEW + 1;
        grid = lattice(resolution);
        model = surface(resolution, evaluate(grid, sdf));
    }
    if (!model.faces.length) model = await detail((points) => evaluate(points, sdf));
    if (!model.faces.length) throw Error('No surface visible. Try a thicker, closed mesh.');
    postMessage({ type: 'shape', model, span: objectSpan(name, sdf), transform: sdf.transform });
    reference = surfacePoints(model, sdf);
    test = samples(random(167), sdf, TEST);
    if (model.n === DETAIL) fineReference = reference;
    postMessage({ type: 'encode', name, file, resolution, reference, test, fineSource: !!fineReference });
    network = await wasm;
    postMessage({ type: 'frame', ...snapshot(), elapsed: 0 });
    if (useGPU && navigator.gpu) {
        try {
            const adapter = await navigator.gpu.requestAdapter();
            if (adapter) {
                trainGPU = await gpu(network.weights, adapter);
            }
        } catch {
            /* CPU is ready even if pipeline creation fails. */
        }
    }
    postMessage({ type: 'ready', backend: trainGPU ? 'WebGPU' : 'CPU' });
}

// Only the final snapshot needs another prediction pass. Running this on
// the trainer keeps the same weights, including after WebGPU device loss.
async function finish() {
    if (step !== STEPS || !fineReference) return;
    const start = performance.now();
    const model = await detail(network.predict);
    const heat = errors(network.predict(fineReference), fineReference);
    postMessage({ type: 'refined', model, heat, detailMs: performance.now() - start }, [
        ...buffers(model),
        heat.buffer,
    ]);
}

async function advance() {
    if (busy || !running || step >= STEPS) return;
    busy = true;
    const start = performance.now();
    // Sample early changes more often. Save the actual prediction, not a
    // tween between two surfaces. Each chunk is interruptible at a frame.
    const count = Math.min(STEPS - step, step < 8 ? 2 : step < 48 ? 4 : step < 128 ? 8 : 16);
    const batch = samples(rand, sdf, BATCH * count);
    if (trainGPU) {
        try {
            await trainGPU(batch, step + 1);
        } catch {
            trainGPU = null;
            postMessage({
                type: 'backend',
                backend: 'CPU',
                warning: 'Continuing on CPU with fresh Adam moments.',
            });
        }
    }
    if (!trainGPU)
        for (let i = 0; i < count; i++) {
            network.train(batch.subarray(4 * BATCH * i, 4 * BATCH * (i + 1)), step + 1 + i);
        }
    step += count;
    const frame = snapshot();
    elapsed += performance.now() - start;
    postMessage({ type: 'frame', ...frame, elapsed });
    busy = false;
    if (step === STEPS) await finish();
    else setTimeout(() => advance().catch(fail), 0);
}

function fail(e) {
    running = false;
    postMessage({ type: 'failed', message: e.message || 'Could not fit this shape.' });
}
onmessage = ({ data }) => {
    if (data.type === 'reference') {
        fineReference = data.reference;
        finish().catch(fail);
    }
    if (data.type === 'init') prepare(data).catch(fail);
    if (data.type === 'run') {
        running = data.running;
        advance().catch(fail);
    }
};
