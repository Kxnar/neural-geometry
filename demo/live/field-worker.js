// Keep packing, file validation and surface extraction off the UI and trainer.
import { encode, decode, MAX_BYTES } from './ngac.js';
import { evaluate, lattice, surface } from './surface.js';

async function load({ file, root, degree, reference, test, resolution = 42 }) {
    if (file && file.size > MAX_BYTES) throw Error('This .ngac file is larger than 64 KiB.');
    const start = performance.now();
    const bytes = file ? new Uint8Array(await file.arrayBuffer()) : encode(root, degree);
    const encodeMs = performance.now() - start;
    const field = decode(bytes);
    const values = evaluate(lattice(resolution), field);
    if (!values.every(Number.isFinite)) throw Error('This field has values outside the display range.');
    const model = surface(resolution, values);
    if (file) {
        if (!model.faces.length) throw Error('No surface found on the 42³ display grid.');
        postMessage({ type: 'opened', model, size: bytes.length });
        return;
    }
    // All three results come from the exact file offered for download.
    const predictions = evaluate(test, field);
    const rms = Math.sqrt(
        predictions.reduce((sum, x, i) => sum + (x - test[4 * i + 3]) ** 2, 0) / predictions.length
    );
    const heat = evaluate(reference, field).map((x, i) => Math.abs(x - reference[4 * i + 3]));
    postMessage({ type: 'fit', model, bytes, rms, heat, encodeMs });
}

onmessage = ({ data }) =>
    load(data).catch((e) =>
        postMessage({ type: 'failed', message: e.message || 'Cannot read the field.' })
    );
