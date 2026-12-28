// The fitter and file viewer never block the training loop or the UI.
import { decode, MAX_BYTES } from './ngac.js';
import { allocate } from './adaptive.js';
import { formulas, mesh } from './shapes.js';
import { buffers, detail, evaluate, lattice, stl, surface, surfacePoints } from './surface.js';

let triangles, startTraining;
const training = new Promise((resolve) => (startTraining = resolve));
async function sendDetail(field, info) {
    const start = performance.now();
    const model = await detail((points) => evaluate(points, field));
    if (info.type === 'opened' && !model.faces.length)
        throw Error('No surface found on the 128³ display grid.');
    // Retain only geometry for export. Transfer the grid to the renderer.
    triangles = { vertices: model.vertices, faces: model.faces };
    postMessage({ ...info, model, detailMs: performance.now() - start }, [model.values.buffer]);
}

async function load({ type, file, name, resolution, reference, test, fineSource }) {
    if (type === 'open') {
        if (file.size > MAX_BYTES) throw Error('This .ngac file is larger than 64 KiB.');
        const bytes = new Uint8Array(await file.arrayBuffer());
        await sendDetail(decode(bytes), { type: 'opened', bytes, size: bytes.length });
        return;
    }

    const sdf = file ? mesh(file.name, await file.arrayBuffer()) : formulas[name]();
    const result = allocate(sdf);
    // Both displayed grids, the score and the STL come from the saved bytes.
    const field = decode(result.bytes);
    const heatAt = (points) => evaluate(points, field).map((x, i) => Math.abs(x - points[4 * i + 3]));
    const predictions = evaluate(test, field);
    const rms = Math.sqrt(
        predictions.reduce((sum, x, i) => sum + (x - test[4 * i + 3]) ** 2, 0) / predictions.length
    );
    const model = surface(resolution, evaluate(lattice(resolution), field));
    postMessage({ type: 'fit', model, ...result, rms, heat: heatAt(reference) }, buffers(model));
    await sendDetail(field, { type: 'detail' });
    if (!fineSource) {
        // Viewing or downloading the field alone doesn't need another
        // two million source queries. Wait until training actually starts.
        await training;
        const start = performance.now();
        const original = await detail((points) => evaluate(points, sdf), true);
        const points = surfacePoints(original, sdf);
        const heat = heatAt(points);
        postMessage(
            {
                type: 'original',
                model: original,
                reference: points,
                heat,
                detailMs: performance.now() - start,
            },
            [...buffers(original), points.buffer, heat.buffer]
        );
    }
}

onmessage = ({ data }) => {
    if (data.type === 'train') startTraining();
    else if (data.type === 'export') {
        try {
            const bytes = stl(triangles, data.transform);
            postMessage({ type: 'stl', bytes }, [bytes.buffer]);
        } catch (e) {
            postMessage({ type: 'stl', message: e.message });
        }
    } else
        load(data).catch((e) =>
            postMessage({ type: 'failed', message: e.message || 'Cannot read the field.' })
        );
};
