import { DETAIL } from './surface.js';
import { renderer } from './render.js';
import { STEPS } from './network.js';

const $ = (id) => document.getElementById(id);
const canvas = $('view'),
    train = $('train'),
    scrub = $('scrub'),
    replay = $('replay');
const choices = [...$('choices').children];
const main = document.querySelector('main');
// Match the complete stream, including its header. A name or checksum alone
// cannot establish that a file is the same fit. Never persist the source mesh.
const sources = [];
function match(bytes) {
    return sources.find(
        (entry) => entry.bytes.length === bytes.length && entry.bytes.every((v, i) => bytes[i] === v)
    );
}
let fineShape, fineNetwork, fineFit, transform, exporting;
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const about = document.querySelector('dialog');
$('about').onclick = () => about.showModal();
about.onclick = (e) => {
    if (e.target !== about) return;
    const box = about.getBoundingClientRect();
    if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom)
        about.close();
};
const useGPU = new URLSearchParams(location.search).get('gpu') === '1';
let engine, worker, fieldWorker, backend, frames, shape, fit, current, selected, file;
let mode = 'loading',
    opened = false,
    fieldFailed = false,
    ready = false,
    heat = false,
    spin = false,
    pointer,
    yaw = 0,
    pitch = 0,
    last,
    timer;
const pressed = (button, on) => button.setAttribute('aria-pressed', on);
const warn = (message) => {
    $('alert').hidden = !message;
    $('alert').textContent = message;
};
function initView() {
    try {
        engine = renderer(
            canvas,
            ['original', 'network', 'adaptive'].map((name) => document.querySelector('.' + name + ' .slot'))
        );
    } catch (e) {
        warn(e.message);
    }
}
function draw() {
    const frame = frames[current];
    // Swap both predictions at once, including when scrubbing into or out
    // of the last frame. Error colours must match the source vertex count.
    const detailed = frame?.step === STEPS && fineNetwork && fineShape && fineFit;
    const views = detailed ? [fineShape, fineNetwork, fineFit] : [shape, frame, fit];
    const resolution = String(views[2]?.model.n || '');
    if (main.dataset.resolution !== resolution) main.dataset.resolution = resolution;
    engine?.draw(views, yaw, pitch, heat, selected === 0 ? -0.13 : 0);
}
function resetView() {
    yaw = [0.19, 0.38, 0.28, 0.27, 0.6, 0.34][selected];
    pitch = [0.17, 0.5, 0.3, 0.49, 0.41, 0.28][selected];
    draw();
}

function metrics(id, frame) {
    const percent = frame && (100 * frame.rms) / shape.span;
    $(id + '-error').textContent = frame
        ? percent.toFixed(2) + '% error'
        : mode === 'failed' || (id === 'fit' && fieldFailed)
          ? 'Unavailable'
          : 'Fitting…';
    $(id + '-size').textContent = frame ? Math.round(frame.bytes.byteLength / 1024) + ' KiB' : '';
}

function label(button, text) {
    button.querySelector('span').textContent = text;
    button.setAttribute('aria-label', text);
    button.title = text;
}
function update() {
    $('save').hidden = opened || !fit;
    $('downloads').hidden = !fit;
    $('export').disabled = !fineFit || exporting || fieldFailed || !fineFit.model.faces.length;
    $('coordinates').textContent = transform ? 'Original coordinates' : 'Normalized coordinates';
    if (opened) {
        $('fit-error').textContent = fit ? fit.size.toLocaleString('en-US') + ' bytes' : '';
        $('fit-size').textContent = '';
        $('numbers').textContent = '';
        $('bytes').textContent = fit ? 'The saved file uses ' + $('fit-error').textContent + '.' : '';
        $('status').textContent = fit ? 'Opened' : mode === 'failed' ? 'Stopped' : 'Opening';
        draw();
        return;
    }
    const frame = frames[current],
        finished = frames.at(-1)?.step === STEPS;
    const playing = mode === 'replay',
        active = playing || mode === 'run';
    train.disabled = !ready;
    if (!ready) label(train, mode === 'failed' ? 'Stopped' : 'Loading…');
    else if (active) label(train, 'Pause');
    else if (finished) label(train, 'Train again');
    else label(train, frames.length > 1 ? 'Resume' : 'Start training');
    train.classList.toggle('pause', active);
    train.classList.toggle('initial', ready && !active && frames.length === 1);
    $('restart').disabled = mode === 'loading' || finished;
    $('restart').hidden = finished;
    replay.disabled = frames.length < 2 || playing;
    label(replay, mode === 'paused' && current < frames.length - 1 ? 'Play from here' : 'Replay');
    scrub.disabled = frames.length < 2;
    scrub.max = STEPS;
    scrub.value = frame?.step || 0;
    scrub.style.setProperty('--progress', (100 * scrub.value) / STEPS + '%');
    const steps = 'Step ' + scrub.value + ' / ' + STEPS;
    scrub.setAttribute('aria-valuetext', steps);
    scrub.title = steps;
    $('elapsed').textContent = ((frame?.elapsed || 0) / 1000).toFixed(1) + ' s';
    const state = {
        idle: 'Ready',
        run: 'Training',
        paused: 'Paused',
        replay: 'Replay',
        done: (fineNetwork && fineFit) || fieldFailed ? 'Complete' : 'Refining…',
        failed: 'Stopped',
        loading: 'Preparing',
    };
    const status = backend === 'CPU' ? state[mode] + ' · CPU' : state[mode];
    if ($('status').textContent !== status) $('status').textContent = status;
    metrics('nn', frame);
    metrics('fit', fit);
    $('steps').textContent = steps;
    $('numbers').textContent =
        frame && fit
            ? `The original spans ${shape.span.toFixed(4)} units. The network’s RMS error is ${frame.rms.toFixed(6)} units. The adaptive fit’s is ${fit.rms.toFixed(6)} units.`
            : '';
    $('bytes').textContent =
        frame && fit
            ? `The network uses ${frame.bytes.length.toLocaleString('en-US')} bytes. The adaptive fit uses ${fit.bytes.length.toLocaleString('en-US')} bytes. Both sizes include the model headers.`
            : '';
    draw();
}

function pause() {
    clearTimeout(timer);
    worker.postMessage({ type: 'run', running: false });
    mode = 'paused';
}
function play() {
    const resume = mode === 'paused' && current < frames.length - 1;
    pause();
    mode = 'replay';
    if (!resume) current = 0;
    function next() {
        update();
        if (current === frames.length - 1) {
            mode = frames[current].step === STEPS ? 'done' : 'paused';
            update();
        } else {
            const delay = frames[current + 1].elapsed - frames[current].elapsed;
            timer = setTimeout(
                () => {
                    current++;
                    next();
                },
                Math.max(50, delay)
            );
        }
    }
    next();
}
function start() {
    current = frames.length - 1;
    mode = 'run';
    fieldWorker?.postMessage({ type: 'train' });
    worker.postMessage({ type: 'run', running: true });
    update();
}
function choose(index, mesh, auto = false) {
    clearTimeout(timer);
    worker?.terminate();
    fieldWorker?.terminate();
    worker = fieldWorker = null;
    fieldFailed = false;
    opened = !!mesh && /\.ngac$/i.test(mesh.name);
    main.classList.toggle('opened', opened);
    if (opened) $('rotate').before($('downloads'));
    else document.querySelector('.adaptive figcaption').append($('downloads'));
    fineShape = fineNetwork = fineFit = transform = null;
    exporting = false;
    $('filename').textContent = opened ? mesh.name : '';
    canvas.setAttribute(
        'aria-label',
        (opened ? 'Saved surface. ' : 'Three linked surfaces. ') +
            'Drag or use the arrow keys to rotate. Home resets the view.'
    );
    if (opened) setHeat(false);
    selected = index;
    file = mesh;
    mode = 'loading';
    current = 0;
    frames = [];
    shape = fit = backend = null;
    ready = false;
    if (engine) warn('');
    choices.forEach((b, i) => pressed(b, i === selected));
    $('source').textContent = file ? 'Local mesh' : choices[index].title;
    resetView();
    update();
    function fail(message) {
        ready = false;
        mode = 'failed';
        warn(message);
        update();
    }
    function fieldJob(input) {
        const job = (fieldWorker = new Worker('./field-worker.js', { type: 'module' }));
        function fieldFailure(message) {
            if (job !== fieldWorker) return;
            job.terminate();
            fieldFailed = true;
            if (opened) fail(message);
            else {
                warn(message);
                update();
            }
        }
        job.onerror = () => fieldFailure('Could not load the adaptive field.');
        job.onmessage = ({ data }) => {
            if (job !== fieldWorker) return;
            if (data.type === 'failed') return fieldFailure(data.message);
            switch (data.type) {
                case 'fit':
                    fit = data;
                    if (transform) {
                        const entry = match(data.bytes);
                        if (entry) entry.transform = transform;
                        else sources.push({ bytes: data.bytes, transform });
                    }
                    break;
                case 'opened':
                    fit = fineFit = data;
                    transform = match(data.bytes)?.transform;
                    break;
                case 'detail':
                    fineFit = data;
                    if (fineShape) fineFit.heat = fit.heat;
                    break;
                case 'original':
                    fineShape = { model: data.model, span: shape.span };
                    fineFit.heat = data.heat;
                    worker.postMessage({ type: 'reference', reference: data.reference }, [
                        data.reference.buffer,
                    ]);
                    break;
                case 'stl':
                    exporting = false;
                    if (data.message) warn(data.message);
                    else
                        download(
                            data.bytes,
                            (file?.name.replace(/\.[^.]*$/, '') ||
                                choices[selected].dataset.shape.toLowerCase()) + '.stl'
                        );
                    break;
            }
            update();
        };
        job.postMessage(input);
    }
    if (opened) return fieldJob({ type: 'open', file: mesh });
    const trainer = (worker = new Worker('./worker.js', { type: 'module' }));
    trainer.onerror = () => {
        if (trainer === worker)
            fail('Could not load the trainer. Open the page over HTTP or HTTPS and try again.');
    };
    trainer.onmessage = ({ data }) => {
        if (trainer !== worker) return;
        switch (data.type) {
            case 'failed':
                return fail(data.message);
            case 'shape':
                shape = data;
                transform = data.transform;
                if (shape.model.n === DETAIL) fineShape = shape;
                break;
            case 'refined':
                fineNetwork = data;
                break;
            case 'encode':
                return fieldJob(data);
            case 'frame':
                frames.push(data);
                if (mode === 'run') {
                    current = frames.length - 1;
                    if (data.step === STEPS) mode = 'done';
                }
                break;
            case 'ready':
                ready = true;
                backend = data.backend;
                mode = 'idle';
                if (auto) return start();
                break;
            case 'backend':
                backend = data.backend;
                warn(data.warning);
                break;
        }
        update();
    };
    worker.postMessage({ type: 'init', name: choices[index].dataset.shape, file, useGPU });
}
function download(bytes, name) {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([bytes], { type: 'application/octet-stream' }));
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}
$('save').onclick = () =>
    download(fit.bytes, (choices[selected].dataset.shape?.toLowerCase() || 'mesh') + '.ngac');
$('export').onclick = () => {
    exporting = true;
    $('export').disabled = true;
    fieldWorker.postMessage({ type: 'export', transform });
};
choices.slice(0, -1).forEach((b, i) => (b.onclick = () => choose(i)));
$('upload').onclick = () => $('file').click();
$('file').onchange = () => {
    if ($('file').files.length) choose(5, $('file').files[0]);
    $('file').value = '';
};
window.ondragover = (e) => {
    e.preventDefault();
    document.body.classList.add('drop');
};
window.ondragleave = () => document.body.classList.remove('drop');
window.ondrop = (e) => {
    e.preventDefault();
    document.body.classList.remove('drop');
    if (e.dataTransfer.files.length) choose(5, e.dataTransfer.files[0]);
};
train.onclick = () => {
    if (mode === 'run' || mode === 'replay') {
        pause();
        update();
    } else if (frames.at(-1).step === STEPS) choose(selected, file, true);
    else start();
};
$('restart').onclick = () => choose(selected, file, true);
replay.onclick = play;
scrub.oninput = () => {
    pause();
    current = frames.reduce(
        (best, frame, i) =>
            Math.abs(frame.step - scrub.value) < Math.abs(frames[best].step - scrub.value) ? i : best,
        0
    );
    update();
};
scrub.onkeydown = (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
    e.preventDefault();
    pause();
    const delta = ['ArrowLeft', 'ArrowDown'].includes(e.key) ? -1 : 1;
    current = Math.min(frames.length - 1, Math.max(0, current + delta));
    update();
};
function setHeat(on) {
    heat = on;
    $('errors').setAttribute('aria-checked', heat);
    $('legend').hidden = !heat;
}
$('errors').onclick = () => {
    setHeat(!heat);
    draw();
};

function animate(now) {
    if (!spin) return;
    if (now - last >= 33) {
        yaw += Math.min(100, now - last) * 0.00038;
        last = now;
        draw();
    }
    requestAnimationFrame(animate);
}
function rotate(on) {
    if (spin === on) return;
    spin = on;
    pressed($('rotate'), on);
    if (on) {
        last = performance.now();
        requestAnimationFrame(animate);
    }
}
$('rotate').onclick = () => rotate(!spin);
motion.onchange = () => {
    if (motion.matches) rotate(false);
};
canvas.onpointerdown = (e) => {
    rotate(false);
    pointer = e;
    canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
    if (e.pointerId !== pointer?.pointerId) return;
    yaw += (e.clientX - pointer.clientX) * 0.012;
    pitch += (e.clientY - pointer.clientY) * 0.012;
    pointer = e;
    draw();
};
canvas.onlostpointercapture = () => (pointer = null);
canvas.onkeydown = (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home'].includes(e.key)) return;
    e.preventDefault();
    rotate(false);
    if (e.key === 'Home') return resetView();
    yaw += (Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft')) * 0.12;
    pitch += (Number(e.key === 'ArrowDown') - Number(e.key === 'ArrowUp')) * 0.12;
    draw();
};
canvas.onwebglcontextlost = (e) => {
    e.preventDefault();
    engine = null;
};
canvas.onwebglcontextrestored = () => {
    initView();
    draw();
};
const layout = new ResizeObserver(() => {
    engine?.resize();
    draw();
});
layout.observe(canvas);
for (const slot of document.querySelectorAll('figure,.slot')) layout.observe(slot);
initView();
choose(0);
