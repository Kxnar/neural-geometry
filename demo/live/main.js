import { renderer } from './render.js';
import { STEPS } from './network.js';

const $ = (id) => document.getElementById(id);
const canvas = $('view'),
    train = $('train'),
    scrub = $('scrub'),
    replay = $('replay');
const choices = [...$('choices').children];
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const names = ['a trefoil knot', 'two links', 'a spring', 'a bloom', 'a drilled block', 'your mesh'];
const caption = $('caption').textContent;
const useGPU = new URLSearchParams(location.search).get('gpu') === '1';
let engine, worker, backend, frames, shape, fit, current, selected, file;
let mode = 'loading',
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
        engine = renderer(canvas, [...document.querySelectorAll('.slot')]);
    } catch (e) {
        warn(e.message);
    }
}
function draw() {
    engine?.draw([shape, frames[current], fit], yaw, pitch, heat);
}
function resetView() {
    yaw = [0.19, 0.38, 0.28, 0.27, 0.6, 0.34][selected];
    pitch = [0.17, 0.5, 0.3, 0.49, 0.41, 0.28][selected];
    draw();
}

function metrics(id, frame) {
    $(id + '-error').textContent = frame ? 'RMS ' + frame.rms.toFixed(5) : 'Fitting…';
    $(id + '-size').textContent = frame ? frame.bytes.byteLength.toLocaleString('en-US') + ' B' : '';
}
function update() {
    const frame = frames[current],
        finished = frames.at(-1)?.step === STEPS;
    const playing = mode === 'replay',
        active = playing || mode === 'run';
    train.disabled = !ready;
    if (!ready) train.textContent = mode === 'failed' ? 'Stopped' : 'Loading…';
    else if (active) train.textContent = 'Pause';
    else if (finished) train.textContent = 'Train again';
    else train.textContent = frames.length > 1 ? 'Resume' : 'Start training';
    train.classList.toggle('pause', active);
    $('restart').disabled = mode === 'loading' || finished;
    $('restart').hidden = finished;
    replay.disabled = frames.length < 2 || playing;
    replay.textContent = mode === 'paused' && current < frames.length - 1 ? 'Play from here' : 'Replay';
    scrub.disabled = frames.length < 2;
    scrub.max = STEPS;
    scrub.value = frame?.step || 0;
    scrub.setAttribute('aria-valuetext', 'Step ' + scrub.value);
    $('steps').textContent = 'Step ' + scrub.value + ' / ' + STEPS;
    $('elapsed').textContent = ((frame?.elapsed || 0) / 1000).toFixed(1) + ' s';
    const state = {
        idle: 'Ready',
        run: 'Training',
        paused: 'Paused',
        replay: 'Replay',
        done: 'Complete',
        failed: 'Stopped',
        loading: 'Preparing',
    };
    const status = backend === 'CPU' ? state[mode] + ' · CPU' : state[mode];
    if ($('status').textContent !== status) $('status').textContent = status;
    metrics('nn', frame);
    metrics('fit', fit);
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
    worker.postMessage({ type: 'run', running: true });
    update();
}
function choose(index, mesh, auto = false) {
    clearTimeout(timer);
    worker?.terminate();
    selected = index;
    file = mesh;
    mode = 'loading';
    current = 0;
    frames = [];
    shape = fit = backend = null;
    ready = false;
    if (engine) warn('');
    choices.forEach((b, i) => pressed(b, i === selected));
    $('name').textContent = names[selected];
    $('source').textContent = file ? 'Local mesh' : 'Formula';
    resetView();
    update();
    worker = new Worker('./worker.js', { type: 'module' });
    function fail(message) {
        ready = false;
        mode = 'failed';
        warn(message);
        update();
    }
    worker.onerror = () =>
        fail('Could not load the trainer. Open the page over HTTP or HTTPS and try again.');
    worker.onmessage = ({ data }) => {
        switch (data.type) {
            case 'failed':
                return fail(data.message);
            case 'shape':
                shape = data;
                break;
            case 'fit':
                fit = data;
                break;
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
    worker.postMessage({ type: 'init', name: choices[index].textContent.trim(), file, useGPU });
}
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
function errors(on) {
    heat = on;
    pressed($('normal'), !on);
    pressed($('errors'), on);
    $('legend').hidden = !on;
    $('caption').textContent = on
        ? 'Colour shows absolute error on the original surface. Blue is close. Red means a miss of 0.04 units or more. RMS still uses all 4,096 test points.'
        : caption;
    draw();
}
$('errors').onclick = () => errors(true);
$('normal').onclick = () => errors(false);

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
new ResizeObserver(() => {
    engine?.resize();
    draw();
}).observe(canvas);
initView();
choose(0);
