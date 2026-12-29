const $ = selector => document.querySelector(selector);
const theme = matchMedia('(prefers-color-scheme: dark)');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const root = document.documentElement;
function systemTheme() {
    root.dataset.theme = theme.matches ? 'dark' : 'light';
}
systemTheme();
theme.onchange = systemTheme;
$('#theme').onclick = () => {
    root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
};

const canvas = $('#view');
const names = ['Original', 'Global polynomial', 'Adaptive polynomial', 'Neural network'];
const choices = [...$('#shapes').children];
const cut = $('#cut');
const play = $('#play');
let engine, current, rects, pointer, frame, last, ready;
let visible = true;
let spin = !motion.matches;
const view = {};
// Position of the bend from test_gap_witness along the local y axis.
const bend = -.262378998269388;
const bridgeStep = () => Math.round(500*(1+bend / fields.examples[0].half[1]));

function describe(index) {
    const {models, dims, size} = fields.examples[index];
    const gap = dims.at(-1);
    const heading = ['Two plates', 'Narrow gap', 'Two spheres'][index];
    $('h1').textContent = heading + ' · Field cutaways';
    document.title = heading + ' · Neural Geometry';
    $('.lead').textContent = '64 KiB per model · Gap ' + Number(gap.toFixed(3)) + ' · ' + [
        'Global RMS ' + models[0].rms.toFixed(4),
        'Exact checks found two bridges',
        '65,536 uniform test points'
    ][index];
    $('#finding').textContent = [
        'The global polynomial joins the plates. The adaptive fit keeps 74% of the gap open. The network shows a bridge on the grid despite its lower RMS error.',
        'Both polynomial fits join the plates. The display grid misses the adaptive bridge. The network also shows a bridge on the grid.',
        'Both polynomial fits keep the spheres apart. The widest empty bands measure about 0.11857 and 0.11879 units, respectively. The network gap is open on the grid.'
    ][index];
    if (index === 1) {
        const link = document.createElement('a');
        link.href = '#repair';
        link.textContent = 'See the repair';
        $('#finding').append(' ', link);
    }
    $('#sizes').textContent = 'For this shape the global polynomial uses ' + models[0].bytes.toLocaleString('en-US') +
        ' bytes, the adaptive fit ' + models[1].bytes.toLocaleString('en-US') + ' and the network ' +
        models[2].bytes.toLocaleString('en-US') + ', including metadata. The display grids are ' + size.join(' × ') + ' samples each.';
    $('#figures').replaceChildren(...names.map((name,i) => {
        const figure = document.createElement('figure');
        const model = models[i-1];
        // fields.js retains the inconclusive 150,000-cell result. The stored
        // narrow adaptive field now has an independent negative-tube proof.
        const status = index === 1 && i === 2 ? 'closed' : model?.gap ?? 'open';
        const verdict = {open:'Gap open',closed:'Gap closed',undecided:'Undecided'}[status];
        const proof = status === 'closed' ? 'Exact path' : 'Exact separation';
        const evidence = ['Original shape', proof, proof, 'Grid test'][i];
        const error = model ? 'RMS ' + model.rms.toFixed(4) : 'Width ' + Number(gap.toFixed(3));
        figure.innerHTML = `<div class="scene"></div><figcaption><h3>${name}</h3>
          <div class="metrics"><b class="${status}" title="${evidence}">${verdict}</b><span>${error}</span></div></figcaption>`;
        return figure;
    }));
    $('#slice').textContent = index ? 'Centre cut' : 'Through bridge';
    choices.forEach((b,i) => b.setAttribute('aria-pressed',i === index));
}

function stills() {
    engine = null;
    cancelAnimationFrame(frame);
    document.body.classList.add('static');
    $('#fallback').hidden = false;
    document.querySelectorAll('.scene').forEach((scene,i) => {
        const image = new Image();
        image.alt = names[i] + ', centre cut';
        image.src = 'stills/' + ['plates','narrow','spheres'][current] + '-' + i + '.png';
        scene.replaceChildren(image);
    });
}

function layout() {
    if (!engine) return;
    const bounds = canvas.getBoundingClientRect();
    const scale = Math.min(2, Math.max(1.7, devicePixelRatio));
    canvas.width = Math.round(bounds.width * scale);
    canvas.height = Math.round(bounds.height * scale);
    rects = [...document.querySelectorAll('.scene')].map(scene => {
        const r = scene.getBoundingClientRect();
        return [r.left-bounds.left,bounds.bottom-r.bottom,r.width,r.height].map(x => Math.round(x*scale));
    });
    render();
}

function render() {
    if (!ready || !engine) return;
    const {half, dims} = fields.examples[current];
    // The slider midpoint always passes through the shape origin.
    if (cut.value <= 500) view.cut = half[1] * (cut.value/500-1);
    else view.cut = (half[1]-.065) * (cut.value/500-1);
    if (current === 0 && Number(cut.value) === bridgeStep()) view.cut = bend;
    cut.setAttribute('aria-valuetext', cut.value === '0' ? 'Whole shape' :
        cut.value === '500' ? 'Centre' : view.cut.toFixed(3) + ' units from centre');
    // Fit the projected height too, including when looking down on a rotated plate.
    const tilt = Math.abs(Math.sin(view.pitch));
    const aspect = rects[0][2] / rects[0][3];
    const depth = Math.abs(Math.sin(view.yaw))*dims[0] + Math.abs(Math.cos(view.yaw))*dims[1];
    const height = dims.length === 3
        ? Math.max(...dims.slice(0,2)) + (Math.max(dims[0],dims[1])+dims[2]/2)*Math.abs(Math.sin(view.yaw))*tilt
        : (2*dims[2]+dims[3]/2)*Math.cos(view.pitch) + depth*tilt;
    view.zoom = Math.max(dims.length === 3 ? .67 : .59, (height+.035)*aspect);
    engine.draw(rects,view);
}

function animate(time) {
    if (last === undefined) last = time;
    if (time-last >= 40) {
        view.phase += Math.min(time-last,100)*.00038;
        view.yaw = view.base + .55*Math.sin(view.phase);
        last = time;
        render();
    }
    frame = requestAnimationFrame(animate);
}

function setSpin(enabled) {
    cancelAnimationFrame(frame);
    spin = enabled;
    const text = spin ? 'Pause' : 'Rotate';
    play.setAttribute('aria-label', spin ? 'Pause rotation' : 'Start rotation');
    play.title = text;
    play.querySelector('span').textContent = text;
    play.querySelector('path').setAttribute('d',spin ? 'M7 4v12m6-12v12' : 'M6 4l9 6-9 6z');
    if (spin && engine && ready && visible) {
        last = undefined;
        frame = requestAnimationFrame(animate);
    }
}

function reset() {
    Object.assign(view,{base:0, yaw:.46, pitch:.135, phase:Math.asin(.46/.55)});
    cut.value = 500;
    render();
}

async function choose(index) {
    current = index;
    ready = false;
    describe(index);
    reset();
    if (!engine) return stills();
    try {
        const example = fields.examples[index];
        const arrays = await Promise.all(example.models.map(unpack));
        if (current !== index || !engine) return;
        engine.upload(example,arrays);
        ready = true;
        layout();
        setSpin(spin);
    } catch {
        stills();
    }
}

choices.forEach((b,i) => b.onclick = () => choose(i));
play.onclick = () => {
    if (!spin) { view.base = view.yaw; view.phase = 0; }
    setSpin(!spin);
};
motion.onchange = () => { if (motion.matches) setSpin(false); };
$('#reset').onclick = () => { setSpin(false); reset(); };
$('#whole').onclick = () => { setSpin(false); cut.value = 0; render(); };
$('#slice').onclick = () => {
    setSpin(false);
    reset();
    if (!current) {
        cut.value = bridgeStep();
        view.pitch = .075;
        view.yaw = 0;
    }
    render();
};
cut.oninput = () => { setSpin(false); render(); };

function rotate(dx,dy) {
    setSpin(false);
    view.yaw += dx;
    view.pitch = Math.max(-1.5, Math.min(1.5,view.pitch+dy));
    render();
}
canvas.onpointerdown = e => {
    if (!e.isPrimary) return;
    canvas.setPointerCapture(e.pointerId);
    pointer = e;
    setSpin(false);
};
canvas.onlostpointercapture = () => { pointer = null; };
canvas.onpointermove = e => {
    if (!pointer || e.pointerId !== pointer.pointerId) return;
    rotate((pointer.clientX-e.clientX)*.012,(e.clientY-pointer.clientY)*.012);
    pointer = e;
};
canvas.onkeydown = e => {
    const step = {ArrowLeft:[.1,0],ArrowRight:[-.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[e.key];
    if (step) rotate(...step);
    else if (e.key === 'Home') $('#reset').click();
    else return;
    e.preventDefault();
};
canvas.addEventListener('webglcontextlost', stills);
try { engine = renderer(canvas); } catch { engine = null; }
new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    setSpin(spin);
}).observe(canvas);
new ResizeObserver(layout).observe(canvas);
choose(0);
