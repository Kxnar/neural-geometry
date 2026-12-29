// Return a prefix of the proof polyline, never a chord across its bend.
// Both the preview and the travelled stroke use these same vertices.
function route(data, step, adaptive) {
    const limit = adaptive ? data.adaptiveValues.length - 2 : 2 * data.steps;
    const index = Math.min(limit, step);
    const leg = index <= data.steps ? 0 : 1;
    const t = (index - leg * data.steps) / data.steps;
    const a = data.section[leg], b = data.section[leg + 1];
    const point = a.map((x, i) => (1 - t) * x + t * b[i]);
    const path = [...data.section.slice(0, leg + 1), point];
    const value = (adaptive ? data.adaptiveValues : data.globalValues)[index];
    return {path, point, value, stopped: adaptive && step > limit};
}

// The stored affine projection on this y,z slice is c + a*y + b*z.
// The certificate covers the full cube. This overlay only illustrates it.
function slabSection(slab, left, right) {
    const [c, a, b] = slab.section;
    const edge = limit => [left, right].map(y => [y, (limit - c - a * y) / b]);
    return [...edge(slab.high), ...edge(slab.low).reverse()];
}

function initCrossing(data) {
    const slider = $('#progress');
    const follow = $('#follow');
    const total = 2 * data.steps;
    const panels = ['global', 'adaptive'].map(name => {
        const image = new Image();
        image.src = name + '-section.png';
        image.onload = draw;
        return {
            canvas: $('#' + name + '-cut'), image, adaptive: name === 'adaptive',
            state: $('#' + name + '-state'), output: $('#' + name + '-field')
        };
    });
    slider.max = total;
    slider.value = motion.matches ? total : 0;
    // prove() rounds upwards to integer units of 10^-12.
    $('#outside').textContent = '+' + data.adaptiveValues.at(-1).toFixed(5);
    $('#ceiling').textContent = String(data.bound / 1e12).replace('-', '−');
    let animation, playing = false, previous, position;

    function panel({canvas, image, adaptive, state, output}, step) {
        const {path, point, value, stopped} = route(data, step, adaptive);
        output.textContent = value.toFixed(5).replace('-', '−');
        state.textContent = stopped ? 'At edge' : step === total ? 'Reached end' : 'Inside';
        state.toggleAttribute('data-stopped', stopped);
        if (!image.naturalWidth) return;

        const w = canvas.clientWidth, h = canvas.clientHeight;
        const scale = Math.min(2, Math.max(1.5, devicePixelRatio));
        if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
            canvas.width = Math.round(w * scale);
            canvas.height = Math.round(h * scale);
        }
        const ctx = canvas.getContext('2d');
        ctx.setTransform(canvas.width/w, 0, 0, canvas.height/h, 0, 0);
        ctx.clearRect(0, 0, w, h);

        // Track the marker during the trip. Start and finish with a full view.
        // Reduced motion always keeps the camera fixed.
        const focus = motion.matches ? 0 : Math.sin(Math.PI * step / total);
        const unit = Math.min(w / .76, h / .58) * (1 + .85 * focus);
        const cx = w / 2 - point[0] * unit * focus;
        const cy = h / 2 + point[1] * unit * focus;
        const project = ([y,z]) => [cx + y * unit, cy - z * unit];
        const side = data.span * unit;
        ctx.drawImage(image, cx - side/2, cy - side/2, side, side);
        ctx.lineJoin = 'round';

        function stroke(points, width, colour, dash = []) {
            ctx.beginPath();
            points.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
            ctx.lineJoin = 'round';
            ctx.lineCap = 'round';
            ctx.setLineDash(dash);
            ctx.lineWidth = width;
            ctx.strokeStyle = colour;
            ctx.stroke();
        }

        function dot([x,y], r, colour) {
            ctx.beginPath();
            ctx.arc(x,y,r,0,2*Math.PI);
            ctx.fillStyle = colour;
            ctx.fill();
        }

        function label(text, x, y, align = 'left') {
            ctx.font = '600 ' + (h < 240 ? 11 : 13) + 'px system-ui';
            ctx.textAlign = align;
            ctx.textBaseline = 'middle';
            ctx.fillStyle = '#fff';
            ctx.lineWidth = 4;
            ctx.lineJoin = 'round';
            ctx.strokeStyle = '#102c50';
            if (text === 'Gap') {
                ctx.fillStyle = '#102c50';
                ctx.fillRect(x-32, y-9, 37, 18);
                ctx.fillStyle = '#fff';
            } else ctx.strokeText(text,x,y);
            ctx.fillText(text,x,y);
        }

        const gap = fields.examples[0].dims[3] * unit / 2;
        for (const y of [cy-gap,cy+gap]) {
            stroke([[0,y],[w,y]],1,'#8394ab',[3,5]);
        }
        if (cy > 10 && cy < h-10) label('Gap', w-12, cy, 'right');
        if (adaptive && $('#band').checked) {
            const band = slabSection(clearance, -cx/unit, (w-cx)/unit).map(project);
            ctx.beginPath();
            for (const [x,y] of band) ctx.lineTo(x,y);
            ctx.closePath();
            ctx.fillStyle = '#11b78c40';
            ctx.fill();
            stroke(band.slice(0,2), 1, '#139b79');
            stroke(band.slice(2), 1, '#139b79');
        }
        const ahead = route(data, total, adaptive).path.map(project);
        stroke(ahead, 2, '#e4f1ff', [4,5]);
        stroke(path.map(project), 6, '#102941');
        stroke(path.map(project), 3, '#ffc34f');
        for (const [i, text] of [[0,'Start'],[2,'End']]) {
            const [x,y] = project(data.section[i]);
            dot([x,y],4,'#fff');
            if (x > 0 && x < w-56 && y > 10 && y < h-10) label(text,x+14,y);
        }
        const marker = project(point);
        dot(marker,13,'#ffc34f50');
        dot(marker,8,'#102941');
        dot(marker,6,'#fff');
        dot(marker,4,'#f29416');
    }

    function draw() {
        const step = slider.valueAsNumber;
        panels.forEach(item => panel(item,step));
        const label = step === 0 ? 'Start' : step === data.steps ? 'Gap' :
            step === total ? 'End' : Math.round(100 * step / total) + '%';
        slider.setAttribute('aria-valuetext', label + ', global ' + panels[0].output.textContent +
            ', adaptive ' + panels[1].output.textContent + ' ' + panels[1].state.textContent);
        follow.textContent = playing ? 'Pause' : step === total ? 'Follow the path' :
            step === 0 ? 'Follow the path' : 'Resume';
        follow.classList.toggle('playing', playing);
    }

    function pause() {
        cancelAnimationFrame(animation);
        playing = false;
        draw();
    }

    function advance(now) {
        position += Math.min(100, now - previous) * total / 9500;
        previous = now;
        slider.value = Math.min(total, Math.floor(position));
        if (position >= total) return pause();
        draw();
        animation = requestAnimationFrame(advance);
    }

    follow.onclick = () => {
        if (playing) return pause();
        if (slider.valueAsNumber === total) slider.value = 0;
        position = slider.valueAsNumber;
        previous = performance.now();
        playing = true;
        draw();
        animation = requestAnimationFrame(advance);
    };
    $('#band').onchange = draw;
    slider.onpointerdown = slider.oninput = pause;
    document.querySelectorAll('.stops button').forEach((button,i) => {
        button.onclick = () => {
            slider.value = i * data.steps;
            pause();
        };
    });
    motion.addEventListener('change', pause);
    new ResizeObserver(draw).observe(panels[0].canvas);
    new IntersectionObserver(([entry]) => {
        if (!entry.isIntersecting && playing) pause();
    }).observe($('#crossing'));
    draw();
}

if (typeof document !== 'undefined') initCrossing(bridge);
