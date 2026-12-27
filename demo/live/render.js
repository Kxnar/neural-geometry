// Shared camera. Only geometry and absolute errors change between frames.
const vertex = `#version 300 es
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in float ao;
layout(location=3) in float error;
uniform mat3 camera;
uniform vec2 scale;
out vec3 N;
out float visibility;
out float miss;
void main() {
    vec3 p=camera*position;
    gl_Position=vec4(p.xy*scale,-p.z*.5,1.);
    N=camera*normal;
    visibility=ao;
    miss=error;
}`;
const fragment = `#version 300 es
precision highp float;
in vec3 N;
in float visibility;
in float miss;
uniform bool heat;
uniform vec3 clay;
out vec4 color;
void main() {
    vec3 n=normalize(N);
    vec3 light=normalize(vec3(-.5,.84,.6));
    float diffuse=max(0.,dot(n,light)*.64+.36);
    float rim=pow(1.-abs(n.z),3.);
    float sheen=pow(max(0.,dot(n,normalize(light+vec3(0.,0.,1.)))),14.);
    vec3 pigment=clay;
    if (heat) {
        float q=clamp(miss/.04,0.,1.);
        pigment=mix(vec3(.12,.28,.52),vec3(.99,.79,.37),smoothstep(.0,.45,q));
        pigment=mix(pigment,vec3(.83,.12,.07),smoothstep(.45,1.,q));
    }
    vec3 lit=pigment*(.36+.78*diffuse)+vec3(.055,.036,.026)*max(0.,-n.y);
    lit=mix(lit,vec3(1.,.98,.92),.22*sheen+.24*rim+.065*diffuse);
    if (heat) lit=mix(lit,pigment,.52);
    color=vec4(lit*(.2+.8*visibility),1.);
}`;

export function renderer(canvas, slots) {
    const gl = canvas.getContext('webgl2', { alpha: true, antialias: true });
    if (!gl)
        throw Error('The rotating surfaces need WebGL 2. You can still train and compare the numbers.');
    const program = gl.createProgram();
    function compile(type, source) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(program, shader);
    }
    compile(gl.VERTEX_SHADER, vertex);
    compile(gl.FRAGMENT_SHADER, fragment);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    const uniform = (name) => gl.getUniformLocation(program, name);
    const camera = uniform('camera'),
        scale = uniform('scale'),
        clay = uniform('clay'),
        heat = uniform('heat');
    const colors = [
        [0.36, 0.395, 0.48],
        [0.93, 0.355, 0.155],
        [0.115, 0.535, 0.507],
    ];
    const buffers = slots.map(() => ({
        vertex: gl.createBuffer(),
        index: gl.createBuffer(),
        error: gl.createBuffer(),
    }));
    let rects = [];
    function resize() {
        const box = canvas.getBoundingClientRect();
        const dpr = Math.min(2, Math.max(1.35, devicePixelRatio));
        canvas.width = Math.round(box.width * dpr);
        canvas.height = Math.round(box.height * dpr);
        rects = slots.map((slot) => {
            const r = slot.getBoundingClientRect();
            return [r.left - box.left, box.bottom - r.bottom, r.width, r.height].map((x) =>
                Math.round(x * dpr)
            );
        });
    }
    function draw(models, yaw, pitch, errors) {
        const c = Math.cos(yaw),
            s = Math.sin(yaw),
            a = Math.cos(pitch),
            b = Math.sin(pitch);
        gl.uniformMatrix3fv(camera, false, [c, b * s, -a * s, 0, a, b, s, -b * c, a * c]);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        models.forEach((model, i) => {
            if (!model) return;
            const show = errors && i > 0;
            const mesh = show ? models[0].model : model.model;
            const buf = buffers[i];
            const rect = rects[i];
            gl.viewport(...rect);
            const size = Math.min(rect[2], rect[3]);
            gl.uniform2f(scale, size / rect[2], size / rect[3]);
            gl.uniform3fv(clay, colors[i]);
            gl.uniform1i(heat, show);
            gl.bindBuffer(gl.ARRAY_BUFFER, buf.vertex);
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.index);
            if (buf.mesh !== mesh) {
                gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.DYNAMIC_DRAW);
                gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.faces, gl.DYNAMIC_DRAW);
                buf.mesh = mesh;
            }
            for (let j = 0; j < 3; j++) {
                gl.enableVertexAttribArray(j);
                gl.vertexAttribPointer(j, j === 2 ? 1 : 3, gl.FLOAT, false, 28, j * 12);
            }
            if (show) {
                gl.bindBuffer(gl.ARRAY_BUFFER, buf.error);
                if (buf.heat !== model.heat) {
                    gl.bufferData(gl.ARRAY_BUFFER, model.heat, gl.DYNAMIC_DRAW);
                    buf.heat = model.heat;
                }
                gl.enableVertexAttribArray(3);
                gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 0, 0);
            } else gl.disableVertexAttribArray(3);
            gl.drawElements(gl.TRIANGLES, mesh.faces.length, gl.UNSIGNED_INT, 0);
        });
    }
    resize();
    return { draw, resize };
}
