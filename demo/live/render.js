// One camera for all three surfaces. Cast short shadow rays at vertices,
// using the same display grid that produced the surface.
const vertex = `#version 300 es
precision highp float;
precision highp sampler3D;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in float ao;
layout(location=3) in float error;
uniform mat3 camera;
uniform vec2 scale;
uniform sampler3D volume;
uniform float gridScale;
uniform float errorScale;
out vec3 N;
out vec3 shade;
out float vis;
out float miss;
vec3 P;
float field(vec3 p){
    return texture(volume,vec3(.5)+transpose(camera)*p*gridScale).r;
}
float shadow(vec3 n,vec3 dir) {
    float wrap=smoothstep(-.16,.18,dot(n,dir));
    vec3 p=P+.018*n;
    float value=1.;
    float dist=.025;
    for(int i=0;i<10;i++){
        float s=field(p+dist*dir);
        value=min(value,4.*s/dist);
        dist+=clamp(s,.025,.115);
        if(value<.02)break;
    }
    return wrap*smoothstep(-.3,1.,value);
}

void main(){
    P=camera*position;
    gl_Position=vec4(P.xy*scale,-P.z*.5,1.);
    N=normalize(camera*normal);
    vis=ao;
    miss=error*errorScale;
    shade=vec3(shadow(N,normalize(vec3(-.58,.94,.56))),
               shadow(N,normalize(vec3(1.,.44,-.39))),
               shadow(N,normalize(vec3(-.5,-.8,-.32))));
}`;
const fragment = `#version 300 es
precision highp float;
in vec3 N;
in vec3 shade;
in float vis;
in float miss;
uniform bool heat;
uniform int paint;
out vec4 color;
float diff(vec3 n,vec3 l){
    return clamp((dot(n,l)+.12)*.9,.0,1.);
}
float noise(vec2 p){
    vec3 p3=fract(vec3(p.xyx)*.1031);
    p3+=dot(p3,p3.yzx+33.33);
    return fract((p3.x+p3.y)*p3.z);
}
float gloss(vec3 n,vec3 l,float expnt){
    return pow(max(0.,dot(n,normalize(l+vec3(0.,0.,1.)))),expnt);
}
void main(){
    vec3 n=normalize(N);
    vec3 L=normalize(vec3(-.58,.94,.56));
    vec3 B=normalize(vec3(1.,.44,-.39));
    vec3 F=normalize(vec3(-.5,-.8,-.32));
    float key=shade.x,bounce=shade.y,low=shade.z;
    float rim=1.-abs(n.z);
    float ao=clamp((vis-.38)*1.72,.0,1.);
    float v=pow(ao,.9);
    float sh=.11+.89*v;
    float d=key*diff(n,L);
    float b=bounce*diff(n,B);
    float f=low*diff(n,F);
    float grain=noise(gl_FragCoord.xy)-.5;
    float haze=gloss(n,L,10.)*key;
    vec3 mat;
    if(paint==1){
        mat=mix(vec3(.024,.099,.28),vec3(.087,.36,.93),smoothstep(-.22,1.15,d));
        mat+=vec3(.000,.066,.15)*smoothstep(-.6,1.,n.y);
        mat+=vec3(.21,.21,.13)*haze;
        mat+=vec3(.064,.086,.09)*gloss(n,L,44.)*key;
        mat+=vec3(.19,.32,.52)*b+vec3(.07,.11,.21)*bounce*gloss(n,B,16.);
        mat+=vec3(.07,.18,.37)*f;
    }else if(paint==2){
        mat=mix(vec3(.51,.235,.018),vec3(1.,.74,.13),smoothstep(-.22,1.,d));
        mat+=vec3(.04,.052,.022)*smoothstep(-.6,1.,n.y);
        mat+=vec3(.11,.097,.22)*haze;
        mat+=vec3(.11,.12,.13)*gloss(n,L,44.)*key;
        mat+=vec3(.44,.32,.066)*b+vec3(.25,.14,.08)*bounce*gloss(n,B,16.);
        mat+=vec3(.45,.325,.049)*f;
    }else{
        mat=vec3(.237,.252,.29)+vec3(.52,.55,.582)*d+vec3(.152)*haze;
        mat+=vec3(.47,.49,.55)*b+vec3(.32,.34,.376)*f;
    }
    if (heat) {
        float q=clamp(miss,0.,1.);
        vec3 pigment=mix(vec3(.12,.28,.52),vec3(.99,.79,.37),smoothstep(.0,.45,q));
        pigment=mix(pigment,vec3(.83,.12,.07),smoothstep(.45,1.,q));
        mat=pigment*(.8+.27*d);
        sh=.58+.42*sh;
    }
    mat+=vec3(.048,.056,.07)*rim*rim;
    mat=mat*sh+vec3(.012,.014,.022);
    mat+=grain*.038;
    color=vec4(mat,1.);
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
        paint = uniform('paint'),
        gridScale = uniform('gridScale'),
        errorScale = uniform('errorScale'),
        heat = uniform('heat');
    const buffers = slots.map(() => ({
        texture: gl.createTexture(),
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
    function draw(models, yaw, pitch, errors, roll) {
        const c = Math.cos(yaw),
            s = Math.sin(yaw),
            a = Math.cos(pitch),
            b = Math.sin(pitch);
        const m = [c, b * s, -a * s, 0, a, b, s, -b * c, a * c];
        const cr = Math.cos(roll),
            sr = Math.sin(roll);
        for (let i = 0; i < 9; i += 3) {
            const x = m[i],
                y = m[i + 1];
            m[i] = cr * x - sr * y;
            m[i + 1] = sr * x + cr * y;
        }
        gl.uniformMatrix3fv(camera, false, m);
        gl.uniform1f(errorScale, 50 / (models[0]?.span || 1));
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        // Keep a shared scale even when a corner approaches the edge on a turn.
        let extent = 0;
        for (const item of models) {
            if (!item) continue;
            const v = item.model.vertices;
            for (let i = 0; i < v.length; i += 7) {
                const x = v[i],
                    y = v[i + 1],
                    z = v[i + 2];
                extent = Math.max(
                    extent,
                    Math.abs(m[0] * x + m[3] * y + m[6] * z),
                    Math.abs(m[1] * x + m[4] * y + m[7] * z)
                );
            }
        }
        const zoom = Math.min(1.13, 0.985 / extent);
        models.forEach((model, i) => {
            if (!model) return;
            const show = errors && i > 0;
            const mesh = show ? models[0].model : model.model;
            const buf = buffers[i];
            const rect = rects[i];
            gl.viewport(...rect);
            const size = zoom * Math.min(rect[2], rect[3]);
            gl.uniform2f(scale, size / rect[2], size / rect[3]);
            gl.uniform1i(paint, i);
            gl.uniform1i(heat, show);
            gl.bindBuffer(gl.ARRAY_BUFFER, buf.vertex);
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.index);
            gl.bindTexture(gl.TEXTURE_3D, buf.texture);
            gl.uniform1f(gridScale, (mesh.n - 1) / (2 * mesh.n));
            if (buf.mesh !== mesh) {
                gl.texImage3D(
                    gl.TEXTURE_3D,
                    0,
                    gl.R16F,
                    mesh.n,
                    mesh.n,
                    mesh.n,
                    0,
                    gl.RED,
                    gl.FLOAT,
                    mesh.values
                );
                gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                for (const axis of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R])
                    gl.texParameteri(gl.TEXTURE_3D, axis, gl.CLAMP_TO_EDGE);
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
