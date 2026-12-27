// World axes in the figure are local to the shape. The cut removes y < depth.
const vertex = `#version 300 es
out vec2 uv;
void main() {
    uv = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.);
    gl_Position = vec4(uv, 0., 1.);
}`;

const fragment = `#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 uv;
out vec4 colour;
uniform sampler3D volume;
uniform bool reference, balls;
uniform vec4 dims;
uniform vec3 box;
uniform float band, cut, aspect, yaw, pitch, zoom;

float field(vec3 p) {
    if (!reference) {
        // First and last decoder samples are at the box faces, not half a cell in.
        vec3 scale = 1. - 1. / vec3(textureSize(volume, 0));
        float value = texture(volume, .5 + .5 * scale * p / box).r;
        return (value * 255. - 128.) * band / 127.;
    }
    float gap = dims.w * .5;
    if (balls) {
        return min(length(p + vec3(gap+dims.x,0,0)) - dims.x,
                   length(p - vec3(gap+dims.y,0,0)) - dims.y);
    }
    vec3 delta = abs(vec3(p.xy,abs(p.z)-gap-dims.z)) - dims.xyz;
    return length(max(delta,0.)) + min(max(delta.x,max(delta.y,delta.z)),0.);
}

vec3 normal(vec3 p) {
    vec2 h = vec2(.003, 0.);
    return normalize(vec3(field(p+h.xyy) - field(p-h.xyy),
                          field(p+h.yxy) - field(p-h.yxy),
                          field(p+h.yyx) - field(p-h.yyx)));
}

void main() {
    vec3 right = vec3(cos(yaw),sin(yaw),0.);
    vec3 eye = vec3(right.y,-right.x,0.)*cos(pitch) + vec3(0,0,sin(pitch));
    vec3 up = cross(eye,right);
    vec3 ray = -eye;
    vec3 origin = (uv.x * right + uv.y * up / aspect) * zoom;
    if (!balls) origin.y += .5*max(0.,cut+dims.y);
    // Start directly at the clipped box. A negative first sample exposes a cut face.
    vec3 inv = 1. / mix(ray, vec3(1.e-7), lessThan(abs(ray),vec3(1.e-7)));
    vec3 a = (vec3(-box.x,cut,-box.z) - origin) * inv;
    vec3 b = (box - origin) * inv;
    vec3 lo = min(a,b), hi = max(a,b);
    float t = max(lo.x,max(lo.y,lo.z)), end = min(hi.x,min(hi.y,hi.z));
    if (end <= t) discard;
    float d = field(origin + t*ray);
    bool cap = d <= 0. && t == a.y;
    // Reconstructed distances can overestimate the distance to a surface.
    // Limit the stride even far from zero and refine the first sign change.
    float previous = t;
    for (int i=0; i<320 && d>0. && t<end; i++) {
        previous = t;
        t = min(end,t+clamp(.55*d,.0015,.009));
        d = field(origin+t*ray);
    }
    if (d>0.) discard;
    if (!cap) {
        for (int i=0; i<5; i++) {
            float mid = (previous+t)*.5;
            if (field(origin+mid*ray)>0.) previous=mid;
            else t=mid;
        }
    }
    vec3 p = origin+t*ray;
    vec3 n = cap ? vec3(0,-1,0) : normal(p);
    vec3 light = normalize(vec3(-.55,-.32,1.));
    float diffuse = .5+.5*dot(n,light);
    float edge = pow(1.-max(0.,dot(eye,n)),3.);
    float spec = pow(max(0.,dot(n,normalize(light+eye))),24.);
    float shade = clamp(.82 + .32*p.z + .18*p.x, .55,1.);
    vec3 blue = mix(vec3(.045,.115,.24),vec3(.58,.81,1.),diffuse*diffuse);
    // The opposing plate shades the inner faces.
    if (!balls) {
        float inner = (1.-smoothstep(.55*dims.w,1.4*dims.w,abs(p.z))) * max(0.,-sign(p.z)*n.z);
        shade *= 1.-.55*inner;
    }
    blue = blue*shade + .105*edge + .15*spec;
    if (cap) {
        blue = mix(vec3(.08,.26,.58),vec3(.2,.51,.88),.5+p.z-.38*p.x);
        blue += .12*smoothstep(-.009,0.,field(p));
    }
    // Highlight only material in the central half of the original gap.
    float distanceToMiddle = abs(balls ? p.x : p.z);
    bool filled = distanceToMiddle < .25*dims.w;
    colour = vec4(filled ? mix(vec3(.86,.31,.055),vec3(1.,.73,.22),diffuse) : blue,1.);
}`;

function renderer(canvas) {
    const gl = canvas.getContext('webgl2', {alpha:true, antialias:false, depth:false});
    if (!gl) throw Error('WebGL 2 unavailable');
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        gl.attachShader(program, shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const locations = new Map();
    function uniform(name) {
        if (!locations.has(name)) locations.set(name,gl.getUniformLocation(program,name));
        return locations.get(name);
    }
    const textures = Array.from({length:3}, () => gl.createTexture());
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.uniform1f(uniform('band'), fields.band);

    function upload({size,half,dims}, arrays) {
        gl.uniform3fv(uniform('box'), half);
        gl.uniform1i(uniform('balls'), dims.length === 3);
        gl.uniform4fv(uniform('dims'), dims.length === 3 ? [dims[0],dims[1],0,dims[2]] : dims);
        arrays.forEach((bytes,i) => {
            gl.bindTexture(gl.TEXTURE_3D, textures[i]);
            gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
            for (const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R]) {
                gl.texParameteri(gl.TEXTURE_3D,axis,gl.CLAMP_TO_EDGE);
            }
            gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,...size,0,gl.RED,gl.UNSIGNED_BYTE,bytes);
        });
        if (gl.getError() !== gl.NO_ERROR) throw Error('Texture upload failed');
    }

    function draw(rects, view) {
        gl.clear(gl.COLOR_BUFFER_BIT);
        for (const key of ['cut','yaw','pitch','zoom']) gl.uniform1f(uniform(key),view[key]);
        rects.forEach(([x,y,w,h],i) => {
            gl.viewport(x,y,w,h);
            gl.uniform1f(uniform('aspect'),w/h);
            gl.uniform1i(uniform('reference'),i === 0);
            gl.bindTexture(gl.TEXTURE_3D, textures[Math.max(0,i-1)]);
            gl.drawArrays(gl.TRIANGLES,0,3);
        });
    }
    return {upload,draw};
}

// Classic scripts and embedded gzip streams also work with file:// URLs.
async function unpack({data}) {
    const compressed = Uint8Array.from(atob(data), c => c.charCodeAt(0));
    const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
}
