// One workgroup per example. The first pass saves the two activations
// and the two deltas. Each weight then has an independent batch reduction.
struct Params { rate: f32, mScale: f32, vScale: f32, offset: u32 }
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read> data: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> moments: array<vec2f>;
@group(0) @binding(4) var<uniform> params: Params;

const N = 124u;
const B = 128u;
const MID = 4u*N;
const BIAS = MID+N*N;
const OUT = BIAS+N;
const LAST = OUT+N;
var<workgroup> a: array<f32,128>;
var<workgroup> partial: array<f32,128>;
var<workgroup> hiddenDelta: array<f32,128>;

@compute @workgroup_size(128)
fn forward(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
    let row = group.x;
    let p = data[params.offset+row];
    let k = 4u*i;
    let t = 30.0 * (p.x*w[k] + p.y*w[k+1u] + p.z*w[k+2u] + w[k+3u]);
    a[i] = sin(t);
    workgroupBarrier();
    var phase = 0.0;
    var b = 0.0;
    if (i<N) {
        phase = w[BIAS+i];
        for (var j=0u; j<N; j++) { phase += w[MID+i*N+j]*a[j]; }
        phase *= 30.0;
        b = sin(phase);
        partial[i] = w[OUT+i]*b;
    }
    workgroupBarrier();
    for (var stride=64u; stride>0u; stride/=2u) {
        if (i<stride) { partial[i] += partial[i+stride]; }
        workgroupBarrier();
    }
    let d = (partial[0]+w[LAST]-p.w)*(2.0/128.0);
    if (i==0u) { cache[4u*N*B+row] = d; }
    if (i<N) { hiddenDelta[i] = d*w[OUT+i]*30.0*cos(phase); }
    workgroupBarrier();
    if (i<N) {
        var back = 0.0;
        for (var j=0u; j<N; j++) { back += w[MID+j*N+i]*hiddenDelta[j]; }
        let base = row*N+i;
        cache[base] = a[i];
        cache[B*N+base] = b;
        cache[2u*B*N+base] = 30.0*cos(t)*back;
        cache[3u*B*N+base] = hiddenDelta[i];
    }
}

@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) gid: vec3u) {
    let k = gid.x;
    if (k>LAST) { return; }
    var g = 0.0;
    for (var r=0u; r<B; r++) {
        let base = r*N;
        if (k<MID) {
            let p = data[params.offset+r];
            g += cache[2u*B*N+base+k/4u]*vec4f(p.xyz,1.0)[k%4u];
        } else if (k<BIAS) {
            g += cache[3u*B*N+base+(k-MID)/N]*cache[base+(k-MID)%N];
        } else if (k<OUT) {
            g += cache[3u*B*N+base+k-BIAS];
        } else if (k<LAST) {
            g += cache[4u*B*N+r]*cache[B*N+base+k-OUT];
        } else {
            g += cache[4u*B*N+r];
        }
    }
    let m = vec2f(0.9,0.999)*moments[k] + vec2f(0.1*g,0.001*g*g);
    moments[k] = m;
    w[k] -= params.rate*m.x*params.mScale/(sqrt(m.y*params.vScale)+1e-8);
}
