// Freestanding wasm32 SIMD. Each lane handles one point. Rows of the middle
// matrix are contiguous, with the biases and scalar output at the end.
#include <wasm_simd128.h>
typedef float vec __attribute__((vector_size(16)));
enum {
    N = 124,
    B = 128,
    MID = N * 4,
    BIAS = MID + N * N,
    OUT = BIAS + N,
    LAST = OUT + N,
    SIZE = LAST + 1,
    CAP = 65536
};
float weights[SIZE], gradient[SIZE], first[SIZE], second[SIZE];
float points[CAP][4], results[CAP];

// Fold to [-pi/2, pi/2] before polynomial evaluation.
static inline vec sine(vec x) {
    x -= (vec)wasm_f32x4_nearest(x * 0.15915494309f) * 6.28318530718f;
    x = wasm_f32x4_min(x, 3.14159265359f - x);
    x = wasm_f32x4_max(x, -3.14159265359f - x);
    vec t = x * x;
    return x + x * t *
                   (-0.1666666664f +
                    t * (0.0083333315f +
                         t * (-0.000198409f + t * (0.0000027526f - t * 0.0000000239f))));
}

static inline vec broadcast(float x) { return wasm_f32x4_splat(x); }
static inline float sum(vec x) { return (x[0] + x[1]) + (x[2] + x[3]); }
static inline vec axis(int i, int j) {
    return (vec){points[i][j], points[i + 1][j], points[i + 2][j], points[i + 3][j]};
}

// Unroll four adjacent neurons to reuse input vectors.
static inline void hidden(vec *a, vec *b, vec *derivative) {
    for (int j = 0; j < N; j += 4) {
        vec s[4];
        for (int k = 0; k < 4; k++)
            s[k] = broadcast(weights[BIAS + j + k]);
        for (int i = 0; i < N; i++) {
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; k++)
                s[k] += weights[MID + (j + k) * N + i] * a[i];
        }
        for (int k = 0; k < 4; k++) {
            b[j + k] = sine(30.f * s[k]);
            if (derivative)
                derivative[j + k] = 30.f * sine(30.f * s[k] + 1.570796327f);
        }
    }
}

static inline void pass(int count, int train) {
    vec a[N], b[N], da[N], db[N], back[N];
    if (train)
        for (int i = 0; i < SIZE; i++)
            gradient[i] = 0;
    for (int p = 0; p < count; p += 4) {
        vec x = axis(p, 0), y = axis(p, 1), z = axis(p, 2);
        for (int i = 0; i < N; i++) {
            float *w = weights + 4 * i;
            vec phase = 30.f * (x * w[0] + y * w[1] + z * w[2] + w[3]);
            a[i] = sine(phase);
            if (train) {
                da[i] = 30.f * sine(phase + 1.570796327f);
                back[i] = broadcast(0);
            }
        }
        hidden(a, b, train ? db : 0);
        vec result = broadcast(weights[LAST]);
        for (int j = 0; j < N; j++)
            result += weights[OUT + j] * b[j];
        wasm_v128_store(results + p, result);
        if (!train)
            continue;
        vec delta = (result - axis(p, 3)) * (2.f / B);
        gradient[LAST] += sum(delta);
        for (int j = 0; j < N; j++) {
            gradient[OUT + j] += sum(delta * b[j]);
            vec d = delta * weights[OUT + j] * db[j];
            gradient[BIAS + j] += sum(d);
            for (int i = 0; i < N; i++) {
                int k = MID + j * N + i;
                gradient[k] += sum(d * a[i]);
                back[i] += d * weights[k];
            }
        }
        for (int i = 0; i < N; i++) {
            vec d = back[i] * da[i];
            gradient[4 * i] += sum(d * x);
            gradient[4 * i + 1] += sum(d * y);
            gradient[4 * i + 2] += sum(d * z);
            gradient[4 * i + 3] += sum(d);
        }
    }
}
void predict(int count) {
    if (count >= 0 && count <= CAP)
        pass(count, 0);
}
void backward(void) { pass(B, 1); }
void adam(float rate, float mScale, float vScale) {
    for (int i = 0; i < SIZE; i++) {
        float g = gradient[i];
        first[i] = .9f * first[i] + .1f * g;
        second[i] = .999f * second[i] + .001f * g * g;
        weights[i] -= rate * first[i] * mScale / (__builtin_sqrtf(second[i] * vScale) + 1e-8f);
    }
}
