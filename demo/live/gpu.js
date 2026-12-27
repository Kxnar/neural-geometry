import { adam, BATCH, COUNT, WIDTH } from './network.js';

export async function gpu(weights, adapter) {
    const device = await adapter.requestDevice();
    let lost = false;
    device.lost.then(() => (lost = true));
    device.onuncapturederror = () => (lost = true);
    const code = await (await fetch(new URL('train.wgsl', import.meta.url))).text();
    const module = device.createShaderModule({ code });
    const U = GPUBufferUsage;
    const groupSize = 16;
    const stride = device.limits.minUniformBufferOffsetAlignment;
    const size = weights.byteLength;
    const buffer = (size, usage) => device.createBuffer({ size, usage });
    const model = buffer(size, U.STORAGE | U.COPY_SRC | U.COPY_DST);
    const data = buffer(groupSize * BATCH * 16, U.STORAGE | U.COPY_DST);
    const cache = buffer((4 * WIDTH + 1) * BATCH * 4, U.STORAGE);
    const moments = buffer(size * 2, U.STORAGE);
    const params = buffer(stride * groupSize, U.UNIFORM | U.COPY_DST);
    const read = buffer(size, U.COPY_DST | U.MAP_READ);
    device.queue.writeBuffer(model, 0, weights);
    const layout = device.createBindGroupLayout({
        entries: ['storage', 'read-only-storage', 'storage', 'storage', 'uniform'].map((type, binding) => ({
            binding,
            visibility: GPUShaderStage.COMPUTE,
            buffer: { type, hasDynamicOffset: binding === 4 },
        })),
    });
    const group = device.createBindGroup({
        layout,
        entries: [model, data, cache, moments, params].map((buffer, binding) => ({
            binding,
            resource: { buffer, size: binding === 4 ? 16 : buffer.size },
        })),
    });
    const pipeline = (entryPoint) =>
        device.createComputePipelineAsync({
            layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
            compute: { module, entryPoint },
        });
    const [forward, update] = await Promise.all(['forward', 'update'].map(pipeline));

    return async (input, first) => {
        const count = input.length / (BATCH * 4);
        if (count > groupSize || lost) throw Error('GPU unavailable');
        device.pushErrorScope('validation');
        const cmd = device.createCommandEncoder();
        const pass = cmd.beginComputePass();
        const parameters = new ArrayBuffer(stride * count);
        for (let i = 0; i < count; i++) {
            new Float32Array(parameters, i * stride, 3).set(adam(first + i));
            new Uint32Array(parameters, i * stride + 12, 1)[0] = i * BATCH;
            pass.setBindGroup(0, group, [i * stride]);
            pass.setPipeline(forward);
            pass.dispatchWorkgroups(BATCH);
            pass.setPipeline(update);
            pass.dispatchWorkgroups(Math.ceil(COUNT / 128));
        }
        pass.end();
        cmd.copyBufferToBuffer(model, 0, read, 0, size);
        device.queue.writeBuffer(data, 0, input);
        device.queue.writeBuffer(params, 0, parameters);
        device.queue.submit([cmd.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const result = new Float32Array(read.getMappedRange()).slice();
        read.unmap();
        const error = await device.popErrorScope();
        if (error || lost || !result.every(Number.isFinite)) throw error || Error('GPU training failed');
        weights.set(result);
    };
}
