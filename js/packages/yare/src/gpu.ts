// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/// <reference types="@webgpu/types" />
/**
 * Running a WGSL-lowered Yare function on a real GPU, over a batch of inputs.
 *
 * Works with any WebGPU device: Electron's renderer (`navigator.gpu`) or Dawn
 * from Node (the `webgpu` package), which vortex-vm `wgsl.ts` measured to be
 * byte-identical on this hardware with default limits.
 *
 * **Keep the GPU instance and the adapter alive** (what `create()` / `navigator.gpu`
 * and `requestAdapter()` returned)
 * for as long as their device is in use. With Dawn from Node, either one
 * garbage-collected under a live device segfaults the process — found twice, the
 * second time only under the memory pressure of a million-row batch.
 *
 * Inputs are host values in the same shapes `runOnMachine` takes. They are
 * written to `f32` / `u32` storage buffers in the kernel's declared layout, so
 * every float is rounded to `f32` on the way in — a caller comparing against the
 * f64 Machine should round its inputs the same way first.
 */

import { sinTurnTable, type TeraReg } from '@aamt/vortex-vm';
import type { HostDuplex } from './run';
import type { WgslKernel, WgslSlot } from './wgsl';

type Host = TeraReg | HostDuplex | number | ArrayLike<number>;

function pack(s: WgslSlot, rows: readonly Host[]): Float32Array | Uint32Array {
  const n = Math.max(1, rows.length);
  const out = s.element === 'f32' ? new Float32Array(n * s.stride) : new Uint32Array(n * s.stride);
  rows.forEach((h, r) => {
    const o = r * s.stride;
    const tera = (t: TeraReg, at: number): void => {
      for (let k = 0; k < 4; k++) {
        out[at + k] = t.theta[k]!;
        out[at + 4 + k] = t.v[k]!;
      }
      out[at + 8] = t.kappa;
    };
    if (s.type.t === 'tera') tera(h as TeraReg, o);
    else if (s.type.t === 'duplex') {
      tera((h as HostDuplex).forward, o);
      tera((h as HostDuplex).mirror, o + 9);
    } else if (s.stride === 4) for (let k = 0; k < 4; k++) out[o + k] = (h as ArrayLike<number>)[k] ?? 0;
    else out[o] = h as number;
  });
  return out;
}

function unpack(s: WgslSlot, data: Float32Array | Uint32Array, rows: number): unknown[] {
  const out: unknown[] = [];
  for (let r = 0; r < rows; r++) {
    const o = r * s.stride;
    const tera = (at: number) => ({
      theta: [data[at]!, data[at + 1]!, data[at + 2]!, data[at + 3]!],
      v: [data[at + 4]!, data[at + 5]!, data[at + 6]!, data[at + 7]!],
      kappa: data[at + 8]!,
    });
    if (s.type.t === 'tera') out.push(tera(o));
    else if (s.type.t === 'duplex') out.push({ forward: tera(o), mirror: tera(o + 9) });
    else if (s.stride === 4) out.push(Float64Array.from(data.subarray(o, o + 4)));
    else out.push(data[o]!);
  }
  return out;
}

/** Holds the last run's GPU objects until the next run replaces them (see `runOnGpu`). */
let retained: readonly unknown[] = [];
export const lastRetainedCount = (): number => retained.length;

export interface GpuRun {
  readonly outputs: unknown[];
  /** Wall time for upload + dispatch + readback, in milliseconds. */
  readonly ms: number;
}

/** Compile `kernel` on `device` (once per call) and evaluate it for every row of `args`. */
export async function runOnGpu(
  device: GPUDevice,
  kernel: WgslKernel,
  args: readonly (readonly Host[])[],
): Promise<GpuRun> {
  const t0 = performance.now();
  const rows = args.length;
  const module = device.createShaderModule({ code: kernel.code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length)
    throw new Error(
      `yare gpu: ${kernel.name} failed to compile:\n${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n')}`,
    );

  // The host arrays handed to writeBuffer are kept alive too (see `inFlight` below).
  const hostArrays: (Float32Array | Uint32Array)[] = [];
  const storage = (data: Float32Array | Uint32Array): GPUBuffer => {
    hostArrays.push(data);
    const b = device.createBuffer({
      size: Math.max(16, data.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
    return b;
  };
  const inputs = kernel.params.map((s, k) =>
    storage(
      pack(
        s,
        args.map((row) => row[k]!),
      ),
    ),
  );
  const outBytes = Math.max(1, rows) * kernel.result.stride * 4;
  const out = device.createBuffer({
    size: outBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: outBytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const extra = kernel.needsSinTable ? [storage(Float32Array.from(sinTurnTable()))] : [];

  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: kernel.entry },
  });
  const entries = [...inputs, out, ...extra].map((buffer, binding) => ({ binding, resource: { buffer } }));
  const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(Math.max(1, rows) / kernel.workgroupSize));
  pass.end();
  encoder.copyBufferToBuffer(out, 0, readback, 0, outBytes);
  device.queue.submit([encoder.finish()]);
  // Every GPU object stays referenced until the work has completed. After an `await`,
  // V8 may collect locals that are not used again, and Dawn's Node binding segfaults if
  // a wrapper is collected while the GPU still uses it (seen at a million rows).
  const inFlight = [
    module,
    pipeline,
    bindGroup,
    encoder,
    pass,
    ...inputs,
    out,
    readback,
    ...extra,
    ...hostArrays,
  ];
  await readback.mapAsync(GPUMapMode.READ);
  const raw = readback.getMappedRange().slice(0);
  readback.unmap();
  retained = inFlight;
  for (const b of [...inputs, out, readback, ...extra]) b.destroy();
  const data = kernel.result.element === 'f32' ? new Float32Array(raw) : new Uint32Array(raw);
  return { outputs: unpack(kernel.result, data, rows), ms: performance.now() - t0 };
}
