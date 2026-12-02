// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Batched throughput through Dawn from Node; the work itself is `bench-gpu-core.ts`.
 * Numbers are for this machine.
 *
 *   pnpm --filter @aamt/yare bench:gpu
 *   pnpm --filter @aamt/yare gpu:gate:electron --bench   (the same work in Electron)
 */

import { benchGpu, benchInstructions, formatBench } from './bench-gpu-core';

const { create, globals } = (await import('webgpu')) as unknown as {
  create: (f: string[]) => GPU;
  globals: Record<string, unknown>;
};
Object.assign(globalThis, globals);
// Instance AND adapter are kept alive for the device's lifetime: Dawn segfaults if
// either is garbage-collected under a live device (src/gpu.ts).
const gpuInstance = create([]);
const adapter = (await gpuInstance.requestAdapter({ powerPreference: 'high-performance' }))!;
const device = await adapter.requestDevice();

console.log(`node ${process.version} · ${benchInstructions()} instructions · median of 5\n`);
// Capped at 65,536 rows. Dawn's Node binding (webgpu 0.4.0) segfaults intermittently under
// heavy JS heap pressure — larger batches with many live JS objects crash it, even with
// every GPU object kept alive — while a million rows run fine in a lean process (ADR-011).
// Electron's WebGPU is not this binding and runs larger sizes (ADR-014).
for (const row of await benchGpu(device, [4096, 65536])) console.log(formatBench(row));
void gpuInstance;
void adapter;
process.exit(0);
