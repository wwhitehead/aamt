// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/// <reference types="@webgpu/types" />
/**
 * Batched throughput: the lowered TypeScript versus the WGSL kernel on the GPU,
 * same Yare function, same rows. GPU time includes upload, dispatch and readback,
 * because a caller pays for all three. Median of 5.
 *
 * Shared by the Dawn host (`bench-gpu.ts`) and the Electron host
 * (`run-electron-gate.mjs --bench`), so both measure exactly the same work.
 * Nothing here may touch Node.
 */

import * as alu from '@aamt/vortex-vm';
import { makeReg } from '@aamt/vortex-vm';
import { compile, lowerToWgsl, toFunction } from '../src/index';
import { runOnGpu } from '../src/gpu';

export interface BenchRow {
  readonly rows: number;
  readonly tsMs: number;
  readonly gpuMs: number;
}

export const BENCH_SRC = `module bench
lens technical = (thought, energy, resonance, action)
fn pipeline(a: tera<technical>, b: tera<technical>, rt: rate, t: tick) -> f32 {
  let m = geodesic(a, b, 0.25)
  return fr(m, a) * (osc(phase_at(rt, t)) * 0.5 + 0.5) + entropy(mirror(m))
}`;

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1]!;

export function benchInstructions(): number {
  const r = compile(BENCH_SRC);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('\n'));
  return r.module.functions[0]!.code.length;
}

export async function benchGpu(device: GPUDevice, sizes: readonly number[]): Promise<BenchRow[]> {
  const r = compile(BENCH_SRC);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('\n'));
  const fn = r.module.functions[0]!;
  const lowered = toFunction(fn, alu);
  const kernel = lowerToWgsl(fn);
  let s = 7 >>> 0;
  const rnd = () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;

  const out: BenchRow[] = [];
  for (const n of sizes) {
    const rows = Array.from({ length: n }, () => [
      makeReg([rnd(), rnd(), rnd(), rnd()]),
      makeReg([rnd(), rnd(), rnd(), rnd()]),
      Math.floor(rnd() * 2 ** 32),
      Math.floor(rnd() * 2 ** 32),
    ]);
    const cpu: number[] = [];
    for (let k = 0; k < 5; k++) {
      const t0 = performance.now();
      let sink = 0;
      for (const row of rows) sink += lowered(...row) as number;
      cpu.push(performance.now() - t0);
      if (!Number.isFinite(sink)) throw new Error('sink');
    }
    await runOnGpu(device, kernel, rows as never); // warm the pipeline
    const gpu: number[] = [];
    for (let k = 0; k < 5; k++) gpu.push((await runOnGpu(device, kernel, rows as never)).ms);
    out.push({ rows: n, tsMs: median(cpu), gpuMs: median(gpu) });
  }
  return out;
}

export function formatBench(r: BenchRow): string {
  const [c, g] = [r.tsMs, r.gpuMs];
  return `${String(r.rows).padStart(8)} rows   TS ${c.toFixed(1).padStart(8)} ms   GPU ${g.toFixed(1).padStart(8)} ms   ${c > g ? `GPU ${(c / g).toFixed(1)}× faster` : `TS ${(g / c).toFixed(1)}× faster`}`;
}
