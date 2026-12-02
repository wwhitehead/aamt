// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Renderer entry for the Electron GPU gate: hand Chromium's `navigator.gpu` to the
 * shared checks and return the report. No logic of its own, so nothing here can
 * disagree with `gate-core.ts`.
 */

import { benchGpu, benchInstructions, formatBench } from '../bench-gpu-core';
import { ROWS, runGateChecks, type GateReport } from '../gate-core';

export async function run(): Promise<GateReport | { skipped: string }> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { skipped: 'no WebGPU adapter in this Electron renderer' };
  const device = await adapter.requestDevice();
  const checks = await runGateChecks(device);
  return {
    runtime: runtimeName(),
    adapter: `${adapter.info.vendor} ${adapter.info.architecture}`,
    rows: ROWS,
    checks,
  };
}

/** `--bench`: the same throughput comparison as `bench-gpu.ts`, in this renderer. */
export async function bench(): Promise<{ runtime: string; lines: string[] } | { skipped: string }> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { skipped: 'no WebGPU adapter in this Electron renderer' };
  const device = await adapter.requestDevice();
  const lines = [`${runtimeName()} · ${benchInstructions()} instructions · median of 5`, ''];
  for (const row of await benchGpu(device, [4096, 65536, 262144, 1048576])) lines.push(formatBench(row));
  return { runtime: runtimeName(), lines };
}

function runtimeName(): string {
  const ua = navigator.userAgent;
  return `electron ${ua.match(/Electron\/(\S+)/)?.[1] ?? '?'} (chrome ${ua.match(/Chrome\/(\S+)/)?.[1] ?? '?'})`;
}
