// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The GPU gate for Yare's WGSL lowering, on a real device, through Dawn from Node.
 *
 *   pnpm --filter @aamt/yare gpu:gate          prints a JSON report
 *   exit 0 — every check passed · 1 — a check failed · 2 — no GPU here (skip)
 *
 * Runs in its own Node process, as vortex-vm's gate does, so a native crash in the
 * GPU binding cannot take a test worker down with it. `test/gpu.test.ts` spawns this
 * script and asserts on its report. (Building it found one such crash: Dawn segfaults
 * when the GPU instance is garbage-collected under a live device — see `gpuInstance`.)
 *
 * The checks themselves live in `gate-core.ts`, shared with the Electron runner
 * (`pnpm --filter @aamt/yare gpu:gate:electron`).
 */

import { ROWS, runGateChecks, type GateReport } from './gate-core';

/** Module-level on purpose: see the comment where it is set. */
let gpuInstance: GPU | null = null;

async function main(): Promise<number> {
  let device: GPUDevice | null = null;
  let adapterInfo = '';
  try {
    const { create, globals } = (await import('webgpu')) as unknown as {
      create: (f: string[]) => GPU;
      globals: Record<string, unknown>;
    };
    Object.assign(globalThis, globals);
    // Keep the instance alive for as long as its device is used: Dawn segfaults if the
    // GPU instance is garbage-collected under a live device (found by this gate).
    gpuInstance = create([]);
    const adapter = await gpuInstance.requestAdapter({ powerPreference: 'high-performance' });
    if (adapter) {
      adapterInfo = `${adapter.info.vendor} ${adapter.info.architecture}`;
      device = await adapter.requestDevice();
    }
  } catch {
    device = null;
  }
  if (!device) {
    console.log(JSON.stringify({ skipped: 'no WebGPU adapter' }));
    return 2;
  }

  const checks = await runGateChecks(device, (name) => process.stderr.write(`${name} `));
  const report: GateReport = { runtime: 'dawn-node', adapter: adapterInfo, rows: ROWS, checks };
  console.log(JSON.stringify(report));
  return checks.every((c) => c.pass) ? 0 : 1;
}

process.exit(await main());
