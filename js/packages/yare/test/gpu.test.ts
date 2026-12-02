// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { YareWgslError, WGSL_COVERED, compile, lowerToWgsl } from '../src/index';

/**
 * The GPU path. The device gate runs in its own Node process (scripts/gpu-gate.ts),
 * the same arrangement vortex-vm uses, so a native crash in the GPU binding cannot
 * take this worker down. (The one such crash found while building it — Dawn
 * segfaulting when its instance is garbage-collected under a live device — is fixed.)
 */

interface Report {
  readonly skipped?: string;
  readonly adapter?: string;
  readonly rows?: number;
  readonly checks?: readonly { name: string; kind: string; value: number; bound: number; pass: boolean }[];
}

const gate = fileURLToPath(new URL('../scripts/gpu-gate.ts', import.meta.url));

describe('Yare on the GPU (WGSL, f32) — the device gate', () => {
  it('integer results are bit-identical and float results stay within the measured bounds', () => {
    const run = spawnSync(process.execPath, ['--import', 'tsx', gate], {
      encoding: 'utf8',
      timeout: 180_000,
    });
    const line = run.stdout.trim().split('\n').pop() ?? '';
    const report = JSON.parse(line || '{}') as Report;
    if (run.status === 2) {
      console.info(`GPU gate skipped: ${report.skipped}`);
      return;
    }
    expect(report.checks, run.stderr).toBeDefined();
    const failed = report.checks!.filter((c) => !c.pass);
    expect(failed, JSON.stringify(failed)).toEqual([]);
    expect(run.status).toBe(0);
    // The integer phase claim of phase 3, now on a real f32-only GPU.
    for (const name of ['k_adv', 'k_at', 'k_sector', 'k_breath'])
      expect(report.checks!.find((c) => c.name === name)?.value).toBe(0);
    console.info(
      `GPU gate on ${report.adapter}, ${report.rows} rows/kernel: ${report.checks!.length} checks passed; worst float error ${Math.max(...report.checks!.filter((c) => c.kind === 'float').map((c) => c.value)).toExponential(2)}`,
    );
  });
});

// Opt-in (YARE_ELECTRON_GATE=1): it launches Electron, which a headless CI may not have.
describe.runIf(process.env.YARE_ELECTRON_GATE === '1')(
  'the device gate inside Electron (Chromium WebGPU)',
  () => {
    it('passes the same checks as the Dawn gate', () => {
      const runner = fileURLToPath(new URL('../scripts/run-electron-gate.mjs', import.meta.url));
      const run = spawnSync(process.execPath, [runner], { encoding: 'utf8', timeout: 180_000 });
      const report = JSON.parse(run.stdout.trim().split('\n').pop() || '{}') as Report & { runtime?: string };
      expect(report.checks, run.stdout + run.stderr).toBeDefined();
      expect(report.checks!.filter((c) => !c.pass)).toEqual([]);
      expect(run.status).toBe(0);
      console.info(
        `Electron GPU gate on ${report.runtime}, ${report.adapter}: ${report.checks!.length} checks passed`,
      );
    });
  },
);

describe('the WGSL lowering, without a GPU', () => {
  it('refuses an op it does not cover, by name', () => {
    const r = compile(`module m\nlens l = (a, b, c, d)\nfn f(x: vec4) -> f32 { return nu(x, 0.5) }`);
    if (!r.ok) throw new Error('compile');
    expect(() => lowerToWgsl(r.module.functions[0]!)).toThrow(/uses nu, not lowered to WGSL/);
    expect(WGSL_COVERED.has('kappa_proj')).toBe(false);
  });

  it('refuses a constant outside the f32 range rather than letting it overflow', () => {
    const r = compile(`module m\nfn f(x: f32) -> f32 { return x * 1e300 }`);
    if (!r.ok) throw new Error('compile');
    expect(() => lowerToWgsl(r.module.functions[0]!)).toThrow(YareWgslError);
  });

  it('emits one row per invocation, bounded against the output, and binds the sine table only when osc is used', () => {
    const r = compile(`module m
lens l = (a, b, c, d)
fn wave(a: tera<l>, b: tera<l>, r: rate, t: tick) -> f32 { return fr(a, b) * osc(phase_at(r, t)) }
fn plain(a: tera<l>) -> f32 { return ri(a) }`);
    if (!r.ok) throw new Error('compile');
    const [wave, plain] = r.module.functions.map(lowerToWgsl);
    expect(wave!.code).toMatch(/if \(i >= arrayLength\(&out\) \/ 1u\) \{ return; \}/);
    expect(wave!.needsSinTable).toBe(true);
    expect(wave!.params.map((p) => p.stride)).toEqual([9, 9, 1, 1]);
    expect(plain!.needsSinTable).toBe(false);
  });
});
