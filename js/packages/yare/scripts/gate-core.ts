// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/// <reference types="@webgpu/types" />
/**
 * The checks of Yare's GPU gate, for any WebGPU device.
 *
 * Two runners share them, so they cannot drift apart:
 * - `gpu-gate.ts`: Dawn from Node (the `webgpu` package), in its own process;
 * - `electron/`: a hidden Electron renderer with `navigator.gpu`, i.e. Chromium's
 *   WebGPU — the runtime MaiiaM OS actually ships (ADR-011's follow-up).
 *
 * The gate: integer results bit-identical to the f64 Machine; float results
 * within a bound measured on Apple M1 Max (Metal), with headroom. The GPU has no
 * f64, so floats cannot be bit-identical; `make`, `mirror` and anything built on
 * them are looser because asin is steep near v = 1.
 *
 * Nothing here may touch Node: the Electron runner bundles this file for a renderer.
 */

import { makeReg, unpackTrit } from '@aamt/vortex-vm';
import { compile, lowerToWgsl, runOnMachine, type CompiledFn } from '../src/index';
import { runOnGpu } from '../src/gpu';

export const SRC = `module gpu.gate
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
fn k_fr(a: tera<technical>, b: tera<technical>) -> f32 { return fr(a, b) }
fn k_geo(a: tera<technical>, b: tera<technical>) -> tera<technical> { return geodesic(a, b, 0.3) }
fn k_axis(a: tera<technical>, b: tera<technical>) -> fr4 { return axis_fr(a, b) }
fn k_make(x: vec4) -> tera<technical> { return make(x, technical) }
fn k_ri(a: tera<technical>) -> f32 { return ri(a) }
fn k_coh(a: tera<technical>) -> f32 { return coherence(a) }
fn k_ent(a: tera<technical>) -> f32 { return entropy(a) }
fn k_veto(a: tera<technical>) -> u32 { return vetoed(a, 0.15) }
fn k_meji(a: tera<technical>) -> cell { return meji(a) }
fn k_chi(a: tera<technical>) -> u32 { return chirality(a) }
fn k_v(a: tera<technical>) -> vec4 { return v(a) }
fn k_sk(a: tera<technical>) -> tera<technical> { return store_kappa(a, 0.0625) }
fn k_mirror(a: tera<technical>) -> tera<technical> { return mirror(a) }
fn k_div(d: duplex<lead: technical>) -> f32 { return diverge(d) }
fn k_verdict(x: f32) -> trit { return verdict(x, 0.25) }
fn k_adv(p: phase, q: phase) -> phase { return advance(p, q) }
fn k_at(r: rate, t: tick) -> phase { return phase_at(r, t) }
fn k_osc(p: phase) -> f32 { return osc(p) }
fn k_sector(p: phase) -> u32 { return sector(p, 1000) }
fn k_breath(p: phase) -> u32 { return breath(p) }
fn k_scalar(x: f32, y: f32) -> f32 { return select(lt(x, y), max(x, y) * 2 - x / 3, min(x, y) + -y) }
fn k_pair(a: tera<technical>, b: tera<wisdom>) -> duplex<lead: technical> { return duplex(mirror(a), b) }
fn k_pipeline(a: tera<technical>, b: tera<technical>, r: rate, t: tick) -> f32 {
  let m = geodesic(a, b, 0.25)
  return fr(m, a) * (osc(phase_at(r, t)) * 0.5 + 0.5)
}`;

export const FLOAT_BOUND: Readonly<Record<string, number>> = {
  k_fr: 1e-6,
  k_geo: 1e-6,
  k_axis: 1e-6,
  k_ri: 1e-6,
  k_coh: 1e-6,
  k_ent: 1e-6,
  k_v: 1e-6,
  k_sk: 1e-6,
  k_div: 1e-6,
  k_osc: 1e-6,
  k_scalar: 1e-6,
  k_pipeline: 1e-6,
  k_make: 3e-5,
  k_mirror: 3e-5,
  k_pair: 3e-5,
};
export const EXACT: readonly string[] = [
  'k_veto',
  'k_meji',
  'k_chi',
  'k_adv',
  'k_at',
  'k_sector',
  'k_breath',
];
export const ROWS = 4096;

export interface Check {
  readonly name: string;
  readonly kind: 'exact' | 'float' | 'verdict';
  readonly value: number;
  readonly bound: number;
  readonly pass: boolean;
  readonly ms: number;
}

export interface GateReport {
  readonly runtime: string;
  readonly adapter: string;
  readonly rows: number;
  readonly checks: readonly Check[];
}

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}
const f = Math.fround;
function inputs(fn: CompiledFn, n: number): unknown[][] {
  const rnd = lcg(fn.name.length * 977);
  const tera = () => makeReg([f(rnd()), f(rnd()), f(rnd()), f(rnd())]); // f32-representable: both sides start equal
  return Array.from({ length: n }, () =>
    fn.params.map((p) => {
      switch (p.type.t) {
        case 'tera':
          return tera();
        case 'duplex':
          return { forward: tera(), mirror: tera() };
        case 'vec4':
          return Float64Array.of(f(rnd()), f(rnd()), f(rnd()), f(rnd()));
        case 'f32':
          return f(rnd());
        default:
          return Math.floor(rnd() * 2 ** 32);
      }
    }),
  );
}
const flat = (v: unknown): number[] => {
  if (typeof v === 'number') return [v];
  const o = v as Record<string, unknown>;
  if ('forward' in o) return [...flat(o.forward), ...flat(o.mirror)];
  if ('theta' in o) return [...(o.theta as number[]), ...(o.v as number[]), o.kappa as number];
  return Array.from(v as ArrayLike<number>);
};

/** Run every check on `device`. `progress` hears each kernel's name as it starts. */
export async function runGateChecks(
  device: GPUDevice,
  progress: (name: string) => void = () => undefined,
): Promise<Check[]> {
  const compiled = compile(SRC);
  if (!compiled.ok) throw new Error(compiled.diagnostics.map((d) => d.message).join('\n'));
  const checks: Check[] = [];
  for (const fn of compiled.module.functions) {
    progress(fn.name);
    const rows = inputs(fn, ROWS);
    const { outputs, ms } = await runOnGpu(device, lowerToWgsl(fn), rows as never);
    if (fn.name === 'k_verdict') {
      let worstStep = 0;
      let polarityMismatches = 0;
      rows.forEach((row, r) => {
        const a = unpackTrit({ packed: runOnMachine(fn, row as never) as number });
        const b = unpackTrit({ packed: outputs[r] as number });
        if (a.polarity !== b.polarity) polarityMismatches++;
        worstStep = Math.max(
          worstStep,
          Math.round(Math.abs(a.activation - b.activation) * 32767),
          Math.round(Math.abs(a.confidence - b.confidence) * 32767),
        );
      });
      checks.push({
        name: fn.name,
        kind: 'verdict',
        value: polarityMismatches + (worstStep > 1 ? 1 : 0),
        bound: 0,
        pass: polarityMismatches === 0 && worstStep <= 1,
        ms,
      });
    } else if (EXACT.includes(fn.name)) {
      const mismatches = rows.filter(
        (row, r) => flat(runOnMachine(fn, row as never))[0] !== flat(outputs[r])[0],
      ).length;
      checks.push({ name: fn.name, kind: 'exact', value: mismatches, bound: 0, pass: mismatches === 0, ms });
    } else {
      let worst = 0;
      rows.forEach((row, r) => {
        const want = flat(runOnMachine(fn, row as never));
        const got = flat(outputs[r]);
        want.forEach((w, j) => (worst = Math.max(worst, Math.abs(got[j]! - w))));
      });
      const bound = FLOAT_BOUND[fn.name]!;
      checks.push({ name: fn.name, kind: 'float', value: worst, bound, pass: worst < bound, ms });
    }
  }
  return checks;
}
