// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import {
  BUILTINS,
  TERA_WASM_COVERED,
  compile,
  lowerTeraToWasm,
  runOnMachine,
  toFunction,
  toTeraWasmFunction,
  wasmEligible,
  type Builtin,
  type TeraReg,
  type HostDuplex,
} from '../src/index';
import { differ, hostValue, lcg } from './helpers';

function assertTeraBitIdentical(actual: TeraReg, expected: TeraReg): void {
  for (let d = 0; d < 4; d++) {
    expect(Object.is(actual.theta[d], expected.theta[d])).toBe(true);
    expect(Object.is(actual.v[d], expected.v[d])).toBe(true);
  }
  expect(Object.is(actual.kappa, expected.kappa)).toBe(true);
}

describe('Full-Manifold 9-Lane tera & 18-Lane duplex WebAssembly Compiler (wasm-tera-simd)', () => {
  it('compiles 9-lane tera<L> functions (refused by scalar wasm.ts) into WebAssembly with 0-ULP Object.is parity against runOnMachine and toFunction', () => {
    const src = `
      module frontier_tera_wasm

      lens technical = (thought, energy, resonance, action)
      lens wisdom    = (thought, emotion, reason, action)

      fn step_manifold(a: tera<technical>, b: tera<technical>) -> tera<technical> {
        let mid = geodesic(a, b, 0.35)
        let flipped = mirror(mid)
        let d = fr(a, b)
        let c = coherence(mid)
        let m = meji(mid)
        let o = odu(mid)
        let is_low = vetoed(mid, 0.2)
        let chosen = select(lt(d + c, 1.8), mid, flipped)
        let tagged = select(lt_u(m, o), store_kappa(chosen, 0.0625), chosen)
        return tagged
      }

      fn readout_bundle(a: tera<technical>, b: tera<technical>) -> f32 {
        let mid = geodesic(a, b, 0.5)
        let dist = meji_dist(mid)
        let rec = recover(dist)
        let rebuilt = make(rec, technical)
        let h = entropy(rebuilt)
        let r = ri(rebuilt)
        let cm = signed_chirality(rebuilt)
        return fr(rebuilt, b) + lane(rec, 2) + h + r + cm
      }

      fn duplex_resonance(d: duplex<lead: technical, mirror: wisdom>) -> duplex<lead: wisdom, mirror: technical> {
        let div = diverge(d)
        let t = verdict(div, 0.45)
        let s = trit_support(t)
        let swapped = swap(d)
        return swapped
      }
    `;

    const res = compile(src);
    if (!res.ok) throw new Error(res.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
    expect(res.ok).toBe(true);

    const [stepFn, readoutFn, duplexFn] = res.module.functions;
    expect(stepFn).toBeDefined();
    expect(readoutFn).toBeDefined();
    expect(duplexFn).toBeDefined();

    // Confirm scalar wasm.ts refuses all three functions, while lowerTeraToWasm compiles them cleanly
    expect(wasmEligible(stepFn!)).toBe(false);
    expect(wasmEligible(readoutFn!)).toBe(false);
    expect(wasmEligible(duplexFn!)).toBe(false);
    expect(TERA_WASM_COVERED.has('geodesic')).toBe(true);
    expect(TERA_WASM_COVERED.has('diverge')).toBe(true);

    const stepLow = lowerTeraToWasm(stepFn!);
    expect(stepLow.inlineWasmInsnCount).toBeGreaterThanOrEqual(8);
    expect(stepLow.bytes.byteLength).toBeGreaterThan(64);

    const wasmStep = toTeraWasmFunction(stepFn!);
    const tsStep = toFunction(stepFn!, alu) as (a: TeraReg, b: TeraReg) => TeraReg;

    const wasmReadout = toTeraWasmFunction(readoutFn!);
    const tsReadout = toFunction(readoutFn!, alu) as (a: TeraReg, b: TeraReg) => number;

    const wasmDuplex = toTeraWasmFunction(duplexFn!);
    const tsDuplex = toFunction(duplexFn!, alu) as (d: HostDuplex) => HostDuplex;

    const fixtures: readonly [alu.Tera, alu.Tera][] = [
      [
        [0.82, 0.64, 0.31, 0.91],
        [0.19, 0.77, 0.85, 0.44],
      ],
      [
        [0.5, 0.5, 0.5, 0.5],
        [0.12, 0.34, 0.56, 0.78],
      ],
      [
        [0.95, 0.11, 0.48, 0.67],
        [0.23, 0.89, 0.14, 0.62],
      ],
    ];

    for (const [va, vb] of fixtures) {
      const regA = alu.makeReg(va);
      const regB = alu.makeReg(vb);

      const mStep = runOnMachine(stepFn!, [regA, regB]) as TeraReg;
      const tStep = tsStep(regA, regB);
      const wStep = wasmStep(regA, regB) as TeraReg;

      assertTeraBitIdentical(wStep, mStep);
      assertTeraBitIdentical(wStep, tStep);

      const mRead = runOnMachine(readoutFn!, [regA, regB]) as number;
      const tRead = tsReadout(regA, regB);
      const wRead = wasmReadout(regA, regB) as number;

      expect(Object.is(wRead, mRead)).toBe(true);
      expect(Object.is(wRead, tRead)).toBe(true);

      const dupIn: HostDuplex = { forward: regA, mirror: regB };
      const mDup = runOnMachine(duplexFn!, [dupIn]) as HostDuplex;
      const tDup = tsDuplex(dupIn);
      const wDup = wasmDuplex(dupIn) as HostDuplex;

      assertTeraBitIdentical(wDup.forward, mDup.forward);
      assertTeraBitIdentical(wDup.mirror, mDup.mirror);
      assertTeraBitIdentical(wDup.forward, tDup.forward);
      assertTeraBitIdentical(wDup.mirror, tDup.mirror);
    }
  });

  it('achieves 0-ULP Object.is parity across every builtin in BUILTINS against runOnMachine', () => {
    const immDefault: Record<string, number> = {
      n: 8,
      threshold: 0.45,
      t: 0.35,
      kappa: 0.0625,
      floor: 0.15,
      lane: 2,
    };

    const rng = lcg(0x517cc1b7);
    for (const b of BUILTINS) {
      const params: string[] = [];
      const args: string[] = [];
      b.params.forEach((p, i) => {
        if (p.k === 'value') {
          params.push(
            `a${i}: ${p.type === 'tera' ? 'tera<technical>' : p.type === 'duplex' ? 'duplex<lead: technical>' : p.type}`,
          );
          args.push(`a${i}`);
        } else if (p.k === 'imm') {
          args.push(String(immDefault[p.name] ?? 0.5));
        } else {
          args.push('technical');
        }
      });
      const ret = b.result === 'tera' || b.result === 'tera-of-lens-arg' ? 'tera<technical>' : b.result;
      const src = `module sweep
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
fn f(${params.join(', ')}) -> ${ret} { return ${b.name}(${args.join(', ')}) }`;

      const r = compile(src);
      expect(r.ok).toBe(true);
      if (!r.ok) continue;
      const fn = r.module.functions[0]!;
      const wasmFn = toTeraWasmFunction(fn);

      for (let sample = 0; sample < 25; sample++) {
        const callArgs = fn.params.map((p) => hostValue(p.type.t, rng, b.name.startsWith('trit') ? 'trit' : ''));
        const expected = runOnMachine(fn, callArgs);
        const actual = wasmFn(...callArgs);
        expect(differ(actual, expected)).toBeNull();
      }
    }
  });
});
