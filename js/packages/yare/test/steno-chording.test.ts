// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import {
  WESLYN_MATH_INTRINSICS_CATALOG,
  WESLYN_STENO_CHORDING_INTRINSICS_CATALOG,
  compile,
  compileWeslynSovereignStenoChordingKernel,
  runOnMachine,
  toFunction,
} from '../src/index';

describe('Native .weslyn & .yare TERA Stenographic Chording & Hypercube Math', () => {
  it('compiles sovereign_steno_hypercube_gate across all 8 .weslyn targets while preserving the 24-intrinsic core catalog', () => {
    expect(WESLYN_MATH_INTRINSICS_CATALOG.length).toBe(24);
    expect(WESLYN_STENO_CHORDING_INTRINSICS_CATALOG.length).toBe(3);

    const res = compileWeslynSovereignStenoChordingKernel();
    expect(res.wingsVerified).toBe(true);
    expect(res.targetsCompiledCount).toBe(8);
    expect(res.sampleHighResonanceScore).toBeGreaterThan(res.sampleDistantCellScore * 4);
    expect(res.targets.ts).toContain('$weslynStenoOduNeighbor');
    expect(res.targets.ts).toContain('$weslynStenoPackStroke');
    expect(res.targets.wgsl).toContain('weslyn_steno_odu_neighbor');
    expect(res.targets.rust).toContain('fn weslyn_steno_odu_neighbor');
    expect(res.targets.cpp).toContain('weslyn_steno_pack_stroke');
  });

  it('compiles steno_chord_resonance natively in .yare with bit-identical Machine vs Lowered TS parity', () => {
    const src = `
      module steno_parity_check
      lens wisdom = (thought, emotion, reason, action)
      fn score_chord(d_fr: f32, ham: f32, log_freq: f32, stride: f32) -> f32 {
        return steno_chord_resonance(d_fr, ham, log_freq, stride)
      }
    `;
    const r = compile(src);
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    const fnSpec = r.module.functions.find((f) => f.name === 'score_chord')!;
    const jsFn = toFunction(fnSpec, alu);
    const samples: [number, number, number, number][] = [
      [0.0, 0.0, 2.0, 4.0],
      [0.25, 1.0, 1.5, 3.0],
      [1.4, 5.0, 0.2, 2.0],
    ];
    for (const args of samples) {
      const vmVal = runOnMachine(fnSpec, args) as number;
      const tsVal = jsFn(...args) as number;
      expect(Object.is(vmVal, tsVal)).toBe(true);
    }
  });
});
