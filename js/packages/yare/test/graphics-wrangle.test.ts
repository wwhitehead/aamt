// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import {
  YARE_ATMOSPHERE_SOURCE,
  YARE_WATER_SHADING_SOURCE,
  YARE_WEATHERING_SOURCE,
  YARE_WRANGLE_PRESETS,
  compile,
  compileYareGraphicsModule,
  lowerToWgsl,
  runOnMachine,
  runYarePointWrangle,
  toFunction,
} from '../src';

describe('Yare graphics math & wrangle (§6)', () => {
  it('lerp, mix, and smoothstep compile with bit-identical Machine vs JS parity and valid WGSL', () => {
    const src = `
      module test.graphics_math
      fn test_lerp(a: f32, b: f32, t: f32) -> f32 { return lerp(a, b, t) }
      fn test_mix(a: f32, b: f32, t: f32) -> f32 { return mix(a, b, t) }
      fn test_smooth(e0: f32, e1: f32, x: f32) -> f32 { return smoothstep(e0, e1, x) }
    `;
    const compiled = compile(src);
    expect(compiled.ok).toBe(true);
    if (!compiled.ok) return;
    const mod = compiled.module;
    const fnLerp = mod.functions.find((f) => f.name === 'test_lerp')!;
    const fnMix = mod.functions.find((f) => f.name === 'test_mix')!;
    const fnSmooth = mod.functions.find((f) => f.name === 'test_smooth')!;

    const jsLerp = toFunction(fnLerp, alu);
    const jsMix = toFunction(fnMix, alu);
    const jsSmooth = toFunction(fnSmooth, alu);

    for (const [a, b, t] of [
      [10, 20, 0],
      [10, 20, 0.25],
      [10, 20, 0.5],
      [10, 20, 1],
    ] as const) {
      expect(jsLerp(a, b, t)).toBe(runOnMachine(fnLerp, [a, b, t]));
      expect(jsMix(a, b, t)).toBe(jsLerp(a, b, t));
    }

    for (const x of [-1, 0, 0.25, 0.5, 0.75, 1, 2]) {
      const m = runOnMachine(fnSmooth, [0, 1, x]) as number;
      const j = jsSmooth(0, 1, x) as number;
      expect(j).toBe(m);
    }
    expect(jsSmooth(0, 1, 0)).toBe(0);
    expect(jsSmooth(0, 1, 0.5)).toBeCloseTo(0.5, 6);
    expect(jsSmooth(0, 1, 1)).toBe(1);
    expect(jsSmooth(0, 1, -0.5)).toBe(0);
    expect(jsSmooth(0, 1, 2.0)).toBe(1);

    // All three lower cleanly to WGSL compute shaders
    for (const f of [fnLerp, fnMix, fnSmooth]) {
      const wgsl = lowerToWgsl(f);
      expect(wgsl.code).toContain('@compute @workgroup_size(64)');
      expect(wgsl.code).toContain('fn main(');
    }
  });

  it('compiles all three shipped engine/viewer Yare modules to both JS and WGSL', () => {
    const atmo = compileYareGraphicsModule(YARE_ATMOSPHERE_SOURCE);
    const water = compileYareGraphicsModule(YARE_WATER_SHADING_SOURCE);
    const weather = compileYareGraphicsModule(YARE_WEATHERING_SOURCE);

    for (const m of [atmo, water, weather]) {
      for (const [name, fn] of Object.entries(m.fns)) {
        expect(fn.wgsl, `WGSL failed for ${name}: ${fn.wgslError}`).not.toBeNull();
      }
    }

    // Verify physical outputs of compiled Yare water & weathering kernels
    const shallowAlpha = water.fns['water_alpha']!.run(0.3) as number;
    const deepAlpha = water.fns['water_alpha']!.run(20) as number;
    expect(shallowAlpha).toBeLessThan(deepAlpha);
    expect(deepAlpha).toBeGreaterThan(0.95);

    const edgeFoam = water.fns['shore_foam']!.run(0.05) as number;
    const openFoam = water.fns['shore_foam']!.run(2.0) as number;
    expect(edgeFoam).toBeGreaterThan(0.9);
    expect(openFoam).toBe(0);

    const lowAltBump = water.fns['altitude_bump_level']!.run(0.8, 10) as number;
    const highAltBump = water.fns['altitude_bump_level']!.run(0.8, 220) as number;
    expect(highAltBump).toBeLessThan(lowAltBump * 0.25);

    const dryRough = weather.fns['wet_roughness']!.run(0.82, 0, 0) as number;
    const rainFlatRough = weather.fns['wet_roughness']!.run(0.82, 0.9, 0.02) as number;
    const rainCliffRough = weather.fns['wet_roughness']!.run(0.82, 0.9, 0.8) as number;
    expect(dryRough).toBeCloseTo(0.82, 5);
    expect(rainFlatRough).toBeLessThan(0.2);
    expect(rainCliffRough).toBeCloseTo(0.82, 3);

    // Verify atmosphere TERA manifold outputs
    const reg = alu.makeReg([0.7, 0.8, 0.65, 0.75], alu.REFERENCE_TRANSCENDENTALS);
    const warmth = atmo.fns['sun_warmth']!.run(reg) as number;
    const sat = atmo.fns['saturation_lift']!.run(reg) as number;
    expect(warmth).toBeGreaterThan(0.8);
    expect(warmth).toBeLessThan(1.25);
    expect(sat).toBeGreaterThanOrEqual(14);
    expect(sat).toBeLessThanOrEqual(32);
  });

  it('executes real compiled Yare point wrangle presets over 3D geometry buffers', () => {
    for (const [id, src] of Object.entries(YARE_WRANGLE_PRESETS)) {
      const pos = new Float32Array([1, 0.37, 0, 0, 1.62, 1, -1, 2.83, -0.5]);
      const before = Float32Array.from(pos);
      const res = runYarePointWrangle(src, pos, { amplitude: 0.1 });
      expect(res.verticesProcessed, id).toBe(3);
      expect(res.wgslReady, id).toBe(true);
      expect(res.maxDisplacement, id).toBeGreaterThan(0);
      expect(Array.from(pos)).not.toEqual(Array.from(before));
    }
  });
});
