// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import vm from 'node:vm';
import { describe, expect, it } from 'vitest';
import {
  ALTITUDE_BUMP_WESLYN_SOURCE,
  SHORE_FOAM_WESLYN_SOURCE,
  WATER_ALPHA_WESLYN_SOURCE,
  WESLYN_TERRAIN_WATER_SOURCE,
  WeslynSyntaxError,
  YARE_WATER_SHADING_SOURCE,
  compileWeslyn,
  compileYareGraphicsModule,
  evaluateWeslynKernel,
  parseWeslyn,
  parseWeslynExpr,
} from '../src';

/**
 * Strip TypeScript-only annotations from `compileWeslyn(src).targets.ts` so we can execute
 * the genuinely emitted code inside Node's isolated `vm` context and verify exact runtime
 * equivalence against `evaluateWeslynKernel`.
 */
function instantiateEmittedTsModule(tsCode: string): Record<string, (...args: number[]) => number> {
  const jsCode = tsCode
    .replace(/^\/\/.*$/gm, '')
    .replace(/\bexport\s+function\s+/g, 'exports.')
    .replace(/exports\.([A-Za-z0-9_]+)\s*\(([^)]*)\)\s*:\s*number/g, (_m, name: string, params: string) => {
      const cleanParams = params.replace(/:\s*number/g, '');
      return `exports.${name} = function ${name}(${cleanParams})`;
    })
    .replace(/function\s+(\$[A-Za-z0-9_]+)\s*\(([^)]*)\)\s*:\s*number/g, (_m, name: string, params: string) => {
      const cleanParams = params.replace(/:\s*number/g, '');
      return `function ${name}(${cleanParams})`;
    });

  const exportsObj: Record<string, (...args: number[]) => number> = {};
  vm.runInNewContext(jsCode, { exports: exportsObj, Math });
  return exportsObj;
}

describe('Real .weslyn Recursive-Descent Expression Parser & Multi-Target AST Compiler (§12.6)', () => {
  it('parses operator precedence, unary/binary/comparison/logical ops, if/else, ternary, select, and all 17 math builtins', () => {
    const exprAst = parseWeslynExpr('-a + b * c <= 10.0 && !(d == 0.0) ? select(flag, 1.0, 2.0) : 3.0');
    expect(exprAst.kind).toBe('select');

    const complexKernel = `
      realm test.math.comprehensive

      @wings(hz: 528, weight: 72, under: 528)
      kernel full_math_suite(x: f32, y: f32, mode: f32) -> f32 {
        let base = abs(x) + 1.0;
        let trig = sin(x) * cos(y) + pow(base, 1.5);
        let logs = log(exp(clamp(x, -2.0, 2.0))) + sqrt(max(0.0, y * y + 0.25));
        let grid = floor(x) + ceil(y) + fract(x * 1.37) + (abs(x) % 2.0);
        let interp = mix(0.2, 0.8, saturate(smoothstep(-1.0, 1.0, x))) + lerp(1.0, 3.0, 0.25);

        if (mode < 0.0 && !(x == y)) {
          let branch_a = min(trig, logs);
          return branch_a - 0.5;
        } else if (mode >= 1.0 || x != 0.0) {
          let sel = select(x > y, grid, interp);
          return (x <= y ? sel * 0.5 : sel * 1.25);
        } else {
          return 42.0;
        }
      }
    `;

    const parsed = parseWeslyn(complexKernel);
    expect(parsed.kernels).toHaveLength(1);
    expect(parsed.kernels[0]!.isNumericKernel).toBe(true);
    expect(parsed.kernels[0]!.astBody?.length).toBeGreaterThanOrEqual(6);

    const compiled = compileWeslyn(complexKernel);
    expect(compiled.wingsVerified).toBe(true);

    // Ensure it did NOT emit the legacy hardcoded TERA template (`0.62` / `0.38` / `TeraVec4`)
    expect(compiled.targets.ts).not.toContain('TeraVec4');
    expect(compiled.targets.wgsl).not.toContain('WeslynNode');
    expect(compiled.targets.rust).not.toContain('WeslynTeraState');
    expect(compiled.targets.cpp).not.toContain('TeraCacheLine');

    // Verify all 4 compiled targets genuinely lower the AST constructs
    expect(compiled.targets.wgsl).toContain('fn full_math_suite(x: f32, y: f32, mode: f32) -> f32');
    expect(compiled.targets.wgsl).toContain('smoothstep(');
    expect(compiled.targets.wgsl).toContain('saturate(');
    expect(compiled.targets.wgsl).toContain('fract(');
    expect(compiled.targets.wgsl).toContain('select(');
    expect(compiled.targets.rust).toContain('pub fn full_math_suite(x: f32, y: f32, mode: f32) -> f32');
    expect(compiled.targets.rust).toContain('.powf(');
    expect(compiled.targets.cpp).toContain('inline float full_math_suite(float x, float y, float mode) noexcept');
    expect(compiled.targets.cpp).toContain('std::fmod(');

    // Execute the emitted TypeScript module and compare against the CSP-safe AST evaluator
    const emittedFns = instantiateEmittedTsModule(compiled.targets.ts);
    const samples: readonly [number, number, number][] = [
      [-1.4, 0.7, -1.0],
      [0.0, 0.0, 0.0],
      [0.65, -0.3, 1.5],
      [2.2, 3.1, 0.2],
      [-0.25, -1.8, 2.0],
    ];
    for (const [x, y, mode] of samples) {
      const ref = evaluateWeslynKernel(parsed, [x, y, mode]);
      const tsOut = emittedFns['full_math_suite']!(x, y, mode);
      expect(tsOut).toBeCloseTo(ref, 12);
      // Also test named-argument object invocation in evaluateWeslynKernel
      expect(evaluateWeslynKernel(parsed.kernels[0]!, { x, y, mode })).toBeCloseTo(ref, 12);
    }
  });

  it('compiles and verifies real terrain/water .weslyn kernels (water_alpha_weslyn, shore_foam_weslyn, altitude_bump_weslyn)', () => {
    const unified = compileWeslyn(WESLYN_TERRAIN_WATER_SOURCE);
    expect(unified.kernelCount).toBe(3);
    expect(unified.wingsVerified).toBe(true);

    // Check WGSL syntax for all three kernels
    expect(unified.targets.wgsl).toContain('fn water_alpha_weslyn(depth: f32) -> f32');
    expect(unified.targets.wgsl).toContain('fn shore_foam_weslyn(depth: f32) -> f32');
    expect(unified.targets.wgsl).toContain('fn altitude_bump_weslyn(base_level: f32, altitude_m: f32) -> f32');
    expect(unified.targets.wgsl).toContain('@compute @workgroup_size(64)');
    expect(unified.targets.wgsl).toContain('exp(');
    expect(unified.targets.wgsl).toContain('smoothstep(');
    expect(unified.targets.wgsl).toContain('select(saturate(foam), 0.0, (depth <= 0.0))');
    expect(unified.targets.wgsl).toContain('mix(0.16, 1.0, fade)');

    // Execute emitted TypeScript and compare against both evaluateWeslynKernel AND Yare's shipped water shaders!
    const tsFns = instantiateEmittedTsModule(unified.targets.ts);
    const yareWater = compileYareGraphicsModule(YARE_WATER_SHADING_SOURCE);

    // Dry ground (depth <= 0) returns 0 alpha and 0 foam in .weslyn
    expect(evaluateWeslynKernel(WATER_ALPHA_WESLYN_SOURCE, [-0.5])).toBe(0);
    expect(tsFns['water_alpha_weslyn']!(-0.5)).toBe(0);
    expect(evaluateWeslynKernel(SHORE_FOAM_WESLYN_SOURCE, [0])).toBe(0);
    expect(tsFns['shore_foam_weslyn']!(0)).toBe(0);

    // Positive water depths match Beer-Lambert optical absorption & shoreline foam
    for (const depth of [0.05, 0.2, 0.5, 1.5, 5.0, 20.0]) {
      const refAlpha = evaluateWeslynKernel(WESLYN_TERRAIN_WATER_SOURCE, [depth], 'water_alpha_weslyn');
      const tsAlpha = tsFns['water_alpha_weslyn']!(depth);
      const yareAlpha = yareWater.fns['water_alpha']!.run(depth) as number;
      expect(tsAlpha).toBeCloseTo(refAlpha, 12);
      expect(refAlpha).toBeCloseTo(yareAlpha, 6);

      const refFoam = evaluateWeslynKernel(WESLYN_TERRAIN_WATER_SOURCE, [depth], 'shore_foam_weslyn');
      const tsFoam = tsFns['shore_foam_weslyn']!(depth);
      const yareFoam = yareWater.fns['shore_foam']!.run(depth) as number;
      expect(tsFoam).toBeCloseTo(refFoam, 12);
      expect(refFoam).toBeCloseTo(yareFoam, 6);
    }

    // Altitude ripple normal-map LOD fade matches across .weslyn evaluator, emitted TS, and Yare
    for (const [base, alt] of [
      [0.8, 5],
      [0.8, 60],
      [0.8, 120],
      [0.8, 220],
    ] as const) {
      const refBump = evaluateWeslynKernel(ALTITUDE_BUMP_WESLYN_SOURCE, [base, alt]);
      const tsBump = tsFns['altitude_bump_weslyn']!(base, alt);
      const yareBump = yareWater.fns['altitude_bump_level']!.run(base, alt) as number;
      expect(tsBump).toBeCloseTo(refBump, 12);
      expect(refBump).toBeCloseTo(yareBump, 6);
    }
  });

  it('supports expression-valued if/else blocks and rejects malformed .weslyn syntax or wrong builtin arities', () => {
    const src = `
      realm test.if_expr
      kernel step_band(h: f32) -> f32 {
        let w = if (h < 10.0) { 0.25 } else { 0.75 };
        return w * 2.0;
      }
    `;
    const compiled = compileWeslyn(src);
    const fns = instantiateEmittedTsModule(compiled.targets.ts);
    expect(evaluateWeslynKernel(src, [4])).toBe(0.5);
    expect(evaluateWeslynKernel(src, [15])).toBe(1.5);
    expect(fns['step_band']!(4)).toBe(0.5);
    expect(fns['step_band']!(15)).toBe(1.5);
    expect(compiled.targets.wgsl).toContain('select(0.75, 0.25, (h < 10.0))');

    expect(() =>
      parseWeslyn(`
        realm test.bad_arity
        kernel bad(x: f32) -> f32 {
          return smoothstep(0.0, x);
        }
      `),
    ).toThrow(WeslynSyntaxError);
  });
});
