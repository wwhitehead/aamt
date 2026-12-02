// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Math & logic derived forms (`MATH_FORMS`): what a visual graph needs so it never loses a node when it targets Yare.
 *
 * Each form composes from instructions already proved across backends — no opcode is added — so the two things worth
 * pinning are: (1) the value is right, against JavaScript's `Math` within f32 precision, and (2) the reference Machine
 * and the lowered code agree **bit for bit** (`Object.is`), which is what "no new parity risk" means.
 */
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import { compile, runOnMachine, toFunction, type CompiledFn } from '../src/index';
import { lcg } from './helpers';

const MODULE = `module mathforms
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
`;

function fn(src: string, name = 'f'): CompiledFn {
  const r = compile(`${MODULE}${src}`);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  return r.module.functions.find((x) => x.name === name)!;
}

/** Machine ≡ lowered bit for bit, and the value within `tol` (relative above 1, absolute below) of `ref`. */
function prove(f: CompiledFn, samples: readonly number[][], ref: (...a: number[]) => number, tol: number): void {
  const lowered = toFunction(f, alu) as (...a: number[]) => number;
  for (const args of samples) {
    const m = runOnMachine(f, args) as number;
    const l = lowered(...args);
    expect(Object.is(m, l), `machine ${m} vs lowered ${l} at ${args}`).toBe(true);
    const want = ref(...args);
    const err = Math.abs(m - want) / Math.max(1, Math.abs(want));
    expect(err, `${f.name}(${args}) = ${m}, want ${want}`).toBeLessThanOrEqual(tol);
  }
}

const samples = (n: number, lo: number, hi: number, arity = 1, seed = 7): number[][] => {
  const r = lcg(seed);
  return Array.from({ length: n }, () => Array.from({ length: arity }, () => lo + (hi - lo) * r()));
};

describe('transcendentals', () => {
  it('sin and cos over many turns', () => {
    prove(fn('fn f(x: f32) -> f32 { return sin(x) }'), samples(300, -50, 50), Math.sin, 2e-6);
    prove(fn('fn f(x: f32) -> f32 { return cos(x) }'), samples(300, -50, 50), Math.cos, 2e-6);
  });
  it('tan away from its poles', () => {
    prove(fn('fn f(x: f32) -> f32 { return tan(x) }'), samples(200, -1.4, 1.4), Math.tan, 1e-5);
  });
  it('atan, atan2 (all quadrants and the axes), asin, acos', () => {
    prove(fn('fn f(x: f32) -> f32 { return atan(x) }'), samples(300, -100, 100), Math.atan, 2e-6);
    prove(fn('fn f(y: f32, x: f32) -> f32 { return atan2(y, x) }'), samples(300, -10, 10, 2), Math.atan2, 2e-6);
    const axes = [[0, 1], [0, -1], [1, 0], [-1, 0], [0, 0], [2, -2], [-2, -2]];
    prove(fn('fn f(y: f32, x: f32) -> f32 { return atan2(y, x) }'), axes, (y, x) => (y === 0 && x < 0 ? Math.PI : Math.atan2(y, x)), 2e-6);
    prove(fn('fn f(x: f32) -> f32 { return asin(x) }'), samples(200, -0.999, 0.999), Math.asin, 1e-5);
    prove(fn('fn f(x: f32) -> f32 { return acos(x) }'), samples(200, -0.999, 0.999), Math.acos, 1e-5);
  });
  it('log, log2, log10, exp2 across many magnitudes', () => {
    const wide = samples(300, -12, 12).map(([e]) => [Math.exp(e!)]);
    prove(fn('fn f(x: f32) -> f32 { return log(x) }'), wide, Math.log, 1e-5);
    prove(fn('fn f(x: f32) -> f32 { return log2(x) }'), wide, Math.log2, 1e-5);
    prove(fn('fn f(x: f32) -> f32 { return log10(x) }'), wide, Math.log10, 1e-5);
    prove(fn('fn f(x: f32) -> f32 { return exp2(x) }'), samples(200, -20, 20), (x) => 2 ** x, 1e-5);
  });
  it('pow: exact integer exponents for any sign of x, general exponents for x > 0', () => {
    prove(fn('fn f(x: f32) -> f32 { return pow(x, 3) }'), samples(200, -5, 5), (x) => x ** 3, 1e-6);
    prove(fn('fn f(x: f32) -> f32 { return pow(x, -2) }'), samples(200, 0.5, 5), (x) => x ** -2, 1e-6);
    prove(fn('fn f(x: f32) -> f32 { return pow(x, 0) }'), [[-3], [0], [7]], () => 1, 0);
    prove(fn('fn f(x: f32, y: f32) -> f32 { return pow(x, y) }'), samples(200, 0.1, 4, 2), (x, y) => x ** y, 2e-5);
  });
});

describe('scalar shaping', () => {
  it('sign, step, ceil, round, trunc', () => {
    prove(fn('fn f(x: f32) -> f32 { return sign(x) }'), [[-3], [0], [2.5]], Math.sign, 0);
    prove(fn('fn f(e: f32, x: f32) -> f32 { return step(e, x) }'), [[1, 0.5], [1, 1], [1, 2]], (e, x) => (x < e ? 0 : 1), 0);
    prove(fn('fn f(x: f32) -> f32 { return ceil(x) }'), samples(100, -9, 9), Math.ceil, 0);
    prove(fn('fn f(x: f32) -> f32 { return round(x) }'), samples(100, -9, 9), (x) => Math.floor(x + 0.5), 0);
    prove(fn('fn f(x: f32) -> f32 { return trunc(x) }'), samples(100, -9, 9), Math.trunc, 0);
  });
});

describe('conditions compose with select and with each other', () => {
  const cases: [string, (a: number, b: number) => boolean][] = [
    ['gt', (a, b) => a > b], ['ge', (a, b) => a >= b], ['le', (a, b) => a <= b], ['eq', (a, b) => a === b], ['ne', (a, b) => a !== b],
  ];
  for (const [name, ref] of cases) {
    it(`${name} as a select condition`, () => {
      const f = fn(`fn f(a: f32, b: f32) -> f32 { return select(${name}(a, b), 1.0, 0.0) }`);
      prove(f, [[1, 2], [2, 1], [2, 2], [-1, -1], [0, -0.5]], (a, b) => (ref(a, b) ? 1 : 0), 0);
    });
  }
  it('and, or, not, b2f', () => {
    const f = fn('fn f(a: f32, b: f32) -> f32 { return b2f(and(gt(a, 0.0), not(gt(b, 0.0)))) + 2.0 * b2f(or(lt(a, 0.0), eq(b, 3.0))) }');
    prove(f, [[1, -1], [1, 1], [-1, 3], [-1, 0], [2, 3]], (a, b) => (a > 0 && !(b > 0) ? 1 : 0) + 2 * (a < 0 || b === 3 ? 1 : 0), 0);
  });
  it('select with two constant arms is now f32 rather than refused', () => {
    prove(fn('fn f(x: f32) -> f32 { return select(lt(x, 1.0), 1.0, 0.0) }'), [[0], [2]], (x) => (x < 1 ? 1 : 0), 0);
  });
});

describe('shadowable, like the graphics forms', () => {
  it('a user function named like a math form still compiles and wins', () => {
    const f = fn('fn step(x: f32) -> f32 { return x + 1.0 }\nfn f(x: f32) -> f32 { return step(x) }');
    expect(runOnMachine(f, [2])).toBe(3);
  });
  it('wrong arity is refused by name', () => {
    const r = compile(`${MODULE}fn f(x: f32) -> f32 { return atan2(x) }`);
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.diagnostics[0]!.message).toMatch(/atan2 takes 2 arguments/);
  });
});
