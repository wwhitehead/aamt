// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Bounded loops and fixed-size arrays.
 *
 * A `for` with a literal bound **unrolls**, so a loop is a straight line and `i` is a compile-time
 * constant in every iteration. That is what makes `a[i]` a static register read and `a[i] = e` a fresh
 * register — which is what lets an array exist at all in an ISA with no addressing mode. These tests
 * pin the three consequences: the cost is exact, parity is automatic (the emitted instructions are the
 * ones already proved across backends), and an index that would need a runtime value is refused by
 * name rather than approximated.
 */
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import { compile, runOnMachine, toFunction, type CompiledFn } from '../src/index';
import { lcg } from './helpers';

const MODULE = `module loops
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
`;

function fn(src: string, name = 'f'): CompiledFn {
  const r = compile(`${MODULE}${src}`);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  const f = r.module.functions.find((x) => x.name === name);
  if (!f) throw new Error(`no fn ${name}`);
  return f;
}

function refusal(src: string): string {
  const r = compile(`${MODULE}${src}`);
  if (r.ok) throw new Error('expected a refusal, got a compile');
  return r.diagnostics.map((d) => d.message).join('\n');
}

describe('a bounded loop is a straight line', () => {
  it('costs exactly one body per iteration, so the admission cap still bounds it', () => {
    const src = (n: number) =>
      `fn f(x: f32) -> f32 { let a: f32 = 0.0 for i in 0..${n} { a = a + x } return a }`;
    const one = fn(src(1)).code.length;
    const two = fn(src(2)).code.length;
    const eight = fn(src(8)).code.length;
    const perIteration = two - one;
    expect(perIteration).toBeGreaterThan(0);
    // Eight iterations cost the one-iteration prologue plus exactly eight bodies.
    expect(eight - one).toBe(7 * perIteration);
  });

  it('sums an array through a loop, bit-identically on the Machine and the lowered code', () => {
    const f = fn(`fn f(a: f32, b: f32, c: f32, d: f32) -> f32 {
      let xs = [a, b, c, d]
      let total: f32 = 0.0
      for i in 0..4 { total = total + xs[i] }
      return total
    }`);
    const lowered = toFunction(f, alu);
    const rnd = lcg(7);
    for (let s = 0; s < 200; s++) {
      const args = [rnd(), rnd(), rnd(), rnd()].map((v) => v * 8 - 4);
      expect(Object.is(lowered(...args), runOnMachine(f, args)), `sample ${s}`).toBe(true);
    }
    expect(runOnMachine(f, [1, 2, 3, 4])).toBe(10);
  });

  it('carries a name across iterations, and a[i] = e replaces the element', () => {
    const sum = fn(`fn f(x: f32) -> f32 {
      let a = [0.0, 0.0, 0.0]
      for i in 0..3 { a[i] = x * 2.0 }
      return a[2]
    }`);
    expect(runOnMachine(sum, [2.5])).toBe(5);

    const running = fn(`fn f(x: f32) -> f32 {
      let acc: f32 = 1.0
      for i in 0..3 { acc = acc * x }
      return acc
    }`);
    expect(runOnMachine(running, [2])).toBe(8);
  });

  it('nests, and an inner loop sees the outer iteration as a constant', () => {
    const f = fn(`fn f(x: f32) -> f32 {
      let acc: f32 = 0.0
      for i in 0..3 {
        for j in 0..2 { acc = acc + x }
      }
      return acc
    }`);
    expect(runOnMachine(f, [1])).toBe(6);
  });

  it('reads a whole vector through a splat and a loop', () => {
    const f = fn(`fn f(x: f32) -> f32 {
      let xs = [x; 4]
      let total: f32 = 0.0
      for i in 0..4 { total = total + xs[i] }
      return total
    }`);
    expect(runOnMachine(f, [1.5])).toBe(6);
  });
});

describe('what a loop refuses, by name', () => {
  it('refuses an index that is not a compile-time constant', () => {
    expect(refusal(`fn f(x: f32, i: f32) -> f32 { let a = [1.0, 2.0] return a[i] }`)).toMatch(
      /index is a compile-time constant/,
    );
  });

  it('refuses an index outside the array', () => {
    expect(refusal(`fn f() -> f32 { let a = [1.0, 2.0] return a[5] }`)).toMatch(
      /outside a's 2 element/,
    );
  });

  it('refuses a loop that counts backwards', () => {
    expect(
      refusal(`fn f(x: f32) -> f32 { let a: f32 = x for i in 4..0 { a = a + 1.0 } return a }`),
    ).toMatch(/counts backwards/);
  });

  it('refuses a non-constant array length', () => {
    expect(refusal(`fn f(x: f32) -> f32 { let n: f32 = x let a = [0.0; n] return a[0] }`)).toMatch(
      /whole number of elements/,
    );
  });

  it('refuses rebinding a name outside a loop', () => {
    expect(refusal(`fn f(x: f32) -> f32 { let a: f32 = x a = 1.0 return a }`)).toMatch(/bound once/);
  });

  it('refuses a return inside a loop (a loop has no branch)', () => {
    expect(
      refusal(`fn f(x: f32) -> f32 { let a: f32 = x for i in 0..2 { return a } return a }`),
    ).toMatch(/last statement of the function/);
  });

  it('refuses an array as a parameter or a result', () => {
    expect(refusal(`fn f(a: [f32; 2]) -> f32 { return a[0] }`)).toMatch(/parameter a is \[f32; 2\]/);
    expect(refusal(`fn f(x: f32) -> [f32; 2] { return [x, x] }`)).toMatch(/returns an array/);
  });

  it('refuses an array where a builtin takes one register', () => {
    expect(
      refusal(`fn f(x: f32) -> f32 { let a = [x, x] return min(a, x) }`),
    ).toMatch(/is an array, and a builtin takes one register/);
  });
});
