// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The deterministic math: `floor`, `sqrt`, `exp`, `rand`, and the heads they build (`mod`, `sigmoid`,
 * `tanh`).
 *
 * The point of these is not accuracy, it is that the same input gives the same bits on every backend
 * (see `deterministic.ts`). So each test asserts both halves: the value is right to the table's
 * precision, **and** the Machine and the lowered code agree exactly (`Object.is`, like `differ`).
 *
 * This is the pair the design's §12 calls out as unlocking "real model use": `wdot` reads weights and
 * `tanh` turns the sum into a score, so a tiny learned head is expressible with no new syntax.
 */
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import { compile, runOnMachine, toFunction, type CompiledFn } from '../src/index';
import { lcg } from './helpers';

const MODULE = `module math
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
`;

function fn(src: string, name = 'f'): CompiledFn {
  const r = compile(`${MODULE}${src}`);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  return r.module.functions.find((x) => x.name === name)!;
}

/** The Machine and the lowered code must agree bit-for-bit on every sample. */
function parity(f: CompiledFn, samples: readonly (readonly number[])[]): void {
  const lowered = toFunction(f, alu);
  for (const args of samples) {
    const vm = runOnMachine(f, args) as number;
    const ts = lowered(...args) as number;
    expect(Object.is(ts, vm), `${f.name}(${args.join(', ')}) → ${String(vm)} vs ${String(ts)}`).toBe(true);
  }
}

describe('floor, sqrt, exp and rand', () => {
  it('floor is the greatest whole number ≤ x, exactly', () => {
    const f = fn(`fn f(x: f32) -> f32 { return floor(x) }`);
    expect(runOnMachine(f, [2.7])).toBe(2);
    expect(runOnMachine(f, [-2.1])).toBe(-3);
    expect(runOnMachine(f, [0])).toBe(0);
    parity(f, [[2.7], [-2.1], [0], [1e-9], [1e9]]);
  });

  it('sqrt is correctly rounded, and NaN below zero', () => {
    const f = fn(`fn f(x: f32) -> f32 { return sqrt(x) }`);
    expect(runOnMachine(f, [9])).toBe(3);
    expect(Number.isNaN(runOnMachine(f, [-1]) as number)).toBe(true);
    parity(f, [[9], [2], [0], [1e-6], [-1]]);
  });

  it('exp is e^x to the table precision, exact at 0 and at the infinities', () => {
    const f = fn(`fn f(x: f32) -> f32 { return exp(x) }`);
    expect(runOnMachine(f, [0])).toBe(1);
    const rnd = lcg(11);
    for (let s = 0; s < 200; s++) {
      const x = rnd() * 20 - 10;
      const got = runOnMachine(f, [x]) as number;
      // Relative, not absolute: exp(6.9) is ~1000, so a 3e-9 relative error is 3e-6 absolute, and the
      // table's accuracy is stated relative to the value.
      expect(Math.abs(got - Math.exp(x)) / Math.exp(x), `x=${x}`).toBeLessThan(1e-8);
    }
    parity(f, [[0], [1], [-1], [10], [-10], [700]]);
  });

  it('rand is replayable — the same (seed, tick) is the same value — and varies', () => {
    const f = fn(`fn f(seed: u32, tick: u32) -> f32 { return rand(seed, tick) }`);
    expect(runOnMachine(f, [7, 3])).toBe(runOnMachine(f, [7, 3]));
    expect(runOnMachine(f, [7, 4])).not.toBe(runOnMachine(f, [7, 3]));
    const v = runOnMachine(f, [7, 3]) as number;
    expect(v).toBeGreaterThanOrEqual(0);
    expect(v).toBeLessThan(1);
    parity(f, [
      [7, 3],
      [0, 0],
      [0xffffffff, 0xffffffff],
    ]);
  });
});

describe('the heads the table builds', () => {
  it('mod takes the sign of the divisor', () => {
    const f = fn(`fn f(a: f32, b: f32) -> f32 { return mod(a, b) }`);
    expect(runOnMachine(f, [7, 3])).toBe(1);
    expect(runOnMachine(f, [-7, 3])).toBe(2);
    expect(runOnMachine(f, [7, -3])).toBe(-2);
    parity(f, [[7, 3], [-7, 3], [7, -3], [0.5, 0.2]]);
  });

  it('sigmoid is a gate in [0,1], monotone, 0.5 at 0', () => {
    const f = fn(`fn f(x: f32) -> f32 { return sigmoid(x) }`);
    expect(runOnMachine(f, [0]) as number).toBeCloseTo(0.5, 6);
    expect(runOnMachine(f, [100]) as number).toBeGreaterThan(0.999);
    expect(runOnMachine(f, [-100]) as number).toBeLessThan(0.001);
    expect(runOnMachine(f, [-1]) as number).toBeLessThan(runOnMachine(f, [1]) as number);
    parity(f, [[0], [1], [-1], [5], [-5]]);
  });

  it('tanh is a score in [−1,1], 0 at 0, saturating', () => {
    const f = fn(`fn f(x: f32) -> f32 { return tanh(x) }`);
    expect(runOnMachine(f, [0])).toBe(0);
    expect(runOnMachine(f, [20]) as number).toBeGreaterThan(0.999);
    expect(runOnMachine(f, [-20]) as number).toBeLessThan(-0.999);
    parity(f, [[0], [1], [-1], [20], [-20]]);
  });

  it('a tiny head: an array read-out summed through a loop and scored through tanh', () => {
    const f = fn(`fn f(a: f32, b: f32, c: f32, d: f32) -> f32 {
      let xs = [a, b, c, d]
      let total: f32 = 0.0
      for i in 0..4 { total = total + xs[i] }
      return tanh(total)
    }`);
    expect(runOnMachine(f, [0, 0, 0, 0])).toBe(0);
    expect(runOnMachine(f, [1, 2, 3, 4]) as number).toBeGreaterThan(0.999);
    expect(runOnMachine(f, [-1, -2, -3, -4]) as number).toBeLessThan(-0.999);
    const lowered = toFunction(f, alu);
    expect(Object.is(lowered(1, 2, 3, 4), runOnMachine(f, [1, 2, 3, 4]))).toBe(true);
  });
});
