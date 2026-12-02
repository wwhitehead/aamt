// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * `abs` and `clamp` — the half of "deterministic math" that needs no new opcode.
 *
 * Both compose from the ALU the machine already has (`max`, `min`, and `neg` as `x · −1`), so they are
 * compile-time forms like `breath`: no instruction is added, no backend changes, and parity is
 * automatic because the emitted instructions are the ones already proved. The transcendentals
 * (`sqrt`, `exp`, `tanh`, `sigmoid`) and `rand` are **not** here: they need a table the machine does
 * not have yet, and the design's own note is that table precision is where parity bugs hide.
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

describe('abs and clamp compose from min/max', () => {
  it('abs is |x|, identically on the Machine and the lowered code', () => {
    const f = fn(`fn f(x: f32) -> f32 { return abs(x) }`);
    expect(runOnMachine(f, [-3.5])).toBe(3.5);
    expect(runOnMachine(f, [2.5])).toBe(2.5);
    const lowered = toFunction(f, alu);
    const rnd = lcg(3);
    for (let s = 0; s < 120; s++) {
      const x = rnd() * 20 - 10;
      expect(Object.is(lowered(x), runOnMachine(f, [x])), `sample ${s}`).toBe(true);
    }
  });

  it('clamp holds a value inside [lo, hi]', () => {
    const f = fn(`fn f(x: f32, lo: f32, hi: f32) -> f32 { return clamp(x, lo, hi) }`);
    expect(runOnMachine(f, [5, 0, 1])).toBe(1);
    expect(runOnMachine(f, [-5, 0, 1])).toBe(0);
    expect(runOnMachine(f, [0.5, 0, 1])).toBe(0.5);
  });

  it('composes with a loop — a sum of absolute values', () => {
    const f = fn(`fn f(a: f32, b: f32) -> f32 {
      let xs = [a, b]
      let total: f32 = 0.0
      for i in 0..2 { total = total + abs(xs[i]) }
      return total
    }`);
    expect(runOnMachine(f, [-3, 4])).toBe(7);
  });

  it('refuses a wrong arity rather than guessing', () => {
    const r = compile(`${MODULE}fn f(x: f32) -> f32 { return clamp(x, 1.0) }`);
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.diagnostics[0]!.message).toMatch(/clamp takes 3 arguments/);
  });
});
