// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Records: named, typed fields — one register each.
 *
 * An array is a *homogeneous* block of registers; a record is a *heterogeneous, named* one. Both are
 * compile-time notions, so a field read is a static register read and a field write binds a fresh
 * register (SSA): there is no store instruction, no addressing mode, and **no new opcode**, which is why
 * parity across backends is automatic rather than tested into existence.
 *
 * What records buy is the shape of **state**. A citizen's needs, grudges or counters are several named
 * values that must travel together — and, in a table (`[Needs; 4]`), be keyed by index. These tests pin
 * the four consequences: a literal is order-independent, a field is a static position, a table is a flat
 * block, and every way of using a record the emitter has no shape for is refused **by name**.
 */
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import { compile, runOnMachine, toFunction, type CompiledFn } from '../src/index';
import { lcg } from './helpers';

const MODULE = `module records
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
`;

const NEEDS = `record Needs { hunger: f32, thirst: f32 }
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

describe('a record is a block of registers with names', () => {
  it('reads a field, and the field is a static position', () => {
    const f = fn(`${NEEDS}fn f(x: f32) -> f32 { let r = Needs { hunger: x, thirst: 0.25 } return r.hunger + r.thirst }`);
    expect(runOnMachine(f, [0.5])).toBe(0.75);
  });

  it('writes a field with a fresh register, so the file stays single-assignment', () => {
    const f = fn(`${NEEDS}fn f(x: f32) -> f32 {
      let r = Needs { hunger: x, thirst: x }
      r.hunger = x + 1.0
      return r.hunger + r.thirst
    }`);
    expect(runOnMachine(f, [2])).toBe(5);
  });

  it('costs exactly one instruction per computed field, so the admission cap still bounds it', () => {
    // Both fields are read at the end, so both writes are live. The arithmetic is field-to-field, so no
    // constant has to be materialised and the delta is the field's own cost: one F_ADD.
    const src = (extra: boolean) =>
      `${NEEDS}fn f(x: f32) -> f32 {
        let r = Needs { hunger: x, thirst: x }
        r.hunger = r.hunger + r.thirst
        ${extra ? 'r.thirst = r.hunger + r.hunger' : ''}
        return r.hunger + r.thirst
      }`;
    const one = fn(src(false)).code.length;
    const two = fn(src(true)).code.length;
    expect(two - one).toBe(1); // one F_ADD, and the fresh register it binds costs nothing
  });

  it('a field written and never read costs nothing: liveness prunes it like any other instruction', () => {
    const src = (extra: boolean) =>
      `${NEEDS}fn f(x: f32) -> f32 {
        let r = Needs { hunger: x, thirst: x }
        r.hunger = x + 1.0
        ${extra ? 'r.hunger = x + 2.0' : ''}
        return r.hunger + r.thirst
      }`;
    // The first write is replaced by the second, and `Emitter.live()`'s one backward pass drops it —
    // which is exactly the property that makes SSA renaming safe here.
    expect(fn(src(true)).code.length).toBe(fn(src(false)).code.length);
    expect(runOnMachine(fn(src(true)), [0])).toBe(2);
  });

  it('a literal is order-independent: declaration order is what a field position means', () => {
    const f = fn(`${NEEDS}fn f(x: f32) -> f32 {
      let a = Needs { hunger: x, thirst: 0.25 }
      let b = Needs { thirst: 0.25, hunger: x }
      return a.hunger + b.hunger + a.thirst + b.thirst
    }`);
    expect(runOnMachine(f, [1])).toBe(2.5);
  });

  it('holds a u32 as happily as an f32, and the field keeps its type', () => {
    const f = fn(`record Tally { seen: u32, total: f32 }
fn f(x: f32) -> u32 {
  let t = Tally { seen: 0, total: x }
  t.seen = 1
  return t.seen
}`);
    expect(runOnMachine(f, [9])).toBe(1);
  });

  it('is bit-identical on the Machine and the lowered code', () => {
    const f = fn(`${NEEDS}fn f(x: f32) -> f32 {
      let r = Needs { hunger: x, thirst: x * 2.0 }
      r.thirst = r.hunger + 0.5
      return r.thirst
    }`);
    const lowered = toFunction(f, alu);
    const rnd = lcg(11);
    for (let s = 0; s < 200; s++) {
      const x = rnd() * 8 - 4;
      expect(Object.is(lowered(x), runOnMachine(f, [x])), `sample ${s}`).toBe(true);
    }
  });
});


describe('a table: an array of records', () => {
  it('builds one, reads a field, and writes a field of a row', () => {
    const f = fn(`${NEEDS}fn f(x: f32) -> f32 {
      let t = [Needs { hunger: 1.0, thirst: 2.0 }, Needs { hunger: 3.0, thirst: 4.0 }]
      t[1].thirst = x
      return t[0].hunger + t[0].thirst + t[1].hunger + t[1].thirst
    }`);
    expect(runOnMachine(f, [0.5])).toBe(6.5);
  });

  it('replaces a whole row at once, and a splat fills every row', () => {
    const f = fn(`${NEEDS}fn f(x: f32) -> f32 {
      let t = [Needs { hunger: 1.0, thirst: 1.0 }; 3]
      t[2] = Needs { hunger: x, thirst: 0.0 }
      return t[0].hunger + t[1].hunger + t[2].hunger + t[2].thirst
    }`);
    expect(runOnMachine(f, [9])).toBe(11);
  });

  it('costs exactly one body per row in a loop, so a loop over a table is exact', () => {
    const src = (n: number) =>
      `${NEEDS}fn f(x: f32) -> f32 {
        let t = [Needs { hunger: x, thirst: 0.0 }; ${n}]
        let total: f32 = 0.0
        for i in 0..${n} { total = total + t[i].hunger }
        return total
      }`;
    const one = fn(src(1)).code.length;
    const two = fn(src(2)).code.length;
    const five = fn(src(5)).code.length;
    const per = two - one;
    expect(per).toBeGreaterThan(0);
    expect(five - one).toBe(4 * per);
    expect(runOnMachine(fn(src(4)), [0.5])).toBe(2);
  });

  it('carries a row across loop iterations — a citizen’s state, updated in place', () => {
    // The shape the decision pass needs: a row per citizen, written by a loop, read back by name.
    const f = fn(`${NEEDS}fn f(x: f32) -> f32 {
      let t = [Needs { hunger: 0.0, thirst: 0.0 }; 3]
      for i in 0..3 { t[i].hunger = x }
      let total: f32 = 0.0
      for i in 0..3 { total = total + t[i].hunger }
      return total
    }`);
    const lowered = toFunction(f, alu);
    expect(runOnMachine(f, [0.5])).toBe(1.5);
    expect(lowered(0.5)).toBe(1.5);
  });
});


describe('what a record refuses, by name', () => {
  it('refuses a record that is not declared', () => {
    expect(refusal(`fn f(x: f32) -> f32 { let r = Nope { a: x } return x }`)).toMatch(/unknown record 'Nope'/);
  });

  it('refuses a lens where a record literal is written', () => {
    expect(refusal(`fn f(x: f32) -> f32 { let r = technical { a: x } return x }`)).toMatch(
      /technical is a lens, not a record/,
    );
  });

  it('refuses a field the record does not have, and names the ones it does', () => {
    expect(refusal(`${NEEDS}fn f(x: f32) -> f32 { let r = Needs { hunger: x, anger: x } return x }`)).toMatch(
      /Needs has no field 'anger'; it has hunger, thirst\./,
    );
    expect(
      refusal(`${NEEDS}fn f(x: f32) -> f32 { let r = Needs { hunger: x, thirst: x } return r.anger }`),
    ).toMatch(/Needs has no field 'anger'/);
  });

  it('refuses a literal that leaves a field out', () => {
    expect(refusal(`${NEEDS}fn f(x: f32) -> f32 { let r = Needs { hunger: x } return x }`)).toMatch(
      /Needs needs every field: thirst is missing\./,
    );
  });

  it('refuses a field named twice, in the declaration and in a literal', () => {
    expect(refusal(`record T { a: f32, a: f32 }\nfn f(x: f32) -> f32 { return x }`)).toMatch(
      /record T names the field 'a' twice/,
    );
    expect(refusal(`${NEEDS}fn f(x: f32) -> f32 { let r = Needs { hunger: x, hunger: x } return x }`)).toMatch(
      /names the field 'hunger' twice/,
    );
  });

  it('refuses a record with no fields, and one too wide to be registers', () => {
    expect(refusal(`record T { }\nfn f(x: f32) -> f32 { return x }`)).toMatch(/record T has no fields/);
    const wide = Array.from({ length: 257 }, (_, k) => `f${k}: f32`).join(', ');
    expect(refusal(`record T { ${wide} }\nfn f(x: f32) -> f32 { return x }`)).toMatch(
      /a field is a register, and a record holds at most 256/,
    );
  });

  it('refuses a field that is not a scalar: a field is a register', () => {
    expect(refusal(`record T { xs: [f32; 2] }\nfn f(x: f32) -> f32 { return x }`)).toMatch(
      /field xs is \[f32; 2\], and a field is a register/,
    );
    expect(refusal(`${NEEDS}record T { n: Needs }\nfn f(x: f32) -> f32 { return x }`)).toMatch(/field n is Needs \{/);
  });

  it('refuses a record as a parameter or a result: a signature slot is one register', () => {
    expect(refusal(`${NEEDS}fn f(n: Needs) -> f32 { return n.hunger }`)).toMatch(
      /parameter n is Needs \{ hunger: f32, thirst: f32 \}; a parameter is one register, so a record is a local/,
    );
    expect(refusal(`${NEEDS}fn f(x: f32) -> Needs { return Needs { hunger: x, thirst: x } }`)).toMatch(
      /returns a record, and a result is one register/,
    );
  });

  it('refuses a record where a builtin takes one register', () => {
    expect(
      refusal(`${NEEDS}fn f(x: f32) -> f32 { let r = Needs { hunger: x, thirst: x } return min(r, x) }`),
    ).toMatch(/is a record, and a builtin takes one register/);
  });

  it('refuses writing a field on something that is not a record', () => {
    expect(refusal(`fn f(x: f32) -> f32 { let a: f32 = 1.0 a.field = x return a }`)).toMatch(
      /a.field writes a field of a record; 'a' is f32/,
    );
    expect(refusal(`${NEEDS}fn f(x: f32) -> f32 { let t = [Needs { hunger: x, thirst: x }] let s: f32 = 1.0 s[0].hunger = x return s }`)).toMatch(
      /writes a field of a record in an array/,
    );
  });

  it('refuses `record` as a name', () => {
    expect(refusal(`fn f(record: f32) -> f32 { return record }`)).toMatch(/'record' is reserved/);
  });
});
