// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The disassembler and the explanation (guide L12).
 *
 * The test that matters most is the last one: an explanation that disagrees with the runner is worse than
 * no explanation, because it is a confident lie about what the machine did.
 */
import { describe, expect, it } from 'vitest';
import { f32Tensor, programCost, slotF32, slotU32, slotVec4, slotTera } from '@aamt/vortex-vm';
import { compile, type CompiledFn } from '../src/compile';
import { disassemble, explainRun, formatExplanation, formatSlot } from '../src/explain';
import { runOnMachine } from '../src/run';

function only(src: string, name = 'f'): CompiledFn {
  const r = compile(src);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  const fn = r.module.functions.find((x) => x.name === name);
  if (!fn) throw new Error(`no fn ${name}`);
  return fn;
}

const DBL = `module explain
lens technical = (thought, energy, resonance, action)
fn f(x: f32) -> f32 { return x * 2 }`;

describe('the disassembler', () => {
  it('lists the instructions with their names, not their numbers', () => {
    const listing = disassemble(only(DBL));
    expect(listing.length).toBeGreaterThan(0);
    for (const insn of listing) {
      expect(insn.op, `opcode 0x${insn.opcode.toString(16)}`).not.toMatch(/^0x/);
      expect(insn.klass).not.toBe('reserved');
    }
    // `x * 2`: a constant into a register, then a multiply.
    expect(listing.map((i) => i.op)).toEqual(['CONST_F', 'F_MUL']);
  });

  it('resolves a constant to its value, not its pool index', () => {
    const constInsn = disassemble(only(DBL)).find((i) => i.op === 'CONST_F')!;
    expect(constInsn.constant).toBe(2);
    expect(constInsn.poolIndex).toBe(0);
  });

  it('stops at HALT, which is not an instruction a person needs to see', () => {
    expect(disassemble(only(DBL)).some((i) => i.op === 'HALT')).toBe(false);
  });
});

describe('an explanation', () => {
  it('shows the doc’s shape: the arguments, each step, and the cost line', () => {
    const text = formatExplanation(explainRun(only(DBL), [21]));
    expect(text.split('\n')[0]).toBe('f(21) → 42');
    expect(text).toMatch(/CONST_F\s+r1 ← 2/);
    expect(text).toMatch(/F_MUL\s+r2 ← 42/);
    expect(text).toMatch(/cost \d+ from the cost table · \d+ steps? executed/);
    expect(text).toContain('features: core');
    expect(text).toContain('no weights read');
    expect(text).toContain('replayable');
  });

  it('counts the halt in the cost and not in the listing, and says both numbers', () => {
    // The cost table charges one for the trailing HALT: a real instruction the machine executes and not
    // one a person needs to read. Printing one number would be a puzzle, so the footer prints two.
    const fn = only(DBL);
    const e = explainRun(fn, [21]);
    expect(e.cost).toBe(programCost(fn.program));
    expect(e.instructions).toBe(e.steps.length);
    expect(e.cost).toBe(e.instructions + 1);
    expect(formatExplanation(e)).toContain(`${e.cost} from the cost table · ${e.instructions} steps executed`);
  });

  it('reads its cost from F4’s one table, so it cannot disagree with a budget', () => {
    const fn = only(DBL);
    expect(explainRun(fn, [21]).cost).toBe(programCost(fn.program));
  });

  it('names the features the program needs, including core', () => {
    // `core` is always there: the control class is why a program can move a value at all.
    const e = explainRun(only(`module m\nfn f(x: f32) -> f32 { return exp(x) }`), [1]);
    expect(e.features).toEqual(['core', 'scalar', 'math']);
  });

  it('says how many weights a read-out touches, and can bind them', () => {
    expect(explainRun(only(DBL), [1]).weights).toBe(0);
    const readout = only(`module m
weights W: f32[4, 4] = "w"
fn f() -> f32 { return wat(W, 0, 1) }`);
    const tensor = f32Tensor(Float32Array.from({ length: 16 }, (_, k) => k / 16), 4, 4);
    const e = explainRun(readout, [], { weights: [tensor] });
    expect(e.weights).toBe(1);
    expect(e.result).toBe(String(1 / 16));
    // And without the tensor it traps rather than inventing a value: a read-out that cannot be
    // explained is the interesting kind, which is why the explainer takes weights at all.
    expect(() => explainRun(readout, [])).toThrow(/not bound/);
  });

  it('explains a refusal as a refusal, because that is what the machine did', () => {
    // A program whose body the machine cannot finish must not produce a half-explanation.
    const fn = only(`module m\nfn f(x: f32) -> f32 { return x }`);
    expect(() => explainRun(fn, [1, 2])).toThrow(/takes 1 argument/);
  });
});

describe('formatting a value', () => {
  it('prints numbers exactly rather than tidily', () => {
    // The shortest round-trip form, which is the number: tidying it would hide the one thing that
    // matters on a platform built on bit-exactness.
    expect(formatSlot(slotF32(0.1 + 0.2))).toBe('0.30000000000000004');
    expect(formatSlot(slotF32(42))).toBe('42');
    expect(formatSlot(slotU32(4294967295))).toBe('4294967295');
  });

  it('prints vectors and strands in a form a person can read', () => {
    expect(formatSlot(slotVec4([1, 2, 3, 4]))).toBe('[1, 2, 3, 4]');
    const reg = slotTera({ theta: [0, 0, 0, 0], v: [0.5, 0.5, 0.5, 0.5], kappa: 0.0625 } as never);
    expect(formatSlot(reg)).toContain('tera(v=[0.5, 0.5, 0.5, 0.5]');
    expect(formatSlot(reg)).toContain('κ=0.0625');
  });
});

describe('the trace agrees with the runner', () => {
  it('produces the same result as running the program, for a spread of inputs', () => {
    // If these two ever diverge, the explanation is a confident lie about what the machine did.
    const fn = only(DBL);
    for (const x of [0, -0, 1, -1, 0.5, 1e308, -1e308, 1 / 3, 21]) {
      expect(explainRun(fn, [x]).result, `f(${x})`).toBe(String(runOnMachine(fn, [x])));
    }
  });

  it('agrees on a program with a loop, where the step count is the unrolled body', () => {
    const src = `module m
fn f() -> f32 {
  let a = [1.0, 2.0, 3.0, 4.0]
  let s: f32 = 0.0
  for i in 0..4 { s = s + a[i] }
  return s
}`;
    const fn = only(src);
    const e = explainRun(fn, []);
    expect(e.result).toBe('10');
    expect(String(runOnMachine(fn, []))).toBe('10');
    // Nine steps for four additions and five constants, plus the halt the cost table charges for.
    expect(e.instructions).toBe(e.steps.length);
    expect(e.cost).toBe(programCost(fn.program));
  });
});
