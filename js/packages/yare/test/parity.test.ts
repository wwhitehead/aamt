// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import { ASSIGNED_OPCODES, OPCODE } from '@aamt/vortex-vm';
import {
  BUILTINS,
  WEIGHTS,
  INTERNAL,
  compile,
  runOnMachine,
  toFunction,
  type Builtin,
  type CompiledFn,
} from '../src/index';
import { differ, hostValue, lcg } from './helpers';

/**
 * Parity: for every builtin, the bytecode on the reference Machine and the
 * lowered code produce bit-identical results (Object.is on every lane) over
 * seeded random inputs biased toward the ALU's branch points.
 */

const SAMPLES = 400;
const IMMEDIATES: Readonly<Record<string, readonly number[]>> = {
  n: [1, 4, 8, 1000, 65536],
  threshold: [0.01, 0.25, 0.5, 0.99],
  t: [0, 0.25, 0.5, 0.999, 1],
  kappa: [1e-6, 1 / 81, 1 / 16, 0.5, 1],
  floor: [1e-3, 0.15, 0.5],
  // Every lane, not one: a `LANE` lowering that ignored its immediate would agree with the
  // reference on whichever lane the reference also happened to read, and disagree on the rest.
  lane: [0, 1, 2, 3],
};

function programFor(b: Builtin, imm: number | undefined): string {
  const params: string[] = [];
  const args: string[] = [];
  b.params.forEach((p, i) => {
    if (p.k === 'value') {
      params.push(
        `a${i}: ${p.type === 'tera' ? 'tera<technical>' : p.type === 'duplex' ? 'duplex<lead: technical>' : p.type}`,
      );
      args.push(`a${i}`);
    } else if (p.k === 'imm') args.push(String(imm));
    else args.push('technical');
  });
  const ret = b.result === 'tera' || b.result === 'tera-of-lens-arg' ? 'tera<technical>' : b.result;
  return `module parity
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
fn f(${params.join(', ')}) -> ${ret} { return ${b.name}(${args.join(', ')}) }`;
}

function only(src: string, name = 'f'): CompiledFn {
  const r = compile(src);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  const fn = r.module.functions.find((f) => f.name === name);
  if (!fn) throw new Error(`no fn ${name}`);
  return fn;
}

function checkParity(fn: CompiledFn, seed: number, purpose: (b: Builtin) => string, b: Builtin): void {
  const lowered = toFunction(fn, alu);
  const rnd = lcg(seed);
  for (let s = 0; s < SAMPLES; s++) {
    const args = fn.params.map((p) => hostValue(p.type.t, rnd, purpose(b)));
    let vm: unknown;
    let ts: unknown;
    let vmErr: unknown;
    let tsErr: unknown;
    try {
      vm = runOnMachine(fn, args);
    } catch (e) {
      vmErr = e;
    }
    try {
      ts = lowered(...args);
    } catch (e) {
      tsErr = e;
    }
    expect(
      Boolean(tsErr),
      `${b.name} sample ${s}: VM ${vmErr ? 'threw' : 'ran'}, lowered ${tsErr ? 'threw' : 'ran'}`,
    ).toBe(Boolean(vmErr));
    if (!vmErr) {
      const d = differ(vm, ts);
      expect(d, `${b.name} sample ${s}`).toBeNull();
    }
  }
}

describe('parity: Machine bytecode ≡ lowered TypeScript, bit for bit', () => {
  const tritInputs = new Set(['trit_pack', 'trit_merge']);
  for (const b of BUILTINS) {
    const imms = b.params.find((p) => p.k === 'imm');
    const values = imms && imms.k === 'imm' ? IMMEDIATES[imms.name]! : [undefined];
    for (const imm of values) {
      it(`${b.name}${imm === undefined ? '' : ` (imm ${imm})`}`, () => {
        checkParity(
          only(programFor(b, imm)),
          0x9e3779b9 ^ b.op ^ Math.round((imm ?? 0) * 1e6),
          (x) => (tritInputs.has(x.name) ? 'trit' : ''),
          b,
        );
      });
    }
  }

  it('covers every assigned opcode except NOP and HALT, through builtins or compiler-internal rows', () => {
    // Class 0x9 rows need bound tensors; their parity and meaning oracles are in weights.test.ts,
    // and the gather's (wrow, W_ROW4, ADR-021) in gather.test.ts.
    expect(WEIGHTS.map((b) => b.op)).toContain(OPCODE.W_ROW4);
    const emitted = new Set([...BUILTINS, ...INTERNAL, ...WEIGHTS].map((b) => b.op));
    const control = new Set<number>([OPCODE.NOP, OPCODE.HALT]);
    expect(ASSIGNED_OPCODES.filter((op) => !control.has(op) && !emitted.has(op))).toEqual([]);
    expect(BUILTINS.length).toBe(new Set(BUILTINS.map((b) => b.name)).size);
  });

  it('holds for composed programs: inlining, lets, lens re-reads and dead-code removal', () => {
    const fn = only(`module parity.composed
lens wisdom = (thought, emotion, reason, action)
lens technical = (thought, energy, resonance, action)
fn toward(a: tera<technical>, b: tera<technical>) -> tera<technical> { return geodesic(a, b, 0.3) }
fn f(a: tera<technical>, b: tera<wisdom>, fibre: vec4) -> cell {
  let ignored = coherence(a)
  let m = toward(a, b as technical)
  let p = make(kappa_proj(v(m), 0.02), technical)
  return state64(store_kappa(p, 0.02), fibre)
}`);
    expect(fn.code.map((c) => c.builtin.name)).toEqual([
      'geodesic',
      'v',
      'kappa_proj',
      'make',
      'store_kappa',
      'state64',
    ]);
    const lowered = toFunction(fn, alu);
    const rnd = lcg(42);
    for (let s = 0; s < SAMPLES; s++) {
      const args = fn.params.map((p) => hostValue(p.type.t, rnd));
      expect(differ(runOnMachine(fn, args), lowered(...args)), `sample ${s}`).toBeNull();
    }
  });
});

describe('parity for the compiler-internal rows: arithmetic, constants and select (phase 3)', () => {
  const fn = only(`module parity.scalar
lens technical = (thought, energy, resonance, action)
fn f(a: tera<technical>, b: tera<technical>, x: f32, r: rate, t: tick) -> f32 {
  let d = fr(a, b) * 2 - x / 3 + -ri(a)
  let wave = osc(phase_at(r, t)) * 0.5 + 0.5
  let pick = select(lt(d, wave), d, wave)
  return max(min(pick, 4), -4) + select(breath(advance(phase_at(r, t), 1073741824)), x, 0.25)
}`);

  it('bytecode and lowered code agree bit for bit', () => {
    const ops = new Set(fn.code.map((c) => c.insn.op));
    for (const op of [
      OPCODE.CONST_F,
      OPCODE.CONST_U,
      OPCODE.F_ADD,
      OPCODE.F_SUB,
      OPCODE.F_MUL,
      OPCODE.F_DIV,
      OPCODE.MOVE,
      OPCODE.SELECT,
    ]) {
      expect(ops.has(op), `opcode 0x${op.toString(16)} exercised`).toBe(true);
    }
    const lowered = toFunction(fn, alu);
    const rnd = lcg(303);
    for (let s = 0; s < SAMPLES; s++) {
      const args = fn.params.map((p) => hostValue(p.type.t, rnd));
      expect(differ(runOnMachine(fn, args), lowered(...args)), `sample ${s}`).toBeNull();
    }
  });

  it('means what it says: matches the same expression written in plain JavaScript', () => {
    const rnd = lcg(304);
    for (let s = 0; s < SAMPLES; s++) {
      const args = fn.params.map((p) => hostValue(p.type.t, rnd)) as [
        alu.TeraReg,
        alu.TeraReg,
        number,
        number,
        number,
      ];
      const [a, b, x, r, t] = args;
      const phase = Number((BigInt(r) * BigInt(t)) % 2n ** 32n);
      const d = alu.frDist(a, b) * 2 - x / 3 + -alu.resonantIntegrity(a);
      const wave = alu.dsinTurn(phase) * 0.5 + 0.5;
      const pick = d < wave ? d : wave;
      const breath = Math.floor((((phase + 2 ** 30) % 2 ** 32) * 4) / 2 ** 32);
      const want = Math.max(Math.min(pick, 4), -4) + (breath !== 0 ? x : 0.25);
      expect(Object.is(runOnMachine(fn, args), want), `sample ${s}`).toBe(true);
    }
  });
});
