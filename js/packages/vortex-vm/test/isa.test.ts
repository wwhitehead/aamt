// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The instruction encoding, and the claim that every assigned opcode is real.
 *
 * Two things are being tested:
 *
 * 1. **The encoding round-trips**, and the constant pool behaves — deduplicated
 *    by exact bit pattern, with `NO_IMMEDIATE` for register-only instructions.
 * 2. **Every opcode in {@link OPCODE} executes.** An assigned opcode with no
 *    implementation is a hole in the ISA: a backend author reads the table,
 *    writes a kernel for it, and discovers at run time that the reference
 *    machine traps. `coverage` below walks all of them deliberately, and the
 *    machine's own trap message points here.
 */

import { describe, expect, it } from 'vitest';
import {
  ASSIGNED_OPCODES,
  FEATURE,
  FEATURE_NAMES,
  NO_IMMEDIATE,
  OPCODE,
  OP_COST,
  REGISTER_COUNT,
  decodeAt,
  decodeWord,
  encodeProgram,
  encodeWord,
  expect as expectSlot,
  featureNames,
  insn,
  missingFeatures,
  opcodeClass,
  opcodeCost,
  opcodeFeature,
  programCost,
  refuseMissingFeatures,
  requiredFeatures,
  slotF32,
  slotTera,
  slotU32,
  slotVec4,
  type Slot,
} from '../src/isa';
import { Machine, Trap } from '../src/machine';
import { makeReg } from '../src/alu';
import type { Tera } from '../src/alu';
import { f32Tensor } from '../src/weights';

describe('the u32 word', () => {
  it('round-trips every field independently', () => {
    for (const op of ASSIGNED_OPCODES) {
      for (const rd of [0, 1, 127, 255]) {
        for (const rs1 of [0, 7, 200, 255]) {
          const rs2 = (rd * 31 + rs1 * 7) & 0xff;
          const back = decodeWord(encodeWord(insn(op, rd, rs1, rs2)));
          expect(back.op).toBe(op);
          expect(back.rd).toBe(rd);
          expect(back.rs1).toBe(rs1);
          expect(back.rs2).toBe(rs2);
        }
      }
    }
  });

  it('is unsigned — a high opcode does not come back negative', () => {
    // JavaScript's bitwise operators are 32-bit *signed*, so `>>> 0` on the
    // encode side and a `>>> 24` mask on the decode side are both load-bearing.
    // Getting either wrong produces a negative opcode for anything ≥ 0x80.
    const word = encodeWord(insn(0xff, 0xff, 0xff, 0xff));
    expect(word).toBeGreaterThan(0);
    expect(word >>> 0).toBe(word);
    expect(decodeWord(word).op).toBe(0xff);
  });

  it('has no room for an addressing mode, which is the point', () => {
    // 8 bits × 4 = 32. There is no base, no index, no scale, no displacement.
    // That is not minimalism — it is the encoding-level statement of "semantic
    // math shapes values, never addresses": there is no field in which an
    // arbitrary integer could reach a load.
    expect(Object.keys(insn(0, 0, 0, 0))).toContain('rd');
    expect(Object.keys(insn(0, 0, 0, 0))).not.toContain('base');
    expect(Object.keys(insn(0, 0, 0, 0))).not.toContain('index');
    expect(Object.keys(insn(0, 0, 0, 0))).not.toContain('disp');
  });
});

describe('the constant pool', () => {
  it('deduplicates by value and preserves f64 precision', () => {
    // An inline f32 immediate would silently truncate κ to 24 bits of mantissa.
    // A pool entry does not, which is the reason immediates are indices.
    // π/3 needs more significant digits than f32 keeps, so an f32 immediate
    // would visibly differ — which is the property under test.
    const kappa = Math.PI / 3;
    const program = encodeProgram([insn(OPCODE.NU, 1, 0, 0, kappa), insn(OPCODE.NU, 2, 0, 0, kappa)]);
    expect(program.constants.length).toBe(1);
    expect(program.constants[0]).toBe(kappa);
    expect(decodeAt(program, 0).imm).toBe(kappa);
  });

  it('does not merge immediates that compare equal but differ in a low bit', () => {
    // The pool is keyed on the value's bit pattern, not on `===`. A gate
    // threshold that differs by one ulp is a different gate, and merging them
    // would make a one-ulp change invisible.
    const program = encodeProgram([insn(OPCODE.NU, 1, 0, 0, 0.15), insn(OPCODE.NU, 2, 0, 0, Math.fround(0.15) + Number.EPSILON / 2)]);
    expect(program.constants.length).toBe(2);
  });

  it('marks register-only instructions', () => {
    const program = encodeProgram([insn(OPCODE.NOP), insn(OPCODE.NU, 1, 0, 0, 0.5)]);
    expect(program.pool[0]).toBe(NO_IMMEDIATE);
    expect(program.pool[1]).toBeLessThan(program.constants.length);
    expect(decodeAt(program, 0).imm).toBeUndefined();
  });
});

describe('opcode classes', () => {
  it('assigns every opcode a class, and none is reserved', () => {
    for (const op of ASSIGNED_OPCODES) expect(opcodeClass(op)).not.toBe('reserved');
  });

  it('returns reserved for an unassigned opcode', () => {
    expect(opcodeClass(0x7f)).toBe('reserved');
    // Derived rather than hardcoded. This test asserted `0xae` was unassigned, which was true until the
    // corpus needed `LT_U` and `LANE` and they took 0xae and 0xaf — so the assertion failed for the right
    // reason at the wrong moment. Searching for a gap means it cannot name an opcode twice.
    const gap = Array.from({ length: 256 }, (_, i) => i).find((i) => !ASSIGNED_OPCODES.includes(i));
    expect(gap, 'the ISA assigns every opcode byte, so there is no reserved byte to test').toBeDefined();
    expect(opcodeClass(gap!)).toBe('reserved');
    // And the two that were free in the scalar class are now taken, which is what made this fail.
    expect(ASSIGNED_OPCODES).toContain(OPCODE.LT_U);
    expect(ASSIGNED_OPCODES).toContain(OPCODE.LANE);
  });

  it('makes the class the coordinate system the operation lives in', () => {
    // Geometry is θ-native, conservation is log-native, readout is v-native.
    // Putting that in the top nibble means a backend selects a pipeline from
    // the instruction word alone, with no lookup table.
    expect(opcodeClass(OPCODE.FR_DIST)).toBe('geometry');
    expect(opcodeClass(OPCODE.GEODESIC)).toBe('geometry');
    expect(opcodeClass(OPCODE.KAPPA_PROJ)).toBe('conservation');
    expect(opcodeClass(OPCODE.NU)).toBe('conservation');
    expect(opcodeClass(OPCODE.RI)).toBe('readout');
    expect(opcodeClass(OPCODE.ENTROPY)).toBe('readout');
    expect(opcodeClass(OPCODE.MEJI_IDX)).toBe('address');
    expect(opcodeClass(OPCODE.TRIT_SUPPORT)).toBe('trit');
    expect(opcodeClass(OPCODE.PAGE_ALLOC)).toBe('fabric');
  });
});

/**
 * The versioned ISA (guide F4). The kill test is "a program using `math` is refused by a VM built
 * without it, with the feature named" — and the two coverage assertions matter as much, because a
 * feature bit that no opcode sets, or an opcode outside the scheme, is a table that has quietly become
 * a comment.
 */
describe('the versioned ISA', () => {
  const programOf = (...ops: number[]) => encodeProgram(ops.map((op) => insn(op)));

  it('gives every assigned opcode a feature, so no opcode is outside the version scheme', () => {
    for (const op of ASSIGNED_OPCODES) expect(opcodeFeature(op), `opcode 0x${op.toString(16)}`).not.toBe(0);
  });

  it('sets every declared feature bit somewhere, so no bit is decorative', () => {
    for (const name of FEATURE_NAMES) {
      const reachable = ASSIGNED_OPCODES.some((op) => (opcodeFeature(op) & FEATURE[name]) !== 0);
      expect(reachable, `no opcode requires feature "${name}"`).toBe(true);
    }
  });

  it('reads a program’s features from its instructions', () => {
    expect(requiredFeatures(programOf(OPCODE.NOP, OPCODE.MOVE))).toBe(FEATURE.core);
    expect(featureNames(requiredFeatures(programOf(OPCODE.F_EXP)))).toEqual(['scalar', 'math']);
    expect(requiredFeatures(programOf(OPCODE.W_MAT4, OPCODE.F_EXP))).toBe(FEATURE.weights | FEATURE.scalar | FEATURE.math);
  });

  it('separates math from the rest of the scalar class, which a class alone cannot', () => {
    // F_ADD and F_EXP share the `scalar` class, so only the per-opcode map can tell them apart.
    expect(opcodeFeature(OPCODE.F_ADD) & FEATURE.math).toBe(0);
    expect(opcodeFeature(OPCODE.F_EXP) & FEATURE.math).toBe(FEATURE.math);
  });

  it('refuses a program by naming the feature the machine lacks', () => {
    const p = programOf(OPCODE.CONST_F, OPCODE.F_EXP);
    const core = FEATURE.core | FEATURE.scalar;
    expect(missingFeatures(p, core)).toEqual(['math']);
    expect(refuseMissingFeatures(p, core)).toBe('this program needs feature `math`, which this machine does not provide.');
    expect(refuseMissingFeatures(p, core | FEATURE.math)).toBeNull();
  });

  it('names every missing feature when there is more than one', () => {
    const p = programOf(OPCODE.F_EXP, OPCODE.W_MAT4);
    expect(refuseMissingFeatures(p, FEATURE.core)).toBe(
      'this program needs features `weights`, `scalar`, `math`, which this machine does not provide.',
    );
  });

  it('prices a tensor read-out per element and everything else at one', () => {
    expect(opcodeCost(OPCODE.NOP)).toBe(1);
    expect(opcodeCost(OPCODE.F_MUL)).toBe(1);
    expect(opcodeCost(OPCODE.W_MAT4)).toBe(16);
    expect(opcodeCost(OPCODE.W_DOT4)).toBe(4);
    expect(opcodeCost(OPCODE.W_ROW4)).toBe(4);
    expect(programCost(programOf(OPCODE.W_MAT4, OPCODE.F_ADD, OPCODE.F_MUL))).toBe(18);
  });

  it('costs an empty program nothing, and an unpriced opcode one', () => {
    expect(programCost(encodeProgram([]))).toBe(0);
    expect(opcodeCost(0x7f)).toBe(1);
  });

  it('prices every opcode in the table at least one, so no cost can be zero', () => {
    for (const op of ASSIGNED_OPCODES) expect(opcodeCost(op), `opcode 0x${op.toString(16)}`).toBeGreaterThanOrEqual(1);
    for (const cost of Object.values(OP_COST)) expect(cost).toBeGreaterThanOrEqual(1);
  });
});

describe('the register file is type-checked', () => {
  it('rejects a write of the wrong type at the instruction, not later', () => {
    const m = new Machine();
    m.loadF32(0, 0.5); // a scalar, not a TERA register
    expect(() => m.step(insn(OPCODE.FR_DIST, 2, 0, 0))).toThrow(Trap);
  });

  it('names the operation in the error, not just the types', () => {
    const m = new Machine();
    m.loadF32(0, 0.5);
    try {
      m.step(insn(OPCODE.RI, 1, 0, 0));
      expect.unreachable('should have thrown');
    } catch (e) {
      expect((e as Error).message).toContain('0x30');
      expect((e as Error).message).toContain('TERA');
      expect((e as Error).message).toContain('f32');
    }
  });

  it('traps rather than reading past the register file', () => {
    const m = new Machine();
    m.loadF32(0, 1);
    // Never written, and beyond the file's declared width. Reading it must trap
    // rather than yielding `undefined` and turning into NaN three operations
    // later.
    expect(m.regs.length).toBe(REGISTER_COUNT);
    expect(() => m.step(insn(OPCODE.FR_DIST, 1, REGISTER_COUNT + 5, 0))).toThrow(Trap);
    expect(() => m.step(insn(OPCODE.FR_DIST, 1, REGISTER_COUNT + 5, 0))).toThrow(/out of range/);
  });

  it('expect() is usable directly and narrows correctly', () => {
    const s: Slot = slotF32(1.5);
    const narrowed = expectSlot(s, 'f32' as const, 0x30);
    expect(narrowed.v).toBe(1.5);
    expect(() => expectSlot(s, 'u32' as const, 0x30)).toThrow(Trap);
    expect(slotU32(5).v).toBe(5);
    expect(slotVec4([1, 2, 3, 4]).kind).toBe('vec4');
    expect(slotTera(makeReg([0.5, 0.5, 0.5, 0.5])).kind).toBe('tera');
  });
});

describe('every assigned opcode executes', () => {
  // A coverage walk rather than a list of tests, so adding an opcode to the
  // table without implementing it fails here rather than in production.
  const T: Tera = [0.9, 0.1, 0.6, 0.3];

  /** Seed a fresh register file with every operand shape any opcode might read. */
  function seeded(): Machine {
    // One bound 4×4 tensor, so the class-0x9 read-outs have something to read (slot 0).
    const m = new Machine({ weights: [f32Tensor(Float32Array.from({ length: 16 }, (_, k) => k / 16), 4, 4)] });
    m.loadTera(0, T); // tera
    m.loadTera(1, [0.2, 0.8, 0.4, 0.6]); // tera
    m.loadVec4(2, T); // vec4: also the trit projection [p,a,c]... which is
    // invalid, so trit ops get their own slot below.
    m.loadVec4(3, [1, 0.5, 0.25]); // vec4 trit [p=1, a=0.5, c=0.25]
    m.loadVec4(4, [-1, 0.5, 0.25]); // vec4 trit [p=-1, a=0.5, c=0.25]
    m.loadVec4(5, [10, 20, 30, 0]); // integer lattice coordinate
    m.loadF32(6, 0.5);
    m.loadU32(7, 42);
    m.loadU32(21, 2); // a row of the bound 4×4 tensor, for W_ROW4's runtime index
    return m;
  }

  const operands: Record<number, [number, number, number]> = {
    [OPCODE.NOP]: [0, 0, 0],
    [OPCODE.HALT]: [0, 0, 0],
    [OPCODE.MOVE]: [8, 0, 0],
    [OPCODE.FR_DIST]: [9, 0, 1],
    [OPCODE.GEODESIC]: [9, 0, 1],
    [OPCODE.AXIS_FR]: [9, 0, 1],
    [OPCODE.NU]: [9, 2, 0],
    [OPCODE.KAPPA_PROJ]: [9, 2, 0],
    [OPCODE.MAKE_REG]: [9, 2, 0],
    [OPCODE.RI]: [9, 0, 0],
    [OPCODE.COHERENCE]: [9, 0, 0],
    [OPCODE.ENTROPY]: [9, 0, 0],
    [OPCODE.MEJI_DIST]: [9, 0, 0],
    [OPCODE.RECOVER]: [9, 20, 0],
    [OPCODE.VETO]: [9, 0, 0],
    [OPCODE.ARGMIN_AXIS]: [9, 0, 0],
    [OPCODE.MEJI_IDX]: [9, 0, 0],
    [OPCODE.ODU_IDX]: [9, 0, 0],
    [OPCODE.CHIRALITY]: [9, 0, 0],
    [OPCODE.CHIRAL_MARGIN]: [9, 0, 0],
    [OPCODE.SIGNED_CHIRALITY]: [9, 0, 0],
    [OPCODE.ADDRESS]: [9, 0, 0],
    [OPCODE.STATE64]: [9, 0, 1],
    [OPCODE.STATE_DIST]: [9, 7, 7],
    [OPCODE.TRIT_PACK]: [9, 3, 0],
    [OPCODE.TRIT_UNPACK]: [9, 7, 0],
    [OPCODE.TRIT_SUPPORT]: [9, 7, 0],
    [OPCODE.TRIT_INVERT]: [9, 7, 0],
    [OPCODE.TRIT_MERGE]: [9, 3, 4],
    [OPCODE.PAGE_ALLOC]: [9, 5, 0],
    [OPCODE.PARENT_PAGE]: [9, 7, 0],
    [OPCODE.REG_V]: [9, 0, 0],
    [OPCODE.STORE_KAPPA]: [9, 0, 0],
    [OPCODE.WELL_FORMED]: [9, 0, 0],
    [OPCODE.MIRROR]: [9, 0, 0],
    [OPCODE.DIVERGE]: [9, 0, 1],
    [OPCODE.VERDICT]: [9, 6, 0],
    [OPCODE.PHASE_ADD]: [9, 7, 7],
    [OPCODE.PHASE_AT]: [9, 7, 7],
    [OPCODE.OSC]: [9, 7, 0],
    [OPCODE.SECTOR]: [9, 7, 0],
    [OPCODE.W_AT]: [9, 0, 0],
    [OPCODE.W_DOT4]: [9, 2, 0],
    [OPCODE.W_MAT4]: [9, 2, 0],
    [OPCODE.W_ROW4]: [9, 21, 0],
    [OPCODE.CONST_F]: [9, 0, 0],
    [OPCODE.CONST_U]: [9, 0, 0],
    [OPCODE.F_ADD]: [9, 6, 6],
    [OPCODE.F_SUB]: [9, 6, 6],
    [OPCODE.F_MUL]: [9, 6, 6],
    [OPCODE.F_DIV]: [9, 6, 6],
    [OPCODE.F_MIN]: [9, 6, 6],
    [OPCODE.F_MAX]: [9, 6, 6],
    [OPCODE.F_LT]: [9, 6, 6],
    [OPCODE.SELECT]: [9, 7, 6],
    [OPCODE.F_FLOOR]: [9, 6, 0],
    [OPCODE.F_SQRT]: [9, 6, 0],
    [OPCODE.F_EXP]: [9, 6, 0],
    [OPCODE.RAND]: [9, 7, 7],
    // `LT_U` reads two u32 slots (r7 holds 42; r8 is uninitialised, so the sweep must not use it).
    [OPCODE.LT_U]: [9, 7, 21],
    // `LANE` reads a vec4 (r2) at a lane named by its immediate, not by a register.
    [OPCODE.LANE]: [9, 2, 0],
  };
  /** Immediates for opcodes whose immediate must be a specific shape. */
  const IMMEDIATE: Partial<Record<number, number>> = { [OPCODE.LANE]: 1, [OPCODE.SECTOR]: 4, [OPCODE.CONST_U]: 7, [OPCODE.W_AT]: 5, [OPCODE.W_DOT4]: 0, [OPCODE.W_MAT4]: 0, [OPCODE.W_ROW4]: 0 };

  it('has a coverage entry for every assigned opcode', () => {
    const missing = ASSIGNED_OPCODES.filter((op) => operands[op] === undefined);
    expect(missing, 'opcodes with no coverage entry').toEqual([]);
  });

  it('has no coverage entry for an unassigned opcode', () => {
    const extra = Object.keys(operands)
      .map(Number)
      .filter((op) => !ASSIGNED_OPCODES.includes(op));
    expect(extra).toEqual([]);
  });

  it('runs each one without trapping', () => {
    for (const op of ASSIGNED_OPCODES) {
      const [rd, rs1, rs2] = operands[op]!;
      const m = seeded();
      m.traceExecution();
      if (op === OPCODE.RECOVER) {
        // RECOVER reads a 16-cell distribution, so seed one into rs1's slot.
        m.loadU32(20, 0);
        const dist = new Float64Array(16);
        dist[0] = 1;
        m.regs[20] = { kind: 'dist16', v: dist };
      }
      // GEODESIC and the trit ops read an immediate; supply one.
      const withImm =
        op === OPCODE.GEODESIC ||
        op === OPCODE.NU ||
        op === OPCODE.KAPPA_PROJ ||
        op === OPCODE.VETO ||
        op === OPCODE.STORE_KAPPA ||
        op === OPCODE.VERDICT ||
        op === OPCODE.CONST_F;
      const imm = IMMEDIATE[op] ?? (withImm ? 0.5 : undefined);
      const program = encodeProgram([insn(op, rd, rs1, rs2, imm)]);
      m.run(program);
      expect(m.traceLog.length, `opcode 0x${op.toString(16)} did not execute`).toBe(1);
    }
  });

  it('traps on an opcode nobody implements', () => {
    const m = seeded();
    const program = encodeProgram([insn(0x7e, 0, 0, 0)]);
    expect(() => m.run(program)).toThrow(Trap);
    expect(() => m.run(program)).toThrow(/unimplemented opcode/);
  });
});

describe('a program runs to completion', () => {
  it('measures a Fisher–Rao distance between two loaded registers', () => {
    const m = new Machine();
    m.loadTera(0, [0.9, 0.1, 0.5, 0.3]);
    m.loadTera(1, [0.2, 0.8, 0.4, 0.6]);
    const program = encodeProgram([insn(OPCODE.FR_DIST, 2, 0, 1), insn(OPCODE.HALT)]);
    m.run(program);
    expect(m.haltedNow).toBe(true);
    expect(m.scalar(2)).toBeGreaterThan(0);
  });

  it('records a trace covering every class it visits', () => {
    const m = new Machine();
    m.loadTera(0, [0.9, 0.1, 0.5, 0.3]);
    m.traceExecution();
    m.run(encodeProgram([insn(OPCODE.MAKE_REG, 4, 0, 0), insn(OPCODE.RI, 5, 4, 0), insn(OPCODE.ADDRESS, 6, 4, 0), insn(OPCODE.HALT)]));
    const kinds = new Set(m.traceLog.map((e) => e.klass));
    expect(kinds.has('conservation')).toBe(true);
    expect(kinds.has('readout')).toBe(true);
    expect(kinds.has('address')).toBe(true);
    expect(kinds.has('control')).toBe(true);
  });
});
