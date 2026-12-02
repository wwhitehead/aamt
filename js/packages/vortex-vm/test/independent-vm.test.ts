// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  Machine,
  OPCODE,
  encodeProgram,
  insn,
  IndependentVm,
  runIndependentVm,
  IndependentLightClient,
  verifyIndependentReceipt,
  f32Tensor,
  ASSIGNED_OPCODES,
  type Insn,
} from '../src/index';

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s;
  };
}

describe('Independent Integer VM (H1 clean-room implementation)', () => {
  it('executes NOP, MOVE, and HALT with exact parity', () => {
    const program = encodeProgram([
      insn(OPCODE.MOVE, 1, 0, 0), // r1 = r0
      insn(OPCODE.NOP),
      insn(OPCODE.HALT),
    ]);

    const m = new Machine();
    m.loadU32(0, 42);
    m.run(program);

    const ind = runIndependentVm(program, { 0: 42 });

    expect(ind.halted).toBe(true);
    expect(ind.regs[1]).toBe(42);
    expect(m.scalar(1)).toBe(42);
    expect(ind.cost).toBe(3);
  });

  it('executes CONST_U and SELECT with exact parity', () => {
    const program = encodeProgram([
      insn(OPCODE.CONST_U, 1, 0, 0, 100), // r1 = 100
      insn(OPCODE.CONST_U, 2, 0, 0, 200), // r2 = 200
      insn(OPCODE.CONST_U, 3, 0, 0, 1),   // r3 = 1 (condition true)
      insn(OPCODE.CONST_U, 4, 0, 0, 0),   // r4 = 0 (condition false)
      insn(OPCODE.MOVE, 5, 1, 0),         // r5 = r1 (100)
      insn(OPCODE.SELECT, 5, 3, 2),       // if r3!=0 then r5 = r2 -> 200
      insn(OPCODE.MOVE, 6, 1, 0),         // r6 = r1 (100)
      insn(OPCODE.SELECT, 6, 4, 2),       // if r4!=0 then r6 = r2 -> stays 100
      insn(OPCODE.HALT),
    ]);

    const m = new Machine();
    m.run(program);

    const ind = runIndependentVm(program);

    expect(ind.regs[5]).toBe(200);
    expect(m.scalar(5)).toBe(200);

    expect(ind.regs[6]).toBe(100);
    expect(m.scalar(6)).toBe(100);
  });

  it('executes PHASE_ADD, PHASE_AT, and SECTOR with exact parity', () => {
    const program = encodeProgram([
      insn(OPCODE.CONST_U, 1, 0, 0, 0x80000000), // r1 = 2^31
      insn(OPCODE.CONST_U, 2, 0, 0, 0x80000000), // r2 = 2^31
      insn(OPCODE.PHASE_ADD, 3, 1, 2),            // r3 = 2^31 + 2^31 = 0 mod 2^32
      insn(OPCODE.CONST_U, 4, 0, 0, 12345),
      insn(OPCODE.CONST_U, 5, 0, 0, 67890),
      insn(OPCODE.PHASE_AT, 6, 4, 5),             // r6 = 12345 * 67890 mod 2^32
      insn(OPCODE.SECTOR, 7, 1, 0, 4),            // r7 = sector(2^31, 4) = 2
      insn(OPCODE.HALT),
    ]);

    const m = new Machine();
    m.run(program);

    const ind = runIndependentVm(program);

    expect(ind.regs[3]).toBe(0);
    expect(m.scalar(3)).toBe(0);

    const expectedPhaseAt = Math.imul(12345, 67890) >>> 0;
    expect(ind.regs[6]).toBe(expectedPhaseAt);
    expect(m.scalar(6)).toBe(expectedPhaseAt);

    expect(ind.regs[7]).toBe(2);
    expect(m.scalar(7)).toBe(2);
  });

  it('executes PARENT_PAGE and TRIT_INVERT with exact parity', () => {
    const program = encodeProgram([
      insn(OPCODE.CONST_U, 1, 0, 0, 0b10111000),  // 184
      insn(OPCODE.PARENT_PAGE, 2, 1, 0),          // 184 >>> 3 = 23
      insn(OPCODE.CONST_U, 3, 0, 0, (((2 << 30) | 0x1234) >>> 0)), // polarity +1 (raw 2)
      insn(OPCODE.TRIT_INVERT, 4, 3, 0),          // inverted polarity should be -1 (raw 0)
      insn(OPCODE.HALT),
    ]);

    const m = new Machine();
    m.run(program);

    const ind = runIndependentVm(program);

    expect(ind.regs[2]).toBe(23);
    expect(m.scalar(2)).toBe(23);

    expect((ind.regs[4] ?? 0) >>> 30).toBe(0); // raw 0 is -1
    expect((ind.regs[4] ?? 0) & 0x3fffffff).toBe(0x1234);
    expect(m.scalar(4)).toBe(ind.regs[4]);
  });

  it('agrees with Machine on 1,000 fuzzed integer programs including cost (H1)', () => {
    const rng = lcg(42);
    const opcodes = [
      OPCODE.NOP,
      OPCODE.MOVE,
      OPCODE.CONST_U,
      OPCODE.SELECT,
      OPCODE.PHASE_ADD,
      OPCODE.PHASE_AT,
      OPCODE.SECTOR,
      OPCODE.PARENT_PAGE,
      OPCODE.TRIT_INVERT,
    ];

    for (let testIdx = 0; testIdx < 1_000; testIdx++) {
      const insnCount = (rng() % 15) + 5;
      const insns: Insn[] = [];
      const initRegs: Record<number, number> = {};

      for (let r = 0; r < 8; r++) {
        initRegs[r] = rng();
      }

      for (let i = 0; i < insnCount; i++) {
        const op = opcodes[rng() % opcodes.length]!;
        const rd = rng() % 8;
        const rs1 = rng() % 8;
        const rs2 = rng() % 8;
        let imm: number | undefined;

        if (op === OPCODE.CONST_U) {
          imm = rng();
        } else if (op === OPCODE.SECTOR) {
          imm = (rng() % 16) + 1;
        }

        insns.push(insn(op, rd, rs1, rs2, imm));
      }
      insns.push(insn(OPCODE.HALT));

      const program = encodeProgram(insns);

      // Run Machine
      const machine = new Machine();
      for (const [r, v] of Object.entries(initRegs)) {
        machine.loadU32(Number(r), v);
      }
      machine.run(program);

      // Run IndependentVm
      const ind = runIndependentVm(program, initRegs);

      expect(ind.halted).toBe(true);

      // Verify all registers r0..r7
      for (let r = 0; r < 8; r++) {
        expect(ind.regs[r]).toBe(machine.scalar(r));
      }

      // Verify cost matches
      expect(ind.cost).toBe(program.words.length);
    }
  });

  it('executes CONST_F and basic float arithmetic with exact parity', () => {
    const program = encodeProgram([
      insn(OPCODE.CONST_F, 0, 0, 0, 10.5),
      insn(OPCODE.CONST_F, 1, 0, 0, 2.5),
      insn(OPCODE.F_ADD, 2, 0, 1), // 13.0
      insn(OPCODE.F_SUB, 3, 0, 1), // 8.0
      insn(OPCODE.F_MUL, 4, 0, 1), // 26.25
      insn(OPCODE.F_DIV, 5, 0, 1), // 4.2
      insn(OPCODE.F_MIN, 6, 0, 1), // 2.5
      insn(OPCODE.F_MAX, 7, 0, 1), // 10.5
      insn(OPCODE.F_LT, 8, 0, 1),  // 0 (10.5 < 2.5 is false)
      insn(OPCODE.F_LT, 9, 1, 0),  // 1 (2.5 < 10.5 is true)
      insn(OPCODE.HALT),
    ]);

    const m = new Machine();
    m.run(program);

    const ind = new IndependentVm();
    ind.run(program);

    expect(ind.scalar(2)).toBe(13.0);
    expect(m.scalar(2)).toBe(13.0);

    expect(ind.scalar(3)).toBe(8.0);
    expect(m.scalar(3)).toBe(8.0);

    expect(ind.scalar(4)).toBe(26.25);
    expect(m.scalar(4)).toBe(26.25);

    expect(ind.scalar(5)).toBe(4.2);
    expect(m.scalar(5)).toBe(4.2);

    expect(ind.scalar(6)).toBe(2.5);
    expect(m.scalar(6)).toBe(2.5);

    expect(ind.scalar(7)).toBe(10.5);
    expect(m.scalar(7)).toBe(10.5);

    expect(ind.scalar(8)).toBe(0);
    expect(m.scalar(8)).toBe(0);

    expect(ind.scalar(9)).toBe(1);
    expect(m.scalar(9)).toBe(1);

    expect(ind.cost).toBe(program.words.length);
  });

  it('executes deterministic math (F_FLOOR, F_SQRT, F_EXP, RAND) with exact bit-level parity', () => {
    const program = encodeProgram([
      insn(OPCODE.CONST_F, 0, 0, 0, 3.7),
      insn(OPCODE.CONST_F, 1, 0, 0, -2.3),
      insn(OPCODE.CONST_F, 2, 0, 0, 16.0),
      insn(OPCODE.CONST_F, 3, 0, 0, 1.0),
      insn(OPCODE.CONST_U, 4, 0, 0, 42),
      insn(OPCODE.CONST_U, 5, 0, 0, 1337),
      insn(OPCODE.F_FLOOR, 6, 0, 0), // floor(3.7) = 3.0
      insn(OPCODE.F_FLOOR, 7, 1, 0), // floor(-2.3) = -3.0
      insn(OPCODE.F_SQRT, 8, 2, 0),  // sqrt(16.0) = 4.0
      insn(OPCODE.F_EXP, 9, 3, 0),   // dexp(1.0)
      insn(OPCODE.RAND, 10, 4, 5),   // drand(42, 1337)
      insn(OPCODE.HALT),
    ]);

    const m = new Machine();
    m.run(program);

    const ind = new IndependentVm();
    ind.run(program);

    for (let r = 6; r <= 10; r++) {
      expect(ind.scalar(r)).toBe(m.scalar(r));
    }
    expect(ind.scalar(6)).toBe(3.0);
    expect(ind.scalar(7)).toBe(-3.0);
    expect(ind.scalar(8)).toBe(4.0);
  });

  it('executes temporal OSC oscillator with exact parity across full turn phases', () => {
    const phases = [0, 0x40000000, 0x80000000, 0xc0000000, 123456789];
    const insns: Insn[] = [];
    for (let i = 0; i < phases.length; i++) {
      insns.push(insn(OPCODE.CONST_U, i, 0, 0, phases[i]));
      insns.push(insn(OPCODE.OSC, 10 + i, i, 0));
    }
    insns.push(insn(OPCODE.HALT));
    const program = encodeProgram(insns);

    const m = new Machine();
    m.run(program);

    const ind = new IndependentVm();
    ind.run(program);

    for (let i = 0; i < phases.length; i++) {
      expect(ind.scalar(10 + i)).toBe(m.scalar(10 + i));
    }
  });

  it('executes vector geometry, conservation, and readout instructions with exact parity', () => {
    const T1 = [0.9, 0.1, 0.6, 0.3] as const;
    const T2 = [0.2, 0.8, 0.4, 0.6] as const;
    const kappa = Math.PI / 3;

    const program = encodeProgram([
      insn(OPCODE.FR_DIST, 2, 0, 1),
      insn(OPCODE.AXIS_FR, 3, 0, 1),
      insn(OPCODE.REG_V, 4, 0, 0),
      insn(OPCODE.RI, 5, 0, 0),
      insn(OPCODE.COHERENCE, 6, 0, 0),
      insn(OPCODE.ENTROPY, 7, 0, 0),
      insn(OPCODE.VETO, 8, 0, 0, 0.2),
      insn(OPCODE.ARGMIN_AXIS, 9, 0, 0),
      insn(OPCODE.MEJI_IDX, 10, 0, 0),
      insn(OPCODE.ODU_IDX, 11, 0, 0),
      insn(OPCODE.CHIRALITY, 12, 0, 0),
      insn(OPCODE.CHIRAL_MARGIN, 13, 0, 0),
      insn(OPCODE.WELL_FORMED, 14, 0, 0),
      insn(OPCODE.KAPPA_PROJ, 15, 4, 0, kappa),
      insn(OPCODE.MAKE_REG, 16, 15, 0),
      insn(OPCODE.STORE_KAPPA, 17, 0, 0, 1.234),
      insn(OPCODE.HALT),
    ]);

    const m = new Machine();
    m.loadTera(0, T1);
    m.loadTera(1, T2);
    m.run(program);

    const ind = new IndependentVm();
    ind.loadTera(0, T1);
    ind.loadTera(1, T2);
    ind.run(program);

    // Scalar reads (r2: FR_DIST, r5: RI, r6: COHERENCE, r7: ENTROPY, r8: VETO, r9: ARGMIN, r10: MEJI, r11: ODU, r12: CHIRALITY, r13: CHIRAL_MARGIN, r14: WELL_FORMED)
    for (const r of [2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]) {
      expect(ind.scalar(r)).toBe(m.scalar(r));
    }

    // Vector slot checks (r3: AXIS_FR, r4: REG_V, r15: KAPPA_PROJ)
    for (const r of [3, 4, 15]) {
      const mSlot = m.regs[r];
      const indSlot = ind.getSlot(r);
      expect(indSlot?.kind).toBe('vec4');
      if (indSlot?.kind === 'vec4' && mSlot?.kind === 'vec4') {
        for (let lane = 0; lane < 4; lane++) {
          expect(indSlot.v[lane]).toBe(mSlot.v[lane]);
        }
      }
    }

    // Tera slot check (r16: MAKE_REG, r17: STORE_KAPPA)
    for (const r of [16, 17]) {
      const mSlot = m.regs[r];
      const indSlot = ind.getSlot(r);
      expect(indSlot?.kind).toBe('tera');
      if (indSlot?.kind === 'tera' && mSlot?.kind === 'tera') {
        expect(indSlot.reg.kappa).toBe(mSlot.reg.kappa);
        for (let lane = 0; lane < 4; lane++) {
          expect(indSlot.reg.theta[lane]).toBe(mSlot.reg.theta[lane]);
          expect(indSlot.reg.v[lane]).toBe(mSlot.reg.v[lane]);
        }
      }
    }
  });

  it('agrees with Machine on 1,000 fuzzed float and vector programs including cost (H1 Slice 2)', () => {
    const rng = lcg(1337);
    const floatBinaryOps = [
      OPCODE.F_ADD,
      OPCODE.F_SUB,
      OPCODE.F_MUL,
      OPCODE.F_DIV,
      OPCODE.F_MIN,
      OPCODE.F_MAX,
    ];
    const floatUnaryOps = [
      OPCODE.F_FLOOR,
      OPCODE.F_SQRT,
      OPCODE.F_EXP,
    ];

    for (let testIdx = 0; testIdx < 1_000; testIdx++) {
      const insnCount = (rng() % 16) + 6;
      const insns: Insn[] = [];
      const initFloats: Record<number, number> = {};
      const initU32s: Record<number, number> = {};

      // r0..r5: f32 (positive numbers safe for sqrt/div)
      for (let r = 0; r < 6; r++) {
        initFloats[r] = ((rng() % 10000) + 10) / 100.0;
      }
      // r6..r7: u32
      for (let r = 6; r < 8; r++) {
        initU32s[r] = rng() % 2; // 0 or 1
      }

      for (let i = 0; i < insnCount; i++) {
        const choice = rng() % 8;
        if (choice === 0) {
          // Binary float ALU
          const op = floatBinaryOps[rng() % floatBinaryOps.length]!;
          const rd = rng() % 6;
          const rs1 = rng() % 6;
          const rs2 = rng() % 6;
          insns.push(insn(op, rd, rs1, rs2));
        } else if (choice === 1) {
          // Unary float ALU (floor, sqrt, exp)
          const op = floatUnaryOps[rng() % floatUnaryOps.length]!;
          const rd = rng() % 6;
          const rs1 = rng() % 6;
          insns.push(insn(op, rd, rs1, 0));
        } else if (choice === 2) {
          // CONST_F into r0..r5
          const rd = rng() % 6;
          const imm = ((rng() % 20000) - 10000) / 100.0;
          insns.push(insn(OPCODE.CONST_F, rd, 0, 0, imm));
        } else if (choice === 3) {
          // F_LT: f32 x f32 -> u32 (r6..r7)
          const rd = 6 + (rng() % 2);
          const rs1 = rng() % 6;
          const rs2 = rng() % 6;
          insns.push(insn(OPCODE.F_LT, rd, rs1, rs2));
        } else if (choice === 4) {
          // SELECT: cond (r6..r7) -> select f32 (r0..r5)
          const rd = rng() % 6;
          const rs1 = 6 + (rng() % 2);
          const rs2 = rng() % 6;
          insns.push(insn(OPCODE.SELECT, rd, rs1, rs2));
        } else if (choice === 5) {
          // RAND: u32 x u32 -> f32 (r0..r5)
          const rd = rng() % 6;
          const rs1 = 6 + (rng() % 2);
          const rs2 = 6 + (rng() % 2);
          insns.push(insn(OPCODE.RAND, rd, rs1, rs2));
        } else if (choice === 6) {
          // OSC: u32 -> f32 (r0..r5)
          const rd = rng() % 6;
          const rs1 = 6 + (rng() % 2);
          insns.push(insn(OPCODE.OSC, rd, rs1, 0));
        } else {
          // MOVE within f32
          const rd = rng() % 6;
          const rs1 = rng() % 6;
          insns.push(insn(OPCODE.MOVE, rd, rs1, 0));
        }
      }
      insns.push(insn(OPCODE.HALT));

      const program = encodeProgram(insns);

      // Run Machine
      const machine = new Machine();
      for (const [r, v] of Object.entries(initFloats)) {
        machine.loadF32(Number(r), v);
      }
      for (const [r, v] of Object.entries(initU32s)) {
        machine.loadU32(Number(r), v);
      }
      machine.run(program);

      // Run IndependentVm
      const ind = new IndependentVm();
      for (const [r, v] of Object.entries(initFloats)) {
        ind.loadF32(Number(r), v);
      }
      for (const [r, v] of Object.entries(initU32s)) {
        ind.loadU32(Number(r), v);
      }
      ind.run(program);

      expect(ind.halted).toBe(true);

      // Compare all registers
      for (let r = 0; r < 8; r++) {
        const mVal = machine.scalar(r);
        const indVal = ind.scalar(r);
        if (Number.isNaN(mVal)) {
          expect(Number.isNaN(indVal)).toBe(true);
        } else {
          expect(indVal).toBe(mVal);
        }
      }

      // Verify cost matches program instruction count
      expect(ind.cost).toBe(program.words.length);
    }
  });

  it('executes weight tensor reads with exact parity and cost accounting (W_AT, W_DOT4, W_MAT4, W_ROW4)', () => {
    const tensorData = Float32Array.from({ length: 16 }, (_, k) => (k + 1) / 10);
    const tensor = f32Tensor(tensorData, 4, 4);

    const program = encodeProgram([
      insn(OPCODE.W_AT, 2, 0, 0, 5),          // r2 = tensor[5] (0.6)
      insn(OPCODE.W_DOT4, 3, 0, 0, 0),        // r3 = dot4(row 0, [1, 2, 3, 4])
      insn(OPCODE.W_MAT4, 4, 0, 0, 0),        // r4 = mat4([1, 2, 3, 4])
      insn(OPCODE.CONST_U, 5, 0, 0, 2),       // r5 = row 2
      insn(OPCODE.W_ROW4, 6, 5, 0, 0),        // r6 = row 2 columns 0..3
      insn(OPCODE.HALT),
    ]);

    const m = new Machine({ weights: [tensor] });
    m.loadVec4(0, [1, 2, 3, 4]);
    m.run(program);

    const ind = new IndependentVm(undefined, undefined, [tensor]);
    ind.loadVec4(0, [1, 2, 3, 4]);
    ind.run(program);

    expect(ind.scalar(2)).toBe(m.scalar(2));
    expect(ind.scalar(3)).toBe(m.scalar(3));

    const mMatSlot = m.regs[4];
    const indMatSlot = ind.getSlot(4);
    expect(indMatSlot?.kind).toBe('vec4');
    if (indMatSlot?.kind === 'vec4' && mMatSlot?.kind === 'vec4') {
      for (let i = 0; i < 4; i++) {
        expect(indMatSlot.v[i]).toBe(mMatSlot.v[i]);
      }
    }

    const mRowSlot = m.regs[6];
    const indRowSlot = ind.getSlot(6);
    expect(indRowSlot?.kind).toBe('vec4');
    if (indRowSlot?.kind === 'vec4' && mRowSlot?.kind === 'vec4') {
      for (let i = 0; i < 4; i++) {
        expect(indRowSlot.v[i]).toBe(mRowSlot.v[i]);
      }
    }

    // Verify opcode costs: W_AT(1) + W_DOT4(4) + W_MAT4(16) + CONST_U(1) + W_ROW4(4) + HALT(1) = 27
    expect(ind.cost).toBe(27);
  });

  it('executes fabric PAGE_ALLOC, signed trits, and duplex operations with exact parity', () => {
    const program = encodeProgram([
      // PAGE_ALLOC from integer lattice coord
      insn(OPCODE.PAGE_ALLOC, 2, 0, 0),
      // TRIT_PACK from vec4 [p, a, c]
      insn(OPCODE.TRIT_PACK, 3, 1, 0),
      // TRIT_UNPACK from packed trit
      insn(OPCODE.TRIT_UNPACK, 4, 3, 0),
      // TRIT_SUPPORT
      insn(OPCODE.TRIT_SUPPORT, 5, 3, 0),
      // DUPLEX: MIRROR, DIVERGE, VERDICT
      insn(OPCODE.MIRROR, 6, 10, 0),
      insn(OPCODE.DIVERGE, 7, 10, 11),
      insn(OPCODE.VERDICT, 8, 5, 0, 0.5),
      insn(OPCODE.HALT),
    ]);

    const m = new Machine();
    m.loadVec4(0, [10, 20, 30, 0]);
    m.loadVec4(1, [1, 0.75, 0.5, 0]);
    m.loadTera(10, [0.8, 0.2, 0.7, 0.3]);
    m.loadTera(11, [0.3, 0.7, 0.4, 0.6]);
    m.run(program);

    const ind = new IndependentVm();
    ind.loadVec4(0, [10, 20, 30, 0]);
    ind.loadVec4(1, [1, 0.75, 0.5, 0]);
    ind.loadTera(10, [0.8, 0.2, 0.7, 0.3]);
    ind.loadTera(11, [0.3, 0.7, 0.4, 0.6]);
    ind.run(program);

    expect(ind.scalar(2)).toBe(m.scalar(2));
    expect(ind.scalar(3)).toBe(m.scalar(3));
    expect(ind.scalar(5)).toBe(m.scalar(5));
    expect(ind.scalar(7)).toBe(m.scalar(7));
    expect(ind.scalar(8)).toBe(m.scalar(8));

    // Check unpacked trit vec4
    const mUnpack = m.regs[4];
    const indUnpack = ind.getSlot(4);
    expect(indUnpack?.kind).toBe('vec4');
    if (indUnpack?.kind === 'vec4' && mUnpack?.kind === 'vec4') {
      expect(indUnpack.v[0]).toBe(mUnpack.v[0]);
      expect(indUnpack.v[1]).toBe(mUnpack.v[1]);
      expect(indUnpack.v[2]).toBe(mUnpack.v[2]);
    }
  });

  it('executes every assigned ISA opcode without trapping, driven off ASSIGNED_OPCODES so the count cannot go stale', () => {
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
      // `LT_U` on two u32 slots; `LANE` on the vec4 in r2 at a lane named by its immediate.
      [OPCODE.LT_U]: [9, 7, 21],
      [OPCODE.LANE]: [9, 2, 0],
    };

    const tensor = f32Tensor(Float32Array.from({ length: 16 }, (_, k) => k / 16), 4, 4);
    const ind = new IndependentVm(undefined, undefined, [tensor]);
    ind.loadTera(0, [0.9, 0.1, 0.6, 0.3]);
    ind.loadTera(1, [0.2, 0.8, 0.4, 0.6]);
    ind.loadVec4(2, [0.9, 0.1, 0.6, 0.3]);
    ind.loadVec4(3, [1, 0.5, 0.25, 0]);
    ind.loadVec4(4, [-1, 0.5, 0.25, 0]);
    ind.loadVec4(5, [10, 20, 30, 0]);
    ind.loadF32(6, 0.5);
    ind.loadU32(7, 42);
    ind.loadDist16(20, Float64Array.from({ length: 16 }, () => 1 / 16));
    ind.loadU32(21, 2);

    const IMMEDIATE: Partial<Record<number, number>> = {
      [OPCODE.SECTOR]: 4,
      [OPCODE.CONST_U]: 7,
      [OPCODE.W_AT]: 5,
      [OPCODE.W_DOT4]: 0,
      [OPCODE.W_MAT4]: 0,
      [OPCODE.W_ROW4]: 0,
      [OPCODE.VERDICT]: 0.5,
      [OPCODE.LANE]: 1,
    };

    for (const op of ASSIGNED_OPCODES) {
      const [rd, rs1, rs2] = operands[op]!;
      const withImm =
        op === OPCODE.GEODESIC ||
        op === OPCODE.NU ||
        op === OPCODE.KAPPA_PROJ ||
        op === OPCODE.VETO ||
        op === OPCODE.STORE_KAPPA ||
        op === OPCODE.VERDICT ||
        op === OPCODE.CONST_F;
      const imm = IMMEDIATE[op] ?? (withImm ? 0.5 : undefined);

      expect(() => ind.step(insn(op, rd, rs1, rs2, imm))).not.toThrow();
    }
  });

  it('computes and verifies reproducible light-client receipts', () => {
    const program = encodeProgram([
      insn(OPCODE.CONST_F, 0, 0, 0, 3.14159),
      insn(OPCODE.CONST_F, 1, 0, 0, 2.71828),
      insn(OPCODE.F_ADD, 2, 0, 1),
      insn(OPCODE.HALT),
    ]);

    const client1 = new IndependentLightClient();
    const receipt1 = client1.computeReceipt(program);

    const client2 = new IndependentLightClient();
    const receipt2 = client2.computeReceipt(program);

    expect(receipt1.stateHash).toBe(receipt2.stateHash);
    expect(receipt1.cost).toBe(4);
    expect(receipt1.halted).toBe(true);
    expect(client1.verify(receipt1, receipt2.stateHash)).toBe(true);

    expect(verifyIndependentReceipt(program, { cost: 4, halted: true })).toBe(true);
  });
});
