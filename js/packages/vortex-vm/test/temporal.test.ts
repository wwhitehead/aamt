// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  Machine,
  OPCODE,
  TURN,
  Trap,
  dsinTurn,
  encodeProgram,
  insn,
  oscillate,
  phaseAdd,
  phaseAt,
  sector,
} from '../src/index';

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s;
  };
}

/** Trailing zero bits of a u32 (32 for zero). */
const tz = (n: number): number => (n === 0 ? 32 : 31 - Math.clz32(n & -n));

describe('integer phase: exact periods', () => {
  it('returns to the same phase after P = 2³² / 2^ν(rate) ticks, bit for bit', () => {
    const r = lcg(8);
    for (let i = 0; i < 20_000; i++) {
      const rate = r() >>> (r() % 32); // spread the trailing-zero counts
      const t = r();
      const period = 2 ** (32 - tz(rate));
      expect(phaseAt(rate, t + period)).toBe(phaseAt(rate, t));
      expect(oscillate(phaseAt(rate, t + period))).toBe(oscillate(phaseAt(rate, t)));
      if (period > 1) expect(phaseAt(rate, t + period / 2)).not.toBe(phaseAt(rate, t)); // and no shorter power-of-two period
    }
  });

  it('agrees with step-by-step accumulation, which is what a running clock does', () => {
    const r = lcg(9);
    for (let k = 0; k < 50; k++) {
      const rate = r();
      let p = 0;
      for (let t = 1; t <= 10_000; t++) {
        p = phaseAdd(p, rate);
        if (t % 997 === 0) expect(p).toBe(phaseAt(rate, t));
      }
    }
  });

  it('is exact for power-of-two rates; for other rates its error is the rate rounding, not accumulation', () => {
    // What integer phase buys, stated precisely. A power-of-two rate returns to its
    // start exactly, forever. Any other rate must round to the nearest 2⁻³² turn, and
    // that rounding is a systematic per-tick error (≤ 2⁻³³ turn). Over 10⁷ ticks at
    // 1/1000 turn per tick that is ~6.9e-4 turn, which is LARGER than an f64 radian
    // accumulator's ~8.8e-7 turn. The integer clock's advantage is not accuracy for
    // arbitrary frequencies: it is that the result is the same bits on every backend,
    // including an f32-only GPU, independent of summation order.
    const ticks = 10_000_000;
    expect(oscillate(phaseAt(TURN / 1024, 1024 * 10_000))).toBe(oscillate(0));
    expect(phaseAt(TURN / 1024, 1024 * 10_000)).toBe(0);

    const rate = Math.round(TURN / 1000);
    const integerTurns = phaseAt(rate, ticks) / TURN;
    const integerError = Math.min(integerTurns, 1 - integerTurns);
    const perTick = Math.abs(rate - TURN / 1000) / TURN;
    expect(perTick).toBeLessThanOrEqual(2 ** -33);
    expect(integerError).toBeCloseTo(perTick * ticks, 9);

    let radians = 0;
    for (let t = 0; t < ticks; t++) radians += (2 * Math.PI) / 1000;
    const floatTurns = (radians / (2 * Math.PI)) % 1;
    const floatError = Math.min(floatTurns, 1 - floatTurns);
    expect(floatError).toBeGreaterThan(0); // the float accumulator wanders too…
    expect(floatError).toBeLessThan(integerError); // …but less than the rate rounding, for this rate
  });
});

describe('oscillate: the tabled sine, indexed by phase bits', () => {
  it('tracks Math.sin to the table resolution', () => {
    const r = lcg(10);
    let worst = 0;
    for (let i = 0; i < 100_000; i++) {
      const p = r();
      worst = Math.max(worst, Math.abs(dsinTurn(p) - Math.sin((2 * Math.PI * p) / TURN)));
    }
    // Linear interpolation over 8192 entries: error ≤ (Δ²/8)·max|sin''| = (2π/8192)²/8 ≈ 7.4e-8.
    expect(worst).toBeLessThan(7.5e-8);
  });

  it('hits the cardinal points exactly where the table does', () => {
    expect(oscillate(0)).toBe(0);
    expect(oscillate(TURN / 4)).toBe(1);
    expect(oscillate((3 * TURN) / 4)).toBe(-1);
  });
});

describe('sector: equal parts of the turn', () => {
  it('splits the turn into the four breath phases at exact quarter boundaries', () => {
    expect([0, TURN / 4 - 1, TURN / 4, TURN / 2, (3 * TURN) / 4, TURN - 1].map((p) => sector(p, 4))).toEqual([
      0, 0, 1, 2, 3, 3,
    ]);
  });

  it('is exact for every count: each sector holds floor or ceil of 2³²/n phases', () => {
    const r = lcg(11);
    for (let i = 0; i < 2000; i++) {
      const n = 1 + (r() % 65536);
      const k = r() % n;
      const start = Math.ceil((k * TURN) / n);
      expect(sector(start, n)).toBe(k);
      if (start > 0) expect(sector(start - 1, n)).toBe(k - 1);
    }
  });

  it('refuses a non-integer or out-of-range count', () => {
    for (const n of [0, 0.5, 65537, Number.NaN]) expect(() => sector(1, n)).toThrow(RangeError);
  });
});

describe('scalar ops on the Machine', () => {
  it('select keeps rd when the condition is 0 and takes the value otherwise', () => {
    for (const cond of [0, 1, 7]) {
      const m = new Machine();
      m.loadU32(0, cond);
      m.loadF32(1, 2.5); // then
      m.loadF32(2, -1); // else
      m.run(encodeProgram([insn(OPCODE.MOVE, 3, 2), insn(OPCODE.SELECT, 3, 0, 1)]));
      expect(m.regs[3]).toEqual({ kind: 'f32', v: cond === 0 ? -1 : 2.5 });
    }
  });

  it('refuses f32 arithmetic on a u32 and a phase op on an f32', () => {
    const m = new Machine();
    m.loadU32(0, 3);
    m.loadF32(1, 3);
    expect(() => m.run(encodeProgram([insn(OPCODE.F_ADD, 2, 0, 1)]))).toThrow(Trap);
    expect(() => m.run(encodeProgram([insn(OPCODE.PHASE_ADD, 2, 1, 0)]))).toThrow(Trap);
  });

  it('traps on a constant that is not a u32 or a sector count that is not an integer', () => {
    expect(() => new Machine().run(encodeProgram([insn(OPCODE.CONST_U, 0, 0, 0, -1)]))).toThrow(/CONST_U/);
    const m = new Machine();
    m.loadU32(0, 5);
    expect(() => m.run(encodeProgram([insn(OPCODE.SECTOR, 1, 0, 0, 2.5)]))).toThrow(/SECTOR/);
  });
});
