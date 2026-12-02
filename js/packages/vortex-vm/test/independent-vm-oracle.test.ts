// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The independent VM, held to the **third oracle** rather than to the reference.
 *
 * ## What this closes
 *
 * `IndependentVm` re-implements the decode, the dispatch, the loop, the slot discipline, the cost model
 * and the receipt. It does **not** re-implement the arithmetic: `independent-vm.ts` imports `frDist`,
 * `kappaProj`, `chirality`, `weightDot4` and the rest from the same `alu.ts` the reference `Machine` uses.
 * So every existing test in `independent-vm.test.ts`, which compares the two against each other, is a
 * comparison between a program and itself wearing a different hat — a bug in `frDist` is invisible to it
 * by construction.
 *
 * That is a defensible division of labour (the ALU *is* the specification, and a second implementation of
 * it is a second guess at what the specification meant), but it is a weaker claim than the header made,
 * and it left the repo in an odd position: it already **contains** a genuine independent reimplementation
 * of the algebra — `arcade-engine/src/nature.ts`, proved against a platform reference over its own
 * 200-case fixture — and that implementation never reached `IndependentVm`.
 *
 * The fixture `isa-parity.json` is the bridge. It is produced by *running* `nature.ts` (see
 * `scripts/gen-parity.ts`), so its expected values descend from the upstream reference and not from
 * anything in this package. Running the same programs through `IndependentVm` and comparing to that
 * fixture therefore closes:
 *
 *     platform reference ──▶ arcade-engine/nature.ts ──▶ fixture ──▶ IndependentVm
 *
 * which is a real oracle for the second VM's *use of* the ALU, not merely of its dispatch. The arithmetic
 * formulas remain shared and are still proved by `parity.test.ts` against the same fixture; what this file
 * adds is that `IndependentVm` is now in that chain rather than beside it.
 *
 * Tolerances are the fixture's own (`tolerance`), and the integer-valued read-outs are compared for
 * **exact** equality — a `meji` index is a threshold result, and no tolerance expresses "which of sixteen
 * cells".
 */
import { describe, expect, it } from 'vitest';
import fixtures from './fixtures/isa-parity.json';
import { IndependentVm, Machine, OPCODE, encodeProgram, insn } from '../src/index';

interface ParityCase {
  readonly a: readonly number[];
  readonly b: readonly number[];
  readonly kappa: number;
  readonly d_fr: number;
  readonly geodesic_mid: readonly number[];
  readonly proj: readonly number[];
  readonly ri: number;
  readonly coherence: number;
  readonly entropy: number;
  readonly entropy_axes: readonly number[];
  readonly meji: number;
  readonly odu: number;
  readonly chir: number;
  readonly chir_b: number;
  readonly dominant: number;
  readonly scale: number;
}

const cases = fixtures.cases as readonly ParityCase[];
const TOL = fixtures.tolerance as number;
const tup = (a: readonly number[]): [number, number, number, number] => [a[0]!, a[1]!, a[2]!, a[3]!];

describe('IndependentVm agrees with the upstream reference, through the fixture', () => {
  it('has a population with the boundary and tie structure the comparison needs', () => {
    // A fixture that is easy to match is not evidence. These are the same properties `parity.test.ts`
    // asserts, checked here so this file cannot quietly pass on a degenerate sample.
    expect(cases.length).toBeGreaterThanOrEqual(400);
    const boundary = cases.filter((c) => c.a.some((x) => x < 1e-3)).length;
    const ties = cases.filter((c) => c.chir === 0 || c.chir_b === 0).length;
    expect(boundary, 'boundary-heavy cases').toBeGreaterThan(50);
    expect(ties, 'exactly-tied chirality cases').toBeGreaterThan(0);
  });

  it('matches the reference on every float read-out, over all 400 cases', () => {
    // One program, both machines, once per case. The reference answers are the fixture's.
    //
    // The vector-valued fields matter as much as the scalars: `GEODESIC` and `KAPPA_PROJ` are where an
    // operand order or a branch is most easily transposed, and a comparison that only read scalars would
    // step straight over them.
    let worst = 0;
    let worstCase = -1;
    for (let i = 0; i < cases.length; i++) {
      const c = cases[i]!;
      const program = encodeProgram([
        insn(OPCODE.FR_DIST, 2, 0, 1),
        insn(OPCODE.RI, 3, 0, 0),
        insn(OPCODE.COHERENCE, 4, 0, 0),
        insn(OPCODE.ENTROPY, 5, 0, 0),
        insn(OPCODE.GEODESIC, 6, 0, 1, 0.5),
        // `GEODESIC` lands a *register*, not a vector, so its probability coordinates are projected out
        // with `REG_V` before they can be compared — the fixture records `geodesic_mid` as `v`.
        insn(OPCODE.REG_V, 9, 6, 0),
        insn(OPCODE.REG_V, 7, 0, 0),
        insn(OPCODE.KAPPA_PROJ, 8, 7, 0, c.kappa),
        insn(OPCODE.HALT),
      ]);
      const ind = new IndependentVm();
      ind.loadTera(0, tup(c.a));
      ind.loadTera(1, tup(c.b));
      ind.run(program);

      const note = (err: number) => {
        if (err > worst) {
          worst = err;
          worstCase = i;
        }
      };
      for (const [reg, want] of [
        [2, c.d_fr],
        [3, c.ri],
        [4, c.coherence],
        [5, c.entropy],
      ] as const) {
        note(Math.abs(ind.scalar(reg) - want));
      }
      for (let d = 0; d < 4; d++) {
        note(Math.abs((ind.vec4(9)[d] ?? 0) - (c.geodesic_mid[d] ?? 0)));
        note(Math.abs((ind.vec4(8)[d] ?? 0) - (c.proj[d] ?? 0)));
      }
    }
    expect(worst, `worst error at case ${worstCase}`).toBeLessThan(TOL);
  });

  it('matches the reference on the integer read-outs exactly, with no tolerance at all', () => {
    // These are threshold results. `meji` says which of sixteen cells a state is in; a tolerance of
    // 1e-6 on an integer would pass while the two implementations meant different cells.
    for (const c of cases) {
      const program = encodeProgram([
        insn(OPCODE.MEJI_IDX, 2, 0, 0),
        insn(OPCODE.ODU_IDX, 3, 0, 0),
        insn(OPCODE.CHIRALITY, 4, 0, 0),
        insn(OPCODE.CHIRALITY, 6, 1, 0),
        insn(OPCODE.HALT),
      ]);
      const ind = new IndependentVm();
      ind.loadTera(0, tup(c.a));
      ind.loadTera(1, tup(c.b));
      ind.run(program);
      expect(ind.scalar(2), 'meji').toBe(c.meji);
      // `nature.ts` reaches the same cell by argmax over the 16-bin distribution while the ISA
      // thresholds at ½. The fixture carries both names for the same answer, and agreeing with the second
      // is the lossless-recovery theorem showing up as an assertion.
      expect(ind.scalar(2), 'meji == the argmax cell').toBe(c.dominant);
      expect(ind.scalar(3), 'odu').toBe(c.odu);
      // `CHIRALITY` stores its sign **biased by one** so that 0 can mean "uninitialised" and −1 survives a
      // register file holding only unsigned words. `u32()` reads it rather than `scalar()`, because the
      // bias is a property of the ISA rather than of the float it happens to look like.
      expect(ind.u32(4) - 1, 'chirality of a').toBe(c.chir);
      expect(ind.u32(6) - 1, 'chirality of b').toBe(c.chir_b);
    }
  });

  it('agrees with the reference Machine on these same cases, so the two paths are tied', () => {
    // The point of the pair: `IndependentVm` and `Machine` agree *and* both agree with the upstream
    // reference. Either half alone is weaker — the first is a comparison against itself, the second does
    // not exercise the second VM at all.
    let worst = 0;
    for (const c of cases) {
      const program = encodeProgram([
        insn(OPCODE.FR_DIST, 2, 0, 1),
        insn(OPCODE.RI, 3, 0, 0),
        insn(OPCODE.COHERENCE, 4, 0, 0),
        insn(OPCODE.ENTROPY, 5, 0, 0),
        // `KAPPA_PROJ` reads a vector or a register, not the `f32` in r4 — so `v` of `a` is projected
        // into r6 first, and the projection lands in r7.
        insn(OPCODE.REG_V, 6, 0, 0),
        insn(OPCODE.KAPPA_PROJ, 7, 6, 0, c.kappa),
        insn(OPCODE.HALT),
      ]);
      const ind = new IndependentVm();
      ind.loadTera(0, tup(c.a));
      ind.loadTera(1, tup(c.b));
      ind.run(program);

      const m = new Machine();
      m.loadTera(0, tup(c.a));
      m.loadTera(1, tup(c.b));
      m.run(program);

      for (const r of [2, 3, 4, 5]) worst = Math.max(worst, Math.abs(ind.scalar(r) - m.scalar(r)));
      // κ projection is where a naive implementation diverges from the active-set one by up to 0.081,
      // so this is the lane that would expose a divergence the tolerance above might forgive. The
      // reference exposes only `scalar`, so the vector register is read off the public `regs` array — which
      // is public precisely so a caller does not have to guess at its internals.
      const mine = ind.vec4(7);
      const theirs = m.regs[7];
      if (theirs?.kind !== 'vec4') throw new Error(`expected a vec4 in r7, found '${theirs?.kind ?? 'nothing'}'`);
      for (let d = 0; d < 4; d++) worst = Math.max(worst, Math.abs(mine[d]! - theirs.v[d]!));
    }
    expect(worst).toBe(0);
  });
});