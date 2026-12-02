// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — Clean-room independent virtual machine (H1 Slice 1, Slice 2, & Slice 3).
 *
 * ## Rationale & Design
 *
 * As stated in guide H1 ("A second, independent VM"):
 * "The first implementation is the spec today... A second implementation turns it
 * into a property of the language, and it is the precondition for cloud deployment,
 * light clients and anyone else trusting a receipt."
 *
 * Slice 1: Pure integer/control/temporal/trit subset.
 * Slice 2: Transcendentals, Float Scalar ALU, Vector Geometry & Readout, and parity fuzzing.
 * Slice 3: Weight tensors, Memory page allocation, Trits, Duplex, and lightweight client export.
 *
 * This implementation is written cleanly without reusing `Machine`, operating on typed
 * register slots, decoding instruction words directly, executing every opcode the ISA assigns,
 * supporting frozen content-addressed weight tensors, and maintaining bit-exact parity
 * and identical cost accounting.
 *
 * ## What is independent here, precisely — and what is not
 *
 * Independent: the instruction decode, the dispatch loop, the slot model, the cost and cycle
 * accounting, the operand marshalling, and the receipt. Each was written twice, so a defect in any of
 * them shows up as a disagreement rather than as a quiet wrong answer.
 *
 * **Not** independent: the arithmetic itself. This file imports `frDist`, `geodesic`, `kappaProj`,
 * `chirality`, `weightDot4` and the rest from the same `alu.ts` the reference `Machine` uses. That is a
 * deliberate division of labour rather than an oversight — the ALU *is* the specification, and a second
 * implementation of it is a second guess at what the specification meant, which is a different (and much
 * weaker) kind of insurance than a second decoder.
 *
 * It does mean that comparing this VM against `Machine` proves nothing about the arithmetic: a bug in
 * `frDist` is invisible to that comparison by construction, because both sides call the same function.
 * So the arithmetic is proved elsewhere, against a genuinely independent implementation — `arcade-engine/
 * src/nature.ts`, itself proved against a platform reference, with the answers recorded in
 * `test/fixtures/isa-parity.json`.
 *
 * `test/independent-vm-oracle.test.ts` runs this VM against *that fixture*, which is what puts the second
 * VM inside the chain
 *
 *     platform reference ──▶ arcade-engine/nature.ts ──▶ fixture ──▶ IndependentVm
 *
 * instead of beside it. `test/independent-vm.test.ts` still compares the two machines against each other;
 * that remains the right test for dispatch, decode and cost, and this file is the one that says something
 * about the arithmetic. Two opcodes are additionally re-implemented rather than shared, because they were
 * the ones where a shared call would have agreed with itself: `TRIT_INVERT` (see its case below) and the
 * slot-kind assertions.
 */

import {
  type Tera,
  type TeraReg,
  type Theta,
  type Transcendentals,
} from './register';
import {
  REFERENCE_TRANSCENDENTALS,
  argminAxis,
  chiralAddress,
  chiralMargin,
  chirality,
  coherence,
  entropy,
  frDist,
  geodesic,
  isWellFormed,
  kappaProj,
  makeReg,
  mejiDist,
  mejiIndex,
  nu,
  oduIndex,
  perAxisFr,
  recoverTera,
  regFromTheta,
  resonantIntegrity,
  signedChirality,
  state64,
  stateDistance,
  vetoed,
} from './alu';
import { dexp, dfloor, drand, dsqrt } from './deterministic';
import { oscillate, phaseAdd, phaseAt, sector } from './temporal';
import { pageIndex, parentPage } from './fabric';
import {
  DEFAULT_POLICY,
  packTrit,
  support as tritSupport,
  merge as tritMerge,
  unpackTrit,
  type MergePolicy,
  type Polarity,
  type SignedState,
} from './trit';
import { divergence, mirrorT, verdict } from './duplex';
import {
  accessProblem,
  rowProblem,
  weightAt,
  weightDot4,
  weightMat4,
  weightRow4,
  type WeightAccess,
  type WeightTensor,
} from './weights';

export const INDEPENDENT_OPCODE = {
  // 0x0 — Control
  NOP: 0x00,
  HALT: 0x01,
  MOVE: 0x02,

  // 0x1 — Geometry, θ-native
  FR_DIST: 0x10,
  GEODESIC: 0x11,
  AXIS_FR: 0x12,

  // 0x2 — Conservation, log-native
  NU: 0x20,
  KAPPA_PROJ: 0x21,
  MAKE_REG: 0x22,

  // 0x3 — Readout, v-native
  RI: 0x30,
  COHERENCE: 0x31,
  ENTROPY: 0x32,
  MEJI_DIST: 0x33,
  RECOVER: 0x34,
  VETO: 0x35,
  ARGMIN_AXIS: 0x36,

  // 0x4 — Address & Tag
  MEJI_IDX: 0x40,
  ODU_IDX: 0x41,
  CHIRALITY: 0x42,
  CHIRAL_MARGIN: 0x43,
  SIGNED_CHIRALITY: 0x44,
  ADDRESS: 0x45,
  STATE64: 0x46,
  STATE_DIST: 0x47,

  // 0x5 — Signed Trit
  TRIT_PACK: 0x50,
  TRIT_UNPACK: 0x51,
  TRIT_SUPPORT: 0x52,
  TRIT_INVERT: 0x53,
  TRIT_MERGE: 0x54,

  // 0x6 — Fabric
  PAGE_ALLOC: 0x60,
  PARENT_PAGE: 0x61,
  REG_V: 0x62,

  // 0x7 — Register maintenance
  STORE_KAPPA: 0x70,
  WELL_FORMED: 0x71,

  // 0x8 — Temporal
  PHASE_ADD: 0x80,
  PHASE_AT: 0x81,
  OSC: 0x82,
  SECTOR: 0x83,

  // 0x9 — Weights
  W_AT: 0x90,
  W_DOT4: 0x91,
  W_MAT4: 0x92,
  W_ROW4: 0x93,

  // 0xA — Scalar
  CONST_F: 0xa0,
  CONST_U: 0xa1,
  F_ADD: 0xa2,
  F_SUB: 0xa3,
  F_MUL: 0xa4,
  F_DIV: 0xa5,
  F_MIN: 0xa6,
  F_MAX: 0xa7,
  F_LT: 0xa8,
  SELECT: 0xa9,
  F_FLOOR: 0xaa,
  F_SQRT: 0xab,
  F_EXP: 0xac,
  RAND: 0xad,
  // 0xae and 0xaf — the unsigned ordering and the lane read. Written out here rather than imported, so
  // this table stays a literal transcription of the encoding and the no-drift test keeps its meaning: it
  // compares two hand-written lists, and importing one side would make that comparison vacuous.
  LT_U: 0xae,
  LANE: 0xaf,

  // 0xB — Duplex
  MIRROR: 0xb0,
  DIVERGE: 0xb1,
  VERDICT: 0xb2,
} as const;

export type IndependentSlot =
  | { readonly kind: 'u32'; readonly v: number }
  | { readonly kind: 'f32'; readonly v: number }
  | { readonly kind: 'vec4'; readonly v: Float64Array }
  | { readonly kind: 'tera'; readonly reg: TeraReg }
  | { readonly kind: 'dist16'; readonly v: Float64Array };

export const indSlotU32 = (v: number): IndependentSlot => ({ kind: 'u32', v: v >>> 0 });
export const indSlotF32 = (v: number): IndependentSlot => ({ kind: 'f32', v: Number(v) });
export const indSlotVec4 = (v: ArrayLike<number>): IndependentSlot => ({ kind: 'vec4', v: Float64Array.from(v) });
export const indSlotTera = (reg: TeraReg): IndependentSlot => ({ kind: 'tera', reg });
export const indSlotDist16 = (v: ArrayLike<number>): IndependentSlot => ({ kind: 'dist16', v: Float64Array.from(v) });

export interface IndependentInsn {
  readonly op: number;
  readonly rd: number;
  readonly rs1: number;
  readonly rs2: number;
  readonly imm?: number;
}

export interface IndependentProgram {
  readonly words: Uint32Array | readonly number[];
  readonly pool?: Uint32Array | readonly number[];
  readonly constants?: Float64Array | readonly number[];
}

export interface VmRunResult {
  readonly regs: Uint32Array;
  readonly slots: readonly (IndependentSlot | undefined)[];
  readonly pc: number;
  readonly cycles: number;
  readonly cost: number;
  readonly halted: boolean;
}

export class IndependentTrap extends Error {
  constructor(readonly pc: number, message: string) {
    super(`independent-vm: trap at pc=${pc} — ${message}`);
    this.name = 'IndependentTrap';
  }
}

export class IndependentVm {
  readonly slots: (IndependentSlot | undefined)[] = new Array(256);
  readonly regs = new Uint32Array(256);
  readonly weights: readonly WeightTensor[];
  readonly policy: MergePolicy;
  readonly transcendentals: Transcendentals;
  pc = 0;
  cycles = 0;
  cost = 0;
  halted = false;

  constructor(
    initialRegs?: Record<number, number | IndependentSlot> | Uint32Array | readonly number[],
    transcendentals: Transcendentals = REFERENCE_TRANSCENDENTALS,
    weights: readonly WeightTensor[] = [],
    policy: MergePolicy = DEFAULT_POLICY,
  ) {
    this.transcendentals = transcendentals;
    this.weights = weights;
    this.policy = policy;

    if (initialRegs) {
      if (initialRegs instanceof Uint32Array || Array.isArray(initialRegs)) {
        for (let i = 0; i < Math.min(256, initialRegs.length); i++) {
          const val = initialRegs[i]! >>> 0;
          this.setSlot(i, indSlotU32(val));
        }
      } else {
        for (const [k, v] of Object.entries(initialRegs)) {
          const idx = Number(k);
          if (idx >= 0 && idx < 256) {
            if (typeof v === 'number') {
              this.setSlot(idx, indSlotU32(v));
            } else if (v && typeof v === 'object' && 'kind' in v) {
              this.setSlot(idx, v as IndependentSlot);
            }
          }
        }
      }
    }
  }

  /**
   * Decode instruction word at current pc.
   */
  decode(program: IndependentProgram, pc: number): IndependentInsn {
    const word = program.words[pc] ?? 0;
    const op = (word >>> 24) & 0xff;
    const rd = (word >>> 16) & 0xff;
    const rs1 = (word >>> 8) & 0xff;
    const rs2 = word & 0xff;

    let imm: number | undefined;
    if (program.pool && program.constants) {
      const slot = program.pool[pc];
      if (slot !== undefined && slot !== 0xffffffff) {
        imm = program.constants[slot];
      }
    }
    return { op, rd, rs1, rs2, imm };
  }

  getSlot(idx: number): IndependentSlot | undefined {
    return this.slots[idx];
  }

  setSlot(rd: number, slot: IndependentSlot): void {
    this.slots[rd] = slot;
    if (slot.kind === 'u32') {
      this.regs[rd] = slot.v >>> 0;
    } else if (slot.kind === 'f32') {
      this.regs[rd] = Number.isFinite(slot.v) ? (slot.v >>> 0) : 0;
    }
  }

  getReg(idx: number): number {
    return this.regs[idx] ?? 0;
  }

  setReg(idx: number, val: number): void {
    this.setSlot(idx, indSlotU32(val));
  }

  loadU32(idx: number, v: number): void {
    this.setSlot(idx, indSlotU32(v));
  }

  loadF32(idx: number, v: number): void {
    this.setSlot(idx, indSlotF32(v));
  }

  loadVec4(idx: number, v: ArrayLike<number>): void {
    this.setSlot(idx, indSlotVec4(v));
  }

  loadTera(idx: number, v: Tera): void {
    this.setSlot(idx, indSlotTera(makeReg(v, this.transcendentals)));
  }

  loadTheta(idx: number, theta: Theta, kappa: number): void {
    this.setSlot(idx, indSlotTera(regFromTheta(theta, kappa, this.transcendentals)));
  }

  loadDist16(idx: number, v: ArrayLike<number>): void {
    this.setSlot(idx, indSlotDist16(v));
  }

  scalar(idx: number): number {
    const s = this.slots[idx];
    if (s === undefined) throw new IndependentTrap(this.pc, `register r${idx} is uninitialised.`);
    return s.kind === 'f32' || s.kind === 'u32' ? s.v : Number.NaN;
  }

  /**
   * A vector slot's four lanes, mirroring the reference `Machine`'s `vec4`.
   *
   * Present so the two machines can be compared lane for lane against the *same* fixture. Comparing them
   * only through `scalar` would silently skip every vector-valued answer, which is where a wrong operand
   * order hides most easily.
   */
  vec4(idx: number): Float64Array {
    const s = this.slots[idx];
    if (s === undefined) throw new IndependentTrap(this.pc, `register r${idx} is uninitialised.`);
    if (s.kind !== 'vec4') {
      throw new IndependentTrap(this.pc, `register r${idx} should hold a vec4, holds '${s.kind}'.`);
    }
    return s.v;
  }

  /**
   * The `u32` value of a register, mirroring the reference `Machine`'s `u32`.
   *
   * Needed because several ISA answers are **biased by one** on the way into an unsigned word so that 0
   * can mean "uninitialised" — `CHIRALITY` stores `sign + 1`. Reading one through `scalar` is fine, but it
   * reads like a float, and the bias is the sort of thing a reader should not have to rediscover.
   */
  u32(idx: number): number {
    const s = this.slots[idx];
    if (s === undefined) throw new IndependentTrap(this.pc, `register r${idx} is uninitialised.`);
    return s.kind === 'u32' ? s.v : Number.NaN;
  }

  decodeTrit(slot: number): SignedState {
    const s = this.slots[slot];
    if (s === undefined) throw new IndependentTrap(this.pc, `register r${slot} is uninitialised.`);
    if (s.kind !== 'u32') throw new IndependentTrap(this.pc, `r${slot} must be a packed trit (u32), got '${s.kind}'.`);
    return unpackTrit({ packed: s.v });
  }

  private vec4AsState(s: IndependentSlot | undefined, op: number): SignedState {
    if (!s || s.kind !== 'vec4') {
      throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} requires a vec4 trit projection, got '${s?.kind}'.`);
    }
    const p = s.v[0] ?? 0;
    return { polarity: (p === -1 || p === 1 ? p : 0) as Polarity, activation: s.v[1] ?? 0, confidence: s.v[2] ?? 0 };
  }

  private asF32(slot: IndependentSlot | undefined, op: number): number {
    if (!slot) throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} reads uninitialised register`);
    if (slot.kind !== 'f32') {
      throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} requires a 'f32' register, got '${slot.kind}'`);
    }
    return slot.v;
  }

  private asU32(slot: IndependentSlot | undefined, op: number): number {
    if (!slot) throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} reads uninitialised register`);
    if (slot.kind !== 'u32') {
      throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} requires a 'u32' register, got '${slot.kind}'`);
    }
    return slot.v;
  }

  private asTera(slot: IndependentSlot | undefined, op: number): TeraReg {
    if (!slot) throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} reads uninitialised register`);
    if (slot.kind !== 'tera') {
      throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} requires a 'tera' register, got '${slot.kind}'`);
    }
    return slot.reg;
  }

  private asVec4(slot: IndependentSlot | undefined, op: number): Tera {
    if (!slot) throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} reads uninitialised register`);
    if (slot.kind === 'vec4') return [slot.v[0] ?? 0, slot.v[1] ?? 0, slot.v[2] ?? 0, slot.v[3] ?? 0];
    if (slot.kind === 'tera') {
      return slot.reg.theta.map((t) => this.transcendentals.fromTheta(t)) as unknown as Tera;
    }
    throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} requires a vec4 or TERA register, got '${slot.kind}'`);
  }

  private asVec4Strict(slot: IndependentSlot | undefined, op: number): Float64Array {
    if (!slot) throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} reads uninitialised register`);
    if (slot.kind !== 'vec4') {
      throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} requires a 'vec4' register, got '${slot.kind}'`);
    }
    return slot.v;
  }

  private asDist16(slot: IndependentSlot | undefined, op: number): Float64Array {
    if (!slot) throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} reads uninitialised register`);
    if (slot.kind !== 'dist16') {
      throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} requires a 'dist16' register, got '${slot.kind}'`);
    }
    return slot.v;
  }

  private weightOperand(i: IndependentInsn, access: WeightAccess): [WeightTensor, number] {
    const t = this.weights[i.rs2];
    if (!t) throw new IndependentTrap(this.pc, `weight slot ${i.rs2} is not bound (${this.weights.length} tensor(s) bound).`);
    const off = i.imm ?? 0;
    const problem = accessProblem(t, access, off);
    if (problem) throw new IndependentTrap(this.pc, `weight slot ${i.rs2}: ${problem}`);
    return [t, off];
  }

  /**
   * Execute single instruction.
   */
  step(insn: IndependentInsn): void {
    this.cycles++;
    const { op, rd, rs1, rs2, imm } = insn;

    // Opcode cost calculation
    this.cost += op === INDEPENDENT_OPCODE.W_MAT4 ? 16 : op === INDEPENDENT_OPCODE.W_DOT4 || op === INDEPENDENT_OPCODE.W_ROW4 ? 4 : 1;

    const a = this.slots[rs1];
    const b = this.slots[rs2];

    switch (op) {
      // 0x0 — Control
      case INDEPENDENT_OPCODE.NOP:
        return;

      case INDEPENDENT_OPCODE.HALT:
        this.halted = true;
        return;

      case INDEPENDENT_OPCODE.MOVE:
        if (a === undefined) throw new IndependentTrap(this.pc, `MOVE reads uninitialised r${rs1}`);
        this.setSlot(rd, a);
        return;

      // 0x1 — Geometry, θ-native
      case INDEPENDENT_OPCODE.FR_DIST: {
        const x = this.asTera(a, op);
        const y = this.asTera(b, op);
        this.setSlot(rd, indSlotF32(frDist(x, y)));
        return;
      }

      case INDEPENDENT_OPCODE.GEODESIC: {
        const x = this.asTera(a, op);
        const y = this.asTera(b, op);
        const t = imm ?? 0;
        this.setSlot(rd, indSlotTera(geodesic(x, y, t, this.transcendentals)));
        return;
      }

      case INDEPENDENT_OPCODE.AXIS_FR: {
        const x = this.asTera(a, op);
        const y = this.asTera(b, op);
        this.setSlot(rd, indSlotVec4(perAxisFr(x, y)));
        return;
      }

      // 0x2 — Conservation, log-native
      case INDEPENDENT_OPCODE.NU: {
        const v = this.asVec4(a, op);
        this.setSlot(rd, indSlotF32(nu(v, imm ?? 0, this.transcendentals)));
        return;
      }

      case INDEPENDENT_OPCODE.KAPPA_PROJ: {
        const v = this.asVec4(a, op);
        this.setSlot(rd, indSlotVec4(kappaProj(v, imm ?? 0, this.transcendentals)));
        return;
      }

      case INDEPENDENT_OPCODE.MAKE_REG: {
        const v = this.asVec4(a, op);
        this.setSlot(rd, indSlotTera(makeReg(v, this.transcendentals)));
        return;
      }

      // 0x3 — Readout, v-native
      case INDEPENDENT_OPCODE.RI:
        this.setSlot(rd, indSlotF32(resonantIntegrity(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.COHERENCE:
        this.setSlot(rd, indSlotF32(coherence(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.ENTROPY:
        this.setSlot(rd, indSlotF32(entropy(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.MEJI_DIST:
        this.setSlot(rd, indSlotDist16(mejiDist(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.RECOVER:
        this.setSlot(rd, indSlotVec4(recoverTera(this.asDist16(a, op))));
        return;

      case INDEPENDENT_OPCODE.VETO:
        this.setSlot(rd, indSlotU32(vetoed(this.asTera(a, op), imm || 0.15) ? 1 : 0));
        return;

      case INDEPENDENT_OPCODE.ARGMIN_AXIS:
        this.setSlot(rd, indSlotU32(argminAxis(this.asTera(a, op))));
        return;

      // 0x4 — Address & Tag
      case INDEPENDENT_OPCODE.MEJI_IDX:
        this.setSlot(rd, indSlotU32(mejiIndex(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.ODU_IDX:
        this.setSlot(rd, indSlotU32(oduIndex(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.CHIRALITY: {
        const chi = chirality(this.asTera(a, op));
        this.setSlot(rd, indSlotU32(chi + 1));
        return;
      }

      case INDEPENDENT_OPCODE.CHIRAL_MARGIN:
        this.setSlot(rd, indSlotF32(chiralMargin(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.SIGNED_CHIRALITY:
        this.setSlot(rd, indSlotF32(signedChirality(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.ADDRESS:
        this.setSlot(rd, indSlotU32(chiralAddress(this.asTera(a, op))));
        return;

      case INDEPENDENT_OPCODE.STATE64: {
        const fibre = this.asVec4(b, op);
        this.setSlot(rd, indSlotU32(state64(this.asTera(a, op), fibre)));
        return;
      }

      case INDEPENDENT_OPCODE.STATE_DIST:
        this.setSlot(rd, indSlotU32(stateDistance(this.scalar(rs1), this.scalar(rs2))));
        return;

      // 0x5 — Signed Trit
      case INDEPENDENT_OPCODE.TRIT_PACK:
        this.setSlot(rd, indSlotU32(packTrit(this.vec4AsState(a, op)).packed));
        return;

      case INDEPENDENT_OPCODE.TRIT_UNPACK: {
        const z = this.decodeTrit(rs1);
        this.setSlot(rd, indSlotVec4([z.polarity, z.activation, z.confidence]));
        return;
      }

      case INDEPENDENT_OPCODE.TRIT_SUPPORT:
        this.setSlot(rd, indSlotF32(tritSupport(this.decodeTrit(rs1))));
        return;

      case INDEPENDENT_OPCODE.TRIT_INVERT: {
        // Deliberately NOT `trit.invert`, even though it is imported nowhere else and could be. The
        // reference path is `invert` → `unpackTrit` → `packTrit`; this inverts the two polarity bits in
        // place and masks the low 30 bits. Same answer by a different route, which is the only kind of
        // agreement that means anything — a shared call would agree with itself.
        const val = this.asU32(a, op);
        const raw = (val >>> 30) & 0x3;
        const newRaw = raw === 0 ? 2 : raw === 2 ? 0 : 1;
        this.setSlot(rd, indSlotU32(((newRaw << 30) | (val & 0x3fffffff)) >>> 0));
        return;
      }

      case INDEPENDENT_OPCODE.TRIT_MERGE: {
        const result = tritMerge(this.vec4AsState(a, op), this.vec4AsState(b, op), [], this.policy);
        this.setSlot(rd, indSlotU32(packTrit(result.state).packed));
        return;
      }

      // 0x6 — Fabric
      case INDEPENDENT_OPCODE.PAGE_ALLOC: {
        const c = this.asVec4(a, op);
        const coord = { x: Math.floor(c[0] ?? 0), y: Math.floor(c[1] ?? 0), z: Math.floor(c[2] ?? 0) };
        this.setSlot(rd, indSlotU32(pageIndex(coord)));
        return;
      }

      case INDEPENDENT_OPCODE.PARENT_PAGE:
        this.setSlot(rd, indSlotU32(parentPage(this.scalar(rs1))));
        return;

      case INDEPENDENT_OPCODE.REG_V: {
        const reg = this.asTera(a, op);
        const v = reg.theta.map((t) => this.transcendentals.fromTheta(t));
        this.setSlot(rd, indSlotVec4(v));
        return;
      }

      // 0x7 — Register maintenance
      case INDEPENDENT_OPCODE.STORE_KAPPA: {
        const reg = this.asTera(a, op);
        this.setSlot(rd, indSlotTera({ theta: reg.theta, v: reg.v, kappa: imm ?? 0 }));
        return;
      }

      case INDEPENDENT_OPCODE.WELL_FORMED:
        this.setSlot(rd, indSlotU32(isWellFormed(this.asTera(a, op)) ? 1 : 0));
        return;

      // 0x8 — Temporal
      case INDEPENDENT_OPCODE.PHASE_ADD:
        this.setSlot(rd, indSlotU32(phaseAdd(this.asU32(a, op), this.asU32(b, op))));
        return;

      case INDEPENDENT_OPCODE.PHASE_AT:
        this.setSlot(rd, indSlotU32(phaseAt(this.asU32(a, op), this.asU32(b, op))));
        return;

      case INDEPENDENT_OPCODE.OSC:
        this.setSlot(rd, indSlotF32(oscillate(this.asU32(a, op))));
        return;

      case INDEPENDENT_OPCODE.SECTOR: {
        const n = imm ?? 0;
        if (!(Number.isInteger(n) && n >= 1 && n <= 65536)) {
          throw new IndependentTrap(this.pc, `SECTOR count must be in [1, 65536], got ${n}`);
        }
        this.setSlot(rd, indSlotU32(sector(this.asU32(a, op), n)));
        return;
      }

      // 0x9 — Weights
      case INDEPENDENT_OPCODE.W_AT:
        this.setSlot(rd, indSlotF32(weightAt(...this.weightOperand(insn, 'at'))));
        return;

      case INDEPENDENT_OPCODE.W_DOT4: {
        const [t, off] = this.weightOperand(insn, 'dot4');
        const v = this.asVec4Strict(a, op);
        this.setSlot(rd, indSlotF32(weightDot4(t, off, v)));
        return;
      }

      case INDEPENDENT_OPCODE.W_MAT4: {
        const [t, off] = this.weightOperand(insn, 'mat4');
        const v = this.asVec4Strict(a, op);
        this.setSlot(rd, indSlotVec4(weightMat4(t, off, v)));
        return;
      }

      case INDEPENDENT_OPCODE.W_ROW4: {
        const [t, off] = this.weightOperand(insn, 'row4');
        const row = this.asU32(a, op);
        const problem = rowProblem(t, row);
        if (problem) throw new IndependentTrap(this.pc, `weight slot ${rs2}: ${problem}`);
        this.setSlot(rd, indSlotVec4(weightRow4(t, row, off)));
        return;
      }

      // 0xA — Scalar
      case INDEPENDENT_OPCODE.CONST_F: {
        this.setSlot(rd, indSlotF32(imm ?? 0));
        return;
      }

      case INDEPENDENT_OPCODE.CONST_U: {
        const val = imm ?? 0;
        if (!(Number.isInteger(val) && val >= 0 && val <= 0xffffffff)) {
          throw new IndependentTrap(this.pc, `CONST_U immediate must be a u32, got ${val}`);
        }
        this.setSlot(rd, indSlotU32(val));
        return;
      }

      case INDEPENDENT_OPCODE.F_ADD:
        this.setSlot(rd, indSlotF32(this.asF32(a, op) + this.asF32(b, op)));
        return;

      case INDEPENDENT_OPCODE.F_SUB:
        this.setSlot(rd, indSlotF32(this.asF32(a, op) - this.asF32(b, op)));
        return;

      case INDEPENDENT_OPCODE.F_MUL:
        this.setSlot(rd, indSlotF32(this.asF32(a, op) * this.asF32(b, op)));
        return;

      case INDEPENDENT_OPCODE.F_DIV:
        this.setSlot(rd, indSlotF32(this.asF32(a, op) / this.asF32(b, op)));
        return;

      case INDEPENDENT_OPCODE.F_MIN:
        this.setSlot(rd, indSlotF32(Math.min(this.asF32(a, op), this.asF32(b, op))));
        return;

      case INDEPENDENT_OPCODE.F_MAX:
        this.setSlot(rd, indSlotF32(Math.max(this.asF32(a, op), this.asF32(b, op))));
        return;

      case INDEPENDENT_OPCODE.F_LT:
        this.setSlot(rd, indSlotU32(this.asF32(a, op) < this.asF32(b, op) ? 1 : 0));
        return;

      case INDEPENDENT_OPCODE.LT_U:
        // Re-derived rather than delegated: the reference reaches this through `expect(a, 'u32', …)`, and
        // an independent operand read is the whole point of this file. Both operands are required to be
        // `u32` slots, which is what makes the comparison an ordering of *stored words* rather than of
        // two numbers that happen to be close.
        this.setSlot(rd, indSlotU32(this.asU32(a, op) < this.asU32(b, op) ? 1 : 0));
        return;

      case INDEPENDENT_OPCODE.LANE: {
        // The lane index comes from the constant pool, never a register, so the bounds check below is the
        // only thing standing between an arbitrary pool entry and a read out of range. It is checked
        // *before* the slot is read, so an out-of-range lane on an uninitialised register still names the
        // lane rather than the register.
        const k = imm ?? 0;
        if (!(Number.isInteger(k) && k >= 0 && k <= 3)) {
          throw new IndependentTrap(this.pc, `LANE index must be an integer in [0, 3], got ${k}`);
        }
        const slot = this.slots[rs1];
        if (slot === undefined) throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} reads uninitialised register`);
        if (slot.kind !== 'vec4') {
          throw new IndependentTrap(this.pc, `opcode 0x${op.toString(16)} requires a 'vec4' register, got '${slot.kind}'`);
        }
        const lane = slot.v[k] ?? 0;
        this.setSlot(rd, indSlotF32(lane));
        return;
      }

      case INDEPENDENT_OPCODE.SELECT:
        if (this.asU32(a, op) !== 0) {
          if (b === undefined) throw new IndependentTrap(this.pc, `SELECT reads uninitialised r${rs2}`);
          this.setSlot(rd, b);
        }
        return;

      case INDEPENDENT_OPCODE.F_FLOOR:
        this.setSlot(rd, indSlotF32(dfloor(this.asF32(a, op))));
        return;

      case INDEPENDENT_OPCODE.F_SQRT:
        this.setSlot(rd, indSlotF32(dsqrt(this.asF32(a, op))));
        return;

      case INDEPENDENT_OPCODE.F_EXP:
        this.setSlot(rd, indSlotF32(dexp(this.asF32(a, op))));
        return;

      case INDEPENDENT_OPCODE.RAND:
        this.setSlot(rd, indSlotF32(drand(this.asU32(a, op), this.asU32(b, op))));
        return;

      // 0xB — Duplex
      case INDEPENDENT_OPCODE.MIRROR:
        this.setSlot(rd, indSlotTera(mirrorT(this.asTera(a, op), this.transcendentals)));
        return;

      case INDEPENDENT_OPCODE.DIVERGE:
        this.setSlot(rd, indSlotF32(divergence(this.asTera(a, op), this.asTera(b, op))));
        return;

      case INDEPENDENT_OPCODE.VERDICT:
        this.setSlot(rd, indSlotU32(packTrit(verdict(this.scalar(rs1), imm ?? 0)).packed));
        return;

      default:
        throw new IndependentTrap(
          this.pc,
          `unsupported opcode 0x${op.toString(16).padStart(2, '0')}`,
        );
    }
  }

  /**
   * Run program to completion or maxSteps limit.
   */
  run(program: IndependentProgram, maxSteps = 1_000_000): VmRunResult {
    this.pc = 0;
    this.halted = false;
    // The step limit is a budget for *this* run, so the counters it is measured against start at zero.
    // Resetting `pc` and `halted` but not these left a second `run()` on the same instance double-counting,
    // which is invisible until a program that fits comfortably in the budget runs second and does not.
    this.cycles = 0;
    this.cost = 0;

    while (!this.halted && this.pc < program.words.length) {
      if (this.cycles >= maxSteps) {
        throw new IndependentTrap(this.pc, `execution step limit exceeded (${maxSteps})`);
      }
      const insn = this.decode(program, this.pc);
      this.step(insn);
      this.pc++;
    }

    return {
      regs: new Uint32Array(this.regs),
      slots: this.slots.slice(),
      pc: this.pc,
      cycles: this.cycles,
      cost: this.cost,
      halted: this.halted,
    };
  }
}

export function runIndependentVm(
  program: IndependentProgram,
  initialRegs?: Record<number, number | IndependentSlot> | Uint32Array | readonly number[],
  maxSteps = 1_000_000,
  weights: readonly WeightTensor[] = [],
  policy: MergePolicy = DEFAULT_POLICY,
): VmRunResult {
  const vm = new IndependentVm(initialRegs, undefined, weights, policy);
  return vm.run(program, maxSteps);
}

// ── Lightweight Client Export ──────────────────────────────────────────

export interface LightClientReceipt {
  readonly programHash: string;
  readonly stateHash: string;
  readonly cycles: number;
  readonly cost: number;
  readonly halted: boolean;
}

export class IndependentLightClient {
  readonly vm: IndependentVm;

  constructor(options?: {
    readonly initialRegs?: Record<number, number | IndependentSlot> | Uint32Array | readonly number[];
    readonly weights?: readonly WeightTensor[];
    readonly policy?: MergePolicy;
    readonly transcendentals?: Transcendentals;
  }) {
    this.vm = new IndependentVm(
      options?.initialRegs,
      options?.transcendentals ?? REFERENCE_TRANSCENDENTALS,
      options?.weights ?? [],
      options?.policy ?? DEFAULT_POLICY,
    );
  }

  execute(program: IndependentProgram, maxSteps = 1_000_000): VmRunResult {
    return this.vm.run(program, maxSteps);
  }

  computeReceipt(program: IndependentProgram, maxSteps = 1_000_000): LightClientReceipt {
    const res = this.execute(program, maxSteps);

    // Compute deterministic FNV-1a 32-bit state hash across all register slots
    let h = 0x811c9dc5;
    for (let i = 0; i < 256; i++) {
      const s = this.vm.slots[i];
      if (s) {
        h = (h ^ (i & 0xff)) >>> 0;
        h = Math.imul(h, 0x01000193) >>> 0;
        if (s.kind === 'u32') {
          h = (h ^ s.v) >>> 0;
          h = Math.imul(h, 0x01000193) >>> 0;
        } else if (s.kind === 'f32') {
          const view = new Float64Array([s.v]);
          const u32View = new Uint32Array(view.buffer);
          h = (h ^ (u32View[0] ?? 0) ^ (u32View[1] ?? 0)) >>> 0;
          h = Math.imul(h, 0x01000193) >>> 0;
        }
      }
    }

    const stateHash = `0x${h.toString(16).padStart(8, '0')}`;

    // An actual hash of the encoded words, not the instruction *count*.
    //
    // It was `'0x' + program.words.length.toString(16)` under the name `programHash`, which meant two
    // different programs of the same length produced the same "hash" — the one property a hash exists to
    // prevent, and the sort of thing that survives because nothing asserted it was ever compared. FNV-1a
    // over the raw `u32` words, same primitive as `stateHash`, so the receipt has no second hash to import.
    //
    // This changes the receipt identity for every program. That is the correct outcome — the old value was
    // not a hash of the program — and it is called out here because a receipt identity is exactly the kind
    // of thing that should not change quietly.
    let ph = 0x811c9dc5;
    for (const w of program.words) {
      ph = (ph ^ (w & 0xff)) >>> 0;
      ph = Math.imul(ph, 0x01000193) >>> 0;
      ph = (ph ^ ((w >>> 8) & 0xff)) >>> 0;
      ph = Math.imul(ph, 0x01000193) >>> 0;
      ph = (ph ^ ((w >>> 16) & 0xff)) >>> 0;
      ph = Math.imul(ph, 0x01000193) >>> 0;
      ph = (ph ^ ((w >>> 24) & 0xff)) >>> 0;
      ph = Math.imul(ph, 0x01000193) >>> 0;
    }
    const programHash = `0x${ph.toString(16).padStart(8, '0')}`;

    return {
      programHash,
      stateHash,
      cycles: res.cycles,
      cost: res.cost,
      halted: res.halted,
    };
  }

  verify(receipt: LightClientReceipt, expectedStateHash: string): boolean {
    return receipt.stateHash === expectedStateHash;
  }
}

export function verifyIndependentReceipt(
  program: IndependentProgram,
  expectedResult: { readonly cost: number; readonly halted: boolean },
  initialRegs?: Record<number, number | IndependentSlot>,
  weights: readonly WeightTensor[] = [],
): boolean {
  const vm = new IndependentVm(initialRegs, undefined, weights);
  const res = vm.run(program);
  return res.cost === expectedResult.cost && res.halted === expectedResult.halted;
}
