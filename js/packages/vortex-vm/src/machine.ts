// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — the reference machine.
 *
 * A validating interpreter over {@link OPCODE}. It is not fast and does not try
 * to be; its job is to be the thing a kernel, a WGSL shader or a WASM-SIMD
 * routine is proved against, and to make the ISA's type discipline *executable*
 * so a malformed program fails here rather than as a wrong pixel.
 *
 * ## What the interpreter validates
 *
 * The register file is statically typed on real hardware. Here it is a tagged
 * union and {@link expect} does the check per instruction, which means the
 * reference implementation is a *validating model* of the machine rather than a
 * loose interpreter that happens to produce the right answer for well-formed
 * programs and something arbitrary for everything else. A program that writes a
 * `u8` into a geometry register is rejected at the same point a static assembler
 * would reject it.
 *
 * ## The coordinate classes are visible in the opcode's top nibble
 *
 * {@link opcodeClass} returns `geometry` / `conservation` / `readout` /
 * `address` / `trit` / `fabric`, and each class lives in exactly one coordinate
 * system. That is not documentation — it is the reason the ALU file splits the
 * way it does, and a backend selects a pipeline per class from the same nibble
 * with no lookup table.
 *
 * ## Determinism
 *
 * Every operation here is pure and total: no clocks, no `Math.random`, no
 * `Date`, no allocation-order dependence, no `Math.sin`/`cos`/`asin`. The only
 * source of non-determinism permitted is the transcendental port, and the
 * reference port is tabled precisely so that in practice there is none. Two runs
 * of the same program on the same register file produce identical bytes, which
 * is the property a world hash and a save file depend on.
 */

import {
  MEJI_CELLS,
  type Tera,
  type TeraReg,
  type Theta,
  type Transcendentals,
} from './register';
import {
  REFERENCE_TRANSCENDENTALS,
  argminAxis,
  regFromTheta,
  chiralAddress,
  chiralMargin,
  chirality,
  coherence,
  entropy,
  frDist,
  geodesic,
  kappaProj,
  isWellFormed,
  makeReg,
  mejiDist,
  mejiIndex,
  nu,
  oduIndex,
  perAxisFr,
  recoverTera,
  resonantIntegrity,
  signedChirality,
  state64,
  stateDistance,
  vetoed,
} from './alu';
import {
  DEFAULT_POLICY,
  invert as tritInvert,
  merge as tritMerge,
  packTrit,
  support as tritSupport,
  unpackTrit,
  type MergePolicy,
  type Polarity,
  type SignedState,
} from './trit';
import { OPCODE, REGISTER_COUNT, Trap, expect, opcodeClass, slotDist16, slotF32, slotTera, slotU32, slotVec4, type Insn, type Program, type Slot, decodeAt } from './isa';
import { MORTON_GRID, MORTON_OFFSET, MORTON_BITS, morton3, parentPage, pageIndex } from './fabric';
import { divergence, mirrorT, verdict } from './duplex';
import { oscillate, phaseAdd, phaseAt, sector } from './temporal';
import { dexp, dfloor, drand, dsqrt } from './deterministic';
import { accessProblem, rowProblem, weightAt, weightDot4, weightMat4, weightRow4, type WeightAccess, type WeightTensor } from './weights';

export { Trap };

export interface MachineOptions {
  readonly transcendentals?: Transcendentals;
  readonly mergePolicy?: MergePolicy;
  /**
   * Frozen tensors for class `0x9`, indexed by binding slot (`rs2`). Bound for the
   * whole run and never written: see weights.ts for the conditions this class meets.
   */
  readonly weights?: readonly WeightTensor[];
}

/** Execution trace entry, for the determinism and coverage tests. */
export interface TraceEntry {
  readonly pc: number;
  readonly op: number;
  readonly klass: ReturnType<typeof opcodeClass>;
}

export class Machine {
  readonly regs: Slot[] = new Array<Slot>(REGISTER_COUNT).fill({ kind: 'f32', v: 0 });
  readonly transcendentals: Transcendentals;
  readonly policy: MergePolicy;
  readonly weights: readonly WeightTensor[];

  /** Program under execution, for immediate resolution. */
  private program: Program | null = null;
  private pc = 0;
  private halted = false;
  private trace: TraceEntry[] | null = null;
  private traceLimit = 0;

  constructor(options: MachineOptions = {}) {
    this.transcendentals = options.transcendentals ?? REFERENCE_TRANSCENDENTALS;
    this.policy = options.mergePolicy ?? DEFAULT_POLICY;
    this.weights = options.weights ?? [];
  }

  /**
   * Record an execution trace, for coverage and determinism tests.
   *
   * `limit` caps the buffer so a runaway program cannot exhaust memory. Tracing
   * is off by default and costs nothing when off, because the simulation's
   * determinism guarantee must not depend on whether anybody is watching.
   */
  traceExecution(limit = 4096): this {
    this.trace = [];
    this.traceLimit = limit;
    return this;
  }

  get traceLog(): readonly TraceEntry[] {
    return this.trace ?? [];
  }

  // ── Register access ─────────────────────────────────────────────────────

  /** Load a TERA register into `slot`, from probability coordinates. */
  loadTera(slot: number, v: Tera): void {
    this.regs[slot] = slotTera(makeReg(v, this.transcendentals));
  }

  /** Load a TERA register built directly in angle coordinates. */
  loadTheta(slot: number, theta: Theta, kappa: number): void {
    this.regs[slot] = slotTera(regFromTheta(theta, kappa, this.transcendentals));
  }

  loadF32(slot: number, v: number): void {
    this.regs[slot] = slotF32(v);
  }

  loadU32(slot: number, v: number): void {
    this.regs[slot] = slotU32(v);
  }

  loadVec4(slot: number, v: ArrayLike<number>): void {
    this.regs[slot] = slotVec4(v);
  }

  /** Read a slot as a scalar `f32`, accepting a `u32` read as its numeric value. */
  scalar(slot: number): number {
    const s = this.regs[slot];
    if (s === undefined) throw new Trap(`register r${slot} is uninitialised.`, this.pc);
    return s.kind === 'f32' || s.kind === 'u32' ? s.v : Number.NaN;
  }

  /**
   * Unpack a trit register to the `f64` projection.
   *
   * Every numeric trit read goes through here rather than through
   * {@link OP.TRIT_SUPPORT}'s packed path, so the `Q0.15` quantisation of
   * `activation` and `confidence` cannot leak into a computed scalar. The
   * packed word is a *storage* format; the arithmetic is always on the widened
   * projection. That is the one rule that keeps `2⁻¹⁵` off the numeric path.
   */
  decodeTrit(slot: number): SignedState {
    const s = this.regs[slot];
    if (s === undefined) throw new Trap(`register r${slot} is uninitialised.`, this.pc);
    if (s.kind !== 'u32') throw new Trap(`r${slot} must be a packed trit (u32), got '${s.kind}'.`, this.pc);
    return unpackTrit({ packed: s.v });
  }

  // ── Execution ───────────────────────────────────────────────────────────

  /** Run `program` from `startPc` until `HALT` or the end of the stream. */
  run(program: Program, startPc = 0): void {
    this.prepare(program, startPc);
    while (!this.halted) {
      if (this.pc >= program.words.length) return;
      const i = decodeAt(program, this.pc);
      this.step(i);
      this.pc++;
    }
  }

  /**
   * Load a program without running it, so a caller can single-step it with {@link step}.
   *
   * `run` does three things before its loop — set the program, the pc and `halted` — and a disassembler
   * or an explainer needs exactly those three and not the loop. Public for the same reason `step` is:
   * stepping by hand is how a program gets explained (guide L12), and reaching into private fields to do
   * it would be a bug waiting for a refactor. Passing the `pc` each time also keeps a trap's message
   * pointing at the instruction that raised it rather than at 0.
   */
  prepare(program: Program, startPc = 0): this {
    this.program = program;
    this.pc = startPc;
    this.halted = false;
    return this;
  }

  get haltedNow(): boolean {
    return this.halted;
  }

  /** Execute one instruction. Public so a test can single-step. */
  step(i: Insn): void {
    if (this.trace && this.trace.length < this.traceLimit) {
      this.trace.push({ pc: this.pc, op: i.op, klass: opcodeClass(i.op) });
    }
    const tr = this.transcendentals;
    const rd = i.rd;
    const a = this.slot(i.rs1);
    const b = this.slot(i.rs2);

    switch (i.op) {
      // ── control ─────────────────────────────────────────────────────────
      case OPCODE.NOP:
        return;
      case OPCODE.HALT:
        this.halted = true;
        return;
      case OPCODE.MOVE:
        if (a === undefined) throw new Trap(`MOVE reads uninitialised r${i.rs1}.`, this.pc);
        this.regs[rd] = a;
        return;

      // ── geometry, θ-native. No port calls: this is the point. ───────────
      case OPCODE.FR_DIST: {
        const x = expect(a, 'tera', i.op).reg;
        const y = expect(b, 'tera', i.op).reg;
        this.regs[rd] = slotF32(frDist(x, y));
        return;
      }
      case OPCODE.GEODESIC: {
        const x = expect(a, 'tera', i.op).reg;
        const y = expect(b, 'tera', i.op).reg;
        const t = this.imm(i);
        this.regs[rd] = slotTera(geodesic(x, y, t, tr));
        return;
      }
      case OPCODE.AXIS_FR: {
        const x = expect(a, 'tera', i.op).reg;
        const y = expect(b, 'tera', i.op).reg;
        this.regs[rd] = slotVec4(perAxisFr(x, y));
        return;
      }

      // ── conservation, log-native ────────────────────────────────────────
      case OPCODE.NU: {
        const v = this.asVec4(a, i);
        this.regs[rd] = slotF32(nu(v, this.imm(i), tr));
        return;
      }
      case OPCODE.KAPPA_PROJ: {
        const v = this.asVec4(a, i);
        this.regs[rd] = slotVec4(kappaProj(v, this.imm(i), tr));
        return;
      }
      case OPCODE.MAKE_REG: {
        const v = this.asVec4(a, i);
        this.regs[rd] = slotTera(makeReg(v, tr));
        return;
      }

      // ── readout, v-native and O(d) ──────────────────────────────────────
      case OPCODE.RI:
        this.regs[rd] = slotF32(resonantIntegrity(this.tera(a, i)));
        return;
      case OPCODE.COHERENCE:
        this.regs[rd] = slotF32(coherence(this.tera(a, i)));
        return;
      case OPCODE.ENTROPY:
        this.regs[rd] = slotF32(entropy(this.tera(a, i)));
        return;
      case OPCODE.MEJI_DIST:
        this.regs[rd] = slotDist16(mejiDist(this.tera(a, i)));
        return;
      case OPCODE.RECOVER:
        this.regs[rd] = slotVec4(recoverTera(expect(a, 'dist16', i.op).v));
        return;
      case OPCODE.VETO:
        this.regs[rd] = slotU32(vetoed(this.tera(a, i), this.imm(i) || 0.15) ? 1 : 0);
        return;
      case OPCODE.ARGMIN_AXIS:
        this.regs[rd] = slotU32(argminAxis(this.tera(a, i)));
        return;

      // ── address and tag ─────────────────────────────────────────────────
      case OPCODE.MEJI_IDX:
        this.regs[rd] = slotU32(mejiIndex(this.tera(a, i)));
        return;
      case OPCODE.ODU_IDX:
        this.regs[rd] = slotU32(oduIndex(this.tera(a, i)));
        return;
      case OPCODE.CHIRALITY: {
        const chi = chirality(this.tera(a, i));
        // Stored biased by +1 in a u32 so 0 can mean "uninitialised" and −1
        // survives a register file that only holds unsigned words.
        this.regs[rd] = slotU32(chi + 1);
        return;
      }
      case OPCODE.CHIRAL_MARGIN:
        this.regs[rd] = slotF32(chiralMargin(this.tera(a, i)));
        return;
      case OPCODE.SIGNED_CHIRALITY:
        this.regs[rd] = slotF32(signedChirality(this.tera(a, i)));
        return;
      case OPCODE.ADDRESS:
        this.regs[rd] = slotU32(chiralAddress(this.tera(a, i)));
        return;
      case OPCODE.STATE64: {
        const fibre = this.asVec4(b, i);
        this.regs[rd] = slotU32(state64(this.tera(a, i), fibre));
        return;
      }
      case OPCODE.STATE_DIST:
        this.regs[rd] = slotU32(stateDistance(this.scalar(i.rs1), this.scalar(i.rs2)));
        return;

      // ── signed trit ─────────────────────────────────────────────────────
      case OPCODE.TRIT_PACK:
        this.regs[rd] = { kind: 'u32', v: packTrit(this.vec4AsState(a, i)).packed };
        return;
      case OPCODE.TRIT_UNPACK: {
        const z = this.decodeTrit(i.rs1);
        this.regs[rd] = slotVec4([z.polarity, z.activation, z.confidence]);
        return;
      }
      case OPCODE.TRIT_SUPPORT:
        this.regs[rd] = slotF32(tritSupport(this.decodeTrit(i.rs1)));
        return;
      case OPCODE.TRIT_INVERT: {
        const z = tritInvert(this.decodeTrit(i.rs1));
        this.regs[rd] = { kind: 'u32', v: packTrit(z).packed };
        return;
      }
      case OPCODE.TRIT_MERGE: {
        const result = tritMerge(this.vec4AsState(a, i), this.vec4AsState(b, i), [], this.policy);
        this.regs[rd] = { kind: 'u32', v: packTrit(result.state).packed };
        return;
      }

      // ── fabric. Integer coordinates in, an address out. ─────────────────
      case OPCODE.PAGE_ALLOC: {
        // The coordinate arrives as three *integers* packed into rs1's three
        // lanes. There is no path from a TERA register to this instruction:
        // the operand type is `vec4` and the three lanes are floored to
        // integers before `pageIndex` sees them.
        const c = this.asVec4(a, i);
        const coord = { x: Math.floor(c[0]), y: Math.floor(c[1]), z: Math.floor(c[2]) };
        this.regs[rd] = slotU32(pageIndex(coord));
        return;
      }
      case OPCODE.PARENT_PAGE:
        this.regs[rd] = slotU32(parentPage(this.scalar(i.rs1)));
        return;
      case OPCODE.REG_V:
        this.regs[rd] = slotVec4(this.tera(a, i).theta.map((t) => tr.fromTheta(t)) as unknown as number[]);
        return;

      // ── register maintenance ────────────────────────────────────────────
      case OPCODE.STORE_KAPPA: {
        // Rewrites the conservation constant and nothing else. `theta` and `v`
        // are both preserved, so this is an assertion about the invariant rather
        // than a recomputation of it — which is the point: `kappa` is cached so
        // the invariant never depends on a conversion.
        const reg = expect(a, 'tera', i.op).reg;
        this.regs[rd] = slotTera({ theta: reg.theta, v: reg.v, kappa: this.imm(i) });
        return;
      }
      case OPCODE.WELL_FORMED:
        this.regs[rd] = slotU32(isWellFormed(this.tera(a, i)) ? 1 : 0);
        return;

      // ── duplex: two strands compared, neither overwritten (duplex.ts) ───
      case OPCODE.MIRROR:
        this.regs[rd] = slotTera(mirrorT(this.tera(a, i), tr));
        return;
      case OPCODE.DIVERGE:
        this.regs[rd] = slotF32(divergence(this.tera(a, i), this.tera(b, i)));
        return;
      case OPCODE.VERDICT:
        this.regs[rd] = { kind: 'u32', v: packTrit(verdict(this.scalar(i.rs1), this.imm(i))).packed };
        return;

      // ── temporal: a phase is a u32 fraction of a turn (temporal.ts) ─────
      case OPCODE.PHASE_ADD:
        this.regs[rd] = slotU32(phaseAdd(expect(a, 'u32', i.op).v, expect(b, 'u32', i.op).v));
        return;
      case OPCODE.PHASE_AT:
        this.regs[rd] = slotU32(phaseAt(expect(a, 'u32', i.op).v, expect(b, 'u32', i.op).v));
        return;
      case OPCODE.OSC:
        this.regs[rd] = slotF32(oscillate(expect(a, 'u32', i.op).v));
        return;
      case OPCODE.SECTOR: {
        const n = this.imm(i);
        if (!(Number.isInteger(n) && n >= 1 && n <= 65536)) throw new Trap(`SECTOR count must be an integer in [1, 65536], got ${n}.`, this.pc);
        this.regs[rd] = slotU32(sector(expect(a, 'u32', i.op).v, n));
        return;
      }

      // ── weights: read-outs from frozen tensors at static offsets ─────────
      case OPCODE.W_AT:
        this.regs[rd] = slotF32(weightAt(...this.weightOperand(i, 'at')));
        return;
      case OPCODE.W_DOT4: {
        const [t, off] = this.weightOperand(i, 'dot4');
        this.regs[rd] = slotF32(weightDot4(t, off, expect(a, 'vec4', i.op).v));
        return;
      }
      case OPCODE.W_MAT4: {
        const [t, off] = this.weightOperand(i, 'mat4');
        this.regs[rd] = slotVec4(weightMat4(t, off, expect(a, 'vec4', i.op).v));
        return;
      }
      case OPCODE.W_ROW4: {
        // The one runtime index (ADR-021): the row is a u32 register, checked against
        // the tensor's rows before any read. The column block is static, like dot4.
        const [t, off] = this.weightOperand(i, 'row4');
        const row = expect(a, 'u32', i.op).v;
        const problem = rowProblem(t, row);
        if (problem) throw new Trap(`weight slot ${i.rs2}: ${problem}`, this.pc);
        this.regs[rd] = slotVec4(weightRow4(t, row, off));
        return;
      }

      // ── scalar: f32 arithmetic, constants, branchless select ────────────
      case OPCODE.CONST_F:
        this.regs[rd] = slotF32(this.imm(i));
        return;
      case OPCODE.CONST_U: {
        const n = this.imm(i);
        if (!(Number.isInteger(n) && n >= 0 && n <= 0xffffffff)) throw new Trap(`CONST_U immediate must be a u32, got ${n}.`, this.pc);
        this.regs[rd] = slotU32(n);
        return;
      }
      case OPCODE.F_ADD:
        this.regs[rd] = slotF32(expect(a, 'f32', i.op).v + expect(b, 'f32', i.op).v);
        return;
      case OPCODE.F_SUB:
        this.regs[rd] = slotF32(expect(a, 'f32', i.op).v - expect(b, 'f32', i.op).v);
        return;
      case OPCODE.F_MUL:
        this.regs[rd] = slotF32(expect(a, 'f32', i.op).v * expect(b, 'f32', i.op).v);
        return;
      case OPCODE.F_DIV:
        this.regs[rd] = slotF32(expect(a, 'f32', i.op).v / expect(b, 'f32', i.op).v);
        return;
      case OPCODE.F_MIN:
        this.regs[rd] = slotF32(Math.min(expect(a, 'f32', i.op).v, expect(b, 'f32', i.op).v));
        return;
      case OPCODE.F_MAX:
        this.regs[rd] = slotF32(Math.max(expect(a, 'f32', i.op).v, expect(b, 'f32', i.op).v));
        return;
      case OPCODE.F_LT:
        this.regs[rd] = slotU32(expect(a, 'f32', i.op).v < expect(b, 'f32', i.op).v ? 1 : 0);
        return;
      case OPCODE.LT_U:
        // The unsigned ordering, and only the ordering. See the opcode's comment in isa.ts: the u32 file
        // mixes conventions (`CHIRALITY` is biased by +1, `STATE_DIST` is not), and an ordering is
        // invariant under that bias while an equality would not be. No `EQ_U` exists for that reason.
        this.regs[rd] = slotU32(expect(a, 'u32', i.op).v < expect(b, 'u32', i.op).v ? 1 : 0);
        return;
      case OPCODE.LANE: {
        // The lane index is an immediate, so it is a constant in the pool and never a register — this is
        // not an addressing mode and there is no path by which an arbitrary integer could name a lane.
        const k = this.imm(i);
        if (!(Number.isInteger(k) && k >= 0 && k <= 3)) throw new Trap(`LANE index must be an integer in [0, 3], got ${k}.`, this.pc);
        this.regs[rd] = slotF32(at4(expect(a, 'vec4', i.op).v, k));
        return;
      }
      case OPCODE.SELECT:
        // Two-address: rd keeps its value unless the condition is non-zero. A compiler
        // initialises rd with MOVE first, so a select is MOVE(else) then SELECT(then).
        if (expect(a, 'u32', i.op).v !== 0) this.regs[rd] = b;
        return;

      // ── scalar: the deterministic math a learned head needs (deterministic.ts) ─────
      case OPCODE.F_FLOOR:
        this.regs[rd] = slotF32(dfloor(expect(a, 'f32', i.op).v));
        return;
      case OPCODE.F_SQRT:
        this.regs[rd] = slotF32(dsqrt(expect(a, 'f32', i.op).v));
        return;
      case OPCODE.F_EXP:
        this.regs[rd] = slotF32(dexp(expect(a, 'f32', i.op).v));
        return;
      case OPCODE.RAND:
        // A pure hash of two u32s: no state, no clock, so the same inputs are the same bits.
        this.regs[rd] = slotF32(drand(expect(a, 'u32', i.op).v, expect(b, 'u32', i.op).v));
        return;

      default:
        throw new Trap(
          `unimplemented opcode 0x${i.op.toString(16).padStart(2, '0')} (class '${opcodeClass(i.op)}'). Every assigned opcode must be executable — test/isa.test.ts enforces it.`,
          this.pc,
        );
    }
  }

  // ── Operand helpers ─────────────────────────────────────────────────────

  /** The tensor in binding slot `rs2` and the static offset in the pool, bounds-checked for `access`. */
  private weightOperand(i: Insn, access: WeightAccess): [WeightTensor, number] {
    const t = this.weights[i.rs2];
    if (!t) throw new Trap(`weight slot ${i.rs2} is not bound (${this.weights.length} tensor(s) bound).`, this.pc);
    const off = this.imm(i);
    const problem = accessProblem(t, access, off);
    if (problem) throw new Trap(`weight slot ${i.rs2}: ${problem}`, this.pc);
    return [t, off];
  }

  private imm(i: Insn): number {
    if (this.program === null) throw new Trap('immediate used with no program loaded.', this.pc);
    return i.imm ?? 0;
  }

  /**
   * Read a register, trapping on an out-of-range index.
   *
   * Every operand read goes through here, so an uninitialised or unaddressable
   * register is a `Trap` naming the `pc` rather than a silent `undefined` that
   * becomes `NaN` three operations later.
   */
  private slot(n: number): Slot {
    const s = this.regs[n];
    if (s === undefined) throw new Trap(`register r${n} is out of range (file has ${REGISTER_COUNT}).`, this.pc);
    return s;
  }

  private tera(s: Slot, i: Insn): TeraReg {
    if (s.kind !== 'tera') throw new Trap(`opcode 0x${i.op.toString(16)} requires a TERA register, got '${s.kind}'.`, this.pc);
    return s.reg;
  }

  /**
   * A four-lane vector.
   *
   * A `vec4` slot reads as stored; a TERA register projects its `θ` lanes back
   * to `v`, which is the machine's one lossy direction (worst case 1.47e-7) and
   * is confined to instructions that genuinely need `v`.
   */
  private asVec4(s: Slot, i: Insn): Tera {
    if (s.kind === 'vec4') return [at4(s.v, 0), at4(s.v, 1), at4(s.v, 2), at4(s.v, 3)];
    if (s.kind === 'tera') return this.tera(s, i).theta.map((t) => this.transcendentals.fromTheta(t)) as unknown as Tera;
    throw new Trap(`opcode 0x${i.op.toString(16)} requires a vec4 or TERA register, got '${s.kind}'.`, this.pc);
  }

  /** A `vec4` slot read as a signed-trit state `[p, a, c]`. */
  private vec4AsState(s: Slot, i: Insn): SignedState {
    if (s.kind !== 'vec4') throw new Trap(`opcode 0x${i.op.toString(16)} requires a vec4 trit projection, got '${s.kind}'.`, this.pc);
    const p = at4(s.v, 0);
    return { polarity: (p === -1 || p === 1 ? p : 0) as Polarity, activation: at4(s.v, 1), confidence: at4(s.v, 2) };
  }
}

/** Read lane `i` of a four-lane buffer, defaulting an absent lane to 0. */
const at4 = (a: ArrayLike<number>, i: number): number => {
  const x = a[i];
  return x === undefined ? 0 : x;
};

/** Cells in a Meji distribution, re-exported so a program author needs one import. */
export const MEJI_DIST_WIDTH = MEJI_CELLS;

/** The lattice constants, re-exported for a program author. */
export const LATTICE = { bits: MORTON_BITS, grid: MORTON_GRID, offset: MORTON_OFFSET, morton3 } as const;
