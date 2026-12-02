// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — instruction encoding.
 *
 * ## Encoding
 *
 * One instruction is one `u32`:
 *
 * ```
 *  31    24 23    16 15     8 7      0
 * ┌────────┬────────┬─────────┬────────┐
 * │ opcode │   rd   │   rs1   │   rs2   │
 * │ 8 bits │ 8 bits │ 8 bits  │ 8 bits  │
 * └────────┴────────┴─────────┴────────┘
 * ```
 *
 * Four register fields and nothing else, because **this ISA has no addressing
 * modes**. That is not minimalism for its own sake — it is the encoding-level
 * statement of the architecture's core rule. If operands were
 * `[base + index·scale]` there would be a place in the instruction word where an
 * arbitrary integer could reach a load, and with it an obvious route for a
 * semantic quantity to become an address. Register-to-register only means the
 * fabric is reached exclusively through {@link PAGE_ALLOC}, whose input type is
 * three integers.
 *
 * `W_ROW4` (ADR-021) is the one instruction whose register operand picks *which*
 * data is read, and it is not an addressing mode. It reads one bound, frozen
 * tensor (named by slot, not by address), at one row, from one `u32` register, at a
 * static column block. There is no base, no scale and no offset arithmetic, and
 * the row is bounds-checked against the tensor's shape before anything is read.
 * Yare gives that register the type `token`, which only the host or a literal can
 * fill, so meaning cannot reach it.
 *
 * Constants live in a side pool indexed by a 24-bit field, not inline. An
 * inline `f32` immediate would silently truncate `κ` and a gate time-step to
 * 24 bits of mantissa; a pool index costs one extra load and keeps every
 * constant at full `f64` precision. A real backend places this pool in
 * read-only storage and the cost disappears.
 *
 * ## Opcode map
 *
 * The high nibble is a **class**, so a decoder can reject an unknown opcode
 * without a table walk and a backend can select a pipeline per class:
 *
 * | class | meaning                        | notes |
 * |-------|--------------------------------|-------|
 * | `0x0` | control                        | |
 * | `0x1` | geometry — **θ-native**        | no port calls |
 * | `0x2` | conservation — **log-native**  | active-set projection |
 * | `0x3` | readout — **v-native, O(d)**   | per-axis, factorised |
 * | `0x4` | address / tag                  | discrete cells |
 * | `0x5` | signed trit                    | WP-36 |
 * | `0x6` | fabric                         | integer coords in |
 * | `0x7` | register maintenance           | `STORE_KAPPA`, `WELL_FORMED`; {@link opcodeClass} reports them as `readout` — they read or annotate a register and touch no memory |
 * | `0x8` | temporal                       | `PHASE_ADD`, `PHASE_AT`, `OSC`, `SECTOR` — integer phase, exact wraparound; see `temporal.ts` |
 * | `0x9` | weights                        | `W_AT`, `W_DOT4`, `W_MAT4` — read-outs from frozen, content-addressed tensors at static offsets (ADR-015); `W_ROW4` — the one typed gather: four columns of a row picked by a host-supplied `u32` (Yare `token`), bounds-checked (ADR-021); see `weights.ts` |
 * | `0xA` | scalar                         | `CONST_F`, `CONST_U`, `F_ADD`…`F_MAX`, `F_LT`, `SELECT` (two-address: keeps `rd` when the condition is 0), `LT_U`, `LANE` |
 * | `0xB` | duplex                         | `MIRROR`, `DIVERGE`, `VERDICT` — two strands of one experience (WP-37); see `duplex.ts` |
 * | `0xC`–`0xF` | unassigned               | |
 *
 * The class *is* the coordinate system, which makes the discipline visible in
 * the opcode's top nibble rather than only in a doc comment.
 */

import type { Chirality, MejiIndex, OduIndex, TeraReg } from './register';

/** Opcodes. The class is the top nibble; see the table above. */
export const OPCODE = {
  // 0x0 — control
  NOP: 0x00,
  HALT: 0x01,
  MOVE: 0x02,

  // 0x1 — geometry, θ-native. No transcendental port calls.
  FR_DIST: 0x10,
  GEODESIC: 0x11,
  AXIS_FR: 0x12,

  // 0x2 — conservation, log-native.
  NU: 0x20,
  KAPPA_PROJ: 0x21,
  MAKE_REG: 0x22,

  // 0x3 — readout, v-native and O(d).
  RI: 0x30,
  COHERENCE: 0x31,
  ENTROPY: 0x32,
  MEJI_DIST: 0x33,
  RECOVER: 0x34,
  VETO: 0x35,
  ARGMIN_AXIS: 0x36,

  // 0x4 — address and tag. Discrete cells, never offsets.
  MEJI_IDX: 0x40,
  ODU_IDX: 0x41,
  CHIRALITY: 0x42,
  CHIRAL_MARGIN: 0x43,
  SIGNED_CHIRALITY: 0x44,
  ADDRESS: 0x45,
  STATE64: 0x46,
  STATE_DIST: 0x47,

  // 0x5 — signed trit (WP-36).
  TRIT_PACK: 0x50,
  TRIT_UNPACK: 0x51,
  TRIT_SUPPORT: 0x52,
  TRIT_INVERT: 0x53,
  TRIT_MERGE: 0x54,

  // 0x6 — fabric. Integer coordinates in; an address out.
  PAGE_ALLOC: 0x60,
  PARENT_PAGE: 0x61,
  REG_V: 0x62,

  // 0x7 — register maintenance. Classed `readout` (see CLASS_OF): no memory is touched.
  STORE_KAPPA: 0x70,
  WELL_FORMED: 0x71,

  // 0xB — duplex (WP-37, WP-23 §10). Two strands compared; neither overwritten. See duplex.ts.
  MIRROR: 0xb0,
  DIVERGE: 0xb1,
  VERDICT: 0xb2,

  // 0x8 — temporal. A phase is a u32 fraction of a turn; see temporal.ts.
  PHASE_ADD: 0x80,
  PHASE_AT: 0x81,
  OSC: 0x82,
  SECTOR: 0x83,

  // 0x9 — weights. rs2 is a binding slot, the pool holds a static element offset; see weights.ts.
  W_AT: 0x90,
  W_DOT4: 0x91,
  W_MAT4: 0x92,
  // The one typed gather (ADR-021): rs1 is a u32 row (a Yare `token`), the pool a static column in row 0.
  W_ROW4: 0x93,

  // 0xA — scalar. f32 arithmetic, constants into registers, and a branchless select.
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
  // The deterministic math a learned head needs (see deterministic.ts): floor and sqrt are exact by
  // IEEE 754, exp is tabled on its reduced argument, and rand is a pure u32 hash with no state.
  F_FLOOR: 0xaa,
  F_SQRT: 0xab,
  F_EXP: 0xac,
  RAND: 0xad,

  // ── The two integers opcodes, 0xae and 0xaf ──
  //
  // Both were added because the corpus tried to write real modules and could not. Neither is speculative:
  // see `packages/yare/corpus/friction.ts`, entries `cells-have-no-arithmetic` and `vec4-has-no-lane-index`,
  // which are re-run by `test/corpus.test.ts` so this comment cannot outlive the reason for it.
  //
  // `LT_U` is an **ordering**, never an equality, and that is deliberate. The u32 register file holds more
  // than one convention: `MEJI_IDX`, `ODU_IDX`, `ADDRESS` and `STATE_DIST` store their value directly,
  // while `CHIRALITY` stores `sign + 1` so that 0 can mean "uninitialised" and −1 survives a file of
  // unsigned words. Ordering is invariant under a uniform bias, so `LT_U` is safe on *both* conventions and
  // needs to know which it is looking at — which is exactly why equality is not offered. There is no
  // `EQ_U` because `EQ_U(chirality(a), 0)` would answer "uninitialised" for a register holding a perfectly
  // good −1, and a comparison that silently misreads a biased word is worse than one that does not exist.
  // A caller that needs equality compares both ways with `LT_U`, which is monotone under the bias.
  LT_U: 0xae,
  // One lane of a vector, by **immediate** index. The index is a constant in the pool, never a register, so
  // this is not an addressing mode and cannot become one — the same rule `W_ROW4` follows for a row. A
  // `vec4` is not an array and there is no subscript in the ISA; without this, comparing two vectors
  // lane-for-lane is inexpressible and every caller has to project the whole vector to do one comparison.
  LANE: 0xaf,
} as const;

export type Opcode = (typeof OPCODE)[keyof typeof OPCODE];

/** Decoded opcode class — the coordinate system an instruction lives in. */
export type OpcodeClass = 'control' | 'geometry' | 'conservation' | 'readout' | 'address' | 'trit' | 'fabric' | 'duplex' | 'temporal' | 'weights' | 'scalar' | 'reserved';

/** The opcode → class map, derived once so the two cannot drift apart. */
const CLASS_OF: ReadonlyMap<number, OpcodeClass> = new Map<number, OpcodeClass>([
  [0x00, 'control'],
  [0x01, 'control'],
  [0x02, 'control'],
  [0x10, 'geometry'],
  [0x11, 'geometry'],
  [0x12, 'geometry'],
  [0x20, 'conservation'],
  [0x21, 'conservation'],
  [0x22, 'conservation'],
  [0x30, 'readout'],
  [0x31, 'readout'],
  [0x32, 'readout'],
  [0x33, 'readout'],
  [0x34, 'readout'],
  [0x35, 'readout'],
  [0x36, 'readout'],
  [0x40, 'address'],
  [0x41, 'address'],
  [0x42, 'address'],
  [0x43, 'address'],
  [0x44, 'address'],
  [0x45, 'address'],
  [0x46, 'address'],
  [0x47, 'address'],
  [0x50, 'trit'],
  [0x51, 'trit'],
  [0x52, 'trit'],
  [0x53, 'trit'],
  [0x54, 'trit'],
  [0x60, 'fabric'],
  [0x61, 'fabric'],
  [0x62, 'fabric'],
  [0x70, 'readout'],
  [0x71, 'readout'],
  [0xb0, 'duplex'],
  [0xb1, 'duplex'],
  [0xb2, 'duplex'],
  [0x80, 'temporal'],
  [0x81, 'temporal'],
  [0x82, 'temporal'],
  [0x83, 'temporal'],
  [0x90, 'weights'],
  [0x91, 'weights'],
  [0x92, 'weights'],
  [0x93, 'weights'],
  [0xa0, 'scalar'],
  [0xa1, 'scalar'],
  [0xa2, 'scalar'],
  [0xa3, 'scalar'],
  [0xa4, 'scalar'],
  [0xa5, 'scalar'],
  [0xa6, 'scalar'],
  [0xa7, 'scalar'],
  [0xa8, 'scalar'],
  [0xa9, 'scalar'],
  [0xaa, 'scalar'],
  [0xab, 'scalar'],
  [0xac, 'scalar'],
  [0xad, 'scalar'],
  [0xae, 'scalar'],
  [0xaf, 'scalar'],
]);

/** The class an opcode belongs to. `reserved` for anything unassigned. */
export function opcodeClass(op: number): OpcodeClass {
  return CLASS_OF.get(op) ?? 'reserved';
}

/**
 * Every class a real instruction can be in, derived from the map so the two cannot drift.
 *
 * Exported for the conformance report, which counts coverage per class and has to be able to name a class
 * it found *zero* vectors for — the whole point being that an unexercised class is invisible otherwise.
 */
export const OPCODE_CLASSES: readonly OpcodeClass[] = [...new Set(CLASS_OF.values())];

/** Every assigned opcode, so a coverage test can assert none is unreachable. */
export const ASSIGNED_OPCODES: readonly number[] = Object.values(OPCODE);

/**
 * Opcode value → its name, derived from the table above so the two cannot drift.
 *
 * For the disassembler (guide L12) and for any message that wants to name an instruction: an
 * explanation that says `0xa4` is only readable by somebody who already knows the ISA.
 */
export const OPCODE_NAMES: ReadonlyMap<number, string> = new Map(
  Object.entries(OPCODE).map(([name, op]) => [op as number, name]),
);

/** The name of an opcode, or `0x…` when it is one this build does not know. */
export const opcodeName = (op: number): string => OPCODE_NAMES.get(op) ?? `0x${op.toString(16)}`;

/** Register file size. 256 is the addressing width of the encoding, so this is the cap. */
export const REGISTER_COUNT = 256;

/** Index into the `f64` constant pool. `undefined` for register-only instructions. */
export type ImmIndex = number | undefined;

/** A decoded instruction. */
export interface Insn {
  readonly op: number;
  readonly rd: number;
  readonly rs1: number;
  readonly rs2: number;
  readonly imm?: ImmIndex;
}

/** Build an instruction. `imm` is a constant-pool index, not a value. */
export const insn = (op: number, rd = 0, rs1 = 0, rs2 = 0, imm?: ImmIndex): Insn => ({ op, rd, rs1, rs2, imm });

/**
 * Pack an instruction into its `u32` word.
 *
 * The pool index does **not** fit in the word alongside three registers — 8 × 4
 * is 32 bits exactly — so the encoding carries the pool index in a parallel
 * word. {@link encodeProgram} is the honest place to see that, and it is why the
 * encoding is described as *one instruction word plus an optional pool index*
 * rather than pretending to be a single flat `u32` stream.
 */
export function encodeWord(i: Insn): number {
  return (
    (((i.op & 0xff) << 24) | ((i.rd & 0xff) << 16) | ((i.rs1 & 0xff) << 8) | (i.rs2 & 0xff)) >>> 0
  );
}

/** Unpack an instruction word. The pool index is supplied separately. */
export function decodeWord(word: number, imm?: ImmIndex): Insn {
  return { op: (word >>> 24) & 0xff, rd: (word >>> 16) & 0xff, rs1: (word >>> 8) & 0xff, rs2: word & 0xff, imm };
}

/** Sentinel in {@link Program.pool} for an instruction with no immediate. */
export const NO_IMMEDIATE = 0xffffffff;

/** A program: instruction words, their constant-pool indices, and the pool. */
export interface Program {
  /** One `u32` per instruction, in execution order. */
  readonly words: Uint32Array;
  /**
   * Constant-pool index per instruction word, or {@link NO_IMMEDIATE}.
   *
   * A parallel array rather than packed into the word, because the three
   * register fields and the opcode already consume all 32 bits. The
   * alternatives were both worse: a second instruction word doubles the fetch
   * width, and reclaiming a register field would drop the ISA to two operands,
   * which is what forces a stack machine. A backend streams this array
   * alongside the instruction stream and pays one extra load per immediate.
   */
  readonly pool: Uint32Array;
  /** Deduplicated `f64` constants, indexed by {@link Program.pool}. */
  readonly constants: Float64Array;
}

/**
 * Assemble a program.
 *
 * `imm` on an input instruction is a constant **value**; on the way out it is a
 * pool **index**. Values are deduplicated by exact bit pattern, so two
 * immediates that compare equal but differ in a low mantissa bit stay distinct —
 * the pool is keyed on bits, not on `===`, because a gate threshold that differs
 * by one ulp is a different gate.
 */
export function encodeProgram(insns: readonly Insn[]): Program {
  const words = new Uint32Array(insns.length);
  const pool = new Uint32Array(insns.length);
  const constants: number[] = [];
  const index = new Map<string, number>();
  for (let i = 0; i < insns.length; i++) {
    const raw = insns[i]!;
    words[i] = encodeWord(raw);
    if (raw.imm === undefined) {
      pool[i] = NO_IMMEDIATE;
      continue;
    }
    const key = raw.imm === 0 ? '0' : raw.imm.toString(16);
    let at = index.get(key);
    if (at === undefined) {
      at = constants.length;
      constants.push(raw.imm);
      index.set(key, at);
    }
    pool[i] = at;
  }
  return { words, pool, constants: Float64Array.from(constants) };
}

/** Disassemble one instruction back to its {@link Insn} form. */
export function decodeAt(program: Program, pc: number): Insn {
  const slot = program.pool[pc];
  const imm = slot === undefined || slot === NO_IMMEDIATE ? undefined : program.constants[slot];
  return decodeWord(program.words[pc] ?? 0, imm);
}

// ── The versioned ISA: feature bits and one cost table (guide F4) ─────────────

/**
 * The instruction classes a function may need, as bits.
 *
 * The point is a refusal that names the missing thing. An older VM that meets an opcode it does not
 * know today fails somewhere in a dispatch table with an unknown opcode number, which tells the
 * person holding it nothing. With these bits in a bytecode header, the same VM says *"needs feature
 * `math`"*, and the program can be recompiled for it or the VM upgraded — a decision instead of a
 * mystery.
 */
export const FEATURE = {
  core: 1,
  trit: 2,
  fabric: 4,
  temporal: 8,
  weights: 16,
  scalar: 32,
  duplex: 64,
  math: 128,
} as const;

export type FeatureName = keyof typeof FEATURE;

/** Every feature name, in bit order, so a message lists them the same way every time. */
export const FEATURE_NAMES: readonly FeatureName[] = Object.keys(FEATURE) as FeatureName[];

/** What a class implies. `reserved` implies nothing: an unassigned opcode has no class to name. */
const CLASS_FEATURE: Readonly<Record<OpcodeClass, number>> = {
  control: FEATURE.core,
  geometry: FEATURE.core,
  conservation: FEATURE.core,
  readout: FEATURE.core,
  address: FEATURE.core,
  trit: FEATURE.trit,
  fabric: FEATURE.fabric,
  duplex: FEATURE.duplex,
  temporal: FEATURE.temporal,
  weights: FEATURE.weights,
  scalar: FEATURE.scalar,
  reserved: 0,
};

/**
 * Opcodes that need more than their class implies.
 *
 * The four deterministic math opcodes are in the `scalar` class, so a class alone cannot separate
 * `F_ADD` from `F_EXP`: a machine may well have f32 arithmetic and lack a tabled exponential. Without
 * this map, `math` would be a bit that nothing ever sets, and the refusal would never fire.
 */
const OPCODE_FEATURE: ReadonlyMap<number, number> = new Map<number, number>([
  [OPCODE.F_FLOOR, FEATURE.scalar | FEATURE.math],
  [OPCODE.F_SQRT, FEATURE.scalar | FEATURE.math],
  [OPCODE.F_EXP, FEATURE.scalar | FEATURE.math],
  [OPCODE.RAND, FEATURE.scalar | FEATURE.math],
]);

/** The feature bit(s) one opcode requires. */
export function opcodeFeature(op: number): number {
  return OPCODE_FEATURE.get(op) ?? CLASS_FEATURE[opcodeClass(op)];
}

/** Every feature a program needs, OR-ed over its instructions. */
export function requiredFeatures(program: Program): number {
  let bits = 0;
  for (const word of program.words) bits |= opcodeFeature((word >>> 24) & 0xff);
  return bits;
}

/** The names of the bits set in `bits`, in bit order. */
export function featureNames(bits: number): FeatureName[] {
  return FEATURE_NAMES.filter((n) => (bits & FEATURE[n]) !== 0);
}

/** What a program needs that `supported` does not have. Empty means it can run here. */
export function missingFeatures(program: Program, supported: number): FeatureName[] {
  return featureNames(requiredFeatures(program) & ~supported);
}

/**
 * The refusal, or `null` when the program can run. The message names the features, because that is the
 * whole reason the bits exist.
 */
export function refuseMissingFeatures(program: Program, supported: number): string | null {
  const missing = missingFeatures(program, supported);
  if (missing.length === 0) return null;
  const one = missing.length === 1;
  return `this program needs feature${one ? '' : 's'} ${missing.map((f) => `\`${f}\``).join(', ')}, which this machine does not provide.`;
}

/**
 * The one cost table.
 *
 * Everything that budgets work — the kernel's allowance buckets, the sandbox's compute, the admission
 * cap — reads this, or the three drift and a program costs one thing in the checker and another in the
 * scheduler. Reading a frozen tensor is the expensive thing here and it is priced per element, because
 * that is what it costs: `W_MAT4` reads sixteen, `W_ROW4` and `W_DOT4` read four, and everything else
 * is one instruction.
 */
export const OP_COST: Readonly<Record<number, number>> = {
  [OPCODE.W_AT]: 1,
  [OPCODE.W_DOT4]: 4,
  [OPCODE.W_MAT4]: 16,
  [OPCODE.W_ROW4]: 4,
};

/** The cost of one opcode. Unpriced opcodes cost one instruction. */
export function opcodeCost(op: number): number {
  return OP_COST[op] ?? 1;
}

/** The cost of a whole program: the sum over its instructions. */
export function programCost(program: Program): number {
  let total = 0;
  for (const word of program.words) total += opcodeCost((word >>> 24) & 0xff);
  return total;
}

// ── Register slot types ─────────────────────────────────────────────────────

/**
 * What a register slot can hold.
 *
 * A real backend has a **statically typed** register file and this union is
 * only the reference implementation's stand-in for it. The distinction is worth
 * stating because the ISA's type discipline is otherwise easy to miss: a
 * hardware register file knows that `rd` of a `FR_DIST` is an `f32` and that of
 * a `MEJI_IDX` is a `u8`, statically, so a program that writes a `u8` into a
 * geometry register is rejected at assembly rather than at run time. The tagged
 * union reproduces that check in one pass, which is what makes the reference
 * implementation a *validating* model of the machine rather than a loose
 * interpreter that happens to work.
 */
export type Slot =
  /** A TERA register: four angle lanes plus a cached conservation constant. */
  | { readonly kind: 'tera'; readonly reg: TeraReg }
  /** A four-lane `f64` vector: a probability vector, or a constant pool value. */
  | { readonly kind: 'vec4'; readonly v: Float64Array }
  /** A scalar `f64`. Distances, entropies, gate scalars, cosines. */
  | { readonly kind: 'f32'; readonly v: number }
  /** An unsigned 32-bit integer. Indices, addresses, packed trit words. */
  | { readonly kind: 'u32'; readonly v: number }
  /** A 16-cell Meji distribution. */
  | { readonly kind: 'dist16'; readonly v: Float64Array };

/**
 * The slot variant tagged `K`.
 *
 * The `readonly` on `kind` matches the discriminant exactly. A filter written
 * `{ kind: K }` without it does not reliably reduce the union, and the failure
 * mode is a silent loss of narrowing — the caller gets `Slot` back and has to
 * cast, which is precisely the check this function exists to make.
 */
export type SlotOf<K extends Slot['kind']> = Extract<Slot, { readonly kind: K }>;

/**
 * A raised trap: the ISA refused.
 *
 * Every fault the ISA defines is a `Trap`, and that uniformity is load-bearing rather than cosmetic. A
 * conformance vector records the fault it expects and a backend is asked to reproduce it, so a fault
 * channel that mixed in JavaScript's own error classes would make a specification depend on the host
 * language. `expect` raising `TypeError` for a slot-kind mismatch — with everything else a `Trap` — was
 * exactly that: 336 committed vectors encoded `TypeError`, so they asserted both the ISA's behaviour and
 * a TypeScript implementation detail, and would have silently changed meaning the day someone made the
 * fault a `Trap` for the right reason.
 *
 * `pc` is optional because a slot can be checked before any instruction runs — `expect` has no program
 * counter to name. The Machine always supplies one.
 */
export class Trap extends Error {
  constructor(
    message: string,
    readonly pc?: number,
  ) {
    super(pc === undefined ? `vortex-vm: trap — ${message}` : `vortex-vm: trap at pc=${pc} — ${message}`);
    this.name = 'Trap';
  }
}

/** Narrow a slot, with a message that names the operation rather than saying "type error". */
export function expect<K extends Slot['kind']>(slot: Slot, kind: K, op: number): SlotOf<K> {
  if (slot.kind !== kind) {
    throw new Trap(`opcode 0x${op.toString(16)} requires a '${kind}' register, got '${slot.kind}'.`);
  }
  return slot as SlotOf<K>;
}

/**
 * Slot constructors.
 *
 * Each returns its **narrow** variant, not `Slot`. That is what a statically
 * typed register file gives you for free — a slot written by `slotU32` is known
 * to be a `u32` without a cast — and widening the return types to `Slot` would
 * throw that away at every construction site, leaving the type discipline to be
 * re-established by assertion downstream.
 */
export const slotTera = (reg: TeraReg): SlotOf<'tera'> => ({ kind: 'tera', reg });
export const slotVec4 = (v: ArrayLike<number>): SlotOf<'vec4'> => ({ kind: 'vec4', v: Float64Array.from(v) });
export const slotF32 = (v: number): SlotOf<'f32'> => ({ kind: 'f32', v });
export const slotU32 = (v: number): SlotOf<'u32'> => ({ kind: 'u32', v: v >>> 0 });
export const slotDist16 = (v: ArrayLike<number>): SlotOf<'dist16'> => ({ kind: 'dist16', v: Float64Array.from(v) });

/** Re-export the semantic cell types so an ISA consumer needs one import. */
export type { Chirality, MejiIndex, OduIndex };
