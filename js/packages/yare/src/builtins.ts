// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The builtin table: one row per Vortex opcode Yare can emit.
 *
 * Each row carries three things that must agree, and they live in one place so
 * they cannot drift apart:
 *
 * 1. **The Yare signature** the checker enforces: lens-generic `tera<$L>`,
 *    coordinate-class types, and which arguments are compile-time immediates.
 * 2. **The instruction shape** the emitter produces: opcode, which argument goes
 *    to `rs1` / `rs2`, which constant goes to the pool.
 * 3. **The TypeScript form** the lowering emits: the same ALU call the reference
 *    `Machine` makes for that opcode, with the same operand conversions
 *    (`machine.ts`), so the lowered code and the bytecode compute bit-identical
 *    results. `test/parity.test.ts` proves it for every row.
 *
 * ## Types are coordinate classes
 *
 * A VM `vec4` slot holds several different things, and mixing them is the error
 * the VM's "three coordinate systems, never mixed" rule exists to prevent. So
 * Yare gives each its own type:
 *
 * | Yare type | VM slot | what it is |
 * |---|---|---|
 * | `tera<L>` | `tera` | a register (θ and v), read through lens `L` |
 * | `vec4` | `vec4` | probability coordinates `v ∈ [0,1]⁴` |
 * | `fr4` | `vec4` | per-axis Fisher–Rao distances (θ-class) — not a probability vector |
 * | `coord` | `vec4` | an integer lattice coordinate (fabric) |
 * | `dist16` | `dist16` | a Meji distribution |
 * | `f32` | `f32` | a scalar |
 * | `u32` | `u32` | an unsigned readout (flags, axis index, χ+1, distances) |
 * | `cell` | `u32` | a discrete semantic cell: Meji, Odu, chiral address, 64-state |
 * | `trit` | `u32` | a packed signed-ternary state (WP-36) |
 * | `page` | `u32` | a fabric page index (fabric) |
 * | `token` | `u32` | a host-chosen row of a weights tensor: the one runtime weight index (ADR-021) |
 *
 * ## The one rule, carried by types
 *
 * `coord` and `page` are the fabric types. No row produces one from a
 * non-fabric argument, and `as` only re-reads a register through another lens.
 * So there is no expression in phase 1 Yare by which a TERA value, a Meji cell
 * or a chirality reaches an address — receipt 3.1 of the Vortex architecture
 * cannot be written. `test/checker.test.ts` asserts the property over this table.
 * A dataflow taint pass becomes necessary only when arithmetic arrives (phase 3),
 * because then a `u32` could be computed from a `cell`.
 *
 * `token` is held to the same rule more strictly (ADR-021). It is the index of the
 * one runtime weight read, `wrow`, and **nothing produces one**: no row returns a
 * token, it has no arithmetic, `select` refuses it, no function returns it, and a
 * literal is the only constant that becomes one. So a token in a function body is
 * a parameter — the host's token id — or a literal, and never a value computed
 * from meaning. `test/checker.test.ts` asserts this over the whole table.
 */

import { OPCODE, type WeightAccess } from '@aamt/vortex-vm';
import type { ProposalKind } from './proposal';

export type ScalarTypeName =
  | 'f32'
  | 'u32'
  | 'vec4'
  | 'fr4'
  | 'coord'
  | 'dist16'
  | 'cell'
  | 'trit'
  | 'page'
  | 'phase'
  | 'rate'
  | 'tick'
  /** A proposal word: a `u32` from the closed action set (`proposal.ts`). Its own type, so a function
   * that decides what a citizen does says so in its signature. */
  | 'action'
  | 'token';

export type YType =
  | { readonly t: ScalarTypeName }
  | { readonly t: 'tera'; readonly lens: string }
  /** Two strands of one experience (WP-37): two registers, possibly read through different lenses. */
  | { readonly t: 'duplex'; readonly lead: string; readonly mirror: string }
  /**
   * A fixed-size array of scalars: `[f32; 64]`.
   *
   * A **compile-time** notion — a block of registers, one per element — and not a VM slot kind. Every
   * index is a constant, because the only loop is unrolled, so no addressing mode exists for one to
   * reach a load. A parameter or a result is a single register, so an array is a local, not a
   * signature type.
   */
  | { readonly t: 'array'; readonly element: YType; readonly len: number }
  /**
   * A **record**: named, typed fields, one register each (`record Needs { hunger: f32, … }`).
   *
   * The heterogeneous sibling of `array`, and a compile-time notion for the same reason: a field is a
   * register, `r.field` is a register read resolved at compile time, and `r.field = e` binds a fresh
   * register (SSA). No addressing mode, no store, no VM slot kind.
   *
   * **Nominal**, like a lens: two records with the same fields but different names are different types.
   * A record declaration is a name in the source, which is what lets a reader see the shape of a
   * citizen's state — needs, grudges, counters — instead of four unrelated `let`s.
   *
   * Fields are scalars, and a record is a **local**: a parameter or a result is one register, and a
   * record is several. Both are refusals by name in `compile.ts`, not silent widenings.
   */
  | { readonly t: 'record'; readonly name: string; readonly fields: readonly RecordField[] };

/** One field of a record: a name and a scalar type. */
export interface RecordField {
  readonly name: string;
  readonly type: YType;
}

export const SCALAR_TYPES: readonly ScalarTypeName[] = [
  'f32',
  'u32',
  'vec4',
  'fr4',
  'coord',
  'dist16',
  'cell',
  'trit',
  'page',
  'phase',
  'rate',
  'tick',
  'action',
  'token',
];

/** Types that may reach the fabric. Nothing else ever becomes one. */
export const FABRIC_TYPES: ReadonlySet<YType['t']> = new Set(['coord', 'page']);

/**
 * The index type of the one runtime weight read (`wrow`, ADR-021). Only a parameter
 * or a literal holds one: no row produces it, and nothing converts to it.
 */
export const INDEX_TYPE = 'token' satisfies ScalarTypeName;

export const typeName = (t: YType): string =>
  t.t === 'tera'
    ? `tera<${t.lens}>`
    : t.t === 'duplex'
      ? `duplex<lead: ${t.lead}, mirror: ${t.mirror}>`
      : t.t === 'array'
        ? `[${typeName(t.element)}; ${t.len}]`
        : t.t === 'record'
          ? `${t.name} { ${t.fields.map((f) => `${f.name}: ${typeName(f.type)}`).join(', ')} }`
          : t.t;
export const sameType = (a: YType, b: YType): boolean => typeName(a) === typeName(b);

/** The VM register kind each Yare type occupies. A duplex occupies two `tera` registers. */
export function slotKind(t: YType): 'tera' | 'f32' | 'u32' | 'vec4' | 'dist16' {
  switch (t.t) {
    case 'tera':
    case 'duplex':
      return 'tera';
    case 'f32':
      return 'f32';
    case 'u32':
    case 'cell':
    case 'trit':
    case 'page':
    case 'phase':
    case 'rate':
    case 'tick':
    case 'action':
    case 'token':
      return 'u32';
    case 'vec4':
    case 'fr4':
    case 'coord':
      return 'vec4';
    case 'dist16':
      return 'dist16';
    case 'array':
    case 'record':
      // A block of registers, not one slot. Nothing that asks for a slot kind — a parameter, a result, a
      // gather — takes one, and the checker refuses an array or a record there by name.
      throw new Error(`a ${t.t} is a block of registers, not a single slot kind.`);
  }
}

/** A builtin parameter. `tera` params are lens-generic over `$L` unless stated. */
export type ParamSpec =
  | { readonly k: 'value'; readonly type: ScalarTypeName | 'tera' | 'duplex' }
  | { readonly k: 'imm'; readonly name: string; readonly check: (v: number) => string | null }
  | { readonly k: 'lens' }
  /** A `weights` binding (class 0x9): its slot goes to rs2, its static offset to the pool. */
  | { readonly k: 'weights'; readonly access: WeightAccess };

export type ResultSpec = ScalarTypeName | 'tera' /* tera<$L> */ | 'tera-of-lens-arg';

export interface Builtin {
  readonly name: string;
  readonly op: number;
  readonly params: readonly ParamSpec[];
  readonly result: ResultSpec;
  /**
   * The TypeScript expression for this opcode. `A` / `B` are the rs1 / rs2 operand
   * expressions, `I` the immediate literal. Mirrors the opcode's case in `machine.ts`.
   */
  readonly ts: (A: string, B: string, I: string) => string;
  readonly doc: string;
}

const unit =
  (name: string, lo: number, hi: number, open = { lo: false, hi: false }) =>
  (v: number) =>
    (open.lo ? v > lo : v >= lo) && (open.hi ? v < hi : v <= hi)
      ? null
      : `${name} must be in ${open.lo ? '(' : '['}${lo}, ${hi}${open.hi ? ')' : ']'}, got ${v}.`;

const T = { k: 'value', type: 'tera' } as const;
const V = (type: ScalarTypeName): ParamSpec => ({ k: 'value', type });
const KAPPA: ParamSpec = { k: 'imm', name: 'kappa', check: unit('kappa', 0, 1, { lo: true, hi: false }) };
/**
 * The lane index `lane(x, i)` takes.
 *
 * An `imm`, so it is a constant-pool entry and not a register — the same discipline `wrow` follows for a
 * row. A runtime lane index would be a computed subscript into a register file, which is the shape of
 * thing this ISA does not have; four instructions is the price of not having one.
 */
const LANE_INDEX: ParamSpec = {
  k: 'imm',
  name: 'lane',
  check: (v) =>
    Number.isInteger(v) && v >= 0 && v <= 3 ? null : `a lane index is a whole number in [0, 3], got ${v}`,
};

/**
 * The types an **ordering** accepts, and why that is not the same as admitting arithmetic.
 *
 * The table above says a `u32` could be computed from a `cell` once arithmetic arrives, and that a dataflow
 * taint pass would then be needed. That is the right worry and it is why there is no `+` on a cell. But an
 * ordering is not arithmetic: `lt_u` reads two stored words and returns 0 or 1. It carries no information
 * forward, and — the part that matters — **its result is a `u32`, never a cell, a page or a token**. The
 * taint rule is about meaning reaching an *address*, and a comparison cannot produce an address to taint.
 *
 * So `lt_u` accepts every type backed by a `u32` slot, and `checker.test.ts` asserts the widening is
 * one-directional: these types are legal *into* `lt_u` and no row turns them back into one.
 *
 * Equality is deliberately **absent**. The register file holds more than one convention — `CHIRALITY`
 * stores `sign + 1` so that 0 means "uninitialised", while `MEJI_IDX` and `STATE_DIST` store their value
 * directly — and an ordering is invariant under a uniform bias while an equality is not. `eq_u(chirality(a), 0)`
 * would answer "uninitialised" about a register holding a perfectly good −1. Use `same_u` below, which
 * compares both ways and is monotone either way.
 */
export const U32_BACKED: readonly ScalarTypeName[] = [
  'u32',
  'cell',
  'trit',
  'page',
  'phase',
  'rate',
  'tick',
  'action',
  'token',
];

/** Is this one of the unsigned-word types, and so legal as an operand of `lt_u`? */
export function isU32Backed(t: string): boolean {
  return U32_BACKED.includes(t as ScalarTypeName);
}

/** The phase 1–2 rows: every opcode of the original ISA plus the duplex class. */
const CORE: readonly Builtin[] = [
  // ── geometry, θ-native ────────────────────────────────────────────────────
  {
    name: 'fr',
    op: OPCODE.FR_DIST,
    params: [T, T],
    result: 'f32',
    ts: (A, B) => `$.frDist(${A}, ${B})`,
    doc: 'Fisher–Rao distance ‖θa − θb‖₂.',
  },
  {
    name: 'geodesic',
    op: OPCODE.GEODESIC,
    params: [T, T, { k: 'imm', name: 't', check: unit('t', 0, 1) }],
    result: 'tera',
    ts: (A, B, I) => `$.geodesic(${A}, ${B}, ${I}, $tr)`,
    doc: 'The point a fraction t along the geodesic from a to b (a straight line in θ).',
  },
  {
    name: 'axis_fr',
    op: OPCODE.AXIS_FR,
    params: [T, T],
    result: 'fr4',
    ts: (A, B) => `Float64Array.from($.perAxisFr(${A}, ${B}))`,
    doc: 'Per-axis Fisher–Rao distances.',
  },

  // ── conservation, log-native ──────────────────────────────────────────────
  {
    name: 'nu',
    op: OPCODE.NU,
    params: [V('vec4'), KAPPA],
    result: 'f32',
    ts: (A, _B, I) => `$.nu($t4(${A}), ${I}, $tr)`,
    doc: 'Distance from the κ manifold.',
  },
  {
    name: 'kappa_proj',
    op: OPCODE.KAPPA_PROJ,
    params: [V('vec4'), KAPPA],
    result: 'vec4',
    ts: (A, _B, I) => `Float64Array.from($.kappaProj($t4(${A}), ${I}, $tr))`,
    doc: 'Project onto the Σ_κ manifold (WP-30).',
  },
  {
    name: 'make',
    op: OPCODE.MAKE_REG,
    params: [V('vec4'), { k: 'lens' }],
    result: 'tera-of-lens-arg',
    ts: (A) => `$.makeReg($t4(${A}), $tr)`,
    doc: 'Build a register from probability coordinates, read through the named lens.',
  },

  // ── readout, v-native ─────────────────────────────────────────────────────
  {
    name: 'ri',
    op: OPCODE.RI,
    params: [T],
    result: 'f32',
    ts: (A) => `$.resonantIntegrity(${A})`,
    doc: 'Resonant Integrity.',
  },
  {
    name: 'coherence',
    op: OPCODE.COHERENCE,
    params: [T],
    result: 'f32',
    ts: (A) => `$.coherence(${A})`,
    doc: 'Coherence.',
  },
  {
    name: 'entropy',
    op: OPCODE.ENTROPY,
    params: [T],
    result: 'f32',
    ts: (A) => `$.entropy(${A})`,
    doc: 'Summed per-axis binary entropy.',
  },
  {
    name: 'meji_dist',
    op: OPCODE.MEJI_DIST,
    params: [T],
    result: 'dist16',
    ts: (A) => `Float64Array.from($.mejiDist(${A}))`,
    doc: 'Product-Bernoulli distribution over the 16 Meji.',
  },
  {
    name: 'recover',
    op: OPCODE.RECOVER,
    params: [V('dist16')],
    result: 'vec4',
    ts: (A) => `Float64Array.from($.recoverTera(${A}))`,
    doc: 'Recover probability coordinates from a Meji distribution.',
  },
  {
    name: 'vetoed',
    op: OPCODE.VETO,
    // floor > 0: the VM substitutes 0.15 for a zero immediate, so 0 is refused rather than silently changed.
    params: [T, { k: 'imm', name: 'floor', check: unit('floor', 0, 1, { lo: true, hi: true }) }],
    result: 'u32',
    ts: (A, _B, I) => `($.vetoed(${A}, ${I}) ? 1 : 0)`,
    doc: '1 when any axis is below the floor (zero-veto), else 0.',
  },
  {
    name: 'argmin_axis',
    op: OPCODE.ARGMIN_AXIS,
    params: [T],
    result: 'u32',
    ts: (A) => `($.argminAxis(${A}) >>> 0)`,
    doc: 'Index of the weakest axis.',
  },

  // ── address and tag: discrete semantic cells ──────────────────────────────
  {
    name: 'meji',
    op: OPCODE.MEJI_IDX,
    params: [T],
    result: 'cell',
    ts: (A) => `($.mejiIndex(${A}) >>> 0)`,
    doc: 'Meji orthant (0–15).',
  },
  {
    name: 'odu',
    op: OPCODE.ODU_IDX,
    params: [T],
    result: 'cell',
    ts: (A) => `($.oduIndex(${A}) >>> 0)`,
    doc: 'Odu cell (0–255).',
  },
  {
    name: 'chirality',
    op: OPCODE.CHIRALITY,
    params: [T],
    result: 'u32',
    ts: (A) => `(($.chirality(${A}) + 1) >>> 0)`,
    doc: 'χ + 1 ∈ {0, 1, 2} (WP-31); biased so −1 fits a u32.',
  },
  {
    name: 'chiral_margin',
    op: OPCODE.CHIRAL_MARGIN,
    params: [T],
    result: 'f32',
    ts: (A) => `$.chiralMargin(${A})`,
    doc: 'Distance to the nearest tie hyperplane.',
  },
  {
    name: 'signed_chirality',
    op: OPCODE.SIGNED_CHIRALITY,
    params: [T],
    result: 'f32',
    ts: (A) => `$.signedChirality(${A})`,
    doc: 'χ scaled by its margin.',
  },
  {
    name: 'address',
    op: OPCODE.ADDRESS,
    params: [T],
    result: 'cell',
    ts: (A) => `($.chiralAddress(${A}) >>> 0)`,
    doc: 'Chiral address cell.',
  },
  {
    name: 'state64',
    op: OPCODE.STATE64,
    params: [T, V('vec4')],
    result: 'cell',
    ts: (A, B) => `($.state64(${A}, $t4(${B})) >>> 0)`,
    doc: '64-state cell from a register and a fibre.',
  },
  {
    name: 'state_dist',
    op: OPCODE.STATE_DIST,
    params: [V('cell'), V('cell')],
    result: 'u32',
    ts: (A, B) => `($.stateDistance(${A}, ${B}) >>> 0)`,
    doc: 'Distance between two 64-state cells.',
  },

  // ── signed trit (WP-36) ───────────────────────────────────────────────────
  {
    name: 'trit_pack',
    op: OPCODE.TRIT_PACK,
    params: [V('vec4')],
    result: 'trit',
    ts: (A) => `$.packTrit($st(${A})).packed`,
    doc: 'Pack [polarity, activation, confidence].',
  },
  {
    name: 'trit_unpack',
    op: OPCODE.TRIT_UNPACK,
    params: [V('trit')],
    result: 'vec4',
    ts: (A) => `$unp(${A})`,
    doc: 'Unpack to [polarity, activation, confidence].',
  },
  {
    name: 'trit_support',
    op: OPCODE.TRIT_SUPPORT,
    params: [V('trit')],
    result: 'f32',
    ts: (A) => `$.support($.unpackTrit({ packed: ${A} }))`,
    doc: 'Signed support of a trit.',
  },
  {
    name: 'trit_invert',
    op: OPCODE.TRIT_INVERT,
    params: [V('trit')],
    result: 'trit',
    ts: (A) => `$.packTrit($.invert($.unpackTrit({ packed: ${A} }))).packed`,
    doc: 'Flip polarity.',
  },
  {
    name: 'trit_merge',
    op: OPCODE.TRIT_MERGE,
    params: [V('vec4'), V('vec4')],
    result: 'trit',
    ts: (A, B) => `$.packTrit($.merge($st(${A}), $st(${B}), [], $.DEFAULT_POLICY).state).packed`,
    doc: 'Merge two states; conflict lowers support and keeps both sources.',
  },

  // ── fabric: integer coordinates in, an address out ────────────────────────
  {
    name: 'page',
    op: OPCODE.PAGE_ALLOC,
    params: [V('coord')],
    result: 'page',
    ts: (A) => `($pageOf($t4(${A})) >>> 0)`,
    doc: 'Morton page index of a lattice coordinate.',
  },
  {
    name: 'parent_page',
    op: OPCODE.PARENT_PAGE,
    params: [V('page')],
    result: 'page',
    ts: (A) => `($.parentPage(${A}) >>> 0)`,
    doc: 'The parent page (one level coarser).',
  },
  {
    name: 'v',
    op: OPCODE.REG_V,
    params: [T],
    result: 'vec4',
    ts: (A) => `Float64Array.from(${A}.theta.map(($x) => $tr.fromTheta($x)))`,
    doc: 'Probability coordinates of a register (via θ, as the VM does).',
  },

  // ── register maintenance ──────────────────────────────────────────────────
  {
    name: 'store_kappa',
    op: OPCODE.STORE_KAPPA,
    params: [T, KAPPA],
    result: 'tera',
    ts: (A, _B, I) => `({ theta: ${A}.theta, v: ${A}.v, kappa: ${I} })`,
    doc: 'Assert the conservation constant.',
  },
  {
    name: 'well_formed',
    op: OPCODE.WELL_FORMED,
    params: [T],
    result: 'u32',
    ts: (A) => `($.isWellFormed(${A}) ? 1 : 0)`,
    doc: '1 when the register satisfies its invariants.',
  },

  // ── duplex (phase 2): two strands compared, neither overwritten ───────────
  {
    name: 'mirror',
    op: OPCODE.MIRROR,
    params: [T],
    result: 'tera',
    ts: (A) => `$.mirrorT(${A}, $tr)`,
    doc: 'The T-axis reflection H(v) = (1 − v_T, v_E, v_R, v_A) (WP-23 §10). Reverses orientation; a genuine flip.',
  },
  {
    name: 'diverge',
    op: OPCODE.DIVERGE,
    // A duplex is the one place two lenses meet: its strands may be read differently.
    params: [{ k: 'value', type: 'duplex' }],
    result: 'f32',
    ts: (A, B) => `$.divergence(${A}, ${B})`,
    doc: 'Divergence between the strands: Fisher–Rao distance scaled into [0,1] (WP-37 §6 in the TERA metric).',
  },
  {
    name: 'verdict',
    op: OPCODE.VERDICT,
    params: [
      V('f32'),
      { k: 'imm', name: 'threshold', check: unit('threshold', 0, 1, { lo: true, hi: true }) },
    ],
    result: 'trit',
    ts: (A, _B, I) => `$.packTrit($.verdict(${A}, ${I})).packed`,
    doc: 'A WP-36 trit: +1 agree (d ≤ θ), −1 diverge (keep both), 0 unknown. Says nothing about which strand is right.',
  },
];

const SECTORS: ParamSpec = {
  k: 'imm',
  name: 'n',
  check: (v) =>
    Number.isInteger(v) && v >= 1 && v <= 65536 ? null : `n must be an integer in [1, 65536], got ${v}.`,
};

/** Phase 3: Time (class `0x8`) and the named scalar builtins (class `0xA`). */
export const TIME_AND_SCALAR: readonly Builtin[] = [
  {
    name: 'advance',
    op: OPCODE.PHASE_ADD,
    params: [V('phase'), V('phase')],
    result: 'phase',
    ts: (A, B) => `$.phaseAdd(${A}, ${B})`,
    doc: 'Rotate a phase by another, mod one turn (exact wraparound).',
  },
  {
    name: 'phase_at',
    op: OPCODE.PHASE_AT,
    params: [V('rate'), V('tick')],
    result: 'phase',
    ts: (A, B) => `$.phaseAt(${A}, ${B})`,
    doc: 'The phase reached after `tick` ticks at `rate`: rate · tick mod 2³².',
  },
  {
    name: 'osc',
    op: OPCODE.OSC,
    params: [V('phase')],
    result: 'f32',
    ts: (A) => `$.oscillate(${A})`,
    doc: 'Amplitude at a phase, from the tabled sine indexed by phase bits. Exactly periodic.',
  },
  {
    name: 'sector',
    op: OPCODE.SECTOR,
    params: [V('phase'), SECTORS],
    result: 'u32',
    ts: (A, _B, I) => `$.sector(${A}, ${I})`,
    doc: 'Which of n equal sectors of the turn a phase is in. breath(p) is sector(p, 4).',
  },
  {
    name: 'lt',
    op: OPCODE.F_LT,
    params: [V('f32'), V('f32')],
    result: 'u32',
    ts: (A, B) => `(${A} < ${B} ? 1 : 0)`,
    doc: '1 when a < b, else 0: a condition for select.',
  },
  {
    name: 'lt_u',
    op: OPCODE.LT_U,
    params: [V('u32'), V('u32')],
    result: 'u32',
    ts: (A, B) => `(${A} < ${B} ? 1 : 0)`,
    doc:
      '1 when a < b, else 0, over unsigned words: the condition for comparing two cells, two addresses, ' +
      'or a distance against a threshold. Equality is spelled with two of these — ' +
      '`select(lt_u(a, b), 0, select(lt_u(b, a), 0, 1))` — because there is deliberately no `eq_u`; see ' +
      'the note on U32_BACKED for why.',
  },
  {
    name: 'lane',
    op: OPCODE.LANE,
    params: [V('vec4'), LANE_INDEX],
    result: 'f32',
    // `| 0` because the index arrives as an `f64` literal and a subscript with a float in it is not a
    // subscript; the compile-time check already guarantees an integer in [0, 3], so this is a formality that
    // also makes the emitted JavaScript and TypeScript identical — a TS-only `as` cast here would break the
    // JS path.
    //
    // `?? 0` for the same reason `$t4` and `weightDot4` both use it: the generated file is type-checked
    // with `noUncheckedIndexedAccess`, so an `ArrayLike<number>` subscript reads as possibly-undefined. A
    // `vec4` slot is always four lanes, so the fallback is unreachable — and it matches what every other
    // lane read in this package already does, rather than introducing a third convention.
    ts: (A, _B, I) => `((${A})[(${I}) | 0] ?? 0)`,
    doc:
      'One lane of a vector, by a compile-time index. A vec4 is not an array and has no subscript; this is ' +
      'how two vectors are compared lane by lane. The index is an immediate, never a register, so it cannot ' +
      'be computed and this is not an addressing mode.',
  },
  {
    name: 'min',
    op: OPCODE.F_MIN,
    params: [V('f32'), V('f32')],
    result: 'f32',
    ts: (A, B) => `Math.min(${A}, ${B})`,
    doc: 'The smaller.',
  },
  {
    name: 'max',
    op: OPCODE.F_MAX,
    params: [V('f32'), V('f32')],
    result: 'f32',
    ts: (A, B) => `Math.max(${A}, ${B})`,
    doc: 'The larger.',
  },
  {
    name: 'floor',
    op: OPCODE.F_FLOOR,
    params: [V('f32')],
    result: 'f32',
    ts: (A) => `$.dfloor(${A})`,
    doc: 'The greatest whole number ≤ x. Exact by IEEE 754, so the same on every backend.',
  },
  {
    name: 'sqrt',
    op: OPCODE.F_SQRT,
    params: [V('f32')],
    result: 'f32',
    ts: (A) => `$.dsqrt(${A})`,
    doc: 'Square root, correctly rounded (IEEE 754). A negative argument is NaN.',
  },
  {
    name: 'exp',
    op: OPCODE.F_EXP,
    params: [V('f32')],
    result: 'f32',
    ts: (A) => `$.dexp(${A})`,
    doc: 'e^x, tabled on its reduced argument so it is the same value everywhere (deterministic.ts).',
  },
  {
    name: 'rand',
    op: OPCODE.RAND,
    params: [V('u32'), V('u32')],
    result: 'f32',
    ts: (A, B) => `$.drand(${A}, ${B})`,
    doc: 'A pure hash of (seed, tick) in [0,1): varied but replayable. No state and no clock.',
  },
];

/**
 * Rows emitted by the compiler itself — for operators, constants and `select` —
 * and never called by name. Each still carries its TypeScript form, and a
 * container's bytecode is lifted through the same table (substrate.ts).
 */
export const INTERNAL: readonly Builtin[] = [
  {
    name: '$const_f',
    op: OPCODE.CONST_F,
    params: [{ k: 'imm', name: 'value', check: (v) => (Number.isFinite(v) ? null : `${v} is not finite.`) }],
    result: 'f32',
    ts: (_A, _B, I) => I,
    doc: 'A constant into an f32 register.',
  },
  {
    name: '$const_u',
    op: OPCODE.CONST_U,
    params: [
      {
        k: 'imm',
        name: 'value',
        check: (v) => (Number.isInteger(v) && v >= 0 && v <= 0xffffffff ? null : `${v} is not a u32.`),
      },
    ],
    result: 'u32',
    ts: (_A, _B, I) => I,
    doc: 'A constant into a u32 register.',
  },
  {
    name: '$add',
    op: OPCODE.F_ADD,
    params: [V('f32'), V('f32')],
    result: 'f32',
    ts: (A, B) => `(${A} + ${B})`,
    doc: '+',
  },
  {
    name: '$sub',
    op: OPCODE.F_SUB,
    params: [V('f32'), V('f32')],
    result: 'f32',
    ts: (A, B) => `(${A} - ${B})`,
    doc: '−',
  },
  {
    name: '$mul',
    op: OPCODE.F_MUL,
    params: [V('f32'), V('f32')],
    result: 'f32',
    ts: (A, B) => `(${A} * ${B})`,
    doc: '×',
  },
  {
    name: '$div',
    op: OPCODE.F_DIV,
    params: [V('f32'), V('f32')],
    result: 'f32',
    ts: (A, B) => `(${A} / ${B})`,
    doc: '÷',
  },
  // MOVE and SELECT are statements, not expressions; lower.ts emits them specially.
  {
    name: '$move',
    op: OPCODE.MOVE,
    params: [],
    result: 'f32',
    ts: (A) => A,
    doc: 'rd ← rs1 (initialises a select).',
  },
  {
    name: '$select',
    op: OPCODE.SELECT,
    params: [],
    result: 'f32',
    ts: (A, B) => `${A} !== 0 ? ${B}`,
    doc: 'rd ← rs2 when rs1 ≠ 0.',
  },
];

/**
 * Class 0x9: read-outs from a module's `weights` bindings (ADR-015). Called by name
 * like any builtin, but the checker resolves them itself (`weightForm` in
 * compile.ts): the binding becomes a slot in rs2 and the row and column — which
 * must be compile-time constants — become one static element offset in the pool.
 * In the TypeScript form `B` is the bound tensor (`$w[slot]`) and `I` the offset.
 *
 * `wrow` is the one exception to "every position is a constant" (ADR-021): its row
 * is a `token` in rs1 — a parameter the host fills, or a literal — bounds-checked
 * against the tensor's rows on every path. Its column is still a constant.
 */
export const WEIGHTS: readonly Builtin[] = [
  {
    name: 'wat',
    op: OPCODE.W_AT,
    params: [{ k: 'weights', access: 'at' }],
    result: 'f32',
    ts: (_A, B, I) => `$.weightAt(${B}, ${I})`,
    doc: 'wat(W, row, col): one dequantised weight. row and col are constants.',
  },
  {
    name: 'wdot',
    op: OPCODE.W_DOT4,
    params: [{ k: 'weights', access: 'dot4' }, V('vec4')],
    result: 'f32',
    ts: (A, B, I) => `$.weightDot4(${B}, ${I}, ${A})`,
    doc: 'wdot(W, row, col, x): W[row, col..col+3] · x, accumulated in lane order.',
  },
  {
    name: 'wmat',
    op: OPCODE.W_MAT4,
    params: [{ k: 'weights', access: 'mat4' }, V('vec4')],
    result: 'vec4',
    ts: (A, B, I) => `$.weightMat4(${B}, ${I}, ${A})`,
    doc: 'wmat(W, row, col, x): the 4×4 block at (row, col) times x.',
  },
  {
    name: 'wrow',
    op: OPCODE.W_ROW4,
    params: [{ k: 'weights', access: 'row4' }, V(INDEX_TYPE)],
    result: 'vec4',
    // weightRow4 checks the row itself, so the lowered code throws where the Machine traps.
    ts: (A, B, I) => `$wr(${B}, ${A}, ${I})`,
    doc: 'wrow(W, t, col): W[t, col..col+3], an embedding row by token id. t is a token (a parameter or a literal), bounds-checked against W’s rows; col is a constant.',
  },
];

export const WEIGHT_FORMS: ReadonlyMap<string, Builtin> = new Map(WEIGHTS.map((b) => [b.name, b]));

/** Every row by opcode: how bytecode is lifted back to something lowerable. */
export function rowByOp(): ReadonlyMap<number, Builtin> {
  return new Map([...BUILTINS, ...INTERNAL, ...WEIGHTS].map((b) => [b.op, b]));
}

/**
 * The `act_*` forms: one per kind in the closed set (`proposal.ts`).
 *
 * Each materialises a **constant** proposal word into an `action` register, so
 * `select(lt(…), act_follow(), act_wait())` chooses at run time between proposals whose shapes the
 * author fixed. That keeps the only learned decision `select(lt(…))`: what varies is which proposal
 * comes back, never what a proposal means. `arg` names the one argument, if the kind takes one.
 */
export const PROPOSALS: ReadonlyMap<
  string,
  { kind: ProposalKind; arg: 'none' | 'drive' | 'place' | 'task'; doc: string }
> = new Map([
  ['act_none', { kind: 'none', arg: 'none', doc: 'act_none(): propose nothing.' }],
  ['act_follow', { kind: 'follow', arg: 'none', doc: 'act_follow(): follow the player.' }],
  ['act_stop_following', { kind: 'stop_following', arg: 'none', doc: 'act_stop_following(): stop following.' }],
  ['act_wait', { kind: 'wait', arg: 'none', doc: 'act_wait(): wait here.' }],
  ['act_go_home', { kind: 'go_home', arg: 'none', doc: 'act_go_home(): go home.' }],
  ['act_go_work', { kind: 'go_work', arg: 'none', doc: 'act_go_work(): go to work.' }],
  [
    'act_meet_need',
    { kind: 'meet_need', arg: 'drive', doc: 'act_meet_need(drive): see to a drive — 0 hunger, 1 thirst, 2 energy, 3 warmth.' },
  ],
  ['act_goto', { kind: 'goto', arg: 'place', doc: 'act_goto(place): go to a district, by index into the places the host supplies.' }],
  ['act_task', { kind: 'task', arg: 'task', doc: 'act_task(task): take on a task, by index into the tasks the host supplies.' }],
]);

/**
 * The context fields a function may declare, and what each means.
 *
 * A closed vocabulary on purpose. The host has to supply a value for every field a function declares
 * and the journal has to record it, so a field whose meaning were invented at the call site would be a
 * number nobody could interpret on replay. Adding a field is a deliberate act here, not a string.
 *
 * All of them are `f32`: they are read-only numbers, and keeping one type means a context read is an
 * ordinary register read — no new slot kind, no lane extraction, no backend change.
 */
export const CONTEXT_FIELDS: ReadonlyMap<string, string> = new Map([
  ['hour', 'Local hour of the world clock, 0–24.'],
  ['weather', 'Weather, as an index: 0 clear, 1 rain, 2 snow, 3 fog.'],
  ['nearby', 'How many others are within this actor’s notice.'],
  ['stuck', 'Whole seconds this actor has been failing to get where it is going; 0 when it is not stuck.'],
]);
export const OTHER_FORMS: ReadonlyMap<string, string> = new Map([
  [
    'breath',
    "breath(p): sector(p, 4) — INHALE 0, HOLD 1, EXHALE 2, EMPTY 3 (the scheduler's untwisted measure).",
  ],
  ['select', 'select(c, a, b): a when c ≠ 0, else b. Branchless; both arms are computed.'],
  ['abs', 'abs(x): |x|, as max(x, −x). Two instructions, no new opcode.'],
  ['clamp', 'clamp(x, lo, hi): min(max(x, lo), hi). Two instructions, no new opcode.'],
  ['lerp', 'lerp(a, b, t): a + (b − a)·t. Linear interpolation over f32, no new opcode.'],
  ['mix', 'mix(a, b, t): alias of lerp(a, b, t) matching WGSL/GLSL shading terminology.'],
  ['smoothstep', 'smoothstep(e0, e1, x): Hermite 3t² − 2t³ with t = clamp((x − e0)/(e1 − e0), 0, 1).'],
  ['mod', 'mod(a, b): a − b·floor(a/b). The remainder with the sign of b. No new opcode.'],
  ['sigmoid', 'sigmoid(x): 1/(1 + e^−x), from `exp`. A gate in [0,1].'],
  ['tanh', 'tanh(x): 2·sigmoid(2x) − 1, from `exp`. A score in [−1,1] — the head a wdot feeds.'],
  // The proposal set (`proposal.ts`): one form per kind, each materialising a constant `action` word.
  ...([...PROPOSALS] as [string, { doc: string }][]).map(([name, p]) => [name, p.doc] as [string, string]),
]);

/**
 * Graphics & procedural geometry derived forms (§6 of ENGINE-FIDELITY-AUDIT-AND-GUIDE).
 *
 * Resolved when no user function in the module declares the same name (preserving user `fn reflect` /
 * `fn distance` in existing TERA modules), and lowered strictly to verified Vortex scalar/array SSA
 * instructions so Machine, JS/TS, WASM and WGSL agree without adding opcodes.
 */
export const GRAPHICS_FORMS: ReadonlyMap<string, string> = new Map([
  ['vec2', 'vec2(x, y): construct a 2-lane f32 vector [x, y].'],
  ['vec3', 'vec3(x, y, z): construct a 3-lane f32 vector [x, y, z].'],
  ['vec4f', 'vec4f(x, y, z, w): construct a 4-lane signed f32 vector [x, y, z, w].'],
  ['fract', 'fract(x): x − floor(x) in [0, 1).'],
  ['saturate', 'saturate(x): clamp(x, 0.0, 1.0).'],
  ['dot', 'dot(a, b): inner product of two vectors ([f32; 2..4] or vec4), accumulated in lane order.'],
  ['cross', 'cross(a, b): 3D right-handed cross product of two [f32; 3] vectors.'],
  ['length', 'length(v): Euclidean norm sqrt(dot(v, v)).'],
  ['distance', 'distance(a, b): Euclidean distance length(a − b).'],
  ['normalize', 'normalize(v): unit-length vector v / length(v), or zero vector when length <= 1e-12.'],
  ['reflect', 'reflect(i, n): incident reflection i − 2·dot(n, i)·n.'],
  ['noise2d', 'noise2d(x, y, seed) or noise2d(p, seed): deterministic 2D lattice value noise in [−1, 1].'],
  ['noise3d', 'noise3d(x, y, z, seed) or noise3d(p, seed): deterministic 3D lattice value noise in [−1, 1].'],
  ['fbm2d', 'fbm2d(x, y, seed) or fbm2d(p, seed): deterministic multi-octave 2D fBm in [−1, 1].'],
  ['fbm3d', 'fbm3d(x, y, z, seed) or fbm3d(p, seed): deterministic multi-octave 3D fBm in [−1, 1].'],
  ['sdf_sphere', 'sdf_sphere(p, r) or sdf_sphere(px, py, pz, r): exact sphere signed distance.'],
  ['sdf_box', 'sdf_box(p, b) or sdf_box(px, py, pz, bx, by, bz): exact axis-aligned box signed distance.'],
  ['sdf_capsule', 'sdf_capsule(p, a, b, r): exact line-segment capsule signed distance.'],
  ['sdf_torus', 'sdf_torus(p, major_r, minor_r) or sdf_torus(px, py, pz, major_r, minor_r): exact torus signed distance.'],
  ['sdf_smooth_union', 'sdf_smooth_union(d1, d2, k): C^1 polynomial smooth minimum.'],
  ['sdf_smooth_subtract', 'sdf_smooth_subtract(d1, d2, k): C^1 polynomial smooth subtraction of d2 from d1.'],
]);

/**
 * Math & logic derived forms — what a visual graph (Yare's Wata) and ordinary code need beyond the ALU, added so a
 * graph never loses a node when it targets Yare.
 *
 * Like `GRAPHICS_FORMS` they are **shadowable** (a user `fn step` keeps working) and they add **no opcode**: each
 * composes from instructions already proved across Machine, TS, WASM and WGSL — arithmetic, `floor`, `sqrt`, `exp`,
 * `min`/`max`, `lt`, and `select`/`move` over materialised constants. Conditions are `u32` 0/1 (what `lt` returns and
 * `select` takes), so the logic forms compose with `select` and with each other.
 */
export const MATH_FORMS: ReadonlyMap<string, string> = new Map([
  // ── conditions (u32 0/1) ─────────────────────────────────────────────────────────────────────
  ['gt', 'gt(a, b): 1 when a > b, else 0. lt(b, a).'],
  ['ge', 'ge(a, b): 1 when a ≥ b, else 0. not(lt(a, b)).'],
  ['le', 'le(a, b): 1 when a ≤ b, else 0. not(lt(b, a)).'],
  ['eq', 'eq(a, b): 1 when a = b, else 0. Neither is less than the other.'],
  ['ne', 'ne(a, b): 1 when a ≠ b, else 0.'],
  ['not', 'not(c): 1 when c is 0, else 0.'],
  ['and', 'and(c1, c2): 1 when both conditions hold. select(c1, c2, 0).'],
  ['or', 'or(c1, c2): 1 when either condition holds. select(c1, 1, c2).'],
  ['b2f', 'b2f(c): a condition as f32 — 1.0 when c holds, else 0.0.'],
  // ── scalar shaping ───────────────────────────────────────────────────────────────────────────
  ['sign', 'sign(x): −1, 0 or 1.'],
  ['step', 'step(edge, x): 0.0 when x < edge, else 1.0 (GLSL/WGSL step).'],
  ['ceil', 'ceil(x): −floor(−x).'],
  ['round', 'round(x): floor(x + 0.5) — halves round up.'],
  ['trunc', 'trunc(x): toward zero — floor for x ≥ 0, ceil below.'],
  // ── transcendentals ──────────────────────────────────────────────────────────────────────────
  ['sin', 'sin(x): sine of radians. Cody–Waite reduction to [−π, π], degree-15 odd polynomial.'],
  ['cos', 'cos(x): cosine of radians. Same reduction, degree-18 even polynomial.'],
  ['tan', 'tan(x): sin(x) / cos(x).'],
  ['atan', 'atan(x): arctangent. Reciprocal reduction to [−1, 1], half-angle to |w| ≤ tan(π/8), degree-15 series.'],
  ['atan2', 'atan2(y, x): angle of (x, y) in (−π, π]; atan2(0, 0) = 0.'],
  ['asin', 'asin(x): atan2(x, sqrt(1 − x²)).'],
  ['acos', 'acos(x): atan2(sqrt(1 − x²), x).'],
  ['log', 'log(x): natural logarithm for x > 0. Square-root reduction estimate, two Halley steps on exp.'],
  ['log2', 'log2(x): log(x) / ln 2.'],
  ['log10', 'log10(x): log(x) / ln 10.'],
  ['exp2', 'exp2(x): exp(x · ln 2).'],
  ['pow', 'pow(x, y): x^y. An integer constant |y| ≤ 32 multiplies exactly (any sign of x); otherwise exp(y·log(x)).'],
  [
    'steno_chord_resonance',
    'steno_chord_resonance(d_fr, hamming, log_freq, stride): closed-form TERA stenographic chord resonance ((1 + max(0, log_freq)) · (1 + 0.12 · max(0, stride − 1))) / ((1 + max(0, d_fr)) · (1 + 0.35 · max(0, hamming))).',
  ],
]);

/**
 * Duplex forms that are compile-time only — they pair, re-label or expand, and
 * emit no instruction of their own (`resonate` expands to `diverge` + `verdict`).
 */
export const DUPLEX_FORMS: ReadonlyMap<string, string> = new Map([
  ['duplex', 'duplex(forward, mirror): pair two strands; the first leads.'],
  ['swap', 'swap(d): hand the lead to the other strand (a flip of which side leads; no instruction).'],
  ['resonate', 'resonate(d, threshold): verdict(diverge(d), threshold).'],
]);

/** Every builtin callable by name. */
export const BUILTINS: readonly Builtin[] = [...CORE, ...TIME_AND_SCALAR];

export const BUILTIN: ReadonlyMap<string, Builtin> = new Map(BUILTINS.map((b) => [b.name, b]));

/** Compile-time-only functions: evaluated by the checker, never emitted. */
export const CONST_FUNCTIONS: ReadonlyMap<
  string,
  { arity: number; fn: (...a: number[]) => number; doc: string }
> = new Map([
  [
    'capacity',
    { arity: 1, fn: (c: number) => c * 64, doc: 'WP-02 single-knob agent_frequency: capacity · 64.' },
  ],
  [
    'agent_frequency',
    { arity: 2, fn: (ri: number, bc: number) => ri * bc * 64, doc: 'WP-02 §4.2: RI · BC · 64.' },
  ],
]);
