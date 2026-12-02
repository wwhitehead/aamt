// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Bit-exact conformance (guide F3): one committed vector file is the specification of the VM.
 *
 * ## Why a file, when a parity test already exists
 *
 * `test/parity.test.ts` compares the reference Machine against the lowered TypeScript, and it is a
 * good test. But two implementations compared only against *each other* can drift together — the
 * comment in `vortex-vm/test/parity.test.ts` says it plainly: "both sides would be consistently wrong
 * together". A committed vector file is a third thing, fixed at a moment, that neither side can move.
 * A changed opcode then shows up as a **diff in review** rather than as two implementations agreeing
 * on something new.
 *
 * ## The two tiers
 *
 * Per `docs/design/OS-OPEN-QUESTIONS-ANSWERS.md`, bit-exactness is not one requirement:
 *
 * - **`exact`** — integers, and the IEEE-754-exact float operations (`+ - * /`, `floor`, `sqrt`,
 *   comparisons). These must match bit for bit on every backend, or a world fingerprint is not an
 *   identity.
 * - **`tolerant`** — anything built on a transcendental whose argument reduction can differ. `osc`
 *   is here because it goes through sine, and the WASM path *imports* the host's sine rather than
 *   computing one, so it is the one place a backend may honestly differ. A tolerant vector is
 *   compared to a relative tolerance and is labelled, so the difference is named rather than hidden.
 *
 * ## What is deliberately not covered yet
 *
 * The θ-native register operations (tera, duplex, weights). They are integer- and angle-exact by
 * construction and are covered by the parity test; this file exists for the float paths where a
 * backend can genuinely disagree. Extending it to the register operations is a separate change, not a
 * silent omission — `WASM_COVERED` in `wasm.ts` is the list of what the WASM path lowers, and the
 * runner reports anything a backend cannot lower as `skipped` rather than quietly passing it.
 */
import { compile, type CompiledFn } from './compile';
import { toFunction } from './lower';
import { marshalArgs, runOnMachine, type HostValue } from './run';
import { toWasmFunction, YareWasmError } from './wasm';
import { contentId, type Receipt } from '@aamt/receipts';
import { featureNames, f32Tensor, opcodeClass, programCost, requiredFeatures, Machine, OPCODE_CLASSES, type FeatureName, type OpcodeClass, type PackedKind, type WeightTensor } from '@aamt/vortex-vm';
import * as alu from '@aamt/vortex-vm';

/** A number as its `f64` bits in hex — the only encoding that cannot flatter a float. */
export type Bits = string;

export type Tier = 'exact' | 'tolerant';

export interface ConformanceVector {
  /** Stable id: `<program>#<sample>`. */
  readonly id: string;
  /** The program this vector belongs to. */
  readonly program: string;
  /**
   * Arguments, as `f64`-bit hex, in parameter order.
   *
   * A scalar is one `Bits`. A **register-valued** argument — a tera, a vec4 — is an *array* of them, one
   * per lane, because the file carries numbers and a register is four of them. This is what opened the
   * classes whose builtins take a tera: they were not unexercised for want of trying, they were
   * inexpressible.
   */
  readonly args: readonly (Bits | readonly Bits[])[];
  /** The reference result, or the trap it raised (by error name, which is stable across runs). */
  readonly expect: { readonly value: Bits } | { readonly trap: string };
}

/** One entry per program, so a source appears once in the file and the vectors stay small. */
export interface ConformanceProgram {
  readonly id: string;
  readonly source: string;
  readonly fn: string;
  readonly tier: Tier;
  /** The features the compiled program needs (F4), so the file records what it exercises. */
  readonly features: readonly FeatureName[];
  /** The program's cost from the one cost table (F4). */
  readonly cost: number;
  /**
   * The frozen tensors the program reads, carried here so a backend can bind them without re-parsing the
   * source. Absent for a program that reads none, which is most of them.
   */
  readonly weights?: readonly TensorSpec[];
}

export interface ConformanceFile {
  readonly format: 'yare-conformance';
  readonly version: 2;
  /** How the file was produced, so a reader knows what generated it. */
  readonly generatedBy: string;
  readonly programs: readonly ConformanceProgram[];
  readonly vectors: readonly ConformanceVector[];
}

const bits = new DataView(new ArrayBuffer(8));
export function encodeNumber(n: number): Bits {
  bits.setFloat64(0, n);
  return `0x${bits.getBigUint64(0).toString(16).padStart(16, '0')}`;
}
/** A sampled argument: a scalar, or a register's four lanes. */
export type ArgValue = number | readonly number[];

/** A scalar encodes to one `Bits`; a register to one per lane. */
export const encodeArgs = (args: readonly ArgValue[]): (Bits | readonly Bits[])[] =>
  args.map((a) => (Array.isArray(a) ? (a as readonly number[]).map(encodeNumber) : encodeNumber(a as number)));

/**
 * The inverse, into the shapes a backend takes: a `number`, or a `Float64Array` — which is what a tera or a
 * vec4 register *is* on the machine and in the lowered code, so nothing is adapted on the way in.
 */
export const decodeArgs = (args: readonly (Bits | readonly Bits[])[]): (number | Float64Array)[] =>
  args.map((a) => (Array.isArray(a) ? Float64Array.from((a as readonly Bits[]).map(decodeNumber)) : decodeNumber(a as Bits)));

export function decodeNumber(b: Bits): number {
  const bits = new DataView(new ArrayBuffer(8));
  bits.setBigUint64(0, BigInt(b));
  return bits.getFloat64(0);
}

/** Two results are the same when their bits are, which is stricter than `===` in exactly the right way. */
export const sameBits = (a: number, b: number): boolean => encodeNumber(a) === encodeNumber(b);


/**
 * The programs the vectors come from. Each is small on purpose: a vector should isolate one path, so
 * that when one fails the diff names an operation rather than a whole program.
 */
/**
 * A frozen tensor a conformance program reads, with the data a backend must bind.
 *
 * The file has to carry the data, not just the shape. A weight read-out is a *read of data*, and the
 * reference machine cannot be the only place that data exists — a vector without its tensor would name a
 * program no backend could run. This is why the file's version moved when it arrived.
 *
 * Two shapes, because the two kinds are stored differently and the file says which rather than leaving a
 * backend to infer it. An `f32` tensor is a list of values; a packed one is group scales plus the words
 * the weights are packed into, which is the same shape `weights.ts` binds and the same convention
 * (`PER_WORD`) that `parsePackedBlob` writes.
 */
export type TensorSpec =
  | {
      /** The Yare binding name. A compiled function's slot is matched to its data by *this*, not by order. */
      readonly name: string;
      /** The tensor's name in the model layer, as the source's `= "…"` clause writes it. */
      readonly tensor: string;
      readonly kind: 'f32';
      readonly rows: number;
      readonly cols: number;
      /** Row-major, `rows × cols` values. */
      readonly data: readonly number[];
    }
  | {
      readonly name: string;
      readonly tensor: string;
      readonly kind: PackedKind;
      readonly rows: number;
      readonly cols: number;
      /** Weights per scale. */
      readonly groupSize: number;
      /** One scale per group: `ceil(rows × cols / groupSize)` of them, in order. */
      readonly scales: readonly number[];
      /** The packed weights, row-major: `ceil(rows × cols / PER_WORD[kind])` words. */
      readonly packed: readonly number[];
    };

export interface ProgramSpec {
  readonly id: string;
  /**
   * A parameter's type, and how its argument is *sampled*. `tera` and `vec4` are register-valued: their
   * argument is four lanes, which is what the file carries for them.
   */
  readonly params: readonly { readonly name: string; readonly type: string; readonly kind: 'f32' | 'u32' | 'token' | 'tera' | 'vec4' }[];
  readonly result: string;
  readonly body: string;
  readonly tier: Tier;
  /** Frozen tensors this program reads (class 0x9). Absent for the scalar and time programs. */
  readonly weights?: readonly TensorSpec[];
}

const f32 = (name: string) => ({ name, type: 'f32', kind: 'f32' }) as const;
const u32 = (name: string, type = 'u32') => ({ name, type, kind: 'u32' }) as const;
/** A trit is a `u32` slot — a packed word — so it samples like any other 32-bit value. */
const trit = (name: string) => ({ name, type: 'trit', kind: 'u32' }) as const;
/** A token is a row index, and it samples like one: small values, and the extremes where it goes negative. */
const token = (name: string) => ({ name, type: 'token', kind: 'token' }) as const;
/**
 * A **tera** — four named lanes. This is the argument the file could not carry before: it is a register, so
 * its argument is four numbers, and without that the classes whose builtins take one were inexpressible
 * rather than merely unwritten.
 */
const tera = (name: string) => ({ name, type: 'tera<technical>', kind: 'tera' }) as const;

/**
 * A bare `vec4` parameter — four lanes with no register behind them.
 *
 * This constructor did not exist while `sampleArgs` already had a `vec4` branch, so that branch was
 * unreachable and the half of it that samples float edges for a vector was dead code. `lane` is what made
 * it matter: a program that reads one lane of a vector cannot be written without one, and a program that
 * cannot be written cannot be in this file. A vec4 is sampled from the same edges as a register's lanes,
 * because that is what it is — the register minus θ and κ.
 */
const vec4 = (name: string) => ({ name, type: 'vec4', kind: 'vec4' }) as const;

/**
 * An `int4` tensor whose weights run `-8..7`, packed the way `weights.ts` reads them: eight per `u32`,
 * four bits each, biased by 8 so every nibble is a non-negative integer.
 *
 * The scale is `0.5` rather than `1` on purpose. A scale of one would make the multiply a no-op, and the
 * whole point of this vector is that the WASM path *dequantises* — extracts the bits, unbiases them, and
 * multiplies by the group's scale — rather than reading a float.
 */
function int4Tensor(name: string, rows: number, cols: number, scale: number): TensorSpec {
  const n = rows * cols;
  const words = new Array<number>(Math.ceil(n / 8)).fill(0);
  for (let i = 0; i < n; i++) words[i >>> 3] = (words[i >>> 3] ?? 0) | (((i % 16) - 8 + 8) << ((i & 7) * 4));
  return { name, tensor: `conformance.${name.toLowerCase()}`, kind: 'int4', rows, cols, groupSize: n, scales: [scale], packed: words };
}

/**
 * A `ternary` tensor: two bits per weight, encoding `-scale`, `0` and `scale` — and one redundant
 * encoding, which reads as `0`. The mix of all four is deliberate: the redundant one and the zero are the
 * cases a three-way select can get wrong while looking right.
 */
function ternaryTensor(name: string, rows: number, cols: number, scale: number): TensorSpec {
  const n = rows * cols;
  const words = new Array<number>(Math.ceil(n / 16)).fill(0);
  for (let i = 0; i < n; i++) words[i >>> 4] = (words[i >>> 4] ?? 0) | ([0, 1, 3, 2][i % 4]! << ((i & 15) * 2));
  return { name, tensor: `conformance.${name.toLowerCase()}`, kind: 'ternary', rows, cols, groupSize: n, scales: [scale], packed: words };
}

/** A `1bit` tensor: one bit per weight, `scale` or `-scale`. No third value, so no select inside a select. */
function oneBitTensor(name: string, rows: number, cols: number, scale: number): TensorSpec {
  const n = rows * cols;
  const words = new Array<number>(Math.ceil(n / 32)).fill(0);
  for (let i = 0; i < n; i++) words[i >>> 5] = (words[i >>> 5] ?? 0) | ((i % 3 === 0 ? 0 : 1) << (i & 31));
  return { name, tensor: `conformance.${name.toLowerCase()}`, kind: '1bit', rows, cols, groupSize: n, scales: [scale], packed: words };
}

/**
 * A small `f32` tensor with exact binary values: `i / 8 - 2`, row-major.
 *
 * Exact on purpose. A decimal like `0.1` is not representable in `f32`, so an expected result built from
 * one would depend on the rounding of the *literal* rather than on the read-out being tested — and the
 * vector would be pinned to whatever this machine did rather than to the arithmetic the ISA specifies.
 */
function tensorSpec(name: string, rows: number, cols: number): TensorSpec {
  return { name, tensor: `conformance.${name.toLowerCase()}`, kind: 'f32', rows, cols, data: Array.from({ length: rows * cols }, (_, i) => i / 8 - 2) };
}

export const CONFORMANCE_PROGRAMS: readonly ProgramSpec[] = [
  { id: 'f32-add', params: [f32('a'), f32('b')], result: 'f32', body: 'return a + b', tier: 'exact' },
  { id: 'f32-sub', params: [f32('a'), f32('b')], result: 'f32', body: 'return a - b', tier: 'exact' },
  { id: 'f32-mul', params: [f32('a'), f32('b')], result: 'f32', body: 'return a * b', tier: 'exact' },
  { id: 'f32-div', params: [f32('a'), f32('b')], result: 'f32', body: 'return a / b', tier: 'exact' },
  { id: 'f32-madd', params: [f32('a'), f32('b'), f32('c')], result: 'f32', body: 'return a * b + c', tier: 'exact' },
  { id: 'f32-chain', params: [f32('a'), f32('b'), f32('c')], result: 'f32', body: 'return (a + b) * (c - a)', tier: 'exact' },
  { id: 'f32-min', params: [f32('a'), f32('b')], result: 'f32', body: 'return min(a, b)', tier: 'exact' },
  { id: 'f32-max', params: [f32('a'), f32('b')], result: 'f32', body: 'return max(a, b)', tier: 'exact' },
  { id: 'f32-minmax', params: [f32('a'), f32('b'), f32('c')], result: 'f32', body: 'return min(a, max(b, c))', tier: 'exact' },
  { id: 'f32-floor', params: [f32('a')], result: 'f32', body: 'return floor(a)', tier: 'exact' },
  { id: 'f32-sqrt', params: [f32('a')], result: 'f32', body: 'return sqrt(a)', tier: 'exact' },
  { id: 'f32-exp', params: [f32('a')], result: 'f32', body: 'return exp(a)', tier: 'exact' },
  { id: 'f32-rand', params: [u32('a'), u32('b')], result: 'f32', body: 'return rand(a, b)', tier: 'exact' },
  { id: 'u32-lt', params: [f32('a'), f32('b')], result: 'u32', body: 'return lt(a, b)', tier: 'exact' },
  // The unsigned ordering, and the edges are what make it a test rather than a tautology. `U32_EDGES`
  // reaches 0x80000000 and 0xffffffff — exactly where a *signed* compare orders backwards and an unsigned
  // one does not. Sample uniformly over small numbers and this vector could not tell the two opcodes
  // apart, which is the same class of mistake as the tera-argument defect this file was pinned by.
  { id: 'u32-lt-u', params: [u32('a'), u32('b')], result: 'u32', body: 'return lt_u(a, b)', tier: 'exact' },
  // A token compared against a cell, so the file covers the *widening* and not only the plain `u32` case.
  { id: 'u32-lt-u-mixed', params: [u32('a'), u32('b', 'cell')], result: 'u32', body: 'return lt_u(a, b)', tier: 'exact' },
  // Two cells, the comparison that had no expression at all — see corpus/friction.ts,
  // `cells-have-no-arithmetic`.
  { id: 'u32-lt-u-cells', params: [u32('a', 'cell'), u32('b', 'cell')], result: 'u32', body: 'return lt_u(a, b)', tier: 'exact' },
  // `lane`, on a vector the sampler already produces. The index is an immediate, so the only thing to prove
  // is that all four lanes are reachable and that the result is the same lane the vector carries.
  { id: 'vec4-lane-0', params: [vec4('v')], result: 'f32', body: 'return lane(v, 0)', tier: 'exact' },
  { id: 'vec4-lane-1', params: [vec4('v')], result: 'f32', body: 'return lane(v, 1)', tier: 'exact' },
  { id: 'vec4-lane-2', params: [vec4('v')], result: 'f32', body: 'return lane(v, 2)', tier: 'exact' },
  { id: 'vec4-lane-3', params: [vec4('v')], result: 'f32', body: 'return lane(v, 3)', tier: 'exact' },
  // Two lanes subtracted, which is the shape every caller actually wants: a per-axis difference, where
  // before this the only way to write it was to project the whole vector and give up on the number.
  { id: 'vec4-lane-diff', params: [vec4('a'), vec4('b')], result: 'f32', body: 'return lane(a, 2) - lane(b, 2)', tier: 'exact' },
  { id: 'phase-advance', params: [u32('a', 'phase'), u32('b', 'phase')], result: 'phase', body: 'return advance(a, b)', tier: 'exact' },
  { id: 'phase-at', params: [u32('a', 'rate'), u32('b', 'tick')], result: 'phase', body: 'return phase_at(a, b)', tier: 'exact' },
  { id: 'u32-sector', params: [u32('a', 'phase')], result: 'u32', body: 'return sector(a, 8)', tier: 'exact' },
  // `osc` goes through sine, and the WASM path imports the host's sine rather than computing one — the
  // one place a backend may honestly differ, so it is the one tolerant vector.
  { id: 'f32-osc', params: [u32('a', 'phase')], result: 'f32', body: 'return osc(a)', tier: 'tolerant' },
  // `control`, which is reachable and is the only one of the seven uncovered classes that is: `select`
  // compiles to a `SELECT` and the `MOVE` that declares its register, both in the control class. The other
  // six need register-valued *arguments* — a tera, a vec4, a duplex — and this file carries numbers.
  { id: 'f32-select', params: [u32('c'), f32('x'), f32('y')], result: 'f32', body: 'return select(c, x, y)', tier: 'exact' },

  /*
   * Class 0x9 — weight read-outs (L10).
   *
   * These are the first vectors that ask about the weights class at all, which is the whole point: the
   * report counts coverage by opcode class, and until now this class had none, so "0 skipped" said
   * nothing about it. The read positions are constants because the ISA requires them to be — no runtime
   * value chooses which weight is read (ADR-015) — so each program pins one position and the sampled
   * parameter rides on the arithmetic after it.
   *
   * The tensor's values are exact binary fractions, so the expected results are readable in a diff and do
   * not depend on how a decimal is rounded into an `f32`.
   */
  { id: 'w-at-first', params: [f32('a')], result: 'f32', body: 'return wat(W, 0, 0) * a', tier: 'exact', weights: [tensorSpec('W', 4, 8)] },
  { id: 'w-at-last', params: [f32('a')], result: 'f32', body: 'return wat(W, 3, 7) * a', tier: 'exact', weights: [tensorSpec('W', 4, 8)] },
  { id: 'w-at-mid', params: [f32('a')], result: 'f32', body: 'return wat(W, 1, 2) * a', tier: 'exact', weights: [tensorSpec('W', 4, 8)] },
  { id: 'w-at-negative', params: [f32('a')], result: 'f32', body: 'return wat(W, 2, 0) + a', tier: 'exact', weights: [tensorSpec('W', 4, 8)] },
  // The packed kind. An `int4` weight is not a float to load: it is a shift, a mask, an unbias and a
  // multiply by the group's scale, and these vectors are what says the WASM path does that arithmetic
  // rather than reading the words as if they were values.
  { id: 'w-at-int4', params: [f32('a')], result: 'f32', body: 'return wat(Q, 1, 3) * a', tier: 'exact', weights: [int4Tensor('Q', 4, 8, 0.5)] },
  { id: 'w-at-int4-first', params: [f32('a')], result: 'f32', body: 'return wat(Q, 0, 0) + a', tier: 'exact', weights: [int4Tensor('Q', 4, 8, 0.5)] },
  { id: 'w-at-int4-last', params: [f32('a')], result: 'f32', body: 'return wat(Q, 3, 7) * a', tier: 'exact', weights: [int4Tensor('Q', 4, 8, 0.5)] },
  // The two kinds whose value is chosen rather than computed. A ternary weight is one of three from two
  // bits, so the WASM path needs a select inside a select; `1bit` needs one. The first ternary vector
  // reads position (0, 0), which is the *zero* encoding — the case a two-way select would get wrong.
  { id: 'w-at-ternary', params: [f32('a')], result: 'f32', body: 'return wat(T, 1, 2) * a', tier: 'exact', weights: [ternaryTensor('T', 4, 8, 0.25)] },
  { id: 'w-at-ternary-zero', params: [f32('a')], result: 'f32', body: 'return wat(T, 0, 0) + a', tier: 'exact', weights: [ternaryTensor('T', 4, 8, 0.25)] },
  { id: 'w-at-1bit', params: [f32('a')], result: 'f32', body: 'return wat(B, 2, 5) * a', tier: 'exact', weights: [oneBitTensor('B', 4, 8, 0.5)] },
  { id: 'w-at-1bit-last', params: [f32('a')], result: 'f32', body: 'return wat(B, 3, 7) + a', tier: 'exact', weights: [oneBitTensor('B', 4, 8, 0.5)] },
  // `wdot` is four weight reads against the lanes of a `vec4`, accumulated in lane order. The vec4 has to
  // come from somewhere, and `trit_unpack` is the one producer this path can take: `v(tera)` is refused with
  // every other tera, and `wrow` needs a token parameter *and* the class's one runtime bound — a trap path,
  // not arithmetic. A trit is a `u32` slot, so it samples like any other word.
  { id: 'w-dot4', params: [trit('t')], result: 'f32', body: 'return wdot(W, 1, 2, trit_unpack(t))', tier: 'exact', weights: [tensorSpec('W', 4, 8)] },
  { id: 'w-dot4-int4', params: [trit('t')], result: 'f32', body: 'return wdot(Q, 0, 0, trit_unpack(t))', tier: 'exact', weights: [int4Tensor('Q', 4, 8, 0.5)] },
  // `wmat` returns a vec4, and a vector has to be a scalar, so it is chained into a `wdot` — which exercises
  // both ops and the register model that carries a vec4 between them. The block is (0, 0) and the outer read
  // is (0, 4), so the two do not overlap: a bug that made `wmat` return its input would be caught.
  { id: 'w-mat4', params: [trit('t')], result: 'f32', body: 'return wdot(W, 0, 4, wmat(W, 0, 0, trit_unpack(t)))', tier: 'exact', weights: [tensorSpec('W', 4, 8)] },
  { id: 'w-mat4-int4', params: [trit('t')], result: 'f32', body: 'return wdot(Q, 0, 4, wmat(Q, 0, 0, trit_unpack(t)))', tier: 'exact', weights: [int4Tensor('Q', 4, 8, 0.5)] },
  // `wrow` is the class's only runtime index, and the only op that can **trap**: a row outside the tensor is
  // refused rather than wrapped, so these vectors are as much about the refusal as about the read. The token
  // is sampled as a row index, which is why it has its own edges.
  { id: 'w-row4', params: [token('t')], result: 'f32', body: 'return wdot(W, 0, 0, wrow(W, t, 0))', tier: 'exact', weights: [tensorSpec('W', 4, 8)] },
  { id: 'w-row4-last', params: [token('t')], result: 'f32', body: 'return wdot(W, 0, 4, wrow(W, t, 4))', tier: 'exact', weights: [tensorSpec('W', 4, 8)] },

  /*
   * The classes whose builtins take a **register**. They were unexpressible until the file could carry four
   * lanes, and they are the reason the coverage table read "2 of 11" for so long: not unwritten, unwritable.
   *
   * The WASM path refuses all of them by design — a tera is not a scalar, and that lowering maps registers to
   * scalars — so these vectors are `skipped` there. That is the honest report: the GPU-shaped classes run on
   * the two paths that have registers and are refused by name on the one that does not.
   */
  { id: 'geo-fr', params: [tera('a'), tera('b')], result: 'f32', body: 'return fr(a, b)', tier: 'exact' },
  { id: 'readout-coherence', params: [tera('a')], result: 'f32', body: 'return coherence(a)', tier: 'exact' },
  { id: 'readout-entropy', params: [tera('a')], result: 'f32', body: 'return entropy(a)', tier: 'exact' },
  { id: 'readout-ri', params: [tera('a')], result: 'f32', body: 'return ri(a)', tier: 'exact' },
  { id: 'addr-chirality', params: [tera('a')], result: 'u32', body: 'return chirality(a)', tier: 'exact' },
  { id: 'addr-wellformed', params: [tera('a')], result: 'u32', body: 'return well_formed(a)', tier: 'exact' },
  // `nu` takes a **vec4** and a κ; `page` takes a **coord**. Both are registers, so both needed the same
  // format change the tera programs did — a vec4 and a coord are four lanes too.
  { id: 'cons-nu', params: [{ name: 'v', type: 'vec4', kind: 'vec4' } as const], result: 'f32', body: 'return nu(v, 0.5)', tier: 'exact' },
  { id: 'fabric-page', params: [{ name: 'c', type: 'coord', kind: 'vec4' } as const], result: 'page', body: 'return page(c)', tier: 'exact' },
  // The `duplex` class, reached the one way that does not need a *two-register* argument: `mirror` takes a
  // tera and returns one, and its opcode lives in the duplex class. A duplex **value** is `{forward, mirror}`
  // — two registers — so a program that takes or returns one still needs an argument shape this file has not
  // got; the class itself does not.
  { id: 'duplex-mirror', params: [tera('a')], result: 'f32', body: 'return coherence(mirror(a))', tier: 'exact' },
];

/** The grammar's own form for a binding, so the source in the file stays readable as Yare. */
const weightsDeclOf = (t: TensorSpec): string => `weights ${t.name}: ${t.kind}[${t.rows}, ${t.cols}] = "${t.tensor}"\n`;

/**
 * The lens a `tera` parameter is typed by. A tera is four named lanes, so the source has to name them — and
 * this is the declaration the design's own examples use, kept in one place so every program that takes a
 * register is typed the same way.
 */
const LENS_DECL = 'lens technical = (thought, energy, resonance, action)\n';

export const sourceOf = (spec: ProgramSpec): string => {
  const needsLens = spec.params.some((p) => p.type.startsWith('tera'));
  return `module conformance\n${needsLens ? LENS_DECL : ''}${(spec.weights ?? []).map(weightsDeclOf).join('')}fn f(${spec.params.map((p) => `${p.name}: ${p.type}`).join(', ')}) -> ${spec.result} {\n  ${spec.body}\n}\n`;
};

/**
 * Boundary-heavy on purpose. The population over-samples the values where two float implementations
 * actually part company — signed zero, subnormals, the largest finite double, the infinities and NaN —
 * because a uniform sample systematically under-tests exactly the cases that matter. The same
 * reasoning is in `vortex-vm/test/parity.test.ts`, and it was right there too.
 */
const F32_EDGES: readonly number[] = [
  0, -0, 1, -1, 0.5, 2, 0.1, 1 / 3, 0.9999999999999999, 5e-324, 2.2250738585072014e-308, 1e-300, 1e300, 1e308, -1e308,
  Infinity, -Infinity, NaN,
  // `exp` scales by a power of two whose exponent lands in the subnormal range only for x in about
  // [-745, -708]; without these the branch that handles it is in the file, plausible and unexercised.
  -710, -744,
];
const U32_EDGES: readonly number[] = [0, 1, 2, 7, 8, 255, 256, 65535, 65536, 0x7fffffff, 0x80000000, 0xfffffffe, 0xffffffff];
/**
 * A token is a **row index**, so it gets its own edges: small values that are inside a small tensor, the
 * first value past it, and the extremes where a `u32` read as `i32` goes negative. Sampling uniformly over
 * `u32` would test almost nothing but the bounds check, which is one of the two things `wrow` does.
 */
const TOKEN_EDGES: readonly number[] = [0, 1, 2, 3, 4, 7, 8, 15, 16, 0x7fffffff, 0x80000000, 0xffffffff];

/** A small deterministic generator, so the file is reproducible from the same seed anywhere. */
function rnd32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x9e3779b9) >>> 0;
    let z = Math.imul(s ^ (s >>> 16), 0x21f0aaad) >>> 0;
    z = Math.imul(z ^ (z >>> 15), 0x735a2d97) >>> 0;
    return (z ^ (z >>> 15)) >>> 0;
  };
}

function compiled(spec: ProgramSpec): CompiledFn {
  const r = compile(sourceOf(spec));
  if (!r.ok) throw new Error(`${spec.id} does not compile: ${r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('; ')}`);
  const fn = r.module.functions.find((x) => x.name === 'f');
  if (!fn) throw new Error(`${spec.id} compiled without a function named f.`);
  return fn;
}

/**
 * The reference machine's answer: a value, or the trap it raised.
 *
 * ## Why a non-`Trap` here is a generator bug, not a specification
 *
 * Every fault the ISA defines is a `Trap` (`vortex-vm` `machine.ts`), including a slot whose kind does
 * not match the operation. So if the reference raises anything else, the fault did not come from the
 * program — it came from the harness, and recording it would pin the file to a mistake in the generator.
 *
 * That is not hypothetical; it has already happened twice.
 *
 * 1. A weight program run without its tensors trapped with "weight slot N is not bound", and the generator
 *    recorded that as the expected answer. Fixed by binding the tensors here.
 * 2. A register-valued argument was cast to a `TeraReg` instead of being built from its four lanes, so the
 *    slot was tagged `tera` with no `theta` behind it and `frDist` threw `TypeError` — on the Machine *and*
 *    on the lowered TypeScript. Both backends agreed, so 336 vectors "passed" while asserting nothing, and
 *    four ISA classes reported coverage they did not have.
 *
 * The guard below is what turns that whole class of bug from a silently-wrong file into a failed build.
 */
function reference(fn: CompiledFn, args: readonly ArgValue[], weights: readonly WeightTensor[]): { value: Bits } | { trap: string } {
  try {
    const v = runOnMachine(fn, args as never, weights.length ? new Machine({ weights }) : new Machine());
    if (typeof v !== 'number') throw new TypeError('conformance vectors are scalar; a register result is not one.');
    return { value: encodeNumber(v) };
  } catch (e) {
    const name = e instanceof Error ? e.name : 'unknown';
    if (name !== 'Trap') {
      throw new Error(
        `${fn.name}: the reference raised ${name}, not a Trap. An ISA fault is a Trap, so this is a defect in ` +
          `the harness — an argument the generator could not marshal, or a path that bypasses the ISA — and ` +
          `recording it would pin the file to that defect.\n  args: ${JSON.stringify(args)}\n  ${String(e)}`,
      );
    }
    return { trap: name };
  }
}

export function generateConformance(samples = 48): ConformanceFile {
  const programs: ConformanceProgram[] = [];
  const vectors: ConformanceVector[] = [];
  for (const spec of CONFORMANCE_PROGRAMS) {
    const fn = compiled(spec);
    programs.push({
      id: spec.id,
      source: sourceOf(spec),
      fn: 'f',
      tier: spec.tier,
      features: featureNames(requiredFeatures(fn.program)),
      cost: programCost(fn.program),
      // Carried into the file so a backend can bind the data without re-parsing the source. Spread rather
      // than `weights: spec.weights`, so a program that reads none has no key at all instead of an
      // `undefined` one — the file is reviewed as a diff, and `undefined` is noise in a diff.
      ...(spec.weights?.length ? { weights: spec.weights } : {}),
    });
    const next = rnd32(0x9e3779b9 ^ (spec.id.charCodeAt(0) << 8) ^ (spec.id.charCodeAt(spec.id.length - 1) << 16) ^ spec.id.length);
    for (let s = 0; s < samples; s++) {
      const args = sampleArgs(spec, s, next);
      vectors.push({ id: `${spec.id}#${s}`, program: spec.id, args: encodeArgs(args), expect: reference(fn, args, tensorsOf(spec.weights, fn, spec.id)) });
    }
  }
  return { format: 'yare-conformance', version: 2, generatedBy: 'generateConformance() in packages/yare/src/conformance.ts', programs, vectors };
}

// ── Running a backend against the file ───────────────────────────────────────

/** A backend that cannot lower a vector says so; the runner reports that as `skipped`, never as a pass. */
export class NotCoveredError extends Error {}

export interface ConformanceBackend {
  readonly name: string;
  run(program: ConformanceProgram, args: readonly (number | Float64Array)[]): unknown;
}

export interface TierCounts {
  readonly passed: number;
  readonly failed: number;
  readonly skipped: number;
}

/**
 * Coverage for one opcode class.
 *
 * `vectors: 0` is the finding worth printing, and it is why this exists: the report can say
 * "2160 passed, 0 skipped" while a whole class of the ISA has never been exercised once, because a skip
 * count only measures what the file *asks*.
 *
 * `trapped` exists because `vectors` and `passed` are not enough on their own, and finding that out cost
 * 336 vectors. Seven programs took a `tera` argument, the harness cast it instead of building it, and
 * both backends raised the same `TypeError` — so those vectors *passed*, and `geometry`, `readout`,
 * `address` and `duplex` reported healthy coverage while none of it was arithmetic. A count of passes
 * cannot tell you that; a count of how many of them were the wrong kind of pass can. A class whose
 * `vectors` equals its `trapped` is covered by refusals, not by answers.
 */
export interface ClassCounts extends TierCounts {
  /** How many vectors exercise this class at all. Zero means the class is untested, not that it works. */
  readonly vectors: number;
  /** How many of those expected a trap. Subtracted from `passed`, this is real numeric coverage. */
  readonly trapped: number;
}

export interface ConformanceReport {
  readonly backend: string;
  readonly passed: number;
  readonly failed: readonly { readonly id: string; readonly why: string }[];
  readonly skipped: readonly { readonly id: string; readonly why: string }[];
  readonly byTier: Readonly<Record<Tier, TierCounts>>;
  /** Per opcode class, including the classes with no vectors at all. */
  readonly byClass: Readonly<Record<OpcodeClass, ClassCounts>>;
}

/**
 * How far apart two values may be and still count as the same, for a `tolerant` vector only. An exact
 * vector is compared by bits; this exists so that the one place a backend may honestly differ — a
 * transcendental — is *named* in the report instead of being hidden by a loose comparison everywhere.
 */
export const TOLERANCE = 1e-9;

const close = (a: number, b: number): boolean => {
  if (sameBits(a, b)) return true;
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  return Math.abs(a - b) <= TOLERANCE * Math.max(1, Math.abs(a), Math.abs(b));
};

export function runConformance(file: ConformanceFile, backend: ConformanceBackend): ConformanceReport {
  const byId = new Map(file.programs.map((p) => [p.id, p]));
  const failed: { id: string; why: string }[] = [];
  const skipped: { id: string; why: string }[] = [];
  const byTier: Record<Tier, { passed: number; failed: number; skipped: number }> = {
    exact: { passed: 0, failed: 0, skipped: 0 },
    tolerant: { passed: 0, failed: 0, skipped: 0 },
  };
  // Every class starts at zero, including the ones no program touches: a class that is absent from the
  // report reads as "fine", and that is exactly the misreading this table exists to prevent.
  const byClass = Object.fromEntries(
    OPCODE_CLASSES.map((c) => [c, { vectors: 0, passed: 0, failed: 0, skipped: 0, trapped: 0 }]),
  ) as Record<OpcodeClass, { vectors: number; passed: number; failed: number; skipped: number; trapped: number }>;

  /**
   * The classes a program's instructions live in. A program spans classes — an `osc` program reads a table
   * *and* does scalar arithmetic — so a vector counts toward every class its program uses. The question is
   * "is this class exercised at all", not "which single class owns this vector".
   */
  const classCache = new Map<string, readonly OpcodeClass[]>();
  const classesFor = (p: ConformanceProgram): readonly OpcodeClass[] => {
    const hit = classCache.get(p.id);
    if (hit) return hit;
    let list: readonly OpcodeClass[] = [];
    try {
      const set = new Set<OpcodeClass>();
      for (const i of fnFor(p).code) set.add(opcodeClass(i.insn.op));
      list = [...set].sort();
    } catch {
      // A program that will not compile contributes to no class; its vectors are reported as skipped below.
    }
    classCache.set(p.id, list);
    return list;
  };

  let passed = 0;

  for (const v of file.vectors) {
    const program = byId.get(v.program);
    if (!program) {
      skipped.push({ id: v.id, why: `the file has no program "${v.program}"` });
      continue;
    }
    const tier = program.tier;
    const classes = classesFor(program);
    const want = 'value' in v.expect ? v.expect.value : undefined;
    const trap = 'trap' in v.expect ? v.expect.trap : undefined;
    /** Record the outcome once, so every branch below is attributed and none can be forgotten. */
    const note = (outcome: 'passed' | 'failed' | 'skipped') => {
      for (const c of classes) {
        byClass[c].vectors++;
        byClass[c][outcome]++;
        // A vector that expects a trap exercises the class's refusal path only. Counting it under
        // `passed` without this would let a class report arithmetic coverage it has none of.
        if (trap !== undefined) byClass[c].trapped++;
      }
    };
    let got: unknown;
    try {
      got = backend.run(program, decodeArgs(v.args));
    } catch (e) {
      if (e instanceof NotCoveredError) {
        skipped.push({ id: v.id, why: e.message });
        byTier[tier].skipped++;
        note('skipped');
        continue;
      }
      if (trap !== undefined && e instanceof Error && e.name === trap) {
        passed++;
        byTier[tier].passed++;
        note('passed');
        continue;
      }
      const what = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
      failed.push({ id: v.id, why: `threw ${what}; the reference ${trap === undefined ? `returned ${want}` : `threw ${trap}`}` });
      byTier[tier].failed++;
      note('failed');
      continue;
    }
    if (want === undefined) {
      failed.push({ id: v.id, why: `returned ${String(got)} where the reference threw ${trap}` });
      byTier[tier].failed++;
      note('failed');
      continue;
    }
    if (typeof got !== 'number') {
      failed.push({ id: v.id, why: `returned a ${typeof got}, not a number` });
      byTier[tier].failed++;
      note('failed');
      continue;
    }
    const expected = decodeNumber(want);
    if (tier === 'exact' ? sameBits(got, expected) : close(got, expected)) {
      passed++;
      byTier[tier].passed++;
      note('passed');
    } else {
      failed.push({ id: v.id, why: `${encodeNumber(got)} is not ${want} (${tier})` });
      byTier[tier].failed++;
      note('failed');
    }
  }

  return { backend: backend.name, passed, failed, skipped, byTier, byClass };
}

export function sampleArgs(spec: ProgramSpec, sample: number, next: () => number): ArgValue[] {
  return spec.params.map((p, i) => {
    // A register-valued parameter gets four lanes, sampled from the float edges: a tera's lanes are `f32`,
    // and the edges are where two float implementations actually part company.
    if (p.kind === 'tera' || p.kind === 'vec4')
      return [0, 1, 2, 3].map((j) =>
        sample < F32_EDGES.length
          ? F32_EDGES[(sample * 7 + i * 3 + j) % F32_EDGES.length]!
          : (next() / 0x1_0000_0000) * 4 - 2,
      );
    const edges = p.kind === 'f32' ? F32_EDGES : p.kind === 'token' ? TOKEN_EDGES : U32_EDGES;
    if (sample < edges.length) return edges[(sample * 7 + i * 3) % edges.length]!;
    if (p.kind === 'f32') return (next() / 0x1_0000_0000) * 4 - 2;
    // Past the edges a token stays small: a row index drawn from all of `u32` is out of range of any real
    // tensor, so every sample would be the same vector — a trap — and the value path would go untested.
    return p.kind === 'token' ? next() % 8 : next();
  });
}


// ── The backends ─────────────────────────────────────────────────────────────

const fnCache = new Map<string, CompiledFn>();

/** Compile a program from the file, once per distinct source. */
function fnFor(p: ConformanceProgram): CompiledFn {
  const hit = fnCache.get(p.source);
  if (hit) return hit;
  const r = compile(p.source);
  if (!r.ok) throw new Error(`the conformance file's own source does not compile: ${r.diagnostics.map((d) => d.message).join('; ')}`);
  const fn = r.module.functions.find((x) => x.name === p.fn);
  if (!fn) throw new Error(`no fn ${p.fn} in the conformance source for ${p.id}.`);
  fnCache.set(p.source, fn);
  return fn;
}

/** The reference: the bytecode, on the Machine. */
/**
 * The tensors a program reads, in the order its compiled function binds them.
 *
 * Matched **by name**, not by position. A slot is "the index in `CompiledFn.weights`", and the compiler
 * decides that order; zipping the file's list to the slots positionally would work right up until the
 * compiler reordered them, and then every vector would quietly compare one tensor's values against
 * another's — the kind of failure a conformance file exists to catch, not to cause.
 *
 * A binding with no tensor in the file is an error rather than a skip: the file named a program whose data
 * it did not carry, which is a defect in the file.
 */
function tensorsOf(weights: readonly TensorSpec[] | undefined, fn: CompiledFn, what: string): readonly WeightTensor[] {
  const bindings = fn.weights ?? [];
  if (!bindings.length) return [];
  const byName = new Map((weights ?? []).map((t) => [t.name, t]));
  return bindings.map((b) => {
    const spec = byName.get(b.name);
    if (!spec) throw new Error(`the conformance file has no tensor for binding ${b.name} in program ${what}`);
    // The shape *and the kind* have to agree, and this is the only place that knows both. The source
    // declares them and the file carries the data; if they disagree, every backend would read a different
    // element for the same offset — or dequantise an `int4` tensor as if it were raw floats.
    if (spec.rows !== b.rows || spec.cols !== b.cols || spec.kind !== b.kind)
      throw new Error(
        `program ${what} declares ${b.name} as ${b.kind}[${b.rows}, ${b.cols}] but the file carries ${spec.kind}[${spec.rows}, ${spec.cols}]`,
      );
    return spec.kind === 'f32'
      ? f32Tensor(Float32Array.from(spec.data), spec.rows, spec.cols)
      : {
          kind: spec.kind,
          rows: spec.rows,
          cols: spec.cols,
          groupSize: spec.groupSize,
          scales: Float32Array.from(spec.scales),
          packed: Uint32Array.from(spec.packed),
        };
  });
}

export const machineBackend = (): ConformanceBackend => ({
  name: 'machine',
  run: (p, args) => {
    const fn = fnFor(p);
    const weights = tensorsOf(p.weights, fn, p.id);
    return runOnMachine(fn, args as never, weights.length ? new Machine({ weights }) : new Machine()) as unknown;
  },
});

/**
 * The lowered TypeScript.
 *
 * The arguments go through {@link marshalArgs}, the same normalisation the Machine's `loadArgs` uses. That
 * is not tidiness: the lowered code reads a `tera` parameter as a register (`$.frDist(a, b)` reads
 * `a.theta[0]`), so handing it four raw lanes fails — and it used to fail with the *same* `TypeError` the
 * Machine raised on its own malformed slot, which is how 336 vectors came to assert nothing while all
 * backends agreed. One marshaller means a fix to either path is a fix to both.
 */
export const loweredBackend = (): ConformanceBackend => ({
  name: 'ts',
  run: (p, args) => {
    const fn = fnFor(p);
    return (toFunction(fn, alu, tensorsOf(p.weights, fn, p.id)) as (...a: unknown[]) => unknown)(
      ...marshalArgs(fn, args as readonly HostValue[]),
    );
  },
});

/**
 * The WebAssembly lowering. It covers a subset of the ISA (`WASM_COVERED`), and a builtin it does not
 * cover is reported as `skipped` rather than passed — the coverage gap is itself the finding, and
 * `docs/yare/ROADMAP-CLI-AND-VM.md` tracks closing it.
 */
export const wasmBackend = (): ConformanceBackend => ({
  name: 'wasm',
  run: (p, args) => {
    try {
      const fn = fnFor(p);
      // A register-valued argument never reaches here: `valType` refuses a tera before the call. The cast
      // says so rather than widening the lowering's own signature, which takes scalars by design.
      return toWasmFunction(fn, tensorsOf(p.weights, fn, p.id))(...(args as number[]));
    } catch (e) {
      if (e instanceof YareWasmError) throw new NotCoveredError(e.message);
      // A WebAssembly trap is the same *verdict* as the Machine's `Trap`: the module refused rather than
      // answering. Reporting the runtime's own error name would make the two look like different findings,
      // and the runner compares names. This cannot hide a wrong lowering — a trap is only accepted when the
      // reference trapped too, and a module that traps where the reference answered is reported as failed.
      if (e instanceof WebAssembly.RuntimeError) throw Object.assign(new Error(e.message), { name: 'Trap' });
      throw e;
    }
  },
});

/** The backends by name, so a CLI flag can select one and a screen can list them. */
export const BACKENDS: Readonly<Record<string, () => ConformanceBackend>> = {
  machine: machineBackend,
  ts: loweredBackend,
  wasm: wasmBackend,
};

// ── The file on disk ─────────────────────────────────────────────────────────

export const serializeConformance = (file: ConformanceFile): string => `${JSON.stringify(file, null, 2)}\n`;

export function parseConformance(text: string): ConformanceFile {
  const v = JSON.parse(text) as ConformanceFile;
  if (v?.format !== 'yare-conformance') throw new Error('that is not a yare conformance file.');
  if (v.version !== 2) throw new Error(`conformance file version ${String(v.version)}; this build reads version 2.
A version-1 file has no weight tensors, so its weight vectors could not be bound.`);
  return v;
}

// ── A receipt for a conformance run (guides F1 and F3 together) ──────────────

/**
 * A receipt for one backend's run over the committed file.
 *
 * This is the smallest real thing F1 makes possible, and it is worth having because it is the
 * *challengeable* case: another machine runs the same file on the same backend and compares identities.
 * A float that diverges by one ulp changes the failed count, so it changes the outcome identity, so the
 * replay says `differs` — bit-exactness checked by a party that does not have to trust the producer.
 *
 * `replay: 'exact'` is a claim this receipt can keep: the outcome is the identity of the report, the
 * report is deterministic given the backend, and the same run reproduces the same identity. It carries
 * `exact` for the same reason — a receipt claiming exact replay must carry the identity it claims.
 *
 * `at` is **required**, not defaulted. This file determines a specification, so it reads no ambient clock:
 * a `Date.now()` fallback would put a wall-clock read in the middle of the one module whose job is to be
 * reproducible, and `at` is a statement about when a receipt was made — a fact the caller knows and this
 * module cannot. Every caller already passed one.
 */
export async function conformanceReceipt(
  file: ConformanceFile,
  report: ConformanceReport,
  opts: { readonly at: number },
): Promise<Receipt> {
  const id = await contentId({
    backend: report.backend,
    passed: report.passed,
    failed: report.failed.length,
    skipped: report.skipped.length,
    byTier: report.byTier,
  });
  return {
    code: await contentId(file.programs),
    inputs: await contentId(file.vectors),
    // The scalar paths read no frozen tensors; a weights-vector receipt would list them here.
    weights: [],
    outcome: { kind: 'value', id, exact: id },
    cost: file.programs.reduce((n, p) => n + p.cost, 0),
    features: [...new Set(file.programs.flatMap((p) => p.features))].sort(),
    replay: 'exact',
    backend: report.backend,
    at: opts.at,
  };
}
