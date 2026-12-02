// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Yare in the `.aamt` substrate: compiled functions as code-layer records, and
 * invocation straight from a container (design §7–8, phase 3).
 *
 * ```
 *   .yare ──compile──▶ bytecode ──encodeFn──▶ YARB record ──packModule──▶ .aamt (code layer)
 *                                                                          │
 *   call(args) ◀──toFunction── verified bytecode ◀──liftFn (verify)◀──────┘
 * ```
 *
 * ## A container carries meaning, never executable code
 *
 * The design first imagined caching the lowered TypeScript inside each record.
 * That would make opening a container equivalent to running whatever it carries.
 * So a record holds only **bytecode and a declared signature**. Loading *lifts*
 * the bytecode through the same opcode table the compiler uses (`rowByOp`) and
 * **verifies** it before anything runs:
 *
 * - every name is an identifier and not reserved, so nothing can be injected
 *   into the generated function;
 * - every opcode is known, every register in range, the program ends in HALT;
 * - register kinds are traced through every instruction from the declared
 *   parameter types (a `tera` op on an `f32` is refused, a read of an unwritten
 *   register is refused), and registers are written once — except the
 *   MOVE-then-SELECT pair, which is how a select is encoded;
 * - immediates are present exactly where an opcode takes one, and range-checked;
 * - a `token` (ADR-021) is its own kind here, not a `u32`: a token parameter may
 *   only be the row of a `W_ROW4`, and that row must be a token parameter or a
 *   literal (`CONST_U`, bounds-checked statically). A token is never copied,
 *   selected or returned, so no instruction can compute the gather's index.
 *
 * Executable code is then generated locally from fixed templates (`lower.ts`),
 * with compiler-chosen `$` names and finite numeric literals only.
 *
 * What verification cannot recover: lenses are erased in bytecode. The declared
 * signature's lenses are validated against the record's lens table, but lens
 * discipline *inside* the function is a compile-time property of the source.
 *
 * ## Record layout (`YARB` v1, little-endian)
 *
 * ```
 *   0  u8[4]  'YARB'          4  u32 version     8  u32 metaBytes
 *  12  u32    instructions   16  u32 constants  20  u32 reserved (0)
 *  24  meta (UTF-8 JSON), zero-padded to 8 bytes
 *      u32 words[instructions] · u32 pool[instructions], zero-padded to 8 bytes
 *      f64 constants[constants]
 * ```
 */

import * as alu from '@aamt/vortex-vm';
import {
  NO_IMMEDIATE,
  OPCODE,
  REGISTER_COUNT,
  decodeWord,
  accessProblem,
  rowProblem,
  type Insn,
  type Program,
} from '@aamt/vortex-vm';
import {
  CONTEXT,
  RECORD_KIND_YARE_BYTECODE,
  RECORD_KIND_YARE_INDEX,
  idHex,
  identify,
  u32le,
  type LENS,
  openContainer,
  packContainer,
  type Container,
  type LayerInput,
  type ManifoldRecordInput,
  type Sha384,
  type TreeOptions,
} from '@aamt/container';
import { CONTEXT_FIELDS, INDEX_TYPE, SCALAR_TYPES, rowByOp, type Builtin, type YType } from './builtins';
import {
  RESERVED,
  type CompiledFn,
  type CompiledModule,
  type EmittedInsn,
  type Lens,
  type WeightBinding,
} from './compile';
import { toFunction } from './lower';
import { embeddingRecords, type ModuleEmbeddings } from './embedding';

export const YARB_VERSION = 1;
const MAGIC = Uint8Array.of(0x59, 0x41, 0x52, 0x42); // 'YARB'
const HEADER = 24;
const ROWS = rowByOp();
const IDENT = /^[A-Za-z_][A-Za-z0-9_]*$/;
/** A tensor name, exactly as the Yare lexer admits one. */
const TENSOR_NAME = /^[A-Za-z0-9_.:/-]{1,256}$/;

interface Meta {
  readonly v: 1;
  readonly module: string;
  readonly name: string;
  readonly lenses: readonly Lens[];
  readonly params: readonly { name: string; type: YType; reg: number; mirrorReg?: number }[];
  readonly result: { type: YType; reg: number; mirrorReg?: number };
  readonly tera?: { lens: string; v: readonly [number, number, number, number] };
  readonly yoke?: { weight: number; frequency: number; under: string };
  /** Class 0x9 bindings by slot: what the function reads, never the weights themselves. */
  readonly weights?: readonly WeightBinding[];
  /**
   * The context fields the function declared, in order (`ctx(hour, weather)`). Carried so a function
   * lifted from a container still knows what the host must supply and what the journal must record.
   */
  readonly context?: readonly string[];
}

/** A function lifted from a container: verified, and callable. */
export interface LoadedFn extends CompiledFn {
  readonly module: string;
  readonly lenses: readonly Lens[];
  /** The record's 48-byte identity in the code layer. */
  readonly id: Uint8Array;
  /** The lowered function, generated locally from the verified bytecode. */
  readonly call: (...args: unknown[]) => unknown;
}

export class YarbError extends Error {
  constructor(message: string) {
    super(`yare substrate: ${message}`);
    this.name = 'YarbError';
  }
}

const pad8 = (n: number): number => Math.ceil(n / 8) * 8;

/** Encode one compiled function as a `YARB` record payload. Deterministic. */
export function encodeFn(mod: Pick<CompiledModule, 'name' | 'lenses'>, fn: CompiledFn): Uint8Array {
  const meta: Meta = {
    v: 1,
    module: mod.name,
    name: fn.name,
    lenses: mod.lenses.map((l) => ({ name: l.name, axes: l.axes })),
    params: fn.params.map((p) => ({
      name: p.name,
      type: p.type,
      reg: p.reg,
      ...(p.mirrorReg !== undefined ? { mirrorReg: p.mirrorReg } : {}),
    })),
    result: {
      type: fn.result.type,
      reg: fn.result.reg,
      ...(fn.result.mirrorReg !== undefined ? { mirrorReg: fn.result.mirrorReg } : {}),
    },
    ...(fn.tera ? { tera: fn.tera } : {}),
    ...(fn.yoke ? { yoke: fn.yoke } : {}),
    ...(fn.weights?.length ? { weights: fn.weights } : {}),
    ...(fn.context?.length ? { context: fn.context } : {}),
  };
  const metaBytes = new TextEncoder().encode(JSON.stringify(meta));
  const n = fn.program.words.length;
  const c = fn.program.constants.length;
  const codeAt = pad8(HEADER + metaBytes.byteLength);
  const constAt = pad8(codeAt + n * 8);
  const out = new Uint8Array(constAt + c * 8);
  const dv = new DataView(out.buffer);
  out.set(MAGIC, 0);
  dv.setUint32(4, YARB_VERSION, true);
  dv.setUint32(8, metaBytes.byteLength, true);
  dv.setUint32(12, n, true);
  dv.setUint32(16, c, true);
  out.set(metaBytes, HEADER);
  for (let i = 0; i < n; i++) {
    dv.setUint32(codeAt + i * 4, fn.program.words[i]!, true);
    dv.setUint32(codeAt + n * 4 + i * 4, fn.program.pool[i]!, true);
  }
  for (let i = 0; i < c; i++) dv.setFloat64(constAt + i * 8, fn.program.constants[i]!, true);
  return out;
}

/** Read a record's header and signature without lifting its code. */
export function readMeta(payload: Uint8Array): Meta {
  if (payload.byteLength < HEADER || !MAGIC.every((b, i) => payload[i] === b))
    throw new YarbError('not a YARB record.');
  const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  if (dv.getUint32(4, true) !== YARB_VERSION)
    throw new YarbError(`unsupported YARB version ${dv.getUint32(4, true)}.`);
  const metaBytes = dv.getUint32(8, true);
  if (HEADER + metaBytes > payload.byteLength) throw new YarbError('signature runs past the record.');
  let meta: unknown;
  try {
    meta = JSON.parse(
      new TextDecoder('utf-8', { fatal: true }).decode(payload.subarray(HEADER, HEADER + metaBytes)),
    );
  } catch (e) {
    throw new YarbError(`signature is not valid JSON: ${(e as Error).message}`);
  }
  return checkMeta(meta);
}

function checkName(s: unknown, what: string): string {
  if (typeof s !== 'string' || !IDENT.test(s) || RESERVED.has(s))
    throw new YarbError(`${what} ${JSON.stringify(s)} is not a usable identifier.`);
  return s;
}

/**
 * A parameter name: an identifier, or `ctx.<field>` for a field in the closed context vocabulary.
 *
 * The dotted form is allowed for **exactly** that shape — `ctx.hour`, never `ctx.hour = pwned()` — so
 * the rule `checkName` enforces (a record cannot name a parameter that would execute) is unchanged. It
 * is also checked against `CONTEXT_FIELDS`, so a record cannot invent a field the host has no value for.
 */
function checkParamName(s: unknown): string {
  if (typeof s === 'string' && s.startsWith('ctx.') && CONTEXT_FIELDS.has(s.slice(4))) return s;
  return checkName(s, 'parameter name');
}

function checkType(t: unknown, lenses: ReadonlySet<string>): YType {
  if (!t || typeof t !== 'object') throw new YarbError('a type is not an object.');
  const o = t as Record<string, unknown>;
  if (o.t === 'tera') {
    if (typeof o.lens !== 'string' || !lenses.has(o.lens))
      throw new YarbError(`tera lens ${JSON.stringify(o.lens)} is not in the record's lens table.`);
    return { t: 'tera', lens: o.lens };
  }
  if (o.t === 'duplex') {
    if (
      typeof o.lead !== 'string' ||
      !lenses.has(o.lead) ||
      typeof o.mirror !== 'string' ||
      !lenses.has(o.mirror)
    ) {
      throw new YarbError("duplex lenses are not in the record's lens table.");
    }
    return { t: 'duplex', lead: o.lead, mirror: o.mirror };
  }
  if (typeof o.t !== 'string' || !(SCALAR_TYPES as readonly string[]).includes(o.t))
    throw new YarbError(`unknown type ${JSON.stringify(o.t)}.`);
  return { t: o.t } as YType;
}

const isReg = (r: unknown): r is number =>
  Number.isInteger(r) && (r as number) >= 0 && (r as number) < REGISTER_COUNT;

function checkMeta(raw: unknown): Meta {
  if (!raw || typeof raw !== 'object') throw new YarbError('signature is not an object.');
  const m = raw as Record<string, unknown>;
  if (m.v !== 1) throw new YarbError('signature version is not 1.');
  if (typeof m.module !== 'string' || !/^[A-Za-z_][A-Za-z0-9_.]*$/.test(m.module))
    throw new YarbError('module name is not a dotted identifier.');
  const name = checkName(m.name, 'function name');
  if (!Array.isArray(m.lenses)) throw new YarbError('lens table missing.');
  const lenses = m.lenses.map((l: unknown) => {
    const o = (l ?? {}) as Record<string, unknown>;
    const axes = o.axes;
    if (!Array.isArray(axes) || axes.length !== 4 || new Set(axes).size !== 4)
      throw new YarbError('a lens must name four distinct axes.');
    return {
      name: checkName(o.name, 'lens name'),
      axes: axes.map((a) => checkName(a, 'axis name')) as [string, string, string, string],
    };
  });
  const lensNames = new Set(lenses.map((l) => l.name));
  if (!Array.isArray(m.params)) throw new YarbError('parameter list missing.');
  const seen = new Set<string>();
  const regs = new Set<number>();
  const params = m.params.map((p: unknown) => {
    const o = (p ?? {}) as Record<string, unknown>;
    const pname = checkParamName(o.name);
    if (seen.has(pname)) throw new YarbError(`parameter ${pname} is repeated.`);
    seen.add(pname);
    const type = checkType(o.type, lensNames);
    const own = type.t === 'duplex' ? [o.reg, o.mirrorReg] : [o.reg];
    if (type.t !== 'duplex' && o.mirrorReg !== undefined)
      throw new YarbError(`parameter ${pname} has a mirror register but is not a duplex.`);
    for (const r of own) {
      if (!isReg(r) || regs.has(r))
        throw new YarbError(`parameter ${pname} has an invalid or shared register.`);
      regs.add(r);
    }
    return {
      name: pname,
      type,
      reg: o.reg as number,
      ...(type.t === 'duplex' ? { mirrorReg: o.mirrorReg as number } : {}),
    };
  });
  const r = (m.result ?? {}) as Record<string, unknown>;
  const rtype = checkType(r.type, lensNames);
  if (!isReg(r.reg) || (rtype.t === 'duplex' ? !isReg(r.mirrorReg) : r.mirrorReg !== undefined))
    throw new YarbError('result registers are invalid.');
  const result = {
    type: rtype,
    reg: r.reg,
    ...(rtype.t === 'duplex' ? { mirrorReg: r.mirrorReg as number } : {}),
  };
  let tera: Meta['tera'];
  if (m.tera !== undefined) {
    const t = m.tera as Record<string, unknown>;
    if (
      typeof t.lens !== 'string' ||
      !lensNames.has(t.lens) ||
      !Array.isArray(t.v) ||
      t.v.length !== 4 ||
      t.v.some((x) => typeof x !== 'number' || !(x >= 0 && x <= 1))
    ) {
      throw new YarbError('@tera annotation is invalid.');
    }
    tera = { lens: t.lens, v: t.v as [number, number, number, number] };
  }
  let yoke: Meta['yoke'];
  if (m.yoke !== undefined) {
    const y = m.yoke as Record<string, unknown>;
    if (
      typeof y.weight !== 'number' ||
      typeof y.frequency !== 'number' ||
      !(y.frequency > 0) ||
      !(y.weight >= 0) ||
      y.weight / y.frequency > 1
    ) {
      throw new YarbError('yoke is invalid or not evenly yoked (WP-02).');
    }
    yoke = { weight: y.weight, frequency: y.frequency, under: checkName(y.under, 'frequency name') };
  }
  let weights: WeightBinding[] | undefined;
  if (m.weights !== undefined) {
    if (!Array.isArray(m.weights) || m.weights.length === 0 || m.weights.length > 256)
      throw new YarbError('the weights table must list 1–256 bindings.');
    weights = m.weights.map((w: unknown): WeightBinding => {
      const o = (w ?? {}) as Record<string, unknown>;
      const ok = (n: unknown): n is number =>
        Number.isInteger(n) && (n as number) >= 1 && (n as number) <= 2 ** 24;
      if (
        (o.kind !== 'int4' && o.kind !== 'ternary' && o.kind !== '1bit' && o.kind !== 'f32') ||
        !ok(o.rows) ||
        !ok(o.cols) ||
        o.rows * o.cols > 2 ** 31 ||
        typeof o.tensor !== 'string' ||
        !TENSOR_NAME.test(o.tensor)
      )
        throw new YarbError('a weights binding is invalid.');
      return {
        name: checkName(o.name, 'weights name'),
        kind: o.kind,
        rows: o.rows,
        cols: o.cols,
        tensor: o.tensor,
      };
    });
  }
  let context: string[] | undefined;
  if (m.context !== undefined) {
    if (!Array.isArray(m.context) || m.context.length === 0 || m.context.length > 8)
      throw new YarbError('a context clause names 1–8 fields.');
    context = m.context.map((f: unknown) => {
      if (typeof f !== 'string' || !CONTEXT_FIELDS.has(f))
        throw new YarbError(
          `context field ${JSON.stringify(f)} is not one of: ${[...CONTEXT_FIELDS.keys()].join(', ')}.`,
        );
      return f;
    });
    if (new Set(context).size !== context.length) throw new YarbError('a context field is named twice.');
  }
  return {
    v: 1,
    module: m.module,
    name,
    lenses,
    params,
    result,
    ...(tera ? { tera } : {}),
    ...(yoke ? { yoke } : {}),
    ...(weights ? { weights } : {}),
    ...(context ? { context } : {}),
  };
}

/**
 * A register's kind as the verifier traces it: its **Yare type** (lenses aside,
 * which bytecode erases), not merely its VM slot. A `cell`, a `page`, a `phase` and a
 * `token` all occupy a `u32` slot, and tracing only the slot let a forged record
 * turn a Meji cell into a fabric page — meaning into an address, which the checker
 * refuses in source. `lit` is a `CONST_U` literal: it may stand for any number-like
 * type the checker materialises literals into (`u32`, `phase`, `rate`, `tick`), and
 * for nothing else — never a `cell`, `trit`, `page` or `token`.
 */
type Kind = Exclude<YType['t'], 'duplex'> | 'lit';
const kindOf = (t: YType): Kind => (t.t === 'duplex' ? 'tera' : t.t);
/** The types a `CONST_U` literal may become (compile.ts `materialize`). */
const LITERAL_TYPES: ReadonlySet<Kind> = new Set<Kind>(['u32', 'phase', 'rate', 'tick', 'action']);
const fits = (have: Kind, want: Kind): boolean =>
  have === want || (have === 'lit' && LITERAL_TYPES.has(want));

/**
 * The unsigned-word types, which `lt_u` may compare.
 *
 * The same set as `builtins.ts` `U32_BACKED`, and repeated here on purpose: this file verifies
 * **untrusted** bytecode and cannot import the checker's opinion of what a type means. It re-derives the
 * rule from the encoded opcode instead, so a forged payload cannot widen an operand by naming a row.
 *
 * What is widened is the *operand*. The *result* is still recorded as `u32` below, which is the whole
 * safety property: a comparison can read an address and can never manufacture one, so a forged record
 * still cannot launder a Meji cell into a fabric page.
 */
const U32_BACKED: ReadonlySet<Kind> = new Set<Kind>([
  'u32',
  'cell',
  'trit',
  'page',
  'phase',
  'rate',
  'tick',
  'action',
  'token',
]);
/** Does `have` satisfy a declared `u32` operand for an *ordering*? */
const fitsOrdered = (have: Kind, want: Kind): boolean =>
  fits(have, want) || (want === 'u32' && U32_BACKED.has(have));

/** Lift and verify a `YARB` payload into a compiled function. Throws {@link YarbError} on anything unsound. */
export function liftFn(
  payload: Uint8Array,
): CompiledFn & { readonly module: string; readonly lenses: readonly Lens[] } {
  const meta = readMeta(payload);
  const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const n = dv.getUint32(12, true);
  const c = dv.getUint32(16, true);
  const codeAt = pad8(HEADER + dv.getUint32(8, true));
  const constAt = pad8(codeAt + n * 8);
  if (dv.getUint32(20, true) !== 0) throw new YarbError('reserved header field is not zero.');
  if (constAt + c * 8 !== payload.byteLength) throw new YarbError('record length does not match its header.');
  if (n === 0) throw new YarbError('empty program.');

  const words = new Uint32Array(n);
  const pool = new Uint32Array(n);
  const constants = new Float64Array(c);
  for (let i = 0; i < n; i++) {
    words[i] = dv.getUint32(codeAt + i * 4, true);
    pool[i] = dv.getUint32(codeAt + n * 4 + i * 4, true);
  }
  for (let i = 0; i < c; i++) {
    constants[i] = dv.getFloat64(constAt + i * 8, true);
    if (!Number.isFinite(constants[i]!)) throw new YarbError(`constant ${i} is not finite.`);
  }

  const kinds = new Map<number, Kind>();
  for (const p of meta.params) {
    kinds.set(p.reg, kindOf(p.type));
    if (p.type.t === 'duplex') kinds.set(p.mirrorReg!, 'tera');
  }
  /** Registers written by CONST_U, with their value: the only literal a gather row may be. */
  const literals = new Map<number, number>();
  const need = (r: number, k: Kind | null, at: number, what: string): Kind => {
    const have = kinds.get(r);
    if (have === undefined)
      throw new YarbError(`instruction ${at} reads r${r} before anything writes it (${what}).`);
    if (k !== null && !fits(have, k))
      throw new YarbError(`instruction ${at} (${what}) needs a ${k} in r${r}, which holds a ${have}.`);
    return have;
  };

  const code: EmittedInsn[] = [];
  for (let at = 0; at < n; at++) {
    const slot = pool[at]!;
    if (slot !== NO_IMMEDIATE && slot >= c)
      throw new YarbError(`instruction ${at} names constant ${slot}, past the pool.`);
    const i: Insn = decodeWord(words[at]!, slot === NO_IMMEDIATE ? undefined : constants[slot]);
    if (i.op === OPCODE.HALT) {
      if (at !== n - 1) throw new YarbError(`HALT at ${at} is not the last instruction.`);
      break;
    }
    if (at === n - 1) throw new YarbError('the program does not end in HALT.');
    const row: Builtin | undefined = ROWS.get(i.op);
    if (!row) throw new YarbError(`instruction ${at} has unknown opcode 0x${i.op.toString(16)}.`);

    let reads: number[];
    if (i.op === OPCODE.MOVE) {
      if (i.imm !== undefined) throw new YarbError(`instruction ${at} (MOVE) carries an immediate.`);
      reads = [i.rs1];
      const k = need(i.rs1, null, at, 'MOVE');
      if (k === 'token')
        throw new YarbError(
          `instruction ${at} copies the token in r${i.rs1}; a token is never copied or selected.`,
        );
      if (kinds.has(i.rd)) throw new YarbError(`instruction ${at} writes r${i.rd} a second time.`);
      kinds.set(i.rd, k);
    } else if (i.op === OPCODE.SELECT) {
      if (i.imm !== undefined) throw new YarbError(`instruction ${at} (SELECT) carries an immediate.`);
      const prev = code[code.length - 1];
      if (!prev || prev.insn.op !== OPCODE.MOVE || prev.insn.rd !== i.rd)
        throw new YarbError(`instruction ${at}: SELECT must follow the MOVE that initialises r${i.rd}.`);
      need(i.rs1, 'u32', at, 'SELECT condition');
      const into = kinds.get(i.rd)!;
      const arm = need(i.rs2, null, at, 'SELECT value');
      if (arm === 'token')
        throw new YarbError(
          `instruction ${at} selects the token in r${i.rs2}; a token is never copied or selected.`,
        );
      // A literal arm takes the other arm's type, as the checker materialises it.
      if (into === 'lit' && LITERAL_TYPES.has(arm)) kinds.set(i.rd, arm);
      else if (!fits(arm, into))
        throw new YarbError(
          `instruction ${at} (SELECT value) needs a ${into} in r${i.rs2}, which holds a ${arm}.`,
        );
      reads = [i.rs1, i.rs2, i.rd];
    } else if (row.params[0]?.k === 'weights') {
      // Class 0x9: rs2 names a binding, the pool holds a static offset that must fit it.
      const access = row.params[0].access;
      const binding = meta.weights?.[i.rs2];
      if (!binding)
        throw new YarbError(
          `instruction ${at} (${row.name}) reads weights slot ${i.rs2}, which is not declared.`,
        );
      if (i.imm === undefined) throw new YarbError(`instruction ${at} (${row.name}) is missing its offset.`);
      const problem = accessProblem(binding, access, i.imm);
      if (problem) throw new YarbError(`instruction ${at} (${row.name}) on ${binding.name}: ${problem}`);
      reads = [];
      if (access === 'row4') {
        // The one runtime index (ADR-021): a token parameter, or a literal that fits.
        const lit = literals.get(i.rs1);
        if (lit !== undefined) {
          const bad = rowProblem(binding, lit);
          if (bad) throw new YarbError(`instruction ${at} (${row.name}) on ${binding.name}: ${bad}`);
        } else if (need(i.rs1, null, at, row.name) !== 'token')
          throw new YarbError(
            `instruction ${at} (${row.name}) indexes with r${i.rs1}, which holds a ${kinds.get(i.rs1)}; a gather row is a token parameter or a literal.`,
          );
        reads.push(i.rs1);
      } else if (access !== 'at') {
        need(i.rs1, 'vec4', at, row.name);
        reads.push(i.rs1);
      }
      if (kinds.has(i.rd)) throw new YarbError(`instruction ${at} writes r${i.rd} a second time.`);
      kinds.set(i.rd, row.result as Kind);
    } else {
      const imm = row.params.find((p) => p.k === 'imm');
      if (imm && imm.k === 'imm') {
        if (i.imm === undefined)
          throw new YarbError(`instruction ${at} (${row.name}) is missing its immediate.`);
        const problem = imm.check(i.imm);
        if (problem) throw new YarbError(`instruction ${at} (${row.name}): ${problem}`);
      } else if (i.imm !== undefined)
        throw new YarbError(`instruction ${at} (${row.name}) carries an immediate it does not take.`);
      const operandKinds: Kind[] = [];
      for (const p of row.params) {
        if (p.k !== 'value') continue;
        if (p.type === 'duplex') operandKinds.push('tera', 'tera');
        else operandKinds.push(p.type);
      }
      // An *ordering* accepts every unsigned-word type; everything else demands an exact match. The
      // widening is keyed on the opcode rather than on the row's name, because a row name is a string a
      // payload cannot change but an opcode is the thing the verifier actually decodes — and because it
      // keeps the exception to one line instead of a general "comparisons are special" rule.
      const isOrdering = i.op === OPCODE.LT_U;
      const check = isOrdering ? fitsOrdered : fits;
      reads = operandKinds.map((k, j) => {
        const r = j === 0 ? i.rs1 : i.rs2;
        const have = kinds.get(r);
        if (have === undefined)
          throw new YarbError(`instruction ${at} reads r${r} before anything writes it (${row.name}).`);
        if (!check(have, k))
          throw new YarbError(`instruction ${at} (${row.name}) needs a ${k} in r${r}, which holds a ${have}.`);
        return r;
      });
      if (kinds.has(i.rd)) throw new YarbError(`instruction ${at} writes r${i.rd} a second time.`);
      kinds.set(
        i.rd,
        i.op === OPCODE.CONST_U
          ? 'lit'
          : row.result === 'tera' || row.result === 'tera-of-lens-arg'
            ? 'tera'
            : row.result,
      );
      if (i.op === OPCODE.CONST_U) literals.set(i.rd, i.imm!);
    }
    code.push({ insn: i, builtin: row, reads });
  }

  if (meta.result.type.t === INDEX_TYPE)
    throw new YarbError('the result is a token; no function returns one.');
  const rk: Kind = kindOf(meta.result.type);
  need(meta.result.reg, rk, n, 'result');
  if (meta.result.type.t === 'duplex') need(meta.result.mirrorReg!, 'tera', n, 'result mirror');

  // A context clause is part of the signature: the trailing parameters must be the declared fields,
  // each an f32 named `ctx.<field>`. A record that claimed otherwise would let a caller fill a
  // context register with something the function does not think it is reading.
  if (meta.context) {
    if (meta.params.length < 2 + meta.context.length)
      throw new YarbError('a context clause names more fields than the signature has parameters.');
    const first = meta.params.length - meta.context.length;
    meta.context.forEach((field, i) => {
      const p = meta.params[first + i]!;
      if (p.type.t !== 'f32' || p.name !== `ctx.${field}`)
        throw new YarbError(`context field ${field} is not the f32 parameter ctx.${field}.`);
    });
  }

  const program: Program = { words, pool, constants };
  return {
    name: meta.name,
    module: meta.module,
    lenses: meta.lenses,
    params: meta.params,
    result: meta.result,
    code,
    program,
    ...(meta.tera ? { tera: meta.tera } : {}),
    ...(meta.yoke ? { yoke: meta.yoke } : {}),
    ...(meta.weights ? { weights: meta.weights } : {}),
    ...(meta.context ? { context: meta.context } : {}),
  };
}

/** The container's lens for an `@tera` annotation: named lenses map through, anything else is `none`. */
const containerLens = (lens: string): keyof typeof LENS =>
  lens === 'wisdom' || lens === 'technical' ? lens : 'none';

/** One module of a multi-module code layer, with its embeddings if it has any. */
export interface ModuleInput {
  readonly mod: CompiledModule;
  readonly embeddings?: ModuleEmbeddings;
  /**
   * A coordinate for a function that declares no `@tera`, so it can be found by the coarse route at all. It is stored with
   * tier `reconstructed`, never `declared` (WP-34): a hit reports which it is. Absent, such a function has no coordinate
   * and `near` cannot reach it. The function's bytecode is untouched; a locator is search metadata, not meaning.
   */
  readonly locate?: (fn: CompiledModule['functions'][number]) => { readonly lens: 'wisdom' | 'technical'; readonly v: readonly [number, number, number, number] } | undefined;
}

/**
 * A code layer holding every function of `mod`, each located in thought-space by
 * its `@tera`. Given the hash port, it also carries a name index (one record:
 * `[{ module, name, id }]`), so `loadFunction` finds a function without parsing
 * every signature. A record's id is computed exactly as the container computes it.
 *
 * Given `embeddings` (which need the hash port, because each one names its function's
 * record id), it also carries one `YAEM` record per embedded function (ADR-020).
 */
export function codeLayer(mod: CompiledModule, sha384?: Sha384, embeddings?: ModuleEmbeddings): LayerInput {
  return codeLayerOf([{ mod, ...(embeddings ? { embeddings } : {}) }], sha384);
}

/**
 * One code layer for several modules (ADR-028): every module's functions, one shared name index, and each module's
 * embeddings. A container has a single code layer, so a library of modules lives in one. For a single module this is
 * byte-for-byte {@link codeLayer}. Two modules may not share a name (the index and `loadFunction(…, module)` key on it).
 */
export function codeLayerOf(modules: readonly ModuleInput[], sha384?: Sha384): LayerInput {
  const names = new Set<string>();
  for (const { mod } of modules) {
    if (names.has(mod.name)) throw new YarbError(`two modules are both named ${mod.name}.`);
    names.add(mod.name);
  }
  const records: ManifoldRecordInput[] = [];
  const entries: { module: string; name: string; id: string }[] = [];
  const embeddingRecs: ManifoldRecordInput[] = [];
  for (const { mod, embeddings, locate } of modules) {
    const own = mod.functions.map((fn): ManifoldRecordInput => {
      const assumed = !fn.tera ? locate?.(fn) : undefined;
      return {
        kind: RECORD_KIND_YARE_BYTECODE,
        payload: encodeFn(mod, fn),
        ...(fn.tera
          ? { tera: fn.tera.v, lens: containerLens(fn.tera.lens), tier: 'declared' as const }
          : assumed
            ? { tera: assumed.v, lens: containerLens(assumed.lens), tier: 'reconstructed' as const }
            : {}),
      };
    });
    records.push(...own);
    if (sha384) {
      own.forEach((r, i) =>
        entries.push({
          module: mod.name,
          name: mod.functions[i]!.name,
          id: idHex(identify(sha384, CONTEXT.code, [u32le(RECORD_KIND_YARE_BYTECODE), r.payload])),
        }),
      );
    }
    if (embeddings) {
      if (!sha384) throw new YarbError('embeddings name their function by record id, which needs the hash port.');
      embeddingRecs.push(...embeddingRecords(mod, own.map((r) => r.payload), embeddings, sha384));
    }
  }
  if (sha384) {
    // By name, then module: for one module that is the order it always had.
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : a.module < b.module ? -1 : a.module > b.module ? 1 : 0));
    records.push({ kind: RECORD_KIND_YARE_INDEX, payload: new TextEncoder().encode(JSON.stringify(entries)) });
  }
  records.push(...embeddingRecs);
  return { kind: 'code', records };
}

/** Options for {@link packModule}. */
export interface PackOptions {
  /** Per-function embeddings to store beside the bytecode (`embedModule`, ADR-020). */
  readonly embeddings?: ModuleEmbeddings;
  /**
   * Also write WP-23's adaptive Meji tree over the functions' `@tera` points (container v1.3,
   * ADR-023): `near` then reads far fewer records when functions cluster. Off by default, and a
   * pack without it is byte-identical to before.
   */
  readonly treeIndex?: boolean | TreeOptions;
}

/** Pack a compiled module into a container (plus any other layers), with its name index. */
export function packModule(
  mod: CompiledModule,
  sha384: Sha384,
  others: readonly LayerInput[] = [],
  options: PackOptions = {},
): Uint8Array {
  const code = codeLayer(mod, sha384, options.embeddings);
  const layer = options.treeIndex ? ({ ...code, treeIndex: options.treeIndex } as LayerInput) : code;
  return packContainer({ layers: [layer, ...others] }, sha384);
}

/** Pack several modules into one container (see {@link codeLayerOf}), with the same options as {@link packModule}. */
export function packModules(
  modules: readonly ModuleInput[],
  sha384: Sha384,
  others: readonly LayerInput[] = [],
  options: Pick<PackOptions, 'treeIndex'> = {},
): Uint8Array {
  const code = codeLayerOf(modules, sha384);
  const layer = options.treeIndex ? ({ ...code, treeIndex: options.treeIndex } as LayerInput) : code;
  return packContainer({ layers: [layer, ...others] }, sha384);
}

/** Lift, verify and lower every Yare function in a container's code layer. */
export function loadFunctions(container: Container): LoadedFn[] {
  const layer = container.layer('code');
  if (!layer) return [];
  const out: LoadedFn[] = [];
  for (const r of layer.records()) {
    if (r.kind !== RECORD_KIND_YARE_BYTECODE) continue;
    const fn = liftFn(r.payload);
    out.push({ ...fn, id: r.id, call: toFunction(fn, alu) });
  }
  return out;
}

type IndexEntry = { readonly module: string; readonly name: string; readonly id: string };
/** Parsed name indexes, per opened code layer. */
const indexes = new WeakMap<object, readonly IndexEntry[] | null>();

function nameIndex(layer: NonNullable<ReturnType<Container['layer']>>): readonly IndexEntry[] | null {
  if (indexes.has(layer)) return indexes.get(layer)!;
  let found: readonly IndexEntry[] | null = null;
  for (let i = 0; i < layer.count; i++) {
    const r = layer.record(i);
    if (r.kind !== RECORD_KIND_YARE_INDEX) continue;
    try {
      const parsed: unknown = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(r.payload));
      if (Array.isArray(parsed)) found = parsed as IndexEntry[];
    } catch {
      found = null; // an unreadable index is ignored; lookup falls back to scanning
    }
    break;
  }
  indexes.set(layer, found);
  return found;
}

/**
 * Find one function by name (and module, when names repeat) and lift only that
 * one. Uses the code layer's name index when present — one JSON parse, then a
 * binary search by id — and otherwise reads signatures without lifting the rest.
 * The index is never trusted on its own: the function it points to is verified,
 * and its declared name and module must match the request.
 */
export function loadFunction(container: Container, name: string, module?: string): LoadedFn {
  const layer = container.layer('code');
  const label = `${module ? `${module}.` : ''}${name}`;
  if (!layer) throw new YarbError(`no function ${label} in this container.`);
  const index = nameIndex(layer);
  if (index) {
    const hits = index.filter((e) => e.name === name && (module === undefined || e.module === module));
    if (hits.length > 1) throw new YarbError(`${name} is defined in more than one module; pass the module.`);
    if (hits.length === 0) throw new YarbError(`no function ${label} in this container.`);
    const r = /^[0-9a-f]{96}$/.test(hits[0]!.id) ? layer.get(hexBytes(hits[0]!.id)) : undefined;
    if (!r || r.kind !== RECORD_KIND_YARE_BYTECODE)
      throw new YarbError(`the name index points ${label} at a record that is not there.`);
    const fn = liftFn(r.payload);
    if (fn.name !== name || (module !== undefined && fn.module !== module)) {
      throw new YarbError(`the name index points ${label} at ${fn.module}.${fn.name}; refusing it.`);
    }
    return { ...fn, id: r.id, call: toFunction(fn, alu) };
  }
  const hits = [...layer.records()].filter((r) => {
    if (r.kind !== RECORD_KIND_YARE_BYTECODE) return false;
    const m = readMeta(r.payload);
    return m.name === name && (module === undefined || m.module === module);
  });
  if (hits.length === 0) throw new YarbError(`no function ${label} in this container.`);
  if (hits.length > 1) throw new YarbError(`${name} is defined in more than one module; pass the module.`);
  const fn = liftFn(hits[0]!.payload);
  return { ...fn, id: hits[0]!.id, call: toFunction(fn, alu) };
}

function hexBytes(s: string): Uint8Array {
  const out = new Uint8Array(s.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(s.slice(i * 2, i * 2 + 2), 16);
  return out;
}

/**
 * Lift one function by its 48-byte record identity. A journal that records which
 * code ran stores this id, so a replay re-executes exactly that bytecode.
 */
export function loadFunctionById(container: Container, id: Uint8Array): LoadedFn {
  const r = container.layer('code')?.get(id);
  if (!r || r.kind !== RECORD_KIND_YARE_BYTECODE)
    throw new YarbError('no Yare function with that identity in this container.');
  const fn = liftFn(r.payload);
  return { ...fn, id: r.id, call: toFunction(fn, alu) };
}

/** Open container bytes and call a function by name: the whole path, substrate → verified bytecode → lowered code. */
export function invoke(bytes: Uint8Array, name: string, args: readonly unknown[], module?: string): unknown {
  return loadFunction(openContainer(bytes), name, module).call(...args);
}
