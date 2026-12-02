// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The WebAssembly lowering: compiled Yare → one WASM function, bit-identical to
 * the reference Machine (design §12, phase 5).
 *
 * ## Why this backend can be exact
 *
 * WebAssembly's `f64` arithmetic is IEEE-754 binary64 with round-to-nearest, the
 * same as JavaScript's, and its `i32` arithmetic wraps mod 2³² as the VM's phase
 * does. So, unlike the GPU (f32 only, ADR-011), every covered result is held to
 * `Object.is` against the Machine, not to a tolerance:
 *
 * - `advance` is `i32.add`, `phase_at` is `i32.mul` — `Math.imul` exactly;
 * - `sector(p, n)` is `(u64(p) · n) >> 32`: equal to the VM's `⌊p·n / 2³²⌋`
 *   because `p·n < 2⁴⁸` is exact in f64 and dividing by a power of two is exact;
 * - `osc` reads the VM's own sine table and interpolates in the VM's order,
 *   `a + (b − a) · frac`;
 * - `min` / `max` are `f64.min` / `f64.max`, which agree with `Math.min` /
 *   `Math.max` on NaN and on −0.
 *
 * ## Coverage is explicit
 *
 * {@link WASM_COVERED} lists the builtins that lower: the scalar and time
 * classes. Parameters and results must be scalars (f32 → `f64`; u32, phase,
 * rate, tick, cell, trit → `i32`), so a call passes plain numbers and nothing
 * is copied into linear memory. Class 0x9 (weights, including the `wrow` gather
 * and its `token` type) is not covered. Anything else is refused by name, never
 * approximated: TERA geometry would need registers in memory, which is where
 * the GPU path found its boundary cost (ADR-011/014).
 *
 * The sine table is **imported** as a shared memory rather than embedded, so a
 * module stays a few hundred bytes — Chromium refuses synchronous compilation of
 * modules over 4 KB on the main thread, and this keeps `new WebAssembly.Module`
 * usable in an Electron renderer.
 */

import { EXP_TABLE_SIZE, expTable, sinTurnTable, PER_WORD, type WeightKind, type WeightTensor } from '@aamt/vortex-vm';
import { slotKind } from './builtins';
import type { CompiledFn } from './compile';

export class YareWasmError extends Error {
  constructor(message: string) {
    super(`yare wasm: ${message}`);
    this.name = 'YareWasmError';
  }
}

export const WASM_COVERED: ReadonlySet<string> = new Set([
  '$const_f',
  '$const_u',
  '$add',
  '$sub',
  '$mul',
  '$div',
  '$move',
  '$select',
  'lt',
  // `i32.lt_u`, not `i32.lt_s`: an address, a Meji cell and a `CHIRALITY` bias all live above 2^31, and a
  // signed compare would order them backwards. This is the one place in the lowering where getting the
  // signedness wrong is silent — every lane still comes out as 0 or 1.
  'lt_u',
  'min',
  'max',
  'advance',
  'phase_at',
  'sector',
  'osc',
  // The three math read-outs with no table behind them: `floor` and `sqrt` are the hardware
  // instruction and exact by IEEE 754, and `rand` is `u32` arithmetic throughout, so all three are
  // bit-identical here by construction rather than by tolerance.
  'floor',
  'sqrt',
  'rand',
  // `exp` reads the same imported memory as `osc`, at its own offset: a host `exp` agrees to about
  // fifteen digits and is therefore a different number.
  'exp',
  // Class 0x9, the weight read-outs. `wat` is a load or a dequantisation; `wdot` is four of those against
  // the lanes of a `vec4` register. The vec4 has to come from somewhere, and the one producer this path can
  // take is `trit_unpack`, below — `v(tera)` is refused with every other tera, and `wrow` needs a token
  // parameter *and* the one runtime bound in class 0x9, which is a trap path rather than arithmetic.
  'wat',
  'wdot',
  'wmat',
  'wrow',
  'trit_unpack',
]);

const I32 = 0x7f;
const I64 = 0x7e;
const F64 = 0x7c;
type ValType = typeof I32 | typeof I64 | typeof F64;

const OP = {
  end: 0x0b,
  unreachable: 0x00,
  if: 0x04,
  voidBlock: 0x40,
  i32LtS: 0x48,
  i32LtU: 0x49,
  i32GeS: 0x4e,
  i32Or: 0x72,
  select: 0x1b,
  localGet: 0x20,
  localSet: 0x21,
  localTee: 0x22,
  f64Load: 0x2b,
  f32Load: 0x2a,
  i32Load: 0x28,
  i32Sub: 0x6b,
  i32Eq: 0x46,
  f64Neg: 0x9a,
  f64PromoteF32: 0xbb,
  f64ConvertI32S: 0xb7,
  i32Const: 0x41,
  i64Const: 0x42,
  f64Const: 0x44,
  i64LtS: 0x53,
  f64Eq: 0x61,
  f64Ne: 0x62,
  f64Lt: 0x63,
  f64Le: 0x65,
  f64Ge: 0x66,
  i32Add: 0x6a,
  i32Mul: 0x6c,
  i32And: 0x71,
  i32Xor: 0x73,
  i32Shl: 0x74,
  i32ShrU: 0x76,
  i64Add: 0x7c,
  i64Mul: 0x7e,
  i64Shl: 0x86,
  i64ShrU: 0x88,
  f64Floor: 0x9c,
  f64Sqrt: 0x9f,
  f64Add: 0xa0,
  f64Sub: 0xa1,
  f64Mul: 0xa2,
  f64Div: 0xa3,
  f64Min: 0xa4,
  f64Max: 0xa5,
  i32WrapI64: 0xa7,
  i64ExtendI32U: 0xad,
  f64ConvertI32U: 0xb8,
  f64ReinterpretI64: 0xbf,
} as const;

/**
 * The `0xFC`-prefixed conversions, which are two bytes and so cannot be a single entry in `OP`.
 *
 * Saturation rather than trapping is the point: `exp` has to run its general path for a NaN or an
 * infinity so that the special case can be *selected* afterwards, and `i32.trunc_f64_s` would trap
 * before the selection ever happened.
 */
const TRUNC_SAT_I32_F64_S = [0xfc, 0x02] as const;
const TRUNC_SAT_I64_F64_S = [0xfc, 0x06] as const;

const uleb = (n: number): number[] => {
  const out: number[] = [];
  do {
    let b = n & 0x7f;
    n = Math.floor(n / 128);
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
};
const sleb = (v: bigint): number[] => {
  const out: number[] = [];
  for (;;) {
    const b = Number(v & 0x7fn);
    v >>= 7n;
    if ((v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0)) {
      out.push(b);
      return out;
    }
    out.push(b | 0x80);
  }
};
const f64Bytes = (v: number): number[] => {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setFloat64(0, v, true);
  return [...b];
};
const str = (s: string): number[] => [...uleb(s.length), ...new TextEncoder().encode(s)];
const vec = (items: readonly number[][]): number[] => [...uleb(items.length), ...items.flat()];
const section = (id: number, body: number[]): number[] => [id, ...uleb(body.length), ...body];

/** `osc`'s table index: the top 13 phase bits (vortex-vm `dsinTurn`). */
const TRIG_BITS = 13;
const FRAC_BITS = 32 - TRIG_BITS;

/**
 * Where each read-out table sits in the imported memory, in bytes, because a WASM load takes a byte
 * address. One memory holds both: the MVP allows a module a single memory, so a second table is an
 * offset rather than a second import — and both tables are read-only after instantiation, which is
 * what makes a shared memory safe here at all.
 */
const SIN_OFFSET = 0;
const SIN_BYTES = ((1 << TRIG_BITS) + 1) * 8;
const EXP_OFFSET = SIN_BYTES;

/** The interpolation divisor, derived from the table's own length so the two cannot disagree. */
const EXP_SIZE = EXP_TABLE_SIZE - 1;

/**
 * Where the weights region begins, in bytes: immediately after the two read-out tables.
 *
 * The tensors go in the *same* memory as the tables rather than a second one, because the MVP gives a
 * module exactly one — and it is the memory the **host** creates and imports, so a program with tensors
 * gets a host-sized memory holding both rather than a module that carries its own data.
 */
const WEIGHTS_BASE = EXP_OFFSET + EXP_TABLE_SIZE * 8;

/** Where one binding's data sits, and what reading a value out of it takes. */
interface WeightLayout {
  readonly kind: WeightKind;
  /** Byte address of the `f32` data, or of the group scales for a packed kind. */
  readonly scales: number;
  /** Byte address of the packed words. `f32` has none, and this is unused. */
  readonly packed: number;
  readonly groupSize: number;
  /** The row stride, which `wmat` needs: its four rows are four `wdot`s apart by this many weights. */
  readonly cols: number;
  /** The tensor's rows, which `wrow`'s bounds check needs. */
  readonly rows: number;
}

const align8 = (n: number): number => Math.ceil(n / 8) * 8;

/**
 * The byte address of each tensor's data, in slot order, and where the region ends.
 *
 * A packed tensor is **two** regions — its group scales and its words — and both are aligned because every
 * load out of them is a `f32` or an `i32`. An `f32` tensor is one region.
 *
 * The layout comes from the **tensors**, not from the source's bindings, because a binding does not carry
 * the group size: the quantisation group is a property of the frozen tensor, and the source only names the
 * shape. That is also why the lowering needs the tensors and not just the function.
 */
function weightLayout(weights: readonly WeightTensor[]): { entries: WeightLayout[]; end: number } {
  const entries: WeightLayout[] = [];
  let at = WEIGHTS_BASE;
  for (const w of weights) {
    const n = w.rows * w.cols;
    at = align8(at);
    if (w.kind === 'f32') {
      entries.push({ kind: 'f32', scales: at, packed: 0, groupSize: 0, cols: w.cols, rows: w.rows });
      at += n * 4;
      continue;
    }
    const groups = Math.ceil(n / w.groupSize);
    const packed = align8(at + groups * 4);
    entries.push({ kind: w.kind, scales: at, packed, groupSize: w.groupSize, cols: w.cols, rows: w.rows });
    at = packed + Math.ceil(n / PER_WORD[w.kind]) * 4;
  }
  return { entries, end: at };
}

/** The pages a memory holding the tables and these tensors needs. */
const pagesFor = (end: number): number => Math.max(TABLE_PAGES, Math.ceil(end / 65536));

/** The import a module that uses `osc` or `exp` needs: `{ yare: { tables: memory } }`. */
export const WASM_TABLES_IMPORT = { module: 'yare', field: 'tables' } as const;

/** A lowered function: the module bytes and how to call it. */
export interface WasmLowering {
  readonly bytes: Uint8Array;
  /** Does it import the read-out tables (`osc`'s sine, `exp`'s exponential)? */
  readonly usesTables: boolean;
  /** The pages the imported memory must have: the tables, plus any weights region after them. */
  readonly pages: number;
  readonly params: readonly ValType[];
  readonly result: ValType;
}

function valType(t: CompiledFn['params'][number]['type'], what: string): ValType {
  if (t.t === 'tera' || t.t === 'duplex')
    throw new YareWasmError(`${what} is a ${t.t}; the WASM path takes scalars only.`);
  // A token's one consumer, `wrow` (class 0x9), is lowered: the row is an `i32`, checked against the
  // tensor's rows and trapped where the Machine traps. It is the class's only runtime index (ADR-021).
  if (t.t === 'token') return I32;
  const k = slotKind(t);
  if (k === 'f32') return F64;
  if (k === 'u32') return I32;
  throw new YareWasmError(`${what} is a ${t.t}; the WASM path takes scalars only.`);
}

/** Why this function cannot run on the WASM path, or `null` when it can. */
export function wasmRefusal(fn: CompiledFn): string | null {
  // Stated here rather than in the caller, because these are the lowering's own rules and a caller that
  // guessed at them would drift. `lowerToWasm` raises the same refusals as `YareWasmError`; this asks the
  // question without building anything, so a host can choose a backend *before* it has committed to one.
  const uncovered = [...new Set(fn.code.map((c) => c.builtin.name).filter((n) => !WASM_COVERED.has(n)))];
  if (uncovered.length) return `uses ${uncovered.join(', ')}, which the WASM lowering does not cover`;
  for (const p of fn.params) {
    try {
      valType(p.type, `parameter ${p.name}`);
    } catch (e) {
      return (e as Error).message;
    }
  }
  try {
    valType(fn.result.type, 'the result');
  } catch (e) {
    return (e as Error).message;
  }
  // `wrow` is lowered, but it is the one runtime index in the ISA (ADR-021) and it needs bound tensors.
  // A function that reads weights is left to the reference Machine, which is where the bind-fee
  // accounting, the row bounds check and the `weightAt` semantics are already proved to agree.
  if (fn.weights?.length) return `reads ${fn.weights.length} frozen weight tensor(s)`;
  return null;
}

/** Whether `fn` can be lowered, and so run, on the WASM path. */
export function wasmEligible(fn: CompiledFn): boolean {
  return wasmRefusal(fn) === null;
}

/** Lower `fn` to a WebAssembly module exporting `run`. Refuses uncovered builtins by name. */
export function lowerToWasm(fn: CompiledFn, weights: readonly WeightTensor[] = []): WasmLowering {
  const uncovered = [...new Set(fn.code.map((c) => c.builtin.name).filter((n) => !WASM_COVERED.has(n)))];
  if (uncovered.length)
    throw new YareWasmError(
      `${fn.name} uses ${uncovered.join(', ')}, which the WASM lowering does not cover.`,
    );
  const params = fn.params.map((p) => valType(p.type, `parameter ${p.name}`));
  const result = valType(fn.result.type, 'the result');

  // Registers → locals: parameters first (WASM's own numbering), then one local per written register.
  const local = new Map<number, number>();
  const kind = new Map<number, ValType>();
  fn.params.forEach((p, i) => {
    local.set(p.reg, i);
    kind.set(p.reg, params[i]!);
  });
  const declared: ValType[] = [];
  const declare = (t: ValType): number => declared.push(t) - 1 + params.length;
  /**
   * A `vec4` register is **four `f64` locals side by side**: this lowering's registers are scalars, and four
   * of them in a row is what a lane is. Lane 3 is left at `0` by a three-lane producer, which is exactly what
   * `weightDot4` reads for an absent lane (`x[j] ?? 0`) — so the two agree without either knowing.
   */
  const lanes = new Map<number, readonly number[]>();
  for (const { insn: i, builtin } of fn.code) {
    if (local.has(i.rd)) continue; // SELECT writes the register its MOVE declared
    if (builtin.result === 'vec4') {
      lanes.set(i.rd, [declare(F64), declare(F64), declare(F64), declare(F64)]);
      continue;
    }
    const t: ValType = builtin.name === '$move' ? kind.get(i.rs1)! : builtin.result === 'f32' ? F64 : I32; // every other covered result is a u32-slot type
    local.set(i.rd, declare(t));
    kind.set(i.rd, t);
  }
  const names = new Set(fn.code.map((c) => c.builtin.name));
  // A weight read-out needs the same imported memory as the tables, with the tensors laid out after them.
  const layout = weightLayout(weights).entries;
  const pages = pagesFor(weightLayout(weights).end);
  /** Both tables live in one imported memory, so either read-out means the module needs the import. */
  const usesTables = names.has('osc') || names.has('exp') || layout.length > 0;
  const tmpAddr = names.has('osc') ? declare(I32) : -1;
  const tmpA = names.has('osc') ? declare(F64) : -1;
  // `trit_unpack` reads the packed word twice — once for the polarity and once for the two Q15 halves.
  const tmpRaw = names.has('trit_unpack') ? declare(I32) : -1;
  // `wrow` reads its row twice: once to check it and once to address with it.
  const tmpRow = names.has('wrow') ? declare(I32) : -1;
  // `rand` is a hash chain, so each step reads the running value twice: one temp holds it.
  const tmpH = names.has('rand') ? declare(I32) : -1;
  // `exp` reduces an argument, looks it up and scales by a power of two; these hold the pieces.
  const tmpX = names.has('exp') ? declare(F64) : -1;
  const tmpT = names.has('exp') ? declare(F64) : -1;
  const tmpK = names.has('exp') ? declare(F64) : -1;
  const tmpP = names.has('exp') ? declare(F64) : -1;
  const tmpI = names.has('exp') ? declare(I32) : -1;
  const tmpJ = names.has('exp') ? declare(I64) : -1;

  const body: number[] = [];
  const get = (r: number) => body.push(OP.localGet, ...uleb(local.get(r)!));
  const set = (r: number) => body.push(OP.localSet, ...uleb(local.get(r)!));

  /**
   * Push one dequantised weight, exactly as `weightAt` computes it.
   *
   * The addressing is compile-time throughout: the binding is a *slot* and the position is a pool
   * immediate, so the word, the shift and the group's scale index are all constants — no runtime value
   * chooses which weight is read (ADR-015). That is why no bounds check is emitted: `accessProblem` settled
   * the offset when the program was compiled.
   */
  const pushWeight = (L: WeightLayout, off: number): void => {
    if (L.kind === 'f32') {
      body.push(OP.i32Const, ...sleb(BigInt(L.scales + off * 4)), OP.f32Load, 2, 0, OP.f64PromoteF32);
      return;
    }
    // The packed kinds: extract the bits, then turn them into a value. The convention is `weights.ts`'s own
    // — `PER_WORD` weights per `u32`, `32 / PER_WORD` bits each, and the scale is the group's.
    const perWord = PER_WORD[L.kind];
    const bitsPer = 32 / perWord;
    const word = L.packed + Math.floor(off / perWord) * 4;
    const shift = (off % perWord) * bitsPer;
    const scale = L.scales + Math.floor(off / L.groupSize) * 4;
    const mask = (1 << bitsPer) - 1;
    const pushBits = () =>
      body.push(
        OP.i32Const, ...sleb(BigInt(word)), OP.i32Load, 2, 0,
        OP.i32Const, ...sleb(BigInt(shift)), OP.i32ShrU,
        OP.i32Const, ...sleb(BigInt(mask)), OP.i32And,
      );
    const pushScale = () => body.push(OP.i32Const, ...sleb(BigInt(scale)), OP.f32Load, 2, 0, OP.f64PromoteF32);
    if (L.kind === 'int4') {
      // Biased by 8, so the nibble is a non-negative integer: `(bits - 8) · scale`.
      pushBits();
      body.push(OP.i32Const, ...sleb(8n), OP.i32Sub, OP.f64ConvertI32S);
      pushScale();
      body.push(OP.f64Mul);
      return;
    }
    if (L.kind === '1bit') {
      // `bit ? scale : -scale`. One bit has no third value, so a plain select is enough.
      pushScale();
      pushScale();
      body.push(OP.f64Neg);
      pushBits();
      body.push(OP.select);
      return;
    }
    // `ternary`: `bits === 3 ? -scale : bits === 1 ? scale : 0`. Two bits encode three values plus a
    // redundant one, and the redundant encoding is 0 — which is why this needs a select *inside* a select
    // rather than one comparison.
    pushScale();
    body.push(OP.f64Neg);
    pushScale();
    body.push(OP.f64Const, ...f64Bytes(0));
    pushBits();
    body.push(OP.i32Const, ...sleb(1n), OP.i32Eq, OP.select);
    pushBits();
    body.push(OP.i32Const, ...sleb(3n), OP.i32Eq, OP.select);
  };
  for (const { insn: i, builtin } of fn.code) {
    switch (builtin.name) {
      case '$const_f':
        body.push(OP.f64Const, ...f64Bytes(i.imm!));
        break;
      case '$const_u':
        body.push(OP.i32Const, ...sleb(BigInt(i.imm! | 0)));
        break;
      case '$move':
        get(i.rs1);
        break;
      case '$select':
        // Two-address, as the VM: rd keeps its value unless the condition is non-zero.
        get(i.rs2);
        get(i.rd);
        get(i.rs1);
        body.push(OP.select);
        break;
      case 'advance':
      case 'phase_at':
        get(i.rs1);
        get(i.rs2);
        body.push(builtin.name === 'advance' ? OP.i32Add : OP.i32Mul);
        break;
      case 'sector':
        get(i.rs1);
        body.push(OP.i64ExtendI32U, OP.i64Const, ...sleb(BigInt(i.imm!)), OP.i64Mul);
        body.push(OP.i64Const, ...sleb(32n), OP.i64ShrU, OP.i32WrapI64);
        break;
      case 'osc':
        // a = T[i], b = T[i + 1], frac = (p & (2¹⁹ − 1)) / 2¹⁹; a + (b − a) · frac.
        get(i.rs1);
        body.push(OP.i32Const, ...sleb(BigInt(FRAC_BITS)), OP.i32ShrU, OP.i32Const, ...sleb(3n), OP.i32Shl);
        body.push(OP.localTee, ...uleb(tmpAddr), OP.f64Load, 3, 0, OP.localTee, ...uleb(tmpA));
        body.push(OP.localGet, ...uleb(tmpAddr), OP.f64Load, 3, 8, OP.localGet, ...uleb(tmpA), OP.f64Sub);
        get(i.rs1);
        body.push(OP.i32Const, ...sleb(BigInt((1 << FRAC_BITS) - 1)), OP.i32And, OP.f64ConvertI32U);
        body.push(OP.f64Const, ...f64Bytes(2 ** FRAC_BITS), OP.f64Div, OP.f64Mul, OP.f64Add);
        break;
      case 'wat': {
        const L = layout[i.rs2];
        if (!L) throw new YareWasmError(`weight slot ${i.rs2} is not bound (${layout.length} tensor(s) bound).`);
        pushWeight(L, i.imm ?? 0);
        break;
      }
      case 'wdot': {
        // `sum_j w(off + j) . x_j`, accumulated in lane order — `weightDot4`'s own order, because
        // floating-point addition is not associative and the conformance file compares bits.
        const L = layout[i.rs2];
        if (!L) throw new YareWasmError(`weight slot ${i.rs2} is not bound (${layout.length} tensor(s) bound).`);
        const ls = lanes.get(i.rs1);
        if (!ls) throw new YareWasmError('wdot takes a vec4 register, and the one it was given is not one.');
        for (let j = 0; j < 4; j++) {
          pushWeight(L, (i.imm ?? 0) + j);
          body.push(OP.localGet, ...uleb(ls[j]!), OP.f64Mul);
          if (j > 0) body.push(OP.f64Add);
        }
        break;
      }
      case 'wmat': {
        // The 4x4 block times `x`: lane `i` is row `i`'s `wdot`, so this is four of those at a stride of
        // `cols`. The result is a vec4, which is four locals — and `wmat` is why the register model had to
        // change: it takes a vec4 *and* returns one.
        const L = layout[i.rs2];
        if (!L) throw new YareWasmError(`weight slot ${i.rs2} is not bound (${layout.length} tensor(s) bound).`);
        const from = lanes.get(i.rs1);
        const into = lanes.get(i.rd);
        if (!from || !into) throw new YareWasmError('wmat takes a vec4 and returns one, and the registers it was given are not.');
        for (let row = 0; row < 4; row++) {
          for (let j = 0; j < 4; j++) {
            pushWeight(L, (i.imm ?? 0) + row * L.cols + j);
            body.push(OP.localGet, ...uleb(from[j]!), OP.f64Mul);
            if (j > 0) body.push(OP.f64Add);
          }
          body.push(OP.localSet, ...uleb(into[row]!));
        }
        break;
      }
      case 'wrow': {
        // The **only runtime index in class 0x9** (ADR-021): the row comes from a `token` register, is
        // checked against the tensor's rows, and the module traps where the Machine traps.
        //
        // This is the one place a weight read-out is not a compile-time address, which is why it is the last
        // one lowered — a trap path and a computed address, rather than one more piece of arithmetic.
        const L = layout[i.rs2];
        if (!L) throw new YareWasmError(`weight slot ${i.rs2} is not bound (${layout.length} tensor(s) bound).`);
        if (L.kind !== 'f32')
          throw new YareWasmError('wrow reads f32 rows only; a packed row would need the packing arithmetic at a computed address.');
        const into = lanes.get(i.rd);
        if (!into) throw new YareWasmError('wrow returns a vec4, and the register it was given is not one.');
        const col = i.imm ?? 0;
        get(i.rs1);
        body.push(OP.localSet, ...uleb(tmpRow));
        // `row < 0 || row >= rows` traps. A `u32` at or above 2^31 is negative read as `i32`, so the signed
        // comparison covers it — which is exactly what `rowProblem` refuses, and it refuses rather than
        // wrapping or clamping.
        body.push(OP.localGet, ...uleb(tmpRow), OP.i32Const, ...sleb(0n), OP.i32LtS);
        body.push(OP.localGet, ...uleb(tmpRow), OP.i32Const, ...sleb(BigInt(L.rows)), OP.i32GeS);
        body.push(OP.i32Or, OP.if, OP.voidBlock, OP.unreachable, OP.end);
        for (let j = 0; j < 4; j++) {
          body.push(OP.localGet, ...uleb(tmpRow), OP.i32Const, ...sleb(BigInt(L.cols)), OP.i32Mul);
          body.push(OP.i32Const, ...sleb(BigInt(col + j)), OP.i32Add);
          body.push(OP.i32Const, ...sleb(4n), OP.i32Mul, OP.i32Const, ...sleb(BigInt(L.scales)), OP.i32Add);
          body.push(OP.f32Load, 2, 0, OP.f64PromoteF32, OP.localSet, ...uleb(into[j]!));
        }
        break;
      }
      case 'trit_unpack': {
        // `[polarity, activation, confidence]`, and `0` in the fourth lane — which is what `weightDot4`
        // reads for a lane a three-lane vector does not have (`x[j] ?? 0`), so the two agree without either
        // knowing about the other.
        const ls = lanes.get(i.rd);
        if (!ls) throw new YareWasmError('trit_unpack writes a vec4 register, and the one it was given is not one.');
        get(i.rs1);
        body.push(OP.i32Const, ...sleb(30n), OP.i32ShrU, OP.i32Const, ...sleb(3n), OP.i32And, OP.localSet, ...uleb(tmpRaw));
        // `raw === 3 ? 0 : raw - 1`. The fourth encoding is the redundant one and reads as 0 — `select`
        // takes the true value first, so the zero is pushed before the subtraction.
        body.push(OP.f64Const, ...f64Bytes(0));
        body.push(OP.localGet, ...uleb(tmpRaw), OP.i32Const, ...sleb(1n), OP.i32Sub, OP.f64ConvertI32S);
        body.push(OP.localGet, ...uleb(tmpRaw), OP.i32Const, ...sleb(3n), OP.i32Eq, OP.select);
        body.push(OP.localSet, ...uleb(ls[0]!));
        // The two Q15 halves over `Q15_ONE`, which is `0x7fff` — **32767**, not 32768. The mask leaves them
        // in `[0, 32767]`, so `fromQ15`'s clamps cannot fire and the division is the whole of it.
        for (const [lane, shift] of [[1, 15], [2, 0]] as const) {
          get(i.rs1);
          body.push(OP.i32Const, ...sleb(BigInt(shift)), OP.i32ShrU, OP.i32Const, ...sleb(0x7fffn), OP.i32And);
          body.push(OP.f64ConvertI32U, OP.f64Const, ...f64Bytes(0x7fff), OP.f64Div, OP.localSet, ...uleb(ls[lane]!));
        }
        body.push(OP.f64Const, ...f64Bytes(0), OP.localSet, ...uleb(ls[3]!));
        break;
      }
      case 'floor':
        get(i.rs1);
        body.push(OP.f64Floor);
        break;
      case 'sqrt':
        get(i.rs1);
        body.push(OP.f64Sqrt);
        break;
      case 'rand':
        // The murmur3 finaliser over `seed ⊕ tick·φ`, written exactly as `drand` writes it. Every step
        // is `i32` arithmetic, so the wrap here is the same wrap as `Math.imul`'s.
        get(i.rs1);
        get(i.rs2);
        body.push(OP.i32Const, ...sleb(BigInt(0x9e3779b1 | 0)), OP.i32Mul, OP.i32Xor);
        body.push(OP.localTee, ...uleb(tmpH));
        body.push(OP.i32Const, ...sleb(16n), OP.i32ShrU, OP.localGet, ...uleb(tmpH), OP.i32Xor);
        body.push(OP.i32Const, ...sleb(BigInt(0x85ebca6b | 0)), OP.i32Mul);
        body.push(OP.localTee, ...uleb(tmpH));
        body.push(OP.i32Const, ...sleb(13n), OP.i32ShrU, OP.localGet, ...uleb(tmpH), OP.i32Xor);
        body.push(OP.i32Const, ...sleb(BigInt(0xc2b2ae35 | 0)), OP.i32Mul);
        body.push(OP.localTee, ...uleb(tmpH));
        body.push(OP.i32Const, ...sleb(16n), OP.i32ShrU, OP.localGet, ...uleb(tmpH), OP.i32Xor);
        body.push(OP.i32Const, ...sleb(8n), OP.i32ShrU);
        body.push(OP.f64ConvertI32U, OP.f64Const, ...f64Bytes(2 ** -24), OP.f64Mul);
        break;
      case 'exp': {
        // `dexp` exactly: reduce, look up, interpolate, scale. The three special cases are *selected*
        // at the end rather than branched to, which is why every step on the general path is the
        // non-trapping form — `trunc_sat` saturates where `trunc` would raise, and `f64.min` propagates
        // NaN where a comparison would not. A trap here would fire before the selection ever ran.
        get(i.rs1);
        body.push(OP.localSet, ...uleb(tmpX));

        // t = x · log₂e ; k = ⌊t⌋ ; g = (t − k) · 4096
        body.push(OP.localGet, ...uleb(tmpX), OP.f64Const, ...f64Bytes(Math.LOG2E), OP.f64Mul);
        body.push(OP.localSet, ...uleb(tmpT));
        body.push(OP.localGet, ...uleb(tmpT), OP.f64Floor, OP.localSet, ...uleb(tmpK));
        body.push(OP.localGet, ...uleb(tmpT), OP.localGet, ...uleb(tmpK), OP.f64Sub, OP.f64Const, ...f64Bytes(EXP_SIZE), OP.f64Mul);
        body.push(OP.localSet, ...uleb(tmpT));

        // iF = min(⌊g⌋, 4095) — clamped as the reference clamps it, so the load cannot run off the end
        body.push(OP.localGet, ...uleb(tmpT), OP.f64Floor, OP.f64Const, ...f64Bytes(EXP_SIZE - 1), OP.f64Min);
        body.push(OP.localSet, ...uleb(tmpP));

        // a + (b − a) · frac, with the address `EXP_OFFSET + iF · 8` and frac = g − iF
        body.push(OP.localGet, ...uleb(tmpP), ...TRUNC_SAT_I32_F64_S, OP.i32Const, ...sleb(8n), OP.i32Mul);
        body.push(OP.i32Const, ...sleb(BigInt(EXP_OFFSET)), OP.i32Add, OP.localTee, ...uleb(tmpI));
        body.push(OP.f64Load, 3, 0);
        body.push(OP.localGet, ...uleb(tmpI), OP.f64Load, 3, 8);
        body.push(OP.localGet, ...uleb(tmpI), OP.f64Load, 3, 0, OP.f64Sub);
        body.push(OP.localGet, ...uleb(tmpT), OP.localGet, ...uleb(tmpP), OP.f64Sub, OP.f64Mul, OP.f64Add);

        // 2^k, built from the exponent field rather than from `f64.pow`: exact by construction, and the
        // subnormal range is handled rather than assumed away.
        body.push(OP.localGet, ...uleb(tmpK), OP.f64Const, ...f64Bytes(-1074), OP.f64Max, OP.f64Const, ...f64Bytes(1023), OP.f64Min);
        body.push(...TRUNC_SAT_I64_F64_S, OP.localTee, ...uleb(tmpJ));
        body.push(OP.i64Const, ...sleb(2097n), OP.i64Add, OP.i64Const, ...sleb(52n), OP.i64Shl, OP.f64ReinterpretI64);
        body.push(OP.f64Const, ...f64Bytes(2 ** -1074), OP.f64Mul);
        body.push(OP.localGet, ...uleb(tmpJ), OP.i64Const, ...sleb(1023n), OP.i64Add, OP.i64Const, ...sleb(52n), OP.i64Shl, OP.f64ReinterpretI64);
        body.push(OP.localGet, ...uleb(tmpJ), OP.i64Const, ...sleb(-1022n), OP.i64LtS, OP.select);
        body.push(OP.localSet, ...uleb(tmpP));
        // k ≤ −1075 scales to exactly zero; k ≥ 1024 scales to infinity
        body.push(OP.f64Const, ...f64Bytes(0), OP.localGet, ...uleb(tmpP));
        body.push(OP.localGet, ...uleb(tmpK), OP.f64Const, ...f64Bytes(-1075), OP.f64Le, OP.select);
        body.push(OP.localSet, ...uleb(tmpP));
        body.push(OP.f64Const, ...f64Bytes(Infinity), OP.localGet, ...uleb(tmpP));
        body.push(OP.localGet, ...uleb(tmpK), OP.f64Const, ...f64Bytes(1024), OP.f64Ge, OP.select);
        body.push(OP.f64Mul);

        // The three cases the reference handles first, selected last: −∞ → 0, +∞ → +∞, NaN → NaN.
        body.push(OP.localSet, ...uleb(tmpP));
        body.push(OP.f64Const, ...f64Bytes(0), OP.localGet, ...uleb(tmpP));
        body.push(OP.localGet, ...uleb(tmpX), OP.f64Const, ...f64Bytes(-Infinity), OP.f64Eq, OP.select);
        body.push(OP.localSet, ...uleb(tmpP));
        body.push(OP.f64Const, ...f64Bytes(Infinity), OP.localGet, ...uleb(tmpP));
        body.push(OP.localGet, ...uleb(tmpX), OP.f64Const, ...f64Bytes(Infinity), OP.f64Eq, OP.select);
        body.push(OP.localSet, ...uleb(tmpP));
        body.push(OP.f64Const, ...f64Bytes(NaN), OP.localGet, ...uleb(tmpP));
        body.push(OP.localGet, ...uleb(tmpX), OP.localGet, ...uleb(tmpX), OP.f64Ne, OP.select);
        break;
      }
      default: {
        // `lt_u` compares two i32 locals, so it takes the same two pushes as the f64 binary ops and then a
        // different opcode — the operands are already on the stack by the time the name is resolved.
        if (builtin.name === 'lt_u') {
          get(i.rs1);
          get(i.rs2);
          body.push(OP.i32LtU);
          break;
        }
        get(i.rs1);
        get(i.rs2);
        const op = {
          $add: OP.f64Add,
          $sub: OP.f64Sub,
          $mul: OP.f64Mul,
          $div: OP.f64Div,
          lt: OP.f64Lt,
          min: OP.f64Min,
          max: OP.f64Max,
        }[builtin.name as '$add'];
        if (op === undefined) throw new YareWasmError(`no WASM form for ${builtin.name}.`);
        body.push(op);
      }
    }
    // A `vec4` register has no single local to store into: the case that produced it wrote the four lanes
    // itself, because four locals is what a lane is.
    if (!lanes.has(i.rd)) set(i.rd);
  }
  get(fn.result.reg);
  body.push(OP.end);

  // Locals are declared in runs of one type each.
  const runs: number[][] = [];
  for (const t of declared) {
    const last = runs[runs.length - 1];
    if (last && last[1] === t) last[0]!++;
    else runs.push([1, t]);
  }
  const fnBody = [...vec(runs.map(([n, t]) => [...uleb(n!), t!])), ...body];

  const bytes = [
    0x00,
    0x61,
    0x73,
    0x6d,
    0x01,
    0x00,
    0x00,
    0x00,
    ...section(1, vec([[0x60, ...vec(params.map((p) => [p])), ...vec([[result]])]])),
    ...(usesTables
      ? section(
          2,
          vec([
            [...str(WASM_TABLES_IMPORT.module), ...str(WASM_TABLES_IMPORT.field), 0x02, 0x00, ...uleb(pages)],
          ]),
        )
      : []),
    ...section(3, vec([uleb(0)])),
    ...section(7, vec([[...str('run'), 0x00, ...uleb(0)]])),
    ...section(10, vec([[...uleb(fnBody.length), ...fnBody]])),
  ];
  return { bytes: Uint8Array.from(bytes), usesTables, pages, params, result };
}

/**
 * Two tables in one memory: the sine table (`2¹³ + 1` f64 values, 65544 bytes) and then the `exp`
 * table (`2¹² + 1`, 32776 bytes). 98320 bytes, inside two 64 KiB pages — and a single memory because
 * the WASM MVP gives a module exactly one.
 */
const TABLE_PAGES = 2;
let tables: WebAssembly.Memory | null = null;

/**
 * One shared memory holding vortex-vm's read-out tables, read-only by convention after this runs.
 *
 * A program that reads **no** tensors keeps this shared memory: it is created once, and every such module
 * imports the same one. A program that *does* read tensors gets a memory of its own, because the tensors
 * are the program's data — two programs with different weights cannot share one region, and sharing would
 * mean the second instantiation silently overwrote the first's values.
 */
export function wasmTableMemory(weights: readonly WeightTensor[] = []): WebAssembly.Memory {
  if (!weights.length) {
    if (!tables) {
      tables = new WebAssembly.Memory({ initial: TABLE_PAGES, maximum: TABLE_PAGES });
      writeTables(tables);
    }
    return tables;
  }
  const { entries, end } = weightLayout(weights);
  const pages = pagesFor(end);
  const m = new WebAssembly.Memory({ initial: pages, maximum: pages });
  writeTables(m);
  weights.forEach((w, i) => {
    const L = entries[i]!;
    if (w.kind === 'f32') {
      new Float32Array(m.buffer, L.scales, w.data.length).set(w.data);
      return;
    }
    // Two regions, written separately: the group scales are `f32` and the weights are packed words.
    new Float32Array(m.buffer, L.scales, w.scales.length).set(w.scales);
    new Uint32Array(m.buffer, L.packed, w.packed.length).set(w.packed);
  });
  return m;
}

/** The sine and `exp` tables, at their own offsets in whatever memory holds them. */
function writeTables(memory: WebAssembly.Memory): void {
  const view = new Float64Array(memory.buffer);
  view.set(sinTurnTable(), SIN_OFFSET / 8);
  view.set(expTable(), EXP_OFFSET / 8);
}

/**
 * Compile and instantiate `fn`'s WASM lowering synchronously and return it as a
 * function over plain numbers. A `u32`-class result comes back unsigned.
 *
 * `weights` are the frozen tensors the function reads, in binding-slot order. A function that reads none
 * needs none, and the shared tables memory is used unchanged.
 */
export function toWasmFunction(fn: CompiledFn, weights: readonly WeightTensor[] = []): (...args: number[]) => number {
  const l = lowerToWasm(fn, weights);
  const module = new WebAssembly.Module(l.bytes as BufferSource);
  const imports: WebAssembly.Imports = l.usesTables
    ? { [WASM_TABLES_IMPORT.module]: { [WASM_TABLES_IMPORT.field]: wasmTableMemory(weights) } }
    : {};
  const run = new WebAssembly.Instance(module, imports).exports.run as (...a: number[]) => number;
  if (l.result !== I32) return run;
  // Fixed arities avoid a rest-spread allocation on every call of the common shapes.
  switch (l.params.length) {
    case 0:
      return () => run() >>> 0;
    case 1:
      return (a) => run(a) >>> 0;
    case 2:
      return (a, b) => run(a, b) >>> 0;
    case 3:
      return (a, b, c) => run(a, b, c) >>> 0;
    default:
      return (...a) => run(...a) >>> 0;
  }
}
