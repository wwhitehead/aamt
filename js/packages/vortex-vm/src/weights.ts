// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Class `0x9` — weights binding: read-outs from frozen model tensors.
 *
 * ## The amended invariant
 *
 * This class amends the ISA's original rule that a learned read-out is a model,
 * and a model only proposes (`ABSENT_BY_DESIGN` once listed `neural-readout`;
 * ADR-015 records the decision). A weight read-out may now write a register, under
 * four conditions that keep the machine a deterministic datapath:
 *
 * 1. **Frozen.** A tensor is bound read-only for the whole run; nothing in the ISA
 *    writes one. There is no training and no in-run update.
 * 2. **Content-addressed.** Binding records each tensor's 384-bit identity, so a
 *    run names exactly the weights it used, as it names its bytecode.
 * 3. **Static access, with one typed exception.** Which weights are read is fixed
 *    in the program: a binding slot in `rs2` and an element offset in the constant
 *    pool. The single exception is {@link weightRow4} (`W_ROW4`, ADR-021): it reads
 *    four columns of a row chosen at run time, by a host-supplied integer. Nothing
 *    else in a register ever becomes a weight index. The ISA still has no
 *    addressing modes, and meaning still never becomes an address.
 * 4. **Exact.** INT4 dequantisation `(nibble − 8) · scale` is exact in `f64`, and
 *    every sum accumulates in literal lane order, so every backend that follows
 *    the order agrees bit for bit.
 *
 * ## The one runtime index (ADR-021)
 *
 * An embedding lookup by token id needs a row picked at run time. `W_ROW4` reads
 * it, and nothing more:
 *
 * - **The row comes from one `u32` register.** In Yare it has the type `token`,
 *   which only a function parameter (chosen by the host) or a literal can hold. No
 *   builtin produces a token, it has no arithmetic, and no conversion reaches it.
 *   So a TERA value, a cell, a phase or an `f32` can never become the row.
 * - **The column block is static.** Its offset in row 0 is in the constant pool
 *   and must fit, like a `dot4` read (`accessProblem(…, 'row4', …)`).
 * - **The row is bounds-checked on every path.** {@link rowProblem} is the one
 *   check. The Machine traps on an out-of-range row before it reads. The lowered
 *   code calls {@link weightRow4}, which throws a {@link WeightError} with the
 *   same text. Neither path ever reads past the tensor or returns `undefined`.
 *
 * Still absent: a row computed from meaning, a column chosen at run time, a
 * second index register, any scaled or offset index, and any write.
 *
 * ## Tensor format
 *
 * The group-wise symmetric INT4 blob of `voxel-runtime/src/aamt-format.ts`, read
 * as it is written there (v1 and v2 headers): one `f32` scale per group and, per
 * weight, a nibble (`int4`: eight to a `u32`, nibble = q + 8 with q ∈ [−8, 7]),
 * two bits (`ternary`: sixteen to a `u32`; 01 = +scale, 11 = −scale, 00 = 0; the
 * pattern 10 is refused, though voxel-runtime's `dequantCPU` would read it as 0) or one bit (`1bit`: thirty-two to
 * a `u32`; 1 = +scale, 0 = −scale). Plain `f32` tensors (norms, biases) are
 * supported as well. A v1 header is always `int4`.
 */

/** A frozen tensor, row-major `[rows, cols]`. */
export type WeightTensor =
  | {
      readonly kind: PackedKind;
      readonly rows: number;
      readonly cols: number;
      readonly groupSize: number;
      readonly scales: Float32Array;
      readonly packed: Uint32Array;
    }
  | { readonly kind: 'f32'; readonly rows: number; readonly cols: number; readonly data: Float32Array };

export type WeightKind = WeightTensor['kind'];

/** The group-quantised kinds: one `f32` scale per group, and 4, 2 or 1 bits per weight. */
export type PackedKind = 'int4' | 'ternary' | '1bit';
/** Weights per `u32`: 8, 16, 32. */
/**
 * Weights per `u32`: 8, 16, 32.
 *
 * Exported because the packing convention is not private to this file any more: a WASM lowering that reads
 * a packed tensor has to extract the same bits from the same word, and a second copy of `8 / 16 / 32` would
 * be a second place for the two to disagree.
 */
export const PER_WORD: Record<PackedKind, number> = { int4: 8, ternary: 16, '1bit': 32 };
const KIND_OF_ID: Record<number, PackedKind> = { 0: 'int4', 1: 'ternary', 2: '1bit' };

/** The `'AAMT'` tensor-blob magic (little-endian), shared with voxel-runtime. */
export const TENSOR_BLOB_MAGIC = 0x544d4141;

export class WeightError extends Error {
  constructor(message: string) {
    super(`vortex-vm weights: ${message}`);
    this.name = 'WeightError';
  }
}

/** Read an INT4 tensor blob as a `[rows, cols]` tensor. */
export function parseInt4Blob(bytes: Uint8Array, rows: number, cols: number): WeightTensor {
  return parsePackedBlob(bytes, rows, cols, 'int4');
}

/**
 * Read a group-quantised tensor blob (`int4`, `ternary` or `1bit`) as a `[rows, cols]` tensor of the kind the caller expects.
 * The kind in the blob must equal `expect` (a binding names its kind; a different one is refused, never reinterpreted), the element
 * count must equal `rows · cols`, and every section must fit the buffer.
 */
export function parsePackedBlob(bytes: Uint8Array, rows: number, cols: number, expect: PackedKind): WeightTensor {
  if (!(Number.isInteger(rows) && rows > 0 && Number.isInteger(cols) && cols > 0))
    throw new WeightError(`shape [${rows}, ${cols}] is not two positive integers.`);
  if (bytes.byteLength < 20) throw new WeightError('blob is shorter than its header.');
  // Typed views need 4-byte alignment; copy rather than fail on an unaligned slice.
  if (bytes.byteOffset % 4 !== 0) bytes = bytes.slice();
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(0, true) !== TENSOR_BLOB_MAGIC)
    throw new WeightError('not an AAMT tensor blob (bad magic).');
  const version = dv.getUint32(4, true);
  let header: number;
  let count: number;
  let groupSize: number;
  let groupCount: number;
  let kind: PackedKind;
  if (version === 1) {
    kind = 'int4';
    header = 5;
    [count, groupSize, groupCount] = [dv.getUint32(8, true), dv.getUint32(12, true), dv.getUint32(16, true)];
  } else if (version === 2) {
    if (bytes.byteLength < 24) throw new WeightError('blob is shorter than its header.');
    const id = dv.getUint32(8, true);
    const known = KIND_OF_ID[id];
    if (!known) throw new WeightError(`blob kind ${id} is not one this machine binds (int4, ternary, 1bit and f32 are).`);
    kind = known;
    header = 6;
    [count, groupSize, groupCount] = [dv.getUint32(12, true), dv.getUint32(16, true), dv.getUint32(20, true)];
  } else throw new WeightError(`unsupported blob version ${version}.`);
  if (kind !== expect) throw new WeightError(`blob is ${kind}, the binding declares ${expect}.`);
  if (count !== rows * cols)
    throw new WeightError(`blob holds ${count} weights, shape [${rows}, ${cols}] needs ${rows * cols}.`);
  if (groupSize < 1 || groupCount !== Math.ceil(count / groupSize))
    throw new WeightError(
      `group size ${groupSize} and group count ${groupCount} disagree with ${count} weights.`,
    );
  const words = Math.ceil(count / PER_WORD[kind]);
  if ((header + groupCount + words) * 4 > bytes.byteLength)
    throw new WeightError('blob sections run past its end.');
  const scales = new Float32Array(bytes.buffer, bytes.byteOffset + header * 4, groupCount).slice();
  for (const s of scales) if (!Number.isFinite(s)) throw new WeightError('a group scale is not finite.');
  const packed = new Uint32Array(bytes.buffer, bytes.byteOffset + (header + groupCount) * 4, words).slice();
  if (kind === 'ternary') {
    // Two bits hold three values (00 = 0, 01 = +1, 11 = −1); 10 is no weight at all. A blob that contains one was not written by
    // the baker, so it is refused rather than read as zero. A lane is bad when its high bit is set and its low bit is not.
    for (let w = 0; w < words; w++) {
      const live = Math.min(16, count - w * 16); // lanes of this word that are weights; the rest is padding
      const mask = live === 16 ? 0xaaaaaaaa : (0xaaaaaaaa & ((1 << (live * 2)) - 1)) >>> 0;
      const bad = (packed[w]! & ~(packed[w]! << 1) & mask) >>> 0;
      if (bad !== 0) throw new WeightError(`ternary weight ${w * 16 + ((31 - Math.clz32(bad)) >> 1)} holds the unused pattern 10.`);
    }
  }
  return { kind, rows, cols, groupSize, scales, packed };
}

/** A plain `f32` tensor. */
export function f32Tensor(data: Float32Array, rows: number, cols: number): WeightTensor {
  if (data.length !== rows * cols)
    throw new WeightError(`${data.length} values do not fill [${rows}, ${cols}].`);
  for (const x of data) if (!Number.isFinite(x)) throw new WeightError('an f32 weight is not finite.');
  return { kind: 'f32', rows, cols, data: data.slice() };
}

/**
 * Elements a read-out touches, from its offset: one, four in a row, a 4×4 block,
 * or (`row4`) four in a row of a row chosen at run time — then the offset is the
 * column block's position in row 0.
 */
export type WeightAccess = 'at' | 'dot4' | 'mat4' | 'row4';

/**
 * Why `access` at element `offset` does not fit `t` (or a tensor of that shape),
 * or `null` when it does. The compiler, the bytecode verifier and the machine all
 * ask this one function, so they cannot disagree about a bound.
 */
export function accessProblem(
  shape: { readonly rows: number; readonly cols: number },
  access: WeightAccess,
  offset: number,
): string | null {
  const n = shape.rows * shape.cols;
  if (!(Number.isInteger(offset) && offset >= 0 && offset < n))
    return `offset ${offset} is outside a [${shape.rows}, ${shape.cols}] tensor.`;
  if (access === 'at') return null;
  // A row4 offset is a column in row 0; the row is added at run time.
  if (access === 'row4' && offset >= shape.cols)
    return `a row4 offset is a column in row 0, and ${offset} is past ${shape.cols} columns.`;
  const col = offset % shape.cols;
  if (col + 4 > shape.cols) return `four columns from column ${col} run past ${shape.cols}.`;
  if (access === 'mat4' && Math.floor(offset / shape.cols) + 4 > shape.rows)
    return `four rows from row ${Math.floor(offset / shape.cols)} run past ${shape.rows}.`;
  return null;
}

/**
 * Why `row` is not a row of a tensor of this shape, or `null` when it is: the one
 * runtime bound of class `0x9`. A row is an integer in `[0, rows)`. Anything else
 * — negative, fractional, `NaN`, or past the last row — is refused, never wrapped,
 * clamped or truncated.
 */
export function rowProblem(shape: { readonly rows: number; readonly cols: number }, row: number): string | null {
  return Number.isInteger(row) && row >= 0 && row < shape.rows
    ? null
    : `row ${row} is outside a [${shape.rows}, ${shape.cols}] tensor.`;
}

/** One dequantised weight, exact in `f64`. */
export function weightAt(t: WeightTensor, i: number): number {
  if (t.kind === 'f32') return t.data[i]!;
  const scale = t.scales[Math.floor(i / t.groupSize)]!;
  if (t.kind === 'int4') return (((t.packed[i >>> 3]! >>> ((i & 7) * 4)) & 0xf) - 8) * scale;
  if (t.kind === 'ternary') {
    const bits = (t.packed[i >>> 4]! >>> ((i & 15) * 2)) & 0x3;
    return bits === 3 ? -scale : bits === 1 ? scale : 0;
  }
  return ((t.packed[i >>> 5]! >>> (i & 31)) & 1) === 1 ? scale : -scale;
}

/** `Σⱼ w[offset + j] · x[j]` for j = 0..3, accumulated in that order. */
export function weightDot4(t: WeightTensor, offset: number, x: ArrayLike<number>): number {
  let s = weightAt(t, offset) * (x[0] ?? 0);
  s += weightAt(t, offset + 1) * (x[1] ?? 0);
  s += weightAt(t, offset + 2) * (x[2] ?? 0);
  s += weightAt(t, offset + 3) * (x[3] ?? 0);
  return s;
}

/** The 4×4 block at `offset` times `x`: lane i is row i's {@link weightDot4}. */
export function weightMat4(t: WeightTensor, offset: number, x: ArrayLike<number>): Float64Array {
  return Float64Array.of(
    weightDot4(t, offset, x),
    weightDot4(t, offset + t.cols, x),
    weightDot4(t, offset + 2 * t.cols, x),
    weightDot4(t, offset + 3 * t.cols, x),
  );
}

/**
 * Four weights of row `row`, from column `col`: `W[row, col..col+3]` (`W_ROW4`).
 * The row is the one runtime index in class `0x9` (ADR-021). It is checked here,
 * with {@link rowProblem}, so a lowered caller that has no Machine around it still
 * throws on a bad row instead of reading past the tensor. `col` was checked
 * statically (`accessProblem(…, 'row4', col)`); it is checked again, because this
 * function is public.
 */
export function weightRow4(t: WeightTensor, row: number, col: number): Float64Array {
  const problem = rowProblem(t, row) ?? accessProblem(t, 'row4', col);
  if (problem) throw new WeightError(problem);
  const base = row * t.cols + col;
  return Float64Array.of(weightAt(t, base), weightAt(t, base + 1), weightAt(t, base + 2), weightAt(t, base + 3));
}
