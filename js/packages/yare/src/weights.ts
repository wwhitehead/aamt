// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Binding a function's `weights` to tensors in a container's **model** layer
 * (class 0x9, ADR-015).
 *
 * A compiled function declares what it reads: a name, a kind (`int4` / `f32`), a
 * shape and the tensor's name in the model. Binding finds that tensor in the
 * model layer's embedded AMDL files, checks kind and shape **exactly**, decodes
 * it, and returns its 384-bit identity. The identity is what makes the read-out
 * accountable: a caller journals it beside the code's identity, and can later
 * insist on the very same weights with `pin`.
 *
 * Model files are input from outside, so the AMDL reader trusts nothing: every
 * offset and length is bounds-checked, and the manifest is validated field by field.
 */

import * as alu from '@aamt/vortex-vm';
import { f32Tensor, parsePackedBlob, type WeightTensor } from '@aamt/vortex-vm';
import {
  CONTEXT,
  RECORD_KIND_AMDL_EMBEDDED,
  idHex,
  identify,
  type Container,
  type Sha384,
} from '@aamt/container';
import type { CompiledFn, WeightBinding } from './compile';
import { toFunction } from './lower';

export class WeightBindError extends Error {
  constructor(message: string) {
    super(`yare weights: ${message}`);
    this.name = 'WeightBindError';
  }
}

/** The AMDL footer magic, `'AMDL'` little-endian (plugin-sdk / voxel-runtime `aamt-model.ts`). */
const AMDL_MAGIC = 0x4c444d41;
const FOOTER = 32;

export interface AmdlEntry {
  readonly name: string;
  readonly shape: readonly number[];
  readonly offset: number;
  readonly length: number;
  readonly kind: string;
}

/** The manifest of one AMDL file, every entry bounds-checked against the file. */
export function readAmdlManifest(file: Uint8Array): readonly AmdlEntry[] {
  return readAmdlManifestFrom(file.byteLength, (offset, length) => file.subarray(offset, offset + length));
}

/**
 * The same, for a file that is not in memory: `size` bytes long, read by `readAt(offset, length)`. Only the footer and the manifest
 * are read, which is what lets a multi-gigabyte model be bound without loading it. `readAt` must return exactly `length` bytes.
 */
export function readAmdlManifestFrom(
  size: number,
  readAt: (offset: number, length: number) => Uint8Array,
): readonly AmdlEntry[] {
  if (size < FOOTER) throw new WeightBindError('an AMDL file is shorter than its footer.');
  const foot = readAt(size - FOOTER, FOOTER);
  if (foot.byteLength !== FOOTER) throw new WeightBindError('the AMDL footer could not be read.');
  const dv = new DataView(foot.buffer, foot.byteOffset, FOOTER);
  if (dv.getUint32(0, true) !== AMDL_MAGIC) throw new WeightBindError('a model record is not an AMDL file.');
  if (dv.getUint32(4, true) !== 1)
    throw new WeightBindError(`unsupported AMDL version ${dv.getUint32(4, true)}.`);
  const at = dv.getFloat64(16, true);
  const len = dv.getFloat64(24, true);
  const body = size - FOOTER;
  if (!(Number.isSafeInteger(at) && Number.isSafeInteger(len) && at >= 0 && len >= 0 && at + len <= body))
    throw new WeightBindError('the AMDL manifest lies outside the file.');
  const manifest = readAt(at, len);
  if (manifest.byteLength !== len) throw new WeightBindError('the AMDL manifest could not be read.');
  let raw: unknown;
  try {
    raw = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(manifest));
  } catch (e) {
    throw new WeightBindError(`the AMDL manifest is not JSON: ${(e as Error).message}`);
  }
  if (!Array.isArray(raw)) throw new WeightBindError('the AMDL manifest is not a list.');
  return raw.flatMap((r: unknown): AmdlEntry[] => {
    const o = (r ?? {}) as Record<string, unknown>;
    if (typeof o.name !== 'string') throw new WeightBindError('an AMDL entry has no name.');
    // Zero-length sentinels (__tera_meta__ and the like) carry metadata, not a tensor.
    if (o.length === 0) return [];
    const { offset, length } = o;
    if (
      !Array.isArray(o.shape) ||
      !o.shape.every((d) => Number.isSafeInteger(d) && (d as number) > 0) ||
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(length) ||
      (offset as number) < 0 ||
      (length as number) < 0 ||
      (offset as number) + (length as number) > at
    )
      throw new WeightBindError(
        `AMDL entry ${JSON.stringify(o.name)} has an invalid shape or lies outside the tensor area.`,
      );
    return [
      {
        name: o.name,
        shape: o.shape as number[],
        offset: offset as number,
        length: length as number,
        kind: typeof o.kind === 'string' ? o.kind : 'int4', // absent = int4, as voxel-runtime writes it
      },
    ];
  });
}

/** One bound tensor: what was asked for, what was found, and its identity. */
export interface BoundTensor {
  readonly binding: WeightBinding;
  readonly tensor: WeightTensor;
  /** SHA-384 in the model context over the tensor's kind, shape and bytes, as hex. */
  readonly id: string;
}

export interface BindOptions {
  /** Require these identities (tensor name → hex id), e.g. ones journaled by an earlier run. */
  readonly pin?: Readonly<Record<string, string>>;
  /** Refuse, before reading anything, if the tensors the function reads add up to more than this many bytes. */
  readonly maxBytes?: number;
  /** Called with the bytes of tensors about to be read, after the manifest is checked and before any tensor is read. May throw to stop the read. */
  readonly onSize?: (bytes: number) => void;
}

/** Where tensors come from: a manifest, and a way to read one entry's bytes. */
export interface TensorSource {
  readonly entries: readonly AmdlEntry[];
  read(entry: AmdlEntry): Uint8Array;
}

const inMemory = (file: Uint8Array): TensorSource => ({
  entries: readAmdlManifest(file),
  read: (e) => file.subarray(e.offset, e.offset + e.length),
});

/** A function bound to its weights: callable, and accountable for exactly which tensors it reads. */
export interface BoundFn {
  readonly fn: CompiledFn;
  readonly tensors: readonly BoundTensor[];
  /** The tensors in slot order, for `new Machine({ weights })`. */
  readonly weights: readonly WeightTensor[];
  readonly call: (...args: unknown[]) => unknown;
}

/**
 * Bind `fn`'s weights from `model`'s model layer. Every binding must match one
 * tensor by name, with the declared kind and shape; a name found in two embedded
 * files is ambiguous and refused.
 */
export function bindWeights(
  fn: CompiledFn,
  model: Container,
  sha384: Sha384,
  options: BindOptions = {},
): BoundFn {
  const wanted = fn.weights ?? [];
  const sources: TensorSource[] = [];
  if (wanted.length) {
    const layer = model.layer('model');
    if (!layer) throw new WeightBindError(`${fn.name} reads weights, and the container has no model layer.`);
    for (const r of layer.records()) if (r.kind === RECORD_KIND_AMDL_EMBEDDED) sources.push(inMemory(r.payload));
  }
  return bindFromSources(fn, sources, sha384, options);
}

/** Bind `fn`'s weights from one model file read through `source` (a registered `.aamt` model, not a container). */
export function bindWeightsFromSource(
  fn: CompiledFn,
  source: TensorSource,
  sha384: Sha384,
  options: BindOptions = {},
): BoundFn {
  return bindFromSources(fn, [source], sha384, options);
}

function bindFromSources(fn: CompiledFn, sources: readonly TensorSource[], sha384: Sha384, options: BindOptions): BoundFn {
  const wanted = fn.weights ?? [];
  const found = new Map<string, { source: TensorSource; entry: AmdlEntry }>();
  if (wanted.length) {
    const names = new Set(wanted.map((w) => w.tensor));
    for (const source of sources) {
      for (const entry of source.entries) {
        if (!names.has(entry.name)) continue;
        if (found.has(entry.name))
          throw new WeightBindError(
            `tensor ${entry.name} appears in more than one model file; binding would be ambiguous.`,
          );
        found.set(entry.name, { source, entry });
      }
    }
    if (options.maxBytes !== undefined) {
      let total = 0;
      for (const f of found.values()) total += f.entry.length;
      if (total > options.maxBytes)
        throw new WeightBindError(`${fn.name} reads ${total} bytes of weights; the limit is ${options.maxBytes}.`);
    }
    if (options.onSize) {
      let total = 0;
      for (const f of found.values()) total += f.entry.length;
      options.onSize(total);
    }
  }
  const enc = new TextEncoder();
  const tensors = wanted.map((b): BoundTensor => {
    const hit = found.get(b.tensor);
    if (!hit)
      throw new WeightBindError(`${fn.name}: tensor ${b.tensor} (${b.name}) is not in the model layer.`);
    const { entry, source } = hit;
    if (entry.kind !== b.kind)
      throw new WeightBindError(
        `${b.name}: tensor ${b.tensor} is ${entry.kind}, the binding declares ${b.kind}.`,
      );
    // A vector (a norm, a bias) is one row: `[1, n]` binds a tensor stored with shape `[n]`.
    const shape = entry.shape.length === 1 ? [1, entry.shape[0]!] : entry.shape;
    if (shape.length !== 2 || shape[0] !== b.rows || shape[1] !== b.cols)
      throw new WeightBindError(
        `${b.name}: tensor ${b.tensor} has shape [${entry.shape.join(', ')}], the binding declares [${b.rows}, ${b.cols}].`,
      );
    const bytes = source.read(entry);
    if (bytes.byteLength !== entry.length) throw new WeightBindError(`${b.tensor}: the model file ended early.`);
    let tensor: WeightTensor;
    try {
      if (b.kind !== 'f32') tensor = parsePackedBlob(bytes, b.rows, b.cols, b.kind);
      else {
        if (bytes.byteLength !== b.rows * b.cols * 4)
          throw new WeightBindError(
            `${b.tensor} holds ${bytes.byteLength} bytes, [${b.rows}, ${b.cols}] f32 needs ${b.rows * b.cols * 4}.`,
          );
        tensor = f32Tensor(new Float32Array(bytes.slice().buffer), b.rows, b.cols);
      }
    } catch (e) {
      if (e instanceof WeightBindError) throw e;
      throw new WeightBindError(`${b.name}: ${(e as Error).message}`);
    }
    const id = idHex(
      identify(sha384, CONTEXT.model, [enc.encode(`tensor ${b.kind} ${b.rows}x${b.cols}`), bytes]),
    );
    const pinned = options.pin?.[b.tensor];
    if (pinned !== undefined && pinned !== id)
      throw new WeightBindError(
        `${b.tensor} is not the pinned tensor: expected ${pinned.slice(0, 16)}…, found ${id.slice(0, 16)}….`,
      );
    return { binding: b, tensor, id };
  });
  const weights = tensors.map((t) => t.tensor);
  return { fn, tensors, weights, call: toFunction(fn, alu, weights) };
}


/**
 * What one instruction costs to run. Most cost one. A weights read-out costs the weights it touches: `wat` one, `wdot` and `wrow`
 * four, `wmat` sixteen. A compiled function is straight-line (no loops, no jumps), so the sum over its code is exact, not a bound.
 */
export const READ_COST: Readonly<Record<string, number>> = { wat: 1, wdot: 4, wrow: 4, wmat: 16 };
export const runCost = (fn: CompiledFn): number => fn.code.reduce((n, c) => n + (READ_COST[c.builtin.name] ?? 1), 0);

/**
 * Compute units one step of a step function takes in a mind sandbox (which counts one unit per step). A function that reads no
 * weights is one unit, as it has always been; one that does is one plus the weights its read-outs touch beyond the first each.
 */
export function stepUnits(fn: CompiledFn): number {
  if (!fn.weights?.length) return 1;
  return 1 + fn.code.reduce((n, c) => n + Math.max(0, (READ_COST[c.builtin.name] ?? 1) - 1), 0);
}
