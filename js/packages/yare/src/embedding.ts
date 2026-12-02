// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Per-function embeddings in a code layer: the stored half of the fine search stage
 * (Yare design §9, ADR-020).
 *
 * ## No model lives here
 *
 * The platform rule is BeyondSight models only, with no third-party model and no
 * external embedding API. So this package never embeds anything itself. A caller
 * supplies an {@link EmbeddingPort}, which has the same shape as the platform's
 * `embed.text@1` capability (`dim`, `modelId`, `embed(texts)`), or precomputed vectors.
 * Yare stores the vectors, binds them to the functions they describe, and compares them.
 *
 * ## What an embedding is bound to
 *
 * A `YAEM` record names the 48-byte id of the `YARB` record it describes, computed
 * exactly as the container computes ids. It also carries the text that was embedded,
 * and that text's first line must be the function's signature line
 * ({@link signatureLine}), derived from the bytecode record's own signature. Search
 * checks both before it uses a vector (`search.ts`). A record that claims one function
 * but describes another is refused, as is one that points at nothing.
 *
 * ## Record layout (`YAEM` v1, little-endian)
 *
 * ```
 *   0  u8[4]  'YAEM'          4  u32 version     8  u32 dim
 *  12  u32    modelBytes     16  u32 textBytes  20  u32 reserved (0)
 *  24  u8[48] target id (the YARB record's id in the code layer)
 *  72  model id (UTF-8) · text (UTF-8), zero-padded to 8 bytes
 *      f32 vector[dim]
 * ```
 */

import {
  CONTEXT,
  ID_BYTES,
  RECORD_KIND_YARE_BYTECODE,
  RECORD_KIND_YARE_EMBEDDING,
  identify,
  u32le,
  type ManifoldRecordInput,
  type Sha384,
} from '@aamt/container';
import { typeName, type YType } from './builtins';
import type { CompiledModule } from './compile';

export const YAEM_VERSION = 1;
const MAGIC = Uint8Array.of(0x59, 0x41, 0x45, 0x4d); // 'YAEM'
const HEADER = 24 + ID_BYTES;
/** Bounds on what a record may claim, checked before anything is allocated. */
export const EMBEDDING_LIMITS = { dim: 65536, modelBytes: 256, textBytes: 65536 } as const;

/**
 * The embedding port. It has the same shape as `embed.text@1` in `@maiiam/contracts`,
 * so a kernel caller can pass the registered capability as it is. Yare does not depend
 * on contracts, and does not care which model is behind the port.
 */
export interface EmbeddingPort {
  readonly modelId: string;
  readonly dim: number;
  embed(texts: string[]): Float32Array[] | Promise<Float32Array[]>;
}

/** One function's embedding: the text that was embedded and its vector. */
export interface FunctionEmbedding {
  readonly text: string;
  readonly vector: Float32Array;
}

/** A module's embeddings under one model. A function with no entry is packed without one. */
export interface ModuleEmbeddings {
  readonly modelId: string;
  readonly dim: number;
  /** By function name. */
  readonly byName: ReadonlyMap<string, FunctionEmbedding>;
}

/** A decoded `YAEM` record. Structurally valid; *not yet* checked against its target. */
export interface EmbeddingRecord {
  readonly target: Uint8Array;
  readonly modelId: string;
  readonly text: string;
  readonly vector: Float32Array;
}

export class EmbeddingError extends Error {
  constructor(message: string) {
    super(`yare search: ${message}`);
    this.name = 'EmbeddingError';
  }
}

const pad8 = (n: number): number => Math.ceil(n / 8) * 8;

interface Signed {
  readonly module: string;
  readonly name: string;
  readonly params: readonly { readonly name: string; readonly type: YType }[];
  readonly result: { readonly type: YType };
}

/**
 * The first line of every embedded text: `fn module.name(a: tera<technical>) -> f32`.
 * It is derived from the signature alone, so the same line comes from a compiled
 * function at pack time and from a verified record's metadata at search time.
 */
export function signatureLine(f: Signed): string {
  const params = f.params.map((p) => `${p.name}: ${typeName(p.type)}`).join(', ');
  return `fn ${f.module}.${f.name}(${params}) -> ${typeName(f.result.type)}`;
}

/** The text a function is embedded from: its signature line, then the caller's description. */
export function functionText(module: string, fn: Omit<Signed, 'module'>, doc?: string): string {
  const line = signatureLine({ ...fn, module });
  return doc === undefined || doc === '' ? line : `${line}\n${doc}`;
}

/** Throw unless `v` is a usable vector of `dim` finite values with a non-zero norm. */
export function checkVector(v: ArrayLike<number>, dim: number, what: string): void {
  if (v.length !== dim)
    throw new EmbeddingError(`${what} has ${v.length} values; the model's dim is ${dim}.`);
  let n = 0;
  for (let i = 0; i < v.length; i++) {
    const x = v[i]!;
    if (!Number.isFinite(x)) throw new EmbeddingError(`${what} has a non-finite value at ${i}.`);
    n += x * x;
  }
  if (!(n > 0)) throw new EmbeddingError(`${what} is the zero vector; it has no direction to compare.`);
}

function checkModel(modelId: string, dim: number): void {
  const bytes = new TextEncoder().encode(modelId).byteLength;
  if (bytes === 0 || bytes > EMBEDDING_LIMITS.modelBytes)
    throw new EmbeddingError(`a model id must be 1–${EMBEDDING_LIMITS.modelBytes} bytes.`);
  if (!Number.isInteger(dim) || dim < 1 || dim > EMBEDDING_LIMITS.dim)
    throw new EmbeddingError(`an embedding dim must be an integer in 1–${EMBEDDING_LIMITS.dim}.`);
}

/**
 * Embed every function of `mod` through `port`. `docs` adds a description per function
 * name; the signature line always leads. Nothing here is a model: the port is.
 */
export async function embedModule(
  mod: CompiledModule,
  port: EmbeddingPort,
  docs: Readonly<Record<string, string>> = {},
): Promise<ModuleEmbeddings> {
  checkModel(port.modelId, port.dim);
  for (const name of Object.keys(docs))
    if (!mod.functions.some((f) => f.name === name))
      throw new EmbeddingError(`a description names ${name}, which is not in module ${mod.name}.`);
  const texts = mod.functions.map((fn) =>
    functionText(mod.name, fn, Object.hasOwn(docs, fn.name) ? docs[fn.name] : undefined),
  );
  const vectors = await port.embed(texts);
  if (vectors.length !== texts.length)
    throw new EmbeddingError(`the port returned ${vectors.length} vectors for ${texts.length} texts.`);
  const byName = new Map<string, FunctionEmbedding>();
  mod.functions.forEach((fn, i) => {
    const vector = Float32Array.from(vectors[i]!);
    checkVector(vector, port.dim, `the embedding of ${fn.name}`);
    byName.set(fn.name, { text: texts[i]!, vector });
  });
  return { modelId: port.modelId, dim: port.dim, byName };
}

/** Encode one `YAEM` record payload. Deterministic. */
export function encodeEmbedding(rec: EmbeddingRecord): Uint8Array {
  if (rec.target.byteLength !== ID_BYTES) throw new EmbeddingError('a target id is 48 bytes.');
  checkModel(rec.modelId, rec.vector.length);
  checkVector(rec.vector, rec.vector.length, 'an embedding');
  const model = new TextEncoder().encode(rec.modelId);
  const text = new TextEncoder().encode(rec.text);
  if (text.byteLength > EMBEDDING_LIMITS.textBytes)
    throw new EmbeddingError(`an embedded text is at most ${EMBEDDING_LIMITS.textBytes} bytes.`);
  const vecAt = pad8(HEADER + model.byteLength + text.byteLength);
  const out = new Uint8Array(vecAt + rec.vector.length * 4);
  const dv = new DataView(out.buffer);
  out.set(MAGIC, 0);
  dv.setUint32(4, YAEM_VERSION, true);
  dv.setUint32(8, rec.vector.length, true);
  dv.setUint32(12, model.byteLength, true);
  dv.setUint32(16, text.byteLength, true);
  out.set(rec.target, 24);
  out.set(model, HEADER);
  out.set(text, HEADER + model.byteLength);
  for (let i = 0; i < rec.vector.length; i++) dv.setFloat32(vecAt + i * 4, rec.vector[i]!, true);
  return out;
}

/** Decode a `YAEM` payload, checking its structure. Its binding to a target is checked by search. */
export function decodeEmbedding(payload: Uint8Array): EmbeddingRecord {
  if (payload.byteLength < HEADER || !MAGIC.every((b, i) => payload[i] === b))
    throw new EmbeddingError('not a YAEM record.');
  const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  if (dv.getUint32(4, true) !== YAEM_VERSION)
    throw new EmbeddingError(`unsupported YAEM version ${dv.getUint32(4, true)}.`);
  const dim = dv.getUint32(8, true);
  const modelBytes = dv.getUint32(12, true);
  const textBytes = dv.getUint32(16, true);
  if (dv.getUint32(20, true) !== 0) throw new EmbeddingError('reserved header field is not zero.');
  if (
    dim < 1 ||
    dim > EMBEDDING_LIMITS.dim ||
    modelBytes < 1 ||
    modelBytes > EMBEDDING_LIMITS.modelBytes ||
    textBytes > EMBEDDING_LIMITS.textBytes
  )
    throw new EmbeddingError('header fields are out of range.');
  const vecAt = pad8(HEADER + modelBytes + textBytes);
  if (vecAt + dim * 4 !== payload.byteLength)
    throw new EmbeddingError('record length does not match its header.');
  for (let i = HEADER + modelBytes + textBytes; i < vecAt; i++)
    if (payload[i] !== 0) throw new EmbeddingError('padding is not zero.');
  let modelId: string;
  let text: string;
  try {
    const utf8 = new TextDecoder('utf-8', { fatal: true });
    modelId = utf8.decode(payload.subarray(HEADER, HEADER + modelBytes));
    text = utf8.decode(payload.subarray(HEADER + modelBytes, HEADER + modelBytes + textBytes));
  } catch {
    throw new EmbeddingError('model id or text is not valid UTF-8.');
  }
  const vector = new Float32Array(dim);
  for (let i = 0; i < dim; i++) vector[i] = dv.getFloat32(vecAt + i * 4, true);
  checkVector(vector, dim, 'a stored embedding');
  return { target: payload.subarray(24, 24 + ID_BYTES), modelId, text, vector };
}

/**
 * The `YAEM` records for `mod`, one per embedded function. `payloads[i]` is the `YARB`
 * payload of `mod.functions[i]`, and each target id is computed from it exactly as the
 * container computes ids. Text that does not lead with the function's own signature
 * line is refused here, at pack time, as well as at search time.
 */
export function embeddingRecords(
  mod: CompiledModule,
  payloads: readonly Uint8Array[],
  embeddings: ModuleEmbeddings,
  sha384: Sha384,
): ManifoldRecordInput[] {
  checkModel(embeddings.modelId, embeddings.dim);
  for (const name of embeddings.byName.keys())
    if (!mod.functions.some((f) => f.name === name))
      throw new EmbeddingError(`an embedding names ${name}, which is not in module ${mod.name}.`);
  const out: ManifoldRecordInput[] = [];
  mod.functions.forEach((fn, i) => {
    const e = embeddings.byName.get(fn.name);
    if (!e) return;
    const line = signatureLine({ ...fn, module: mod.name });
    if (e.text.split('\n', 1)[0] !== line)
      throw new EmbeddingError(
        `the embedded text for ${fn.name} does not lead with its signature "${line}".`,
      );
    checkVector(e.vector, embeddings.dim, `the embedding of ${fn.name}`);
    const target = identify(sha384, CONTEXT.code, [u32le(RECORD_KIND_YARE_BYTECODE), payloads[i]!]);
    out.push({
      kind: RECORD_KIND_YARE_EMBEDDING,
      payload: encodeEmbedding({ target, modelId: embeddings.modelId, text: e.text, vector: e.vector }),
    });
  });
  return out;
}
