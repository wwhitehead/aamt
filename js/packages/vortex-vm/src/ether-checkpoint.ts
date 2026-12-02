// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The Ether checkpoint: five payload sections inside one verifiable `.aamt` record.
 *
 * ## Layout
 *
 * ```text
 *  0   u8[4]  "ETHR"
 *  4   u16    version (1)
 *  6   u16    headerBytes (128)
 *  8   u16    inputDim (32 v1, 49 v2)
 *  10  u16    hiddenDim (64)
 *  12  u16    actionCount
 *  14  u16    layerCount (5)
 *  16  u32    w1Bytes          int8, hiddenDim × inputDim
 *  20  u32    b1Bytes          int32 LE, hiddenDim
 *  24  u32    embeddingBytes   int8, actionCount × hiddenDim
 *  28  u32    actionBiasBytes  int32 LE, actionCount
 *  32  u32    nameBytes        u16 length + UTF-8, per action
 *  36  u32    payloadBytes
 *  40  u8[48] payload SHA-384
 *  88  u8[40] reserved (zero)
 *  128 payload sections, in the order above
 * ```
 *
 * The five sections are the "five layers" of the baked encoder. The surrounding `.aamt` model
 * layer adds a second, independent SHA-384 (the container `fileId`) over the whole file, so a
 * checkpoint is verified twice: once as a container, once as an encoder.
 *
 * ## Why a section table rather than a tensor format
 *
 * The encoder is small (about 64 KB) and fixed-shape. A generic tensor reader would be more format
 * than payload, and every optional feature of a generic format is a new branch that can disagree
 * between the trainer and the runtime. The five lengths are explicit; a decoder that sees any other
 * shape refuses the file rather than interpolating.
 *
 * ## Determinism
 *
 * Encoding is a pure function of the weights, the action names and the SHA-384 port. Re-packing the
 * same checkpoint produces the same bytes, which is what lets the descriptor be an identity rather
 * than a receipt.
 */
import { ETHER_HIDDEN_DIM, ETHER_INPUT_DIMS, type EtherCheckpoint } from './ether-encoder';

/** `"ETHR"`. */
export const ETHER_CHECKPOINT_MAGIC = Uint8Array.of(0x45, 0x54, 0x48, 0x52);

export const ETHER_CHECKPOINT_VERSION = 1;
export const ETHER_CHECKPOINT_HEADER_BYTES = 128;
export const ETHER_CHECKPOINT_LAYER_COUNT = 5;

const H_MAGIC = 0;
const H_VERSION = 4;
const H_HEADER_BYTES = 6;
const H_INPUT_DIM = 8;
const H_HIDDEN_DIM = 10;
const H_ACTION_COUNT = 12;
const H_LAYER_COUNT = 14;
const H_W1_BYTES = 16;
const H_B1_BYTES = 20;
const H_EMB_BYTES = 24;
const H_BIAS_BYTES = 28;
const H_NAME_BYTES = 32;
const H_PAYLOAD_BYTES = 36;
const H_DIGEST = 40;

/** SHA-384 over the concatenation of the five payload sections, 48 bytes. */
export type EtherSha384 = (parts: readonly Uint8Array[]) => Uint8Array;

export class EtherCheckpointError extends Error {
  constructor(message: string) {
    super(`ether-checkpoint: ${message}`);
    this.name = 'EtherCheckpointError';
  }
}

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: true });

const hex = (bytes: Uint8Array): string => [...bytes].map((b) => b.toString(16).padStart(2, '0')).join('');

function sameBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i++) if (a[i] !== b[i]) return false;
  return true;
}

function checkedDimensions(inputDim: number, hiddenDim: number): void {
  if (!ETHER_INPUT_DIMS.includes(inputDim as (typeof ETHER_INPUT_DIMS)[number]))
    throw new EtherCheckpointError(`inputDim is ${inputDim}; this runtime supports ${ETHER_INPUT_DIMS.join(' or ')}.`);
  if (hiddenDim !== ETHER_HIDDEN_DIM)
    throw new EtherCheckpointError(`hiddenDim is ${hiddenDim}; this runtime is fixed at ${ETHER_HIDDEN_DIM}.`);
}

function checkedActions(actions: readonly string[]): Uint8Array[] {
  if (actions.length < 1 || actions.length > 255)
    throw new EtherCheckpointError(`a checkpoint needs 1–255 actions, got ${actions.length}.`);
  const seen = new Set<string>();
  return actions.map((id, i) => {
    if (!id) throw new EtherCheckpointError(`action ${i} has an empty id.`);
    if (seen.has(id)) throw new EtherCheckpointError(`action "${id}" appears twice.`);
    seen.add(id);
    const bytes = encoder.encode(id);
    if (bytes.byteLength > 255) throw new EtherCheckpointError(`action "${id}" is longer than 255 UTF-8 bytes.`);
    return bytes;
  });
}

function checkedBiases(bias: Int32Array, what: string): void {
  for (let i = 0; i < bias.length; i++) {
    const v = bias[i] ?? 0;
    if (!Number.isInteger(v) || v < -(1 << 30) || v > 1 << 30)
      throw new EtherCheckpointError(`${what}[${i}] is ${String(v)}; int32 biases must satisfy |b| ≤ 2^30.`);
  }
}

/**
 * Encode a checkpoint to bytes. The caller supplies the SHA-384 port; there is no dependency on
 * `node:crypto` in this package, so the same function runs in a worker and in the kernel.
 */
export function encodeEtherCheckpoint(checkpoint: EtherCheckpoint, sha384: EtherSha384): Uint8Array {
  checkedDimensions(checkpoint.inputDim, checkpoint.hiddenDim);
  const names = checkedActions(checkpoint.actions);
  const w1Bytes = checkpoint.w1.byteLength;
  const b1Bytes = checkpoint.b1.byteLength;
  const embBytes = checkpoint.actionEmbeddings.byteLength;
  const biasBytes = checkpoint.actionBias.byteLength;
  if (w1Bytes !== checkpoint.hiddenDim * checkpoint.inputDim)
    throw new EtherCheckpointError(`w1 has ${w1Bytes} bytes; expected ${checkpoint.hiddenDim * checkpoint.inputDim}.`);
  if (b1Bytes !== checkpoint.hiddenDim * 4)
    throw new EtherCheckpointError(`b1 has ${b1Bytes} bytes; expected ${checkpoint.hiddenDim * 4}.`);
  if (embBytes !== checkpoint.actions.length * checkpoint.hiddenDim)
    throw new EtherCheckpointError(
      `embeddings have ${embBytes} bytes; expected ${checkpoint.actions.length * checkpoint.hiddenDim}.`,
    );
  if (biasBytes !== checkpoint.actions.length * 4)
    throw new EtherCheckpointError(`actionBias has ${biasBytes} bytes; expected ${checkpoint.actions.length * 4}.`);
  checkedBiases(checkpoint.b1, 'b1');
  checkedBiases(checkpoint.actionBias, 'actionBias');

  const namesLength = names.reduce((n, b) => n + 2 + b.byteLength, 0);
  const payloadBytes = w1Bytes + b1Bytes + embBytes + biasBytes + namesLength;
  const out = new Uint8Array(ETHER_CHECKPOINT_HEADER_BYTES + payloadBytes);
  const dv = new DataView(out.buffer);
  out.set(ETHER_CHECKPOINT_MAGIC, H_MAGIC);
  dv.setUint16(H_VERSION, ETHER_CHECKPOINT_VERSION, true);
  dv.setUint16(H_HEADER_BYTES, ETHER_CHECKPOINT_HEADER_BYTES, true);
  dv.setUint16(H_INPUT_DIM, checkpoint.inputDim, true);
  dv.setUint16(H_HIDDEN_DIM, checkpoint.hiddenDim, true);
  dv.setUint16(H_ACTION_COUNT, checkpoint.actions.length, true);
  dv.setUint16(H_LAYER_COUNT, ETHER_CHECKPOINT_LAYER_COUNT, true);
  dv.setUint32(H_W1_BYTES, w1Bytes, true);
  dv.setUint32(H_B1_BYTES, b1Bytes, true);
  dv.setUint32(H_EMB_BYTES, embBytes, true);
  dv.setUint32(H_BIAS_BYTES, biasBytes, true);
  dv.setUint32(H_NAME_BYTES, namesLength, true);
  dv.setUint32(H_PAYLOAD_BYTES, payloadBytes, true);

  let at = ETHER_CHECKPOINT_HEADER_BYTES;
  out.set(checkpoint.w1, at);
  at += w1Bytes;
  out.set(new Uint8Array(checkpoint.b1.buffer, checkpoint.b1.byteOffset, checkpoint.b1.byteLength), at);
  at += b1Bytes;
  out.set(checkpoint.actionEmbeddings, at);
  at += embBytes;
  out.set(new Uint8Array(checkpoint.actionBias.buffer, checkpoint.actionBias.byteOffset, checkpoint.actionBias.byteLength), at);
  at += biasBytes;
  for (const name of names) {
    dv.setUint16(at, name.byteLength, true);
    at += 2;
    out.set(name, at);
    at += name.byteLength;
  }
  const digest = sha384([out.subarray(ETHER_CHECKPOINT_HEADER_BYTES)]);
  if (digest.byteLength !== 48) throw new EtherCheckpointError('the SHA-384 port returned a non-48-byte digest.');
  out.set(digest, H_DIGEST);
  return out;
}


export interface DecodeEtherOptions {
  /** The SHA-384 port. When present, the stored descriptor is verified before any weight is trusted. */
  readonly sha384?: EtherSha384;
  /** Set false only for a fixture whose descriptor is intentionally absent. Default true. */
  readonly verifyDigest?: boolean;
}

/**
 * Decode and verify a checkpoint.
 *
 * Verification order is magic → header → section lengths → digest → actions. The digest is checked
 * before the action table is parsed, so a corrupt file cannot choose its own action list.
 */
export function decodeEtherCheckpoint(bytes: Uint8Array, options: DecodeEtherOptions = {}): EtherCheckpoint {
  if (bytes.byteLength < ETHER_CHECKPOINT_HEADER_BYTES)
    throw new EtherCheckpointError(`file is ${bytes.byteLength} bytes; the header alone is ${ETHER_CHECKPOINT_HEADER_BYTES}.`);
  if (!sameBytes(bytes.subarray(0, 4), ETHER_CHECKPOINT_MAGIC))
    throw new EtherCheckpointError('magic is not "ETHR"; this is not an Ether encoder checkpoint.');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint16(H_VERSION, true);
  if (version !== ETHER_CHECKPOINT_VERSION)
    throw new EtherCheckpointError(`version ${version} is not supported (expected ${ETHER_CHECKPOINT_VERSION}).`);
  const headerBytes = dv.getUint16(H_HEADER_BYTES, true);
  if (headerBytes !== ETHER_CHECKPOINT_HEADER_BYTES)
    throw new EtherCheckpointError(`headerBytes is ${headerBytes}; expected ${ETHER_CHECKPOINT_HEADER_BYTES}.`);
  const inputDim = dv.getUint16(H_INPUT_DIM, true);
  const hiddenDim = dv.getUint16(H_HIDDEN_DIM, true);
  checkedDimensions(inputDim, hiddenDim);
  const layerCount = dv.getUint16(H_LAYER_COUNT, true);
  if (layerCount !== ETHER_CHECKPOINT_LAYER_COUNT)
    throw new EtherCheckpointError(`layerCount is ${layerCount}; expected ${ETHER_CHECKPOINT_LAYER_COUNT}.`);
  const actionCount = dv.getUint16(H_ACTION_COUNT, true);
  if (actionCount < 1 || actionCount > 255)
    throw new EtherCheckpointError(`actionCount is ${actionCount}; expected 1–255.`);

  const w1Bytes = dv.getUint32(H_W1_BYTES, true);
  const b1Bytes = dv.getUint32(H_B1_BYTES, true);
  const embBytes = dv.getUint32(H_EMB_BYTES, true);
  const biasBytes = dv.getUint32(H_BIAS_BYTES, true);
  const nameBytes = dv.getUint32(H_NAME_BYTES, true);
  const payloadBytes = dv.getUint32(H_PAYLOAD_BYTES, true);
  const expectedW1 = hiddenDim * inputDim;
  const expectedB1 = hiddenDim * 4;
  const expectedEmb = actionCount * hiddenDim;
  const expectedBias = actionCount * 4;
  if (w1Bytes !== expectedW1) throw new EtherCheckpointError(`w1 section is ${w1Bytes} bytes; expected ${expectedW1}.`);
  if (b1Bytes !== expectedB1) throw new EtherCheckpointError(`b1 section is ${b1Bytes} bytes; expected ${expectedB1}.`);
  if (embBytes !== expectedEmb) throw new EtherCheckpointError(`embedding section is ${embBytes} bytes; expected ${expectedEmb}.`);
  if (biasBytes !== expectedBias) throw new EtherCheckpointError(`actionBias section is ${biasBytes} bytes; expected ${expectedBias}.`);
  if (nameBytes < actionCount * 2) throw new EtherCheckpointError(`action-name section is too short for ${actionCount} actions.`);
  const sections = w1Bytes + b1Bytes + embBytes + biasBytes + nameBytes;
  if (payloadBytes !== sections)
    throw new EtherCheckpointError(`payloadBytes is ${payloadBytes}; the five sections total ${sections}.`);
  if (bytes.byteLength !== ETHER_CHECKPOINT_HEADER_BYTES + payloadBytes)
    throw new EtherCheckpointError(
      `file is ${bytes.byteLength} bytes; header + payload is ${ETHER_CHECKPOINT_HEADER_BYTES + payloadBytes}.`,
    );

  const payload = bytes.subarray(ETHER_CHECKPOINT_HEADER_BYTES);
  const stored = bytes.subarray(H_DIGEST, H_DIGEST + 48);
  const verify = options.verifyDigest !== false;
  if (verify && !options.sha384)
    throw new EtherCheckpointError('no SHA-384 port was supplied, so the descriptor cannot be verified.');
  if (verify && options.sha384) {
    const digest = options.sha384([payload]);
    if (digest.byteLength !== 48) throw new EtherCheckpointError('the SHA-384 port returned a non-48-byte digest.');
    if (!sameBytes(digest, stored)) throw new EtherCheckpointError('payload descriptor does not match; the file is corrupt or forged.');
  }

  let at = 0;
  const w1 = new Int8Array(payload.slice(at, at + w1Bytes).buffer);
  at += w1Bytes;
  const b1 = new Int32Array(payload.slice(at, at + b1Bytes).buffer);
  at += b1Bytes;
  const actionEmbeddings = new Int8Array(payload.slice(at, at + embBytes).buffer);
  at += embBytes;
  const actionBias = new Int32Array(payload.slice(at, at + biasBytes).buffer);
  at += biasBytes;
  const namesAt = ETHER_CHECKPOINT_HEADER_BYTES + at;
  const actions: string[] = [];
  let cursor = namesAt;
  for (let i = 0; i < actionCount; i++) {
    if (cursor + 2 > bytes.byteLength) throw new EtherCheckpointError(`action ${i} length is truncated.`);
    const length = dv.getUint16(cursor, true);
    cursor += 2;
    if (cursor + length > bytes.byteLength) throw new EtherCheckpointError(`action ${i} name is truncated.`);
    try {
      actions.push(decoder.decode(bytes.subarray(cursor, cursor + length)));
    } catch {
      throw new EtherCheckpointError(`action ${i} name is not valid UTF-8.`);
    }
    cursor += length;
  }
  if (cursor !== bytes.byteLength)
    throw new EtherCheckpointError(`${bytes.byteLength - cursor} trailing bytes after the action names.`);

  return {
    inputDim,
    hiddenDim,
    actions,
    w1,
    b1,
    actionEmbeddings,
    actionBias,
    descriptor: hex(stored),
  };
}

