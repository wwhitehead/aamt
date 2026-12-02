// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Zero-Prefill Sealed Mind Teleport (`@aamt/yare`)
 *
 * Bridges `sealed-bundle.ts` (AES-256-GCM + PBKDF2-HMAC-SHA-384) with
 * `voxel-runtime`'s `ConversationSnapshot` binary state (KV cache + GatedDeltaNet
 * linear/conv states + int8 scales + token prefix hash).
 *
 * Allows a live multi-turn model mind to be sealed on one device and unsealed
 * on another with cryptographic authenticity and layout/checkpoint verification,
 * resuming mid-thought with 0ms prompt re-prefill.
 */

import { DEFAULT_KDF_ITERATIONS, KEY_BYTES, NONCE_BYTES, SALT_BYTES } from './sealed-bundle';

function getNodeCrypto(): typeof import('node:crypto') {
  const getBuiltin = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process?.getBuiltinModule;
  if (typeof getBuiltin === 'function') {
    return getBuiltin('node:crypto') as typeof import('node:crypto');
  }
  throw new Error('sealed-mind requires Node.js node:crypto');
}

export interface SealedMindMetadata {
  readonly checkpoint: string;
  readonly layout: string;
  readonly prefixHash: string;
  readonly tokenCount: number;
  readonly originDevice: string;
  readonly createdAt: number;
}

export interface SealedMindHeader {
  readonly format: 'maiiam-sealed-mind';
  readonly version: 1;
  readonly kdf: 'pbkdf2-sha384';
  readonly cipher: 'aes-256-gcm';
  readonly iterations: number;
  readonly salt: string;
  readonly nonce: string;
  readonly meta: SealedMindMetadata;
}

export interface SealedMindCapsule {
  readonly header: SealedMindHeader;
  readonly ciphertext: string;
}

export interface SealMindOptions {
  readonly passphrase: string;
  readonly checkpoint: string;
  readonly layout: string;
  readonly prefixHash: string;
  readonly tokenCount: number;
  readonly originDevice?: string;
  readonly iterations?: number;
}

export interface UnsealMindExpectation {
  readonly checkpoint?: string;
  readonly layout?: string;
  readonly prefixHash?: string;
}

export interface UnsealedMindResult {
  readonly meta: SealedMindMetadata;
  readonly snapshotBytes: Uint8Array;
}

function deriveMindKey(passphrase: string, salt: Buffer, iterations: number): Buffer {
  return getNodeCrypto().pbkdf2Sync(passphrase, salt, iterations, KEY_BYTES, 'sha384');
}

function buildMindAad(header: Omit<SealedMindHeader, 'nonce'>): Buffer {
  return Buffer.from(
    `maiiam-sealed-mind:v1:${header.salt}:${header.meta.checkpoint}:${header.meta.layout}:${header.meta.prefixHash}`,
    'utf8',
  );
}

/**
 * Seal a serialized ConversationSnapshot (`MAIIAMCS`) into an authenticated,
 * cross-device AES-256-GCM capsule.
 */
export function sealConversationMind(
  snapshotBytes: Uint8Array,
  options: SealMindOptions,
): string {
  if (!options.passphrase) throw new Error('sealed-mind: passphrase is required');
  if (snapshotBytes.byteLength === 0) throw new Error('sealed-mind: snapshotBytes is empty');

  const crypto = getNodeCrypto();
  const iterations = options.iterations ?? DEFAULT_KDF_ITERATIONS;
  const salt = crypto.randomBytes(SALT_BYTES);
  const nonce = crypto.randomBytes(NONCE_BYTES);
  const key = deriveMindKey(options.passphrase, salt, iterations);

  const meta: SealedMindMetadata = {
    checkpoint: options.checkpoint,
    layout: options.layout,
    prefixHash: options.prefixHash,
    tokenCount: options.tokenCount,
    originDevice: options.originDevice ?? 'local',
    createdAt: Date.now(),
  };

  const header: SealedMindHeader = {
    format: 'maiiam-sealed-mind',
    version: 1,
    kdf: 'pbkdf2-sha384',
    cipher: 'aes-256-gcm',
    iterations,
    salt: salt.toString('hex'),
    nonce: nonce.toString('hex'),
    meta,
  };

  const cipher = crypto.createCipheriv('aes-256-gcm', key, nonce);
  cipher.setAAD(buildMindAad(header));

  const enc1 = cipher.update(Buffer.from(snapshotBytes.buffer, snapshotBytes.byteOffset, snapshotBytes.byteLength));
  const enc2 = cipher.final();
  const tag = cipher.getAuthTag();

  const capsule: SealedMindCapsule = {
    header,
    ciphertext: Buffer.concat([enc1, enc2, tag]).toString('hex'),
  };
  return JSON.stringify(capsule);
}

/**
 * Unseal and authenticate a cross-device Mind Capsule, validating optional
 * checkpoint/layout/prefixHash expectations before returning the snapshot bytes.
 */
export function unsealConversationMind(
  capsuleJson: string,
  passphrase: string,
  expected: UnsealMindExpectation = {},
): UnsealedMindResult {
  if (!passphrase) throw new Error('sealed-mind: passphrase is required');

  let capsule: SealedMindCapsule;
  try {
    capsule = JSON.parse(capsuleJson);
  } catch {
    throw new Error('sealed-mind: malformed capsule JSON');
  }

  if (
    !capsule ||
    typeof capsule !== 'object' ||
    capsule.header?.format !== 'maiiam-sealed-mind' ||
    capsule.header?.version !== 1 ||
    !capsule.header.salt ||
    !capsule.header.nonce ||
    !capsule.header.meta ||
    !capsule.ciphertext
  ) {
    throw new Error('sealed-mind: invalid capsule header');
  }

  const { meta } = capsule.header;
  if (expected.checkpoint && meta.checkpoint !== expected.checkpoint) {
    throw new Error(`sealed-mind: checkpoint mismatch (got ${meta.checkpoint}, expected ${expected.checkpoint})`);
  }
  if (expected.layout && meta.layout !== expected.layout) {
    throw new Error(`sealed-mind: layout mismatch (got ${meta.layout}, expected ${expected.layout})`);
  }
  if (expected.prefixHash && meta.prefixHash !== expected.prefixHash) {
    throw new Error(`sealed-mind: prefixHash mismatch`);
  }

  const salt = Buffer.from(capsule.header.salt, 'hex');
  const nonce = Buffer.from(capsule.header.nonce, 'hex');
  const raw = Buffer.from(capsule.ciphertext, 'hex');
  if (raw.length < 16) throw new Error('sealed-mind: truncated ciphertext');

  const enc = raw.subarray(0, raw.length - 16);
  const tag = raw.subarray(raw.length - 16);
  const key = deriveMindKey(passphrase, salt, capsule.header.iterations);

  const decipher = getNodeCrypto().createDecipheriv('aes-256-gcm', key, nonce);
  decipher.setAAD(buildMindAad(capsule.header));
  decipher.setAuthTag(tag);

  const plain = Buffer.concat([decipher.update(enc), decipher.final()]);
  return {
    meta,
    snapshotBytes: new Uint8Array(plain.buffer, plain.byteOffset, plain.byteLength),
  };
}
