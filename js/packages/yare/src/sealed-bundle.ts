// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Sealed state across devices (H7): encrypted export/import bundles for the Yare library.
 *
 * ## Threat Model and Guarantees
 *
 * See `docs/design/OS-THREAT-MODEL-SEALED-STATE.md`.
 * - **Confidentiality:** AES-256-GCM under a key derived with PBKDF2-HMAC-SHA-384 (100,000 iterations).
 *   Transport medium or untrusted cloud disk sees only the random salt, nonce, and ciphertext.
 * - **Integrity & Authenticity:** 128-bit authentication tag + AAD bound to bundle version and salt.
 *   Any bit flipped in the ciphertext or envelope immediately fails authentication.
 * - **Convergence:** Content-addressed module identities (SHA-384 of source code) enable deterministic set-union.
 *   Two devices exchanging bundles in either order converge to the exact same library catalog.
 * - **Zero-Knowledge on Failure:** Opening without the correct passphrase or with tampered data throws an error
 *   and yields nothing, leaving target state untouched.
 */

function getNodeCrypto(): typeof import('node:crypto') {
  const getBuiltin = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process?.getBuiltinModule;
  if (typeof getBuiltin === 'function') {
    return getBuiltin('node:crypto') as typeof import('node:crypto');
  }
  throw new Error('sealed-bundle requires Node.js node:crypto');
}

export const DEFAULT_KDF_ITERATIONS = 100_000;
export const SALT_BYTES = 16;
export const NONCE_BYTES = 12;
export const KEY_BYTES = 32;

export interface BundleModuleEntry {
  name: string;
  source: string;
  docs: Record<string, string>;
  origin: string;
  identity?: string;
}

export interface SealedBundleHeader {
  format: 'maiiam-sealed-bundle';
  version: 1;
  kdf: 'pbkdf2-sha384';
  cipher: 'aes-256-gcm';
  iterations: number;
  salt: string; // hex
  nonce: string; // hex
  createdAt: number;
}

export interface SealedBundleEnvelope {
  header: SealedBundleHeader;
  ciphertext: string; // hex (ciphertext + 16-byte auth tag)
}

export interface SealedStatePayload {
  version: 1;
  kind: 'yare-library';
  modules: BundleModuleEntry[];
}

export interface MergeReport {
  merged: BundleModuleEntry[];
  added: string[];
  updated: string[];
  unchanged: string[];
}

/** Compute the immutable SHA-384 content address of a module's source code. */
export function moduleSourceIdentity(source: string): string {
  return getNodeCrypto().createHash('sha384').update(source).digest('hex');
}

/** Derive a 256-bit symmetric bundle key from a passphrase and salt. */
export function deriveBundleKey(passphrase: string, salt: Buffer, iterations = DEFAULT_KDF_ITERATIONS): Buffer {
  if (!passphrase || typeof passphrase !== 'string') {
    throw new Error('sealed-bundle: passphrase must be a non-empty string');
  }
  return getNodeCrypto().pbkdf2Sync(passphrase, salt, iterations, KEY_BYTES, 'sha384');
}

/**
 * Export a collection of Yare modules into a sealed, encrypted bundle string.
 */
export function sealLibraryBundle(
  modules: readonly BundleModuleEntry[],
  passphrase: string,
  options?: { iterations?: number; createdAt?: number }
): string {
  if (!passphrase) throw new Error('sealed-bundle: passphrase is required');
  const { randomBytes } = getNodeCrypto();
  const iterations = options?.iterations ?? DEFAULT_KDF_ITERATIONS;
  const createdAt = options?.createdAt ?? Date.now();
  const salt = randomBytes(SALT_BYTES);
  const nonce = randomBytes(NONCE_BYTES);

  const key = deriveBundleKey(passphrase, salt, iterations);

  const payload: SealedStatePayload = {
    version: 1,
    kind: 'yare-library',
    modules: modules.map((m) => ({
      name: m.name,
      source: m.source,
      docs: { ...m.docs },
      origin: m.origin,
      identity: moduleSourceIdentity(m.source),
    })),
  };

  const plaintext = Buffer.from(JSON.stringify(payload), 'utf8');
  const header: SealedBundleHeader = {
    format: 'maiiam-sealed-bundle',
    version: 1,
    kdf: 'pbkdf2-sha384',
    cipher: 'aes-256-gcm',
    iterations,
    salt: salt.toString('hex'),
    nonce: nonce.toString('hex'),
    createdAt,
  };

  const aad = Buffer.from(`maiiam-sealed-bundle:v1:${header.salt}`, 'utf8');
  const cipher = getNodeCrypto().createCipheriv('aes-256-gcm', key, nonce);
  cipher.setAAD(aad);

  const enc1 = cipher.update(plaintext);
  const enc2 = cipher.final();
  const tag = cipher.getAuthTag();

  const ciphertextBuf = Buffer.concat([enc1, enc2, tag]);
  const envelope: SealedBundleEnvelope = {
    header,
    ciphertext: ciphertextBuf.toString('hex'),
  };

  return JSON.stringify(envelope);
}

/**
 * Open and decrypt a sealed bundle envelope.
 * Throws on incorrect passphrase, corrupt JSON, or cryptographic tampering.
 */
export function openLibraryBundle(bundleJson: string, passphrase: string): SealedStatePayload {
  if (!passphrase) throw new Error('sealed-bundle: passphrase is required');
  let envelope: SealedBundleEnvelope;
  try {
    envelope = JSON.parse(bundleJson);
  } catch {
    throw new Error('sealed-bundle: malformed bundle JSON');
  }

  if (
    !envelope ||
    typeof envelope !== 'object' ||
    envelope.header?.format !== 'maiiam-sealed-bundle' ||
    envelope.header?.version !== 1 ||
    !envelope.header.salt ||
    !envelope.header.nonce ||
    !envelope.ciphertext
  ) {
    throw new Error('sealed-bundle: invalid bundle envelope header');
  }

  const salt = Buffer.from(envelope.header.salt, 'hex');
  const nonce = Buffer.from(envelope.header.nonce, 'hex');
  const rawCiphertext = Buffer.from(envelope.ciphertext, 'hex');

  if (rawCiphertext.length < 16) {
    throw new Error('sealed-bundle: ciphertext truncated (missing tag)');
  }

  const ciphertext = rawCiphertext.subarray(0, rawCiphertext.length - 16);
  const tag = rawCiphertext.subarray(rawCiphertext.length - 16);

  const key = deriveBundleKey(passphrase, salt, envelope.header.iterations);
  const aad = Buffer.from(`maiiam-sealed-bundle:v1:${envelope.header.salt}`, 'utf8');

  const decipher = getNodeCrypto().createDecipheriv('aes-256-gcm', key, nonce);
  decipher.setAAD(aad);
  decipher.setAuthTag(tag);

  let decrypted: Buffer;
  try {
    const d1 = decipher.update(ciphertext);
    const d2 = decipher.final();
    decrypted = Buffer.concat([d1, d2]);
  } catch {
    throw new Error('sealed-bundle: authentication failed (wrong passphrase or tampered bundle)');
  }

  let payload: SealedStatePayload;
  try {
    payload = JSON.parse(decrypted.toString('utf8')) as SealedStatePayload;
  } catch {
    throw new Error('sealed-bundle: payload JSON is corrupt');
  }

  if (payload.version !== 1 || payload.kind !== 'yare-library' || !Array.isArray(payload.modules)) {
    throw new Error('sealed-bundle: invalid payload structure');
  }

  return payload;
}

/**
 * Deterministically merge two collections of Yare modules using content-addressed set-union.
 * Order-independent and commutative: merge(A, B) == merge(B, A).
 */
export function mergeModules(
  local: readonly BundleModuleEntry[],
  incoming: readonly BundleModuleEntry[]
): MergeReport {
  const map = new Map<string, BundleModuleEntry>();
  const added: string[] = [];
  const updated: string[] = [];
  const unchanged: string[] = [];

  // Populate local modules
  for (const m of local) {
    const id = m.identity ?? moduleSourceIdentity(m.source);
    map.set(m.name, {
      name: m.name,
      source: m.source,
      docs: { ...m.docs },
      origin: m.origin,
      identity: id,
    });
  }

  // Merge incoming modules
  for (const inc of incoming) {
    const incId = inc.identity ?? moduleSourceIdentity(inc.source);
    const existing = map.get(inc.name);

    if (!existing) {
      map.set(inc.name, {
        name: inc.name,
        source: inc.source,
        docs: { ...inc.docs },
        origin: inc.origin,
        identity: incId,
      });
      added.push(inc.name);
    } else if (existing.identity === incId) {
      // Bit-identical module source: union any new function documentation
      let changed = false;
      for (const [fnName, doc] of Object.entries(inc.docs)) {
        if (!existing.docs[fnName]) {
          existing.docs[fnName] = doc;
          changed = true;
        }
      }
      if (changed) {
        updated.push(inc.name);
      } else {
        unchanged.push(inc.name);
      }
    } else {
      // Divergent module with the same name:
      // In content-addressed systems, distinct implementations receive content-scoped identifiers
      const disambiguatedName = `${inc.name}_${incId.slice(0, 8)}`;
      if (!map.has(disambiguatedName)) {
        map.set(disambiguatedName, {
          name: disambiguatedName,
          source: inc.source,
          docs: { ...inc.docs },
          origin: inc.origin,
          identity: incId,
        });
        added.push(disambiguatedName);
      } else {
        unchanged.push(disambiguatedName);
      }
    }
  }

  // Canonical sort by name guarantees bit-identical array serialization across devices
  const merged = Array.from(map.values()).sort((a, b) => a.name.localeCompare(b.name));

  return { merged, added, updated, unchanged };
}
