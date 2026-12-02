// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Receipts (guide F1): a signed, replayable record of a run.
 *
 * ## What this is for, and what it is not
 *
 * A receipt is what one machine hands another when it wants to be believed. It is not a log — the
 * sandbox journal and the activity log already do logging, and they are for the person who owns the
 * machine. A receipt is for **someone else**: it says *this code, on these inputs, with these weights,
 * produced this result, at this cost*, and it carries a signature so the reader does not have to trust
 * the producer. That is what F1 unblocks — W12's time-travel replay, T8's disputes, T9's shared skill
 * library, T10's audit screen — every one of which involves a second party checking a first party's
 * work.
 *
 * ## The three things that make it checkable
 *
 * 1. **Identity is content.** Everything in a receipt is a content identity (invariant 4), and the
 *    receipt's own identity is the SHA-384 of its canonical bytes. Two producers of the same run must
 *    agree byte for byte, so {@link canonical} sorts keys and drops nothing that was set.
 * 2. **The signature is over the body, not over the id.** A verifier recomputes the id from the body
 *    *and* checks the signature, so a body edited to match a stale id fails both ways.
 * 3. **A result says how far it can be trusted.** `replay` is the tier from
 *    `docs/design/OS-OPEN-QUESTIONS-ANSWERS.md`: `exact` must match bit for bit everywhere, `integer`
 *    is the Q16.16 projection that travels between machines with different float backends, and `none`
 *    is text from a model — labelled, so it is never mistaken for something that replays.
 *
 * ## Why there is no dependency here
 *
 * Ed25519 and SHA-384 are both in WebCrypto, so this needs no library and no `node:` import, and the
 * same code verifies a receipt in the kernel and in the renderer's audit screen. That is deliberate:
 * a receipt only a backend can check is a receipt most people cannot check.
 */

/** How far a result can be trusted to replay. */
export type ReplayTier = 'exact' | 'integer' | 'none';

/**
 * What came out.
 *
 * `id` is the identity every backend must agree on. For an `integer` receipt it is the identity of the
 * Q16.16 projection, so a machine whose floats differ in the last ulp still agrees. `exact` is the
 * machine-exact identity, present when the producer can offer one, and it is what a replay *on the
 * same machine* additionally checks.
 */
export type Outcome =
  | {
      readonly kind: 'value';
      readonly id: string;
      /** The machine-exact identity, when the producer has one to offer. */
      readonly exact?: string;
      /** The result itself as `f64`-bits hex, for a small scalar — so a reader can check without a store. */
      readonly bits?: string;
    }
  | { readonly kind: 'refused'; readonly why: string };

export interface Receipt {
  /** The identity of what ran: the module, program or function. */
  readonly code: string;
  /** The identity of the arguments. */
  readonly inputs: string;
  /** The frozen tensors it read, by identity, in slot order. */
  readonly weights: readonly string[];
  readonly outcome: Outcome;
  /** What it cost, from the one cost table (F4), so two receipts' costs are comparable. */
  readonly cost: number;
  /** What the program needs (F4), so a verifier knows what a replay must provide. */
  readonly features: readonly string[];
  readonly replay: ReplayTier;
  /** The backend that produced it. `exact` means exact *there*, so a replay must know where. */
  readonly backend: string;
  /** When it ran. Inside the signature, so it cannot be edited after the fact. */
  readonly at: number;
}

export interface SignedReceipt {
  readonly receipt: Receipt;
  /** The content identity of the body, recomputed by every verifier rather than trusted. */
  readonly id: string;
  /** The signer's public-key fingerprint, so a verifier knows which key to ask for. */
  readonly key: string;
  /** base64url Ed25519 signature over the canonical body. */
  readonly sig: string;
}

/**
 * The bytes that are hashed and signed.
 *
 * Keys are sorted and `undefined` fields are dropped, because two producers of the same run must
 * produce the same bytes or the identity is not an identity. Numbers are deliberately not special-cased
 * here: a value that has to be exact travels as its `f64` bits in `outcome.bits`, not as a JSON number,
 * because JSON has one spelling for `NaN` and two for zero.
 */
export function canonical(value: unknown): string {
  if (value === undefined) return 'null';
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([, v]) => v !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonical(v)}`).join(',')}}`;
}

const enc = new TextEncoder();
const hex = (bytes: Uint8Array): string => [...bytes].map((b) => b.toString(16).padStart(2, '0')).join('');
const toB64 = (bytes: Uint8Array): string =>
  btoa(String.fromCharCode(...bytes))
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/, '');
const fromB64 = (text: string): Uint8Array =>
  Uint8Array.from(atob(text.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));

export const canonicalBytes = (receipt: Receipt): Uint8Array => enc.encode(canonical(receipt));

/** The identity of any value: `sha384:<hex>` over its canonical bytes. */
export async function contentId(value: unknown): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-384', enc.encode(canonical(value)) as BufferSource);
  return `sha384:${hex(new Uint8Array(digest))}`;
}

/** The identity of a receipt. The same function as any other value's, because it is one. */
export const receiptId = (receipt: Receipt): Promise<string> => contentId(receipt);

/**
 * What a replay compares. A refusal is identified by its reason, so two refusals differ when the
 * reasons differ — an agent that gets "out of budget" instead of "not permitted" should not see that
 * as the same run.
 */
export const outcomeIdentity = (outcome: Outcome): string =>
  outcome.kind === 'value' ? outcome.id : `refused:${outcome.why}`;

// ── Keys and signatures ──────────────────────────────────────────────────────

const ALG = { name: 'Ed25519' } as const;

/**
 * A fresh signing key.
 *
 * Ed25519 specifically, and not a choice the caller makes: a signature scheme that needs a parameter
 * chosen is one where somebody chooses it wrong, and this is a format meant to be verified by people
 * who did not build it.
 */
export const generateReceiptKey = (): Promise<CryptoKeyPair> =>
  crypto.subtle.generateKey(ALG, true, ['sign', 'verify']) as Promise<CryptoKeyPair>;

/** `sha384:<hex>` of the exported public key — what a receipt carries, so a verifier knows which key to ask for. */
export async function publicKeyFingerprint(key: CryptoKey): Promise<string> {
  const spki = new Uint8Array(await crypto.subtle.exportKey('spki', key));
  const digest = await crypto.subtle.digest('SHA-384', spki as BufferSource);
  return `sha384:${hex(new Uint8Array(digest))}`;
}

/** The public key as base64url SPKI, for a key list or a config file. */
export const exportPublicKey = async (key: CryptoKey): Promise<string> =>
  toB64(new Uint8Array(await crypto.subtle.exportKey('spki', key)));

export const importPublicKey = (text: string): Promise<CryptoKey> =>
  crypto.subtle.importKey('spki', fromB64(text) as BufferSource, ALG, true, ['verify']) as Promise<CryptoKey>;

export class ReceiptError extends Error {}

/**
 * Check a receipt before signing or trusting it.
 *
 * The last two rules are the interesting ones. A receipt that cannot replay must not carry a
 * machine-exact identity — that would be a claim it has no way to honour — and one that *claims* exact
 * replay must carry the identity it is claiming, or the claim is only a word.
 */
export function assertReceipt(receipt: Receipt): void {
  const bad = (why: string): never => {
    throw new ReceiptError(why);
  };
  if (!receipt.code) bad('a receipt needs a code identity');
  if (!receipt.inputs) bad('a receipt needs an inputs identity');
  if (!receipt.backend) bad('a receipt needs a backend, because exact means exact there');
  if (!Number.isFinite(receipt.cost) || receipt.cost < 0) bad(`cost must be a finite number ≥ 0, got ${String(receipt.cost)}`);
  if (!Number.isFinite(receipt.at)) bad(`at must be a timestamp, got ${String(receipt.at)}`);
  if (receipt.outcome.kind === 'value' && !receipt.outcome.id) bad('a value outcome needs an identity');
  if (receipt.outcome.kind === 'refused' && !receipt.outcome.why) bad('a refusal needs a reason');
  if (receipt.replay === 'none' && receipt.outcome.kind === 'value' && receipt.outcome.exact !== undefined)
    bad('a receipt that cannot replay must not carry a machine-exact identity');
  if (receipt.replay === 'exact' && receipt.outcome.kind === 'value' && receipt.outcome.exact === undefined)
    bad('a receipt claiming exact replay must carry the machine-exact identity it claims');
}

/** Sign a receipt. The body is validated first: signing something uncheckable only makes it look checked. */
export async function signReceipt(receipt: Receipt, key: CryptoKeyPair): Promise<SignedReceipt> {
  assertReceipt(receipt);
  const sig = new Uint8Array(await crypto.subtle.sign(ALG, key.privateKey, canonicalBytes(receipt) as BufferSource));
  return { receipt, id: await receiptId(receipt), key: await publicKeyFingerprint(key.publicKey), sig: toB64(sig) };
}

export interface ReceiptVerdict {
  readonly ok: boolean;
  /** The identity recomputed from the body, which is the one to compare with what you were told. */
  readonly id: string;
  readonly idMatches: boolean;
  readonly signatureValid: boolean;
  readonly why: string;
}

/**
 * Verify a receipt: recompute the identity from the body, and check the signature over the body.
 *
 * Both, not either. A verifier that trusts the stored `id` accepts a body edited to match it; a
 * verifier that only checks the signature accepts a receipt whose id was swapped by someone who cannot
 * sign. Doing both is what makes an edit detectable at all.
 */
export async function verifyReceipt(signed: SignedReceipt, publicKey: CryptoKey): Promise<ReceiptVerdict> {
  const id = await receiptId(signed.receipt);
  const idMatches = id === signed.id;
  let signatureValid = false;
  try {
    signatureValid = await crypto.subtle.verify(ALG, publicKey, fromB64(signed.sig) as BufferSource, canonicalBytes(signed.receipt) as BufferSource);
  } catch {
    // A malformed signature is a failed signature. It must not become a thrown exception a caller
    // forgets to handle, or "the check threw" quietly becomes "the check passed".
    signatureValid = false;
  }
  const ok = idMatches && signatureValid;
  const why = ok
    ? 'the body hashes to the id it carries, and the signature verifies'
    : !idMatches
      ? 'the body does not hash to the id it carries, so it was edited'
      : 'the signature does not verify against this key';
  return { ok, id, idMatches, signatureValid, why };
}

// ── Replay ───────────────────────────────────────────────────────────────────

export interface ReplayVerdict {
  readonly verdict: 'identical' | 'differs' | 'not-replayable';
  /** When both receipts carry a machine-exact identity, whether that matched too. */
  readonly exactToo?: boolean;
  readonly why: string;
}

/**
 * Compare a fresh run with a receipt of an earlier one.
 *
 * The tier decides what counts. An `integer` receipt compares the Q16.16 projection, which is what
 * travels between machines; an `exact` receipt compares bit for bit; and a `none` receipt is not
 * compared at all — a producer that said it cannot replay has told the truth, and the honest answer is
 * to say so rather than run a comparison that means nothing.
 */
export function replayVerdict(original: Receipt, fresh: Receipt): ReplayVerdict {
  if (original.replay === 'none')
    return { verdict: 'not-replayable', why: 'the receipt declares replay "none": the producer said the result cannot be reproduced' };
  const before = outcomeIdentity(original.outcome);
  const after = outcomeIdentity(fresh.outcome);
  const exactToo =
    original.outcome.kind === 'value' && fresh.outcome.kind === 'value' && original.outcome.exact !== undefined && fresh.outcome.exact !== undefined
      ? original.outcome.exact === fresh.outcome.exact
      : undefined;
  if (before === after)
    return { verdict: 'identical', exactToo, why: original.replay === 'integer' ? 'the integer projection matches' : 'the results match bit for bit' };
  return { verdict: 'differs', exactToo, why: `${before} became ${after}` };
}
