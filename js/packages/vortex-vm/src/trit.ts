// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — the signed-trit register.
 *
 * WP-36: `z = (p, a, c)` with `p ∈ {−1, 0, +1}` and `a, c ∈ [0,1]`.
 *
 * ## Why this is a register and not a float
 *
 * `p = 0` means **unresolved, neutral, or absent** — never "false". That
 * three-way distinction is the entire reason the type exists, and a single
 * `f32` cannot carry it: `0.0` as "no observation" and `0.0` as "two opposing
 * observations cancelled" are the same value and mean opposite things. WP-36
 * §13 names that as the category error the type is built to prevent, and the
 * typed extension `z⁺ = (p, a, c, σ, ω)` — `σ` a status, `ω` the producing
 * operation — exists so audit and repair can tell the two apart.
 *
 * So the datapath read is the compact `(p,a,c)` projection, and the audit record
 * is wider than the numeric output. A consumer that needs to know *why* a state
 * is neutral must read the trace, not the register, and this module returns the
 * operation that produced every result for exactly that reason.
 *
 * ## What this is not
 *
 * It is **not** a balanced-ternary number system. There is no radix here, no
 * digit packing across trits, and no arithmetic on trit *words*; `p` is a
 * nominal single-symbol field. The trit-ness is a three-valued tag with
 * structure, not a numeral.
 *
 * It is also explicitly **not a lattice**. WP-36 §6: "The state space is a
 * partial evidence algebra, not a ring," and §6's associativity is *deliberately
 * not claimed* — if `z₁` and `z₂` conflict, merging a third state may be a
 * repair, a second conflict, or a quarantine depending on policy. Conflict is
 * **non-conservative and irreversible**: it destroys both input polarities into
 * `p = 0` and no operator in the algebra recovers them. That is the opposite of a
 * lattice, where join is recoverable by construction, so a backend must not be
 * built expecting monotonicity, idempotence or absorption.
 *
 * **And it is unmeasured.** WP-36 §15: "No experiment in §4, §9, or §12 has been
 * run; every comparison described is a required protocol, not a reported
 * result." §14 states the falsification target honestly: "If it merely
 * reproduces a scalar margin with more metadata, it is an audit
 * representation—not a mathematical performance innovation—and should be
 * described that way." This module implements the algebra and nothing more, and
 * the ISA places it on the **control plane** for exactly that reason — it is
 * cheap, it is exact, and it is not on the numeric critical path.
 */

import { fromQ15, toQ15, type TritReg } from './register';

export type { TritReg };

/** Polarity. `0` is *unresolved / neutral / absent*, not "false". */
export type Polarity = -1 | 0 | 1;

/** The compact numeric projection. */
export interface SignedState {
  readonly polarity: Polarity;
  /** Activation / relevance, `[0,1]`. */
  readonly activation: number;
  /** Confidence, `[0,1]`. */
  readonly confidence: number;
}

/** WP-36 §13's typed extension. Audit reads this; routing reads the projection. */
export type SignedStatus = 'absent' | 'neutral' | 'cancelled' | 'unresolved';
export type SignedOperation = 'observe' | 'invert' | 'agree' | 'conflict' | 'neutral-merge' | 'replay';

export interface TypedSignedState extends SignedState {
  readonly status: SignedStatus;
  readonly operation: SignedOperation;
}

export type MergeKind = 'agree' | 'conflict' | 'neutral';

/** The outcome of a merge, including the record that makes it auditable. */
export interface MergeResult {
  readonly state: SignedState;
  readonly kind: MergeKind;
  /** Sorted, deduplicated. A permutation of the input must not change this. */
  readonly evidenceIds: readonly string[];
  /** Identifies the policy. Changes the record even when the numbers match. */
  readonly policyHash: string;
  /** The operation that produced `state`. */
  readonly operation: SignedOperation;
}

export class SignedStateError extends Error {
  constructor(message: string) {
    super(`vortex-vm: ${message}`);
    this.name = 'SignedStateError';
  }
}

const inRange01 = (x: number): boolean => Number.isFinite(x) && x >= 0 && x <= 1;

// ── Packing ────────────────────────────────────────────────────────────────

/**
 * Pack a signed state into one `u32`.
 *
 * Layout is documented on {@link TritReg}. The short version: two bits of
 * polarity as `p+1`, then `Q0.15` activation, then `Q0.15` confidence.
 *
 * **The precision trade is real and is stated rather than buried.** `a` and `c`
 * are quantised to `2⁻¹⁵ ≈ 3.05e-5`, and that quantisation — not the product in
 * `s(z) = p·a·c` — is the dominant error in a packed read. It is acceptable here
 * because the two consumers are an *address bit* and an *audit record*, neither
 * of which resolves better than `2⁻¹⁵` anyway. It would **not** be acceptable for
 * the numeric projection on a critical path, which is why
 * {@link Machine.decodeTrit} returns the unpacked `f64` triple and the ISA's
 * `TRIT_SUPPORT` reads it from the unpacked form rather than from the packed
 * word — see `machine.ts`.
 */
export function packTrit(z: SignedState): TritReg {
  if (z.polarity !== -1 && z.polarity !== 0 && z.polarity !== 1) {
    throw new SignedStateError(`polarity must be -1, 0, or 1 (got ${z.polarity}).`);
  }
  if (!inRange01(z.activation)) throw new SignedStateError(`activation must be finite in [0,1] (got ${z.activation}).`);
  if (!inRange01(z.confidence)) throw new SignedStateError(`confidence must be finite in [0,1] (got ${z.confidence}).`);
  // Field masks are 0x7FFF, not 0xFFFF: 15 bits each, with bit 30 belonging to
  // the polarity above. See the note beside `Q15_MASK` in register.ts.
  const packed = ((z.polarity + 1) << 30) | ((toQ15(z.activation) & 0x7fff) << 15) | (toQ15(z.confidence) & 0x7fff);
  return { packed: packed >>> 0 };
}

/**
 * Unpack a `u32` back into a signed state.
 *
 * The inverse is exact **on the `Q0.15` grid**: `unpack(pack(z))` returns the
 * nearest representable state to `z`, not `z`. The error is bounded by `2⁻¹⁵` on
 * each field. Anything that needs the original exactly must keep it — which is
 * what the `evidenceIds` and `policyHash` on a merge result are for.
 */
export function unpackTrit(reg: TritReg): SignedState {
  const packed = reg.packed >>> 0;
  const raw = ((packed >>> 30) & 0x3) as number;
  return {
    polarity: (raw === 3 ? 0 : raw - 1) as Polarity,
    activation: fromQ15((packed >>> 15) & 0x7fff),
    confidence: fromQ15(packed & 0x7fff),
  };
}

/** Polarity of a packed word, without unpacking the rest. One shift and a mask. */
export const packedPolarity = (reg: TritReg): Polarity => {
  const raw = ((reg.packed >>> 30) & 0x3) as number;
  return (raw === 3 ? 0 : raw - 1) as Polarity;
};

// ── Validation ─────────────────────────────────────────────────────────────

/** True iff `z` has a valid polarity and `a, c ∈ [0,1]` with no NaN or Infinity. */
export function isValidSignedState(z: SignedState): boolean {
  return (z.polarity === -1 || z.polarity === 0 || z.polarity === 1) && inRange01(z.activation) && inRange01(z.confidence);
}

/**
 * Throw on NaN, Infinity, an out-of-range field, or an unknown polarity.
 *
 * **Loud, not clamped.** That is the opposite of what this ISA does to a TERA
 * axis, and the asymmetry is deliberate: a coordinate has a sensible nearest
 * valid value, so clamping it is a repair; a polarity has none — "nearest" to
 * an out-of-range polarity would be a guess about meaning, which is the one
 * thing a control-plane type must never do.
 */
export function validateSignedState(z: SignedState, label = 'state'): void {
  if (z.polarity !== -1 && z.polarity !== 0 && z.polarity !== 1) {
    throw new SignedStateError(`${label}: polarity must be -1, 0, or 1 (got ${z.polarity}).`);
  }
  if (!inRange01(z.activation)) throw new SignedStateError(`${label}: activation must be finite in [0,1] (got ${z.activation}).`);
  if (!inRange01(z.confidence)) throw new SignedStateError(`${label}: confidence must be finite in [0,1] (got ${z.confidence}).`);
}

// ── Operators ──────────────────────────────────────────────────────────────

/**
 * `s(z) = p·a·c ∈ [−1,1]` — the signed support.
 *
 * A comparison scalar, **not a calibrated probability and not the complete
 * state**. WP-36 §5 proves the bound and immediately says the bound "is
 * machine-checkable, but it does not make support a calibrated probability."
 * Treating it as a probability is how a control-plane read-out becomes a
 * confidence the system then trusts.
 */
export const support = (z: SignedState): number => z.polarity * z.activation * z.confidence;

/**
 * `ι(p,a,c) = (−p,a,c)`, and `ι(0,a,c) = (0,a,c)` — an involution.
 *
 * `ι(ι(z)) = z` holds **bit-for-bit**, not merely to tolerance: polarity is
 * exactly one of three integers and `a`/`c` are untouched, so there is no float
 * operation anywhere in the round trip. That is why WP-36 §5 can require the
 * involution to hold "after canonical serialization" and this implementation can
 * simply assert it.
 */
export const invert = (z: SignedState): SignedState => ({
  polarity: (z.polarity === 0 ? 0 : -z.polarity) as Polarity,
  activation: z.activation,
  confidence: z.confidence,
});

// ── Merge policy ───────────────────────────────────────────────────────────

export interface MergePolicy {
  /** Identifies this policy for {@link MergeResult.policyHash}. */
  readonly name: string;
  poolConfidence(c1: number, c2: number): number;
  conflictConfidence(z1: SignedState, z2: SignedState): number;
  neutralMerge(z1: SignedState, z2: SignedState): SignedState;
}

/**
 * Noisy-OR pooling, `1 − (1−c₁)(1−c₂)` — the same shape WP-36 §2 already uses
 * for activation.
 *
 * **Chosen, not derived.** §7 names the hook and gives no formula, in contrast
 * to §2's conflict formula which *is* given exactly. `min`, or a
 * trust-weighted average, is equally consistent with the contract and would
 * change every `agree` result — which is precisely why `policy.name` is hashed
 * into the record instead of being hard-coded, so two runs under different
 * policies are never silently comparable.
 */
const poolConfidence = (c1: number, c2: number): number => 1 - (1 - c1) * (1 - c2);

/**
 * §2's conflict formula, exactly: `1 − |s(z₁) − s(z₂)|/2`.
 *
 * **This is the formula the corpus documents as producing a defect**, and it is
 * reproduced here as-is rather than corrected, because the ISA's job is to be a
 * faithful datapath and not to silently substitute a different function. The
 * finding is recorded so a consumer knows what it is reading:
 *
 * > The default produces a conflict **more confident than its least-confident
 * > input** for roughly a third of random opposite-polarity draws:
 * > `z₁ = (+1, a=1, c=0.9) → s₁ = +0.9`; `z₂ = (−1, a=1, c=0.1) → s₂ = −0.1`;
 * > `|s₁−s₂| = 1.0 ⇒ conflictConfidence = 1 − 0.5 = 0.5 > min(c₁,c₂) = 0.1`.
 *
 * A consumer that wants the repair supplies its own policy — `min(c₁,c₂)`, or
 * `min(c₁,c₂) + λ(1 − |s₁−s₂|/2)` with `λ ≤ 1`. The hook exists for that.
 */
const conflictConfidence = (z1: SignedState, z2: SignedState): number => 1 - (Math.abs(support(z1) - support(z2)) / 2);

/**
 * **Chosen, not derived** — §7 says only "if either polarity is 0: return
 * `policy.neutralMerge(z₁, z₂)`" and gives no formula.
 *
 * The reading implemented: if exactly one side is neutral, the informative
 * side's polarity survives but its confidence is discounted by the neutral
 * side's activation, on the reasoning that a loud "I observed nothing relevant"
 * should suppress more than a quiet one. If both are neutral, the result is
 * neutral with pooled activation and confidence.
 */
const neutralMerge = (z1: SignedState, z2: SignedState): SignedState => {
  if (z1.polarity === 0 && z2.polarity === 0) {
    return { polarity: 0, activation: Math.max(z1.activation, z2.activation), confidence: poolConfidence(z1.confidence, z2.confidence) };
  }
  const informative = z1.polarity !== 0 ? z1 : z2;
  const neutral = z1.polarity !== 0 ? z2 : z1;
  return { polarity: informative.polarity, activation: informative.activation, confidence: informative.confidence * (1 - neutral.activation) };
};

export const DEFAULT_POLICY: MergePolicy = { name: 'default-v1', poolConfidence, conflictConfidence, neutralMerge };

/**
 * A short deterministic identifier for a policy. djb2 — this identifies a
 * policy in a trace, it is not a security boundary and does not need to be.
 */
export function policyHash(policy: MergePolicy): string {
  let hash = 5381;
  for (let i = 0; i < policy.name.length; i++) hash = (((hash << 5) + hash + policy.name.charCodeAt(i)) >>> 0) as number;
  return hash.toString(16).padStart(8, '0');
}

/** Reject duplicates and return the identifiers canonically sorted. */
export function canonicalizeEvidence(evidence: readonly string[]): string[] {
  const seen = new Set<string>();
  for (const id of evidence) {
    if (seen.has(id)) throw new SignedStateError(`duplicate evidence identifier '${id}'.`);
    seen.add(id);
  }
  return [...evidence].sort();
}

/**
 * `merge(z₁, z₂, evidence, policy)` — §7's pseudocode, implemented exactly:
 *
 * ```
 * validate(z₁, z₂, evidence)
 * if either polarity is 0:  return policy.neutralMerge(z₁, z₂)
 * if polarity(z₁) == polarity(z₂):
 *     a ← 1 − (1−a₁)(1−a₂);  c ← policy.poolConfidence(c₁,c₂)
 *     return agree(...)
 * return conflict(0, min(a₁,a₂), policy.conflictConfidence(z₁,z₂), ...)
 * ```
 *
 * Conflict **preserves both inputs as evidence** rather than cancelling them
 * silently. The result therefore reports `kind`, `evidenceIds`, `policyHash` and
 * `operation`, not just the resulting polarity — §7's auditability requirement,
 * and the reason this returns a record rather than a state.
 *
 * Two metamorphic properties hold and are tested:
 *
 * - Permuting `evidence` changes neither the result nor its hash.
 * - Changing the policy changes the record **even when the numeric output is
 *   identical**. The record is deliberately wider than the number.
 */
export function merge(z1: SignedState, z2: SignedState, evidence: readonly string[], policy: MergePolicy = DEFAULT_POLICY): MergeResult {
  validateSignedState(z1, 'z1');
  validateSignedState(z2, 'z2');
  const evidenceIds = canonicalizeEvidence(evidence);
  const hash = policyHash(policy);

  if (z1.polarity === 0 || z2.polarity === 0) {
    return { state: policy.neutralMerge(z1, z2), kind: 'neutral', evidenceIds, policyHash: hash, operation: 'neutral-merge' };
  }

  if (z1.polarity === z2.polarity) {
    return {
      state: {
        polarity: z1.polarity,
        activation: 1 - (1 - z1.activation) * (1 - z2.activation),
        confidence: policy.poolConfidence(z1.confidence, z2.confidence),
      },
      kind: 'agree',
      evidenceIds,
      policyHash: hash,
      operation: 'agree',
    };
  }

  return {
    state: { polarity: 0, activation: Math.min(z1.activation, z2.activation), confidence: policy.conflictConfidence(z1, z2) },
    kind: 'conflict',
    evidenceIds,
    policyHash: hash,
    operation: 'conflict',
  };
}

/**
 * The status a merged state carries, per WP-36 §13's typed extension.
 *
 * This is the field that distinguishes "nothing was observed" from "two
 * opposing observations cancelled" — the distinction that motivates the whole
 * type, and the one a bare `p = 0` cannot make.
 */
export function statusOf(result: MergeResult): SignedStatus {
  if (result.kind === 'conflict') return 'cancelled';
  if (result.state.polarity === 0) return 'neutral';
  return 'unresolved';
}

/** Attach the typed status and producing operation to a merge result. */
export const typed = (result: MergeResult): TypedSignedState => ({ ...result.state, status: statusOf(result), operation: result.operation });
