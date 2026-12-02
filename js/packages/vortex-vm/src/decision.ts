// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — the decision seam.
 *
 * ## What this is for
 *
 * `docs/gameworld/DECISION-MODEL.md` §"Option B" wants a small calibrated encoder
 * baked straight into `.aamt`, replacing the `noul` hardcoded table with an honest
 * probability: *do these two keywords combine?* A table is guesswork; a probability
 * is a number that can be wrong in a way you can measure.
 *
 * This file is the part of that plan that is decidable **before** the model exists,
 * and it is deliberately the part that has to be right first, because it decides
 * whether replay still works once the model does exist.
 *
 * ## The problem: a model in the replay path breaks the world hash
 *
 * `deterministic.ts` states the constraint that governs this whole design. The VM's
 * output feeds a world hash that has to match across three things that do not share
 * a floating-point environment:
 *
 *   - a Kernel worker restart,
 *   - a save/load round trip,
 *   - a headless run versus a windowed one.
 *
 * Its argument is that accuracy is a quality question but *reproducibility* is a
 * correctness one, because the requirement is equality rather than closeness, and no
 * tolerance fixes a value that is required to be bit-identical.
 *
 * A neural forward pass cannot be in that path. Not because it is inaccurate —
 * at int8 with fixed weights it is perfectly repeatable on one machine — but because
 * "repeatable on one machine" is exactly the property the VM refuses to rely on. Three
 * engines already drifted once (the `__chat_contract__` precedent), WGSL kernels are
 * f32 and `shader-f64` is unavailable on the target GPU, and a `.aamt` blob that gains
 * a new `kind` is a new numerics surface by definition.
 *
 * So: **the model decides once, at authoring time; the VM re-decides forever.**
 *
 * ## The shape that follows
 *
 * `quantize` moves a probability into `Q16.16` once, on the machine that ran the
 * model. The journal records that *integer*, never the float. `decide` then does
 * integer comparisons only, so it is exact on every engine, in every run, forever —
 * and a save/load round trip cannot perturb it because there is no float left to
 * perturb.
 *
 * This is the same move `trit.ts` makes for trit packing, for the same reason, and it
 * is why `decide` never touches a `Math` call.
 *
 * ## Why the journal records the number and not the verdict
 *
 * Recording `p` rather than `combine`/`reject` is what keeps policy editable. A verdict
 * is a function of `p` *and* the threshold *and* the abstention margin; record the
 * probability and all three stay revisable from the same journal entry, which is the
 * property that makes a save file honest. It also means the recorded `margin` is
 * derived, so it cannot disagree with the `p` it came from.
 *
 * ## What this file deliberately does not do
 *
 * It does not load a model, define a forward pass, or widen the ISA. `DECIDE` is not in
 * `OPCODE` yet — adding it means touching `alu.ts` and `machine.ts`, and those carry
 * the TERA parity gate that must stay green. The seam is here first so the gate is
 * never the thing standing between a plan and a prototype.
 */

/** Fractional bits in the recorded probability. `Q16.16`, so one unit is 2⁻¹⁶ ≈ 1.5e-5. */
export const PROB_BITS = 16;

/** `1.0` in `Q16.16`. */
export const PROB_ONE = 1 << PROB_BITS;

/** The smallest recorded probability difference, and therefore the abstention floor. */
export const PROB_EPSILON = 1;

/**
 * A decision as it is journaled.
 *
 * `p` and `threshold` are `Q16.16` **integers**. The float from the model is quantized
 * before it gets here and never stored; a float in this record would make every replay
 * a re-run of the model, which is the thing this design exists to avoid.
 */
export interface DecisionRecord {
  /** Calibrated probability that the two inputs combine. `Q16.16`, `0`–`PROB_ONE`. */
  readonly p: number;
  /** Policy cutoff, also `Q16.16`. Changing policy must not require re-running the model. */
  readonly threshold: number;
  /**
   * How far from the threshold counts as "not sure", in `Q16.16`.
   *
   * `0` makes the decision hard. A positive margin abstains near the boundary, which
   * is where a calibrated model is least trustworthy — and where `DECISION-MODEL.md`
   * §6 is most worried, since its 0.362 → 0.766 figures are the whole claim being made.
   */
  readonly margin: number;
  /** Which checkpoint produced `p`, for provenance. `null` when a human wrote it down. */
  readonly model?: string | null;
}

export type Verdict = 'combine' | 'reject' | 'abstain';

/** An abstention is reported rather than resolved, because resolving it *is* the model. */
export interface Decision {
  readonly verdict: Verdict;
  /** `p - threshold` in `Q16.16`. Signed. Zero means exactly on the boundary. */
  readonly margin: number;
  /** The record this was derived from, unchanged. */
  readonly record: DecisionRecord;
}

/**
 * Move a probability into `Q16.16`, deterministically and idempotently.
 *
 * `Math.round` is a half-up rule that every JS engine implements identically, and the
 * value has left the numerics-sensitive path by the time it returns — the result is an
 * integer that only ever gets compared. Non-finite input clamps rather than throwing,
 * because a model that emitted `NaN` should produce the conservative answer, not an
 * exception that loses the whole command.
 */
export function quantize(p: number): number {
  if (!Number.isFinite(p)) return p > 0 ? PROB_ONE : 0;
  if (p <= 0) return 0;
  if (p >= 1) return PROB_ONE;
  return Math.round(p * PROB_ONE);
}

/**
 * Build a journal record from a raw model probability.
 *
 * The single place a float enters the system. Everything downstream takes integers.
 */
export function recordDecision(
  p: number,
  opts: { readonly threshold?: number; readonly margin?: number; readonly model?: string | null } = {},
): DecisionRecord {
  return {
    p: quantize(p),
    threshold: quantize(opts.threshold ?? 0.5),
    margin: quantize(opts.margin ?? 0),
    model: opts.model ?? null,
  };
}

/**
 * Resolve a journaled decision. Integer comparisons only — see the file header.
 *
 * Determinism here is not a nicety to be tested for; it is the reason the type of `p`
 * is `number` holding an integer. There is no branch below that can disagree between
 * engines, because there is no float operation to disagree about.
 */
export function decide(record: DecisionRecord): Decision {
  const margin = record.p - record.threshold;
  // A record from an older journal, or a hand-written one, may omit the margin band.
  const band = record.margin ?? 0;
  // `band > 0` rather than just `|margin| <= band`: with no band the comparison
  // `0 <= 0` is true exactly on the boundary, so a hard policy would abstain on every
  // value that sits precisely on its own cutoff and never resolve. A hard policy has
  // to decide at the boundary, which is what "hard" means.
  const verdict: Verdict = band > 0 && Math.abs(margin) <= band ? 'abstain' : margin > 0 ? 'combine' : 'reject';
  return { verdict, margin, record };
}

/**
 * Whether two records would resolve the same way under the given policy.
 *
 * This is the check that matters when swapping a checkpoint: two models can disagree on
 * every probability and still be interchangeable for a world that never plays near the
 * boundary. It is also the cheapest way to ask "does changing this policy actually
 * change anything?", which is the question a journal replay exists to answer.
 */
export function agreesUnder(a: DecisionRecord, b: DecisionRecord, policy: Pick<DecisionRecord, 'threshold' | 'margin'>): boolean {
  // Quantize the policy. Accepting a float here and passing it straight to `decide`
  // would compare an integer `p` against a fractional threshold, which shifts the
  // boundary by up to one unit and makes the answer depend on the caller's arithmetic
  // — the precise failure this module exists to prevent, reintroduced at the last hop.
  const applied = { threshold: quantize(policy.threshold), margin: quantize(policy.margin) };
  return decide({ ...a, ...applied }).verdict === decide({ ...b, ...applied }).verdict;
}

/**
 * Combine several probabilities into one, in `Q16.16`, as a fixed-weight mean.
 *
 * For the case where a decision draws on more than the one probability — several
 * keyword pairs, or a judge panel of checkpoints. Weights are integers so the sum stays
 * exact; unweighted is `weights` omitted, which is the common case and the only one
 * with a defensible meaning.
 */
export function blend(probs: readonly number[], weights?: readonly number[]): number {
  if (!probs.length) return 0;
  const w = weights ?? probs.map(() => 1);
  if (w.length !== probs.length) throw new Error(`blend: ${w.length} weights for ${probs.length} probabilities`);
  let num = 0;
  let den = 0;
  for (let i = 0; i < probs.length; i++) {
    const q = quantize(probs[i]!);
    num += q * w[i]!;
    den += w[i]!;
  }
  return den === 0 ? 0 : Math.round(num / den);
}
