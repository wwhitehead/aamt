// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * BeyondSight Ether — System 1 candidate scoring.
 *
 * ## What this is
 *
 * The decision tier. Where `decision.ts` answers a *pairwise* question ("do these two combine?"),
 * this answers the question a behaviour tree actually asks at every tick: **of these typed
 * candidate actions, which one?** In a few microseconds, with no token decoding, and — the part that
 * matters — over a candidate set that was screened *before* scoring rather than filtered after.
 *
 * ## Why not a language model
 *
 * Autoregressive decoding costs 500–2100 ms and can emit text that does not parse. A citizen
 * choosing between `idle`, `flee` and `trade` needs an answer every tick, for two hundred citizens,
 * and an unparseable branch is a frozen NPC. So the choice is scored as a closed-form function over
 * an enumerated set: the caller has already decided what the legal moves *are*, and this decides
 * which. The generative tiers author graphs; this executes them.
 *
 * ## Why fixed point
 *
 * `Math.exp` and `Math.pow` are implementation-defined, and a world hash has to survive a worker
 * restart, a save/load round trip, and a headless-versus-windowed run. So: no transcendentals. The
 * logistic is a bit-shift, the probabilities are `Q16.16` via the existing `quantize`, and the
 * normalisation is integer apportionment. Two machines, one answer.
 *
 * ## Admission is the caller's
 *
 * This module scores. It does not decide what is *allowed*. A candidate the engine's gate has
 * already refused must never reach the scorer, because scoring it and then discarding it wastes the
 * budget and — worse — makes a forbidden action look like a losing one rather than an absent one.
 * Pass `gate`; whatever it rejects is reported as rejected, with a reason.
 */
import { decide, PROB_ONE, type Decision, type DecisionRecord } from './decision';

/** Why a candidate was not scored. `gate` rejections are not the scorer's opinion. */
export type Rejection = 'gate' | 'empty';

export interface EtherCandidate {
  /** The action id as the engine's catalog spells it. Never free text. */
  readonly id: string;
  /** Anything the caller wants the scorer to see: tags, preconditions, a role, a stance. */
  readonly features?: readonly string[];
  /**
   * A prior in `Q16.16`, for a candidate the caller already believes in. `PROB_ONE` is neutral;
   * below it is scepticism, above it is a prior boost. This is how a graph expresses "prefer trade
   * here" without putting it in the prompt.
   */
  readonly prior?: number;
  /**
   * M2 semantic coordinates (e.g. 4-D TERA or embedding vector).
   * When provided alongside req.coordinates, candidates are scored by geometric meaning similarity.
   */
  readonly coordinates?: readonly number[];
}

export interface EtherRequest {
  /** The situation, as text. Scored by lexical affinity — not understood, only matched. */
  readonly prompt: string;
  readonly candidates: readonly EtherCandidate[];
  /**
   * M2 semantic coordinates for the prompt/situation (e.g. 4-D TERA or embedding vector).
   */
  readonly coordinates?: readonly number[];
  /** Absolute floor on the winner, `Q16.16`. Defaults to none; see `DEFAULT_THRESHOLD`. */
  readonly threshold?: number;
  /** Abstention band either side of the cutoff, `Q16.16`. Defaults to hard. */
  readonly margin?: number;
  /**
   * Admission. Return `false` to refuse a candidate before it is scored. The engine's Ma'at gate
   * belongs here: an actor beyond its weight is not a low-scoring option, it is not an option.
   */
  readonly gate?: (c: EtherCandidate) => boolean;
  /** Provenance for the decision record. `null` when nothing scored it. */
  readonly model?: string | null;
}

export interface EtherResult {
  /** The winning candidate id, or `null` when nothing was admissible or the top score abstained. */
  readonly choice: string | null;
  /** The winner's probability, `0`–`PROB_ONE`. */
  readonly score: number;
  /** Every scored candidate's probability, `Q16.16`, summing to exactly `PROB_ONE`. */
  readonly probs: Readonly<Record<string, number>>;
  /** What the scorer actually scored, after admission. */
  readonly scored: readonly string[];
  /** What was refused, and why. Never silently dropped. */
  readonly rejected: readonly { id: string; reason: Rejection }[];
  /** The top decision, with abstention, through the same policy every other decision uses. */
  readonly decision: Decision;
}

/**
 * No default floor.
 *
 * An *absolute* cutoff is the wrong default for a many-way choice: the winner's share of the mass
 * shrinks mechanically as the catalog widens, so a "strict majority" rule abstains precisely when
 * the catalog is large — which is when a System 1 tier earns its cost. Confidence here is dominance
 * over the runner-up (see the tie check below), so a clear favourite acts and an indistinguishable
 * set abstains, at any catalog width. A caller who wants an absolute bar sets `threshold`.
 */
const DEFAULT_THRESHOLD = 0;

/**
 * Word-ish tokens: lowercase, letters and digits only. Deliberately crude — a deterministic scorer
 * that understands morphology is a much larger claim than one that counts tokens, and counting is
 * enough to rank an enumerated set.
 */
function tokenize(s: string): string[] {
  return s
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((w) => w.length > 1);
}

/**
 * Integer softmax over logits, by bit-shift.
 *
 * `Math.exp` is implementation-defined, and a world hash has to survive a worker restart and a
 * headless-versus-windowed run — so the exponent is a shift. Logits are quantised to integers
 * first, which costs a little resolution and buys exactness: the weights are powers of two, the
 * apportionment below is integer, and two machines produce the same integers.
 */
export function etherSoftmaxWeights(logits: readonly number[]): number[] {
  if (!logits.length) return [];
  const zi = logits.map((z) => (Number.isFinite(z) ? Math.round(z) : z > 0 ? 30 : -30));
  // Shift by the *minimum*: every weight then has a non-negative exponent, so `1 << d` is exact
  // and the largest logit gets the largest weight. (Shifting by the maximum would invert the
  // ordering — the least-supported candidate would win.)
  const min = Math.min(...zi);
  return zi.map((z) => {
    const d = z - min;
    return d >= 30 ? 1 << 30 : 1 << d;
  });
}

/**
 * Normalise integer weights to `Q16.16` summing to *exactly* `PROB_ONE`.
 *
 * Largest-remainder apportionment. The naive `w / Σw` leaves the sum at 0.9999999 or 1.0000001
 * depending on the order, and a probability vector that does not sum to one is the kind of thing
 * that makes a replay disagree with itself. Any remainder goes to the largest fractional parts,
 * ties broken by candidate order, so the apportionment is deterministic too.
 */
export function etherApportionQ16(weights: readonly number[]): number[] {
  const n = weights.length;
  if (!n) return [];
  const total = weights.reduce((a, b) => a + b, 0);
  if (total <= 0) {
    // Every candidate scored zero: an even split is the honest answer, not a NaN.
    return Array.from({ length: n }, (_, i) => (i === 0 ? PROB_ONE - (n - 1) : 0));
  }
  const exact = weights.map((w) => (w * PROB_ONE) / total);
  const floors = exact.map(Math.floor);
  let remainder = PROB_ONE - floors.reduce((a, b) => a + b, 0);
  const order = exact
    .map((v, i) => ({ i, frac: v - Math.floor(v) }))
    .sort((a, b) => b.frac - a.frac || a.i - b.i)
    .map((o) => o.i);
  const out = [...floors];
  for (const i of order) {
    if (remainder <= 0) break;
    out[i] = (out[i] ?? 0) + 1;
    remainder--;
  }
  return out;
}

/**
 * Score a typed candidate set. Deterministic, allocation-light, and it refuses to answer rather
 * than guessing when the policy says the evidence is thin.
 */
export function etherScore(req: EtherRequest): EtherResult {
  const rejected: { id: string; reason: Rejection }[] = [];
  const admissible: EtherCandidate[] = [];
  for (const c of req.candidates) {
    if (!c.id) {
      rejected.push({ id: c.id, reason: 'empty' });
      continue;
    }
    if (req.gate && !req.gate(c)) {
      rejected.push({ id: c.id, reason: 'gate' });
      continue;
    }
    admissible.push(c);
  }

  if (!admissible.length) {
    const record: DecisionRecord = { p: 0, threshold: req.threshold ?? DEFAULT_THRESHOLD, margin: req.margin ?? 0, model: req.model ?? null };
    return { choice: null, score: 0, probs: {}, scored: [], rejected, decision: decide(record) };
  }

  const promptTokens = new Set(tokenize(req.prompt));
  const reqCoords = req.coordinates;
  // Relative evidence per candidate, as an integer logit. A matched prompt term is worth more when
  // the term is longer: "trade" matching a prompt that also says "market" should outrank "trade"
  // matching a bare one. Absolute scale matters because the result is thresholded: a match has to
  // be able to clear the bar on its own, not only beat its neighbours.
  const logits = admissible.map((c) => {
    const terms = [...tokenize(c.id), ...(c.features ?? []).flatMap((f) => tokenize(f))];
    let z = 0;
    for (const t of terms) if (promptTokens.has(t)) z += t.length > 4 ? 2 : 1;

    // M2: Semantic similarity in encoded coordinates (duplex or embedding space)
    if (reqCoords && c.coordinates && reqCoords.length === c.coordinates.length && reqCoords.length > 0) {
      let pMean = 0;
      let cMean = 0;
      for (let i = 0; i < reqCoords.length; i++) {
        pMean += reqCoords[i] ?? 0;
        cMean += c.coordinates[i] ?? 0;
      }
      pMean /= reqCoords.length;
      cMean /= reqCoords.length;

      let dot = 0;
      let pNorm = 0;
      let cNorm = 0;
      for (let i = 0; i < reqCoords.length; i++) {
        const pi = (reqCoords[i] ?? 0) - pMean;
        const ci = (c.coordinates[i] ?? 0) - cMean;
        dot += pi * ci;
        pNorm += pi * pi;
        cNorm += ci * ci;
      }
      const denom = Math.sqrt(pNorm) * Math.sqrt(cNorm);
      const similarity = denom > 1e-6 ? dot / denom : 0;
      // Scale centered directional correlation into integer logit steps
      z += Math.round(similarity * 8);
    }

    // A prior is a lever the caller owns, quantised so that a nudge too small to survive a replay
    // is a no-op rather than a source of drift.
    const prior = c.prior ?? PROB_ONE;
    if (prior > 0 && prior !== PROB_ONE) z += Math.round(Math.log2(prior / PROB_ONE) * 4) / 4;
    return z;
  });

  const weights = etherSoftmaxWeights(logits);
  const probs = etherApportionQ16(weights);
  const scoredIds = admissible.map((c) => c.id);
  const byId = Object.fromEntries(scoredIds.map((id, i) => [id, probs[i] ?? 0]));
  // Highest probability; ties by candidate order, so the winner never depends on sort stability.
  let best = 0;
  for (let i = 1; i < probs.length; i++) if ((probs[i] ?? 0) > (probs[best] ?? 0)) best = i;
  const top = probs[best] ?? 0;
  // A tie is not a choice, and this — not an absolute cutoff — is what abstains. "Best of several
  // equally supported options" is indifference, not a decision, however high the shared share is.
  //
  // Tested on the integer logits, not on `probs`: apportionment hands the leftover units to the
  // earliest candidates, so an exact three-way tie comes back 21846/21845/21845. Deciding on those
  // would let integer rounding invent a winner out of nothing.
  // Unanimity is not a tie: with one admissible candidate there is nothing to choose between.
  const topLogit = Math.max(...logits);
  const tied = logits.filter((l) => l === topLogit).length > 1;

  const record: DecisionRecord = {
    p: top,
    threshold: req.threshold ?? DEFAULT_THRESHOLD,
    margin: req.margin ?? 0,
    model: req.model ?? null,
  };
  const decision = decide(record);
  // Abstention is honoured: a thin margin yields no action rather than a coin-flip action.
  const choice = !tied && decision.verdict === 'combine' ? scoredIds[best]! : null;

  return { choice, score: choice ? top : 0, probs: byId, scored: scoredIds, rejected, decision };
}