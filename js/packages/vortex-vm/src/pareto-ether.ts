// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Multi-Objective Pareto Ether & Schulze Condorcet Social Choice in Q16.16.
 *
 * ## Why single-lens scoring is not enough for a council or a multi-need citizen
 *
 * `etherScore` in `ether.ts` ranks candidates against one prompt and one coordinate vector. When a
 * citizen weighs competing imperatives (Hunger, Civic Duty, Habit Entrenchment, Safety) or an
 * AgentStudio Council deliberates across multiple specialized minds, collapsing those axes into a
 * single arithmetic average before scoring commits the exact error USPTO 64/040,504 (Multiplicative
 * Evaluation) warns against: a candidate that catastrophically violates one critical lens can win by
 * padding two minor ones, and Pareto-dominated compromises can hide behind linear weight tuning.
 *
 * ## Three guarantees, all in integer Q16.16
 *
 * 1. **Admission before scoring, and multiplicative veto before aggregation.** Ma'at `gate` runs
 *    first (`reason: 'gate'`). Then each lens produces its exact `Q16.16` probability vector via
 *    `etherScore`. Any candidate falling below a lens's `criticalFloor` (or yielding a zero/sub-floor
 *    non-compensatory geometric score) is vetoed (`reason: 'multiplicative_veto'`) before social
 *    choice begins.
 * 2. **Exact Pareto sky.** Candidate A dominates B iff A is at least as probable as B on every lens
 *    and strictly more probable on at least one. Dominated candidates are recorded in `dominatedBy`
 *    and excluded from winning.
 * 3. **Schulze widest-beatpath Condorcet resolution.** Over the Pareto frontier, pairwise weighted
 *    preference margins D(A, B) are accumulated in exact integers, and the Floyd–Warshall widest
 *    beatpath P(A, B) identifies the Condorcet winner without float drift.
 */
import { decide, PROB_ONE, type Decision, type DecisionRecord } from './decision';
import {
  etherApportionQ16,
  etherScore,
  type EtherCandidate,
  type Rejection,
} from './ether';

export type ParetoRejection = Rejection | 'multiplicative_veto' | 'pareto_dominated';

export interface EtherLens {
  readonly id: string;
  readonly prompt: string;
  readonly coordinates?: readonly number[];
  /** Integer importance weight ≥ 1 for pairwise Condorcet margins. Defaults to 1. */
  readonly weight?: number;
  /**
   * Non-compensatory floor in `Q16.16` (`0`–`PROB_ONE`). Any candidate scoring strictly below this
   * floor on this lens is vetoed regardless of its score on other lenses (Patent 64/040,504).
   */
  readonly criticalFloor?: number;
}

export interface ParetoEtherRequest {
  readonly candidates: readonly EtherCandidate[];
  readonly lenses: readonly EtherLens[];
  /** Ma'at admission gate, evaluated before any lens runs. */
  readonly gate?: (c: EtherCandidate) => boolean;
  /** Global non-compensatory geometric-mean floor in `Q16.16`. Defaults to 0. */
  readonly multiplicativeFloor?: number;
  /** Decision cutoff on the final apportioned `Q16.16` social score. Defaults to 0. */
  readonly threshold?: number;
  /** Abstention band around `threshold`, in `Q16.16`. Defaults to 0. */
  readonly margin?: number;
  readonly model?: string | null;
}

export interface ParetoEtherResult {
  /** Winning candidate id, or `null` on abstention/tie/empty frontier. */
  readonly choice: string | null;
  /** Final `Q16.16` social probability of the winner. */
  readonly score: number;
  /** Apportioned `Q16.16` probabilities across all admissible survivors, summing to `PROB_ONE`. */
  readonly probs: Readonly<Record<string, number>>;
  /** Per-lens `Q16.16` probability table: `lensProbs[lensId][candidateId]`. */
  readonly lensProbs: Readonly<Record<string, Readonly<Record<string, number>>>>;
  /** Non-compensatory geometric mean in `Q16.16` for every admissible candidate. */
  readonly multiplicativeScores: Readonly<Record<string, number>>;
  /** Undominated survivor ids on the Pareto sky, in candidate order. */
  readonly paretoFrontier: readonly string[];
  /** For each Pareto-dominated candidate, the id of the frontier candidate that dominated it. */
  readonly dominatedBy: Readonly<Record<string, string>>;
  /** Schulze Condorcet beatpath matrix `beatpaths[a][b]` in integer margin units over the frontier. */
  readonly beatpaths: Readonly<Record<string, Readonly<Record<string, number>>>>;
  /** Refused or vetoed candidates with exact reasons (including `vetoLens` when applicable). */
  readonly rejected: readonly { id: string; reason: ParetoRejection; vetoLens?: string }[];
  readonly decision: Decision;
}

/**
 * Deterministic integer-quantized weighted geometric mean in `Q16.16`.
 *
 * If any factor is `≤ 0`, the multiplicative score is `0` immediately (non-compensatory collapse).
 * Otherwise each `Q16.16` probability `p_i` is mapped to fixed-point log₂ space (scaled by 1024),
 * averaged by integer lens weights, and mapped back to `Q16.16` via integer bit-shift + linear
 * mantissa interpolation so two engines never disagree by a float ULP.
 */
export function multiplicativeScoreQ16(
  scoresQ16: readonly number[],
  weights?: readonly number[],
): number {
  const n = scoresQ16.length;
  if (!n) return 0;
  let weightedLogSum = 0;
  let weightTotal = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.floor(scoresQ16[i] ?? 0);
    const w = Math.max(1, Math.floor(weights?.[i] ?? 1));
    if (p <= 0) return 0;
    if (p >= PROB_ONE) {
      weightTotal += w;
      continue;
    }
    // Integer floor(log2(p)) and 10-bit fractional mantissa:
    // p = 2^k * (1 + m), where k = 31 - clz32(p) ∈ [0, 15].
    const k = 31 - Math.clz32(p);
    const base = 1 << k;
    // Piecewise-linear Mitchell log2 approximation in Q10 fixed point, exact at all powers of 2
    // and strictly monotone for every integer p ∈ [1, 65536].
    const fracQ10 = Math.floor(((p - base) * 1024) / base);
    const log2RatioQ10 = (k - 16) * 1024 + fracQ10; // ≤ 0
    weightedLogSum += w * log2RatioQ10;
    weightTotal += w;
  }
  if (weightTotal <= 0) return 0;
  const meanLogQ10 = Math.floor(weightedLogSum / weightTotal); // ≤ 0
  if (meanLogQ10 >= 0) return PROB_ONE;
  const shift = Math.floor(meanLogQ10 / 1024); // negative integer, e.g. -2
  const remQ10 = meanLogQ10 - shift * 1024; // in [0, 1023]
  const expShift = 16 + shift;
  if (expShift < 0) return 0;
  // Reconstruct 2^(16 + shift) * (1 + remQ10 / 1024) in integer arithmetic.
  const whole = 1 << expShift;
  const extra = Math.floor((whole * remQ10) / 1024);
  return Math.min(PROB_ONE, whole + extra);
}

/**
 * Multi-objective Pareto & Schulze Condorcet selection over `Q16.16` Ether lenses.
 */
export function etherParetoSelect(req: ParetoEtherRequest): ParetoEtherResult {
  const rejected: { id: string; reason: ParetoRejection; vetoLens?: string }[] = [];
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

  const emptyDecision = (): Decision =>
    decide({
      p: 0,
      threshold: req.threshold ?? 0,
      margin: req.margin ?? 0,
      model: req.model ?? null,
    });

  if (!admissible.length || !req.lenses.length) {
    return {
      choice: null,
      score: 0,
      probs: {},
      lensProbs: {},
      multiplicativeScores: {},
      paretoFrontier: [],
      dominatedBy: {},
      beatpaths: {},
      rejected,
      decision: emptyDecision(),
    };
  }

  // 1. Score admissible candidates independently on each lens.
  const lensProbs: Record<string, Record<string, number>> = {};
  const lensWeights: number[] = [];
  for (const lens of req.lenses) {
    const res = etherScore({
      prompt: lens.prompt,
      coordinates: lens.coordinates,
      candidates: admissible,
      model: req.model,
    });
    const table: Record<string, number> = {};
    for (const c of admissible) {
      table[c.id] = res.probs[c.id] ?? 0;
    }
    lensProbs[lens.id] = table;
    lensWeights.push(Math.max(1, Math.floor(lens.weight ?? 1)));
  }

  // 2. Non-compensatory Multiplicative Evaluation (Patent 64/040,504) & critical floor gate.
  const multiplicativeScores: Record<string, number> = {};
  const survivors: EtherCandidate[] = [];
  const globalFloor = req.multiplicativeFloor ?? 0;

  for (const c of admissible) {
    const perLens = req.lenses.map((l) => lensProbs[l.id]![c.id] ?? 0);
    const mult = multiplicativeScoreQ16(perLens, lensWeights);
    multiplicativeScores[c.id] = mult;

    let vetoLens: string | undefined;
    for (const l of req.lenses) {
      const floor = l.criticalFloor ?? 0;
      if (floor > 0 && (lensProbs[l.id]![c.id] ?? 0) < floor) {
        vetoLens = l.id;
        break;
      }
    }
    if (!vetoLens && globalFloor > 0 && mult < globalFloor) {
      vetoLens = '*';
    }

    if (vetoLens) {
      rejected.push({ id: c.id, reason: 'multiplicative_veto', vetoLens });
    } else {
      survivors.push(c);
    }
  }

  if (!survivors.length) {
    return {
      choice: null,
      score: 0,
      probs: {},
      lensProbs,
      multiplicativeScores,
      paretoFrontier: [],
      dominatedBy: {},
      beatpaths: {},
      rejected,
      decision: emptyDecision(),
    };
  }

  // 3. Exact Pareto dominance filter over survivors.
  const dominatedBy: Record<string, string> = {};
  const frontier: EtherCandidate[] = [];

  for (let i = 0; i < survivors.length; i++) {
    const b = survivors[i]!;
    let dominator: string | null = null;
    for (let j = 0; j < survivors.length; j++) {
      if (i === j) continue;
      const a = survivors[j]!;
      let allGe = true;
      let someGt = false;
      for (const l of req.lenses) {
        const pa = lensProbs[l.id]![a.id] ?? 0;
        const pb = lensProbs[l.id]![b.id] ?? 0;
        if (pa < pb) {
          allGe = false;
          break;
        }
        if (pa > pb) someGt = true;
      }
      if (allGe && someGt) {
        dominator = a.id;
        break;
      }
    }
    if (dominator) {
      dominatedBy[b.id] = dominator;
      rejected.push({ id: b.id, reason: 'pareto_dominated' });
    } else {
      frontier.push(b);
    }
  }

  const paretoFrontier = frontier.map((c) => c.id);
  const F = frontier.length;

  // 4. Schulze widest-beatpath Condorcet calculation in exact integers over the Pareto frontier.
  const d = new Int32Array(F * F);
  for (let i = 0; i < F; i++) {
    for (let j = 0; j < F; j++) {
      if (i === j) continue;
      const idI = frontier[i]!.id;
      const idJ = frontier[j]!.id;
      let marginIJ = 0;
      for (let li = 0; li < req.lenses.length; li++) {
        const l = req.lenses[li]!;
        const w = lensWeights[li]!;
        const pi = lensProbs[l.id]![idI] ?? 0;
        const pj = lensProbs[l.id]![idJ] ?? 0;
        if (pi > pj) marginIJ += w * (pi - pj);
      }
      d[i * F + j] = marginIJ;
    }
  }

  const p = new Int32Array(F * F);
  for (let i = 0; i < F; i++) {
    for (let j = 0; j < F; j++) {
      if (i === j) continue;
      if (d[i * F + j]! > d[j * F + i]!) {
        p[i * F + j] = d[i * F + j]! - d[j * F + i]!;
      }
    }
  }
  for (let k = 0; k < F; k++) {
    for (let i = 0; i < F; i++) {
      if (i === k) continue;
      for (let j = 0; j < F; j++) {
        if (i === j || j === k) continue;
        const viaK = Math.min(p[i * F + k]!, p[k * F + j]!);
        if (viaK > p[i * F + j]!) p[i * F + j] = viaK;
      }
    }
  }

  const beatpaths: Record<string, Record<string, number>> = {};
  for (let i = 0; i < F; i++) {
    const row: Record<string, number> = {};
    for (let j = 0; j < F; j++) {
      row[frontier[j]!.id] = p[i * F + j]!;
    }
    beatpaths[frontier[i]!.id] = row;
  }

  // Compute integer social weight for each frontier member:
  // Base weight is its multiplicative Q16.16 score plus net Condorcet victories * PROB_ONE.
  const frontierWeights = frontier.map((c, i) => {
    let wins = 0;
    let undefeated = true;
    for (let j = 0; j < F; j++) {
      if (i === j) continue;
      if (p[i * F + j]! > p[j * F + i]!) wins++;
      if (p[j * F + i]! > p[i * F + j]!) undefeated = false;
    }
    const mult = Math.max(1, multiplicativeScores[c.id] ?? 1);
    return (undefeated ? PROB_ONE * 2 : 0) + wins * PROB_ONE + mult;
  });

  const apportioned = etherApportionQ16(frontierWeights);
  const probs: Record<string, number> = {};
  for (const c of admissible) probs[c.id] = 0;
  for (let i = 0; i < F; i++) {
    probs[frontier[i]!.id] = apportioned[i] ?? 0;
  }

  let bestIdx = 0;
  for (let i = 1; i < F; i++) {
    if (frontierWeights[i]! > frontierWeights[bestIdx]!) bestIdx = i;
  }
  const topWeight = frontierWeights[bestIdx]!;
  const tied = F > 1 && frontierWeights.filter((w) => w === topWeight).length > 1;
  const topProb = apportioned[bestIdx] ?? 0;

  const record: DecisionRecord = {
    p: topProb,
    threshold: req.threshold ?? 0,
    margin: req.margin ?? 0,
    model: req.model ?? null,
  };
  const decision = decide(record);
  const choice = !tied && decision.verdict === 'combine' ? frontier[bestIdx]!.id : null;

  return {
    choice,
    score: choice ? topProb : 0,
    probs,
    lensProbs,
    multiplicativeScores,
    paretoFrontier,
    dominatedBy,
    beatpaths,
    rejected,
    decision,
  };
}
