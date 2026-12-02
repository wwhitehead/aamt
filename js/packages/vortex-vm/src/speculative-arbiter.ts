// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Pareto-Ether Speculative Branch Arbiter (`@aamt/vortex-vm`)
 *
 * Uses integer Q16.16 non-compensatory multiplicative gating + Pareto frontier
 * filtering + Schulze Condorcet pairwise ranking to pick the best speculative or
 * cascade continuation branch across 4 orthogonal axes:
 *   1. `confidence`       (logprob / oracle agreement)
 *   2. `formatCompliance` (strict <<FINAL:...>>, JSON, or code-fence contract)
 *   3. `entropyStability` (low entropy variance / absence of Z2 oscillation)
 *   4. `tokenEfficiency`  (conciseness / acceptance-rate speed)
 *
 * Any branch violating a critical floor (e.g. formatCompliance < floor) is
 * vetoed before Condorcet voting so a fast/high-logprob branch that breaks
 * format never beats a compliant branch.
 */

import { PROB_ONE } from './decision';

export interface SpeculativeBranchCandidate {
  readonly id: string;
  readonly text: string;
  /** Normalized [0..1] scores per axis. */
  readonly confidence: number;
  readonly formatCompliance: number;
  readonly entropyStability: number;
  readonly tokenEfficiency: number;
  /** Optional Ma'at constitutional alignment score [0..1] (defaults to 1.0). */
  readonly maatScore?: number;
}

export interface ArbiterFloors {
  readonly confidence?: number;
  readonly formatCompliance?: number;
  readonly entropyStability?: number;
  readonly tokenEfficiency?: number;
  readonly maatScore?: number;
}

export interface ArbiterWeights {
  readonly confidence?: number;
  readonly formatCompliance?: number;
  readonly entropyStability?: number;
  readonly tokenEfficiency?: number;
}

export interface ArbiterResult {
  readonly winner: SpeculativeBranchCandidate | null;
  readonly vetoedIds: readonly string[];
  readonly dominatedIds: readonly string[];
  readonly frontierIds: readonly string[];
}

function toQ16(x: number): number {
  const clamped = Math.max(0, Math.min(1, x));
  return Math.round(clamped * PROB_ONE);
}

function dominates(a: readonly [number, number, number, number], b: readonly [number, number, number, number]): boolean {
  let strictlyBetter = false;
  for (let i = 0; i < 4; i++) {
    if (a[i]! < b[i]!) return false;
    if (a[i]! > b[i]!) strictlyBetter = true;
  }
  return strictlyBetter;
}

export function arbitrateSpeculativeBranches(
  candidates: readonly SpeculativeBranchCandidate[],
  floors: ArbiterFloors = { formatCompliance: 0.5, confidence: 0.2 },
  weights: ArbiterWeights = { confidence: 3, formatCompliance: 4, entropyStability: 2, tokenEfficiency: 1 },
): ArbiterResult {
  const fConf = toQ16(floors.confidence ?? 0);
  const fFmt = toQ16(floors.formatCompliance ?? 0);
  const fEnt = toQ16(floors.entropyStability ?? 0);
  const fEff = toQ16(floors.tokenEfficiency ?? 0);
  const fMaat = toQ16(floors.maatScore ?? 0);

  const w = [
    Math.max(1, weights.confidence ?? 3),
    Math.max(1, weights.formatCompliance ?? 4),
    Math.max(1, weights.entropyStability ?? 2),
    Math.max(1, weights.tokenEfficiency ?? 1),
  ] as const;

  const vetoedIds: string[] = [];
  const admitted: { c: SpeculativeBranchCandidate; vec: [number, number, number, number] }[] = [];

  for (const c of candidates) {
    const maatQ16 = toQ16(c.maatScore ?? 1);
    const vec: [number, number, number, number] = [
      toQ16(c.confidence),
      toQ16(c.formatCompliance),
      toQ16(c.entropyStability),
      toQ16(c.tokenEfficiency),
    ];
    if (maatQ16 < fMaat || vec[0] < fConf || vec[1] < fFmt || vec[2] < fEnt || vec[3] < fEff) {
      vetoedIds.push(c.id);
    } else {
      admitted.push({ c, vec });
    }
  }

  if (admitted.length === 0) {
    return { winner: null, vetoedIds, dominatedIds: [], frontierIds: [] };
  }

  const dominatedIds: string[] = [];
  const frontier: typeof admitted = [];
  for (let i = 0; i < admitted.length; i++) {
    let isDominated = false;
    for (let j = 0; j < admitted.length; j++) {
      if (i !== j && dominates(admitted[j]!.vec, admitted[i]!.vec)) {
        isDominated = true;
        break;
      }
    }
    if (isDominated) dominatedIds.push(admitted[i]!.c.id);
    else frontier.push(admitted[i]!);
  }

  const m = frontier.length;
  if (m === 1) {
    return {
      winner: frontier[0]!.c,
      vetoedIds,
      dominatedIds,
      frontierIds: [frontier[0]!.c.id],
    };
  }

  // Pairwise weighted Condorcet margins D(i, j) + Schulze widest beatpath P(i, j)
  const d: number[][] = Array.from({ length: m }, () => new Array<number>(m).fill(0));
  const p: number[][] = Array.from({ length: m }, () => new Array<number>(m).fill(0));

  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      let wI = 0;
      let wJ = 0;
      for (let axis = 0; axis < 4; axis++) {
        if (frontier[i]!.vec[axis]! > frontier[j]!.vec[axis]!) wI += w[axis]!;
        else if (frontier[j]!.vec[axis]! > frontier[i]!.vec[axis]!) wJ += w[axis]!;
      }
      d[i]![j] = wI - wJ;
      d[j]![i] = wJ - wI;
    }
  }

  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      if (i !== j) p[i]![j] = d[i]![j]! > d[j]![i]! ? d[i]![j]! : 0;
    }
  }
  for (let k = 0; k < m; k++) {
    for (let i = 0; i < m; i++) {
      if (i === k) continue;
      for (let j = 0; j < m; j++) {
        if (j !== i && j !== k) {
          p[i]![j] = Math.max(p[i]![j]!, Math.min(p[i]![k]!, p[k]![j]!));
        }
      }
    }
  }

  let bestIdx = 0;
  let bestWins = -1;
  for (let i = 0; i < m; i++) {
    let wins = 0;
    for (let j = 0; j < m; j++) {
      if (i !== j && p[i]![j]! >= p[j]![i]!) wins++;
    }
    if (wins > bestWins) {
      bestWins = wins;
      bestIdx = i;
    }
  }

  return {
    winner: frontier[bestIdx]!.c,
    vetoedIds,
    dominatedIds,
    frontierIds: frontier.map((x) => x.c.id),
  };
}
