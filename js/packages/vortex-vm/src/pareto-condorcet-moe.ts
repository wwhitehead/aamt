// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Round 3 Unlock #1 (#23): Zero-Float-Drift Schulze–Condorcet Multi-Lens MoE Router
 * (`@aamt/vortex-vm/src/pareto-condorcet-moe.ts`).
 *
 * Replaces fragile float-weighted softmax top-k MoE routing with exact `Q16.16` integer social
 * choice via `./pareto-ether`:
 *   1. Non-compensatory multiplicative veto (`criticalFloor` per lens — Patent 64/040,504): an
 *      expert that fails Safety/Ma'at or VRAM budget is vetoed immediately regardless of Accuracy.
 *   2. Exact Pareto sky: strictly dominated experts cannot win by linear weight gaming.
 *   3. Floyd–Warshall Schulze widest beatpath Condorcet election over the frontier with zero float drift.
 */
import { PROB_ONE } from './decision';
import type { EtherCandidate } from './ether';
import {
  etherParetoSelect,
  type EtherLens,
  type ParetoEtherResult,
} from './pareto-ether';

export interface MultiLensMoeExpert {
  readonly mindId: string;
  readonly description: string;
  /** Optional 4D/ND feature vector aligned with lens coordinates. */
  readonly coordinates: readonly number[];
  /** Ma'at admissibility predicate evaluated BEFORE any lens scoring. */
  readonly admissible?: boolean;
}

export interface MultiLensMoeObjective {
  readonly id: string;
  readonly prompt: string;
  readonly coordinates?: readonly number[];
  /** Integer Condorcet weight >= 1. */
  readonly weight?: number;
  /** Non-compensatory floor in [0, 1], converted deterministically to Q16.16. */
  readonly criticalFloor01?: number;
}

export interface CondorcetMoeRoutingResult {
  readonly winnerMindId: string | null;
  readonly winnerScoreQ16: number;
  readonly paretoFrontierMinds: readonly string[];
  readonly vetoedMinds: readonly { readonly mindId: string; readonly reason: string; readonly vetoLens?: string }[];
  readonly dominatedMinds: Readonly<Record<string, string>>;
  /** Apportioned Q16.16 coalition weights summing to PROB_ONE (65536). */
  readonly coalitionWeightsQ16: Readonly<Record<string, number>>;
  /** Normalized floating-point convenience view of `coalitionWeightsQ16`. */
  readonly coalitionWeightsFloat: Readonly<Record<string, number>>;
  readonly raw: ParetoEtherResult;
}

/**
 * Route an MoE query across multiple competing imperatives (e.g., Accuracy, Ma'at Safety, Latency,
 * Memory Budget) using exact integer `Q16.16` Multiplicative Veto + Pareto Sky + Schulze Condorcet.
 */
export function routeMoeParetoCondorcet(
  experts: readonly MultiLensMoeExpert[],
  lenses: readonly MultiLensMoeObjective[],
  options: {
    readonly multiplicativeFloor01?: number;
    readonly threshold01?: number;
    readonly margin01?: number;
  } = {},
): CondorcetMoeRoutingResult {
  const admissibleSet = new Set<string>();
  const candidates: EtherCandidate[] = experts.map((e) => {
    if (e.admissible !== false) admissibleSet.add(e.mindId);
    return {
      id: e.mindId,
      text: e.description,
      coordinates: e.coordinates,
    };
  });

  const etherLenses: EtherLens[] = lenses.map((l) => ({
    id: l.id,
    prompt: l.prompt,
    ...(l.coordinates ? { coordinates: l.coordinates } : {}),
    weight: Math.max(1, Math.round(l.weight ?? 1)),
    ...(l.criticalFloor01 !== undefined
      ? { criticalFloor: Math.max(0, Math.min(PROB_ONE, Math.round(l.criticalFloor01 * PROB_ONE))) }
      : {}),
  }));

  const raw = etherParetoSelect({
    candidates,
    lenses: etherLenses,
    gate: (c) => admissibleSet.has(c.id),
    multiplicativeFloor:
      options.multiplicativeFloor01 !== undefined
        ? Math.round(Math.max(0, Math.min(1, options.multiplicativeFloor01)) * PROB_ONE)
        : 0,
    threshold:
      options.threshold01 !== undefined
        ? Math.round(Math.max(0, Math.min(1, options.threshold01)) * PROB_ONE)
        : 0,
    margin:
      options.margin01 !== undefined
        ? Math.round(Math.max(0, Math.min(1, options.margin01)) * PROB_ONE)
        : 0,
  });

  const coalitionWeightsFloat: Record<string, number> = {};
  for (const [id, q16] of Object.entries(raw.probs)) {
    coalitionWeightsFloat[id] = q16 / PROB_ONE;
  }

  return {
    winnerMindId: raw.choice,
    winnerScoreQ16: raw.score,
    paretoFrontierMinds: raw.paretoFrontier,
    vetoedMinds: raw.rejected.map((r) => ({
      mindId: r.id,
      reason: r.reason,
      ...(r.vetoLens ? { vetoLens: r.vetoLens } : {}),
    })),
    dominatedMinds: raw.dominatedBy,
    coalitionWeightsQ16: raw.probs,
    coalitionWeightsFloat,
    raw,
  };
}
