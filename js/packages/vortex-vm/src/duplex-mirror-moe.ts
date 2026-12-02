// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Batch 2 Unlock #6: Duplex Householder Mirror-Adversarial MoE
 * (`@aamt/vortex-vm/src/duplex-mirror-moe.ts`).
 *
 * Uses the exact orientation-reversing T-axis Householder reflection (`mirrorT`, det = -1,
 * H(H(v)) = v), bounded Fisher–Rao divergence (`divergence`), and WP-36 ternary verdict
 * (`+1` resonate, `0` unknown, `-1` diverge) from `./duplex` to route high-stakes queries
 * simultaneously through:
 *
 *   - Forward Mind Coalition `M_+` nearest to `v` in Fisher–Rao angle space
 *   - Mirror/Skeptic Mind Coalition `M_-` nearest to `H(v) = (1 - v_T, v_E, v_R, v_A)`
 *
 * Per WP-37 §11, whenever `verdict === -1` (`d_FR / 2π > threshold`), silent averaging is
 * strictly forbidden (averaging conflicting hypotheses synthesizes fluent hallucinations).
 * Both strands are preserved as explicit dialectical siblings along with the exact TERA axis
 * of maximum divergence to drive targeted Akashic Vault / Library verification.
 */
import { frDist, makeReg, REFERENCE_TRANSCENDENTALS } from './alu';
import { divergence, FR_MAX, mirrorT, verdict } from './duplex';
import type { Tera, TeraReg, Transcendentals } from './register';
import type { SignedState } from './trit';

export interface DuplexMindDescriptor {
  readonly mindId: string;
  readonly tera: Tera;
  readonly role?: string;
}

export interface DuplexCoalitionPlan {
  readonly queryReg: TeraReg;
  readonly mirrorReg: TeraReg;
  /** Involutive check: `frDist(mirrorT(mirrorReg), queryReg)` (≈ 0 on f32/f64 grid). */
  readonly involutionError: number;
  readonly forwardCoalition: readonly { readonly mindId: string; readonly frDistance: number; readonly weight: number }[];
  readonly mirrorCoalition: readonly { readonly mindId: string; readonly frDistance: number; readonly weight: number }[];
  /** Separation between the forward and mirror query coordinates in [0, 1]. */
  readonly mirrorSeparation: number;
}

export interface DuplexStrandOutput {
  readonly strandId: string;
  readonly coalition: 'forward' | 'mirror';
  readonly outputTera: Tera;
  readonly summary: string;
  readonly logits?: Float32Array;
}

export type DuplexResolutionMode =
  | 'commit-fast'
  | 'preserve-dialectical-siblings'
  | 'abstain-unknown';

export type TeraAxisName = 'T' | 'E' | 'R' | 'A';

export interface DuplexArbitrationResult {
  readonly divergence: number;
  readonly frDistance: number;
  readonly threshold: number;
  readonly verdict: SignedState;
  readonly resolution: DuplexResolutionMode;
  /** True iff silent blending/averaging was explicitly blocked per WP-37 §11. */
  readonly silentBlendingBlocked: boolean;
  /** Dominant TERA axis responsible for the largest Fisher–Rao angle delta. */
  readonly dominantDivergentAxis: TeraAxisName;
  readonly perAxisAngleDelta: readonly [number, number, number, number];
  /** Populated on `commit-fast`: geodesic midpoint in angle space. Null when siblings are preserved. */
  readonly committedTera: Tera | null;
  /** Always preserves both strands without overwriting either. */
  readonly siblings: readonly [DuplexStrandOutput, DuplexStrandOutput];
  /** Verification cue emitted when `resolution === 'preserve-dialectical-siblings'`. */
  readonly verificationTrigger: {
    readonly required: boolean;
    readonly axis: TeraAxisName;
    readonly reason: string;
  };
}

const AXIS_NAMES: readonly TeraAxisName[] = ['T', 'E', 'R', 'A'];

/**
 * Plan paired Forward (`M_+` near `v`) and Mirror/Skeptic (`M_-` near `H(v)`) expert coalitions
 * via exact T-axis Householder reflection (`det = -1`).
 */
export function planDuplexMirrorCoalitions(
  queryTera: Tera,
  availableMinds: readonly DuplexMindDescriptor[],
  options: {
    readonly topK?: number;
    readonly temperature?: number;
    readonly disjointMirror?: boolean;
    readonly tr?: Transcendentals;
  } = {},
): DuplexCoalitionPlan {
  const tr = options.tr ?? REFERENCE_TRANSCENDENTALS;
  const topK = Math.max(1, options.topK ?? 2);
  const temp = Math.max(1e-4, options.temperature ?? 0.5);
  const disjoint = options.disjointMirror ?? true;

  const queryReg = makeReg(queryTera, tr);
  const mirrorReg = mirrorT(queryReg, tr);
  const roundTrip = mirrorT(mirrorReg, tr);
  const involutionError = frDist(queryReg, roundTrip);
  const mirrorSeparation = divergence(queryReg, mirrorReg);

  const scoredForward = availableMinds
    .map((m) => ({
      mindId: m.mindId,
      frDistance: frDist(queryReg, makeReg(m.tera, tr)),
    }))
    .sort((a, b) => a.frDistance - b.frDistance);

  const forwardTop = scoredForward.slice(0, topK);
  const forwardIds = new Set(forwardTop.map((x) => x.mindId));

  const scoredMirrorAll = availableMinds
    .map((m) => ({
      mindId: m.mindId,
      frDistance: frDist(mirrorReg, makeReg(m.tera, tr)),
    }))
    .sort((a, b) => a.frDistance - b.frDistance);

  const mirrorCandidates = disjoint
    ? scoredMirrorAll.filter((m) => !forwardIds.has(m.mindId))
    : scoredMirrorAll;
  const mirrorTop = (mirrorCandidates.length > 0 ? mirrorCandidates : scoredMirrorAll).slice(0, topK);

  const softmaxWeights = (
    items: readonly { readonly mindId: string; readonly frDistance: number }[],
  ) => {
    if (items.length === 0) return [];
    const minD = items[0]!.frDistance;
    const exps = items.map((x) => Math.exp(-(x.frDistance - minD) / temp));
    const sum = exps.reduce((acc, v) => acc + v, 0) || 1;
    return items.map((x, i) => ({
      mindId: x.mindId,
      frDistance: x.frDistance,
      weight: exps[i]! / sum,
    }));
  };

  return {
    queryReg,
    mirrorReg,
    involutionError,
    forwardCoalition: softmaxWeights(forwardTop),
    mirrorCoalition: softmaxWeights(mirrorTop),
    mirrorSeparation,
  };
}

/**
 * Arbitrate a Forward MoE strand against its Householder Mirror strand using WP-37 bounded
 * Fisher–Rao divergence and WP-36 ternary verdict.
 */
export function arbitrateDuplexMoeStrands(
  forwardStrand: DuplexStrandOutput,
  mirrorStrand: DuplexStrandOutput,
  options: {
    readonly threshold?: number;
    readonly tr?: Transcendentals;
  } = {},
): DuplexArbitrationResult {
  const tr = options.tr ?? REFERENCE_TRANSCENDENTALS;
  const threshold = options.threshold ?? 0.18;

  const hasInvalid =
    forwardStrand.outputTera.some((x) => !Number.isFinite(x)) ||
    mirrorStrand.outputTera.some((x) => !Number.isFinite(x));

  if (hasInvalid) {
    return {
      divergence: Number.NaN,
      frDistance: Number.NaN,
      threshold,
      verdict: verdict(Number.NaN, threshold),
      resolution: 'abstain-unknown',
      silentBlendingBlocked: true,
      dominantDivergentAxis: 'T',
      perAxisAngleDelta: [0, 0, 0, 0],
      committedTera: null,
      siblings: [forwardStrand, mirrorStrand],
      verificationTrigger: {
        required: true,
        axis: 'T',
        reason: 'Missing or non-finite strand coordinate (WP-37 unknown state).',
      },
    };
  }

  const regF = makeReg(forwardStrand.outputTera, tr);
  const regM = makeReg(mirrorStrand.outputTera, tr);
  const dist = frDist(regF, regM);
  const d = Math.min(1, dist / FR_MAX);
  const signedVerdict = verdict(d, threshold);

  const deltas: [number, number, number, number] = [
    Math.abs(regF.theta[0] - regM.theta[0]),
    Math.abs(regF.theta[1] - regM.theta[1]),
    Math.abs(regF.theta[2] - regM.theta[2]),
    Math.abs(regF.theta[3] - regM.theta[3]),
  ];

  let domIdx = 0;
  for (let i = 1; i < 4; i++) {
    if (deltas[i]! > deltas[domIdx]!) domIdx = i;
  }
  const dominantDivergentAxis = AXIS_NAMES[domIdx]!;

  if (signedVerdict.polarity === 1) {
    // Strands resonate within θ: commit geodesic midpoint in flat Fisher–Rao angle space.
    const midTheta: [number, number, number, number] = [
      0.5 * (regF.theta[0] + regM.theta[0]),
      0.5 * (regF.theta[1] + regM.theta[1]),
      0.5 * (regF.theta[2] + regM.theta[2]),
      0.5 * (regF.theta[3] + regM.theta[3]),
    ];
    const committedTera: Tera = [
      Math.sin(midTheta[0] / 2) ** 2,
      Math.sin(midTheta[1] / 2) ** 2,
      Math.sin(midTheta[2] / 2) ** 2,
      Math.sin(midTheta[3] / 2) ** 2,
    ];
    return {
      divergence: d,
      frDistance: dist,
      threshold,
      verdict: signedVerdict,
      resolution: 'commit-fast',
      silentBlendingBlocked: false,
      dominantDivergentAxis,
      perAxisAngleDelta: deltas,
      committedTera,
      siblings: [forwardStrand, mirrorStrand],
      verificationTrigger: {
        required: false,
        axis: dominantDivergentAxis,
        reason: 'Forward and mirror coalitions resonate within Fisher–Rao bound.',
      },
    };
  }

  // WP-37 §11: Divergent strands MUST NOT be silently averaged into a synthetic hallucination.
  return {
    divergence: d,
    frDistance: dist,
    threshold,
    verdict: signedVerdict,
    resolution: 'preserve-dialectical-siblings',
    silentBlendingBlocked: true,
    dominantDivergentAxis,
    perAxisAngleDelta: deltas,
    committedTera: null,
    siblings: [forwardStrand, mirrorStrand],
    verificationTrigger: {
      required: true,
      axis: dominantDivergentAxis,
      reason: `Forward and Householder mirror coalitions diverged (d=${d.toFixed(4)} > θ=${threshold}) along axis ${dominantDivergentAxis}; silent blending blocked per WP-37 §11.`,
    },
  };
}
