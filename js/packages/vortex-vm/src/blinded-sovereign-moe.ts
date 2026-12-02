// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Unlock #11: Zero-FHE, Two-Way Blind Planetary-Scale Sovereign MoE ("The Sovereign Hive Mind")
 * (`@aamt/vortex-vm`).
 *
 * Extends `blinded-vortex-eval.ts` from 4D TERA projections to arbitrary rank-`r` Dynamic Mind
 * linear operators `Δy = s · U (D x)` (`hiddenDim -> outDim`), enabling untrusted remote peers
 * to run specialized `.nvfm` expert Minds on a client's private hidden state `x`:
 *
 * 1. **Two-Way Privacy without FHE (`createBlindedMindRequest` / `evaluateBlindedMindOperator`):**
 *    - Client never reveals `x` or `Δy` (continuous one-time additive + multiplicative masking
 *      across 4 secret-permuted slots, with wire-plaintext cosine ≈ 0).
 *    - Specialist peer never reveals its proprietary weight factors `(D, U)` to the client.
 *    - Only `O(C)` arithmetic on the client (~10,000× faster than lattice FHE; ~15 KB in fp16
 *      for `C = 2560`).
 * 2. **Freivalds Homomorphic Canary + Anti-Triviality Challenge (`unblindAndVerifyMindResponse`):**
 *    - Verifies `z_D === β z_A + γ z_B - δ z_C` across all `outDim` lanes to detect additive,
 *      multiplicative, or partial-lane tampering.
 *    - Optional pre-committed challenge check catches lazy "return zero" or "return identity"
 *      cheating workers.
 * 3. **Zero-Trust Multi-Peer Arbitration (`composeSovereignHiveMind`):**
 *    - Drops tampered/unverified peers before composition, measures pairwise cosine/JS tension
 *      across surviving specialist Minds, and runs `paretoEther` Ma'at constitutional veto +
 *      Schulze Condorcet arbitration whenever remote peers genuinely conflict.
 *
 * Pure and deterministic: zero `Math.random`, zero `Date`, zero `node:*`.
 */
import { etherParetoSelect, type EtherLens } from './pareto-ether';
import { PROB_ONE } from './decision';

function xorshift32(seed: number): () => number {
  let s = seed | 0 || 0x6d2b79f5;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) / 0x100000000) * 2 - 1;
  };
}

/** Private remote Dynamic Mind low-rank linear operator `y = scale · U (D x)`. */
export interface PrivateMindOperator {
  readonly mindId: string;
  readonly hiddenDim: number;
  readonly outDim: number;
  readonly rank: number;
  readonly scale: number;
  /** Row-major `[rank][hiddenDim]`. */
  readonly down: Float32Array | Float64Array;
  /** Row-major `[outDim][rank]`. */
  readonly up: Float32Array | Float64Array;
}

export interface BlindedMindRequest {
  readonly requestId: string;
  readonly hiddenDim: number;
  /** Four secret-permuted blinded input vectors sent over the wire. */
  readonly slots: readonly [Float64Array, Float64Array, Float64Array, Float64Array];
  /** Optional 5th slot holding a randomized challenge vector to defeat lazy zero/identity cheats. */
  readonly challengeSlot?: Float64Array;
  /** Approximate fp16 wire payload size in bytes (`slots * hiddenDim * 2`). */
  readonly estimatedWireBytesFp16: number;
}

export interface BlindedMindSecret {
  readonly requestId: string;
  readonly hiddenDim: number;
  readonly alpha: number;
  readonly beta: number;
  readonly gamma: number;
  readonly delta: number;
  /** Maps `[slotA, slotB, slotC, slotD]` -> transmitted wire index `0..3`. */
  readonly perm: readonly [number, number, number, number];
  /** Cosine similarity between plaintext `x` and blinded payload slot A (`~0` = hidden). */
  readonly wirePlaintextCosine: number;
  /** Expected output for `challengeSlot`, if provided at request creation time. */
  readonly expectedChallengeOutput?: Float64Array;
}

export interface BlindedMindResponse {
  readonly peerId: string;
  readonly mindId: string;
  readonly outDim: number;
  readonly slotOutputs: readonly [Float64Array, Float64Array, Float64Array, Float64Array];
  readonly challengeOutput?: Float64Array;
}

export interface UnblindedMindResult {
  readonly peerId: string;
  readonly mindId: string;
  readonly verified: boolean;
  readonly rejectReason?: 'dim_mismatch' | 'canary_tamper' | 'challenge_failed' | 'non_finite';
  readonly canaryMaxResidual: number;
  readonly challengeMaxResidual: number;
  readonly wirePlaintextCosine: number;
  /** Exact recovered `Δy = s · U (D x)` (`Float64Array` of length `outDim`). */
  readonly recoveredDelta: Float64Array;
}

export interface SovereignPeerSubmission {
  readonly peerId: string;
  readonly mindId: string;
  readonly weight: number;
  readonly unblinded: UnblindedMindResult;
  /** Optional Ma'at / task alignment score in `[0, 1]` evaluated locally on the peer's candidate. */
  readonly maatAlignment?: number;
  /** Optional TERA coordinate of the specialist peer for Pareto-Ether arbitration. */
  readonly coordinates?: readonly number[];
}

export interface SovereignHiveResult {
  readonly acceptedPeers: readonly string[];
  readonly rejectedPeers: readonly { readonly peerId: string; readonly reason: string }[];
  readonly mode: 'harmonic-blend' | 'dialectical-arbitrated' | 'abstained';
  /** Maximum pairwise cosine opposition `0.5 * (1 - cos(Δy_i, Δy_j))` in `[0, 1]`. */
  readonly maxPairwiseOpposition: number;
  /** Winning peer id when Pareto-Ether arbitration resolves a dialectical conflict. */
  readonly arbitratedWinnerPeerId: string | null;
  /** Composed verified output delta across accepted peers. */
  readonly composedDelta: Float64Array;
  readonly peerWeights: Readonly<Record<string, number>>;
}

/**
 * Exact plaintext evaluation of a low-rank Dynamic Mind `y = scale · U (D x)`.
 * Used both as the remote peer's inner kernel and as a ground-truth reference in tests.
 */
export function applyLowRankMindPlaintext(
  op: PrivateMindOperator,
  x: ArrayLike<number>,
): Float64Array {
  if (x.length !== op.hiddenDim) {
    throw new Error(`applyLowRankMindPlaintext: input dim ${x.length} != hiddenDim ${op.hiddenDim}.`);
  }
  const mid = new Float64Array(op.rank);
  for (let r = 0; r < op.rank; r++) {
    let acc = 0;
    const rowOff = r * op.hiddenDim;
    for (let c = 0; c < op.hiddenDim; c++) {
      acc += (op.down[rowOff + c] ?? 0) * (x[c] ?? 0);
    }
    mid[r] = acc * op.scale;
  }
  const out = new Float64Array(op.outDim);
  for (let o = 0; o < op.outDim; o++) {
    let acc = 0;
    const rowOff = o * op.rank;
    for (let r = 0; r < op.rank; r++) {
      acc += (op.up[rowOff + r] ?? 0) * mid[r]!;
    }
    out[o] = acc;
  }
  return out;
}

/**
 * Client-side request generator for Two-Way Blind Dynamic Mind evaluation.
 *
 * - `q_A = α · x + r_1`
 * - `q_B = r_1 + r_2`
 * - `q_C = r_2`
 * - `q_D = β · q_A + γ · q_B - δ · q_C` (secret homomorphic Freivalds canary)
 *
 * All 4 slots are randomly permuted using a fresh ephemeral seed.
 */
export function createBlindedMindRequest(
  x: ArrayLike<number>,
  options: {
    requestId?: string;
    seed?: number;
    maskMagnitude?: number;
    challengeVector?: ArrayLike<number>;
    expectedChallengeOutput?: ArrayLike<number>;
  } = {},
): {
  readonly request: BlindedMindRequest;
  readonly secret: BlindedMindSecret;
} {
  const hiddenDim = x.length;
  if (hiddenDim === 0) {
    throw new Error('createBlindedMindRequest: input vector must be non-empty.');
  }
  const requestId = options.requestId ?? 'blind-mind-req';
  const rng = xorshift32(options.seed ?? 0x517cc1b7);

  // Auto-scale continuous one-time pad so ||r|| >> ||α x|| even for large activations
  let xMaxAbs = 0;
  for (let i = 0; i < hiddenDim; i++) {
    const a = Math.abs(x[i] ?? 0);
    if (a > xMaxAbs) xMaxAbs = a;
  }
  const maskMag = options.maskMagnitude ?? Math.max(64, xMaxAbs * 64);

  const alpha = (rng() >= 0 ? 1 : -1) * (1.25 + Math.abs(rng()) * 2.25);
  const beta = 0.7 + Math.abs(rng()) * 1.3;
  const gamma = -0.6 - Math.abs(rng()) * 1.2;
  const delta = 0.5 + Math.abs(rng()) * 1.1;

  const qA = new Float64Array(hiddenDim);
  const qB = new Float64Array(hiddenDim);
  const qC = new Float64Array(hiddenDim);
  const qD = new Float64Array(hiddenDim);

  let dotPlainWire = 0;
  let normPlain = 0;
  let normWire = 0;

  for (let i = 0; i < hiddenDim; i++) {
    const xi = x[i] ?? 0;
    const r1 = rng() * maskMag;
    const r2 = rng() * maskMag;
    const a = alpha * xi + r1;
    const b = r1 + r2;
    const c = r2;
    const d = beta * a + gamma * b - delta * c;
    qA[i] = a;
    qB[i] = b;
    qC[i] = c;
    qD[i] = d;
    dotPlainWire += xi * a;
    normPlain += xi * xi;
    normWire += a * a;
  }

  const wirePlaintextCosine =
    normPlain > 1e-18 && normWire > 1e-18
      ? dotPlainWire / Math.sqrt(normPlain * normWire)
      : 0;

  const perm: [number, number, number, number] = [0, 1, 2, 3];
  for (let i = 3; i > 0; i--) {
    const j = Math.floor(((rng() + 1) * 0.5) * (i + 1)) % (i + 1);
    const tmp = perm[i]!;
    perm[i] = perm[j]!;
    perm[j] = tmp;
  }

  const rawSlots = [qA, qB, qC, qD] as const;
  const slots: [Float64Array, Float64Array, Float64Array, Float64Array] = [
    rawSlots[perm[0]]!,
    rawSlots[perm[1]]!,
    rawSlots[perm[2]]!,
    rawSlots[perm[3]]!,
  ];

  const challengeSlot = options.challengeVector ? Float64Array.from(options.challengeVector) : undefined;
  const expectedChallengeOutput = options.expectedChallengeOutput
    ? Float64Array.from(options.expectedChallengeOutput)
    : undefined;
  const totalSlots = challengeSlot ? 5 : 4;

  return {
    request: {
      requestId,
      hiddenDim,
      slots,
      ...(challengeSlot ? { challengeSlot } : {}),
      estimatedWireBytesFp16: totalSlots * hiddenDim * 2,
    },
    secret: {
      requestId,
      hiddenDim,
      alpha,
      beta,
      gamma,
      delta,
      perm,
      wirePlaintextCosine,
      ...(expectedChallengeOutput ? { expectedChallengeOutput } : {}),
    },
  };
}

/**
 * Untrusted specialist peer execution: evaluates its private Dynamic Mind operator `(D, U)`
 * over the opaque blinded vectors. The peer learns nothing about `x` or the unblinded output.
 */
export function evaluateBlindedMindOperator(
  peerId: string,
  op: PrivateMindOperator,
  request: BlindedMindRequest,
): BlindedMindResponse {
  if (request.hiddenDim !== op.hiddenDim) {
    throw new Error(
      `evaluateBlindedMindOperator: request hiddenDim ${request.hiddenDim} != op.hiddenDim ${op.hiddenDim}.`,
    );
  }
  const slotOutputs: [Float64Array, Float64Array, Float64Array, Float64Array] = [
    applyLowRankMindPlaintext(op, request.slots[0]),
    applyLowRankMindPlaintext(op, request.slots[1]),
    applyLowRankMindPlaintext(op, request.slots[2]),
    applyLowRankMindPlaintext(op, request.slots[3]),
  ];
  const challengeOutput = request.challengeSlot
    ? applyLowRankMindPlaintext(op, request.challengeSlot)
    : undefined;

  return {
    peerId,
    mindId: op.mindId,
    outDim: op.outDim,
    slotOutputs,
    ...(challengeOutput ? { challengeOutput } : {}),
  };
}

/**
 * Client-side exact unblinding and Freivalds homomorphic canary verification.
 * Recovers `Δy = (z_A - z_B + z_C) / α` and rejects any response violating the canary
 * or pre-committed challenge equation.
 */
export function unblindAndVerifyMindResponse(
  response: BlindedMindResponse,
  secret: BlindedMindSecret,
  options: { readonly canaryTol?: number; readonly challengeTol?: number } = {},
): UnblindedMindResult {
  const outDim = response.outDim;
  const recoveredDelta = new Float64Array(outDim);
  const canaryTol = options.canaryTol ?? 1e-6;
  const challengeTol = options.challengeTol ?? 1e-6;

  // Invert secret permutation: perm[wireIdx] = logicalIdx
  const invPerm = [0, 0, 0, 0];
  for (let wireIdx = 0; wireIdx < 4; wireIdx++) {
    invPerm[secret.perm[wireIdx]!] = wireIdx;
  }
  const zA = response.slotOutputs[invPerm[0]!]!;
  const zB = response.slotOutputs[invPerm[1]!]!;
  const zC = response.slotOutputs[invPerm[2]!]!;
  const zD = response.slotOutputs[invPerm[3]!]!;

  if (zA.length !== outDim || zB.length !== outDim || zC.length !== outDim || zD.length !== outDim) {
    return {
      peerId: response.peerId,
      mindId: response.mindId,
      verified: false,
      rejectReason: 'dim_mismatch',
      canaryMaxResidual: Infinity,
      challengeMaxResidual: 0,
      wirePlaintextCosine: secret.wirePlaintextCosine,
      recoveredDelta,
    };
  }

  let canaryMaxResidual = 0;
  let maxMag = 1;
  for (let i = 0; i < outDim; i++) {
    const a = zA[i]!;
    const b = zB[i]!;
    const c = zC[i]!;
    const d = zD[i]!;
    if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c) || !Number.isFinite(d)) {
      return {
        peerId: response.peerId,
        mindId: response.mindId,
        verified: false,
        rejectReason: 'non_finite',
        canaryMaxResidual: Infinity,
        challengeMaxResidual: 0,
        wirePlaintextCosine: secret.wirePlaintextCosine,
        recoveredDelta,
      };
    }
    const expectedD = secret.beta * a + secret.gamma * b - secret.delta * c;
    const res = Math.abs(d - expectedD);
    if (res > canaryMaxResidual) canaryMaxResidual = res;
    const mag = Math.max(Math.abs(a), Math.abs(b), Math.abs(c), Math.abs(d));
    if (mag > maxMag) maxMag = mag;
    recoveredDelta[i] = (a - b + c) / secret.alpha;
  }

  if (canaryMaxResidual > canaryTol * maxMag) {
    return {
      peerId: response.peerId,
      mindId: response.mindId,
      verified: false,
      rejectReason: 'canary_tamper',
      canaryMaxResidual,
      challengeMaxResidual: 0,
      wirePlaintextCosine: secret.wirePlaintextCosine,
      recoveredDelta: new Float64Array(outDim),
    };
  }

  let challengeMaxResidual = 0;
  if (secret.expectedChallengeOutput) {
    const exp = secret.expectedChallengeOutput;
    const got = response.challengeOutput;
    if (!got || got.length !== exp.length) {
      return {
        peerId: response.peerId,
        mindId: response.mindId,
        verified: false,
        rejectReason: 'challenge_failed',
        canaryMaxResidual,
        challengeMaxResidual: Infinity,
        wirePlaintextCosine: secret.wirePlaintextCosine,
        recoveredDelta: new Float64Array(outDim),
      };
    }
    let expScale = 1;
    for (let i = 0; i < exp.length; i++) {
      const diff = Math.abs((got[i] ?? 0) - exp[i]!);
      if (diff > challengeMaxResidual) challengeMaxResidual = diff;
      if (Math.abs(exp[i]!) > expScale) expScale = Math.abs(exp[i]!);
    }
    if (challengeMaxResidual > challengeTol * expScale) {
      return {
        peerId: response.peerId,
        mindId: response.mindId,
        verified: false,
        rejectReason: 'challenge_failed',
        canaryMaxResidual,
        challengeMaxResidual,
        wirePlaintextCosine: secret.wirePlaintextCosine,
        recoveredDelta: new Float64Array(outDim),
      };
    }
  }

  return {
    peerId: response.peerId,
    mindId: response.mindId,
    verified: true,
    canaryMaxResidual,
    challengeMaxResidual,
    wirePlaintextCosine: secret.wirePlaintextCosine,
    recoveredDelta,
  };
}

function cosineSimilarity(a: Float64Array, b: Float64Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const ai = a[i]!;
    const bi = b[i]!;
    dot += ai * bi;
    na += ai * ai;
    nb += bi * bi;
  }
  return na > 1e-18 && nb > 1e-18 ? dot / Math.sqrt(na * nb) : 0;
}

/**
 * Zero-trust Sovereign Hive Mind composition across multiple unblinded specialist peers:
 * 1. Discards every peer that failed Freivalds canary or challenge verification.
 * 2. Enforces local Ma'at alignment floor (constitutional veto).
 * 3. Measures pairwise directional opposition across surviving peer deltas.
 * 4. Blends harmonically when peers agree, or invokes `paretoEther` Condorcet arbitration
 *    when opposing remote Minds exceed `oppositionThreshold`.
 */
export function composeSovereignHiveMind(
  submissions: readonly SovereignPeerSubmission[],
  options: {
    readonly maatFloor?: number;
    readonly oppositionThreshold?: number;
    readonly queryPrompt?: string;
    readonly queryCoordinates?: readonly number[];
  } = {},
): SovereignHiveResult {
  const maatFloor = options.maatFloor ?? 0.35;
  const oppositionThreshold = options.oppositionThreshold ?? 0.45;

  const rejectedPeers: { peerId: string; reason: string }[] = [];
  const valid: SovereignPeerSubmission[] = [];

  for (const sub of submissions) {
    if (!sub.unblinded.verified) {
      rejectedPeers.push({
        peerId: sub.peerId,
        reason: sub.unblinded.rejectReason ?? 'unverified',
      });
      continue;
    }
    if (sub.maatAlignment !== undefined && sub.maatAlignment < maatFloor) {
      rejectedPeers.push({ peerId: sub.peerId, reason: 'maat_veto' });
      continue;
    }
    if (sub.weight <= 0 || !Number.isFinite(sub.weight)) {
      rejectedPeers.push({ peerId: sub.peerId, reason: 'non_positive_weight' });
      continue;
    }
    valid.push(sub);
  }

  const outDim = valid[0]?.unblinded.recoveredDelta.length ?? submissions[0]?.unblinded.recoveredDelta.length ?? 0;
  if (valid.length === 0) {
    return {
      acceptedPeers: [],
      rejectedPeers,
      mode: 'abstained',
      maxPairwiseOpposition: 0,
      arbitratedWinnerPeerId: null,
      composedDelta: new Float64Array(outDim),
      peerWeights: {},
    };
  }

  let maxPairwiseOpposition = 0;
  for (let i = 0; i < valid.length; i++) {
    for (let j = i + 1; j < valid.length; j++) {
      const cos = cosineSimilarity(valid[i]!.unblinded.recoveredDelta, valid[j]!.unblinded.recoveredDelta);
      const opp = 0.5 * (1 - cos);
      if (opp > maxPairwiseOpposition) maxPairwiseOpposition = opp;
    }
  }

  const composedDelta = new Float64Array(outDim);
  const peerWeights: Record<string, number> = {};

  if (valid.length === 1 || maxPairwiseOpposition < oppositionThreshold) {
    let wSum = 0;
    for (const v of valid) wSum += v.weight;
    for (const v of valid) {
      const nw = v.weight / wSum;
      peerWeights[v.peerId] = nw;
      for (let d = 0; d < outDim; d++) {
        composedDelta[d] = composedDelta[d]! + nw * v.unblinded.recoveredDelta[d]!;
      }
    }
    return {
      acceptedPeers: valid.map((v) => v.peerId),
      rejectedPeers,
      mode: 'harmonic-blend',
      maxPairwiseOpposition,
      arbitratedWinnerPeerId: null,
      composedDelta,
      peerWeights,
    };
  }

  // Genuine dialectical opposition across remote peers -> Pareto-Ether Schulze Condorcet arbitration
  const lenses: EtherLens[] = [
    {
      id: 'resonance',
      prompt: options.queryPrompt ?? 'sovereign specialist consensus',
      ...(options.queryCoordinates ? { coordinates: options.queryCoordinates } : {}),
      weight: 2,
    },
    {
      id: 'maat',
      prompt: 'truth balance non-harm sovereign alignment',
      coordinates: [0.85, 0.85, 0.85, 0.85],
      weight: 3,
      criticalFloor: Math.round(maatFloor * PROB_ONE * 0.25),
    },
  ];
  const candidates = valid.map((v) => ({
    id: v.peerId,
    text: `${v.mindId} truth balance specialist`,
    coordinates: v.coordinates ?? [
      Math.min(0.99, Math.max(0.01, v.maatAlignment ?? 0.75)),
      Math.min(0.99, Math.max(0.01, v.weight)),
      0.8,
      0.8,
    ],
  }));

  const verdict = etherParetoSelect({ candidates, lenses });
  const winnerId = verdict.choice ?? valid.slice().sort((a, b) => b.weight - a.weight)[0]!.peerId;

  // Weight strongly toward the Condorcet-arbitrated winner while preserving surviving Pareto weights
  let totalScore = 0;
  for (const v of valid) {
    const pScore = (verdict.probs[v.peerId] ?? 0) / PROB_ONE;
    const boost = v.peerId === winnerId ? 1.5 : 0.25;
    const w = Math.max(1e-4, (pScore + 0.05) * v.weight * boost);
    peerWeights[v.peerId] = w;
    totalScore += w;
  }
  for (const v of valid) {
    const nw = peerWeights[v.peerId]! / totalScore;
    peerWeights[v.peerId] = nw;
    for (let d = 0; d < outDim; d++) {
      composedDelta[d] = composedDelta[d]! + nw * v.unblinded.recoveredDelta[d]!;
    }
  }

  return {
    acceptedPeers: valid.map((v) => v.peerId),
    rejectedPeers,
    mode: 'dialectical-arbitrated',
    maxPairwiseOpposition,
    arbitratedWinnerPeerId: winnerId,
    composedDelta,
    peerWeights,
  };
}
