// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Sovereign-Native Zero-Base-Retrain Pass-2 Loop Adapter (`@aamt/yare`).
 * Creator & Chief Architect: Weslyn Whitehead · MaiiaM Sovereign OS
 *
 * Implements the Prelude + 2x-Looped Core + Coda surgical retrofit for frozen `.aamt`
 * ternary/1-bit checkpoints (e.g. Prelude `0..7`, Core `8..23` x 2, Coda `24..31`):
 *
 * 1. **100% Frozen Base `.aamt` Weights:** Prelude, Core Pass 1, and Coda never mutate base tensors.
 * 2. **Pass-2 Rank-8/16 LoRA + RMSNorm Scale Adapter (`.nvfm` / ACE MIL):** Adapts the activation
 *    distribution jump from `coreEnd` (`23`) back into `coreStart` (`8`) via multiplicative per-channel
 *    `preAttnRmsScale` / `postAttnRmsScale` (`f32[hiddenDim]`, initialized to `1.0`) and low-rank
 *    `(down, up)` adapters (`rank ∈ {8, 16}`).
 * 3. **Zero-Initialized Scalar Residual Gates `α_ℓ^(2)`:** Initialized to `0.0` so at step 0 of
 *    Alchemist training, Pass 2 is an **exact bit-identical no-op** over the base `.aamt` model,
 *    guaranteeing monotonic quality improvement as gates open.
 * 4. **Apple Neural Engine `<ios16>` MIL Lowering (`lowerPass2LoopLayerMil`):** Folds `preAttnRmsScale`
 *    into `down` and `loraScale * alphaGate` into `up`, emitting a native two-conv `<ios16>` MIL program.
 * 5. **Alchemist Closed-Form Monotonic Calibrator (`calibratePass2LoopAdapterAlchemist`):** Calibrates
 *    distribution-matching RMSNorm scales, Eckart–Young SVD rank-`r` adapters, and non-negative
 *    residual projection gates `α_ℓ^(2)* >= 0` with provably non-increasing reconstruction error.
 */

import { lowerAceDense, type AceBucket, type AceDenseProgram } from './ace';
import {
  assertAceModelCompatibility,
  parseAceModelBinding,
  type AceCheckpointIdentity,
  type AceModelBinding,
} from './ace-model';

export type Pass2KvMode = 'read-only-pass1' | 'separate-pass2-slot';

export interface Pass2LoopLayerSpec {
  /** Zero-based transformer layer index inside `[coreStart .. coreEnd]`. */
  readonly layer: number;
  /**
   * Scalar Pass-2 residual gate `α_ℓ^(2)` (`0.0` at step 0 => exact bit-identical no-op over Pass 1).
   */
  readonly alphaGate: number;
  /** Multiplicative scale `γ_pre ∈ R^{hiddenDim}` applied on top of Pass 1's `input_layernorm.weight` (init `1.0`). */
  readonly preAttnRmsScale: readonly number[];
  /** Multiplicative scale `γ_post ∈ R^{hiddenDim}` applied on top of Pass 1's `post_attention_layernorm.weight` (init `1.0`). */
  readonly postAttnRmsScale: readonly number[];
  /** Row-major `[rank][hiddenDim]` Pass-2 LoRA down-projection `A_ℓ^(2)`. */
  readonly down: readonly number[];
  /** Row-major `[hiddenDim][rank]` Pass-2 LoRA up-projection `B_ℓ^(2)`. */
  readonly up: readonly number[];
  /** Target projection module (`'o_proj'`, `'q_proj'`, `'down_proj'`, or `'residual'`). */
  readonly targetModule?: 'q_proj' | 'o_proj' | 'down_proj' | 'residual';
}

export interface Pass2LoopAdapterArtifact {
  readonly kind: 'pass2-loop-adapter';
  readonly modelBinding: AceModelBinding;
  readonly hiddenDim: number;
  readonly totalLayers: number;
  /** Inclusive `[start, end]` of Prelude layers executed once (`0 .. coreStart - 1`). */
  readonly preludeRange: readonly [number, number];
  /** Inclusive `[coreStart, coreEnd]` of Core layers executed twice (Pass 1 then Pass 2). */
  readonly coreRange: readonly [number, number];
  /** Inclusive `[start, end]` of Coda layers executed once (`coreEnd + 1 .. totalLayers - 1`). */
  readonly codaRange: readonly [number, number];
  /** Effective depth `totalLayers + (coreEnd - coreStart + 1)` (e.g. `32 + 16 = 48`, or `78 + 28 = 106`). */
  readonly effectiveLayerPasses: number;
  readonly rank: 8 | 16;
  readonly loraScale: number;
  readonly kvMode: Pass2KvMode;
  readonly layers: readonly Pass2LoopLayerSpec[];
  readonly trainedOn: Record<string, string | number>;
  readonly heldOutMetrics?: Record<string, number>;
  readonly trainedAt?: string;
  readonly note?: string;
}

export interface Pass2NvfmShardExport {
  readonly shardId: string;
  readonly layer: number;
  readonly hiddenDim: number;
  readonly rank: 8 | 16;
  readonly alphaScale: number;
  readonly alphaGate: number;
  readonly preAttnRmsScale: Float32Array;
  readonly postAttnRmsScale: Float32Array;
  readonly down: Float32Array;
  readonly up: Float32Array;
}

const isFiniteNumbers = (arr: unknown, len: number): arr is number[] =>
  Array.isArray(arr) &&
  arr.length === len &&
  arr.every((v) => typeof v === 'number' && Number.isFinite(v));

/**
 * Deterministic Stiefel-orthonormal row initializer for `down ∈ R^{rank × hiddenDim}` (0 RNG),
 * paired with exact `0.0` `up` and `0.0` `alphaGate` so initial output is identically zero while
 * conditioning downstream gradients.
 */
function buildDeterministicOrthonormalDown(rank: number, hiddenDim: number): number[] {
  const mat = new Float64Array(rank * hiddenDim);
  for (let r = 0; r < rank; r++) {
    const freq = (r + 1) * 0.6180339887498949 * Math.PI;
    for (let c = 0; c < hiddenDim; c++) {
      mat[r * hiddenDim + c] = Math.cos(freq * (c + 0.5) / hiddenDim + r * 0.37);
    }
    // Two-pass Modified Gram-Schmidt against earlier rows
    for (let pass = 0; pass < 2; pass++) {
      for (let k = 0; k < r; k++) {
        let dot = 0;
        for (let c = 0; c < hiddenDim; c++) dot += mat[k * hiddenDim + c]! * mat[r * hiddenDim + c]!;
        for (let c = 0; c < hiddenDim; c++) mat[r * hiddenDim + c]! -= dot * mat[k * hiddenDim + c]!;
      }
    }
    let norm2 = 0;
    for (let c = 0; c < hiddenDim; c++) norm2 += mat[r * hiddenDim + c]! * mat[r * hiddenDim + c]!;
    const inv = norm2 > 1e-18 ? 1 / Math.sqrt(norm2) : 0;
    for (let c = 0; c < hiddenDim; c++) mat[r * hiddenDim + c]! *= inv;
  }
  return Array.from(mat);
}

/**
 * Construct a pristine Zero-Initialized Pass-2 Loop Adapter (`α_ℓ^(2) = 0.0`, `γ_rms = 1.0`, `up = 0.0`).
 * At step 0 of Alchemist training, mounting this adapter is guaranteed to be a bit-identical no-op
 * over the frozen base `.aamt` checkpoint.
 */
export function createZeroInitPass2LoopAdapter(options: {
  readonly modelBinding: AceModelBinding;
  readonly totalLayers?: number;
  readonly coreRange?: readonly [number, number];
  readonly rank?: 8 | 16;
  readonly loraScale?: number;
  readonly kvMode?: Pass2KvMode;
  readonly targetModule?: 'q_proj' | 'o_proj' | 'down_proj' | 'residual';
}): Pass2LoopAdapterArtifact {
  const hiddenDim = options.modelBinding.hiddenDim;
  if (!Number.isInteger(hiddenDim) || hiddenDim < 8 || hiddenDim % 8 !== 0) {
    throw new Error('pass2-loop-adapter: hiddenDim must be a multiple of 8, at least 8.');
  }
  const totalLayers = options.totalLayers ?? 32;
  if (!Number.isInteger(totalLayers) || totalLayers < 3) {
    throw new Error('pass2-loop-adapter: totalLayers must be an integer >= 3.');
  }
  const defaultStart = Math.floor(totalLayers * 0.25);
  const defaultEnd = Math.floor(totalLayers * 0.75) - 1;
  const [coreStart, coreEnd] = options.coreRange ?? [defaultStart, defaultEnd];
  if (
    !Number.isInteger(coreStart) ||
    !Number.isInteger(coreEnd) ||
    coreStart < 1 ||
    coreEnd < coreStart ||
    coreEnd >= totalLayers - 1
  ) {
    throw new RangeError(
      `pass2-loop-adapter: coreRange [${coreStart}, ${coreEnd}] must lie strictly inside (0, ${totalLayers - 1}) so Prelude and Coda are non-empty.`,
    );
  }

  const rank = options.rank ?? 8;
  if (rank !== 8 && rank !== 16) {
    throw new Error('pass2-loop-adapter: rank must be 8 or 16.');
  }
  const loraScale = options.loraScale ?? 2.0;
  const kvMode = options.kvMode ?? 'read-only-pass1';
  const targetModule = options.targetModule ?? 'o_proj';

  const unitRms = new Array<number>(hiddenDim).fill(1.0);
  const zeroUp = new Array<number>(hiddenDim * rank).fill(0.0);
  const orthoDown = buildDeterministicOrthonormalDown(rank, hiddenDim);

  const layers: Pass2LoopLayerSpec[] = [];
  for (let l = coreStart; l <= coreEnd; l++) {
    layers.push({
      layer: l,
      alphaGate: 0.0,
      preAttnRmsScale: [...unitRms],
      postAttnRmsScale: [...unitRms],
      down: [...orthoDown],
      up: [...zeroUp],
      targetModule,
    });
  }

  const coreCount = coreEnd - coreStart + 1;
  return {
    kind: 'pass2-loop-adapter',
    modelBinding: options.modelBinding,
    hiddenDim,
    totalLayers,
    preludeRange: [0, coreStart - 1],
    coreRange: [coreStart, coreEnd],
    codaRange: [coreEnd + 1, totalLayers - 1],
    effectiveLayerPasses: totalLayers + coreCount,
    rank,
    loraScale,
    kvMode,
    layers,
    trainedOn: {
      stage: 'alchemist-step-0-zero-init',
      coreLayers: coreCount,
      effectiveLayerPasses: totalLayers + coreCount,
    },
    note: 'Zero-initialized Pass-2 Loop Adapter (alphaGate = 0.0 => exact bit-identical base checkpoint parity)',
  };
}

/** Validate and parse a `Pass2LoopAdapterArtifact` from JSON/untrusted input. */
export function parsePass2LoopAdapterArtifact(value: unknown): Pass2LoopAdapterArtifact {
  if (!value || typeof value !== 'object') {
    throw new Error('pass2-loop-adapter: artifact must be an object.');
  }
  const raw = value as Record<string, unknown>;
  if (raw.kind !== 'pass2-loop-adapter') {
    throw new Error("pass2-loop-adapter: kind must be 'pass2-loop-adapter'.");
  }
  const modelBinding = parseAceModelBinding(raw.modelBinding);
  const hiddenDim = modelBinding.hiddenDim;
  if (raw.hiddenDim !== hiddenDim) {
    throw new Error(`pass2-loop-adapter: hiddenDim ${String(raw.hiddenDim)} != binding ${hiddenDim}.`);
  }
  const totalLayers = raw.totalLayers;
  if (!Number.isInteger(totalLayers) || (totalLayers as number) < 3) {
    throw new Error('pass2-loop-adapter: totalLayers must be an integer >= 3.');
  }
  const rank = raw.rank;
  if (rank !== 8 && rank !== 16) {
    throw new Error('pass2-loop-adapter: rank must be 8 or 16.');
  }
  if (!Number.isFinite(raw.loraScale) || (raw.loraScale as number) <= 0) {
    throw new Error('pass2-loop-adapter: loraScale must be a positive finite number.');
  }
  const kvMode = raw.kvMode;
  if (kvMode !== 'read-only-pass1' && kvMode !== 'separate-pass2-slot') {
    throw new Error("pass2-loop-adapter: kvMode must be 'read-only-pass1' or 'separate-pass2-slot'.");
  }
  if (!Array.isArray(raw.coreRange) || raw.coreRange.length !== 2) {
    throw new Error('pass2-loop-adapter: coreRange [coreStart, coreEnd] is required.');
  }
  const [coreStart, coreEnd] = raw.coreRange as [number, number];
  if (
    !Number.isInteger(coreStart) ||
    !Number.isInteger(coreEnd) ||
    coreStart < 1 ||
    coreEnd < coreStart ||
    coreEnd >= (totalLayers as number) - 1
  ) {
    throw new RangeError('pass2-loop-adapter: invalid coreRange bounds.');
  }
  if (!Array.isArray(raw.layers) || raw.layers.length !== coreEnd - coreStart + 1) {
    throw new Error('pass2-loop-adapter: layers must contain exactly one entry per Core layer.');
  }

  const parsedLayers: Pass2LoopLayerSpec[] = [];
  for (let i = 0; i < raw.layers.length; i++) {
    const entry = raw.layers[i] as Record<string, unknown>;
    const expectedLayer = coreStart + i;
    if (!entry || entry.layer !== expectedLayer) {
      throw new Error(`pass2-loop-adapter: expected layer ${expectedLayer} at index ${i}.`);
    }
    if (typeof entry.alphaGate !== 'number' || !Number.isFinite(entry.alphaGate)) {
      throw new Error(`pass2-loop-adapter: layer ${expectedLayer} alphaGate must be finite.`);
    }
    if (!isFiniteNumbers(entry.preAttnRmsScale, hiddenDim)) {
      throw new Error(`pass2-loop-adapter: layer ${expectedLayer} preAttnRmsScale length != ${hiddenDim}.`);
    }
    if (!isFiniteNumbers(entry.postAttnRmsScale, hiddenDim)) {
      throw new Error(`pass2-loop-adapter: layer ${expectedLayer} postAttnRmsScale length != ${hiddenDim}.`);
    }
    if (!isFiniteNumbers(entry.down, rank * hiddenDim)) {
      throw new Error(`pass2-loop-adapter: layer ${expectedLayer} down length != ${rank * hiddenDim}.`);
    }
    if (!isFiniteNumbers(entry.up, hiddenDim * rank)) {
      throw new Error(`pass2-loop-adapter: layer ${expectedLayer} up length != ${hiddenDim * rank}.`);
    }
    parsedLayers.push({
      layer: expectedLayer,
      alphaGate: entry.alphaGate,
      preAttnRmsScale: entry.preAttnRmsScale,
      postAttnRmsScale: entry.postAttnRmsScale,
      down: entry.down,
      up: entry.up,
      ...(typeof entry.targetModule === 'string'
        ? { targetModule: entry.targetModule as Pass2LoopLayerSpec['targetModule'] }
        : {}),
    });
  }

  const coreCount = coreEnd - coreStart + 1;
  return {
    kind: 'pass2-loop-adapter',
    modelBinding,
    hiddenDim,
    totalLayers: totalLayers as number,
    preludeRange: [0, coreStart - 1],
    coreRange: [coreStart, coreEnd],
    codaRange: [coreEnd + 1, (totalLayers as number) - 1],
    effectiveLayerPasses: (totalLayers as number) + coreCount,
    rank,
    loraScale: raw.loraScale as number,
    kvMode,
    layers: parsedLayers,
    trainedOn: (raw.trainedOn as Record<string, string | number>) ?? {},
    ...(raw.heldOutMetrics && typeof raw.heldOutMetrics === 'object'
      ? { heldOutMetrics: raw.heldOutMetrics as Record<string, number> }
      : {}),
    ...(typeof raw.trainedAt === 'string' ? { trainedAt: raw.trainedAt } : {}),
    ...(typeof raw.note === 'string' ? { note: raw.note } : {}),
  };
}

/** True iff every Core layer's `alphaGate === 0`, making Pass 2 a strict mathematical no-op. */
export function isPass2LoopZeroGated(artifact: Pass2LoopAdapterArtifact): boolean {
  return artifact.layers.every((l) => l.alphaGate === 0);
}

/** Verify checkpoint identity compatibility before mounting a Pass-2 Loop Adapter. */
export function assertPass2LoopCompatibility(
  artifact: Pass2LoopAdapterArtifact,
  checkpoint: AceCheckpointIdentity,
): void {
  assertAceModelCompatibility(artifact.modelBinding, checkpoint);
}

/**
 * Lower one Core layer's Pass-2 adapter (`preAttnRmsScale`-modulated `down` -> `loraScale * alphaGate`-gated `up`)
 * into a two-conv Apple Neural Engine `<ios16>` MIL program (`AceDenseProgram`).
 */
export function lowerPass2LoopLayerMil(
  artifact: Pass2LoopAdapterArtifact,
  layer: number,
  options: { readonly bucket: AceBucket; readonly name?: string },
): AceDenseProgram {
  const entry = artifact.layers.find((l) => l.layer === layer);
  if (!entry) {
    throw new Error(`pass2-loop-adapter: layer ${layer} is outside Core range [${artifact.coreRange[0]}, ${artifact.coreRange[1]}].`);
  }
  const C = artifact.hiddenDim;
  const R = artifact.rank;

  // Fold per-channel RMSNorm distribution-shift scale into down[r, c] and scalar alphaGate into up[c, r]
  const foldedDown = new Float32Array(R * C);
  for (let r = 0; r < R; r++) {
    for (let c = 0; c < C; c++) {
      foldedDown[r * C + c] = entry.down[r * C + c]! * entry.preAttnRmsScale[c]!;
    }
  }

  const effScale = artifact.loraScale * entry.alphaGate;
  const foldedUp = new Float32Array(C * R);
  for (let c = 0; c < C; c++) {
    for (let r = 0; r < R; r++) {
      foldedUp[c * R + r] = entry.up[c * R + r]! * effScale;
    }
  }

  return lowerAceDense({
    name: options.name ?? `pass2_loop_l${layer}`,
    bucket: options.bucket,
    inputChannels: C,
    layers: [
      { weight: foldedDown, inChannels: C, outChannels: R },
      { weight: foldedUp, inChannels: R, outChannels: C },
    ],
  });
}

/**
 * Host CPU reference evaluator for one Pass-2 Core layer's RMS-scaled + `α_ℓ^(2)`-gated LoRA delta
 * (`[hiddenDim, bucket]` channel-first ANE layout). Guaranteed identically `0` when `alphaGate === 0`.
 */
export function evaluatePass2LoopDeltaCpu(
  artifact: Pass2LoopAdapterArtifact,
  layer: number,
  rmsNormalizedHidden: ArrayLike<number>,
  bucket = 1,
): Float32Array {
  const entry = artifact.layers.find((l) => l.layer === layer);
  if (!entry) {
    throw new Error(`pass2-loop-adapter: layer ${layer} is outside Core range.`);
  }
  const C = artifact.hiddenDim;
  const R = artifact.rank;
  if (rmsNormalizedHidden.length !== C * bucket) {
    throw new Error(`pass2-loop-adapter: expected ${C * bucket} values, got ${rmsNormalizedHidden.length}.`);
  }
  const out = new Float32Array(C * bucket);
  if (entry.alphaGate === 0) return out;

  const effScale = artifact.loraScale * entry.alphaGate;
  const mid = new Float64Array(R * bucket);
  for (let r = 0; r < R; r++) {
    for (let s = 0; s < bucket; s++) {
      let acc = 0;
      for (let c = 0; c < C; c++) {
        const scaledX = (rmsNormalizedHidden[c * bucket + s] ?? 0) * entry.preAttnRmsScale[c]!;
        acc += entry.down[r * C + c]! * scaledX;
      }
      mid[r * bucket + s] = acc;
    }
  }
  for (let c = 0; c < C; c++) {
    for (let s = 0; s < bucket; s++) {
      let acc = 0;
      for (let r = 0; r < R; r++) {
        acc += entry.up[c * R + r]! * mid[r * bucket + s]!;
      }
      out[c * bucket + s] = acc * effScale;
    }
  }
  return out;
}

/** Export Pass-2 Loop Adapter layers into `.nvfm`-compatible shard descriptors. */
export function exportPass2LoopToNvfmShards(
  artifact: Pass2LoopAdapterArtifact,
  shardPrefix = 'pass2_loop',
): Pass2NvfmShardExport[] {
  return artifact.layers.map((entry) => ({
    shardId: `${shardPrefix}_L${entry.layer}`,
    layer: entry.layer,
    hiddenDim: artifact.hiddenDim,
    rank: artifact.rank,
    alphaScale: artifact.loraScale,
    alphaGate: entry.alphaGate,
    preAttnRmsScale: Float32Array.from(entry.preAttnRmsScale),
    postAttnRmsScale: Float32Array.from(entry.postAttnRmsScale),
    down: Float32Array.from(entry.down),
    up: Float32Array.from(entry.up),
  }));
}

// ── Alchemist Closed-Form Zero-Init Monotonic Calibrator ─────────────────────

export interface Pass2LayerCalibrationTrace {
  readonly layer: number;
  /** Pass-1 reference normalized activations `[N][hiddenDim]` at layer `ℓ` (`N` calibration tokens). */
  readonly pass1NormActivations: readonly ArrayLike<number>[];
  /** Pass-2 incoming normalized activations `[N][hiddenDim]` (after looping from `coreEnd -> coreStart`). */
  readonly pass2NormActivations: readonly ArrayLike<number>[];
  /** Desired residual refinement delta `[N][hiddenDim]` (`h_teacher - h_pass1`) at layer `ℓ`. */
  readonly targetResidualDeltas: readonly ArrayLike<number>[];
}

export interface CalibratedPass2LoopResult {
  readonly artifact: Pass2LoopAdapterArtifact;
  readonly perLayerMetrics: readonly {
    readonly layer: number;
    readonly calibratedAlphaGate: number;
    readonly errorBeforeSq: number;
    readonly errorAfterSq: number;
    readonly monotonicImprovement: boolean;
    readonly meanRmsScaleShift: number;
  }[];
}

function solveSpdSmall(A: Float64Array, b: Float64Array, m: number): Float64Array {
  const M = Float64Array.from(A);
  const rhs = Float64Array.from(b);
  for (let col = 0; col < m; col++) {
    let pivot = col;
    let maxV = Math.abs(M[col * m + col]!);
    for (let row = col + 1; row < m; row++) {
      const val = Math.abs(M[row * m + col]!);
      if (val > maxV) {
        maxV = val;
        pivot = row;
      }
    }
    if (maxV < 1e-18) continue;
    if (pivot !== col) {
      for (let k = col; k < m; k++) {
        const t = M[col * m + k]!;
        M[col * m + k] = M[pivot * m + k]!;
        M[pivot * m + k] = t;
      }
      const tb = rhs[col]!;
      rhs[col] = rhs[pivot]!;
      rhs[pivot] = tb;
    }
    const diag = M[col * m + col]!;
    for (let row = col + 1; row < m; row++) {
      const f = M[row * m + col]! / diag;
      rhs[row]! -= f * rhs[col]!;
      for (let k = col; k < m; k++) M[row * m + k]! -= f * M[col * m + k]!;
    }
  }
  const x = new Float64Array(m);
  for (let i = m - 1; i >= 0; i--) {
    let acc = rhs[i]!;
    for (let j = i + 1; j < m; j++) acc -= M[i * m + j]! * x[j]!;
    const diag = M[i * m + i]!;
    x[i] = Math.abs(diag) > 1e-18 ? acc / diag : 0;
  }
  return x;
}

function jacobiEigenSymmetric(G: Float64Array, m: number): { values: Float64Array; vectors: Float64Array } {
  const A = Float64Array.from(G);
  const V = new Float64Array(m * m);
  for (let i = 0; i < m; i++) V[i * m + i] = 1;
  for (let sweep = 0; sweep < 28; sweep++) {
    let off = 0;
    for (let p = 0; p < m; p++) for (let q = p + 1; q < m; q++) off += A[p * m + q]! ** 2;
    if (off < 1e-26) break;
    for (let p = 0; p < m - 1; p++) {
      for (let q = p + 1; q < m; q++) {
        const apq = A[p * m + q]!;
        if (Math.abs(apq) < 1e-15) continue;
        const app = A[p * m + p]!;
        const aqq = A[q * m + q]!;
        const tau = (aqq - app) / (2 * apq);
        const t = tau >= 0 ? 1 / (tau + Math.hypot(1, tau)) : -1 / (-tau + Math.hypot(1, tau));
        const c = 1 / Math.hypot(1, t);
        const s = t * c;
        A[p * m + p] = app - t * apq;
        A[q * m + q] = aqq + t * apq;
        A[p * m + q] = 0;
        A[q * m + p] = 0;
        for (let r = 0; r < m; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * m + p]!;
          const arq = A[r * m + q]!;
          A[r * m + p] = c * arp - s * arq;
          A[p * m + r] = A[r * m + p]!;
          A[r * m + q] = s * arp + c * arq;
          A[q * m + r] = A[r * m + q]!;
        }
        for (let r = 0; r < m; r++) {
          const vrp = V[r * m + p]!;
          const vrq = V[r * m + q]!;
          V[r * m + p] = c * vrp - s * vrq;
          V[r * m + q] = s * vrp + c * vrq;
        }
      }
    }
  }
  const order = Array.from({ length: m }, (_, i) => i).sort((a, b) => A[b * m + b]! - A[a * m + a]!);
  const values = new Float64Array(m);
  const vectors = new Float64Array(m * m);
  for (let col = 0; col < m; col++) {
    const src = order[col]!;
    values[col] = Math.max(0, A[src * m + src]!);
    for (let row = 0; row < m; row++) vectors[row * m + col] = V[row * m + src]!;
  }
  return { values, vectors };
}

/**
 * Calibrate a Zero-Initialized Pass-2 Loop Adapter from Alchemist teacher/distillation traces:
 *   1. Matches channelwise RMS scales `γ_pre[c] = clamp(rms(pass1[c]) / rms(pass2[c]), 0.25, 4.0)`
 *      to absorb the distribution jump from `coreEnd` back into `coreStart`.
 *   2. Solves the Eckart–Young SVD rank-`r` ridge adapter `(down, up)` over the rescaled Pass-2 inputs.
 *   3. Computes the exact non-negative orthogonal-projection gate `α_ℓ^(2)* ∈ [0, 1]`, guaranteeing
 *      `||ΔY* - α_ℓ^(2)* ΔŶ||_F² <= ||ΔY*||_F²` on every Core layer (staying `0.0` if unaligned).
 */
export function calibratePass2LoopAdapterAlchemist(
  baseAdapter: Pass2LoopAdapterArtifact,
  traces: readonly Pass2LayerCalibrationTrace[],
  options: { readonly ridgeLambda?: number } = {},
): CalibratedPass2LoopResult {
  const C = baseAdapter.hiddenDim;
  const R = baseAdapter.rank;
  const scale = baseAdapter.loraScale;
  const lambda = options.ridgeLambda ?? 1e-4;

  const traceByLayer = new Map<number, Pass2LayerCalibrationTrace>(traces.map((t) => [t.layer, t]));
  const updatedLayers: Pass2LoopLayerSpec[] = [];
  const perLayerMetrics: Array<{
    layer: number;
    calibratedAlphaGate: number;
    errorBeforeSq: number;
    errorAfterSq: number;
    monotonicImprovement: boolean;
    meanRmsScaleShift: number;
  }> = [];

  for (const spec of baseAdapter.layers) {
    const tr = traceByLayer.get(spec.layer);
    const N = tr ? Math.min(tr.pass1NormActivations.length, tr.pass2NormActivations.length, tr.targetResidualDeltas.length) : 0;
    if (!tr || N === 0) {
      updatedLayers.push(spec);
      perLayerMetrics.push({
        layer: spec.layer,
        calibratedAlphaGate: spec.alphaGate,
        errorBeforeSq: 0,
        errorAfterSq: 0,
        monotonicImprovement: true,
        meanRmsScaleShift: 0,
      });
      continue;
    }

    // 1. Per-channel RMS distribution alignment between Pass-2 entry and Pass-1 reference
    const preAttnRmsScale = new Array<number>(C);
    let scaleShiftAcc = 0;
    for (let c = 0; c < C; c++) {
      let s1 = 0;
      let s2 = 0;
      for (let i = 0; i < N; i++) {
        const v1 = tr.pass1NormActivations[i]![c] ?? 0;
        const v2 = tr.pass2NormActivations[i]![c] ?? 0;
        s1 += v1 * v1;
        s2 += v2 * v2;
      }
      const rms1 = Math.sqrt(s1 / N + 1e-12);
      const rms2 = Math.sqrt(s2 / N + 1e-12);
      const ratio = Math.max(0.25, Math.min(4.0, rms1 / rms2));
      preAttnRmsScale[c] = ratio;
      scaleShiftAcc += Math.abs(ratio - 1.0);
    }

    // Rescaled Pass-2 design matrix X_tilde[i][c] = pass2[i][c] * preAttnRmsScale[c]
    const X = Array.from({ length: N }, (_, i) => {
      const row = new Float64Array(C);
      const src = tr.pass2NormActivations[i]!;
      for (let c = 0; c < C; c++) row[c] = (src[c] ?? 0) * preAttnRmsScale[c]!;
      return row;
    });

    // 2. Dual ridge operator W* = ΔY (X^T X + λ I_N)^{-1} X^T in [C][C]
    const G = new Float64Array(N * N);
    for (let i = 0; i < N; i++) {
      for (let j = i; j < N; j++) {
        let dot = 0;
        for (let c = 0; c < C; c++) dot += X[i]![c]! * X[j]![c]!;
        const v = dot + (i === j ? lambda : 0);
        G[i * N + j] = v;
        G[j * N + i] = v;
      }
    }

    const Alpha = new Float64Array(N * C);
    for (let c = 0; c < C; c++) {
      const rhs = new Float64Array(N);
      for (let i = 0; i < N; i++) rhs[i] = X[i]![c]!;
      const col = solveSpdSmall(G, rhs, N);
      for (let i = 0; i < N; i++) Alpha[i * C + c] = col[i]!;
    }

    const Wstar = new Float64Array(C * C);
    for (let r = 0; r < C; r++) {
      for (let c = 0; c < C; c++) {
        let sum = 0;
        for (let i = 0; i < N; i++) sum += (tr.targetResidualDeltas[i]![r] ?? 0) * Alpha[i * C + c]!;
        Wstar[r * C + c] = sum;
      }
    }

    const WtW = new Float64Array(C * C);
    for (let i = 0; i < C; i++) {
      for (let j = i; j < C; j++) {
        let sum = 0;
        for (let r = 0; r < C; r++) sum += Wstar[r * C + i]! * Wstar[r * C + j]!;
        WtW[i * C + j] = sum;
        WtW[j * C + i] = sum;
      }
    }

    const { values, vectors: V } = jacobiEigenSymmetric(WtW, C);
    const down = new Array<number>(R * C).fill(0);
    const up = new Array<number>(C * R).fill(0);
    const activeRank = Math.min(R, C);

    for (let k = 0; k < activeRank; k++) {
      const sigma = Math.sqrt(values[k]!);
      if (sigma > 1e-13) {
        const half = Math.sqrt(sigma / scale);
        const invSigma = 1 / sigma;
        for (let r = 0; r < C; r++) {
          let sum = 0;
          for (let c = 0; c < C; c++) sum += Wstar[r * C + c]! * V[c * C + k]!;
          up[r * R + k] = sum * invSigma * half;
        }
        for (let c = 0; c < C; c++) {
          down[k * C + c] = V[c * C + k]! * half;
        }
      }
    }

    // 3. Optimal non-negative scalar residual gate α_ℓ^(2)* = clamp(<ΔŶ, ΔY*> / ||ΔŶ||², 0, 1)
    let errBeforeSq = 0;
    let predNormSq = 0;
    let crossDot = 0;
    const preds: Float64Array[] = [];

    for (let i = 0; i < N; i++) {
      const xi = X[i]!;
      const yi = tr.targetResidualDeltas[i]!;
      const mid = new Float64Array(R);
      for (let k = 0; k < R; k++) {
        let acc = 0;
        for (let c = 0; c < C; c++) acc += down[k * C + c]! * xi[c]!;
        mid[k] = acc;
      }
      const pRow = new Float64Array(C);
      for (let r = 0; r < C; r++) {
        let acc = 0;
        for (let k = 0; k < R; k++) acc += up[r * R + k]! * mid[k]!;
        const p = acc * scale;
        const target = yi[r] ?? 0;
        pRow[r] = p;
        errBeforeSq += target * target;
        predNormSq += p * p;
        crossDot += p * target;
      }
      preds.push(pRow);
    }

    const alphaStar =
      predNormSq > 1e-16 && crossDot > 0 ? Math.min(1.0, crossDot / predNormSq) : 0.0;

    let errAfterSq = 0;
    for (let i = 0; i < N; i++) {
      const yi = tr.targetResidualDeltas[i]!;
      const pi = preds[i]!;
      for (let r = 0; r < C; r++) {
        const diff = (yi[r] ?? 0) - alphaStar * pi[r]!;
        errAfterSq += diff * diff;
      }
    }

    updatedLayers.push({
      ...spec,
      alphaGate: alphaStar,
      preAttnRmsScale,
      down,
      up,
    });
    perLayerMetrics.push({
      layer: spec.layer,
      calibratedAlphaGate: alphaStar,
      errorBeforeSq: errBeforeSq,
      errorAfterSq: errAfterSq,
      monotonicImprovement: errAfterSq <= errBeforeSq + 1e-9,
      meanRmsScaleShift: scaleShiftAcc / C,
    });
  }

  return {
    artifact: {
      ...baseAdapter,
      layers: updatedLayers,
      trainedOn: {
        ...baseAdapter.trainedOn,
        stage: 'alchemist-calibrated-monotonic',
        calibratedLayers: traces.length,
      },
      trainedAt: new Date().toISOString(),
    },
    perLayerMetrics,
  };
}
