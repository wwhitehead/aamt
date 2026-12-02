// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * NavField-MoE -> Apple Neural Engine (`<ios16>` MIL) Bridge (`@aamt/yare`).
 *
 * Bridges dynamic frequency-locked Minds produced by `@maiiam/field`'s `NavFieldMoEEngine`
 * straight into single-dispatch Apple Neural Engine `<ios16>` MIL two-conv programs via
 * `lowerLoraDelta` (`ace-primitives.ts`) and Eckart–Young thin-QR + Jacobi SVD compression
 * (same algebraic core as `ace-moe-fusion.ts`).
 *
 * - **Within a Mind:** All phase-locked shards are already algebraically fused into
 *   `(fusedDown, fusedUp)`. `lowerDynamicMindToAce` pads to ANE's 8-channel multiple (exact)
 *   or SVD-compresses to a fixed hardware `targetRank` (e.g. `8` or `16`) and emits one
 *   `<ios16>` MIL program.
 * - **Across Minds (`compileNavFieldBrainstormToAce`):**
 *   - `harmonic-consensus`: collapses all aligned Minds into **one** fused `<ios16>` ANE MIL
 *     program (`consensusProgram`) for zero extra IOSurface round-trips.
 *   - `dialectical-brainstorm`: lowers **each** opposing Mind to its own `<ios16>` ANE MIL
 *     program (`mindPrograms[]`) so holonomy-separated hypotheses execute as parallel branches
 *     instead of being blurred by naive MoE averaging.
 */

import type { AceBucket, AceDenseProgram } from './ace';
import { lowerLoraDelta } from './ace-primitives';

/** Structural match for `FusedMindOperator` from `@maiiam/field` (avoids circular pkg deps). */
export interface NavFieldMindOperatorLike {
  readonly mindId: string;
  readonly hiddenDim: number;
  readonly fusedRank: number;
  readonly shardCount: number;
  /** Row-major `[fusedRank][hiddenDim]`. */
  readonly fusedDown: Float32Array;
  /** Row-major `[hiddenDim][fusedRank]`. */
  readonly fusedUp: Float32Array;
}

export interface NavFieldBranchLike {
  readonly mindId: string;
  readonly weight: number;
  readonly holonomyBridges: number;
}

/** Structural match for `BrainstormResult` from `@maiiam/field`. */
export interface NavFieldBrainstormLike {
  readonly mode: 'harmonic-consensus' | 'dialectical-brainstorm';
  readonly branches: readonly NavFieldBranchLike[];
  readonly maxTension: number;
  readonly hasUnresolvedHolonomy: boolean;
}

export interface LowerDynamicMindOptions {
  readonly bucket: AceBucket;
  readonly name?: string;
  /**
   * Optional fixed ANE rank (multiple of 8, >= 8). When set and `< op.fusedRank`,
   * runs thin-QR + Jacobi SVD compression down to `targetRank`; otherwise emits an exact
   * block-rank program (zero-padded to a multiple of 8 if needed).
   */
  readonly targetRank?: number;
}

export interface CompiledDynamicMindAce {
  readonly mindId: string;
  readonly name: string;
  readonly mode: 'exact-block-rank' | 'svd-rank-r';
  readonly bucket: AceBucket;
  readonly hiddenDim: number;
  readonly sourceRank: number;
  readonly aneRank: number;
  readonly shardCount: number;
  /** Row-major `[aneRank][hiddenDim]`. */
  readonly fusedDown: Float32Array;
  /** Row-major `[hiddenDim][aneRank]`. */
  readonly fusedUp: Float32Array;
  /** Single two-conv `<ios16>` ANE MIL program (`down -> up`). */
  readonly program: AceDenseProgram;
  /** Fraction of spectral energy retained (`1.0` for exact block-rank). */
  readonly retainedSpectralEnergy: number;
  /** Singular values when SVD compression ran. */
  readonly singularValues?: readonly number[];
}

export interface CompileBrainstormAceOptions {
  readonly bucket: AceBucket;
  /** Optional target rank for SVD compression per compiled program (multiple of 8). */
  readonly targetRank?: number;
  /**
   * When `true` (default) and `brainstorm.mode === 'harmonic-consensus'`, merges all harmonic
   * Minds into one single `<ios16>` ANE MIL program (`consensusProgram`).
   */
  readonly collapseHarmonic?: boolean;
  readonly namePrefix?: string;
}

export interface NavFieldAceExecutionPlan {
  readonly mode: 'single-dispatch-consensus' | 'multi-branch-dialectical';
  readonly bucket: AceBucket;
  readonly hiddenDim: number;
  readonly dispatchCount: number;
  readonly maxTension: number;
  readonly hasUnresolvedHolonomy: boolean;
  /** Present when harmonic Minds were collapsed into one single ANE dispatch. */
  readonly consensusProgram?: CompiledDynamicMindAce;
  /** Per-Mind ANE programs (length 1 in consensus mode or M in dialectical brainstorm mode). */
  readonly mindPrograms: readonly {
    readonly weight: number;
    readonly holonomyBridges: number;
    readonly compiled: CompiledDynamicMindAce;
  }[];
}

// ── Thin QR + Cyclic Jacobi SVD (Never Materializes C × C Dense Matrix) ───────

function jacobiSymmetricEigen(G: Float64Array, m: number, sweeps = 30): {
  eigenvalues: Float64Array;
  eigenvectors: Float64Array;
} {
  const A = Float64Array.from(G);
  const V = new Float64Array(m * m);
  for (let i = 0; i < m; i++) V[i * m + i] = 1;

  for (let sweep = 0; sweep < sweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < m; p++) {
      for (let q = p + 1; q < m; q++) off += A[p * m + q]! * A[p * m + q]!;
    }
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
  const eigenvalues = new Float64Array(m);
  const eigenvectors = new Float64Array(m * m);
  for (let col = 0; col < m; col++) {
    const srcCol = order[col]!;
    eigenvalues[col] = Math.max(0, A[srcCol * m + srcCol]!);
    for (let row = 0; row < m; row++) eigenvectors[row * m + col] = V[row * m + srcCol]!;
  }
  return { eigenvalues, eigenvectors };
}

function thinQrTall(A: Float32Array, rows: number, cols: number): { Q: Float64Array; R: Float64Array } {
  const Q = new Float64Array(rows * cols);
  for (let i = 0; i < rows * cols; i++) Q[i] = A[i] ?? 0;
  const R = new Float64Array(cols * cols);

  for (let j = 0; j < cols; j++) {
    for (let i = 0; i < j; i++) {
      let dot = 0;
      for (let r = 0; r < rows; r++) dot += Q[r * cols + i]! * Q[r * cols + j]!;
      R[i * cols + j] = dot;
      for (let r = 0; r < rows; r++) Q[r * cols + j] = Q[r * cols + j]! - dot * Q[r * cols + i]!;
    }
    let normSq = 0;
    for (let r = 0; r < rows; r++) {
      const v = Q[r * cols + j]!;
      normSq += v * v;
    }
    const norm = Math.sqrt(normSq);
    R[j * cols + j] = norm;
    if (norm > 1e-14) {
      const inv = 1 / norm;
      for (let r = 0; r < rows; r++) Q[r * cols + j] = Q[r * cols + j]! * inv;
    } else {
      for (let r = 0; r < rows; r++) Q[r * cols + j] = 0;
    }
  }
  return { Q, R };
}

function padRankToMultipleOf8(
  down: Float32Array,
  up: Float32Array,
  hiddenDim: number,
  rank: number,
): { aneRank: number; down: Float32Array; up: Float32Array } {
  const aneRank = Math.max(8, Math.ceil(rank / 8) * 8);
  if (aneRank === rank) return { aneRank, down, up };
  const padDown = new Float32Array(aneRank * hiddenDim);
  padDown.set(down, 0);
  const padUp = new Float32Array(hiddenDim * aneRank);
  for (let h = 0; h < hiddenDim; h++) {
    const dst = h * aneRank;
    const src = h * rank;
    for (let r = 0; r < rank; r++) padUp[dst + r] = up[src + r]!;
  }
  return { aneRank, down: padDown, up: padUp };
}

function compressFactoredLoraSvd(
  fusedDown: Float32Array,
  fusedUp: Float32Array,
  hiddenDim: number,
  sourceRank: number,
  targetRank: number,
): {
  down: Float32Array;
  up: Float32Array;
  retainedSpectralEnergy: number;
  singularValues: number[];
} {
  const C = hiddenDim;
  const M = sourceRank;

  const DT = new Float32Array(C * M);
  for (let m = 0; m < M; m++) {
    for (let c = 0; c < C; c++) DT[c * M + m] = fusedDown[m * C + c]!;
  }

  const { Q: Qu, R: Ru } = thinQrTall(fusedUp, C, M);
  const { Q: Qd, R: Rd } = thinQrTall(DT, C, M);

  const K = new Float64Array(M * M);
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < M; j++) {
      let sum = 0;
      for (let k = 0; k < M; k++) sum += Ru[i * M + k]! * Rd[j * M + k]!;
      K[i * M + j] = sum;
    }
  }

  const KtK = new Float64Array(M * M);
  for (let i = 0; i < M; i++) {
    for (let j = i; j < M; j++) {
      let sum = 0;
      for (let r = 0; r < M; r++) sum += K[r * M + i]! * K[r * M + j]!;
      KtK[i * M + j] = sum;
      KtK[j * M + i] = sum;
    }
  }

  const { eigenvalues, eigenvectors: Vk } = jacobiSymmetricEigen(KtK, M);
  const sigmas = new Float64Array(M);
  let totalEnergy = 0;
  let retainedEnergy = 0;
  for (let s = 0; s < M; s++) {
    const e = eigenvalues[s]!;
    sigmas[s] = Math.sqrt(Math.max(0, e));
    totalEnergy += e;
    if (s < targetRank) retainedEnergy += e;
  }

  const Uk = new Float64Array(M * targetRank);
  for (let s = 0; s < targetRank; s++) {
    const sigma = sigmas[s]!;
    if (sigma > 1e-13) {
      const inv = 1 / sigma;
      for (let i = 0; i < M; i++) {
        let sum = 0;
        for (let j = 0; j < M; j++) sum += K[i * M + j]! * Vk[j * M + s]!;
        Uk[i * targetRank + s] = sum * inv;
      }
    }
  }

  const outUp = new Float32Array(C * targetRank);
  const outDown = new Float32Array(targetRank * C);
  for (let s = 0; s < targetRank; s++) {
    const halfSigma = Math.sqrt(sigmas[s]!);
    for (let c = 0; c < C; c++) {
      let upSum = 0;
      let downSum = 0;
      for (let m = 0; m < M; m++) {
        upSum += Qu[c * M + m]! * Uk[m * targetRank + s]!;
        downSum += Qd[c * M + m]! * Vk[m * M + s]!;
      }
      outUp[c * targetRank + s] = upSum * halfSigma;
      outDown[s * C + c] = downSum * halfSigma;
    }
  }

  return {
    down: outDown,
    up: outUp,
    retainedSpectralEnergy: totalEnergy > 0 ? Math.min(1, retainedEnergy / totalEnergy) : 1,
    singularValues: Array.from(sigmas),
  };
}

// ── Public Lowering API ───────────────────────────────────────────────────────

/**
 * Lower a single NavField-MoE Dynamic Mind (`FusedMindOperator`) into an Apple Neural Engine
 * `<ios16>` MIL two-conv program (`down -> up`), either exact (zero-padded to multiple of 8)
 * or Eckart–Young SVD-compressed to `targetRank`.
 */
export function lowerDynamicMindToAce(
  op: NavFieldMindOperatorLike,
  opts: LowerDynamicMindOptions,
): CompiledDynamicMindAce {
  if (op.hiddenDim < 8 || op.hiddenDim % 8 !== 0) {
    throw new Error(`navfield-ace-bridge: hiddenDim (${op.hiddenDim}) must be a multiple of 8, at least 8.`);
  }
  if (op.fusedRank <= 0) {
    throw new Error(`navfield-ace-bridge: fusedRank (${op.fusedRank}) must be positive.`);
  }
  if (opts.targetRank !== undefined) {
    if (!Number.isInteger(opts.targetRank) || opts.targetRank < 8 || opts.targetRank % 8 !== 0) {
      throw new Error(`navfield-ace-bridge: targetRank (${opts.targetRank}) must be a multiple of 8, at least 8.`);
    }
  }

  const sanitize = (s: string) => s.replace(/[^a-zA-Z0-9_]/g, '_');
  const shouldCompress = opts.targetRank !== undefined && opts.targetRank < op.fusedRank;

  if (shouldCompress) {
    const targetRank = opts.targetRank!;
    const svd = compressFactoredLoraSvd(op.fusedDown, op.fusedUp, op.hiddenDim, op.fusedRank, targetRank);
    const name = opts.name ?? `navmind_${sanitize(op.mindId)}_svd_r${targetRank}`;
    const program = lowerLoraDelta({
      name,
      bucket: opts.bucket,
      inputChannels: op.hiddenDim,
      rank: targetRank,
      down: svd.down,
      up: svd.up,
    });
    return {
      mindId: op.mindId,
      name,
      mode: 'svd-rank-r',
      bucket: opts.bucket,
      hiddenDim: op.hiddenDim,
      sourceRank: op.fusedRank,
      aneRank: targetRank,
      shardCount: op.shardCount,
      fusedDown: svd.down,
      fusedUp: svd.up,
      program,
      retainedSpectralEnergy: svd.retainedSpectralEnergy,
      singularValues: svd.singularValues,
    };
  }

  const padded = padRankToMultipleOf8(op.fusedDown, op.fusedUp, op.hiddenDim, op.fusedRank);
  const name = opts.name ?? `navmind_${sanitize(op.mindId)}_r${padded.aneRank}`;
  const program = lowerLoraDelta({
    name,
    bucket: opts.bucket,
    inputChannels: op.hiddenDim,
    rank: padded.aneRank,
    down: padded.down,
    up: padded.up,
  });
  return {
    mindId: op.mindId,
    name,
    mode: 'exact-block-rank',
    bucket: opts.bucket,
    hiddenDim: op.hiddenDim,
    sourceRank: op.fusedRank,
    aneRank: padded.aneRank,
    shardCount: op.shardCount,
    fusedDown: padded.down,
    fusedUp: padded.up,
    program,
    retainedSpectralEnergy: 1.0,
  };
}

/**
 * Compile an entire NavField-MoE Brainstorm ensemble into an Apple Neural Engine execution plan:
 * - Harmonic consensus -> merges all Minds algebraically into **1** single `<ios16>` MIL dispatch.
 * - Dialectical brainstorm -> lowers each Mind to its own `<ios16>` MIL program so conflicting
 *   hypotheses execute as distinct branches without destructive averaging.
 */
export function compileNavFieldBrainstormToAce(
  operators: readonly NavFieldMindOperatorLike[],
  brainstorm: NavFieldBrainstormLike,
  opts: CompileBrainstormAceOptions,
): NavFieldAceExecutionPlan {
  if (operators.length === 0) {
    throw new Error('navfield-ace-bridge: at least one Dynamic Mind operator is required.');
  }
  const hiddenDim = operators[0]!.hiddenDim;
  const collapseHarmonic = opts.collapseHarmonic !== false;
  const prefix = opts.namePrefix ?? 'navfield';

  const branchById = new Map(brainstorm.branches.map((b) => [b.mindId, b]));
  const weights = operators.map((op) => branchById.get(op.mindId)?.weight ?? 1 / operators.length);
  const holonomies = operators.map((op) => branchById.get(op.mindId)?.holonomyBridges ?? 0);

  if (brainstorm.mode === 'harmonic-consensus' && collapseHarmonic) {
    // Block-concatenate all harmonic Minds with √w_m symmetric scaling into ONE single operator
    let totalRank = 0;
    let totalShards = 0;
    for (const op of operators) {
      totalRank += op.fusedRank;
      totalShards += op.shardCount;
    }
    const mergedDown = new Float32Array(totalRank * hiddenDim);
    const mergedUp = new Float32Array(hiddenDim * totalRank);

    let rCursor = 0;
    for (let m = 0; m < operators.length; m++) {
      const op = operators[m]!;
      const w = weights[m]!;
      const sqrtW = Math.sqrt(Math.max(0, w));
      for (let r = 0; r < op.fusedRank; r++) {
        const dst = (rCursor + r) * hiddenDim;
        const src = r * hiddenDim;
        for (let c = 0; c < hiddenDim; c++) mergedDown[dst + c] = op.fusedDown[src + c]! * sqrtW;
      }
      for (let h = 0; h < hiddenDim; h++) {
        const dst = h * totalRank + rCursor;
        const src = h * op.fusedRank;
        for (let r = 0; r < op.fusedRank; r++) mergedUp[dst + r] = op.fusedUp[src + r]! * sqrtW;
      }
      rCursor += op.fusedRank;
    }

    const consensusCompiled = lowerDynamicMindToAce(
      {
        mindId: operators.map((o) => o.mindId).join('+'),
        hiddenDim,
        fusedRank: totalRank,
        shardCount: totalShards,
        fusedDown: mergedDown,
        fusedUp: mergedUp,
      },
      {
        bucket: opts.bucket,
        name: `${prefix}_consensus`,
        ...(opts.targetRank !== undefined ? { targetRank: opts.targetRank } : {}),
      },
    );

    return {
      mode: 'single-dispatch-consensus',
      bucket: opts.bucket,
      hiddenDim,
      dispatchCount: 1,
      maxTension: brainstorm.maxTension,
      hasUnresolvedHolonomy: brainstorm.hasUnresolvedHolonomy,
      consensusProgram: consensusCompiled,
      mindPrograms: [
        {
          weight: 1.0,
          holonomyBridges: 0,
          compiled: consensusCompiled,
        },
      ],
    };
  }

  // Dialectical brainstorm: preserve every Mind as its own independent ANE MIL program
  const mindPrograms = operators.map((op, i) => ({
    weight: weights[i]!,
    holonomyBridges: holonomies[i]!,
    compiled: lowerDynamicMindToAce(op, {
      bucket: opts.bucket,
      name: `${prefix}_branch_${i}`,
      ...(opts.targetRank !== undefined ? { targetRank: opts.targetRank } : {}),
    }),
  }));

  return {
    mode: 'multi-branch-dialectical',
    bucket: opts.bucket,
    hiddenDim,
    dispatchCount: mindPrograms.length,
    maxTension: brainstorm.maxTension,
    hasUnresolvedHolonomy: brainstorm.hasUnresolvedHolonomy,
    mindPrograms,
  };
}

/**
 * Evaluate a compiled Dynamic Mind ANE program on CPU in `[hiddenDim][bucket]` channel-major
 * layout (matching `runFusedMultiExpertLoraCpu` in `ace-moe-fusion.ts`).
 */
export function runCompiledMindAceCpu(
  compiled: CompiledDynamicMindAce,
  hidden: ArrayLike<number>,
): Float32Array {
  const { hiddenDim, aneRank, bucket, fusedDown, fusedUp } = compiled;
  if (hidden.length !== hiddenDim * bucket) {
    throw new Error(`navfield-ace-bridge: hidden has ${hidden.length} values; expected ${hiddenDim * bucket}.`);
  }
  const mid = new Float64Array(aneRank * bucket);
  for (let r = 0; r < aneRank; r++) {
    for (let s = 0; s < bucket; s++) {
      let sum = 0;
      for (let c = 0; c < hiddenDim; c++) sum += fusedDown[r * hiddenDim + c]! * (hidden[c * bucket + s] ?? 0);
      mid[r * bucket + s] = sum;
    }
  }
  const out = new Float32Array(hiddenDim * bucket);
  for (let c = 0; c < hiddenDim; c++) {
    for (let s = 0; s < bucket; s++) {
      let sum = 0;
      for (let r = 0; r < aneRank; r++) sum += fusedUp[c * aneRank + r]! * mid[r * bucket + s]!;
      out[c * bucket + s] = sum;
    }
  }
  return out;
}
