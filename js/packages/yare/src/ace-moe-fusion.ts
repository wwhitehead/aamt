// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Dynamic Multi-Expert LoRA Composition & Factored ANE MIL Kernel Fusion (`@aamt/yare`).
 *
 * ## The Missing Gap in `ace-primitives.ts` & `ace-lora.ts`
 *
 * In `ace-primitives.ts` (`lowerLoraDelta`), the module explicitly notes:
 * > "One LoRA adapter's delta as a two-conv MIL: `B(Ax)`. A 9-expert bank is the caller's loop over
 * > nine of these programs (or a combined weight if the caller trained one); this function does not
 * > silently sum experts."
 *
 * When the Vortex Router (`vortex-router.ts` or `riemannian-vortex-router.ts`) routes a token batch
 * across top-$K$ experts with routing weights $g_1, \dots, g_K$, evaluating $K$ separate two-conv
 * ANE programs incurs $K \times$ IOSurface DMA round-trips and kernel launches. Conversely, summing
 * the full $C \times C$ outer products $\Delta W = \sum_{k=1}^K g_k s_k U_k D_k$ inflates a compact
 * low-rank adapter into a huge $C \times C$ dense matrix (`4096 × 4096`).
 *
 * ## Two Mathematically Rigorous Single-Dispatch ANE Fusions
 *
 * 1. **Exact Block-Rank-$Kr$ Factored Fusion (`fuseMultiExpertLoraExact`):**
 *    By algebraic block-matrix factorization:
 *    $$\sum_{k=1}^K g_k s_k U_k D_k x = \underbrace{\begin{bmatrix} \sqrt{g_1 s_1} U_1 & \cdots & \sqrt{g_K s_K} U_K \end{bmatrix}}_{U_{\text{cat}} \in \mathbb{R}^{C \times (Kr)}} \underbrace{\begin{bmatrix} \sqrt{g_1 s_1} D_1 \\ \vdots \\ \sqrt{g_K s_K} D_K \end{bmatrix}}_{D_{\text{stack}} \in \mathbb{R}^{(Kr) \times C}} x$$
 *    Splitting $\sqrt{g_k s_k}$ symmetrically across $U_k$ and $D_k$ balances dynamic range in
 *    IEEE-754 `fp16`! The resulting intermediate dimension $Kr$ is automatically a multiple of 8
 *    whenever each $r_k$ is a multiple of 8, lowering directly to **one** two-conv `<ios16>` ANE
 *    MIL program with **zero** approximation error relative to the sum of $K$ separate dispatches.
 *
 * 2. **Eckart–Young Optimal Rank-$r$ SVD Compression (`compressMultiExpertLoraSvd`):**
 *    When latency/memory budgets require keeping the intermediate ANE channel width fixed at $r$
 *    regardless of $K$, we form the $Kr \times Kr$ Gram/QR core of the factored pair
 *    $(U_{\text{cat}}, D_{\text{stack}})$ and compute its truncated Singular Value Decomposition via
 *    two-sided Jacobi orthogonalization in $O(C (Kr)^2 + (Kr)^3)$ time — never materializing the
 *    $C \times C$ dense matrix! By the Eckart–Young–Mirsky theorem, this produces the Frobenius-optimal
 *    rank-$r$ pair $(\tilde{U}_r, \tilde{D}_r)$ and reports the exact retained spectral energy
 *    $\sum_{i=1}^r \sigma_i^2 / \sum_{j=1}^{Kr} \sigma_j^2$.
 */

import { type AceBucket, type AceDenseProgram } from './ace';
import {
  assertAceModelCompatibility,
  type AceCheckpointIdentity,
} from './ace-model';
import { lowerLoraDelta } from './ace-primitives';
import { loraBankLayer, loraDeltaCpu, type LoraBankArtifact } from './ace-lora';

export interface RoutedLoraExpert {
  readonly expertId: string;
  readonly artifact: LoraBankArtifact;
  /** Router gate weight $g_k \ge 0$ assigned by the Vortex Router. */
  readonly gateWeight: number;
}

export interface FusedMultiExpertLoraProgram {
  readonly name: string;
  readonly mode: 'exact-block-rank' | 'svd-rank-r';
  readonly bucket: AceBucket;
  readonly layer: number;
  readonly hiddenDim: number;
  readonly fusedRank: number;
  readonly expertIds: readonly string[];
  readonly effectiveScales: readonly number[];
  /** Row-major `[fusedRank][hiddenDim]`. */
  readonly fusedDown: Float32Array;
  /** Row-major `[hiddenDim][fusedRank]`. */
  readonly fusedUp: Float32Array;
  /** Single two-conv `<ios16>` ANE MIL program (`down -> up`) with baked routing + adapter scales. */
  readonly program: AceDenseProgram;
  /** Spectral energy fraction $\in [0, 1]$ retained (`1.0` for `exact-block-rank`). */
  readonly retainedSpectralEnergy: number;
  /** Singular values of the combined multi-expert operator (when computed via SVD). */
  readonly singularValues?: readonly number[];
}

function validateExpertGroup(
  experts: readonly RoutedLoraExpert[],
  layer: number,
  checkpoint?: AceCheckpointIdentity,
): { hiddenDim: number; active: RoutedLoraExpert[] } {
  if (experts.length === 0) {
    throw new Error('ace-moe-fusion: at least one RoutedLoraExpert is required.');
  }
  const active = experts.filter((e) => e.gateWeight > 0);
  if (active.length === 0) {
    throw new Error('ace-moe-fusion: at least one expert must have a positive gateWeight.');
  }
  const first = active[0]!;
  const hiddenDim = first.artifact.hiddenDim;
  const baseBinding = first.artifact.modelBinding;

  for (const exp of active) {
    if (!Number.isFinite(exp.gateWeight) || exp.gateWeight < 0) {
      throw new Error(`ace-moe-fusion: gateWeight for ${exp.expertId} must be finite and non-negative.`);
    }
    if (exp.artifact.hiddenDim !== hiddenDim) {
      throw new Error(
        `ace-moe-fusion: expert ${exp.expertId} has hiddenDim ${exp.artifact.hiddenDim}, expected ${hiddenDim}.`,
      );
    }
    if (checkpoint) {
      assertAceModelCompatibility(exp.artifact.modelBinding, checkpoint);
    } else {
      assertAceModelCompatibility(exp.artifact.modelBinding, {
        model: baseBinding.model,
        architecture: baseBinding.architecture,
        hiddenDim: baseBinding.hiddenDim,
        ...(baseBinding.vocabSize !== undefined ? { vocabSize: baseBinding.vocabSize } : {}),
        tensorManifestSha256: baseBinding.tensorManifestSha256,
        ...(baseBinding.tensorDataSha256 !== undefined
          ? { tensorDataSha256: baseBinding.tensorDataSha256 }
          : {}),
      });
    }
    // Ensure requested layer exists in every expert artifact
    loraBankLayer(exp.artifact, layer);
  }
  return { hiddenDim, active };
}

/**
 * Exact Block-Rank-$Kr$ Factored Multi-Expert LoRA Fusion:
 * stacks $\sqrt{g_k s_k} D_k$ vertically and concatenates $\sqrt{g_k s_k} U_k$ horizontally
 * into a single two-conv `<ios16>` ANE MIL program.
 */
export function fuseMultiExpertLoraExact(
  experts: readonly RoutedLoraExpert[],
  layer: number,
  options: { name?: string; bucket: AceBucket; checkpoint?: AceCheckpointIdentity },
): FusedMultiExpertLoraProgram {
  const { hiddenDim, active } = validateExpertGroup(experts, layer, options.checkpoint);
  const fusedRank = active.reduce((sum, e) => sum + e.artifact.rank, 0);

  const fusedDown = new Float32Array(fusedRank * hiddenDim);
  const fusedUp = new Float32Array(hiddenDim * fusedRank);
  const expertIds: string[] = [];
  const effectiveScales: number[] = [];

  let rankOffset = 0;
  for (const exp of active) {
    const r = exp.artifact.rank;
    const found = loraBankLayer(exp.artifact, layer);
    const effScale = exp.gateWeight * exp.artifact.scale;
    const halfScale = Math.sqrt(effScale);
    expertIds.push(exp.expertId);
    effectiveScales.push(effScale);

    // Copy scaled down rows into [rankOffset .. rankOffset + r][hiddenDim]
    for (let row = 0; row < r; row++) {
      const dstRow = rankOffset + row;
      for (let col = 0; col < hiddenDim; col++) {
        fusedDown[dstRow * hiddenDim + col] = (found.down[row * hiddenDim + col] ?? 0) * halfScale;
      }
    }

    // Copy scaled up cols into [hiddenDim][rankOffset .. rankOffset + r]
    for (let row = 0; row < hiddenDim; row++) {
      for (let col = 0; col < r; col++) {
        fusedUp[row * fusedRank + (rankOffset + col)] = (found.up[row * r + col] ?? 0) * halfScale;
      }
    }

    rankOffset += r;
  }

  const name = options.name ?? `moe_lora_exact_l${layer}_k${active.length}`;
  const program = lowerLoraDelta({
    name,
    bucket: options.bucket,
    inputChannels: hiddenDim,
    rank: fusedRank,
    down: fusedDown,
    up: fusedUp,
  });

  return {
    name,
    mode: 'exact-block-rank',
    bucket: options.bucket,
    layer,
    hiddenDim,
    fusedRank,
    expertIds,
    effectiveScales,
    fusedDown,
    fusedUp,
    program,
    retainedSpectralEnergy: 1.0,
  };
}

/**
 * Symmetric Eigenvalue Decomposition of an $m \times m$ PSD matrix $G$ via cyclic Jacobi rotations.
 * Returns eigenvalues $\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{m-1} \ge 0$ and corresponding
 * orthonormal eigenvectors as columns of $V$ (row-major $m \times m$).
 */
function jacobiSymmetricEigen(G: Float64Array, m: number, sweeps = 30): {
  eigenvalues: Float64Array;
  eigenvectors: Float64Array;
} {
  const A = Float64Array.from(G);
  const V = new Float64Array(m * m);
  for (let i = 0; i < m; i++) V[i * m + i] = 1;

  for (let sweep = 0; sweep < sweeps; sweep++) {
    let offDiagNorm = 0;
    for (let p = 0; p < m; p++) {
      for (let q = p + 1; q < m; q++) {
        offDiagNorm += A[p * m + q]! * A[p * m + q]!;
      }
    }
    if (offDiagNorm < 1e-26) break;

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

  const order = Array.from({ length: m }, (_, i) => i).sort(
    (a, b) => A[b * m + b]! - A[a * m + a]!,
  );
  const eigenvalues = new Float64Array(m);
  const eigenvectors = new Float64Array(m * m);
  for (let col = 0; col < m; col++) {
    const srcCol = order[col]!;
    eigenvalues[col] = Math.max(0, A[srcCol * m + srcCol]!);
    for (let row = 0; row < m; row++) {
      eigenvectors[row * m + col] = V[row * m + srcCol]!;
    }
  }
  return { eigenvalues, eigenvectors };
}

/**
 * Modified Gram–Schmidt QR factorization of a tall matrix $A \in \mathbb{R}^{C \times M}$ ($M = Kr$).
 * Returns $Q \in \mathbb{R}^{C \times M}$ (row-major) with orthonormal columns and upper-triangular
 * $R \in \mathbb{R}^{M \times M}$.
 */
function thinQrTall(A: Float32Array, rows: number, cols: number): {
  Q: Float64Array;
  R: Float64Array;
} {
  const Q = new Float64Array(rows * cols);
  for (let i = 0; i < rows * cols; i++) Q[i] = A[i] ?? 0;
  const R = new Float64Array(cols * cols);

  for (let j = 0; j < cols; j++) {
    for (let i = 0; i < j; i++) {
      let dot = 0;
      for (let r = 0; r < rows; r++) {
        dot += Q[r * cols + i]! * Q[r * cols + j]!;
      }
      R[i * cols + j] = dot;
      for (let r = 0; r < rows; r++) {
        Q[r * cols + j]! -= dot * Q[r * cols + i]!;
      }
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
      for (let r = 0; r < rows; r++) {
        Q[r * cols + j]! *= inv;
      }
    } else {
      for (let r = 0; r < rows; r++) {
        Q[r * cols + j] = 0;
      }
    }
  }
  return { Q, R };
}

/**
 * Eckart–Young Optimal Rank-$r$ SVD Compression of a Multi-Expert LoRA Blend:
 * compresses $U_{\text{cat}} D_{\text{stack}} \in \mathbb{R}^{C \times C}$ into a fixed-rank
 * $r$ (`targetRank`, multiple of 8) ANE `<ios16>` MIL program via thin QR + core SVD without
 * ever materializing the $C \times C$ dense matrix.
 */
export function compressMultiExpertLoraSvd(
  experts: readonly RoutedLoraExpert[],
  layer: number,
  options: {
    name?: string;
    bucket: AceBucket;
    targetRank?: number;
    checkpoint?: AceCheckpointIdentity;
  },
): FusedMultiExpertLoraProgram {
  const exact = fuseMultiExpertLoraExact(experts, layer, options);
  const C = exact.hiddenDim;
  const M = exact.fusedRank;
  const targetRank = options.targetRank ?? experts[0]!.artifact.rank;

  if (!Number.isInteger(targetRank) || targetRank < 8 || targetRank % 8 !== 0) {
    throw new Error('ace-moe-fusion: targetRank must be a multiple of 8, at least 8.');
  }
  if (targetRank > M) {
    throw new Error(`ace-moe-fusion: targetRank (${targetRank}) cannot exceed exact fusedRank (${M}).`);
  }

  // U_cat is [C][M]. Transpose D_stack ([M][C]) to D_T ([C][M])
  const DT = new Float32Array(C * M);
  for (let m = 0; m < M; m++) {
    for (let c = 0; c < C; c++) {
      DT[c * M + m] = exact.fusedDown[m * C + c]!;
    }
  }

  // Thin QR on U_cat = Q_u R_u and D_T = Q_d R_d
  const { Q: Qu, R: Ru } = thinQrTall(exact.fusedUp, C, M);
  const { Q: Qd, R: Rd } = thinQrTall(DT, C, M);

  // Core matrix K = R_u * R_d^T of shape [M][M]
  const K = new Float64Array(M * M);
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < M; j++) {
      let sum = 0;
      for (let k = 0; k < M; k++) {
        sum += Ru[i * M + k]! * Rd[j * M + k]!;
      }
      K[i * M + j] = sum;
    }
  }

  // Compute SVD of K = U_k * Sigma * V_k^T via Jacobi on K^T K
  const KtK = new Float64Array(M * M);
  for (let i = 0; i < M; i++) {
    for (let j = i; j < M; j++) {
      let sum = 0;
      for (let r = 0; r < M; r++) {
        sum += K[r * M + i]! * K[r * M + j]!;
      }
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

  // Compute left singular vectors U_k[:, s] = (K * V_k[:, s]) / sigma_s
  const Uk = new Float64Array(M * targetRank);
  for (let s = 0; s < targetRank; s++) {
    const sigma = sigmas[s]!;
    if (sigma > 1e-13) {
      const inv = 1 / sigma;
      for (let i = 0; i < M; i++) {
        let sum = 0;
        for (let j = 0; j < M; j++) {
          sum += K[i * M + j]! * Vk[j * M + s]!;
        }
        Uk[i * targetRank + s] = sum * inv;
      }
    }
  }

  // Reconstruct rank-r factors:
  // fusedUp [C][targetRank] = Q_u * U_k[:, 0..targetRank] * diag(sqrt(sigma))
  // fusedDown [targetRank][C] = diag(sqrt(sigma)) * V_k[:, 0..targetRank]^T * Q_d^T
  const fusedUp = new Float32Array(C * targetRank);
  const fusedDown = new Float32Array(targetRank * C);

  for (let s = 0; s < targetRank; s++) {
    const halfSigma = Math.sqrt(sigmas[s]!);
    for (let c = 0; c < C; c++) {
      let upSum = 0;
      let downSum = 0;
      for (let m = 0; m < M; m++) {
        upSum += Qu[c * M + m]! * Uk[m * targetRank + s]!;
        downSum += Qd[c * M + m]! * Vk[m * M + s]!;
      }
      fusedUp[c * targetRank + s] = upSum * halfSigma;
      fusedDown[s * C + c] = downSum * halfSigma;
    }
  }

  const name = options.name ?? `moe_lora_svd_l${layer}_r${targetRank}`;
  const program = lowerLoraDelta({
    name,
    bucket: options.bucket,
    inputChannels: C,
    rank: targetRank,
    down: fusedDown,
    up: fusedUp,
  });

  return {
    name,
    mode: 'svd-rank-r',
    bucket: options.bucket,
    layer,
    hiddenDim: C,
    fusedRank: targetRank,
    expertIds: exact.expertIds,
    effectiveScales: exact.effectiveScales,
    fusedDown,
    fusedUp,
    program,
    retainedSpectralEnergy: totalEnergy > 0 ? Math.min(1, retainedEnergy / totalEnergy) : 1,
    singularValues: Array.from(sigmas),
  };
}

/**
 * Evaluate a `FusedMultiExpertLoraProgram` on the CPU in `[hiddenDim][bucket]` channel-major layout.
 */
export function runFusedMultiExpertLoraCpu(
  fused: FusedMultiExpertLoraProgram,
  hidden: ArrayLike<number>,
): Float32Array {
  const { hiddenDim, fusedRank, bucket, fusedDown, fusedUp } = fused;
  if (hidden.length !== hiddenDim * bucket) {
    throw new Error(
      `ace-moe-fusion: hidden has ${hidden.length} values; expected ${hiddenDim * bucket}.`,
    );
  }
  const mid = new Float64Array(fusedRank * bucket);
  for (let r = 0; r < fusedRank; r++) {
    for (let s = 0; s < bucket; s++) {
      let sum = 0;
      for (let c = 0; c < hiddenDim; c++) {
        sum += fusedDown[r * hiddenDim + c]! * (hidden[c * bucket + s] ?? 0);
      }
      mid[r * bucket + s] = sum;
    }
  }
  const out = new Float32Array(hiddenDim * bucket);
  for (let c = 0; c < hiddenDim; c++) {
    for (let s = 0; s < bucket; s++) {
      let sum = 0;
      for (let r = 0; r < fusedRank; r++) {
        sum += fusedUp[c * fusedRank + r]! * mid[r * bucket + s]!;
      }
      out[c * bucket + s] = sum;
    }
  }
  return out;
}

/**
 * Reference ground-truth sum of $K$ separate `loraDeltaCpu` evaluations weighted by `gateWeight`.
 */
export function runUnfusedMultiExpertLoraReference(
  experts: readonly RoutedLoraExpert[],
  layer: number,
  hidden: ArrayLike<number>,
  bucket: number,
): Float32Array {
  const { hiddenDim, active } = validateExpertGroup(experts, layer);
  const total = new Float32Array(hiddenDim * bucket);
  for (const exp of active) {
    const delta = loraDeltaCpu(exp.artifact, layer, hidden, bucket);
    for (let i = 0; i < total.length; i++) {
      total[i] = total[i]! + exp.gateWeight * delta[i]!;
    }
  }
  return total;
}
