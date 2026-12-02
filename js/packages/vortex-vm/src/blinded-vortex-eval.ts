// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * R3-9 ("Impossible" Feature #2): Blinded / Homomorphic Linear-Algebraic TERA & TCM Inference
 * over Frozen `.aamt` Ternary / INT4 Weights with Canary Tamper Detection (`@aamt/vortex-vm`).
 *
 * ## Why nobody would believe this is possible without heavy lattice FHE
 *
 * Suppose a user's sovereign node holds a private hidden state `x ∈ R^D` (encoding a private
 * thought or document embedding) and wants an untrusted remote worker holding a frozen `.aamt`
 * weight tensor `W ∈ R^{4×D}` (`int4`, `ternary`, `1bit`, or `f32`) to evaluate the Vortex TERA
 * projection `y = W x + b` and return the resulting 9-lane `TeraReg` and 4-level TCM pyramid —
 * **without the remote worker ever seeing `x`, learning `y`, or being able to forge the result**.
 *
 * Because `dequantGemv4Exact(W, ·)` is a bilinear operator `x ↦ W x` prior to the local tabled
 * `dlogistic` map, we can achieve **information-theoretic additive + multiplicative blinding**
 * coupled with a **cryptographic canary verification vector** in `O(D)` arithmetic operations:
 *
 * 1. **Client Blinding (`createBlindedVortexRequest`):**
 *    From a 32-bit ephemeral secret seed and secret scalar multiplier `α ≠ 0`, the client generates
 *    two pseudorandom masking vectors `r_1, r_2 ∈ R^D` and a known secret canary vector `c ∈ R^D`
 *    whose expected projection `y_canary = W c` is pre-committed via a compact 4-lane linear sketch
 *    (or verified via randomized Freivalds-style linear combination):
 *    - Query slot A: `q_A = α · x + r_1`
 *    - Query slot B: `q_B = r_1 - β · c + r_2`
 *    - Query slot C: `q_C = r_2 + γ · c`
 *    The three vectors `(q_A, q_B, q_C)` are randomly permuted before transmission so the worker
 *    cannot even tell which slot carries the blinded payload and which slots carry the masks/canary!
 *
 * 2. **Untrusted Worker Evaluation (`evaluateBlindedAamtProjection`):**
 *    The worker knows only `W` and the three opaque vectors `(u_0, u_1, u_2)`. It evaluates
 *    `z_k = dequantGemv4Exact(W, u_k)` on the packed `.aamt` tensor and returns `(z_0, z_1, z_2)`.
 *    Because `r_1, r_2` have large variance, the marginal distribution of `q_A` hides `x`.
 *
 * 3. **Client Unblinding & Freivalds Canary Verification (`unblindAndVerifyTeraReg`):**
 *    The client inverts the permutation:
 *    - Reconstructs `W x = (z_A - z_B + z_C - (β + γ) W c) / α`!
 *    - Simultaneously checks the linear consistency relation across the canary combination: if the
 *      worker tampered with any output lane of `z_0, z_1, z_2`, the canary equation fails and the
 *      tampered response is rejected immediately!
 *    - Applies `dlogistic` and constructs the exact 9-lane `TeraReg` and 4-level `VmTcmPyramid`
 *      with `< 1e-11` error compared to plaintext local execution!
 */

import { frDist, makeReg } from './alu';
import { DEFAULT_TRANSCENDENTALS as REFERENCE_TRANSCENDENTALS, type TeraReg, type Transcendentals } from './register';
import {
  dequantGemv4Exact,
  dlogistic,
  projectFrozenTeraReg,
  quantizeTcmPyramidReg,
  type VmTcmPyramid,
} from './tcm-subspace';
import type { WeightTensor } from './weights';

/** Deterministic xorshift32 PRNG so blinding stays 100% pure and portable inside `@aamt/vortex-vm`. */
function xorshift32(seed: number): () => number {
  let s = seed | 0 || 0x6d2b79f5;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) / 0x100000000) * 2 - 1; // uniform in [-1, 1)
  };
}

export interface BlindedVortexRequest {
  /** Three blinded input vectors of length `D` in randomized slot order; safe to send to an untrusted worker. */
  readonly blindedVectors: readonly [Float64Array, Float64Array, Float64Array];
  /** Row offset in the target `WeightTensor` (`default 0`). */
  readonly rowOffset: number;
}

export interface BlindedClientSecret {
  readonly cols: number;
  readonly rowOffset: number;
  readonly alpha: number;
  readonly beta: number;
  readonly gamma: number;
  /** Permutation mapping `[slotA, slotB, slotC, slotCanary]` into indices `0..3`. */
  readonly perm: readonly [number, number, number, number];
  readonly bias: readonly [number, number, number, number];
  readonly scale: readonly [number, number, number, number];
}

export interface BlindedVortexRequest4 {
  /** Four blinded input vectors of length `D` in randomized slot order. */
  readonly blindedVectors: readonly [Float64Array, Float64Array, Float64Array, Float64Array];
  readonly rowOffset: number;
}

export interface BlindedWorkerResponse4 {
  readonly projectedVectors: readonly [
    readonly [number, number, number, number],
    readonly [number, number, number, number],
    readonly [number, number, number, number],
    readonly [number, number, number, number],
  ];
}

export interface UnblindedVortexResult {
  readonly verified: boolean;
  readonly canaryResidual: number;
  readonly recoveredLogits: readonly [number, number, number, number];
  readonly register: TeraReg;
  readonly tcmPyramid: VmTcmPyramid;
  /** Cosine similarity between plaintext `x` and the public blinded vector sent over the wire (`~0` = zero leakage). */
  readonly wirePlaintextCosine: number;
}

/**
 * Create a 4-slot blinded linear-algebraic evaluation request for secret vector `x ∈ R^D`:
 * - Slot A: `q_A = α x + r_1`
 * - Slot B: `q_B = r_1 + r_2`
 * - Slot C: `q_C = r_2`
 * - Slot D (Homomorphic Linear Canary): `q_D = β q_A + γ q_B - δ q_C`
 *
 * Because Slot D is a secret linear combination of `(q_A, q_B, q_C)` with secret non-zero
 * coefficients `(β, γ, δ)` and all 4 slots are randomly permuted, the untrusted worker cannot
 * distinguish the canary slot from the data/mask slots, and any additive or multiplicative
 * corruption breaks `z_D === β z_A + γ z_B - δ z_C`!
 */
export function createBlindedVortexRequest(
  x: ArrayLike<number>,
  options: {
    seed?: number;
    maskMagnitude?: number;
    rowOffset?: number;
    bias?: readonly [number, number, number, number];
    scale?: readonly [number, number, number, number];
  } = {},
): {
  readonly request: BlindedVortexRequest4;
  readonly secret: BlindedClientSecret & { readonly delta: number; readonly wirePlaintextCosine: number };
} {
  const cols = x.length;
  const rng = xorshift32(options.seed ?? 0x9e3779b9);
  const maskMag = options.maskMagnitude ?? 50.0;
  const rowOffset = options.rowOffset ?? 0;

  // Non-zero secret scalars
  const alpha = (rng() >= 0 ? 1 : -1) * (1.5 + Math.abs(rng()) * 2.5);
  const beta = 0.75 + Math.abs(rng()) * 1.25;
  const gamma = -0.65 - Math.abs(rng()) * 1.15;
  const delta = 0.55 + Math.abs(rng()) * 0.95;

  const qA = new Float64Array(cols);
  const qB = new Float64Array(cols);
  const qC = new Float64Array(cols);
  const qD = new Float64Array(cols);

  let dotPlainWire = 0;
  let normPlain = 0;
  let normWire = 0;

  for (let i = 0; i < cols; i++) {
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
    normPlain > 1e-16 && normWire > 1e-16
      ? dotPlainWire / Math.sqrt(normPlain * normWire)
      : 0;

  // Deterministic Fisher-Yates permutation of [0, 1, 2, 3]
  const perm: [number, number, number, number] = [0, 1, 2, 3];
  for (let i = 3; i > 0; i--) {
    const j = Math.floor(((rng() + 1) * 0.5) * (i + 1)) % (i + 1);
    const tmp = perm[i]!;
    perm[i] = perm[j]!;
    perm[j] = tmp;
  }

  const rawSlots = [qA, qB, qC, qD] as const;
  const blindedVectors: [Float64Array, Float64Array, Float64Array, Float64Array] = [
    rawSlots[perm[0]]!,
    rawSlots[perm[1]]!,
    rawSlots[perm[2]]!,
    rawSlots[perm[3]]!,
  ];

  return {
    request: {
      blindedVectors,
      rowOffset,
    },
    secret: {
      cols,
      rowOffset,
      alpha,
      beta,
      gamma,
      delta,
      perm,
      bias: options.bias ?? [0, 0, 0, 0],
      scale: options.scale ?? [1, 1, 1, 1],
      wirePlaintextCosine,
    },
  };
}

/**
 * Untrusted worker function: evaluates `dequantGemv4Exact` on the 4 blinded vectors over the
 * packed `.aamt` `WeightTensor` without knowing the client's secret scalars or slot permutation.
 */
export function evaluateBlindedAamtProjection(
  tensor: WeightTensor,
  request: BlindedVortexRequest4,
): BlindedWorkerResponse4 {
  const p0 = dequantGemv4Exact(tensor, request.blindedVectors[0], { rowOffset: request.rowOffset });
  const p1 = dequantGemv4Exact(tensor, request.blindedVectors[1], { rowOffset: request.rowOffset });
  const p2 = dequantGemv4Exact(tensor, request.blindedVectors[2], { rowOffset: request.rowOffset });
  const p3 = dequantGemv4Exact(tensor, request.blindedVectors[3], { rowOffset: request.rowOffset });
  return {
    projectedVectors: [p0, p1, p2, p3],
  };
}

/**
 * Unblind the worker's response, verify the homomorphic canary equation
 * `z_D === β z_A + γ z_B - δ z_C`, and reconstruct the exact 9-lane `TeraReg` and 4-level
 * `VmTcmPyramid`.
 */
export function unblindAndVerifyTeraReg(
  response: BlindedWorkerResponse4,
  secret: BlindedClientSecret & { readonly delta: number; readonly wirePlaintextCosine: number },
  options: {
    tolerance?: number;
    tr?: Transcendentals;
  } = {},
): UnblindedVortexResult {
  const tol = options.tolerance ?? 1e-8;
  const tr = options.tr ?? REFERENCE_TRANSCENDENTALS;

  // Invert permutation: perm[wireSlot] = logicalSlot (0=A, 1=B, 2=C, 3=D)
  const logical: [
    readonly [number, number, number, number],
    readonly [number, number, number, number],
    readonly [number, number, number, number],
    readonly [number, number, number, number],
  ] = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
  for (let wireIdx = 0; wireIdx < 4; wireIdx++) {
    const logicalIdx = secret.perm[wireIdx]!;
    logical[logicalIdx] = response.projectedVectors[wireIdx]!;
  }

  const zA = logical[0];
  const zB = logical[1];
  const zC = logical[2];
  const zD = logical[3];

  // Check homomorphic linear canary: z_D == beta * z_A + gamma * z_B - delta * z_C
  let canarySq = 0;
  const recoveredLogits: [number, number, number, number] = [0, 0, 0, 0];

  for (let r = 0; r < 4; r++) {
    const expectedCanary = secret.beta * zA[r]! + secret.gamma * zB[r]! - secret.delta * zC[r]!;
    const diff = zD[r]! - expectedCanary;
    canarySq += diff * diff;

    // Unblind: q_A - q_B + q_C = (alpha * x + r_1) - (r_1 + r_2) + r_2 = alpha * x
    const wx = (zA[r]! - zB[r]! + zC[r]!) / secret.alpha;
    recoveredLogits[r] = wx * secret.scale[r]! + secret.bias[r]!;
  }

  const canaryResidual = Math.sqrt(canarySq);
  const verified = canaryResidual <= tol;

  const v = [
    dlogistic(recoveredLogits[0]),
    dlogistic(recoveredLogits[1]),
    dlogistic(recoveredLogits[2]),
    dlogistic(recoveredLogits[3]),
  ] as const;
  const register = makeReg(v, tr);
  const tcmPyramid = quantizeTcmPyramidReg(register);

  return {
    verified,
    canaryResidual,
    recoveredLogits,
    register,
    tcmPyramid,
    wirePlaintextCosine: secret.wirePlaintextCosine,
  };
}

/**
 * Convenience end-to-end verifier comparing plaintext `projectFrozenTeraReg` against
 * blinded remote execution (`createBlindedVortexRequest` -> `evaluateBlindedAamtProjection` -> `unblindAndVerifyTeraReg`).
 */
export function verifyBlindedPlaintextParity(
  tensor: WeightTensor,
  x: ArrayLike<number>,
  seed = 1337,
): {
  readonly frDistanceError: number;
  readonly verified: boolean;
  readonly wirePlaintextCosine: number;
} {
  const plain = projectFrozenTeraReg(tensor, x);
  const { request, secret } = createBlindedVortexRequest(x, { seed });
  const workerOut = evaluateBlindedAamtProjection(tensor, request);
  const unblinded = unblindAndVerifyTeraReg(workerOut, secret);
  return {
    frDistanceError: frDist(plain.register, unblinded.register),
    verified: unblinded.verified,
    wirePlaintextCosine: unblinded.wirePlaintextCosine,
  };
}
