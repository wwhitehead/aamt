// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Dually-Flat Riemannian Inverse Kinematics & Cryptographic Pre-Image Synthesis (`@aamt/yare`).
 *
 * ## Why inverse kinematics on TERA works in closed-form + quadratic Gauss–Newton
 *
 * The TERA manifold $(0, 1)^4$ carries two flat affine connections from information geometry:
 *
 * 1. **The $\theta$-connection ($\theta_d = 2\arcsin\sqrt{v_d} \in (0, \pi)^4$):**
 *    Pulls back the product Fisher–Rao metric $g_{\text{FR}}(v) = \text{diag}(1 / (v_d(1 - v_d)))$
 *    to the standard Euclidean metric $\|\Delta \theta\|_2$. Spheres of constant Fisher–Rao distance
 *    around an anchor $a$ are Euclidean spheres in $\theta$.
 * 2. **The $u$-connection ($u_d = \ln v_d \in (-\infty, 0)^4$):**
 *    Flattens the non-linear conservation hypersurface $\Sigma_\kappa = \{v \in (0,1)^4 : \prod_{d=0}^3 v_d = \kappa\}$
 *    into the 3-dimensional affine hyperplane $\sum_{d=0}^3 u_d = \ln \kappa$.
 *
 * By equipping the zero-sum tangent space $T_u \Sigma_\kappa = \{\delta u \in \mathbb{R}^4 : \sum_d \delta u_d = 0\}$
 * with the orthonormal **Helmert basis** $(e_1, e_2, e_3)$:
 * $$e_1 = \tfrac{1}{\sqrt{2}}(1, -1, 0, 0), \quad e_2 = \tfrac{1}{\sqrt{6}}(1, 1, -2, 0), \quad e_3 = \tfrac{1}{\sqrt{12}}(1, 1, 1, -3)$$
 * any step $\delta u = \sum_{k=1}^3 \alpha_k e_k$ moves strictly along $\Sigma_\kappa$ without ever
 * violating the conservation product $\prod_d v_d = \kappa$.
 *
 * Combining this 3-D Helmert parameterization of $\Sigma_\kappa$ (or 4-D $\theta$-space when $\kappa$
 * is unconstrained) with damped Riemannian Levenberg–Marquardt (Gauss–Newton) allows us to:
 * - Synthesize a `TeraReg` satisfying simultaneous constraints on conservation ($\kappa^\star$),
 *   Fisher–Rao distance from an anchor ($d_{\text{FR}}(s, a) = d^\star$), Resonant Integrity
 *   ($\text{RI}(s) = r^\star$), discrete Meji orthant ($m^\star \in \{0..15\}$), and chirality
 *   ($\chi^\star \in \{-1, +1\}$) to $< 10^{-12}$ residual error (`solveInverseTera`).
 * - Invert a compiled Yare function `fn(s, ...)` to recover the pre-image register $s_0$ that maps
 *   to a target output register $s_{\text{target}}$ (`invertYareStep`), and seal the forward
 *   verification into an Ed25519-signed `@aamt/receipts` witness (`buildInverseWitnessReceipt`).
 */

import {
  Machine,
  REFERENCE_TRANSCENDENTALS,
  chirality,
  featureNames,
  frDist,
  kappaProj,
  makeReg,
  mejiIndex,
  nu,
  oduIndex,
  programCost,
  regFromTheta,
  requiredFeatures,
  resonantIntegrity,
  type Chirality,
  type MejiIndex,
  type OduIndex,
  type Tera,
  type TeraReg,
  type Theta,
  type Transcendentals,
} from '@aamt/vortex-vm';
import {
  contentId,
  generateReceiptKey,
  signReceipt,
  type Receipt,
  type SignedReceipt,
} from '@aamt/receipts';
import type { CompiledFn } from './compile';
import { runOnMachine, type HostValue } from './run';

/** Orthonormal Helmert basis spanning the 3-D zero-sum hyperplane $\sum_{d=0}^3 \delta u_d = 0$. */
const HELMERT_BASIS: readonly [readonly [number, number, number, number], readonly [number, number, number, number], readonly [number, number, number, number]] = [
  [1 / Math.SQRT2, -1 / Math.SQRT2, 0, 0],
  [1 / Math.sqrt(6), 1 / Math.sqrt(6), -2 / Math.sqrt(6), 0],
  [1 / Math.sqrt(12), 1 / Math.sqrt(12), 1 / Math.sqrt(12), -3 / Math.sqrt(12)],
];

export interface InverseTeraConstraints {
  /** Target conservation product $\kappa^\star = \prod_{d=0}^3 v_d \in (0, 1)$. */
  readonly targetKappa?: number;
  /** Anchor register $a$ from which the Fisher–Rao distance is constrained. */
  readonly anchor?: TeraReg;
  /** Target Fisher–Rao distance $d_{\text{FR}}(s, a) = d^\star \in [0, 2\pi]$. Requires `anchor`. */
  readonly targetFrDistance?: number;
  /** Target Resonant Integrity $\text{RI}(s) = \prod_d \max(v_d, 1 - v_d) \in [1/16, 1]$. */
  readonly targetRi?: number;
  /** Target discrete Meji cell $m^\star \in \{0..15\}$. */
  readonly targetMeji?: MejiIndex;
  /** Target discrete Odu cell $o^\star \in \{0..255\}$. */
  readonly targetOdu?: OduIndex;
  /** Target permutation chirality $\chi(s) \in \{-1, 1\}$. */
  readonly targetChirality?: Exclude<Chirality, 0>;
  /** Optional starting guess in probability coordinates. */
  readonly initialGuess?: Tera;
  /** Maximum Gauss–Newton iterations (default `80`). */
  readonly maxIterations?: number;
  /** Convergence tolerance on residual Euclidean norm (default `1e-13`). */
  readonly tolerance?: number;
}

export interface InverseTeraSolution {
  readonly register: TeraReg;
  readonly converged: boolean;
  readonly iterations: number;
  /** Euclidean norm of all active smooth constraint residuals. */
  readonly residualNorm: number;
  /** Individual absolute errors on each requested constraint. */
  readonly errors: {
    readonly kappaError: number;
    readonly frDistanceError: number;
    readonly riError: number;
    readonly mejiMatched: boolean;
    readonly oduMatched: boolean;
    readonly chiralityMatched: boolean;
  };
}

const clampProb = (x: number): number => (x < 1e-7 ? 1e-7 : x > 1 - 1e-7 ? 1 - 1e-7 : x);

/**
 * Construct an interior seed $v_0 \in (0, 1)^4$ inside the requested Meji orthant, Odu cell,
 * chirality chamber, and $\Sigma_\kappa$ manifold so damped Gauss–Newton starts in the right basin.
 */
function buildBasinSeed(constraints: InverseTeraConstraints, tr: Transcendentals): Tera {
  let v: [number, number, number, number] = constraints.initialGuess
    ? [
        clampProb(constraints.initialGuess[0]),
        clampProb(constraints.initialGuess[1]),
        clampProb(constraints.initialGuess[2]),
        clampProb(constraints.initialGuess[3]),
      ]
    : [0.68, 0.58, 0.42, 0.28];

  if (constraints.targetOdu !== undefined) {
    const odu = constraints.targetOdu & 0xff;
    for (let d = 0; d < 4; d++) {
      const q = (odu >> ((3 - d) * 2)) & 0x3;
      // Offset slightly per axis so axes are distinct (non-zero chirality) while staying inside quartile q
      v[d] = (q + 0.35 + d * 0.08) / 4;
    }
  } else if (constraints.targetMeji !== undefined) {
    const meji = constraints.targetMeji & 0xf;
    for (let d = 0; d < 4; d++) {
      const bit = (meji >> (3 - d)) & 1;
      v[d] = bit === 1 ? 0.62 + d * 0.06 : 0.18 + d * 0.06;
    }
  }

  if (constraints.targetChirality !== undefined) {
    const reg = makeReg(v, tr);
    if (chirality(reg) !== constraints.targetChirality) {
      // Swap two axes in the same orthant (or adjacent axes) to flip permutation sign (-1)^inversions
      let swapped = false;
      for (let i = 0; i < 4 && !swapped; i++) {
        for (let j = i + 1; j < 4; j++) {
          const sameHalf = (v[i]! >= 0.5) === (v[j]! >= 0.5);
          if (sameHalf && Math.abs(v[i]! - v[j]!) > 1e-4) {
            const tmp = v[i]!;
            v[i] = v[j]!;
            v[j] = tmp;
            swapped = true;
            break;
          }
        }
      }
      if (!swapped) {
        const tmp = v[0]!;
        v[0] = v[1]!;
        v[1] = tmp;
      }
    }
  }

  if (constraints.targetKappa !== undefined) {
    v = [...kappaProj(v, constraints.targetKappa, tr)] as [number, number, number, number];
    // Ensure strictly interior coordinates so log barriers are smooth
    for (let d = 0; d < 4; d++) v[d] = clampProb(v[d]!);
    v = [...kappaProj(v, constraints.targetKappa, tr)] as [number, number, number, number];
  }

  return v;
}

/**
 * Solve a Small Dense Linear System $(J^T J + \lambda I) \delta = -J^T r$ of dimension $m \in \{3, 4\}$
 * using Gaussian elimination with partial pivoting.
 */
function solveDampedNormalEquations(J: readonly (readonly number[])[], r: readonly number[], dim: number, lambda: number): number[] {
  const A: number[][] = Array.from({ length: dim }, (_, i) =>
    Array.from({ length: dim }, (__, j) => (i === j ? lambda : 0)),
  );
  const b: number[] = new Array<number>(dim).fill(0);

  for (let row = 0; row < r.length; row++) {
    const jRow = J[row]!;
    const rVal = r[row]!;
    for (let i = 0; i < dim; i++) {
      b[i]! -= jRow[i]! * rVal;
      for (let k = 0; k < dim; k++) {
        A[i]![k]! += jRow[i]! * jRow[k]!;
      }
    }
  }

  // Gaussian elimination with partial pivoting
  for (let col = 0; col < dim; col++) {
    let pivot = col;
    let maxVal = Math.abs(A[col]![col]!);
    for (let row = col + 1; row < dim; row++) {
      const val = Math.abs(A[row]![col]!);
      if (val > maxVal) {
        maxVal = val;
        pivot = row;
      }
    }
    if (maxVal < 1e-18) continue;
    if (pivot !== col) {
      const tmpRow = A[col]!;
      A[col] = A[pivot]!;
      A[pivot] = tmpRow;
      const tmpB = b[col]!;
      b[col] = b[pivot]!;
      b[pivot] = tmpB;
    }
    const diag = A[col]![col]!;
    for (let row = col + 1; row < dim; row++) {
      const factor = A[row]![col]! / diag;
      b[row]! -= factor * b[col]!;
      for (let k = col; k < dim; k++) {
        A[row]![k]! -= factor * A[col]![k]!;
      }
    }
  }

  const delta = new Array<number>(dim).fill(0);
  for (let i = dim - 1; i >= 0; i--) {
    let sum = b[i]!;
    for (let j = i + 1; j < dim; j++) {
      sum -= A[i]![j]! * delta[j]!;
    }
    const diag = A[i]![i]!;
    delta[i] = Math.abs(diag) > 1e-18 ? sum / diag : 0;
  }
  return delta;
}

/**
 * Synthesize a `TeraReg` satisfying simultaneous multi-coordinate geometric constraints
 * ($\kappa^\star$, $d_{\text{FR}}(s, a) = d^\star$, $\text{RI}(s) = r^\star$, Meji/Odu orthant, chirality)
 * by damped Riemannian Gauss–Newton over the dually-flat $(u, \theta)$ connections.
 */
export function solveInverseTera(
  constraints: InverseTeraConstraints,
  tr: Transcendentals = REFERENCE_TRANSCENDENTALS,
): InverseTeraSolution {
  if (constraints.targetFrDistance !== undefined && !constraints.anchor) {
    throw new Error('solveInverseTera: targetFrDistance requires an anchor TeraReg.');
  }

  const maxIter = constraints.maxIterations ?? 80;
  const tol = constraints.tolerance ?? 1e-13;
  const vSeed = buildBasinSeed(constraints, tr);

  // State vector u = [ln v0, ln v1, ln v2, ln v3]
  let u: [number, number, number, number] = [
    tr.log(clampProb(vSeed[0])),
    tr.log(clampProb(vSeed[1])),
    tr.log(clampProb(vSeed[2])),
    tr.log(clampProb(vSeed[3])),
  ];

  const evalReg = (uVec: readonly [number, number, number, number]): TeraReg => {
    const rawV: Tera = [
      clampProb(tr.exp(uVec[0])),
      clampProb(tr.exp(uVec[1])),
      clampProb(tr.exp(uVec[2])),
      clampProb(tr.exp(uVec[3])),
    ];
    if (constraints.targetKappa !== undefined) {
      const projV = kappaProj(rawV, constraints.targetKappa, tr);
      const reg = makeReg(projV, tr);
      return { ...reg, kappa: constraints.targetKappa };
    }
    return makeReg(rawV, tr);
  };

  // Evaluate smooth constraint residual vector r(u)
  const evalResiduals = (uVec: readonly [number, number, number, number]): number[] => {
    const reg = evalReg(uVec);
    const res: number[] = [];

    if (constraints.targetKappa !== undefined) {
      res.push(nu(reg.v, constraints.targetKappa, tr));
    }
    if (constraints.targetFrDistance !== undefined && constraints.anchor) {
      res.push(frDist(reg, constraints.anchor) - constraints.targetFrDistance);
    }
    if (constraints.targetRi !== undefined) {
      res.push(resonantIntegrity(reg) - constraints.targetRi);
    }
    if (constraints.targetMeji !== undefined) {
      const m = constraints.targetMeji & 0xf;
      for (let d = 0; d < 4; d++) {
        const bit = (m >> (3 - d)) & 1;
        const vd = reg.v[d] ?? 0;
        // Soft hinge penalty if axis d crosses 0.5 away from its target Meji bit
        if (bit === 1 && vd < 0.502) res.push((0.502 - vd) * 10);
        else if (bit === 0 && vd >= 0.498) res.push((vd - 0.498) * 10);
      }
    }
    if (constraints.targetOdu !== undefined) {
      const odu = constraints.targetOdu & 0xff;
      for (let d = 0; d < 4; d++) {
        const q = (odu >> ((3 - d) * 2)) & 0x3;
        const lo = q * 0.25 + 0.002;
        const hi = (q + 1) * 0.25 - 0.002;
        const vd = reg.v[d] ?? 0;
        if (vd < lo) res.push((lo - vd) * 10);
        else if (vd > hi) res.push((vd - hi) * 10);
      }
    }
    return res;
  };

  const norm2 = (arr: readonly number[]): number => Math.sqrt(arr.reduce((s, x) => s + x * x, 0));

  // If targetKappa is set, optimize in the 3-D Helmert tangent basis so sum(u) = ln(kappa) stays invariant;
  // otherwise optimize in all 4 log-coordinates.
  const useHelmert = constraints.targetKappa !== undefined;
  const dim = useHelmert ? 3 : 4;

  const stepU = (
    baseU: readonly [number, number, number, number],
    delta: readonly number[],
    scale = 1.0,
  ): [number, number, number, number] => {
    const next: [number, number, number, number] = [baseU[0], baseU[1], baseU[2], baseU[3]];
    if (useHelmert) {
      for (let k = 0; k < 3; k++) {
        const basis = HELMERT_BASIS[k]!;
        const dk = (delta[k] ?? 0) * scale;
        for (let d = 0; d < 4; d++) next[d] = (next[d] ?? 0) + dk * basis[d]!;
      }
    } else {
      for (let d = 0; d < 4; d++) next[d] = (next[d] ?? 0) + (delta[d] ?? 0) * scale;
    }
    // Keep u_d inside (-14, -1e-7) so exp(u_d) stays in (1e-6, 1 - 1e-7)
    for (let d = 0; d < 4; d++) {
      if ((next[d] ?? 0) > -1e-7) next[d] = -1e-7;
      if ((next[d] ?? 0) < -14) next[d] = -14;
    }
    if (constraints.targetKappa !== undefined) {
      const projV = kappaProj(
        [tr.exp(next[0]), tr.exp(next[1]), tr.exp(next[2]), tr.exp(next[3])],
        constraints.targetKappa,
        tr,
      );
      return [
        tr.log(clampProb(projV[0])),
        tr.log(clampProb(projV[1])),
        tr.log(clampProb(projV[2])),
        tr.log(clampProb(projV[3])),
      ];
    }
    return next;
  };

  let lambda = 1e-6;
  let rCurr = evalResiduals(u);
  let rNorm = norm2(rCurr);
  let iter = 0;

  for (; iter < maxIter && rNorm > tol; iter++) {
    const m = rCurr.length;
    if (m === 0) break;

    // Central finite-difference Jacobian in tangent coordinates
    const eps = 1e-7;
    const J: number[][] = Array.from({ length: m }, () => new Array<number>(dim).fill(0));
    for (let k = 0; k < dim; k++) {
      const unitDelta = new Array<number>(dim).fill(0);
      unitDelta[k] = 1;
      const rPlus = evalResiduals(stepU(u, unitDelta, eps));
      const rMinus = evalResiduals(stepU(u, unitDelta, -eps));
      for (let row = 0; row < m; row++) {
        J[row]![k] = (rPlus[row]! - rMinus[row]!) / (2 * eps);
      }
    }

    const delta = solveDampedNormalEquations(J, rCurr, dim, lambda);
    let accepted = false;
    for (let alpha = 1.0; alpha >= 1 / 1024; alpha *= 0.5) {
      const uCand = stepU(u, delta, alpha);
      const regCand = evalReg(uCand);
      if (
        constraints.targetChirality !== undefined &&
        chirality(regCand) !== constraints.targetChirality
      ) {
        continue;
      }
      const rCand = evalResiduals(uCand);
      const candNorm = norm2(rCand);
      if (candNorm < rNorm) {
        u = uCand;
        rCurr = rCand;
        rNorm = candNorm;
        lambda = Math.max(1e-12, lambda * 0.3);
        accepted = true;
        break;
      }
    }

    if (!accepted) {
      lambda *= 10;
      if (lambda > 1e8) break;
    }
  }

  const finalReg = evalReg(u);
  const kappaError =
    constraints.targetKappa !== undefined ? Math.abs(nu(finalReg.v, constraints.targetKappa, tr)) : 0;
  const frDistanceError =
    constraints.targetFrDistance !== undefined && constraints.anchor
      ? Math.abs(frDist(finalReg, constraints.anchor) - constraints.targetFrDistance)
      : 0;
  const riError =
    constraints.targetRi !== undefined ? Math.abs(resonantIntegrity(finalReg) - constraints.targetRi) : 0;
  const mejiMatched =
    constraints.targetMeji === undefined || mejiIndex(finalReg) === constraints.targetMeji;
  const oduMatched =
    constraints.targetOdu === undefined || oduIndex(finalReg) === constraints.targetOdu;
  const chiralityMatched =
    constraints.targetChirality === undefined || chirality(finalReg) === constraints.targetChirality;

  const smoothError = Math.hypot(kappaError, frDistanceError, riError);

  return {
    register: finalReg,
    converged: smoothError <= Math.max(tol * 100, 1e-9) && mejiMatched && oduMatched && chiralityMatched,
    iterations: iter,
    residualNorm: smoothError,
    errors: {
      kappaError,
      frDistanceError,
      riError,
      mejiMatched,
      oduMatched,
      chiralityMatched,
    },
  };
}

export interface YareInversionOptions {
  /** Index of the `tera` parameter to solve for (default `0`). */
  readonly solveParamIndex?: number;
  /** Fixed arguments for all parameters (the entry at `solveParamIndex` is used as the initial guess if provided). */
  readonly fixedArgs?: readonly HostValue[];
  /** Optional conservation constraint $\kappa_0$ on the pre-image register $s_0 \in \Sigma_{\kappa_0}$. */
  readonly preimageKappa?: number;
  readonly maxIterations?: number;
  readonly tolerance?: number;
}

export interface YareInversionResult {
  /** The synthesized pre-image register $s_0$ such that `fn(..., s_0, ...) ≈ target`. */
  readonly preimage: TeraReg;
  /** The actual output register produced by running `fn` on `preimage` on the reference Vortex `Machine`. */
  readonly achievedOutput: TeraReg;
  /** Fisher–Rao distance $d_{\text{FR}}(\text{fn}(s_0), s_{\text{target}})$ between achieved and target outputs. */
  readonly outputFrDistance: number;
  readonly converged: boolean;
  readonly iterations: number;
}

/**
 * Invert a compiled Yare function `fn` whose return type is `tera<L>`:
 * given a desired post-step state `target`, solve for the pre-image input register $s_0$
 * such that $d_{\text{FR}}(\text{fn}(s_0), \text{target}) < \text{tolerance}$ using
 * damped Riemannian Gauss–Newton in $\theta$-coordinates (or on $\Sigma_{\kappa_0}$ when
 * `preimageKappa` is specified).
 */
export function invertYareStep(
  fn: CompiledFn,
  target: TeraReg,
  options: YareInversionOptions = {},
  tr: Transcendentals = REFERENCE_TRANSCENDENTALS,
): YareInversionResult {
  const paramIdx = options.solveParamIndex ?? 0;
  const param = fn.params[paramIdx];
  if (!param || param.type.t !== 'tera') {
    throw new Error(`invertYareStep: parameter at index ${paramIdx} of ${fn.name} must be a tera<L> register.`);
  }
  if (fn.result.type.t !== 'tera') {
    throw new Error(`invertYareStep: ${fn.name} must return a tera<L> register, got ${fn.result.type.t}.`);
  }

  const maxIter = options.maxIterations ?? 60;
  const tol = options.tolerance ?? 1e-12;
  const baseArgs: HostValue[] = options.fixedArgs ? [...options.fixedArgs] : new Array<HostValue>(fn.params.length).fill(target);
  const machine = new Machine({ transcendentals: tr });

  const buildCandidateReg = (thetaVec: readonly [number, number, number, number]): TeraReg => {
    const clamped: Theta = [
      Math.max(1e-6, Math.min(Math.PI - 1e-6, thetaVec[0])),
      Math.max(1e-6, Math.min(Math.PI - 1e-6, thetaVec[1])),
      Math.max(1e-6, Math.min(Math.PI - 1e-6, thetaVec[2])),
      Math.max(1e-6, Math.min(Math.PI - 1e-6, thetaVec[3])),
    ];
    if (options.preimageKappa !== undefined) {
      const rawV: Tera = [
        tr.fromTheta(clamped[0]),
        tr.fromTheta(clamped[1]),
        tr.fromTheta(clamped[2]),
        tr.fromTheta(clamped[3]),
      ];
      const projV = kappaProj(rawV, options.preimageKappa, tr);
      const r = makeReg(projV, tr);
      return { ...r, kappa: options.preimageKappa };
    }
    const r = regFromTheta(clamped, 0, tr);
    return { ...r, kappa: r.v[0] * r.v[1] * r.v[2] * r.v[3] };
  };

  const evalForward = (thetaVec: readonly [number, number, number, number]): TeraReg => {
    const cand = buildCandidateReg(thetaVec);
    baseArgs[paramIdx] = cand;
    return runOnMachine(fn, baseArgs, machine) as TeraReg;
  };

  // Residual in flat theta space: r(theta) = theta(fn(s_0)) - theta(target)
  const evalResidual = (thetaVec: readonly [number, number, number, number]): [number, number, number, number] => {
    const out = evalForward(thetaVec);
    return [
      out.theta[0] - target.theta[0],
      out.theta[1] - target.theta[1],
      out.theta[2] - target.theta[2],
      out.theta[3] - target.theta[3],
    ];
  };

  const initialReg =
    baseArgs[paramIdx] && typeof baseArgs[paramIdx] === 'object' && 'theta' in (baseArgs[paramIdx] as object)
      ? (baseArgs[paramIdx] as TeraReg)
      : target;

  let theta: [number, number, number, number] = [
    initialReg.theta[0],
    initialReg.theta[1],
    initialReg.theta[2],
    initialReg.theta[3],
  ];

  let rCurr = evalResidual(theta);
  let rNorm = Math.hypot(rCurr[0], rCurr[1], rCurr[2], rCurr[3]);
  let lambda = 1e-6;
  let iter = 0;

  for (; iter < maxIter && rNorm > tol; iter++) {
    const eps = 1e-7;
    const J: number[][] = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    for (let d = 0; d < 4; d++) {
      const plus: [number, number, number, number] = [...theta];
      const minus: [number, number, number, number] = [...theta];
      plus[d] = (plus[d] ?? 0) + eps;
      minus[d] = (minus[d] ?? 0) - eps;
      const rPlus = evalResidual(plus);
      const rMinus = evalResidual(minus);
      for (let row = 0; row < 4; row++) {
        J[row]![d] = (rPlus[row]! - rMinus[row]!) / (2 * eps);
      }
    }

    const delta = solveDampedNormalEquations(J, rCurr, 4, lambda);
    let accepted = false;
    for (let alpha = 1.0; alpha >= 1 / 1024; alpha *= 0.5) {
      const candTheta: [number, number, number, number] = [
        Math.max(1e-6, Math.min(Math.PI - 1e-6, theta[0] + delta[0]! * alpha)),
        Math.max(1e-6, Math.min(Math.PI - 1e-6, theta[1] + delta[1]! * alpha)),
        Math.max(1e-6, Math.min(Math.PI - 1e-6, theta[2] + delta[2]! * alpha)),
        Math.max(1e-6, Math.min(Math.PI - 1e-6, theta[3] + delta[3]! * alpha)),
      ];
      const rCand = evalResidual(candTheta);
      const candNorm = Math.hypot(rCand[0], rCand[1], rCand[2], rCand[3]);
      if (candNorm < rNorm) {
        theta = candTheta;
        rCurr = rCand;
        rNorm = candNorm;
        lambda = Math.max(1e-12, lambda * 0.25);
        accepted = true;
        break;
      }
    }

    if (!accepted) {
      lambda *= 10;
      if (lambda > 1e8) break;
    }
  }

  const preimage = buildCandidateReg(theta);
  baseArgs[paramIdx] = preimage;
  const achievedOutput = runOnMachine(fn, baseArgs, machine) as TeraReg;
  const outputFrDistance = frDist(achievedOutput, target);

  return {
    preimage,
    achievedOutput,
    outputFrDistance,
    converged: outputFrDistance <= Math.max(tol * 10, 1e-10),
    iterations: iter,
  };
}

/**
 * Execute `fn` on the synthesized pre-image arguments using the reference Vortex `Machine`
 * and seal the run into a canonical Ed25519-signed `@aamt/receipts` `SignedReceipt`
 * (with `replay: 'exact'` and SHA-384 content identities for bytecode, inputs, and output).
 */
export async function buildInverseWitnessReceipt(
  fn: CompiledFn,
  args: readonly HostValue[],
  keyPair?: CryptoKeyPair,
  timestamp = Date.now(),
): Promise<{ signedReceipt: SignedReceipt; publicKey: CryptoKey; result: TeraReg | number | Float64Array }> {
  const keys = keyPair ?? (await generateReceiptKey());
  const machine = new Machine();
  const result = runOnMachine(fn, args, machine) as TeraReg | number | Float64Array;

  const codeIdentity = await contentId({
    name: fn.name,
    words: [...fn.program.words],
    pool: [...fn.program.pool],
  });
  const inputsIdentity = await contentId(args);
  const exactOutcomeId = await contentId(result);

  const receipt: Receipt = {
    code: codeIdentity,
    inputs: inputsIdentity,
    weights: [],
    outcome: {
      kind: 'value',
      id: exactOutcomeId,
      exact: exactOutcomeId,
    },
    cost: programCost(fn.program),
    features: featureNames(requiredFeatures(fn.program)),
    replay: 'exact',
    backend: 'vortex-vm:inverse-kinematics-witness',
    at: timestamp,
  };

  const signedReceipt = await signReceipt(receipt, keys);
  return {
    signedReceipt,
    publicKey: keys.publicKey,
    result,
  };
}
