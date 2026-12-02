// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * R3-4: Vortex-VM Class `0xC` TCM Pyramid Register & Multi-Group Frozen Subspace Projection (`@aamt/vortex-vm`).
 *
 * ## Why this bridges the missing gap between `vortex-vm`, `tcm`, and `.aamt`
 *
 * 1. In `weights.ts` (Class `0x9`), `weightDot4` and `weightMat4` only evaluate a single 4-column
 *    slice (`offset .. offset + 3`). Projecting an arbitrary hidden-state vector `x ∈ R^D`
 *    (e.g. `D = 16, 32, 64, 512`) through a bound `.aamt` tensor (`int4`, `ternary`, `1bit`, or
 *    `f32`) into a 4D `TeraReg` (`tera_proj: Linear(D, 4)`) required unrolling `D / 4` separate
 *    instructions and manually applying a logistic map.
 * 2. Furthermore, `ace-tera.ts` and `ace-primitives.ts` apply `1 / (1 + Math.exp(-z))` on the host,
 *    whereas `@aamt/vortex-vm` bans platform `Math.exp` in favor of the tabled reference `dexp`
 *    (`deterministic.ts`) so that every engine produces bit-identical `TeraReg` bits.
 * 3. Finally, `vortex-vm` had `mejiIndex` (Level 0, 4-bit) and `oduIndex` (Level 1, 8-bit) on a
 *    `TeraReg`, but lacked Level 2 (`residual`, 12-bit, 4096 cells), Level 3 (`exact`, 16-bit,
 *    65536 cells), and the signed `Q16.16` residual leaf required to round-trip a `TeraReg`
 *    through the 4-level TCM hierarchy without losing precision.
 *
 * This module provides:
 * - **`dequantGemv4Exact` & `projectFrozenTeraReg`:** Bit-exact `f64` lane-ordered accumulation
 *   of a `[4, D]` (or `[rows, D]` at row offset `rowOffset`) frozen `WeightTensor` (`int4`,
 *   `ternary`, `1bit`, `f32`) against an arbitrary-width input `x`, followed by the tabled
 *   `dexp` logistic sigmoid `1 / (1 + dexp(-z))` and optional `Σ_κ` projection.
 * - **`quantizeTcmPyramidReg` & `reconstructRegFromTcmPyramid`:** Deterministic 4-level TCM
 *   register encoder/decoder (`meji` 4-bit, `odu` 8-bit, `residual` 12-bit, `exact` 16-bit +
 *   signed `Q16.16` residual) that reconstructs any `TeraReg` to `< 1.53e-5` (`1 / 65536`)
 *   while preserving cached `κ`.
 */

import { kappaProj, makeReg, mejiIndex, oduIndex } from './alu';
import { dexp } from './deterministic';
import {
  DEFAULT_TRANSCENDENTALS as REFERENCE_TRANSCENDENTALS,
  type MejiIndex,
  type OduIndex,
  type Tera,
  type TeraReg,
  type Transcendentals,
} from './register';
import { WeightError, weightAt, weightDot4, type WeightTensor } from './weights';

const Q16_SCALE = 65536;

/**
 * Deterministic logistic sigmoid `σ(z) = 1 / (1 + dexp(-z))` using the reference tabled
 * exponential (`dexp`), guaranteeing bit-identical outputs across every JS/WASM/worker runtime.
 */
export function dlogistic(z: number): number {
  if (Number.isNaN(z)) return 0.5;
  if (z >= 20) return 1 - 1e-9;
  if (z <= -20) return 1e-9;
  const s = 1 / (1 + dexp(-z));
  return s < 1e-9 ? 1e-9 : s > 1 - 1e-9 ? 1 - 1e-9 : s;
}

/**
 * Exact 4-row matrix-vector product `y[r] = Σ_{c=0}^{cols-1} W[rowOffset + r, c] · x[c] + bias[r]`
 * for `r = 0..3`, accumulated in literal `weightDot4` 4-lane chunks (`f64`) so every backend
 * agrees to 0 ULP.
 */
export function dequantGemv4Exact(
  tensor: WeightTensor,
  x: ArrayLike<number>,
  options: {
    rowOffset?: number;
    bias?: readonly [number, number, number, number];
    scale?: readonly [number, number, number, number];
  } = {},
): [number, number, number, number] {
  const rowOffset = options.rowOffset ?? 0;
  if (!Number.isInteger(rowOffset) || rowOffset < 0 || rowOffset + 4 > tensor.rows) {
    throw new WeightError(
      `dequantGemv4Exact: rowOffset ${rowOffset}..${rowOffset + 3} lies outside [${tensor.rows}, ${tensor.cols}].`,
    );
  }
  if (x.length < tensor.cols) {
    throw new WeightError(
      `dequantGemv4Exact: input length ${x.length} is shorter than tensor.cols ${tensor.cols}.`,
    );
  }

  const cols = tensor.cols;
  const fullBlocks = cols & ~3;
  const out: [number, number, number, number] = [0, 0, 0, 0];

  for (let r = 0; r < 4; r++) {
    const rowBase = (rowOffset + r) * cols;
    let acc = 0;
    for (let c = 0; c < fullBlocks; c += 4) {
      acc += weightDot4(tensor, rowBase + c, [x[c] ?? 0, x[c + 1] ?? 0, x[c + 2] ?? 0, x[c + 3] ?? 0]);
    }
    for (let c = fullBlocks; c < cols; c++) {
      acc += weightAt(tensor, rowBase + c) * (x[c] ?? 0);
    }
    const sc = options.scale ? options.scale[r]! : 1;
    const b = options.bias ? options.bias[r]! : 0;
    out[r] = acc * sc + b;
  }

  return out;
}

/**
 * Project a hidden state `x ∈ R^D` through a frozen `[4, D]` (or `[rows, D]`) `.aamt` `WeightTensor`
 * into a well-formed 9-lane `TeraReg` via `dlogistic`, optionally projecting onto `Σ_κ`.
 */
export function projectFrozenTeraReg(
  tensor: WeightTensor,
  x: ArrayLike<number>,
  options: {
    rowOffset?: number;
    bias?: readonly [number, number, number, number];
    scale?: readonly [number, number, number, number];
    targetKappa?: number;
    tr?: Transcendentals;
  } = {},
): {
  readonly rawLogits: readonly [number, number, number, number];
  readonly register: TeraReg;
} {
  const tr = options.tr ?? REFERENCE_TRANSCENDENTALS;
  const logits = dequantGemv4Exact(tensor, x, {
    rowOffset: options.rowOffset,
    bias: options.bias,
    scale: options.scale,
  });
  let v: Tera = [
    dlogistic(logits[0]),
    dlogistic(logits[1]),
    dlogistic(logits[2]),
    dlogistic(logits[3]),
  ];
  if (options.targetKappa !== undefined) {
    v = kappaProj(v, options.targetKappa, tr);
    const reg = makeReg(v, tr);
    return {
      rawLogits: logits,
      register: { ...reg, kappa: options.targetKappa },
    };
  }
  return {
    rawLogits: logits,
    register: makeReg(v, tr),
  };
}

export interface VmTcmPyramid {
  /** Level 0: 4-bit Meji orthant (`0..15`). */
  readonly meji: MejiIndex;
  /** Level 1: 8-bit Odu cell (`0..255`). */
  readonly odu: OduIndex;
  /** Level 2: 12-bit Residual cell (`0..4095`, 3 bits per axis). */
  readonly residual12: number;
  /** Level 3: 16-bit Exact cell (`0..65535`, 4 bits per axis). */
  readonly exact16: number;
  /** Signed Q16.16 fine offset per axis relative to the Level-3 bin center. */
  readonly residualQ16: readonly [number, number, number, number];
  /** Cached conservation invariant `κ` from the source `TeraReg`. */
  readonly kappa: number;
}

function quantizeAxisBits(v: number, bits: number): number {
  const n = 1 << bits;
  const clamped = v < 0 ? 0 : v > 1 ? 1 : v;
  return Math.min(n - 1, Math.floor(clamped * n));
}

function pack4Axes(a0: number, a1: number, a2: number, a3: number, bits: number): number {
  return (((a0 << (3 * bits)) | (a1 << (2 * bits)) | (a2 << bits) | a3) >>> 0);
}

/**
 * Encode a 9-lane `TeraReg` into its complete 4-level `VmTcmPyramid` representation (`meji` 4-bit,
 * `odu` 8-bit, `residual12` 12-bit, `exact16` 16-bit, plus signed `Q16.16` leaf residuals and `κ`).
 */
export function quantizeTcmPyramidReg(reg: TeraReg): VmTcmPyramid {
  const meji = mejiIndex(reg);
  const odu = oduIndex(reg);

  const rAxes = [
    quantizeAxisBits(reg.v[0], 3),
    quantizeAxisBits(reg.v[1], 3),
    quantizeAxisBits(reg.v[2], 3),
    quantizeAxisBits(reg.v[3], 3),
  ] as const;
  const residual12 = pack4Axes(rAxes[0], rAxes[1], rAxes[2], rAxes[3], 3);

  const eAxes = [
    quantizeAxisBits(reg.v[0], 4),
    quantizeAxisBits(reg.v[1], 4),
    quantizeAxisBits(reg.v[2], 4),
    quantizeAxisBits(reg.v[3], 4),
  ] as const;
  const exact16 = pack4Axes(eAxes[0], eAxes[1], eAxes[2], eAxes[3], 4);

  const center = [
    (eAxes[0] + 0.5) / 16,
    (eAxes[1] + 0.5) / 16,
    (eAxes[2] + 0.5) / 16,
    (eAxes[3] + 0.5) / 16,
  ] as const;

  const residualQ16: [number, number, number, number] = [
    Math.round((reg.v[0] - center[0]) * Q16_SCALE),
    Math.round((reg.v[1] - center[1]) * Q16_SCALE),
    Math.round((reg.v[2] - center[2]) * Q16_SCALE),
    Math.round((reg.v[3] - center[3]) * Q16_SCALE),
  ];

  return {
    meji,
    odu,
    residual12,
    exact16,
    residualQ16,
    kappa: reg.kappa,
  };
}

/**
 * Reconstruct a 9-lane `TeraReg` from a `VmTcmPyramid` at any requested level (`0..3` coarse bin
 * centers, or `'q16'` for full Q16.16 lossless reconstruction), preserving `pyramid.kappa`.
 */
export function reconstructRegFromTcmPyramid(
  pyramid: VmTcmPyramid,
  level: 0 | 1 | 2 | 3 | 'q16' = 'q16',
  tr: Transcendentals = REFERENCE_TRANSCENDENTALS,
): TeraReg {
  const unpackAxes = (code: number, bits: number): [number, number, number, number] => {
    const mask = (1 << bits) - 1;
    return [
      (code >>> (3 * bits)) & mask,
      (code >>> (2 * bits)) & mask,
      (code >>> bits) & mask,
      code & mask,
    ];
  };

  if (level === 'q16') {
    const eAxes = unpackAxes(pyramid.exact16, 4);
    const v: Tera = [
      Math.max(1e-7, Math.min(1 - 1e-7, (eAxes[0] + 0.5) / 16 + pyramid.residualQ16[0] / Q16_SCALE)),
      Math.max(1e-7, Math.min(1 - 1e-7, (eAxes[1] + 0.5) / 16 + pyramid.residualQ16[1] / Q16_SCALE)),
      Math.max(1e-7, Math.min(1 - 1e-7, (eAxes[2] + 0.5) / 16 + pyramid.residualQ16[2] / Q16_SCALE)),
      Math.max(1e-7, Math.min(1 - 1e-7, (eAxes[3] + 0.5) / 16 + pyramid.residualQ16[3] / Q16_SCALE)),
    ];
    const reg = makeReg(v, tr);
    return { ...reg, kappa: pyramid.kappa };
  }

  const bits = level + 1;
  const code =
    level === 0
      ? pyramid.meji
      : level === 1
        ? pyramid.odu
        : level === 2
          ? pyramid.residual12
          : pyramid.exact16;
  const axes = unpackAxes(code, bits);
  const size = 1 << bits;
  const v: Tera = [
    (axes[0] + 0.5) / size,
    (axes[1] + 0.5) / size,
    (axes[2] + 0.5) / size,
    (axes[3] + 0.5) / size,
  ];
  const reg = makeReg(v, tr);
  return { ...reg, kappa: pyramid.kappa };
}
