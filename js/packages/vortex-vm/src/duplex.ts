// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — the duplex operations (class `0xB`).
 *
 * A duplex is two strands of one experience held side by side: a forward
 * proposal and a mirror check (WP-37). Neither is authoritative. Divergence
 * between them is information that gates promotion; it never overwrites either
 * strand. In Yare a duplex is also the one place two lenses meet — the wisdom
 * reading and the technical reading of a state, compared without either
 * silently becoming the other (Yare design §4).
 *
 * Three operations, each taken from a stated source rather than invented:
 *
 * | op | definition | source |
 * |---|---|---|
 * | {@link mirrorT} | `H(v) = (1 − v_T, v_E, v_R, v_A)` | WP-23 §10.1 |
 * | {@link divergence} | `d = min(1, d_FR(a, b) / 2π)` | WP-37 §6's bounded divergence, measured in the TERA metric (WP-34) |
 * | {@link verdict} | `d ≤ θ → +1`, `d > θ → −1`, unknown → `0` | WP-37 §11 threshold baseline, in the WP-36 trit |
 *
 * ## Where this departs from WP-37, and why
 *
 * WP-37 §6 defines content divergence for embeddings as `½(1 − cos(f, m))`.
 * TERA registers are not embeddings: every coordinate is non-negative, and
 * cosine ignores magnitude, so `(0.1, 0.1, 0.1, 0.1)` and `(0.9, 0.9, 0.9, 0.9)`
 * would score as identical. That is the same failure the kernel's dot-product
 * resonance search had (ADR-006). So divergence between TERA strands is the
 * Fisher–Rao distance — the platform's metric for TERA — scaled by its maximum
 * on the box (`θ ∈ [0,π]⁴`, so `‖π·𝟏‖₂ = 2π`) into WP-37's `[0,1]`.
 *
 * ## What the verdict does not claim
 *
 * `+1` means the strands agree within θ; `−1` means they diverge beyond it, so
 * both are kept as siblings and neither is promoted. It does **not** say which
 * strand is right: WP-37 §11 forbids letting a confident mirror automatically
 * dominate, and promotion is a separate, explicit policy decision. Confidence
 * is the normalised margin from θ — a baseline. WP-37 requires θ to be
 * calibrated against labelled outcomes before it is treated as a probability.
 */

import { frDist, makeReg, REFERENCE_TRANSCENDENTALS } from './alu';
import type { TeraReg, Transcendentals } from './register';
import type { SignedState } from './trit';

/** The largest Fisher–Rao distance between two registers: `‖(π, π, π, π)‖₂`. */
export const FR_MAX = 2 * Math.PI;

/**
 * The T-axis Householder reflection, `H(v) = (1 − v_T, v_E, v_R, v_A)`.
 *
 * Flipping one axis reverses orientation (`det = −1`): this is a genuine mirror.
 * Flipping all four would preserve orientation in this even dimension and be a
 * rotation (WP-23 §10.1). The register is rebuilt with {@link makeReg} so `θ`,
 * `v` and `κ` stay mutually consistent.
 *
 * `H(H(v)) = v` exactly whenever `v_T` lies on the `2⁻⁵³` grid, which covers every
 * `f32` coordinate `libaamt` packs. For a smaller `v_T` (say `1e-20`), `1 − v_T`
 * rounds to `1` and the second reflection returns `0`. `test/duplex.test.ts`
 * measures both.
 */
export function mirrorT(reg: TeraReg, tr: Transcendentals = REFERENCE_TRANSCENDENTALS): TeraReg {
  return makeReg([1 - reg.v[0], reg.v[1], reg.v[2], reg.v[3]], tr);
}

/** Divergence between two strands: Fisher–Rao distance scaled into `[0,1]`. Symmetric; `0` iff equal in `θ`. */
export function divergence(a: TeraReg, b: TeraReg): number {
  return Math.min(1, frDist(a, b) / FR_MAX);
}

/**
 * The verdict on a divergence `d` at threshold `θ ∈ (0,1)`, as a WP-36 signed state.
 *
 * - `d ≤ θ` → polarity `+1` (the strands resonate), confidence `(θ − d) / θ`.
 * - `d > θ` → polarity `−1` (they diverge; keep both), confidence `(d − θ) / (1 − θ)`.
 * - `d` not a number in `[0,1]` → polarity `0`, activation `0`: unknown, not
 *   agreement (WP-37: "missing fields are unknown, not zero").
 */
export function verdict(d: number, threshold: number): SignedState {
  if (!(threshold > 0 && threshold < 1))
    throw new RangeError(`vortex-vm: verdict threshold must be in (0, 1), got ${threshold}.`);
  if (!(d >= 0 && d <= 1)) return { polarity: 0, activation: 0, confidence: 0 };
  if (d <= threshold) return { polarity: 1, activation: 1, confidence: (threshold - d) / threshold };
  return { polarity: -1, activation: 1, confidence: (d - threshold) / (1 - threshold) };
}
