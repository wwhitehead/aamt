// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * `@aamt/vortex-vm` — TERA Stenographic Chording & `(Z_2)^8` Dyadic Hypercube ALU.
 *
 * Creator & Chief Architect: Weslyn Whitehead (AsAManThinks / MaiiaM Sovereign OS)
 *
 * Pure, closed-form, zero-dependency semantic register & chord operations for
 * TERA Stenographic Chording (`docs/design/TERA-STENOGRAPHIC-CHORDING.md`):
 *
 *   1. `(Z_2)^8` Dyadic Odu-256 Hypercube topology: XOR reflection `c ⊕ 2^b`,
 *      closed Hamming-1 9-cell ball, and branchless 8-bit Hamming distance.
 *   2. 4-Bank Court-Stenographic Stroke Register (`u32`): packs
 *      `STKPWHR (7b) | AO*EU (5b) | FRPBLGTSDZ (10b) | #stride (4b)` into a
 *      single 26-bit `u32` word with lossless unpacking.
 *   3. Bit-Exact Q16.16 (`Math.imul`) & `TeraReg` Fisher–Rao Chord Resonance:
 *      scores candidate stenographic token chords by Riemannian `θ`-distance,
 *      `(Z_2)^8` Hamming proximity, observation frequency, and multi-token stride.
 *
 * Boundary invariant (ADR-021 / Vortex ARCHITECTURE.md):
 *   Every function here operates strictly on semantic registers (`TeraReg`),
 *   discrete Odu cells (`u8`), and scalar scores (`u32` / `f32`). None accepts
 *   or produces a fabric `SpatialCoord`, `PageIndex`, or weight `token` index.
 */

import { frDist, oduIndex } from './alu';
import type { TeraReg } from './register';

/** Cardinality of the `(Z_2)^8` Odu-256 dyadic hypercube (`2^8 = 256`). */
export const STENO_HYPERCUBE_CELLS = 256;

/** Fixed-point scale `1.0` in unsigned/signed Q16.16 (`65,536`). */
export const STENO_Q16_ONE = 65_536;

/** Decoded 4-bank stenographic chord stroke fields. */
export interface StenoStrokeFields {
  readonly onset7: number;
  readonly nucleus5: number;
  readonly coda10: number;
  readonly stride4: number;
}

/**
 * Exact dyadic hypercube reflection on `(Z_2)^8`: flips axis `bitIndex mod 8`
 * of an Odu-256 cell `c ∈ [0, 255]`.
 */
export function stenoOduXorNeighbor(oduCell: number, bitIndex: number): number {
  const c = (oduCell | 0) & 0xff;
  const b = (bitIndex | 0) & 0x07;
  return (c ^ (1 << b)) & 0xff;
}

/**
 * Closed Hamming-1 ball `N_1(c)` on `(Z_2)^8`: returns the 9 cells
 * `[c, c ⊕ 1, c ⊕ 2, c ⊕ 4, c ⊕ 8, c ⊕ 16, c ⊕ 32, c ⊕ 64, c ⊕ 128]`.
 */
export function stenoOduNeighborhood9(oduCell: number): Uint8Array {
  const c = (oduCell | 0) & 0xff;
  const out = new Uint8Array(9);
  out[0] = c;
  for (let b = 0; b < 8; b++) {
    out[b + 1] = (c ^ (1 << b)) & 0xff;
  }
  return out;
}

/**
 * SWAR 8-bit Hamming distance `d_H(a, b) ∈ [0, 8]` between two `(Z_2)^8` Odu cells.
 */
export function stenoHammingDistance8(cellA: number, cellB: number): number {
  let x = ((cellA | 0) ^ (cellB | 0)) & 0xff;
  x = x - ((x >>> 1) & 0x55);
  x = (x & 0x33) + ((x >>> 2) & 0x33);
  return (x + (x >>> 4)) & 0x0f;
}

/**
 * Packs a 4-bank stenographic chord stroke into a single canonical `u32` word:
 *   - bits `[6:0]`   (`7` bits): left-hand onset bank (`STKPWHR`)
 *   - bits `[11:7]`  (`5` bits): vowel/anchor nucleus bank (`AO*EU`)
 *   - bits `[21:12]` (`10` bits): right-hand coda bank (`FRPBLGTSDZ`)
 *   - bits `[25:22]` (`4` bits): multi-token chord stride (`1..15`)
 */
export function stenoPackStrokeU32(
  onset7: number,
  nucleus5: number,
  coda10: number,
  stride4: number,
): number {
  const o = (onset7 | 0) & 0x7f;
  const n = (nucleus5 | 0) & 0x1f;
  const c = (coda10 | 0) & 0x3ff;
  const s = (stride4 | 0) & 0x0f;
  return (o | (n << 7) | (c << 12) | (s << 22)) >>> 0;
}

/** Losslessly unpacks a 26-bit `u32` stenographic stroke word into its 4 banks. */
export function stenoUnpackStrokeU32(strokeU32: number): StenoStrokeFields {
  const w = strokeU32 >>> 0;
  return {
    onset7: w & 0x7f,
    nucleus5: (w >>> 7) & 0x1f,
    coda10: (w >>> 12) & 0x3ff,
    stride4: (w >>> 22) & 0x0f,
  };
}

/** Integer `floor(log2(x))` for `x >= 1`, returning `0` for `x <= 1`. */
export function ilog2U32(x: number): number {
  const u = x >>> 0;
  return u <= 1 ? 0 : 31 - Math.clz32(u);
}

/**
 * Deterministic integer Q16.16 stenographic chord resonance kernel (`0` float ops):
 *
 *   `R_Q16 = floor( Numerator / Denominator )`
 *
 * where:
 *   - `dFrQ16 >= 0` is Fisher–Rao distance in Q16.16 (`65536 == 1.0 rad`)
 *   - `hamming ∈ [0, 8]` is `(Z_2)^8` Odu cell Hamming distance
 *   - `count >= 1` is empirical/baked chord observation count
 *   - `stride >= 1` is chord token length (`2..8`)
 *
 *Identical bit-for-bit on V8, SpiderMonkey, JavaScriptCore, and WebAssembly.
 */
export function stenoChordResonanceQ16(
  dFrQ16: number,
  hamming: number,
  count: number,
  stride: number,
): number {
  const dClamped = Math.max(0, Math.min(0x00ff_ffff, dFrQ16 | 0));
  const hClamped = Math.max(0, Math.min(8, hamming | 0));
  const cClamped = Math.max(1, count | 0);
  const sClamped = Math.max(1, Math.min(16, stride | 0));

  // Frequency gain in Q8: `256 + 64 * ilog2(count + 1)` (= `1.0 + 0.25 * floor(log2(count + 1))`)
  const freqGainQ8 = 256 + Math.imul(64, ilog2U32((cClamped + 1) >>> 0));
  // Stride gain in Q8: `256 + 31 * (stride - 1)` (~ `1.0 + 0.121 * (stride - 1)`)
  const strideGainQ8 = 256 + Math.imul(31, sClamped - 1);
  // Numerator in Q16 (`freqGainQ8 * strideGainQ8`, max ~ `768 * 721 = 553,728`, fits easily in i32)
  const numerQ16 = Math.imul(freqGainQ8, strideGainQ8);

  // Distance penalty in Q8: `256 + (dFrQ16 >>> 8)`
  const distDenQ8 = 256 + (dClamped >>> 8);
  // Hamming penalty in Q8: `256 + 90 * hamming` (`90/256 = 0.3515625`)
  const hamDenQ8 = 256 + Math.imul(90, hClamped);
  // Combined denominator in Q16
  const denomQ16 = Math.max(1, Math.imul(distDenQ8, hamDenQ8));

  // Return Q16.16 result via exact integer division over safe f64 integer range (`<= 3.6e10 < 2^53`)
  return Math.floor((numerQ16 * STENO_Q16_ONE) / denomQ16);
}

/**
 * Closed-form scalar stenographic chord resonance matching `.weslyn` & `Yare's Wata`
 * `steno_chord_resonance(d_fr, hamming, log_freq, stride)`:
 *
 *   `R = ((1 + max(0, log_freq)) * (1 + 0.12 * max(0, stride - 1))) / ((1 + max(0, d_fr)) * (1 + 0.35 * max(0, hamming)))`
 */
export function stenoChordResonanceScalar(
  dFr: number,
  hamming: number,
  logFreq: number,
  stride: number,
): number {
  const num = (1 + Math.max(0, logFreq)) * (1 + 0.12 * Math.max(0, stride - 1));
  const den = (1 + Math.max(0, dFr)) * (1 + 0.35 * Math.max(0, hamming));
  return num / den;
}

/**
 * Closed-form `TeraReg` stenographic chord resonance between the active trajectory
 * register `current` and a chord's semantic `anchor` register.
 */
export function stenoChordResonanceReg(
  current: TeraReg,
  anchor: TeraReg,
  logFreq: number,
  stride: number,
): number {
  const d = frDist(current, anchor);
  const h = stenoHammingDistance8(oduIndex(current), oduIndex(anchor));
  return stenoChordResonanceScalar(d, h, logFreq, stride);
}
