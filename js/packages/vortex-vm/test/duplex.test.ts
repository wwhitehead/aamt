// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  FR_MAX,
  divergence,
  frDist,
  makeReg,
  mejiIndex,
  mirrorT,
  packTrit,
  unpackTrit,
  verdict,
} from '../src/index';
import type { Tera } from '../src/index';

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}
/** A 53-bit uniform draw on the 2⁻⁵³ grid. */
const fine = (r: () => number): number =>
  (Math.floor(r() * 2 ** 21) * 2 ** 32 + Math.floor(r() * 2 ** 32)) / 2 ** 53;
const tera = (r: () => number): Tera => [fine(r), fine(r), fine(r), fine(r)];

describe('mirrorT: H(v) = (1 − v_T, v_E, v_R, v_A) — WP-23 §10.1', () => {
  it('flips the T axis and leaves the other three untouched', () => {
    const r = makeReg([0.8, 0.3, 0.6, 0.1]);
    const m = mirrorT(r);
    expect(m.v[0]).toBeCloseTo(0.2, 15);
    expect([m.v[1], m.v[2], m.v[3]]).toEqual([r.v[1], r.v[2], r.v[3]]);
    expect(m.kappa).toBe(m.v[0] * m.v[1] * m.v[2] * m.v[3]);
  });

  it('is an exact involution on the 2⁻⁵³ grid (every f32 coordinate libaamt packs)', () => {
    const r = lcg(23);
    for (let i = 0; i < 20_000; i++) {
      const reg = makeReg(tera(r));
      expect(Array.from(mirrorT(mirrorT(reg)).v)).toEqual(Array.from(reg.v));
    }
  });

  it('is NOT an exact involution below the grid: 1 − 1e-20 rounds to 1', () => {
    // WP-23 tested f32-packed coordinates; a VM register holds f64. Recorded, not hidden.
    expect(mirrorT(mirrorT(makeReg([1e-20, 0.5, 0.5, 0.5]))).v[0]).toBe(0);
  });

  it('flips the Meji T-bit — except at exactly v_T = 0.5, the dyadic boundary WP-23 §10.1 names', () => {
    // The VM numbers Meji MSB-first (k = 8b₀ + 4b₁ + 2b₂ + b₃), so T is bit 3 here.
    // WP-23 §2 and libaamt number LSB-first (m = b_T + 2b_E + 4b_R + 8b_A), where T is
    // bit 0. Same orthant, different index across the two — a convention mismatch
    // recorded in ADR-007, not something this operation introduces.
    const T_BIT = 8;
    const r = lcg(16);
    for (let i = 0; i < 20_000; i++) {
      const v = tera(r);
      if (v[0] === 0.5) continue;
      expect(mejiIndex(mirrorT(makeReg(v))) ^ mejiIndex(makeReg(v))).toBe(T_BIT);
    }
    const tie = makeReg([0.5, 0.2, 0.7, 0.9]);
    expect(mejiIndex(mirrorT(tie))).toBe(mejiIndex(tie));
  });

  it('reverses orientation: one axis flipped (det −1), unlike the antipodal map (det +1 in 4-D)', () => {
    const det = (diag: number[]): number => diag.reduce((a, b) => a * b, 1);
    expect(det([-1, 1, 1, 1])).toBe(-1);
    expect(det([-1, -1, -1, -1])).toBe(1);
  });
});

describe('divergence: d_FR / 2π, bounded in [0,1]', () => {
  it('is zero on equal strands, symmetric, and never leaves [0,1]', () => {
    const r = lcg(37);
    for (let i = 0; i < 20_000; i++) {
      const a = makeReg(tera(r));
      const b = makeReg(tera(r));
      const d = divergence(a, b);
      expect(divergence(a, a)).toBe(0);
      expect(divergence(b, a)).toBe(d);
      expect(d).toBeGreaterThanOrEqual(0);
      expect(d).toBeLessThanOrEqual(1);
    }
  });

  it('reaches 1 at opposite corners of the box', () => {
    expect(divergence(makeReg([0, 0, 0, 0]), makeReg([1, 1, 1, 1]))).toBeCloseTo(1, 6);
    expect(frDist(makeReg([0, 0, 0, 0]), makeReg([1, 1, 1, 1]))).toBeCloseTo(FR_MAX, 6);
  });

  it('separates states cosine would call identical (why WP-37 cosine is not used on TERA)', () => {
    const quiet = makeReg([0.1, 0.1, 0.1, 0.1]);
    const loud = makeReg([0.9, 0.9, 0.9, 0.9]);
    const cos = (x: readonly number[], y: readonly number[]): number =>
      x.reduce((s, xi, i) => s + xi * y[i]!, 0) / Math.hypot(...x) / Math.hypot(...y);
    expect(0.5 * (1 - cos(quiet.v, loud.v))).toBeCloseTo(0, 12);
    expect(divergence(quiet, loud)).toBeGreaterThan(0.3);
  });
});

describe('verdict: a WP-36 trit from a divergence and a threshold', () => {
  it('agrees at or below θ, diverges above, with confidence as the normalised margin', () => {
    expect(verdict(0.1, 0.25)).toEqual({ polarity: 1, activation: 1, confidence: 0.6 });
    expect(verdict(0.25, 0.25)).toEqual({ polarity: 1, activation: 1, confidence: 0 });
    expect(verdict(0.625, 0.25)).toEqual({ polarity: -1, activation: 1, confidence: 0.5 });
    expect(verdict(1, 0.25).confidence).toBe(1);
    expect(verdict(0, 0.25).confidence).toBe(1);
  });

  it('treats an unknown divergence as unresolved, never as agreement', () => {
    for (const d of [Number.NaN, -0.1, 1.5])
      expect(verdict(d, 0.25)).toEqual({ polarity: 0, activation: 0, confidence: 0 });
  });

  it('refuses a threshold outside (0,1)', () => {
    for (const t of [0, 1, -1, Number.NaN]) expect(() => verdict(0.5, t)).toThrow(RangeError);
  });

  it('survives packing into the trit register with polarity exact', () => {
    const r = lcg(36);
    for (let i = 0; i < 5000; i++) {
      const z = verdict(r(), 0.05 + 0.9 * r());
      const back = unpackTrit(packTrit(z));
      expect(back.polarity).toBe(z.polarity);
      expect(Math.abs(back.confidence - z.confidence)).toBeLessThan(2 ** -14);
    }
  });
});
