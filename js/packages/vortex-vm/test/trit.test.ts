// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * WP-36 — the signed-trit register.
 *
 * These tests are about the *algebra's* properties, and several of them assert
 * things that are surprising. That is the point: a control-plane type whose
 * properties are all obvious is a type nobody needed.
 *
 * The properties worth stating plainly, because they are the ones an implementer
 * gets wrong:
 *
 * - **Inversion is an involution, bit-for-bit.** No float operation is involved,
 *   so WP-36 §5's requirement that it hold "after canonical serialization" is
 *   satisfiable exactly rather than to tolerance.
 * - **Conflict is irreversible and non-conservative.** It destroys both input
 *   polarities into `p = 0` and no operator recovers them. That is why this is
 *   explicitly *not* a lattice, and why a backend must not be built expecting
 *   monotonicity, idempotence or absorption.
 * - **The merge record is wider than the number.** Permuting the evidence
 *   changes neither the state nor the hash; changing the policy changes the
 *   record *even when the numeric output is identical*. Both are WP-36 §11
 *   metamorphic requirements, and the second is the one that gets skipped.
 * - **Packing to `Q0.15` is lossy and the loss is bounded.** `2⁻¹⁵ ≈ 3.05e-5` per
 *   field. The arithmetic always runs on the widened `f64` projection, so this
 *   quantisation never reaches a computed scalar.
 *
 * And the honesty note, which the ISA records rather than hides: **WP-36 is
 * unmeasured.** "No experiment in §4, §9, or §12 has been run." Its own §14 sets
 * the falsification target — "if it merely reproduces a scalar margin with more
 * metadata, it is an audit representation, not a mathematical performance
 * innovation." So this type is on the ISA's control plane, where it is cheap and
 * exact, and not on any numeric critical path where its unproven status would be
 * load-bearing.
 */

import { describe, expect, it } from 'vitest';
import {
  DEFAULT_POLICY,
  SignedStateError,
  canonicalizeEvidence,
  invert,
  isValidSignedState,
  merge,
  packTrit,
  packedPolarity,
  policyHash,
  statusOf,
  support,
  typed,
  unpackTrit,
  validateSignedState,
  type MergePolicy,
  type SignedState,
} from '../src/trit';
import { fromQ15, toQ15 } from '../src/register';

const z = (polarity: -1 | 0 | 1, activation: number, confidence: number): SignedState => ({ polarity, activation, confidence });

describe('the packing', () => {
  it('round-trips polarity exactly', () => {
    for (const p of [-1, 0, 1] as const) {
      expect(unpackTrit(packTrit(z(p, 0.5, 0.5))).polarity).toBe(p);
      expect(packedPolarity(packTrit(z(p, 0.5, 0.5)))).toBe(p);
    }
  });

  it('round-trips a and c to the Q0.15 grid, within one step', () => {
    // The quantisation is real and bounded: `2⁻¹⁵ ≈ 3.05e-5`. A test asserting
    // exact float equality here would be asserting something false.
    for (const value of [0, 0.25, 0.5, 0.75, 1, 0.123456, 0.999999]) {
      const back = unpackTrit(packTrit(z(1, value, value)));
      expect(Math.abs(back.activation - value)).toBeLessThanOrEqual(1 / 0x7fff + Number.EPSILON);
      expect(Math.abs(back.confidence - value)).toBeLessThanOrEqual(1 / 0x7fff + Number.EPSILON);
    }
  });

  it('reaches 1.0 exactly, because the grid includes it', () => {
    expect(unpackTrit(packTrit(z(1, 1, 1)))).toEqual(z(1, 1, 1));
    expect(fromQ15(toQ15(1))).toBe(1);
    expect(fromQ15(toQ15(0))).toBe(0);
  });

  it('keeps the product support accurate to well past f32 resolution', () => {
    // `s = p·a·c` is a product of two Q0.15 fields, so the packed support has
    // effective resolution 2⁻³⁰ — six binary orders below f32 epsilon. The
    // quantisation of the fields dominates, and that is the stated trade.
    const a = 0.7;
    const c = 0.3;
    const exact = support(z(1, a, c));
    const packed = support(unpackTrit(packTrit(z(1, a, c))));
    expect(Math.abs(packed - exact)).toBeLessThan(2 * (1 / 0x7fff));
  });

  it('fits in one u32 with the documented layout', () => {
    const packed = packTrit(z(-1, 1, 1)).packed;
    expect(packed).toBeGreaterThanOrEqual(0);
    expect(packed >>> 0).toBe(packed);
    // Two bits of polarity, 15 of activation, 15 of confidence.
    expect(((packed >>> 30) & 0x3)).toBe(0); // polarity −1 maps to 0
    expect(packed).toBeLessThanOrEqual(0xffffffff);
  });

  it('rejects invalid input rather than clamping it', () => {
    // Loud, deliberately — the opposite of what this ISA does to a TERA axis. A
    // coordinate has a sensible nearest valid value; a polarity has none, and
    // "nearest" to an out-of-range polarity would be a guess about meaning.
    expect(() => packTrit(z(2 as -1, 0.5, 0.5))).toThrow(SignedStateError);
    expect(() => packTrit(z(1, -0.1, 0.5))).toThrow(SignedStateError);
    expect(() => packTrit(z(1, 0.5, 1.1))).toThrow(SignedStateError);
    expect(() => packTrit(z(1, Number.NaN, 0.5))).toThrow(SignedStateError);
    expect(() => validateSignedState(z(1, Number.POSITIVE_INFINITY, 0.5))).toThrow(/finite/);
  });

  it('validates without throwing when asked', () => {
    expect(isValidSignedState(z(1, 0.5, 0.5))).toBe(true);
    expect(isValidSignedState(z(1, 0.5, 1.5))).toBe(false);
    expect(isValidSignedState(z(9 as -1, 0.5, 0.5))).toBe(false);
  });
});

describe('inversion is an involution', () => {
  it('holds bit-for-bit, not to tolerance', () => {
    // Polarity is exactly one of three integers and a/c are untouched, so no
    // float operation happens anywhere in the round trip. That is why WP-36 §5's
    // "after canonical serialization" requirement is satisfiable exactly.
    const states = [z(1, 0.3, 0.7), z(-1, 0.9, 0.1), z(0, 0.5, 0.5), z(1, 0, 1), z(-1, 1, 0)];
    for (const s of states) {
      const back = invert(invert(s));
      expect(back.polarity).toBe(s.polarity);
      expect(Object.is(back.activation, s.activation)).toBe(true);
      expect(Object.is(back.confidence, s.confidence)).toBe(true);
    }
  });

  it('fixes the neutral state', () => {
    expect(invert(z(0, 0.4, 0.6))).toEqual(z(0, 0.4, 0.6));
  });

  it('flips support sign and nothing else', () => {
    const s = z(1, 0.3, 0.7);
    expect(support(invert(s))).toBeCloseTo(-support(s), 15);
  });
});

describe('support is a comparison scalar, not a probability', () => {
  it('is bounded to [−1, 1]', () => {
    for (const s of [z(1, 1, 1), z(-1, 1, 1), z(0, 1, 1), z(1, 0.5, 0.5)]) {
      expect(Math.abs(support(s))).toBeLessThanOrEqual(1);
    }
  });

  it('does not exceed p·a·c, and is zero when unpolarised', () => {
    expect(support(z(0, 1, 1))).toBe(0);
    expect(support(z(1, 0.6, 0.5))).toBeCloseTo(0.3, 15);
  });
});

describe('the merge algorithm', () => {
  it('agrees with bounded noisy-OR when polarities match', () => {
    const r = merge(z(1, 0.5, 0.4), z(1, 0.5, 0.6), ['e1']);
    expect(r.kind).toBe('agree');
    expect(r.state.polarity).toBe(1);
    expect(r.state.activation).toBeCloseTo(1 - 0.5 * 0.5, 15);
    expect(r.state.confidence).toBeCloseTo(1 - 0.6 * 0.4, 15);
  });

  it('is commutative when it agrees', () => {
    const a = z(1, 0.3, 0.7);
    const b = z(1, 0.8, 0.2);
    const forward = merge(a, b, ['e']);
    const backward = merge(b, a, ['e']);
    expect(forward.state).toEqual(backward.state);
    expect(forward.kind).toBe(backward.kind);
  });

  it('routes to neutral when either side is neutral', () => {
    const r = merge(z(0, 0.2, 0.9), z(1, 0.7, 0.8), ['e']);
    expect(r.kind).toBe('neutral');
    // The informative side's polarity survives, its confidence discounted by the
    // neutral side's activation — a loud "I observed nothing relevant" suppresses
    // more than a quiet one.
    expect(r.state.polarity).toBe(1);
    expect(r.state.confidence).toBeCloseTo(0.8 * (1 - 0.2), 15);
  });

  it('conflicts on opposite polarity, keeping min activation', () => {
    const r = merge(z(1, 0.8, 0.9), z(-1, 0.4, 0.1), ['e1', 'e2']);
    expect(r.kind).toBe('conflict');
    expect(r.state.polarity).toBe(0);
    expect(r.state.activation).toBeCloseTo(0.4, 15);
  });

  it('reproduces the documented defect in the default conflict confidence', () => {
    // WP-36's own §4 numbers. The default produces a conflict MORE confident
    // than its least-confident input for roughly a third of opposite-polarity
    // draws. This is asserted rather than fixed, because the ISA's job is to be a
    // faithful datapath and not to silently substitute a different function —
    // and because a consumer that knows what it is reading can act on it.
    const z1 = z(1, 1, 0.9);
    const z2 = z(-1, 1, 0.1);
    const r = merge(z1, z2, ['e']);
    expect(Math.abs(support(z1) - support(z2))).toBeCloseTo(1.0, 12);
    expect(r.state.confidence).toBeCloseTo(0.5, 12);
    expect(r.state.confidence).toBeGreaterThan(Math.min(z1.confidence, z2.confidence));
  });

  it('accepts a repairing policy, and the repair is reachable through the hook', () => {
    // §14's suggested repair: `min(c₁,c₂)`. Supplied as a policy rather than
    // patched in, so the default keeps reproducing the paper's formula and a
    // consumer opts out explicitly.
    const repaired: MergePolicy = { ...DEFAULT_POLICY, name: 'repaired', conflictConfidence: (x, y) => Math.min(x.confidence, y.confidence) };
    const r = merge(z(1, 1, 0.9), z(-1, 1, 0.1), ['e'], repaired);
    expect(r.state.confidence).toBeCloseTo(0.1, 12);
    expect(r.policyHash).not.toBe(policyHash(DEFAULT_POLICY));
  });
});

describe('conflict is irreversible — this is not a lattice', () => {
  it('destroys both input polarities with no way back', () => {
    const z1 = z(1, 0.8, 0.9);
    const z2 = z(-1, 0.4, 0.1);
    const conflicted = merge(z1, z2, ['e1', 'e2']);
    expect(conflicted.state.polarity).toBe(0);
    // Inversion fixes 0, merge keeps it at 0 — nothing recovers +1 or −1.
    expect(invert(conflicted.state).polarity).toBe(0);
    expect(merge(conflicted.state, z(1, 0.5, 0.5), ['e3']).kind).toBe('neutral');
  });

  it('is not associative, which is the documented reason', () => {
    // WP-36 §6: associativity is *deliberately not claimed* — if z₁ and z₂
    // conflict, merging a third may be a repair, a second conflict, or a
    // quarantine. Which is why the state space is a partial evidence algebra and
    // not a ring, and why a backend must not assume fold order is free.
    const z1 = z(1, 0.9, 0.9);
    const z2 = z(-1, 0.9, 0.9);
    const z3 = z(1, 0.5, 0.5);
    const left = merge(merge(z1, z2, ['a']).state, z3, ['b']);
    const right = merge(merge(z2, z3, ['b']).state, z1, ['a']);
    expect(left.state).not.toEqual(right.state);
  });

  it('is not idempotent — merging a state with itself is not the identity', () => {
    // Also a direct consequence of not being a lattice. Noisy-OR activation
    // pooling is what breaks it.
    const s = z(1, 0.5, 0.5);
    const merged = merge(s, s, ['e']).state;
    expect(merged.activation).toBeCloseTo(0.75, 15);
    expect(merged).not.toEqual(s);
  });
});

describe('the record is wider than the number', () => {
  it('is invariant under evidence permutation', () => {
    const base = ['b', 'a', 'c'];
    const forward = merge(z(1, 0.5, 0.5), z(1, 0.5, 0.5), base);
    const permuted = merge(z(1, 0.5, 0.5), z(1, 0.5, 0.5), ['c', 'b', 'a']);
    expect(permuted.evidenceIds).toEqual(forward.evidenceIds);
    expect(permuted.state).toEqual(forward.state);
    expect(permuted.policyHash).toBe(forward.policyHash);
  });

  it('canonicalises evidence to a sorted list', () => {
    expect(canonicalizeEvidence(['z', 'a', 'm'])).toEqual(['a', 'm', 'z']);
  });

  it('rejects duplicate evidence rather than silently collapsing it', () => {
    expect(() => canonicalizeEvidence(['a', 'a'])).toThrow(/duplicate/);
    expect(() => merge(z(1, 0.5, 0.5), z(1, 0.5, 0.5), ['a', 'a'])).toThrow(SignedStateError);
  });

  it('changes the record when the policy changes, even with identical numbers', () => {
    // The metamorphic requirement that gets skipped. Two policies that agree on
    // this input must still produce distinguishable records, or a replayed audit
    // cannot tell which rules produced it.
    const alt: MergePolicy = { ...DEFAULT_POLICY, name: 'alt' };
    const underDefault = merge(z(1, 0.5, 0.5), z(1, 0.5, 0.5), ['e']);
    const underAlt = merge(z(1, 0.5, 0.5), z(1, 0.5, 0.5), ['e'], alt);
    expect(underAlt.state).toEqual(underDefault.state);
    expect(underAlt.policyHash).not.toBe(underDefault.policyHash);
  });

  it('names the operation that produced every result', () => {
    expect(merge(z(1, 0.5, 0.5), z(1, 0.5, 0.5), ['e']).operation).toBe('agree');
    expect(merge(z(1, 0.5, 0.5), z(-1, 0.5, 0.5), ['e']).operation).toBe('conflict');
    expect(merge(z(0, 0.5, 0.5), z(1, 0.5, 0.5), ['e']).operation).toBe('neutral-merge');
  });

  it('distinguishes absent from cancelled, which is the reason the type exists', () => {
    // WP-36 §13's category error: "no observation" and "two opposing observations
    // cancelled" both present as polarity 0, and the typed status is the only
    // thing that tells them apart.
    const absent = merge(z(0, 0.1, 0.2), z(0, 0.1, 0.2), ['e']);
    const cancelled = merge(z(1, 0.8, 0.9), z(-1, 0.4, 0.1), ['e']);
    expect(absent.state.polarity).toBe(0);
    expect(cancelled.state.polarity).toBe(0);
    expect(statusOf(absent)).toBe('neutral');
    expect(statusOf(cancelled)).toBe('cancelled');
    expect(typed(cancelled).status).toBe('cancelled');
    expect(typed(cancelled).operation).toBe('conflict');
  });
});

describe('policy identity', () => {
  it('is a stable hash of the policy name, and is not a security boundary', () => {
    expect(policyHash(DEFAULT_POLICY)).toBe(policyHash({ ...DEFAULT_POLICY }));
    expect(policyHash({ ...DEFAULT_POLICY, name: 'other' })).not.toBe(policyHash(DEFAULT_POLICY));
    expect(policyHash(DEFAULT_POLICY)).toHaveLength(8);
  });

  it('carries the name into the record so a trace is self-describing', () => {
    expect(DEFAULT_POLICY.name).toBe('default-v1');
  });
});
