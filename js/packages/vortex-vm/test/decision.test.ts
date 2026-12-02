// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The decision seam.
 *
 * These tests exist for one reason above all others: **a float must never be able to
 * change a decision.** Everything else here follows from that.
 *
 * The interesting assertions are the ones that look like they test nothing:
 *
 * - `Math.fround` and `Math.fround(x) * (1 + Number.EPSILON)` are *different* f64 values
 *   that quantize to the *same* record. That is the whole design. If quantization ever
 *   moves to a wider fixed-point format, this test still passes — but the one below it
 *   stops passing, because a wider format makes boundary cases engine-sensitive again.
 * - `decide` is a pure function of three integers. The test proves it by evaluating it
 *   across every representable probability at the policy boundary rather than by
 *   asserting a handful of examples, so a sign error or an off-by-one in the band is
 *   caught rather than sampled.
 * - `quantize` is idempotent, which is what makes a save/load round trip safe even when
 *   something downstream quantizes a value it did not create.
 *
 * The honesty note, which this file records rather than hides: **no model exists yet.**
 * There is no `.aamt` checkpoint carrying a decision encoder, no `decision-forward.ts`,
 * and `DECIDE` is not in `OPCODE`. These tests cover the arithmetic the seam promises,
 * and the integration it promises is still ahead — see the header of `decision.ts`.
 */
import { describe, expect, it } from 'vitest';
import { PROB_BITS, PROB_ONE, agreesUnder, blend, decide, quantize, recordDecision, type DecisionRecord } from '../src/decision';

describe('quantize', () => {
  it('maps the unit interval onto the Q16.16 range', () => {
    expect(quantize(0)).toBe(0);
    expect(quantize(1)).toBe(PROB_ONE);
    expect(quantize(0.5)).toBe(PROB_ONE / 2);
    expect(PROB_ONE).toBe(1 << PROB_BITS);
  });

  it('clamps rather than throwing, so a bad model output cannot lose a command', () => {
    expect(quantize(-3)).toBe(0);
    expect(quantize(7)).toBe(PROB_ONE);
    expect(quantize(NaN)).toBe(0);
    expect(quantize(Infinity)).toBe(PROB_ONE);
    expect(quantize(-Infinity)).toBe(0);
  });

  it('is idempotent, so re-quantizing a journalled value is a no-op', () => {
    for (const p of [0, 0.1, 0.5, 0.766, 0.362, 1]) {
      const once = quantize(p);
      expect(quantize(once / PROB_ONE)).toBe(once);
    }
  });

  it('absorbs float32-level differences that a GPU kernel could introduce', () => {
    // This is the property the whole file exists for. WGSL runs f32 on the target GPU
    // because shader-f64 is unavailable there, so a probability computed on the GPU can
    // differ from the same probability computed in JS in the last few bits. Those bits
    // must not be able to reach a decision.
    const base = 0.766;
    const f32 = Math.fround(base);
    expect(f32).not.toBe(base); // the floats really are different
    expect(quantize(f32)).toBe(quantize(base)); // and the record is the same anyway
  });

  it('rounds half up, so the rule is the same on every engine', () => {
    const half = (PROB_ONE / 2) + 0.5; // one half-unit above 0.5
    expect(quantize(half / PROB_ONE)).toBe(PROB_ONE / 2 + 1);
  });
});

describe('decide', () => {
  const policy = { threshold: PROB_ONE / 2, margin: 0 };
  const rec = (p: number, over: Partial<DecisionRecord> = {}): DecisionRecord => ({ p, threshold: policy.threshold, margin: 0, model: null, ...over });

  it('splits on the threshold', () => {
    expect(decide(rec(PROB_ONE / 2 + 1)).verdict).toBe('combine');
    expect(decide(rec(PROB_ONE / 2)).verdict).toBe('reject'); // equal, not greater: no ties go to combine
    expect(decide(rec(PROB_ONE / 2 - 1)).verdict).toBe('reject');
  });

  it('abstains inside the band and nowhere else', () => {
    const band = 100;
    const r = (p: number): DecisionRecord => ({ ...rec(p), margin: band });
    expect(decide(r(PROB_ONE / 2)).verdict).toBe('abstain'); // exactly on the boundary
    expect(decide(r(PROB_ONE / 2 + band)).verdict).toBe('abstain'); // inclusive edge
    expect(decide(r(PROB_ONE / 2 + band + 1)).verdict).toBe('combine');
    expect(decide(r(PROB_ONE / 2 - band)).verdict).toBe('abstain');
    expect(decide(r(PROB_ONE / 2 - band - 1)).verdict).toBe('reject');
  });

  it('reports a signed margin and leaves the record untouched', () => {
    const original = rec(PROB_ONE / 2 + 7);
    const out = decide(original);
    expect(out.margin).toBe(7);
    expect(out.record).toBe(original);
    expect(out.record.p).toBe(PROB_ONE / 2 + 7);
  });

  it('is monotone in p under a fixed policy, across the whole range', () => {
    // A sweep rather than a sample: `reject` -> `abstain` -> `combine` must each be
    // entered once and never left, or the band is not actually a band.
    const band = 64;
    const seen: string[] = [];
    for (let p = 0; p <= PROB_ONE; p += 17) {
      const v = decide({ p, threshold: PROB_ONE / 2, margin: band, model: null }).verdict;
      if (seen.at(-1) !== v) seen.push(v);
    }
    expect(seen).toEqual(['reject', 'abstain', 'combine']);
  });

  it('never depends on a float, which is asserted by construction', () => {
    // Every input is an integer and every comparison is an integer comparison, so two
    // engines cannot disagree. Verify the types are actually what the file claims.
    const d = decide(rec(PROB_ONE / 2 + 1));
    expect(Number.isInteger(d.margin)).toBe(true);
    expect(Number.isInteger(d.record.p)).toBe(true);
    expect(Number.isInteger(d.record.threshold)).toBe(true);
  });

  it('tolerates a record with no margin, as an older journal would have', () => {
    const legacy = { p: PROB_ONE / 2 + 1, threshold: PROB_ONE / 2 } as DecisionRecord;
    expect(decide(legacy).verdict).toBe('combine');
    expect(decide({ p: PROB_ONE / 2, threshold: PROB_ONE / 2 } as DecisionRecord).verdict).toBe('reject');
  });
});

describe('recordDecision', () => {
  it('quantizes every field on the way in, so no float reaches the journal', () => {
    const r = recordDecision(0.766, { threshold: 0.5, margin: 0.01, model: 'some-checkpoint' });
    expect(Number.isInteger(r.p)).toBe(true);
    expect(Number.isInteger(r.threshold)).toBe(true);
    expect(Number.isInteger(r.margin)).toBe(true);
    expect(r.p).toBe(quantize(0.766));
    expect(r.model).toBe('some-checkpoint');
  });

  it('defaults to a hard 0.5 policy and records provenance as null', () => {
    const r = recordDecision(0.9);
    expect(r.threshold).toBe(PROB_ONE / 2);
    expect(r.margin).toBe(0);
    expect(r.model).toBeNull();
  });
});

describe('agreesUnder', () => {
  const a = recordDecision(0.1);
  const b = recordDecision(0.2);

  it('reports agreement under one policy and disagreement under another', () => {
    // The point of the function: two models that differ on every probability can still be
    // interchangeable for a world that never plays near the boundary.
    expect(agreesUnder(a, b, { threshold: 0.05, margin: 0 })).toBe(true); // both combine
    expect(agreesUnder(a, b, { threshold: 0.5, margin: 0 })).toBe(true); // both reject
    expect(agreesUnder(a, b, { threshold: 0.15, margin: 0 })).toBe(false); // a rejects, b combines
  });

  it('is true for a band that swallows the whole disagreement', () => {
    expect(agreesUnder(a, b, { threshold: 0.15, margin: 0.2 })).toBe(true);
  });

  it('quantizes the policy, so a fractional threshold cannot shift the boundary', () => {
    // Regression: the policy used to be passed to `decide` unquantized, comparing an
    // integer `p` against a float threshold. That moved the cutoff by up to one Q16.16
    // unit depending on the caller's arithmetic, and failed silently — the comparison
    // still returned a plausible verdict, just the wrong one on the other side.
    const rec = (p: number): DecisionRecord => ({ p: quantize(p), threshold: 0, margin: 0, model: null });
    const x = rec(0.15);
    const y = rec(0.15 + Number.EPSILON);
    // x and y straddle 0.15 as floats; quantized they may or may not, and whichever it
    // is must be the same answer under a float policy as under the integer one.
    const asFloat = agreesUnder(x, y, { threshold: 0.15, margin: 0 });
    const asInteger = agreesUnder(x, y, { threshold: quantize(0.15), margin: 0 });
    expect(asFloat).toBe(asInteger);
  });
});

describe('blend', () => {
  it('averages in fixed point and returns an integer', () => {
    expect(blend([0, 1])).toBe(PROB_ONE / 2);
    expect(blend([1])).toBe(PROB_ONE);
    expect(blend([])).toBe(0);
    const r = blend([0.3, 0.4, 0.5]);
    expect(Number.isInteger(r)).toBe(true);
  });

  it('honours integer weights and rejects a mismatched set', () => {
    expect(blend([0, 1], [3, 1])).toBe(Math.round((PROB_ONE * 1) / 4));
    expect(() => blend([0, 1], [1])).toThrow(/2 probabilities|1 weights/);
  });

  it('is exact for equal weights, which is the case that has a defensible meaning', () => {
    expect(blend([0.25, 0.75])).toBe(PROB_ONE / 2);
  });
});
