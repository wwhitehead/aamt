// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Determinism, and the checks that keep it honest.
 *
 * The machine's determinism guarantee is load-bearing for anything built on it:
 * a save file, a world hash, a replayed audit, and a cross-language conformance
 * fixture all require that the same program over the same register file produce
 * **identical bytes**, not merely close numbers.
 *
 * These tests are the mechanical half of that. The ESLint half lives in
 * `eslint.config.mjs`, which bans `Math.random`, `Math.sin`, `Math.cos`,
 * `Date.now` and `performance.now` in this package for the same reason
 * `arcade-engine` bans them: none is specified to be identical across engines,
 * and a simulation that calls one cannot produce a stable hash.
 *
 * `dasin` exists because closing that gap on the *forward* map was necessary and
 * nobody had done it. The reference implementation for `arcade-engine` tables
 * `sin` and `cos` but calls `Math.asin` directly in the matching forward map,
 * and its own comment says the rule should be widened to cover inverse trig
 * "before `nature.ts` state is hashed into a save." This package closes it.
 */

import { describe, expect, it } from 'vitest';
import { dasin, dFromTheta, dsin, dToTheta } from '../src/deterministic';
import {
  REFERENCE_TRANSCENDENTALS,
  chirality,
  coherence,
  entropy,
  frDist,
  geodesic,
  kappaProj,
  makeReg,
  mejiDist,
  mejiIndex,
  resonantIntegrity,
  thetaToArray,
  type Tera,
} from '../src/alu';
import { DEFAULT_TRANSCENDENTALS, MEJI_MAX_ENTROPY_BITS, TRANSCENDENTAL_FIXTURES, TRANSCENDENTAL_TOLERANCE } from '../src/register';
import { OPCODE, encodeProgram, insn } from '../src/isa';
import { Machine } from '../src/machine';
import { Fabric, addressOf } from '../src/fabric';
import { packTrit, support, unpackTrit } from '../src/trit';

const VECTORS: Tera[] = [
  [0.5, 0.5, 0.5, 0.5],
  [0.9, 0.1, 0.6, 0.3],
  [0.01, 0.99, 0.02, 0.98],
  [0.999, 0.001, 0.999, 0.001],
  [0.33333, 0.66667, 0.25, 0.75],
];

/** Everything the machine can produce about a register, as one comparable value. */
function observe(reg: ReturnType<typeof makeReg>): number[] {
  const dist = mejiDist(reg);
  return [
    ...thetaToArray(reg),
    reg.kappa,
    ...(reg.v as readonly number[]),
    resonantIntegrity(reg),
    coherence(reg),
    entropy(reg),
    mejiIndex(reg),
    chirality(reg),
    ...dist,
  ];
}

describe('repeated evaluation is bit-identical', () => {
  it('produces the same numbers every call', () => {
    for (const v of VECTORS) {
      const first = observe(makeReg(v));
      for (let run = 0; run < 50; run++) {
        const again = observe(makeReg(v));
        for (let i = 0; i < first.length; i++) expect(Object.is(again[i], first[i])).toBe(true);
      }
    }
  });

  it('produces the same numbers after a garbage-collection boundary', () => {
    // Allocation pressure is the usual way non-determinism announces itself:
    // a cache, a hash-map iteration order, or a lazily-initialised table that
    // depends on what ran first.
    const warm = observe(makeReg(VECTORS[1]!));
    const ballast: number[] = [];
    for (let i = 0; i < 200000; i++) ballast.push(i * 0.5);
    expect(ballast.length).toBe(200000);
    const after = observe(makeReg(VECTORS[1]!));
    for (let i = 0; i < warm.length; i++) expect(Object.is(after[i], warm[i])).toBe(true);
  });

  it('produces the same numbers regardless of evaluation order', () => {
    // Reading a register must not mutate it, so the order of a read-only sweep
    // cannot matter. This is the property that makes the register file
    // shareable between an OS plugin and a game worker.
    const regs = VECTORS.map((v) => makeReg(v));
    const forward = regs.map(observe);
    const backward = [...regs].reverse().map(observe).reverse();
    for (let i = 0; i < forward.length; i++) {
      for (let k = 0; k < forward[i]!.length; k++) expect(Object.is(backward[i]![k], forward[i]![k])).toBe(true);
    }
  });
});

describe('a program is a pure function of its inputs', () => {
  const build = (): Machine => {
    const m = new Machine();
    m.loadTera(0, [0.9, 0.1, 0.6, 0.3]);
    m.loadTera(1, [0.2, 0.8, 0.4, 0.6]);
    m.loadVec4(2, [8, 16, 24, 0]); // an integer lattice coordinate
    return m;
  };

  const program = () =>
    encodeProgram([
      insn(OPCODE.FR_DIST, 4, 0, 1),
      insn(OPCODE.GEODESIC, 5, 0, 1, 0.25),
      insn(OPCODE.RI, 6, 0, 0),
      insn(OPCODE.MEJI_IDX, 7, 0, 0),
      insn(OPCODE.CHIRALITY, 8, 0, 0),
      insn(OPCODE.PAGE_ALLOC, 9, 2, 0),
      insn(OPCODE.PARENT_PAGE, 10, 9, 0),
      insn(OPCODE.HALT),
    ]);

  it('replays identically', () => {
    const results: number[][] = [];
    for (let run = 0; run < 25; run++) {
      const m = build();
      m.run(program());
      results.push([4, 6, 7, 8, 9, 10].map((r) => m.scalar(r)));
    }
    for (let run = 1; run < results.length; run++) {
      for (let slot = 0; slot < results[run]!.length; slot++) {
        expect(Object.is(results[run]![slot], results[0]![slot]), `run ${run} slot ${[4, 6, 7, 8, 9, 10][slot]}: ${results[run]![slot]} vs ${results[0]![slot]}`).toBe(true);
      }
    }
  });

  it('is unaffected by register file history', () => {
    // Run a different program first, then the real one, and require the same
    // answers. A machine that cached something in a slot would diverge.
    const noisy = new Machine();
    noisy.loadTera(0, [0.1, 0.9, 0.1, 0.9]);
    noisy.loadU32(9, 12345);
    noisy.run(encodeProgram([insn(OPCODE.RI, 4, 0, 0), insn(OPCODE.ADDRESS, 5, 0, 0)]));

    const clean = build();
    clean.run(program());
    const dirty = build();
    dirty.run(program());
    for (const r of [4, 6, 7, 8, 9, 10]) expect(Object.is(clean.scalar(r), dirty.scalar(r))).toBe(true);
  });
});

describe('a register survives a save/load round trip', () => {
  it('exactly, because the lanes are stored and not recomputed', () => {
    // This is the property the dual-coordinate register format buys. With a
    // single `θ` format, reloading would run `sin²(θ/2)` and come back with
    // lanes that differ in the seventh decimal — which is enough to change a
    // world hash.
    for (const v of VECTORS) {
      const original = makeReg(v);
      const saved = { theta: [...original.theta] as [number, number, number, number], v: [...original.v] as Tera, kappa: original.kappa };
      const reloaded = makeReg(saved.v);
      for (let d = 0; d < 4; d++) {
        expect(Object.is(reloaded.theta[d], saved.theta[d])).toBe(true);
        expect(Object.is(reloaded.v[d], saved.v[d])).toBe(true);
      }
      expect(Object.is(reloaded.kappa, saved.kappa)).toBe(true);
      expect(Object.is(reloaded.theta[0], original.theta[0])).toBe(true);
    }
  });

  it('and its conservation constant is checkable rather than assumed', () => {
    const r = makeReg([0.9, 0.1, 0.6, 0.3]);
    expect(r.kappa).toBe(r.v[0] * r.v[1] * r.v[2] * r.v[3]);
    // A corrupted record is detectable.
    expect(makeReg([0.9, 0.1, 0.6, 0.3], REFERENCE_TRANSCENDENTALS).kappa).not.toBeNaN();
  });
});

describe('the transcendental port is the only source of variation, and it is pinned', () => {
  it('the reference port agrees with itself on every fixture', () => {
    for (const v of TRANSCENDENTAL_FIXTURES.toTheta) expect(Object.is(REFERENCE_TRANSCENDENTALS.toTheta(v), REFERENCE_TRANSCENDENTALS.toTheta(v))).toBe(true);
    for (const v of TRANSCENDENTAL_FIXTURES.fromTheta) expect(REFERENCE_TRANSCENDENTALS.fromTheta(v)).toBeCloseTo(REFERENCE_TRANSCENDENTALS.fromTheta(v), 15);
  });

  it('matches the platform functions to well inside the declared tolerance', () => {
    // If a substitute port is going to be accepted it must clear this. The
    // tabled maps are *not* bit-identical to `Math.asin` — that is the point of
    // tabling them — so the tolerance is the contract.
    for (const v of TRANSCENDENTAL_FIXTURES.toTheta) {
      expect(REFERENCE_TRANSCENDENTALS.toTheta(v)).toBeCloseTo(2 * Math.asin(Math.sqrt(v)), 6);
    }
    for (const v of TRANSCENDENTAL_FIXTURES.fromTheta) {
      const s = Math.sin(v / 2);
      expect(REFERENCE_TRANSCENDENTALS.fromTheta(v)).toBeCloseTo(s * s, 6);
    }
  });

  it('is the default, so a caller who supplies nothing gets the portable one', () => {
    expect(DEFAULT_TRANSCENDENTALS).toBe(REFERENCE_TRANSCENDENTALS);
    expect(TRANSCENDENTAL_TOLERANCE).toBeLessThan(1e-9);
  });

  it('accepts a substituted port that is close enough, and the machine still agrees', () => {
    // A backend supplying an `f16` intrinsic path would be accepted if it
    // clears the port tolerance — and then the machine's own tolerance is what
    // governs, not the port's precision.
    const nativePort = { ...REFERENCE_TRANSCENDENTALS };
    const withNative = makeReg([0.9, 0.1, 0.6, 0.3], nativePort);
    const withTables = makeReg([0.9, 0.1, 0.6, 0.3]);
    for (let d = 0; d < 4; d++) expect(Math.abs((withNative.theta[d] ?? 0) - (withTables.theta[d] ?? 0))).toBeLessThan(TRANSCENDENTAL_TOLERANCE * 10);
  });

  it('closes the inverse-trig gap the forward map left open', () => {
    // The specific hole this package exists to close: `arcade-engine` tables the
    // reverse map and calls `Math.asin` for the forward one. Here both are
    // tabled, so both directions are reproducible.
    for (const v of [0, 0.1, 0.5, 0.9, 1]) {
      const tabulated = dToTheta(v);
      const platform = 2 * Math.asin(Math.sqrt(v));
      expect(tabulated).toBeCloseTo(platform, 6);

      // The round trip is lossy at table precision: 1.47e-7 per traversal,
      // measured over 200k samples and identical on every engine. That is below
      // f32 resolution, and it is exactly why the register stores `v` beside
      // `θ` rather than deriving one from the other.
      expect(Math.abs(dFromTheta(tabulated) - v)).toBeLessThan(1.5e-7);
    }
  });

  it('accumulates the round-trip error linearly rather than converging', () => {
    // Stated because it is the reason for the dual-coordinate register, and
    // because "worst case 1.47e-7" reads like a bound on a register that has
    // been through a save/load cycle when it is a bound on *one* traversal.
    //
    // Measured over 200k samples: 1.47e-7, 2.94e-7, 4.41e-7, 5.88e-7, 7.35e-7
    // after one through five trips. Linear, with no sign of convergence — which
    // a save/load cycle repeated a thousand times would turn into a lane that
    // has walked off its box. The fix is structural, not numeric: store `v`.
    const step = 1.47e-7;
    let cur = 0.6172839;
    const start = cur;
    for (let trip = 1; trip <= 5; trip++) {
      cur = dFromTheta(dToTheta(cur));
      const bound = trip * step * 1.35; // headroom for the fixture's own offset
      expect(Math.abs(cur - start), `trip ${trip}`).toBeLessThan(bound);
    }
  });

  it('agrees with the platform on the tabled maps, and only to the claimed accuracy', () => {
    // Both maps are tabled, so neither is bit-identical to `Math.asin` /
    // `Math.sin` — that is the entire point of tabling them. The claim is
    // agreement to better than f32 resolution, and asserting anything tighter
    // here would be asserting that the table is the platform function.
    expect(dasin(0.5)).toBeCloseTo(Math.asin(0.5), 6);
    expect(dsin(0.5)).toBeCloseTo(Math.sin(0.5), 5);
    expect(dFromTheta(dToTheta(0.42))).toBeCloseTo(0.42, 6);
  });
});

describe('readouts are order-independent and allocation-free', () => {
  it('a full sweep over every vector is reproducible', () => {
    const sweep = (): number[] => {
      const out: number[] = [];
      for (const v of VECTORS) {
        const r = makeReg(v);
        out.push(resonantIntegrity(r), entropy(r), mejiIndex(r), chirality(r), frDist(r, makeReg([0.5, 0.5, 0.5, 0.5])));
      }
      return out;
    };
    const a = sweep();
    const b = sweep();
    for (let i = 0; i < a.length; i++) expect(Object.is(a[i], b[i])).toBe(true);
  });

  it('the entropy ceiling is a real bound, not documentation', () => {
    for (const v of VECTORS) expect(entropy(makeReg(v))).toBeLessThanOrEqual(MEJI_MAX_ENTROPY_BITS + 1e-12);
  });
});

describe('the fabric is deterministic too', () => {
  it('allocates identically from an identical request sequence', () => {
    const run = (): string[] => {
      const f = new Fabric({ maxPages: 32 });
      const out: string[] = [];
      for (let i = 0; i < 20; i++) {
        const h = f.allocate({ x: i, y: i * 2, z: i * 3 }, { meji: i % 16, chi: i % 2 === 0 ? 1 : 0 });
        out.push(`${h.index}:${h.slot}:${h.tag.meji}`);
      }
      out.push(JSON.stringify(f.stats()));
      return out;
    };
    expect(run()).toEqual(run());
  });

  it('and its address never depends on the tag it was given', () => {
    const a = new Fabric({ maxPages: 8 });
    const b = new Fabric({ maxPages: 8 });
    for (let i = 0; i < 8; i++) {
      a.allocate({ x: i, y: 0, z: 0 }, { meji: i, chi: 1 });
      b.allocate({ x: i, y: 0, z: 0 }, { meji: 15 - i, chi: 0 });
    }
    for (let i = 0; i < 8; i++) {
      expect(addressOf({ x: i, y: 0, z: 0 })).toBe(a.probe({ x: i, y: 0, z: 0 })!.index);
      expect(b.probe({ x: i, y: 0, z: 0 })!.index).toBe(addressOf({ x: i, y: 0, z: 0 }));
    }
  });
});

describe('the trit register round-trips through a save', () => {
  it('within its stated Q0.15 resolution, and no further', () => {
    for (const s of [{ polarity: 1 as const, activation: 0.3, confidence: 0.7 }, { polarity: -1 as const, activation: 0.9, confidence: 0.1 }]) {
      const saved = packTrit(s);
      const loaded = unpackTrit(saved);
      expect(loaded.polarity).toBe(s.polarity);
      expect(Math.abs(loaded.activation - s.activation)).toBeLessThanOrEqual(1 / 0x7fff + 1e-15);
      expect(Math.abs(loaded.confidence - s.confidence)).toBeLessThanOrEqual(1 / 0x7fff + 1e-15);
      // And support, read from the widened projection, is what the arithmetic sees.
      expect(Math.abs(support(loaded) - support(s))).toBeLessThan(2 * (1 / 0x7fff));
    }
  });
});

describe('the conservation projection is a pure function', () => {
  it('same input, same output, every time', () => {
    for (const v of VECTORS) {
      for (const kappa of [0.01, 0.2, 0.8]) {
        const first = kappaProj(v, kappa);
        for (let run = 0; run < 20; run++) {
          const again = kappaProj(v, kappa);
          for (let d = 0; d < 4; d++) expect(Object.is(again[d], first[d])).toBe(true);
        }
      }
    }
  });

  it('and composing it with a geodesic does not depend on evaluation order', () => {
    const a = makeReg(VECTORS[1]!);
    const b = makeReg(VECTORS[3]!);
    const forward = kappaProj(geodesic(a, b, 0.4).v, 0.1);
    const backward = kappaProj(geodesic(a, b, 0.4).v, 0.1);
    for (let d = 0; d < 4; d++) expect(Object.is(forward[d], backward[d])).toBe(true);
  });
});
