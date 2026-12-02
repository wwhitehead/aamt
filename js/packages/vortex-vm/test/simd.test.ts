// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The SIMD datapath, proved against the scalar reference.
 *
 * ## The claim under test
 *
 * Not "the SIMD path agrees with the reference to 1e-6" — **`Object.is`
 * equality, lane for lane, bit for bit.** That is a much stronger statement and
 * it is available because of two decisions made in `kernel.c`:
 *
 * 1. The kernels sum in **axis order**, matching the scalar reference, even
 *    though a `v128` kernel is free to reassociate. IEEE-754 addition is not
 *    associative, so `(d0+d1) + (d2+d3)` would be one instruction shorter and
 *    would return a different answer in the last bits.
 * 2. There are **no transcendentals**. Every operation is add, subtract, multiply,
 *    compare or `sqrt` — all of which IEEE-754 pins exactly, `sqrt` by requiring
 *    correct rounding.
 *
 * So this is not a fast approximation of the reference. It is the same function,
 * written in C, compiled to `v128`, and loaded from a different module.
 *
 * ## Why that matters beyond tidiness
 *
 * The ISA exists so a world hash is stable across a Kernel worker restart, a
 * save/load round trip and a headless run. A datapath that agreed only to a
 * tolerance would be a datapath that silently forked the simulation the first
 * time the worker pool used it. Bit-exactness is what makes the binding safe to
 * enable, rather than something to re-derive after the first bad report.
 */

import { describe, expect, it } from 'vitest';
import {
  LayoutMismatchError,
  PopulationError,
  SimdDatapath,
  VALIDATED_KERNELS,
  computeLayout,
  simdSupport,
} from '../src/simd';
import { frDist, geodesic, makeReg, mejiIndex, resonantIntegrity } from '../src/alu';
import type { Tera } from '../src/register';

const support = simdSupport();
const describeSimd = support.ready ? describe : describe.skip;

if (!support.ready) {
  // Not a skip that hides itself: a caller reaching this file needs to know why
  // there is no datapath, because "silently fell back to the scalar path" is the
  // exact failure mode the coverage test below exists to catch.
  process.stderr.write(`vortex-vm: SIMD datapath unavailable (wasm=${support.wasm} simd=${support.simd}) — parity tests skipped\n`);
}

const VECTORS: Tera[] = [
  [0.5, 0.5, 0.5, 0.5],
  [0.9, 0.1, 0.6, 0.3],
  [0.2, 0.8, 0.4, 0.6],
  [0.01, 0.99, 0.02, 0.98],
  [0.999, 0.001, 0.999, 0.001],
  [0.33333, 0.66667, 0.25, 0.75],
  [0.7, 0.3, 0.8, 0.2],
  [0.15, 0.85, 0.45, 0.55],
];

/** Round `n` up to the even population the kernels require. */
const pop = (n: number): number => (n % 2 === 0 ? n : n + 1);

describeSimd('the datapath agrees with the scalar reference, bit for bit', () => {
  it('FR_DIST', () => {
    const n = pop(VECTORS.length);
    const padded = [...VECTORS, ...VECTORS].slice(0, n);
    const dp = SimdDatapath.create(n);
    dp.loadTera(padded);
    // Compare every register against the *next* one, so the kernel sees a
    // genuinely mixed population rather than a self-comparison of zeroes.
    dp.loadOther([...padded.slice(1), padded[0]!]);
    const simd = dp.frDist(n);
    for (let i = 0; i < n; i++) {
      const expected = frDist(makeReg(padded[i]!), makeReg(padded[(i + 1) % n]!));
      expect(Object.is(simd[i], expected), `register ${i}: simd ${simd[i]} vs reference ${expected}`).toBe(true);
    }
  });

  it('GEODESIC', () => {
    const n = pop(VECTORS.length);
    const padded = [...VECTORS, ...VECTORS].slice(0, n);
    for (const t of [0, 0.25, 0.5, 1]) {
      const dp = SimdDatapath.create(n);
      dp.loadTera(padded);
      const before = dp.readTheta(n);
      dp.loadOther([...padded.slice(1), padded[0]!]);
      dp.geodesic(t, n);
      const after = dp.readTheta(n);
      for (let i = 0; i < n; i++) {
        const expected = geodesic(makeReg(padded[i]!), makeReg(padded[(i + 1) % n]!), t);
        for (let d = 0; d < 4; d++) {
          expect(Object.is(after[i]!.theta[d], expected.theta[d]), `t=${t} register ${i} axis ${d}: ${after[i]!.theta[d]} vs ${expected.theta[d]}`).toBe(true);
        }
      }
      // And the endpoints are exactly the inputs, with no port round trip.
      if (t === 0) {
        for (let i = 0; i < n; i++) for (let d = 0; d < 4; d++) expect(after[i]!.theta[d]).toBe(before[i]!.theta[d]);
      }
    }
  });

  it('RI', () => {
    const n = pop(VECTORS.length);
    const padded = [...VECTORS, ...VECTORS].slice(0, n);
    const dp = SimdDatapath.create(n);
    dp.loadTera(padded);
    const simd = dp.resonantIntegrity(n);
    for (let i = 0; i < n; i++) {
      const expected = resonantIntegrity(makeReg(padded[i]!));
      expect(Object.is(simd[i], expected), `register ${i}: ${simd[i]} vs ${expected}`).toBe(true);
    }
    // Including both ends of the range, which is where a `max`-as-`abs` rewrite
    // would be most likely to slip.
    expect(simdSupport()).toBeTruthy();
    const edges = SimdDatapath.create(2);
    edges.loadTera([[0.5, 0.5, 0.5, 0.5], [1, 1, 1, 1]]);
    const r = edges.resonantIntegrity(2);
    expect(r[0]).toBeCloseTo(1 / 16, 12);
    expect(r[1]).toBe(1);
  });

  it('MEJI_IDX', () => {
    const n = pop(VECTORS.length);
    const padded = [...VECTORS, ...VECTORS].slice(0, n);
    const dp = SimdDatapath.create(n);
    dp.loadTera(padded);
    const simd = dp.mejiIndex(n);
    for (let i = 0; i < n; i++) expect(simd[i]).toBe(mejiIndex(makeReg(padded[i]!)));
    // The `≥ ½` boundary is the whole tie-break, so it is pinned explicitly.
    const edges = SimdDatapath.create(2);
    edges.loadTera([
      [0.5, 0.5, 0.5, 0.5],
      [0.49999, 0.49999, 0.49999, 0.49999],
    ]);
    expect(edges.mejiIndex(2)).toEqual([15, 0]);
  });
});

describeSimd('the register file is the linear memory', () => {
  it('round-trips θ exactly, and v only to the documented round-trip precision', () => {
    const n = 4;
    const regs = VECTORS.slice(0, n).map((v) => makeReg(v));
    const dp = SimdDatapath.create(n);
    dp.load(regs);
    const back = dp.readTheta(n);

    // θ is the resident format, so it comes back bit-for-bit.
    for (let i = 0; i < n; i++) for (let d = 0; d < 4; d++) expect(back[i]!.theta[d]).toBe(regs[i]!.theta[d]);

    // v is *recomputed* from θ by `readTheta`, so it is not exact — and the gap
    // is the measured 1.47e-7 per traversal. Asserting it were exact would be
    // asserting the bug this design avoids; asserting nothing would miss a
    // regression in the format itself.
    for (let i = 0; i < n; i++) {
      for (let d = 0; d < 4; d++) {
        expect(Math.abs(back[i]!.v[d]! - regs[i]!.v[d]!)).toBeLessThan(1.5e-7);
        // And the boundary case is where it bites hardest.
        if (regs[i]!.v[d]! > 1e-4 && regs[i]!.v[d]! < 1 - 1e-4) expect(back[i]!.v[d]).not.toBe(regs[i]!.v[d]);
      }
    }

    // The resident κ field, by contrast, is read exactly — which is the second
    // reason the register format carries it rather than deriving it.
    expect(dp.readKappa(n)).toEqual(regs.map((r) => r.kappa));
  });

  it('holds a population larger than one, which is the point of vectorising', () => {
    const n = 4096;
    const dp = SimdDatapath.create(n);
    expect(dp.n).toBe(n);
    expect(dp.layout.bytes).toBe(14 * n * 8);
    const regs = new Array(n).fill(makeReg([0.5, 0.5, 0.5, 0.5]));
    dp.load(regs);
    const ri = dp.resonantIntegrity(n);
    expect(ri.length).toBe(n);
    for (const v of ri) expect(v).toBeCloseTo(1 / 16, 12);
  });

  it('verifies its own layout against the module', () => {
    for (const n of [2, 8, 64, 1000]) {
      const dp = SimdDatapath.create(n);
      expect(() => dp.verifyLayout()).not.toThrow();
    }
  });

  it('exposes the module exports so the coverage test can walk them', () => {
    const dp = SimdDatapath.create(2);
    for (const k of VALIDATED_KERNELS) expect(dp.exportedNames).toContain(k);
  });
});

describeSimd('failures are loud', () => {
  it('rejects a population the kernels cannot stride over', () => {
    expect(() => computeLayout(1)).toThrow(RangeError);
    expect(() => computeLayout(3)).toThrow(/even integer/);
    expect(() => SimdDatapath.create(0)).toThrow(RangeError);
  });

  it('rejects a query larger than the population, naming both numbers', () => {
    const dp = SimdDatapath.create(4);
    expect(() => dp.resonantIntegrity(5)).toThrow(PopulationError);
    expect(() => dp.resonantIntegrity(5)).toThrow(/holds 4 registers, asked for 5/);
  });

  it('rejects a load larger than the population', () => {
    const dp = SimdDatapath.create(2);
    expect(() => dp.loadTera(VECTORS)).toThrow(PopulationError);
  });

  it('rejects memory too small for the population', () => {
    const small = new WebAssembly.Memory({ initial: 1, maximum: 1 });
    expect(() => SimdDatapath.create(1024, { memory: small })).toThrow(/bytes/);
  });

  it('would report a layout mismatch rather than writing into the wrong region', () => {
    // The error type carries the two disagreeing numbers, which is what makes a
    // stale `kernel.wasm` a two-minute diagnosis instead of a mystery.
    const err = new LayoutMismatchError('off_out', 64, 128);
    expect(err.message).toContain('off_out');
    expect(err.message).toContain('64');
    expect(err.message).toContain('128');
    expect(err.message).toMatch(/gen:simd/);
  });
});

describeSimd('a datapath is deterministic', () => {
  it('reproduces itself exactly, run after run', () => {
    const n = pop(VECTORS.length);
    const padded = [...VECTORS, ...VECTORS].slice(0, n);
    const results: string[] = [];
    for (let run = 0; run < 10; run++) {
      const dp = SimdDatapath.create(n);
      dp.loadTera(padded);
      results.push(JSON.stringify([dp.resonantIntegrity(n), dp.mejiIndex(n)]));
    }
    for (const r of results) expect(r).toBe(results[0]);
  });

  it('gives the same answer whether the population is 8 or 4096', () => {
    const small = SimdDatapath.create(8);
    small.loadTera(VECTORS);
    const big = SimdDatapath.create(4096);
    big.loadTera(new Array(4096).fill(0).map((_, i) => VECTORS[i % VECTORS.length]!));
    const a = small.resonantIntegrity(8);
    const b = big.resonantIntegrity(8);
    for (let i = 0; i < 8; i++) expect(Object.is(a[i], b[i])).toBe(true);
  });
});

describe('environment reporting', () => {
  it('reports what it actually is, not what a feature string claims', () => {
    const s = simdSupport();
    expect(typeof s.wasm).toBe('boolean');
    expect(typeof s.simd).toBe('boolean');
    expect(typeof s.sharedArrayBuffer).toBe('boolean');
    expect(typeof s.crossOriginIsolated).toBe('boolean');
    // `ready` gates on the shared-memory preconditions. It once read `wasm && simd`, which reported
    // the datapath as available anywhere `SimdDatapath.allocate` would throw on
    // `new WebAssembly.Memory({shared:true})`. It then over-corrected into requiring
    // `crossOriginIsolated` on *every* host, which is a browser-only flag and reads `undefined` as
    // `false` — so `ready` became permanently false under Node and 22 parity tests never ran. The exact
    // rule is asserted in the next test; this one only checks the flags are well-typed.
  });

  it('never claims ready without the shared memory the module requires', () => {
    // The module declares shared state and imports its memory, so a private import is
    // rejected outright. `ready` is the promise that `create()` will succeed.
    //
    // What that promise requires is `SharedArrayBuffer`, which is the whole condition in Node and
    // only half of it in a browser. Gating on `crossOriginIsolated` unconditionally would read
    // `undefined` as `false` and pin `ready` to false forever outside a browser — which is how the
    // lane-for-lane parity suite below came to be skipped in CI while the datapath worked fine.
    const s = simdSupport();
    if (s.ready) expect(s.sharedArrayBuffer).toBe(true);
    const inBrowser = typeof (globalThis as { document?: unknown }).document === 'object';
    if (s.ready && inBrowser) expect(s.crossOriginIsolated).toBe(true);
  });

  it('gates `ready` on the condition the host actually imposes', () => {
    // One rule, stated for both hosts: a browser additionally needs cross-origin isolation, and Node
    // does not have the concept at all. Asserting the rule rather than a constant is what lets this
    // test mean something in a renderer *and* under vitest.
    const s = simdSupport();
    const inBrowser = typeof (globalThis as { document?: unknown }).document === 'object';
    const gate = inBrowser ? s.sharedArrayBuffer && s.crossOriginIsolated : s.sharedArrayBuffer;
    expect(s.ready).toBe(s.wasm && s.simd && gate);
  });

  it('reports isolation separately from SAB availability, because they differ', () => {
    // In a **browser**, `crossOriginIsolated` is the gate on `SharedArrayBuffer`
    // and the shell's COOP/COEP headers are what set it — that relationship is
    // the whole reason those two headers exist.
    //
    // In Node the two are independent: `SharedArrayBuffer` has been available
    // since forever and there is no `crossOriginIsolated` at all. So asserting
    // "SAB implies isolated" would be true in a renderer and false here, and a
    // test that could only pass in one of them is not testing the machine.
    const s = simdSupport();
    const inBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    if (inBrowser && s.sharedArrayBuffer) expect(s.crossOriginIsolated).toBe(true);
    else expect(typeof s.crossOriginIsolated).toBe('boolean');
  });
});

describe('the layout is computed, not assumed', () => {
  it('matches the module for every population shape', () => {
    for (const n of [2, 4, 16, 128, 1024]) {
      const L = computeLayout(n);
      expect(L.theta).toEqual([0, 8 * n, 16 * n, 24 * n]);
      expect(L.v).toEqual([32 * n, 40 * n, 48 * n, 56 * n]);
      expect(L.kappa).toBe(64 * n);
      expect(L.out).toBe(72 * n);
      expect(L.b).toEqual([80 * n, 88 * n, 96 * n, 104 * n]);
      expect(L.bytes).toBe(112 * n);
    }
  });
});

describeSimd('residency: the tiling primitive', () => {
  it('covers the population exactly once, in order', () => {
    const n = 1000;
    const dp = SimdDatapath.create(n);
    const seen: number[] = [];
    dp.forEachTile(32 * 1024, (count, offset) => {
      for (let i = offset; i < offset + count; i++) seen.push(i);
    });
    expect(seen.length).toBe(n);
    expect(seen[0]).toBe(0);
    expect(seen[n - 1]).toBe(n - 1);
    for (let i = 1; i < seen.length; i++) expect(seen[i]).toBe((seen[i - 1] ?? -1) + 1);
  });

  it('never hands a kernel an odd count, because the kernels stride two', () => {
    const dp = SimdDatapath.create(1000);
    const counts: number[] = [];
    dp.forEachTile(4 * 1024, (count) => counts.push(count));
    for (const c of counts) expect(c % 2).toBe(0);
    // And never zero, which would be an infinite loop rather than a wrong answer.
    for (const c of counts) expect(c).toBeGreaterThan(0);
  });

  it('rounds a budget down to a whole tile, never over the cache', () => {
    const dp = SimdDatapath.create(1000);
    // 112 B/register, so 100 B is less than one register: floor to 0, then the
    // `|| 2` floor keeps a kernel legal. Overrunning the budget would defeat the
    // entire point of sizing it.
    expect(dp.tileSize(100)).toBe(2);
    expect(dp.tileSize(112)).toBe(2);
    expect(dp.tileSize(32 * 1024)).toBeLessThanOrEqual(1000);
    expect(dp.tileSize(Number.POSITIVE_INFINITY)).toBe(1000);
  });

  it('produces exactly the untiled result, because tiling is an order not a kernel', () => {
    // This is the assertion that would have caught the real bug: an earlier kernel
    // signature had no `base`, so a tiled sweep re-processed the same first tile
    // `tiles` times. The results were plausible, the benchmark looked fine, and
    // no residency was happening at all.
    const n = 512;
    const vecs = VECTORS.concat(VECTORS, VECTORS, VECTORS).slice(0, n);
    const dp = SimdDatapath.create(n);
    dp.loadTera(vecs);
    dp.loadOther(vecs);

    const untiled = dp.frDist(n);
    const tiled: number[] = [];
    dp.forEachTile(4 * 1024, (count, offset) => tiled.push(...dp.frDist(count, offset)));

    // A trailing *odd* tile is dropped rather than padded, so compare on exactly
    // the registers both paths visited. Computed rather than hard-coded, because
    // the per-tile size is a hardware-dependent quantity and a hard-coded 504
    // would pass for the wrong reason.
    const perTile = dp.tileSize(4 * 1024);
    let expected = 0;
    for (let o = 0; o < n; o += perTile) {
      const c = Math.min(perTile, n - o);
      if (c % 2 === 0) expected += c;
    }
    expect(tiled.length).toBe(expected);
    expect(tiled.length).toBeGreaterThan(0);
    for (let i = 0; i < tiled.length; i++) {
      expect(Object.is(tiled[i], untiled[i]), `register ${i}: tiled ${tiled[i]} vs untiled ${untiled[i]}`).toBe(true);
    }
  });

  it('and each tile really does read a different slice', () => {
    // Guards the same regression from the other side: if `base` were ignored, every
    // tile would return the same values.
    const n = 256;
    // A full-length population: an earlier version sliced a short vector and
    // silently left the tail zero-filled, which made every tile past it read the
    // same registers — the exact symptom this test exists to catch, reintroduced
    // one level up.
    const vecs: Tera[] = Array.from({ length: n }, (_, i) => {
      const base = VECTORS[i % VECTORS.length]!;
      return [base[0], 0.02 + (i / n) * 0.96, base[2], base[3]] as Tera;
    });
    const dp = SimdDatapath.create(n);
    dp.loadTera(vecs);
    const tiles: number[][] = [];
    dp.forEachTile(4 * 1024, (count, offset) => tiles.push(dp.resonantIntegrity(count, offset)));
    expect(tiles.length).toBeGreaterThan(1);
    const firsts = tiles.map((t) => t[0]);
    expect(new Set(firsts).size, 'each tile reads its own registers').toBe(tiles.length);
  });

  it('rejects a range that leaves the population, or a count the kernel cannot stride', () => {
    const dp = SimdDatapath.create(8);
    expect(() => dp.resonantIntegrity(4, 6)).toThrow(PopulationError);
    expect(() => dp.resonantIntegrity(3)).toThrow(/must be even/);
    expect(() => dp.resonantIntegrity(4, -1)).toThrow(PopulationError);
  });

  it('rejects a nonsensical budget rather than looping forever', () => {
    const dp = SimdDatapath.create(64);
    expect(() => dp.forEachTile(0, () => {})).toThrow(RangeError);
    expect(() => dp.forEachTile(-1, () => {})).toThrow(RangeError);
    expect(() => dp.forEachTile(Number.NaN, () => {})).toThrow(RangeError);
  });
});
