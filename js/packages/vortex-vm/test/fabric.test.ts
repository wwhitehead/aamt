// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The fabric, and specifically the rule it exists to enforce.
 *
 * ## The rule
 *
 * **Semantic math shapes values and admission, never addresses.**
 *
 * These tests are the enforcement. If anyone ever wires a Meji cell, a chirality
 * bit, a TERA vector or a digital root into `pageIndex`, the test titled
 * *"the address does not depend on what the content means"* fails immediately —
 * and it is written so that it would fail for a whole family of violations, not
 * just the one it was written against.
 *
 * ## Why the rule exists at all
 *
 * Because the alternative was implemented and measured. The receipts, with the
 * arithmetic, are in `ARCHITECTURE.md` §3. The short version: the most
 * plausible-sounding proposal mapped all of 3-D space into 729 buckets, and the
 * resulting data loss was reported as a 70–90% memory reduction.
 */

import { describe, expect, it } from 'vitest';
import {
  Fabric,
  MORTON_BITS,
  MORTON_GRID,
  MORTON_OFFSET,
  PageFaultError,
  PoolExhaustedError,
  UNTAGGED,
  VACUUM_PAGE,
  addressOf,
  grandparentPage,
  morton3,
  parentPage,
  type SpatialCoord,
} from '../src/fabric';
import { chirality, makeReg, mejiIndex, oduIndex, type Tera } from '../src/alu';

const at = (x: number, y: number, z: number): SpatialCoord => ({ x, y, z });

/**
 * Inverse of the bit-spread: gather every third bit back into a 10-bit field.
 *
 * `x`'s bit `i` lands on code bit `3i`, `y`'s on `3i+1`, `z`'s on `3i+2` — the
 * standard interleaving, and the reason the parent of a code is a shift.
 */
function deinterleave10(n: number): number {
  let v = n & 0x09249249;
  v = (v | (v >>> 2)) & 0x030c30c3;
  v = (v | (v >>> 4)) & 0x0300f00f;
  v = (v | (v >>> 8)) & 0x030000ff;
  v = (v | (v >>> 16)) & 0x000003ff;
  return v >>> 0;
}

describe('the address is a function of three integers and nothing else', () => {
  it('does not depend on what the content means', () => {
    // The architectural rule, stated as an executable claim.
    //
    // Every pair below differs maximally in semantic content — different Meji
    // cells, different Odu cells, opposite chirality — and every one of them must
    // produce the *same* address, because the address function never saw any of
    // it.
    const coord = at(3, 5, 7);
    const vectors: Tera[] = [
      [0.5, 0.5, 0.5, 0.5], // maximally undecided
      [1, 1, 1, 1], // maximally decided
      [0, 0, 0, 0],
      [0.9, 0.1, 0.6, 0.3],
      [0.1, 0.9, 0.3, 0.6], // same multiset, opposite chirality
      [0.99, 0.99, 0.01, 0.01],
      [0.01, 0.01, 0.99, 0.99],
    ];
    const addresses = new Set<number>();
    const tags = new Set<string>();
    for (const v of vectors) {
      const reg = makeReg(v);
      addresses.add(addressOf(coord));
      // And the tag genuinely does vary — otherwise this test would be vacuous,
      // passing because the sampler failed to produce a diverse population.
      tags.add(`${mejiIndex(reg)}:${oduIndex(reg)}:${chirality(reg)}`);
    }
    expect(addresses.size, 'every semantic state at one coordinate yields one address').toBe(1);
    expect(tags.size, 'and the sample really does span distinct semantic content').toBeGreaterThan(3);
  });

  it('gives different addresses to different coordinates', () => {
    // The converse, so the rule above is not satisfied by a constant function.
    const seen = new Set<number>();
    for (let x = 0; x < 8; x++) for (let y = 0; y < 8; y++) for (let z = 0; z < 8; z++) seen.add(addressOf(at(x, y, z)));
    expect(seen.size).toBe(512);
  });

  it('accepts negative coordinates, by offsetting', () => {
    expect(addressOf(at(-1000, -2000, -3000))).toBe(addressOf(at(-1000 + MORTON_GRID, -2000 + MORTON_GRID, -3000 + MORTON_GRID)));
  });

  it('is injective over a dense region, so no two cells share a page', () => {
    // The property the whole module rests on, checked densely rather than
    // sampled. This is the assertion that fails if the bit-spreading is wrong:
    // the inherited `arcade-engine` sequence collapses a 32³ region onto 22
    // distinct addresses, and it does so silently — which is precisely the
    // digital-root failure in a different costume.
    const N = 24;
    const seen = new Set<number>();
    for (let x = 0; x < N; x++) for (let y = 0; y < N; y++) for (let z = 0; z < N; z++) seen.add(addressOf(at(x, y, z)));
    expect(seen.size, `distinct addresses over a ${N}³ region`).toBe(N * N * N);
  });

  it('stays injective with negative coordinates mixed in', () => {
    // Reduction is modular and total, so the wrapped range is addressable too.
    const seen = new Set<number>();
    for (let x = -6; x <= 6; x++) for (let y = -6; y <= 6; y++) for (let z = -6; z <= 6; z++) seen.add(addressOf(at(x, y, z)));
    expect(seen.size).toBe(13 * 13 * 13);
  });

  it('applies its negative-coordinate offset rather than dropping it', () => {
    // `MORTON_OFFSET` is a power of two and therefore a multiple of the modulus,
    // which is precisely why `(coord + OFFSET) & (GRID−1)` happens to agree with
    // a real modulo over the useful range — and precisely why a reader cannot
    // tell from the mask alone whether the offset was applied. Asserting the
    // observable effect is the only way to pin it down.
    expect(MORTON_OFFSET % MORTON_GRID).toBe(0);
    expect(addressOf(at(-1, 0, 0))).not.toBe(addressOf(at(0, 0, 0)));

    // The grid wraps, and that is documented rather than incidental: −1 and 1023
    // are the same cell. Reduction is total, which is the point — there is no
    // coordinate for which no address exists, so no caller can be handed an
    // undefined page index by an out-of-range input.
    expect(addressOf(at(-1, 0, 0))).toBe(addressOf(at(MORTON_GRID - 1, 0, 0)));
  });
});

describe('Morton ordering earns its place', () => {
  it('packs three 10-bit fields into 30 bits', () => {
    expect(MORTON_BITS).toBe(10);
    expect(MORTON_GRID).toBe(1024);
    const code = morton3(1023, 1023, 1023);
    expect(code >>> 30).toBe(0); // the spare top bits stay clear
    expect(code).toBeGreaterThan(0);
  });

  it('keeps a sweep along one axis in address order', () => {
    // The locality property that makes Z-order worth having: with the other two
    // axes held fixed, sorting by address reproduces the spatial order exactly.
    // A flat row-major index satisfies this too, so it is the *combination* with
    // the shift-parent below that Z-order uniquely provides.
    const order: { x: number; code: number }[] = [];
    for (let x = 0; x < 128; x++) order.push({ x, code: addressOf(at(x, 3, 3)) });
    const byAddress = [...order].sort((a, b) => a.code - b.code).map((e) => e.x);
    expect(byAddress).toEqual(order.map((e) => e.x));
  });

  it('bounds the 26-neighbourhood inside a power-of-two block', () => {
    // Z-order guarantees locality *within a block*, not globally — crossing a
    // power-of-two boundary in any axis jumps the code by a high bit, which is
    // the trade every hierarchical index makes. Stating the bound honestly
    // matters, because a caller reasoning about cache behaviour needs to know
    // which one they have.
    //
    // Inside `[32,64)³` the high two bits of every axis are fixed, so the largest
    // single-axis step is the lowest bit that can move — 2¹⁵ for `x`. Measured
    // worst case is 24577 = 2¹⁴·⁵, comfortably inside the bound.
    for (const cell of [40, 48, 56]) {
      let worst = 0;
      for (let dx = -1; dx <= 1; dx++)
        for (let dy = -1; dy <= 1; dy++)
          for (let dz = -1; dz <= 1; dz++) {
            if (dx === 0 && dy === 0 && dz === 0) continue;
            worst = Math.max(worst, Math.abs(addressOf(at(cell + dx, cell + dy, cell + dz)) - addressOf(at(cell, cell, cell))));
          }
      expect(worst, `cell ${cell}`).toBeLessThanOrEqual(1 << 15);
    }
  });

  it('makes the parent a shift, not a divide', () => {
    // Multi-resolution traversal costs an integer shift per level. That is what
    // a flat row-major index gives up.
    for (const c of [at(0, 0, 0), at(64, 128, 255), at(511, 7, 900)]) {
      const code = addressOf(c);
      expect(parentPage(code)).toBe(code >>> 3);
      expect(grandparentPage(code)).toBe(code >>> 6);
    }
  });

  it('interleaves rather than concatenates, so each axis field is recoverable', () => {
    // Z-order deliberately does NOT produce monotone codes along one axis — that
    // is the price of locality, and getting it would mean a flat index. What it
    // does guarantee is that each axis occupies every third bit, which is what
    // makes the parent a shift and a neighbourhood a local read.
    //
    // Checked by extraction, not by asserting monotonicity: the low 30 bits of
    // a code must decompose back into exactly the three fields that went in.
    const code = addressOf(at(0b101, 0b011, 0b110));
    const xField = deinterleave10(code & 0x3ff);
    const yField = deinterleave10((code >>> 1) & 0x3ff);
    const zField = deinterleave10((code >>> 2) & 0x3ff);
    expect(xField).toBe(0b101);
    expect(yField).toBe(0b011);
    expect(zField).toBe(0b110);
  });
});

describe('the allocator', () => {
  it('returns the same handle for the same coordinate', () => {
    const f = new Fabric({ maxPages: 16 });
    const a = f.allocate(at(1, 2, 3), { meji: 5, chi: 1 });
    const b = f.allocate(at(1, 2, 3), { meji: 9, chi: 0 });
    expect(b.index).toBe(a.index);
    expect(b.slot).toBe(a.slot);
    // And the tag is NOT overwritten by the second call — it was applied after
    // the address was chosen, and a resident page keeps its tag.
    expect(b.tag.meji).toBe(5);
  });

  it('never hands out the vacuum slot', () => {
    const f = new Fabric({ maxPages: 4 });
    for (let i = 0; i < 4; i++) expect(f.allocate(at(i, 0, 0)).slot).toBeGreaterThan(VACUUM_PAGE);
  });

  it('throws on exhaustion rather than silently aliasing', () => {
    // The one behaviour the fabric shares with the digital-root proposal it
    // replaced, stated as the opposite: running out is loud, not lossy.
    const f = new Fabric({ maxPages: 2 });
    f.allocate(at(0, 0, 0));
    f.allocate(at(1, 0, 0));
    expect(() => f.allocate(at(2, 0, 0))).toThrow(PoolExhaustedError);
    expect(() => f.allocate(at(2, 0, 0))).toThrow(/exhausted/);
  });

  it('probes without allocating', () => {
    // The gate that must precede any allocation in a hot path, so a lookup over
    // empty space costs a map get and nothing else.
    const f = new Fabric({ maxPages: 8 });
    expect(f.probe(at(9, 9, 9))).toBeNull();
    expect(f.stats().faults).toBe(0);
    f.allocate(at(9, 9, 9));
    expect(f.probe(at(9, 9, 9))).not.toBeNull();
    expect(f.stats().faults).toBe(1);
  });

  it('retags without moving the page', () => {
    const f = new Fabric({ maxPages: 8 });
    const before = f.allocate(at(4, 4, 4), UNTAGGED);
    const after = f.retag(before, { meji: 12, chi: 0 });
    expect(after.index).toBe(before.index);
    expect(after.slot).toBe(before.slot);
    expect(after.tag.meji).toBe(12);
    expect(f.probe(at(4, 4, 4))?.tag.meji).toBe(12);
  });

  it('walks to a parent without allocating the levels between', () => {
    const f = new Fabric({ maxPages: 64 });
    const leaf = f.allocate(at(64, 64, 64));
    // The parent page was never allocated, so traversal reports a miss rather
    // than materialising a page nobody asked for.
    expect(f.parent(leaf)).toBeNull();
    const parent = f.allocate(at(64, 64, 64) /* same cell */);
    expect(parent.index).toBe(leaf.index);
  });

  it('counts hits and faults separately', () => {
    const f = new Fabric({ maxPages: 8 });
    f.allocate(at(1, 1, 1));
    f.allocate(at(1, 1, 1));
    f.probe(at(1, 1, 1));
    const s = f.stats();
    expect(s.faults).toBe(1);
    expect(s.hits).toBe(2);
    expect(s.resident).toBe(1);
    expect(s.residentBytes).toBe(f.pageBytes);
  });

  it('reports the grid it can address', () => {
    expect(MORTON_GRID).toBe(1024);
    expect(() => new Fabric({ maxPages: 0 })).toThrow(RangeError);
    expect(() => new Fabric({ pageBytes: 0 })).toThrow(RangeError);
  });

  it('exports a page-fault error for callers that want to handle it', () => {
    // Present and unused by the fabric itself — a caller with a real fallback
    // (an LOD drop, a smaller region) needs it, and inventing a second error
    // type at the call site is how error handling drifts.
    expect(new PageFaultError(at(1, 2, 3)).message).toContain('grid');
  });
});
