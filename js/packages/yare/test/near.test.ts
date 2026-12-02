// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { frDist, makeReg } from '@aamt/vortex-vm';
import {
  ContainerFormatError,
  HEADER_BYTES,
  LAYER_ENTRY_BYTES,
  L_ODU_OFFSET,
  ODU_HEADER_BYTES,
  RECORD_KIND_OPAQUE,
  RECORD_KIND_YARE_BYTECODE,
  openContainer,
  packContainer,
} from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import {
  ZOOM,
  codeLayer,
  compile,
  encodeFn,
  near,
  nearLayer,
  nearLayers,
  packModule,
  radius,
  type CompiledModule,
  type Zoom,
} from '../src/index';
import { lcg } from './helpers';

/** Finding code by meaning: WP-34's metric and zoom ladder over a code layer. */

const r = compile(`module thoughts
lens technical = (thought, energy, resonance, action)
lens wisdom    = (thought, emotion, reason, action)
@tera(technical: 0.62, 0.40, 0.81, 0.30)
fn drift(a: tera<technical>, b: tera<technical>) -> tera<technical> { return geodesic(a, b, 0.15) }
@tera(technical: 0.60, 0.42, 0.80, 0.31)
fn ease(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.10, 0.90, 0.20, 0.85)
fn strain(a: tera<technical>) -> f32 { return entropy(a) }
@tera(wisdom: 0.62, 0.40, 0.81, 0.30)
fn reflect(a: tera<wisdom>) -> tera<wisdom> { return mirror(a) }
fn untagged(a: tera<technical>) -> f32 { return ri(a) }`);
if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('\n'));
const code = openContainer(packModule(r.module, nodeSha384));
const query = { v: [0.62, 0.4, 0.81, 0.3] as const, lens: 'technical' as const };

describe('near: the coarse geometric stage of code search', () => {
  it('returns the functions within a radius, nearest first, with their distance and tier', () => {
    const hits = near(code, query, 'shell');
    expect(hits.map((h) => h.name)).toEqual(['drift', 'ease']);
    expect(hits[0]!.distance).toBeLessThan(1e-6); // f32 storage of the declared point
    expect(hits[1]!.distance).toBeCloseTo(
      frDist(makeReg([0.62, 0.4, 0.81, 0.3]), makeReg([0.6, 0.42, 0.8, 0.31])),
      5,
    );
    expect(hits.every((h) => h.tier === 'declared' && h.module === 'thoughts')).toBe(true);
  });

  it('respects lenses: the same point in the wisdom lens is a different query', () => {
    expect(near(code, { ...query, lens: 'wisdom' }, 'shell').map((h) => h.name)).toEqual(['reflect']);
  });

  it('never returns an untagged function: no @tera, no place in thought-space', () => {
    expect(near(code, query, 'wide').map((h) => h.name)).not.toContain('untagged');
  });

  it('nests the zoom ladder: each level contains every level below it', () => {
    const levels: Zoom[] = ['exact', 'local', 'shell', 'region', 'wide'];
    const rnd = lcg(34);
    for (let i = 0; i < 200; i++) {
      const q = { v: [rnd(), rnd(), rnd(), rnd()] as const, lens: 'technical' as const };
      const sets = levels.map((z) => new Set(near(code, q, z).map((h) => h.name)));
      for (let k = 1; k < sets.length; k++) for (const n of sets[k - 1]!) expect(sets[k]!.has(n)).toBe(true);
    }
    expect(Object.values(ZOOM)).toEqual([...Object.values(ZOOM)].sort((a, b) => b - a));
  });

  it('accepts a raw radius, and raises on an unknown zoom name rather than falling back', () => {
    expect(radius(0.5)).toBe(0.5);
    expect(() => radius('everywhere' as Zoom)).toThrow(/unknown zoom level 'everywhere'/);
    expect(() => radius(-1)).toThrow(RangeError);
    expect(() => near(code, { v: [2, 0, 0, 0], lens: 'technical' })).toThrow(/probability coordinates/);
  });

  it('searches code and experience layers with one coordinate, and refuses non-manifold layers', () => {
    if (!r.ok) throw new Error('compile');
    const fn = r.module.functions.find((f) => f.name === 'ease')!;
    const c = openContainer(packContainer({
      layers: [
        {
          kind: 'code',
          records: [{
            kind: RECORD_KIND_YARE_BYTECODE,
            payload: encodeFn(r.module, fn),
            tera: [0.62, 0.4, 0.81, 0.3],
            lens: 'technical',
            tier: 'declared',
          }],
        },
        {
          kind: 'experience',
          records: [{
            kind: RECORD_KIND_OPAQUE,
            payload: new TextEncoder().encode('a remembered market decision'),
            tera: [0.6, 0.42, 0.8, 0.31],
            lens: 'technical',
            tier: 'declared',
          }],
        },
      ],
    }, nodeSha384));

    const hits = nearLayers(c, query, ['code', 'experience'], 'shell');
    expect(hits.map((h) => h.layer)).toEqual(['code', 'experience']);
    expect(hits[0]!.name).toBe('ease');
    expect(hits[1]!.module).toBe('experience');
    expect(nearLayer(c, 'experience', query, 'shell')).toHaveLength(1);
    expect(nearLayer(c, 'world', query, 'shell')).toEqual([]);
  });
});

/** A module of `n` functions, cloned from one compiled function, each with its own name and `@tera`. */
function bigModule(n: number, seed: number): CompiledModule {
  if (!r.ok) throw new Error('compile');
  const fn = r.module.functions.find((f) => f.name === 'ease')!;
  const rnd = lcg(seed);
  return {
    ...r.module,
    functions: Array.from({ length: n }, (_, i) =>
      i % 10 === 9
        ? { ...fn, name: `untagged_${i}`, tera: undefined }
        : {
            ...fn,
            name: `f_${i}`,
            tera: {
              lens: i % 3 === 0 ? 'wisdom' : 'technical',
              v: [rnd(), rnd(), rnd(), rnd()] as [number, number, number, number],
            },
          },
    ),
  };
}

describe('near through the Odu index (ADR-018)', () => {
  const mod = bigModule(2000, 18);
  const indexed = openContainer(packModule(mod, nodeSha384));
  const scanned = openContainer(
    packContainer({ layers: [{ ...codeLayer(mod, nodeSha384), oduIndex: false } as never] }, nodeSha384),
  );

  it('packs an index for a code layer with @tera functions; a layer packed without one scans', () => {
    expect(indexed.layer('code')!.odu).not.toBeNull();
    expect(indexed.layer('code')!.odu!.entryCount).toBe(1800);
    expect(scanned.layer('code')!.odu).toBeNull();
    expect(code.layer('code')!.odu).not.toBeNull();
  });

  it('returns exactly the scan’s hits, in the same order, for 400 random queries and radii', () => {
    const rnd = lcg(180);
    const ladder = ['exact', 'local', 'shell', 'region', 'wide'] as const;
    let total = 0;
    for (let i = 0; i < 400; i++) {
      const q = {
        v: [rnd(), rnd(), rnd(), rnd()] as const,
        lens: rnd() < 0.5 ? 'technical' : 'wisdom',
      } as const;
      // Every rung of the ladder, and raw radii between them; `wide` (every hit) only now and then.
      const zoom = i % 40 === 0 ? 'wide' : i % 4 === 0 ? ladder[(i >> 2) % 4]! : rnd() * 0.7;
      const want = near(indexed, q, zoom, { index: false });
      expect(near(indexed, q, zoom)).toEqual(want);
      expect(near(scanned, q, zoom)).toEqual(want);
      total += want.length;
    }
    expect(total).toBeGreaterThan(2000);
  });

  it('reads only the candidate cells: a local query touches a small fraction of the layer', () => {
    const odu = indexed.layer('code')!.odu!;
    const rnd = lcg(181);
    let seen = 0;
    for (let i = 0; i < 200; i++) seen += odu.candidates([rnd(), rnd(), rnd(), rnd()], ZOOM.local).length;
    expect(seen / 200 / indexed.layer('code')!.count).toBeLessThan(0.05);
  });

  it('refuses a corrupt index rather than searching with it', () => {
    const file = packModule(mod, nodeSha384).slice();
    const c = openContainer(file);
    const entry = HEADER_BYTES + c.layers.findIndex((l) => l.kind === 'code') * LAYER_ENTRY_BYTES;
    const dv = new DataView(file.buffer);
    const at = Number(dv.getBigUint64(entry + L_ODU_OFFSET, true));
    const occupied = dv.getUint32(at + 12, true);
    const positions = at + ODU_HEADER_BYTES + (occupied + 1) * 4;
    // Point the first entry at a record that is listed elsewhere in the index.
    dv.setUint32(positions, dv.getUint32(positions + 4 * (occupied > 1 ? 50 : 1), true), true);
    const bad = openContainer(file);
    expect(() => near(bad, query, 'shell')).toThrow(ContainerFormatError);
    // The records themselves are intact; only the search table is refused.
    expect(near(bad, query, 'shell', { index: false })).toEqual(near(indexed, query, 'shell'));
  });
});

describe('near through the adaptive tree (ADR-023)', () => {
  const mod = bigModule(2000, 18);
  const treed = openContainer(packModule(mod, nodeSha384, [], { treeIndex: { leafCapacity: 8 } }));
  const oduOnly = openContainer(packModule(mod, nodeSha384));
  const treeOnly = openContainer(
    packContainer(
      { layers: [{ ...codeLayer(mod, nodeSha384), oduIndex: false, treeIndex: { leafCapacity: 8 } } as never] },
      nodeSha384,
    ),
  );
  const scanned = openContainer(
    packContainer({ layers: [{ ...codeLayer(mod, nodeSha384), oduIndex: false } as never] }, nodeSha384),
  );

  it('a pack without treeIndex is the file it was; with it, the layer carries both sections', () => {
    expect(oduOnly.versionMinor).toBe(2);
    expect(oduOnly.layer('code')!.tree).toBeNull();
    expect(treed.versionMinor).toBe(3);
    expect(treed.layer('code')!.tree!.entryCount).toBe(1800);
    expect(treed.layer('code')!.odu!.entryCount).toBe(1800);
  });

  it('returns exactly the scan’s hits, in the same order, by every route, for 400 random queries and radii', () => {
    const rnd = lcg(230);
    const ladder = ['exact', 'local', 'shell', 'region', 'wide'] as const;
    let total = 0;
    for (let i = 0; i < 400; i++) {
      const q = {
        v: [rnd(), rnd(), rnd(), rnd()] as const,
        lens: rnd() < 0.5 ? 'technical' : 'wisdom',
      } as const;
      const zoom = i % 40 === 0 ? 'wide' : i % 4 === 0 ? ladder[(i >> 2) % 4]! : rnd() * 0.7;
      const want = near(scanned, q, zoom, { index: false });
      expect(near(treed, q, zoom)).toEqual(want); // default: the tree
      expect(near(treed, q, zoom, { index: 'tree' })).toEqual(want);
      expect(near(treed, q, zoom, { index: 'odu' })).toEqual(want);
      expect(near(treeOnly, q, zoom)).toEqual(want);
      expect(near(treed, q, zoom, { index: false })).toEqual(want);
      total += want.length;
    }
    expect(total).toBeGreaterThan(2000);
  });

  /** Which index `near` actually asked for candidates: the container with spies on both. */
  function route(c: ReturnType<typeof openContainer>, options?: Parameters<typeof near>[3]): string[] {
    const calls: string[] = [];
    const layer = c.layer('code')!;
    const spied = {
      ...layer,
      odu: layer.odu && {
        ...layer.odu,
        candidates: (...a: Parameters<NonNullable<typeof layer.odu>['candidates']>) => (calls.push('odu'), layer.odu!.candidates(...a)),
      },
      tree: layer.tree && {
        ...layer.tree,
        candidates: (...a: Parameters<NonNullable<typeof layer.tree>['candidates']>) => (calls.push('tree'), layer.tree!.candidates(...a)),
      },
    };
    near({ ...c, layer: () => spied }, { v: [0.5, 0.5, 0.5, 0.5], lens: 'technical' }, 'shell', options);
    return calls;
  }

  it('prefers the tree when there is one, then the Odu index, then a scan — and names a route when asked', () => {
    expect(route(treed)).toEqual(['tree']);
    expect(route(oduOnly)).toEqual(['odu']);
    expect(route(treeOnly)).toEqual(['tree']);
    expect(route(scanned)).toEqual([]);
    expect(route(treed, { index: 'odu' })).toEqual(['odu']);
    expect(route(treed, { index: 'tree' })).toEqual(['tree']);
    expect(route(treed, { index: false })).toEqual([]);
    expect(route(treed, { index: true })).toEqual(['tree']);
  });

  it('a named route the layer does not have is an error, not a silent fallback', () => {
    const q = { v: [0.5, 0.5, 0.5, 0.5] as const, lens: 'technical' } as const;
    expect(() => near(oduOnly, q, 'shell', { index: 'tree' })).toThrow(/no tree index/);
    expect(() => near(treeOnly, q, 'shell', { index: 'odu' })).toThrow(/no Odu index/);
    expect(() => near(treed, q, 'shell', { index: 'bogus' as never })).toThrow(/unknown index route/);
    // …and the unnamed default still works on a layer with neither.
    expect(() => near(scanned, q, 'shell')).not.toThrow();
  });

  it('reads only the candidate leaves: a local query touches a small fraction of the layer', () => {
    const tree = treed.layer('code')!.tree!;
    const rnd = lcg(231);
    let seen = 0;
    for (let i = 0; i < 200; i++) seen += tree.candidates([rnd(), rnd(), rnd(), rnd()], ZOOM.local).length;
    expect(seen / 200 / treed.layer('code')!.count).toBeLessThan(0.05);
  });
});
