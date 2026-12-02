// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  CONTEXT,
  RECORD_KIND_YARE_BYTECODE,
  RECORD_KIND_YARE_EMBEDDING,
  identify,
  openContainer,
  packContainer,
  u32le,
  type ManifoldRecordInput,
} from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import {
  DEFAULT_TERA_WEIGHT,
  FUSION_K,
  codeLayer,
  compile,
  cosine,
  embedModule,
  encodeEmbedding,
  encodeFn,
  functionText,
  near,
  packModule,
  search,
  type CompiledModule,
} from '../src/index';
import { fixtureEmbedder } from './fixture-embedder';
import { lcg } from './helpers';

/** `rank: 'fused'` (ADR-025): TERA rank and embedding rank together, inside the coarse gate. */

// ── a hand-built case with a known answer ───────────────────────────────────

const src = compile(`module hand
lens technical = (thought, energy, resonance, action)
@tera(technical: 0.51, 0.5, 0.5, 0.5)
fn f1(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.52, 0.5, 0.5, 0.5)
fn f2(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.53, 0.5, 0.5, 0.5)
fn f3(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.54, 0.5, 0.5, 0.5)
fn f4(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.505, 0.5, 0.5, 0.5)
fn nearest_but_unembedded(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.95, 0.05, 0.9, 0.1)
fn far_away(a: tera<technical>) -> f32 { return coherence(a) }`);
if (!src.ok) throw new Error(src.diagnostics.map((d) => d.message).join('\n'));
const hand = src.module;
const MODEL = 'hand-built';
const unit = (cosToQuery: number): Float32Array => Float32Array.of(cosToQuery, Math.sqrt(1 - cosToQuery ** 2));
const idOf = (m: CompiledModule, name: string): Uint8Array =>
  identify(nodeSha384, CONTEXT.code, [
    u32le(RECORD_KIND_YARE_BYTECODE),
    encodeFn(m, m.functions.find((f) => f.name === name)!),
  ]);
const yaem = (name: string, vector: Float32Array): ManifoldRecordInput => ({
  kind: RECORD_KIND_YARE_EMBEDDING,
  payload: encodeEmbedding({
    target: idOf(hand, name),
    modelId: MODEL,
    text: functionText('hand', hand.functions.find((f) => f.name === name)!, 'x'),
    vector,
  }),
});
// TERA order from the query: f1, f2, f3, f4. Similarity to the query (1, 0): f3 .95, f1 .90, f2 .80, f4 .10.
const sims: Record<string, number> = { f1: 0.9, f2: 0.8, f3: 0.95, f4: 0.1 };
const handContainer = openContainer(
  packContainer(
    {
      layers: [
        {
          kind: 'code',
          records: [...(codeLayer(hand, nodeSha384) as unknown as { records: ManifoldRecordInput[] }).records, ...Object.entries(sims).map(([n, s]) => yaem(n, unit(s))), yaem('far_away', unit(0.99))],
        },
      ],
    },
    nodeSha384,
  ),
);
const q = { v: [0.5, 0.5, 0.5, 0.5] as const, lens: 'technical' as const, embedding: { modelId: MODEL, vector: Float32Array.of(1, 0) } };
const base = { sha384: nodeSha384, zoom: 'shell' as const, widen: false };
const equal = { rank: 'fused' as const, teraWeight: 1 };
const names = (r: { hits: readonly { name: string }[] }): string[] => r.hits.map((h) => h.name);

describe('rank: fused, on a case with a known answer', () => {
  it('the premise: TERA orders f1 f2 f3 f4 (the unembedded one nearest), similarity orders f3 f1 f2 f4', async () => {
    expect(near(handContainer, q, 'shell').map((h) => h.name)).toEqual(['nearest_but_unembedded', 'f1', 'f2', 'f3', 'f4']);
    expect(names(await search(handContainer, q, base))).toEqual(['f3', 'f1', 'f2', 'f4', 'nearest_but_unembedded']);
  });

  it('fused (equal weights) gives an order neither signal gives alone: f1 f3 f2 f4', async () => {
    const r = await search(handContainer, q, { ...base, ...equal });
    expect(names(r).slice(0, 4)).toEqual(['f1', 'f3', 'f2', 'f4']);
  });

  it('scores are w/(60+TERA rank) + 1/(60+similarity rank) over the embedded candidates, exactly', async () => {
    const r = await search(handContainer, q, { ...base, ...equal });
    const rankPairs: Record<string, [number, number]> = { f1: [1, 2], f2: [2, 3], f3: [3, 1], f4: [4, 4] };
    for (const h of r.hits.filter((x) => x.name in rankPairs)) {
      const [t, s] = rankPairs[h.name]!;
      expect(h.score).toBeCloseTo(1 / (FUSION_K + t) + 1 / (FUSION_K + s), 15);
      expect(h.similarity).toBeCloseTo(sims[h.name]!, 6); // similarity is still reported
    }
    expect(FUSION_K).toBe(60);
  });

  it('a candidate with no embedding follows the embedded ones and has no score, as in similarity mode', async () => {
    const r = await search(handContainer, q, { ...base, ...equal, k: 10 });
    expect(names(r).at(-1)).toBe('nearest_but_unembedded');
    expect(r.hits.at(-1)!.similarity).toBeNull();
    expect(r.hits.at(-1)!.score).toBeUndefined();
    expect(r.unembedded).toBe(1);
  });

  it('stays inside the gate: the same candidates as similarity mode, however good the outsider', async () => {
    const sim = await search(handContainer, q, { ...base, k: 10 });
    const fused = await search(handContainer, q, { ...base, ...equal, k: 10 });
    expect(names(fused)).not.toContain('far_away'); // similarity .99, but outside the shell
    expect(fused.candidates).toBe(sim.candidates);
    expect([...names(fused)].sort()).toEqual([...names(sim)].sort());
    expect(fused.radius).toBe(sim.radius);
    // Open the gate and it can be returned.
    const wide = await search(handContainer, q, { ...base, zoom: 'wide', ...equal, k: 10 });
    expect(names(wide)).toContain('far_away');
  });

  it('keeps k after fusing, not before', async () => {
    const r = await search(handContainer, q, { ...base, ...equal, k: 2 });
    expect(names(r)).toEqual(['f1', 'f3']);
  });

  it('the default is unchanged: omitting rank equals rank: "similarity", and neither has scores', async () => {
    const a = await search(handContainer, q, base);
    const b = await search(handContainer, q, { ...base, rank: 'similarity' });
    expect(b).toEqual(a);
    expect(a.hits.every((h) => h.score === undefined)).toBe(true);
  });

  it('teraWeight scales the TERA term exactly; 0 is similarity alone, and the default is DEFAULT_TERA_WEIGHT', async () => {
    const zero = await search(handContainer, q, { ...base, rank: 'fused', teraWeight: 0, k: 10 });
    const sim = await search(handContainer, q, { ...base, k: 10 });
    expect(names(zero)).toEqual(names(sim)); // identical order: the TERA term vanishes
    const dflt = await search(handContainer, q, { ...base, rank: 'fused' });
    const half = await search(handContainer, q, { ...base, rank: 'fused', teraWeight: DEFAULT_TERA_WEIGHT });
    expect(dflt).toEqual(half);
    expect(DEFAULT_TERA_WEIGHT).toBe(0.5);
    const f1 = dflt.hits.find((h) => h.name === 'f1')!;
    expect(f1.score).toBeCloseTo(0.5 / 61 + 1 / 62, 15);
    // A heavy route weight reproduces the TERA order among the embedded candidates.
    const heavy = await search(handContainer, q, { ...base, rank: 'fused', teraWeight: 1000, k: 10 });
    expect(names(heavy).slice(0, 4)).toEqual(['f1', 'f2', 'f3', 'f4']);
  });

  it('refuses a weight that is negative or not finite', async () => {
    for (const bad of [-1, NaN, Infinity]) await expect(search(handContainer, q, { ...base, rank: 'fused', teraWeight: bad })).rejects.toThrow(/teraWeight/);
  });

  it('refuses an unknown rank, naming it', async () => {
    await expect(search(handContainer, q, { ...base, rank: 'bogus' as never })).rejects.toThrow(/unknown rank 'bogus'/);
  });

  it('with no embedding to fuse, it is the coarse order, unchanged', async () => {
    const r = await search(handContainer, { v: q.v, lens: 'technical' }, { ...base, rank: 'fused' });
    expect(r.stage).toBe('coarse');
    expect(names(r)).toEqual(near(handContainer, q, 'shell').map((h) => h.name).slice(0, 5));
  });
});

// ── against a reference written independently of search.ts ──────────────────

describe('rank: fused, against a reference over a generated corpus', () => {
  const N = 150;
  const rnd = lcg(77);
  const words = Array.from({ length: 60 }, (_, i) => `w${i.toString(36)}x`);
  const pick = (n: number): string[] => Array.from({ length: n }, () => words[Math.floor(rnd() * words.length)]!);
  const fns = Array.from({ length: N }, (_, i) => ({
    name: `g_${i}`,
    v: [rnd(), rnd(), rnd(), rnd()] as [number, number, number, number],
    doc: pick(6).join(' '),
  }));
  const compiled = compile(
    ['module gen', 'lens technical = (thought, energy, resonance, action)', ...fns.map((f) => `@tera(technical: ${f.v.map((x) => x.toFixed(4)).join(', ')})\nfn ${f.name}(a: tera<technical>) -> f32 { return coherence(a) }`)].join('\n'),
  );
  if (!compiled.ok) throw new Error(compiled.diagnostics.map((d) => d.message).join('\n'));
  const port = fixtureEmbedder();
  const container = (async () =>
    openContainer(
      packModule(compiled.module, nodeSha384, [], {
        embeddings: await embedModule(compiled.module, port, Object.fromEntries(fns.map((f) => [f.name, f.doc]))),
      }),
    ))();

  it('200 random queries: the same hits, in the same order, with the same scores', async () => {
    const c = await container;
    let checked = 0;
    for (let i = 0; i < 200; i++) {
      const query = { v: [rnd(), rnd(), rnd(), rnd()] as [number, number, number, number], lens: 'technical' as const, text: pick(4).join(' ') };
      const k = 1 + Math.floor(rnd() * 12);
      const zoom = (['local', 'shell', 'region', 'wide'] as const)[i % 4]!;
      const w = [1, 0.5, 0.25, 2][i % 4]!;
      const got = await search(c, query, { sha384: nodeSha384, port, k, zoom, rank: 'fused', teraWeight: w });

      // Reference: the gate is `search`'s own radius; ranks come from `near` and from cosine over stored texts.
      const gate = near(c, { v: query.v, lens: query.lens }, got.radius);
      const [qv] = await port.embed([query.text]);
      const embedded = await Promise.all(
        gate.map(async (h) => {
          const f = fns.find((x) => x.name === h.name)!;
          const [fv] = await port.embed([functionText('gen', compiled.module.functions.find((m) => m.name === h.name)!, f.doc)]);
          return { name: h.name, distance: h.distance, sim: cosine(qv!, fv!) };
        }),
      );
      const bySim = [...embedded].sort((a, b) => b.sim - a.sim || a.distance - b.distance || (a.name < b.name ? -1 : 1));
      const scored = embedded.map((e, ti) => ({ ...e, score: w / (60 + ti + 1) + 1 / (60 + bySim.findIndex((x) => x.name === e.name) + 1) }));
      scored.sort((a, b) => b.score - a.score || b.sim - a.sim || a.distance - b.distance || (a.name < b.name ? -1 : 1));
      expect(got.hits.map((h) => h.name)).toEqual(scored.slice(0, k).map((s) => s.name));
      got.hits.forEach((h, j) => expect(h.score).toBeCloseTo(scored[j]!.score, 12));
      checked += got.hits.length;
    }
    expect(checked).toBeGreaterThan(800);
  });

  it('the gate and the candidates count are exactly the similarity mode’s', async () => {
    const c = await container;
    for (let i = 0; i < 40; i++) {
      const query = { v: [rnd(), rnd(), rnd(), rnd()] as [number, number, number, number], lens: 'technical' as const, text: pick(4).join(' ') };
      const o = { sha384: nodeSha384, port, k: 5, zoom: 'local' as const };
      const a = await search(c, query, o);
      const b = await search(c, query, { ...o, rank: 'fused' });
      expect([a.radius, a.candidates, a.zoom, a.unembedded, a.modelId]).toEqual([b.radius, b.candidates, b.zoom, b.unembedded, b.modelId]);
    }
  });
});

// ── when does fusing help? Two regimes, measured (ADR-025) ───────────────────

/**
 * 120 functions, 30 topics of four siblings, fixture embedder (a lexical stand-in, not a model). TERA is either
 * `crowd` (every point near the centre, queries as noisy as the crowd: a poor route) or `topic` (points cluster by
 * topic: an informative route). The numbers the assertions rest on were measured on exactly this generation.
 */
async function regime(mode: 'crowd' | 'topic') {
  const T = 30;
  const PER = 4;
  const N = T * PER;
  const rnd = lcg(mode === 'crowd' ? 5 : 6);
  const gauss = (): number => Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-12))) * Math.cos(2 * Math.PI * rnd());
  const clamp = (x: number): number => Math.min(0.99, Math.max(0.01, x));
  const SYL = ['ka', 'lo', 'mi', 'ne', 'ru', 'sa', 'te', 'vo', 'zu', 'pe', 'qi', 'ha'];
  let n = 0;
  const word = (): string => {
    const k = n++;
    return `${SYL[k % 12]}${SYL[(k >> 4) % 12]}${SYL[(k >> 8) % 12]}x`;
  };
  const topicWords = Array.from({ length: T }, () => Array.from({ length: 8 }, word));
  const detail = Array.from({ length: 90 }, word);
  const pick = <A,>(xs: A[], k: number): A[] => {
    const p = [...xs];
    return Array.from({ length: k }, () => p.splice(Math.floor(rnd() * p.length), 1)[0]!);
  };
  const centres = Array.from({ length: T }, () => [0, 0, 0, 0].map(() => 0.15 + 0.7 * rnd()));
  const spread = mode === 'crowd' ? 0.06 : 0.03;
  type V4 = [number, number, number, number];
  const fns = Array.from({ length: N }, (_, i) => ({
    name: `c_${i}`,
    topic: i % T,
    v: (mode === 'crowd' ? [0.5, 0.5, 0.5, 0.5] : centres[i % T]!).map((c) => clamp(c + spread * gauss())) as V4,
    doc: [...pick(topicWords[i % T]!, 3), ...pick(detail, 3)].join(' '),
  }));
  const queries = fns.map((f) => ({
    target: f.name,
    v: f.v.map((x) => clamp(x + spread * gauss())) as V4,
    text: [...pick(f.doc.split(' ').slice(0, 3), 2), ...pick(detail, 2), ...pick(topicWords[(f.topic + 1) % T]!, 1)].join(' '),
  }));
  const compiled = compile(
    ['module m', 'lens technical = (thought, energy, resonance, action)', ...fns.map((f) => `@tera(technical: ${f.v.map((x) => x.toFixed(4)).join(', ')})\nfn ${f.name}(a: tera<technical>) -> f32 { return coherence(a) }`)].join('\n'),
  );
  if (!compiled.ok) throw new Error('compile');
  const port = fixtureEmbedder();
  const container = openContainer(
    packModule(compiled.module, nodeSha384, [], { embeddings: await embedModule(compiled.module, port, Object.fromEntries(fns.map((f) => [f.name, f.doc]))) }),
  );
  const recall1 = async (zoom: 'shell' | 'region', extra: { rank?: 'fused'; teraWeight?: number }): Promise<number> => {
    let hit = 0;
    for (const q of queries) {
      const r = await search(container, { v: q.v, lens: 'technical', text: q.text }, { sha384: nodeSha384, port, k: 10, zoom, ...extra });
      if (r.hits[0]?.name === q.target) hit++;
    }
    return hit / N;
  };
  const teraAlone = queries.filter((q) => near(container, { v: q.v, lens: 'technical' }, 'wide')[0]?.name === q.target).length / N;
  return { recall1, teraAlone };
}

describe('rank: fused, when it helps and when it does not (fixture embedder, 120 functions, recall@1)', () => {
  it('an informative route: fusing beats both signals alone (measured .817 at the default weight vs .692 similarity, .700 TERA)', async () => {
    const { recall1, teraAlone } = await regime('topic');
    const sim = await recall1('shell', {});
    const fused = await recall1('shell', { rank: 'fused' });
    expect(fused).toBeGreaterThan(sim + 0.08);
    expect(fused).toBeGreaterThan(teraAlone + 0.08);
  });

  it('a poor route: a small weight costs almost nothing and widens to a gain; equal weight can lose (.525 and .583 vs .542 and .433; .408)', async () => {
    const { recall1 } = await regime('crowd');
    const simShell = await recall1('shell', {});
    const simRegion = await recall1('region', {});
    expect(await recall1('shell', { rank: 'fused', teraWeight: 0.25 })).toBeGreaterThanOrEqual(simShell - 0.05);
    expect(await recall1('region', { rank: 'fused', teraWeight: 0.25 })).toBeGreaterThan(simRegion + 0.08);
    // The hazard, pinned: trusting a poor route as much as the embedding is worse than ignoring it.
    expect(await recall1('shell', { rank: 'fused', teraWeight: 1 })).toBeLessThan(simShell - 0.08);
  });

  it('teraWeight 0 reproduces similarity-only recall exactly, in both regimes', async () => {
    for (const mode of ['crowd', 'topic'] as const) {
      const { recall1 } = await regime(mode);
      expect(await recall1('shell', { rank: 'fused', teraWeight: 0 })).toBe(await recall1('shell', {}));
    }
  });
});
