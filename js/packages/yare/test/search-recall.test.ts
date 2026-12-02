// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { openContainer, type Container } from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import { compile, embedModule, near, packModule, search, type Zoom } from '../src/index';
import { fixtureEmbedder } from './fixture-embedder';
import { lcg } from './helpers';

/**
 * Recall@k of coarse-only versus coarse + fine search, on a synthetic corpus with one
 * known relevant function per query.
 *
 * THIS IS A FIXTURE MEASUREMENT, NOT A MODEL CLAIM. The fine stage uses the hashed
 * bag-of-tokens test embedder, and the corpus is built so that it works: each query
 * shares words with its target's description. The numbers show that the two stages
 * compose as designed (the gate, the widening, the re-rank, and the ceiling the
 * gate imposes). They say nothing about how a BeyondSight embedder would do on real code.
 *
 * The corpus is also built so that TERA is weak, as WP-20 measured it: every function's
 * declared point is crowded into one region (as a text-derived coordinate would be),
 * and each query's point is its target's point plus noise of the same order as the crowd.
 */

const N = 256;
const TOPICS = 16;
const CROWD = 0.06; // spread of declared points around the centre, per axis in v
const NOISE = 0.06; // query point noise, per axis in v: as large as the crowd, so TERA is weak

const rnd = lcg(2021);
const gauss = (): number => {
  const u = Math.max(rnd(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd());
};
const clamp = (x: number): number => Math.min(0.99, Math.max(0.01, x));
const SYL = ['ka', 'lo', 'mi', 'ne', 'ru', 'sa', 'te', 'vo', 'zu', 'pe', 'qi', 'ha', 'jo', 'wu', 'ye', 'bi'];
let wordSeq = 0;
const word = (): string => {
  const n = wordSeq++;
  return `${SYL[n % 16]}${SYL[(n >> 4) % 16]}${SYL[(n >> 8) % 16]}x`;
};
const topicWords = Array.from({ length: TOPICS }, () => Array.from({ length: 10 }, word));
const detailWords = Array.from({ length: 80 }, word);
const genericWords = Array.from({ length: 60 }, word);
const pick = <T>(xs: readonly T[], n: number): T[] => {
  const pool = [...xs];
  const out: T[] = [];
  for (let i = 0; i < n; i++) out.push(pool.splice(Math.floor(rnd() * pool.length), 1)[0]!);
  return out;
};

interface Fn {
  readonly name: string;
  readonly v: [number, number, number, number];
  readonly topic: string[];
  readonly detail: string[];
}
const fns: Fn[] = Array.from({ length: N }, (_, i) => ({
  name: `code_${i}`,
  v: [0, 0, 0, 0].map(() => clamp(0.5 + CROWD * gauss())) as [number, number, number, number],
  topic: pick(topicWords[i % TOPICS]!, 3),
  detail: pick(detailWords, 3),
}));
const docs = Object.fromEntries(
  fns.map((f) => [f.name, [...f.topic, ...f.detail, ...pick(genericWords, 2)].join(' ')]),
);
const queries = fns.map((f) => ({
  target: f.name,
  v: f.v.map((x) => clamp(x + NOISE * gauss())) as [number, number, number, number],
  // Two of the target's three topic words, one of its details, two generic words, and one
  // word from another topic: siblings in the same topic share most of this.
  text: [
    ...pick(f.topic, 2),
    ...pick(f.detail, 1),
    ...pick(genericWords, 2),
    ...pick(topicWords[(Number(f.name.slice(5)) + 1) % TOPICS]!, 1),
  ].join(' '),
}));

const source = [
  'module corpus',
  'lens technical = (thought, energy, resonance, action)',
  ...fns.map(
    (f) =>
      `@tera(technical: ${f.v.map((x) => x.toFixed(4)).join(', ')})\nfn ${f.name}(a: tera<technical>) -> f32 { return coherence(a) }`,
  ),
].join('\n');
const compiled = compile(source);
if (!compiled.ok) throw new Error(compiled.diagnostics.map((d) => d.message).join('\n'));
const port = fixtureEmbedder();
const container: Container = openContainer(
  packModule(compiled.module, nodeSha384, [], { embeddings: await embedModule(compiled.module, port, docs) }),
);

const K = 10;
interface Row {
  readonly recall1: number;
  readonly recall10: number;
  /** Fraction of targets the coarse stage passed on at all: the ceiling for the fine stage. */
  readonly ceiling: number;
  readonly meanCandidates: number;
}
const round = (x: number): number => Math.round(x * 1000) / 1000;

function coarseOnly(): Row {
  let r1 = 0;
  let r10 = 0;
  for (const q of queries) {
    const ranked = near(container, { v: q.v, lens: 'technical' }, 'wide').map((h) => h.name);
    if (ranked[0] === q.target) r1++;
    if (ranked.slice(0, K).includes(q.target)) r10++;
  }
  return { recall1: round(r1 / N), recall10: round(r10 / N), ceiling: 1, meanCandidates: N };
}

async function twoStage(zoom: Zoom, widen: boolean): Promise<Row> {
  let r1 = 0;
  let r10 = 0;
  let inRange = 0;
  let cands = 0;
  for (const q of queries) {
    const res = await search(
      container,
      { v: q.v, lens: 'technical', text: q.text },
      {
        sha384: nodeSha384,
        port,
        k: K,
        zoom,
        widen,
      },
    );
    const names = res.hits.map((h) => h.name);
    if (names[0] === q.target) r1++;
    if (names.includes(q.target)) r10++;
    if (near(container, { v: q.v, lens: 'technical' }, res.radius).some((h) => h.name === q.target))
      inRange++;
    cands += res.candidates;
  }
  return {
    recall1: round(r1 / N),
    recall10: round(r10 / N),
    ceiling: round(inRange / N),
    meanCandidates: round(cands / N),
  };
}

describe('recall@k on a synthetic corpus (fixture embedder, not a model)', () => {
  it('coarse + fine beats coarse alone, and never exceeds what the coarse stage passes on', async () => {
    const rows: Record<string, Row> = {
      'coarse only (Fisher–Rao rank)': coarseOnly(),
      'coarse+fine, local, fixed': await twoStage('local', false),
      'coarse+fine, local, widened to k': await twoStage('local', true),
      'coarse+fine, shell, fixed': await twoStage('shell', false),
      'coarse+fine, shell, widened to k': await twoStage('shell', true),
      'coarse+fine, region, fixed': await twoStage('region', false),
      'fine only (wide: no gate)': await twoStage('wide', false),
    };
    if (process.env.YARE_RECALL) console.table(rows);
    const coarse = rows['coarse only (Fisher–Rao rank)']!;
    const widened = rows['coarse+fine, shell, widened to k']!;
    expect(widened.recall10).toBeGreaterThan(coarse.recall10);
    for (const row of Object.values(rows)) expect(row.recall10).toBeLessThanOrEqual(row.ceiling);
    // The measured values, pinned so the ADR cannot drift from what the code does.
    // At this size the gate trades recall for precision: it lifts recall@1 over the
    // ungated ranking, but drops targets before the fine stage sees them (WP-20 §4.4's
    // IVF lesson), so recall@10 is capped by the ceiling.
    expect(rows).toEqual({
      'coarse only (Fisher–Rao rank)': { recall1: 0.094, recall10: 0.395, ceiling: 1, meanCandidates: 256 },
      'coarse+fine, local, fixed': { recall1: 0.055, recall10: 0.055, ceiling: 0.055, meanCandidates: 1.586 },
      'coarse+fine, local, widened to k': {
        recall1: 0.684,
        recall10: 0.828,
        ceiling: 0.848,
        meanCandidates: 100.016,
      },
      'coarse+fine, shell, fixed': {
        recall1: 0.684,
        recall10: 0.773,
        ceiling: 0.785,
        meanCandidates: 68.723,
      },
      'coarse+fine, shell, widened to k': {
        recall1: 0.691,
        recall10: 0.84,
        ceiling: 0.859,
        meanCandidates: 102.758,
      },
      'coarse+fine, region, fixed': { recall1: 0.668, recall10: 0.973, ceiling: 1, meanCandidates: 255.566 },
      'fine only (wide: no gate)': { recall1: 0.668, recall10: 0.973, ceiling: 1, meanCandidates: 256 },
    });
  });
});
