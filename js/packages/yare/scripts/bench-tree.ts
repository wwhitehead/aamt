// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * `near` by scan, by the Odu index (ADR-018) and by the adaptive tree (ADR-023), on generated code
 * layers whose `@tera` points are uniform or clustered. Every indexed answer is checked against the
 * scan before anything is timed. Wall-clock times are for one machine and one run: read them as
 * orders of magnitude, and the candidate counts as the stable part.
 *
 *   pnpm --filter @aamt/yare bench:tree
 */

import { openContainer, packContainer, type Container } from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import { ZOOM, codeLayer, compile, near, type CompiledModule, type Zoom } from '../src/index';

const src = compile(`module bench.tree
lens technical = (thought, energy, resonance, action)
fn ease(a: tera<technical>) -> f32 { return coherence(a) }`);
if (!src.ok) throw new Error('compile');
const base = src.module;
const fn = base.functions[0]!;

let s = 29 >>> 0;
const rnd = (): number => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
type V4 = [number, number, number, number];
const median = (xs: number[]): number => [...xs].sort((a, b) => a - b)[xs.length >> 1]!;

const uniform = (): V4 => [rnd(), rnd(), rnd(), rnd()];
function clusterer(k: number, spread: number): () => V4 {
  const centres = Array.from({ length: k }, uniform);
  return () => {
    const c = centres[Math.floor(rnd() * k)]!;
    return c.map((x) => Math.min(1, Math.max(0, x + (rnd() + rnd() + rnd() - 1.5) * spread))) as V4;
  };
}

function moduleOf(n: number, point: () => V4): CompiledModule {
  return {
    ...base,
    functions: Array.from({ length: n }, (_, i) => ({ ...fn, name: `f_${i}`, tera: { lens: 'technical' as const, v: point() } })),
  };
}

function time(call: (i: number) => unknown, queries: number): number {
  const rounds: number[] = [];
  for (let k = 0; k < 5; k++) {
    const t0 = performance.now();
    for (let i = 0; i < queries; i++) call(i);
    rounds.push(((performance.now() - t0) * 1000) / queries);
  }
  return median(rounds);
}

const CASES: [string, number, () => V4][] = [
  ['uniform', 20_000, uniform],
  ['6 clusters, σ≈0.06', 20_000, clusterer(6, 0.06)],
  ['6 clusters, σ≈0.012', 20_000, clusterer(6, 0.012)],
  ['40 clusters, σ≈0.03', 20_000, clusterer(40, 0.03)],
  ['6 clusters, σ≈0.06', 100_000, clusterer(6, 0.06)],
];

for (const [name, n, point] of CASES) {
  const mod = moduleOf(n, point);
  const layer = codeLayer(mod, nodeSha384);
  const pack = (extra: object) => {
    const t0 = performance.now();
    const bytes = packContainer({ layers: [{ ...layer, ...extra } as never] }, nodeSha384);
    return { bytes, ms: performance.now() - t0 };
  };
  pack({}); // warm the JIT
  const odu = pack({});
  const both = pack({ treeIndex: { leafCapacity: 16 } });
  const scanOnly = pack({ oduIndex: false });
  const c: Container = openContainer(both.bytes);
  const t0 = performance.now();
  const problems = c.layer('code')!.tree!.check();
  const checkMs = performance.now() - t0;
  if (problems.length) throw new Error(problems.join('\n'));
  const tree = c.layer('code')!.tree!;
  console.log(
    `\n${name}, ${n.toLocaleString()} functions: file ${scanOnly.bytes.byteLength.toLocaleString()} B bare, +${(odu.bytes.byteLength - scanOnly.bytes.byteLength).toLocaleString()} B Odu, ` +
      `+${(both.bytes.byteLength - odu.bytes.byteLength).toLocaleString()} B tree (${tree.nodeCount.toLocaleString()} nodes, ${tree.leafCount.toLocaleString()} leaves, deepest ${tree.deepest}); ` +
      `pack ${scanOnly.ms.toFixed(0)} ms bare, ${odu.ms.toFixed(0)} ms Odu, ${both.ms.toFixed(0)} ms Odu+tree; first-use tree check ${checkMs.toFixed(0)} ms`,
  );
  console.log('zoom     radius   hits  odu cand  tree cand   scan µs   odu µs  tree µs   scan/tree  odu/tree');
  for (const zoom of ['exact', 'local', 'shell'] as Zoom[]) {
    const r = ZOOM[zoom];
    const Q = 60;
    // Queries sit on stored points half the time, as a caller looking for a neighbour of something would.
    const stored = [...c.layer('code')!.records()];
    const qs = Array.from({ length: Q }, (_, i) => ({
      v: i % 2 === 0 ? (stored[Math.floor(rnd() * stored.length)]!.locator as unknown as { tera: V4 }).tera : point(),
      lens: 'technical' as const,
    }));
    let oduCand = 0;
    let treeCand = 0;
    let hits = 0;
    for (const q of qs) {
      const want = near(c, q, zoom, { index: false });
      const a = near(c, q, zoom, { index: 'tree' });
      const b = near(c, q, zoom, { index: 'odu' });
      if (JSON.stringify(a) !== JSON.stringify(want) || JSON.stringify(b) !== JSON.stringify(want))
        throw new Error(`routes disagree at ${zoom}`);
      oduCand += c.layer('code')!.odu!.candidates(q.v, r).length;
      treeCand += tree.candidates(q.v, r).length;
      hits += want.length;
    }
    const scan = time((i) => near(c, qs[i]!, zoom, { index: false }), Q);
    const viaOdu = time((i) => near(c, qs[i]!, zoom, { index: 'odu' }), Q);
    const viaTree = time((i) => near(c, qs[i]!, zoom, { index: 'tree' }), Q);
    console.log(
      `${zoom.padEnd(8)} ${r.toFixed(2).padStart(6)}  ${(hits / Q).toFixed(0).padStart(5)}  ${(oduCand / Q).toFixed(0).padStart(8)}  ${(treeCand / Q).toFixed(0).padStart(9)}  ` +
        `${scan.toFixed(0).padStart(8)}  ${viaOdu.toFixed(0).padStart(7)}  ${viaTree.toFixed(0).padStart(7)}  ${(scan / viaTree).toFixed(1).padStart(9)}  ${(viaOdu / viaTree).toFixed(1).padStart(8)}`,
    );
  }
}
