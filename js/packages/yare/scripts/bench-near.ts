// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * `near` with and without the code layer's Odu index (ADR-018), on generated code
 * layers of 10,000 and 100,000 functions with uniformly random `@tera` points.
 * Every indexed answer is checked against the scan before it is timed.
 *
 *   pnpm --filter @aamt/yare bench:near
 */

import { frDist, makeReg } from '@aamt/vortex-vm';
import { openContainer, packContainer, type Container } from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import { ZOOM, codeLayer, compile, near, type CompiledModule, type Zoom } from '../src/index';

const src = compile(`module bench.near
lens technical = (thought, energy, resonance, action)
lens wisdom    = (thought, emotion, reason, action)
fn ease(a: tera<technical>) -> f32 { return coherence(a) }`);
if (!src.ok) throw new Error('compile');
const base = src.module;
const fn = base.functions[0]!;

let s = 23 >>> 0;
const rnd = (): number => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
const v4 = (): [number, number, number, number] => [rnd(), rnd(), rnd(), rnd()];
const median = (xs: number[]): number => [...xs].sort((a, b) => a - b)[xs.length >> 1]!;

function moduleOf(n: number): CompiledModule {
  return {
    ...base,
    functions: Array.from({ length: n }, (_, i) => ({
      ...fn,
      name: `f_${i}`,
      tera: { lens: i % 2 ? 'technical' : 'wisdom', v: v4() },
    })),
  };
}

/** Median over 5 rounds of the mean µs per call across `queries`. */
function time(call: (i: number) => unknown, queries: number): number {
  const rounds: number[] = [];
  for (let k = 0; k < 5; k++) {
    const t0 = performance.now();
    for (let i = 0; i < queries; i++) call(i);
    rounds.push(((performance.now() - t0) * 1000) / queries);
  }
  return median(rounds);
}

for (const n of [10_000, 100_000]) {
  const mod = moduleOf(n);
  const layer = codeLayer(mod, nodeSha384);
  packContainer({ layers: [layer] }, nodeSha384); // warm the JIT before timing either pack
  let t0 = performance.now();
  const withIdx = packContainer({ layers: [layer] }, nodeSha384);
  const packMs = performance.now() - t0;
  t0 = performance.now();
  const without = packContainer({ layers: [{ ...layer, oduIndex: false } as never] }, nodeSha384);
  const packMsOff = performance.now() - t0;
  const fresh = (): Container => openContainer(withIdx);
  t0 = performance.now();
  const checked = fresh().layer('code')!.odu!.check();
  const checkMs = performance.now() - t0;
  if (checked.length) throw new Error(checked.join('\n'));
  const c = fresh();
  const odu = c.layer('code')!.odu!;
  console.log(
    `\n${n.toLocaleString()} functions: file ${withIdx.byteLength.toLocaleString()} B with index, ` +
      `${without.byteLength.toLocaleString()} B without (+${(withIdx.byteLength - without.byteLength).toLocaleString()} B); ` +
      `pack ${packMs.toFixed(0)} ms vs ${packMsOff.toFixed(0)} ms; first-use index check ${checkMs.toFixed(1)} ms; ` +
      `${odu.occupiedCells} occupied cells`,
  );

  // Geometry only: candidate set + frDist vs frDist over every record (no payload parsing).
  const regs = [...c.layer('code')!.records()].map((r) =>
    r.locator?.class === 'manifold' && r.locator.tera ? makeReg(r.locator.tera) : null,
  );
  const Qmax = n >= 100_000 ? 100 : 400;
  console.log(
    'zoom     radius  cand%   hits   geom scan µs  geom idx µs  ×      near scan µs  near idx µs  ×',
  );
  for (const zoom of ['exact', 'local', 'shell', 'region', 'wide'] as Zoom[]) {
    const r = ZOOM[zoom];
    // Wide radii return thousands of hits whose payloads near parses; fewer queries keep the run short.
    const Q = zoom === 'wide' || zoom === 'region' ? 20 : Qmax;
    const qs = Array.from(
      { length: Q },
      () => ({ v: v4(), lens: rnd() < 0.5 ? 'technical' : 'wisdom' }) as const,
    );
    let cand = 0;
    let hits = 0;
    for (const q of qs) {
      const a = near(c, q, zoom);
      const b = near(c, q, zoom, { index: false });
      if (JSON.stringify(a.map((h) => h.name)) !== JSON.stringify(b.map((h) => h.name)))
        throw new Error(`index and scan disagree at ${zoom}`);
      cand += odu.candidates(q.v, r).length;
      hits += a.length;
    }
    const geomScan = time((i) => {
      const q = makeReg(qs[i]!.v);
      let k = 0;
      for (const reg of regs) if (reg && !(frDist(q, reg) > r)) k++;
      return k;
    }, Q);
    const geomIdx = time((i) => {
      const q = makeReg(qs[i]!.v);
      let k = 0;
      for (const p of odu.candidates(qs[i]!.v, r)) if (!(frDist(q, regs[p]!) > r)) k++;
      return k;
    }, Q);
    const nearScan = time((i) => near(c, qs[i]!, zoom, { index: false }), Q);
    const nearIdx = time((i) => near(c, qs[i]!, zoom), Q);
    console.log(
      `${zoom.padEnd(8)} ${r.toFixed(2).padStart(6)}  ${((100 * cand) / Q / n).toFixed(1).padStart(5)}  ${(hits / Q).toFixed(1).padStart(6)}  ` +
        `${geomScan.toFixed(0).padStart(12)}  ${geomIdx.toFixed(0).padStart(11)}  ${(geomScan / geomIdx).toFixed(1).padStart(5)}  ` +
        `${nearScan.toFixed(0).padStart(12)}  ${nearIdx.toFixed(0).padStart(11)}  ${(nearScan / nearIdx).toFixed(1).padStart(5)}`,
    );
  }
}
