// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The T.E.R.A algebra, measured through the production ALU, for the T.E.R.A explainer film. Each FACT line is a
 * property the papers state (WP-01 lossless Meji basis and RI, WP-30 Σ_κ projection, WP-31 chirality, WP-23 §10
 * mirror) checked over random coordinates, or a timing of the routing the whole platform leans on.
 * packages/video/scripts/capture-receipts.mts (section tera) requires every line.
 *
 *   pnpm --filter @aamt/vortex-vm exec tsx scripts/tera-facts.ts
 */
import { performance } from 'node:perf_hooks';
import { chirality, kappaProj, makeReg, mejiDist, mejiIndex, oduIndex, recoverTera, resonantIntegrity } from '../src/alu';
import { divergence, mirrorT } from '../src/duplex';
import type { Tera } from '../src/register';

/** How many random coordinates each property is checked over. Large enough that a 1-in-10,000 failure shows. */
const SAMPLES = 100_000;
/** Routes per timing run, and timing runs; the median is reported. */
const ROUTES = 1_000_000;
const RUNS = 5;

const fact = (key: string, value: string | number) => console.log(`FACT ${key} ${value}`);
let s = 0x9e3779b9;
const rnd = () => {
  s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
  return s / 2 ** 32;
};
// Keep away from exact 0 and 1: the register clamps there, which is a different (documented) property.
const point = (): Tera => [0.01 + 0.98 * rnd(), 0.01 + 0.98 * rnd(), 0.01 + 0.98 * rnd(), 0.01 + 0.98 * rnd()];

let sumErr = 0, recErr = 0, riErr = 0, riMin = 1, riMax = 0, mirrorErr = 0;
for (let i = 0; i < SAMPLES; i++) {
  const v = point();
  const reg = makeReg(v);
  const p = mejiDist(reg);
  let sum = 0, max = 0;
  for (const x of p) { sum += x; if (x > max) max = x; }
  sumErr = Math.max(sumErr, Math.abs(sum - 1));
  const back = recoverTera(p);
  for (let d = 0; d < 4; d++) recErr = Math.max(recErr, Math.abs(back[d]! - v[d]!));
  const ri = resonantIntegrity(reg);
  riErr = Math.max(riErr, Math.abs(ri - max));
  riMin = Math.min(riMin, ri); riMax = Math.max(riMax, ri);
  const twice = mirrorT(mirrorT(reg));
  for (let d = 0; d < 4; d++) mirrorErr = Math.max(mirrorErr, Math.abs(twice.v[d]! - reg.v[d]!));
}
fact('samples', SAMPLES);
fact('meji-sum-err', sumErr.toExponential(1));
fact('recover-err', recErr.toExponential(1));
fact('ri-is-max-err', riErr.toExponential(1));
fact('ri-min', riMin.toFixed(4));
fact('ri-max', riMax.toFixed(4));
fact('mirror-twice-err', mirrorErr.toExponential(1));

// Σ_κ: after projection the product is κ, projecting again changes nothing, and handedness survives except where
// an axis saturates (WP-31's stated condition) — counted, not hidden.
const KAPPA = 0.05;
let prodErr = 0, idemErr = 0, chiKept = 0, chiTotal = 0, saturated = 0;
for (let i = 0; i < SAMPLES; i++) {
  const v = point();
  const pv = kappaProj(v, KAPPA);
  prodErr = Math.max(prodErr, Math.abs(pv[0]! * pv[1]! * pv[2]! * pv[3]! - KAPPA));
  const ppv = kappaProj(pv, KAPPA);
  for (let d = 0; d < 4; d++) idemErr = Math.max(idemErr, Math.abs(ppv[d]! - pv[d]!));
  if (pv.some((x) => x >= 1)) { saturated++; continue; }
  chiTotal++;
  if (chirality(makeReg(v)) === chirality(makeReg(pv))) chiKept++;
}
fact('kappa', KAPPA);
fact('kappa-product-err', prodErr.toExponential(1));
fact('kappa-idempotent-err', idemErr.toExponential(1));
fact('chirality-kept', `${chiKept.toLocaleString('en-US')} of ${chiTotal.toLocaleString('en-US')}`);
fact('kappa-saturated', saturated.toLocaleString('en-US'));

// A point and its mirror: how far apart, on the scale the duplex gate uses.
const mid = makeReg([0.8, 0.6, 0.7, 0.4]);
fact('mirror-divergence-example', divergence(mid, mirrorT(mid)).toFixed(3));

// The lattice: 16 Meji, 256 Odu, every cell reachable.
const meji = new Set<number>(), odu = new Set<number>();
for (let i = 0; i < SAMPLES; i++) {
  const reg = makeReg(point());
  meji.add(mejiIndex(reg));
  odu.add(oduIndex(reg));
}
fact('meji-cells', meji.size);
fact('odu-cells', odu.size);

// Routing speed: registers built once, then routed in a tight loop. The sink keeps the JIT from deleting the work.
const regs = Array.from({ length: 4096 }, () => makeReg(point()));
const timed = (f: (i: number) => number) => {
  const runs: number[] = [];
  let sink = 0;
  for (let r = 0; r < RUNS; r++) {
    const t0 = performance.now();
    for (let i = 0; i < ROUTES; i++) sink += f(i);
    runs.push(((performance.now() - t0) * 1e6) / ROUTES);
  }
  if (sink === -1) console.log('');
  runs.sort((a, b) => a - b);
  return runs[runs.length >> 1]!;
};
fact('route-meji-ns', timed((i) => mejiIndex(regs[i & 4095]!)).toFixed(1));
fact('route-odu-ns', timed((i) => oduIndex(regs[i & 4095]!)).toFixed(1));
fact('route-soft-ns', timed((i) => mejiDist(regs[i & 4095]!)[0]!).toFixed(1));
