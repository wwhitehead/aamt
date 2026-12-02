// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import * as $ from '@aamt/vortex-vm';
import type { TeraReg } from '@aamt/vortex-vm';
import { BUILTINS, compile, runOnMachine, type CompiledFn } from '../src/index';
import { differ, hostValue, lcg } from './helpers';

/**
 * Meaning: the bytecode computes what the Yare source *says*.
 *
 * Parity (Machine vs lowered) cannot catch an emitter bug that both paths share —
 * if the emitter put `b` in rs1 and `a` in rs2, both would agree on the wrong
 * answer. So this test holds each builtin to a reference written independently
 * of the emitter and the templates: a direct ALU call, in Yare argument order.
 */

type Args = readonly unknown[];
const tera = (x: unknown): TeraReg => x as TeraReg;
const vec = (x: unknown): $.Tera => {
  const a = x as ArrayLike<number>;
  return [a[0] ?? 0, a[1] ?? 0, a[2] ?? 0, a[3] ?? 0];
};
const state = (x: unknown): $.SignedState => {
  const a = x as ArrayLike<number>;
  const p = a[0] ?? 0;
  return {
    polarity: (p === -1 || p === 1 ? p : 0) as $.Polarity,
    activation: a[1] ?? 0,
    confidence: a[2] ?? 0,
  };
};
const unpack = (x: unknown): $.SignedState => $.unpackTrit({ packed: x as number });
const tr = $.REFERENCE_TRANSCENDENTALS;

const REFERENCE: Readonly<Record<string, (a: Args, imm: number) => unknown>> = {
  fr: (a) => $.frDist(tera(a[0]), tera(a[1])),
  geodesic: (a, t) => $.geodesic(tera(a[0]), tera(a[1]), t, tr),
  axis_fr: (a) => $.perAxisFr(tera(a[0]), tera(a[1])),
  nu: (a, k) => $.nu(vec(a[0]), k, tr),
  kappa_proj: (a, k) => $.kappaProj(vec(a[0]), k, tr),
  make: (a) => $.makeReg(vec(a[0]), tr),
  ri: (a) => $.resonantIntegrity(tera(a[0])),
  coherence: (a) => $.coherence(tera(a[0])),
  entropy: (a) => $.entropy(tera(a[0])),
  meji_dist: (a) => $.mejiDist(tera(a[0])),
  recover: (a) => $.recoverTera(a[0] as ArrayLike<number>),
  vetoed: (a, f) => ($.vetoed(tera(a[0]), f) ? 1 : 0),
  argmin_axis: (a) => $.argminAxis(tera(a[0])),
  meji: (a) => $.mejiIndex(tera(a[0])),
  odu: (a) => $.oduIndex(tera(a[0])),
  chirality: (a) => $.chirality(tera(a[0])) + 1,
  chiral_margin: (a) => $.chiralMargin(tera(a[0])),
  signed_chirality: (a) => $.signedChirality(tera(a[0])),
  address: (a) => $.chiralAddress(tera(a[0])),
  state64: (a) => $.state64(tera(a[0]), vec(a[1])),
  state_dist: (a) => $.stateDistance(a[0] as number, a[1] as number),
  trit_pack: (a) => $.packTrit(state(a[0])).packed,
  trit_unpack: (a) => {
    const z = unpack(a[0]);
    return [z.polarity, z.activation, z.confidence];
  },
  trit_support: (a) => $.support(unpack(a[0])),
  trit_invert: (a) => $.packTrit($.invert(unpack(a[0]))).packed,
  trit_merge: (a) => $.packTrit($.merge(state(a[0]), state(a[1]), [], $.DEFAULT_POLICY).state).packed,
  page: (a) => {
    const c = vec(a[0]);
    return $.pageIndex({ x: Math.floor(c[0]), y: Math.floor(c[1]), z: Math.floor(c[2]) });
  },
  parent_page: (a) => $.parentPage(a[0] as number),
  v: (a) => tera(a[0]).theta.map((t) => tr.fromTheta(t)),
  store_kappa: (a, k) => ({ theta: tera(a[0]).theta, v: tera(a[0]).v, kappa: k }),
  well_formed: (a) => ($.isWellFormed(tera(a[0])) ? 1 : 0),
  mirror: (a) => $.mirrorT(tera(a[0]), tr),
  diverge: (a) => {
    const d = a[0] as { forward: TeraReg; mirror: TeraReg };
    return $.divergence(d.forward, d.mirror);
  },
  verdict: (a, t) => $.packTrit($.verdict(a[0] as number, t)).packed,
  // Time, written independently of temporal.ts: BigInt for the products, plain division for sectors.
  advance: (a) => Number((BigInt(a[0] as number) + BigInt(a[1] as number)) % 2n ** 32n),
  phase_at: (a) => Number((BigInt(a[0] as number) * BigInt(a[1] as number)) % 2n ** 32n),
  osc: (a) => $.dsinTurn(a[0] as number),
  sector: (a, n) => Math.floor(((a[0] as number) * n) / 2 ** 32),
  lt: (a) => ((a[0] as number) < (a[1] as number) ? 1 : 0),
  // An independent reading of the unsigned ordering, in Yare argument order: `a` is on the left. Written
  // out rather than reusing `lt`, because a reference that shared the comparison would agree with a
  // swapped operand order and the whole point of this table is that it cannot.
  //
  // `>>> 0` on both sides is not decoration either. A host that hands a `u32` slot a value above 2³¹ would
  // otherwise compare it as negative, and the reference would then bless whatever the machine did.
  lt_u: (a) => (((a[0] as number) >>> 0) < ((a[1] as number) >>> 0) ? 1 : 0),
  lane: (a, k) => vec(a[0])[k] ?? 0,
  min: (a) => Math.min(a[0] as number, a[1] as number),
  max: (a) => Math.max(a[0] as number, a[1] as number),
  // The deterministic math, referenced independently of deterministic.ts where it can be.
  floor: (a) => Math.floor(a[0] as number),
  sqrt: (a) => Math.sqrt(a[0] as number),
  // `exp` is **tabled** (deterministic.ts), so the table is the definition and the reference is the
  // table — exactly as `osc` references `dsinTurn` above. What this row still proves is the wiring:
  // one f32 argument, in order, to the right opcode.
  exp: (a) => $.dexp(a[0] as number),
  rand: (a) => {
    // murmur3's finaliser written out here rather than imported, so the reference does not call the
    // thing it is checking.
    let h = ((a[0] as number) >>> 0) ^ Math.imul((a[1] as number) >>> 0, 0x9e3779b1);
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
    return (((h ^ (h >>> 16)) >>> 0) >>> 8) * 2 ** -24;
  },
};

// `lane: 1` rather than 0: a lane index of 0 is the one case a missing-index bug would also
// produce, so a non-zero index is the only value that actually tests the immediate.
const IMM: Readonly<Record<string, number>> = { t: 0.3, kappa: 1 / 16, floor: 0.15, threshold: 0.3, n: 4, lane: 1 };

describe('meaning: each builtin computes what the source says, in source argument order', () => {
  it('has an independent reference for every builtin', () => {
    expect(BUILTINS.map((b) => b.name).filter((n) => !REFERENCE[n])).toEqual([]);
  });

  for (const b of BUILTINS) {
    it(b.name, () => {
      const imm = b.params.find((p) => p.k === 'imm');
      const immValue = imm && imm.k === 'imm' ? IMM[imm.name]! : 0;
      const params: string[] = [];
      const args: string[] = [];
      b.params.forEach((p, i) => {
        if (p.k === 'value') {
          params.push(
            `a${i}: ${p.type === 'tera' ? 'tera<technical>' : p.type === 'duplex' ? 'duplex<lead: technical>' : p.type}`,
          );
          args.push(`a${i}`);
        } else args.push(p.k === 'imm' ? String(immValue) : 'technical');
      });
      const ret = b.result === 'tera' || b.result === 'tera-of-lens-arg' ? 'tera<technical>' : b.result;
      const r = compile(
        `module m\nlens technical = (thought, energy, resonance, action)\nlens wisdom = (thought, emotion, reason, action)\nfn f(${params.join(', ')}) -> ${ret} { return ${b.name}(${args.join(', ')}) }`,
      );
      if (!r.ok) throw new Error(r.diagnostics[0]!.message);
      const fn: CompiledFn = r.module.functions[0]!;
      const rnd = lcg(b.op * 31);
      const purpose = b.name === 'trit_pack' || b.name === 'trit_merge' ? 'trit' : '';
      for (let s = 0; s < 200; s++) {
        const host = fn.params.map((p) => hostValue(p.type.t, rnd, purpose));
        // Distinct arguments, so a swapped operand cannot hide behind a == b.
        expect(
          differ(runOnMachine(fn, host), REFERENCE[b.name]!(host, immValue)),
          `${b.name} sample ${s}`,
        ).toBeNull();
      }
    });
  }

  it('geodesic runs from its first argument to its second', () => {
    const r = compile(
      'module m\nlens l = (a, b, c, d)\nfn start(x: tera<l>, y: tera<l>) -> tera<l> { return geodesic(x, y, 0) }\nfn end(x: tera<l>, y: tera<l>) -> tera<l> { return geodesic(x, y, 1) }',
    );
    if (!r.ok) throw new Error('compile');
    const [start, end] = r.module.functions;
    const x = $.makeReg([0.9, 0.1, 0.8, 0.2]);
    const y = $.makeReg([0.1, 0.9, 0.2, 0.8]);
    expect((runOnMachine(start!, [x, y]) as TeraReg).theta).toEqual(x.theta);
    expect((runOnMachine(end!, [x, y]) as TeraReg).theta.map((t) => t.toFixed(12))).toEqual(
      y.theta.map((t) => t.toFixed(12)),
    );
  });
});
