// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { makeReg, unpackTrit, type TeraReg } from '@aamt/vortex-vm';
import { compile, runOnMachine, type CompiledFn, type HostDuplex } from '../src/index';
import { lcg, teraReg } from './helpers';

/** Phase 2: the duplex — two valid readings held at once (design §4). */

const LENSES = `lens technical = (thought, energy, resonance, action)
lens wisdom    = (thought, emotion, reason, action)`;

function fns(body: string, lenses = LENSES): Record<string, CompiledFn> {
  const r = compile(`module d\n${lenses}\n${body}`);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  return Object.fromEntries(r.module.functions.map((f) => [f.name, f]));
}

function error(body: string, lenses = LENSES): string {
  const r = compile(`module d\n${lenses}\n${body}`);
  return r.diagnostics.map((d) => d.message).join('\n');
}

describe('the duplex type', () => {
  it('requires every program to say which lens leads — there is no default side', () => {
    expect(error('fn f(d: duplex) -> f32 { return diverge(d) }')).toMatch(/must say which lens leads/);
    expect(error('fn f(d: duplex<technical>) -> f32 { return diverge(d) }')).toMatch(
      /must say which lens leads/,
    );
  });

  it('infers the mirror lens only when the module has exactly two', () => {
    const f = fns('fn f(d: duplex<lead: wisdom>) -> f32 { return diverge(d) }').f!;
    expect(f.params[0]!.type).toEqual({ t: 'duplex', lead: 'wisdom', mirror: 'technical' });
    const three = `${LENSES}\nlens mystic = (a, b, c, e)`;
    expect(error('fn f(d: duplex<lead: wisdom>) -> f32 { return diverge(d) }', three)).toMatch(
      /mirror is ambiguous/,
    );
    expect(error('fn f(d: duplex<lead: wisdom, mirror: mystic>) -> f32 { return diverge(d) }', three)).toBe(
      '',
    );
    expect(error('fn f(d: duplex<lead: wisdom, side: technical>) -> f32 { return diverge(d) }')).toMatch(
      /not side/,
    );
  });

  it('is where two lenses meet: diverge compares strands across lenses, fr refuses to', () => {
    expect(error('fn f(d: duplex<lead: technical>) -> f32 { return diverge(d) }')).toBe('');
    expect(error('fn f(d: duplex<lead: technical>) -> f32 { return fr(d.forward, d.mirror) }')).toMatch(
      /lens mismatch/,
    );
  });

  it('reads strands with .forward and .mirror, typed by their lenses', () => {
    expect(error('fn f(d: duplex<lead: technical>) -> tera<wisdom> { return d.mirror }')).toBe('');
    expect(error('fn f(d: duplex<lead: technical>) -> tera<wisdom> { return d.forward }')).toMatch(
      /returns tera<technical>/,
    );
    expect(error('fn f(d: duplex<lead: technical>) -> f32 { return ri(d.strand) }')).toMatch(
      /\.forward and \.mirror, not \.strand/,
    );
    expect(error('fn f(a: tera<technical>) -> f32 { return ri(a.forward) }')).toMatch(
      /reads a strand of a duplex/,
    );
    expect(error('fn f(d: duplex<lead: technical>) -> f32 { return ri(d) }')).toMatch(
      /takes one strand, not a duplex/,
    );
  });

  it('pairs and swaps at no instruction cost; resonate is diverge then verdict', () => {
    const f =
      fns(`fn pair(a: tera<technical>, b: tera<wisdom>) -> duplex<lead: technical> { return duplex(a, b) }
fn flip(d: duplex<lead: technical>) -> duplex<lead: wisdom> { return swap(d) }
fn judge(d: duplex<lead: technical>) -> trit { return resonate(d, 0.2) }`);
    expect(f.pair!.code).toHaveLength(0);
    expect(f.flip!.code).toHaveLength(0);
    expect(f.judge!.code.map((c) => c.builtin.name)).toEqual(['diverge', 'verdict']);
    expect(error('fn f(d: duplex<lead: technical>) -> duplex<lead: technical> { return swap(d) }')).toMatch(
      /declares -> duplex<lead: technical, mirror: wisdom> but returns duplex<lead: wisdom, mirror: technical>/,
    );
  });

  it('range-checks the verdict threshold and refuses a duplex where a strand belongs', () => {
    expect(error('fn f(d: duplex<lead: technical>) -> trit { return resonate(d, 1) }')).toMatch(
      /threshold must be in \(0, 1\)/,
    );
    expect(error('fn f(a: tera<technical>) -> trit { return resonate(a, 0.2) }')).toMatch(/must be a duplex/);
  });
});

describe('duplex semantics on the Machine', () => {
  const f = fns(`fn judge(d: duplex<lead: technical>) -> trit { return resonate(d, 0.2) }
fn reflect(a: tera<technical>) -> duplex<lead: technical, mirror: technical> { return duplex(a, mirror(a)) }
fn spread(d: duplex<lead: technical, mirror: technical>) -> f32 { return diverge(d) }
fn twice(d: duplex<lead: technical>) -> duplex<lead: technical> { return swap(swap(d)) }
fn step(d: duplex<lead: technical>, goal: tera<technical>) -> duplex<lead: technical> { return duplex(geodesic(d.forward, goal, 0.5), d.mirror) }
fn conflict(x: trit, y: trit) -> trit { return trit_merge(trit_unpack(x), trit_unpack(y)) }`);

  it('agrees with itself: identical strands resonate at full confidence', () => {
    const rnd = lcg(1);
    for (let i = 0; i < 500; i++) {
      const a = teraReg(rnd);
      const z = unpackTrit({ packed: runOnMachine(f.judge!, [{ forward: a, mirror: a }]) as number });
      expect(z).toEqual({ polarity: 1, activation: 1, confidence: 1 });
    }
  });

  it('a strand and its mirror differ exactly when v_T ≠ ½', () => {
    const rnd = lcg(2);
    for (let i = 0; i < 2000; i++) {
      const v = [rnd(), rnd(), rnd(), rnd()] as const;
      const d = runOnMachine(f.reflect!, [makeReg(v)]);
      expect((runOnMachine(f.spread!, [d]) as number) > 0).toBe(v[0] !== 0.5);
    }
    const tie = runOnMachine(f.reflect!, [makeReg([0.5, 0.3, 0.8, 0.1])]);
    expect(runOnMachine(f.spread!, [tie])).toBe(0);
  });

  it('swap is an involution, and moving one strand never overwrites the other', () => {
    const rnd = lcg(3);
    for (let i = 0; i < 500; i++) {
      const d: HostDuplex = { forward: teraReg(rnd), mirror: teraReg(rnd) };
      expect(runOnMachine(f.twice!, [d])).toEqual(d);
      const out = runOnMachine(f.step!, [d, teraReg(rnd)]) as HostDuplex;
      expect(out.mirror).toBe(d.mirror);
    }
  });

  it('reaches all three verdicts: +1 agree, −1 diverge, 0 when two verdicts conflict (WP-36)', () => {
    const a = makeReg([0.9, 0.9, 0.9, 0.9]);
    const b = makeReg([0.1, 0.1, 0.1, 0.1]);
    const agree = runOnMachine(f.judge!, [{ forward: a, mirror: a }]) as number;
    const diverge = runOnMachine(f.judge!, [{ forward: a, mirror: b }]) as number;
    expect(unpackTrit({ packed: agree }).polarity).toBe(1);
    expect(unpackTrit({ packed: diverge }).polarity).toBe(-1);
    expect(unpackTrit({ packed: runOnMachine(f.conflict!, [agree, diverge]) as number }).polarity).toBe(0);
  });
});

describe('WP-31 reproduced in Yare: χ never flips under the κ projection, and collapses only when axes saturate', () => {
  for (const K of [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]) {
    it(`κ = ${K}`, () => {
      const f = fns(`fn chi(a: tera<technical>) -> u32 { return chirality(a) }
fn chi_after(a: tera<technical>) -> u32 { return chirality(make(kappa_proj(v(a), ${K}), technical)) }
fn projected(a: tera<technical>) -> vec4 { return kappa_proj(v(a), ${K}) }`);
      const rnd = lcg(Math.round(K * 1e6));
      let collapses = 0;
      for (let i = 0; i < 2000; i++) {
        const a: TeraReg = makeReg([rnd(), rnd(), rnd(), rnd()]);
        // chirality() returns χ + 1, so 0 is −1, 1 is 0, 2 is +1.
        const before = (runOnMachine(f.chi!, [a]) as number) - 1;
        const after = (runOnMachine(f.chi_after!, [a]) as number) - 1;
        const saturated = Array.from(runOnMachine(f.projected!, [a]) as Float64Array).filter(
          (x) => x === 0 || x === 1,
        ).length;
        expect(before * after, `χ flipped at sample ${i}`).not.toBe(-1);
        expect(after === 0 && before !== 0, `collapse ⇔ ≥2 saturated axes at sample ${i}`).toBe(
          saturated >= 2,
        );
        if (after === 0 && before !== 0) collapses++;
      }
      // Collapse grows with κ and is common at the top of the range: not a rare edge case (WP-31).
      if (K >= 0.25) expect(collapses / 2000).toBeGreaterThan(0.4);
    });
  }
});
