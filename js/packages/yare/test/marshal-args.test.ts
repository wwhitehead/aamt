// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Host-value marshalling: what a `tera` argument *is* on the way in.
 *
 * This file exists because of a specific, expensive defect. A register-valued argument was cast to a
 * `TeraReg` instead of being built from its four probability lanes, so the slot carried the tag `tera`
 * with `theta` undefined behind it. `frDist` then read `x.theta[0]` and threw `TypeError` — and it threw
 * the same one on the Machine and on the lowered TypeScript, so both backends agreed, 336 committed
 * conformance vectors passed while asserting nothing, and four ISA classes reported coverage they did not
 * have. Nothing in the report could tell a real pass from that one, which is why `trapped` now exists.
 *
 * The fix is one marshaller every entry point shares. These tests hold it to that.
 */
import { describe, expect, it } from 'vitest';
import { Machine, makeReg, type TeraReg } from '@aamt/vortex-vm';
import { compile } from '../src/compile';
import { loadArgs, marshalArgs, runOnMachine, type HostValue } from '../src/run';
import { toFunction } from '../src/lower';
import * as alu from '@aamt/vortex-vm';
import { lcg, teraV } from './helpers';

const TERA_PROGRAM = `module m
lens technical = (thought, energy, resonance, action)
fn f(a: tera<technical>, b: tera<technical>) -> f32 {
  return fr(a, b)
}
`;

const DUPLEX_PROGRAM = `module m
lens technical = (thought, energy, resonance, action)
lens plain = (thought, energy, resonance, action)
fn g(x: duplex<lead: technical, mirror: plain>) -> f32 {
  return diverge(x)
}
`;

/** One tera parameter, so the per-argument refusals are not shadowed by an arity check. */
const ONE_TERA_PROGRAM = `module m
lens technical = (thought, energy, resonance, action)
fn h(a: tera<technical>) -> f32 {
  return ri(a)
}
`;

function fnOf(src: string, name: string) {
  const r = compile(src);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('; '));
  const fn = r.module.functions.find((f) => f.name === name);
  if (!fn) throw new Error(`no fn ${name}`);
  return fn;
}

describe('marshalArgs', () => {
  const fn = fnOf(TERA_PROGRAM, 'f');
  const one = fnOf(ONE_TERA_PROGRAM, 'h');

  it('builds a real register from four lanes, rather than casting them to one', () => {
    const [out] = marshalArgs(one, [[0.1, 0.2, 0.3, 0.4] as unknown as HostValue]);
    const reg = out as TeraReg;
    // The defect's exact fingerprint: a slot tagged `tera` with nothing behind it.
    expect(reg.theta).toHaveLength(4);
    expect(reg.theta.every(Number.isFinite)).toBe(true);
    expect([...reg.v]).toEqual([0.1, 0.2, 0.3, 0.4]);
    expect(reg.kappa).toBeCloseTo(0.1 * 0.2 * 0.3 * 0.4, 12);
  });

  it('passes an already-built register through untouched', () => {
    const built = makeReg([0.1, 0.2, 0.3, 0.4]);
    const [out] = marshalArgs(one, [built]);
    expect(out).toBe(built);
  });

  it('agrees with `makeReg`, so no caller can get a different register from the same lanes', () => {
    const [out] = marshalArgs(one, [[0.7, 0.2, 0.05, 0.05] as unknown as HostValue]);
    expect(out).toEqual(makeReg([0.7, 0.2, 0.05, 0.05]));
  });

  it('refuses a lane count that is not a tera, by name', () => {
    expect(() => marshalArgs(one, [[0.1, 0.2] as unknown as HostValue])).toThrow(/4 lanes, got 2/);
    expect(() => marshalArgs(one, [[1, 2, 3, 4, 5] as unknown as HostValue])).toThrow(/4 lanes, got 5/);
  });

  it('refuses something that is neither a register nor lanes, rather than casting it', () => {
    for (const bad of [null, undefined, 1.5, 'x', true, {}]) {
      expect(() => marshalArgs(one, [bad as unknown as HostValue]), String(bad)).toThrow(
        /is a tera, which is a register or its 4 lanes/,
      );
    }
  });

  it('checks the arity before it looks at any argument', () => {
    expect(() => marshalArgs(fn, [])).toThrow(/takes 2 argument\(s\), got 0/);
  });

  it('builds both strands of a duplex', () => {
    const dfn = fnOf(DUPLEX_PROGRAM, 'g');
    const [out] = marshalArgs(dfn, [
      { forward: [0.1, 0.2, 0.3, 0.4], mirror: [0.4, 0.3, 0.2, 0.1] } as unknown as HostValue,
    ]);
    const d = out as { forward: TeraReg; mirror: TeraReg };
    expect([...d.forward.v]).toEqual([0.1, 0.2, 0.3, 0.4]);
    expect([...d.mirror.v]).toEqual([0.4, 0.3, 0.2, 0.1]);
  });

  it('refuses a duplex that is not a pair', () => {
    const dfn = fnOf(DUPLEX_PROGRAM, 'g');
    expect(() => marshalArgs(dfn, [{ forward: makeReg(teraV(lcg(1))) } as unknown as HostValue])).toThrow(
      /is a duplex/,
    );
  });
});

describe('the Machine and the lowered TypeScript take the same argument', () => {
  const fn = fnOf(TERA_PROGRAM, 'f');
  const rnd = lcg(0xa11ce);
  const lowered = toFunction(fn, alu, []) as (...a: unknown[]) => unknown;

  it('agree bit for bit on lanes, over 200 random registers', () => {
    // This is the pair that agreed *on the error* before. If either side normalises differently, the
    // numbers diverge here rather than both throwing.
    for (let i = 0; i < 200; i++) {
      const a = teraV(rnd);
      const b = teraV(rnd);
      const args = [a, b] as unknown as HostValue[];
      const onMachine = runOnMachine(fn, args);
      const onTs = lowered(...marshalArgs(fn, args));
      expect(typeof onTs).toBe('number');
      expect(onTs, `sample ${i}`).toBe(onMachine);
    }
  });

  it('agree on a register handed in already built, as well as on lanes', () => {
    const built = [makeReg(teraV(rnd)), makeReg(teraV(rnd))];
    const args = built as unknown as HostValue[];
    expect(runOnMachine(fn, args)).toBe(lowered(...marshalArgs(fn, args)));
  });
});

describe('loadArgs', () => {
  const fn = fnOf(TERA_PROGRAM, 'f');

  it('installs a well-formed slot, which is what the defect did not', () => {
    // The slot is readable after loading, not merely tagged. A tag without a register behind it is
    // precisely what 336 vectors once accepted.
    const machine = new Machine();
    loadArgs(machine, fn, [
      [0.25, 0.25, 0.25, 0.25] as unknown as HostValue,
      makeReg([0.5, 0.5, 0.5, 0.5]),
    ]);
    for (const p of fn.params) {
      const slot = machine.regs[p.reg]!;
      expect(slot.kind, p.name).toBe('tera');
      if (slot.kind !== 'tera') throw new Error('unreachable');
      expect(slot.reg.theta, p.name).toHaveLength(4);
      expect(slot.reg.theta.every(Number.isFinite), p.name).toBe(true);
    }
  });

  it('refuses a short lane vector rather than installing a partial register', () => {
    expect(() =>
      loadArgs(new Machine(), fn, [[0.1, 0.2] as unknown as HostValue, makeReg(teraV(lcg(2)))]),
    ).toThrow(/4 lanes, got 2/);
  });
});