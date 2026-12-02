// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Journaled context inputs.
 *
 * A function **declares** the read-only values it needs — `ctx(hour, weather, nearby)` — and the host
 * fills them as parameters, in the order written. That declaration is what makes replay exact: the
 * values a decision was made against are part of the signature, so the journal can record them beside
 * the weights identities instead of reconstructing them from a clock that has since moved on. A field
 * nobody declared is not readable, and a field that is not in the vocabulary is refused by name — a
 * number nobody can interpret on replay is not context, it is noise.
 */
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import { compile, decodeProposal, runOnMachine, toFunction, type CompiledFn } from '../src/index';

const MODULE = `module ctx
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
`;

function fn(src: string, name = 'f'): CompiledFn {
  const r = compile(`${MODULE}${src}`);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  return r.module.functions.find((x) => x.name === name)!;
}

function refusal(src: string): string {
  const r = compile(`${MODULE}${src}`);
  if (r.ok) throw new Error('expected a refusal, got a compile');
  return r.diagnostics.map((d) => d.message).join('\n');
}

describe('ctx fields are parameters the host fills', () => {
  it('appends one parameter per declared field, in the order written', () => {
    const f = fn(`fn f(x: f32) -> f32 ctx(weather, hour) { return ctx.hour + ctx.weather + x }`);
    expect(f.context).toEqual(['weather', 'hour']);
    expect(f.params.map((p) => p.name)).toEqual(['x', 'ctx.weather', 'ctx.hour']);
    // The host's arguments are read back in that order: 1 + 2 + 3.
    expect(runOnMachine(f, [1, 2, 3])).toBe(6);
  });

  it('a function can read how long the actor has been stuck and give up on a goal', () => {
    const f = fn(`fn f(x: f32) -> action ctx(stuck) { return select(lt(10, ctx.stuck), act_go_home(), act_wait()) }`);
    expect(f.context).toEqual(['stuck']);
    expect(decodeProposal(runOnMachine(f, [0, 0]) as number)).toEqual({ kind: 'wait', arg: 0 });
    expect(decodeProposal(runOnMachine(f, [0, 30]) as number)).toEqual({ kind: 'go_home', arg: 0 });
  });

  it('a function with no clause has no context, and reads none', () => {
    expect(fn(`fn f(x: f32) -> f32 { return x }`).context).toBeUndefined();
  });

  it('a decision can turn on the hour and the weather, and stays reproducible', () => {
    const f = fn(`fn f(hunger: f32) -> action ctx(hour, weather) {
      return select(lt(20, ctx.hour),
                    act_go_home(),
                    select(lt(0, ctx.weather), act_wait(), act_follow()))
    }`);
    const decide = (hour: number, weather: number) =>
      decodeProposal(runOnMachine(f, [0.5, hour, weather]) as number);
    expect(decide(21, 1)).toEqual({ kind: 'go_home', arg: 0 });
    expect(decide(9, 1)).toEqual({ kind: 'wait', arg: 0 });
    expect(decide(9, 0)).toEqual({ kind: 'follow', arg: 0 });

    // The lowered code decides identically — the context is just registers, so nothing new is needed.
    const lowered = toFunction(f, alu);
    for (const [hour, weather] of [
      [21, 1],
      [9, 1],
      [9, 0],
    ] as const) {
      expect(Object.is(lowered(0.5, hour, weather), runOnMachine(f, [0.5, hour, weather]))).toBe(true);
    }
  });
});

describe('what context refuses, by name', () => {
  it('refuses a field the clause did not declare', () => {
    expect(refusal(`fn f() -> f32 ctx(hour) { return ctx.weather }`)).toMatch(/does not name 'weather'/);
  });

  it('refuses a read with no clause at all', () => {
    expect(refusal(`fn f() -> f32 { return ctx.hour }`)).toMatch(/declares no context/);
  });

  it('refuses a field outside the vocabulary', () => {
    expect(refusal(`fn f() -> f32 ctx(temperature) { return ctx.temperature }`)).toMatch(
      /is not a context field; the ones there are: hour, weather, nearby, stuck/,
    );
  });

  it('refuses the namespace as a value', () => {
    expect(refusal(`fn f(x: f32) -> f32 { return ctx }`)).toMatch(/namespace, not a value/);
  });

  it('refuses the same field twice', () => {
    expect(refusal(`fn f() -> f32 ctx(hour, hour) { return ctx.hour }`)).toMatch(/named twice/);
  });
});
