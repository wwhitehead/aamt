// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Calls between library functions — "calls by content identity" (ADR-009 §5).
 *
 * The point of the phrase is that a call must pin the *content* of what it calls, so a replay
 * re-executes the bytecode the call was made against. Yare has no CALL instruction and no stack: every
 * program is total, which is what lets a model propose one safely. So a cross-module call is **inlined**,
 * and that gives the property for free — the callee's instructions become part of the caller's function,
 * so the caller's own 384-bit identity changes when the callee's content does.
 *
 * These tests pin that, plus the namespace rules that make it safe: a library function's bare call means
 * its *own* module's function, a name declared twice is refused rather than silently picked, and every
 * way a call can fail to resolve is refused by name.
 */
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import { compile, runOnMachine, toFunction, type CompiledFn, type CompiledModule } from '../src/index';
import { lcg } from './helpers';

const LENSES = `lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
`;

/** A library module: `module calm` plus whatever body the test wants in it. */
const calm = (body: string): string => `module calm\n${LENSES}${body}`;

function build(library: string[], src: string, name = 'f'): CompiledFn {
  const r = compile(`module main\n${LENSES}${src}`, { library });
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  const f = r.module.functions.find((x) => x.name === name);
  if (!f) throw new Error(`no fn ${name}`);
  return f;
}

function buildModule(library: string[], src: string): CompiledModule {
  const r = compile(`module main\n${LENSES}${src}`, { library });
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  return r.module;
}

function refusal(library: string[], src: string): string {
  const r = compile(`module main\n${LENSES}${src}`, { library });
  if (r.ok) throw new Error('expected a refusal, got a compile');
  return r.diagnostics.map((d) => d.message).join('\n');
}

describe('a module can call a function in another module', () => {
  it('inlines it, and computes what the two of them say together', () => {
    const f = build([calm('fn ease(x: f32) -> f32 { return x * 2.0 }')], `fn f(x: f32) -> f32 { return calm.ease(x) + 1.0 }`);
    expect(runOnMachine(f, [3])).toBe(7);
  });

  it('is bit-identical on the Machine and the lowered code', () => {
    const f = build(
      [calm('fn ease(x: f32) -> f32 { return x * x + 1.0 }')],
      `fn f(x: f32) -> f32 { return calm.ease(x) - calm.ease(0.5) }`,
    );
    const lowered = toFunction(f, alu);
    const rnd = lcg(23);
    for (let s = 0; s < 200; s++) {
      const x = rnd() * 8 - 4;
      expect(Object.is(lowered(x), runOnMachine(f, [x])), `sample ${s}`).toBe(true);
    }
  });

  it('shares the library’s records and lenses, so caller and callee agree on a shape', () => {
    // The library declares the record; the caller builds one — it can only do that because the shape was
    // merged — and passes a field. Both sides are checking against the same `Needs`.
    const f = build(
      [calm(`record Needs { hunger: f32, thirst: f32 }
fn worst(h: f32, t: f32) -> f32 { return max(h, t) }`)],
      `fn f(a: f32, b: f32) -> f32 {
        let n = Needs { hunger: a, thirst: b }
        return calm.worst(n.hunger, n.thirst)
      }`,
    );
    expect(runOnMachine(f, [1, 2])).toBe(2);
  });

  it('a library function’s bare call means its own module’s function, not the caller’s', () => {
    // Both modules define `helper`, and they disagree. `calm.ease` must get calm's.
    const f = build(
      [calm(`fn helper(x: f32) -> f32 { return x + 10.0 }
fn ease(x: f32) -> f32 { return helper(x) }`)],
      `fn helper(x: f32) -> f32 { return x + 100.0 }
fn f(x: f32) -> f32 { return calm.ease(x) + helper(x) }`,
    );
    expect(runOnMachine(f, [1])).toBe(112); // (1+10) + (1+100)
  });

  it('reaches a library function through another library function, and through a loop', () => {
    const f = build(
      [calm(`fn ease(x: f32) -> f32 { return x * 2.0 }`)],
      `fn f(x: f32) -> f32 {
        let total: f32 = 0.0
        for i in 0..3 { total = total + calm.ease(x) }
        return total
      }`,
    );
    expect(runOnMachine(f, [1.5])).toBe(9);
  });
});

describe('the caller’s identity is the callee’s content', () => {
  /** The bytes a function's identity is taken from: its instruction words and its constant pool. */
  const code = (f: CompiledFn): string => JSON.stringify([Array.from(f.program.words), f.program.constants]);

  it('changes the caller’s bytecode when only the library changes', () => {
    // The caller's source is identical in both. Its compiled program is not — which is the whole
    // property: a call pins the content of what it calls, so a replay cannot silently pick up a new
    // callee.
    const src = `fn f(x: f32) -> f32 { return calm.ease(x) }`;
    const before = buildModule([calm('fn ease(x: f32) -> f32 { return x * 2.0 }')], src);
    const after = buildModule([calm('fn ease(x: f32) -> f32 { return x * 3.0 }')], src);
    expect(code(before.functions[0]!)).not.toBe(code(after.functions[0]!));
    expect(runOnMachine(before.functions[0]!, [2])).toBe(4);
    expect(runOnMachine(after.functions[0]!, [2])).toBe(6);
  });

  it('is unchanged when the library changes somewhere the call does not reach', () => {
    const src = `fn f(x: f32) -> f32 { return calm.ease(x) }`;
    const body = 'fn ease(x: f32) -> f32 { return x * 2.0 }\n';
    const before = buildModule([calm(body)], src);
    const after = buildModule([calm(`${body}fn unused(x: f32) -> f32 { return x }`)], src);
    expect(code(before.functions[0]!)).toBe(code(after.functions[0]!));
  });
});


describe('what a cross-module call refuses, by name', () => {
  it('refuses a module that is not in the library', () => {
    expect(refusal([], `fn f(x: f32) -> f32 { return calm.ease(x) }`)).toMatch(
      /calm is not a module this one was compiled against: pass its source in compile\(\)'s library option\./,
    );
  });

  it('refuses a function the module does not have', () => {
    expect(refusal([calm('fn ease(x: f32) -> f32 { return x }')], `fn f(x: f32) -> f32 { return calm.nope(x) }`)).toMatch(
      /calm has no function 'nope'\./,
    );
  });

  it('refuses a library module that does not compile on its own, and says which one', () => {
    expect(
      refusal([calm('fn ease(x: f32) -> f32 { return nowhere(x) }')], `fn f(x: f32) -> f32 { return calm.ease(x) }`),
    ).toMatch(/library module calm does not compile on its own: unknown function 'nowhere'\./);
    expect(refusal([calm('fn ease(x: f32) -> f32 { return x ') ], `fn f(x: f32) -> f32 { return x }`)).toMatch(
      /library module calm does not parse/,
    );
  });

  it('refuses a library module that has this module’s name', () => {
    expect(
      refusal([`module main\n${LENSES}fn ease(x: f32) -> f32 { return x }`], `fn f(x: f32) -> f32 { return x }`),
    ).toMatch(/library module main has this module's name/);
  });

  it('refuses two modules that disagree about a name they both declare', () => {
    const other = `module strain\nlens technical = (a, b, c, d)\nfn g(x: f32) -> f32 { return x }`;
    expect(
      refusal([calm('fn ease(x: f32) -> f32 { return x }'), other], `fn f(x: f32) -> f32 { return calm.ease(x) }`),
    ).toMatch(/lens technical is declared twice/);
    const shapes = [
      calm(`record Needs { hunger: f32 }\nfn ease(x: f32) -> f32 { return x }`),
      `module strain\n${LENSES}record Needs { hunger: f32, thirst: f32 }\nfn g(x: f32) -> f32 { return x }`,
    ];
    expect(refusal(shapes, `fn f(x: f32) -> f32 { return calm.ease(x) }`)).toMatch(/record Needs is declared twice/);
  });

  it('refuses a local named after a library module, which would make the call ambiguous', () => {
    expect(
      refusal([calm('fn ease(x: f32) -> f32 { return x }')], `fn f(calm: f32) -> f32 { return calm.ease(1.0) }`),
    ).toMatch(/'calm' is a module in the library, so a local cannot be named after it\./);
  });

  it('refuses a dotted path deeper than module.fn', () => {
    expect(refusal([calm('fn ease(x: f32) -> f32 { return x }')], `fn f(x: f32) -> f32 { return calm.a.b(x) }`)).toMatch(
      /a cross-module call names one module and one function: module\.fn\(…\)\./,
    );
  });

  it('refuses a library function reaching out of its own module', () => {
    // The library is **closed**: each module is compiled and verified on its own, so a call graph that
    // stays inside it is total by construction. A library function calling the caller's `helper` fails
    // that verification — and the same rule is applied when inlining, so the callee means the same thing
    // whether it is verified alone or folded into a caller.
    const lib = calm('fn ease(x: f32) -> f32 { return helper(x) }');
    expect(refusal([lib], `fn helper(x: f32) -> f32 { return x }\nfn f(x: f32) -> f32 { return calm.ease(x) }`)).toMatch(
      /library module calm does not compile on its own: unknown function 'helper'\./,
    );
  });

  it('refuses a library function that declares a ctx clause, rather than reading the caller’s', () => {
    expect(
      refusal([calm('fn ease(x: f32) -> f32 ctx(hour) { return x + ctx.hour }')], `fn f(x: f32) -> f32 { return calm.ease(x) }`),
    ).toMatch(/calm\.ease declares ctx\(hour\)/);
  });
});
