// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  BUILTINS,
  FABRIC_TYPES,
  INDEX_TYPE,
  INTERNAL,
  SCALAR_TYPES,
  WEIGHTS,
  compile,
  parse,
  YareSyntaxError,
  type Builtin,
} from '../src/index';

const LENSES = `lens wisdom = (thought, emotion, reason, action)
lens technical = (thought, energy, resonance, action)
frequency cap = capacity(0.5)`;

/** Compile a module body and return its diagnostics as "line:col message" strings. */
function errors(body: string): string[] {
  const r = compile(`module t\n${LENSES}\n${body}`);
  return r.diagnostics.map((d) => `${d.line - 4}:${d.col} ${d.message}`);
}

const ok = (body: string): void => expect(errors(body)).toEqual([]);

describe('syntax', () => {
  it('parses the design-doc shape: lenses, consts, frequencies, @tera, yoke', () => {
    const ast = parse(`module nightowl.mood
lens technical = (thought, energy, resonance, action)
const settle: f32 = 0.15
frequency mood_cap = capacity(0.5)
@tera(technical: 0.62, 0.40, 0.81, 0.30)
fn drift(s: tera<technical>, goal: tera<technical>) -> tera<technical> weight 12 under mood_cap {
  let next = geodesic(s, goal, settle);
  return next
}`);
    expect(ast.name).toBe('nightowl.mood');
    expect(ast.decls.map((d) => d.kind)).toEqual(['lens', 'const', 'frequency', 'fn']);
  });

  it('reports position and expectation on a syntax error', () => {
    expect(() => parse('module m\nlens a = (x, y, z)')).toThrow(YareSyntaxError);
    expect(compile('module m\nlens a = (x, y, z)').diagnostics[0]).toMatchObject({
      line: 2,
      message: "expected ',', found ')'.",
    });
    expect(compile('module m\nfn f( -> f32 { return 1 }').diagnostics[0]!.message).toMatch(
      /expected a parameter name/,
    );
    expect(compile('module m\n/* never closed').diagnostics[0]!.message).toMatch(/unterminated/);
  });
});

describe('lenses: two valid readings, never silently merged', () => {
  it('rejects mixing lenses in one builtin and names the fix', () => {
    expect(errors('fn f(a: tera<wisdom>, b: tera<technical>) -> f32 { return fr(a, b) }')[0]).toMatch(
      /lens mismatch — tera<wisdom> and tera<technical>.*as wisdom/,
    );
  });
  it('accepts an explicit re-read with as, at no instruction cost', () => {
    const r = compile(
      `module t\n${LENSES}\nfn f(a: tera<wisdom>, b: tera<technical>) -> f32 { return fr(a as technical, b) }`,
    );
    expect(r.ok && r.module.functions[0]!.code.map((c) => c.builtin.name)).toEqual(['fr']);
  });
  it('requires a lens on every tera and a declared one', () => {
    expect(errors('fn f(a: tera) -> f32 { return ri(a) }')[0]).toMatch(/tera needs a lens/);
    expect(errors('fn f(a: tera<mystic>) -> f32 { return ri(a) }')[0]).toMatch(/unknown lens 'mystic'/);
  });
  it('checks declared result lenses', () => {
    expect(
      errors('fn f(a: tera<wisdom>, b: tera<wisdom>) -> tera<technical> { return geodesic(a, b, 0.5) }')[0],
    ).toMatch(/declares -> tera<technical> but returns tera<wisdom>/);
  });
  it('rejects a lens that repeats an axis', () => {
    expect(compile('module t\nlens bad = (a, b, a, c)').diagnostics[0]!.message).toMatch(/repeats an axis/);
  });
});

describe('coordinate classes', () => {
  it('refuses per-axis distances where probability coordinates are expected', () => {
    expect(
      errors(
        'fn f(a: tera<wisdom>, b: tera<wisdom>) -> tera<wisdom> { return make(axis_fr(a, b), wisdom) }',
      )[0],
    ).toMatch(/must be vec4, got fr4: fr4 is per-axis Fisher–Rao distances/);
  });
  it('refuses a semantic cell where a page is expected (receipt 3.1)', () => {
    expect(errors('fn f(a: tera<wisdom>) -> page { return parent_page(meji(a)) }')[0]).toMatch(
      /must be page, got cell: meaning never becomes an address/,
    );
  });
  it('refuses probability coordinates where a lattice coordinate is expected', () => {
    expect(errors('fn f(a: tera<wisdom>) -> page { return page(v(a)) }')[0]).toMatch(
      /must be coord, got vec4: meaning never becomes an address/,
    );
  });
  it('holds the one rule over the whole table: no builtin turns a non-fabric value into a fabric one', () => {
    for (const b of BUILTINS) {
      if (!FABRIC_TYPES.has(b.result as never)) continue;
      for (const p of b.params) {
        if (p.k === 'value')
          expect(FABRIC_TYPES.has(p.type as never), `${b.name} takes ${p.type}`).toBe(true);
      }
    }
  });
});

describe('the gather index: only the host or a literal names a row (ADR-021)', () => {
  const E = 'weights E: f32[16, 8] = "embed"\n';
  /** A parameter list and argument list that call builtin `b` with fresh parameters. */
  const callOf = (b: Builtin): { params: string; call: string } => {
    const params: string[] = [];
    const args: string[] = [];
    b.params.forEach((p, i) => {
      if (p.k === 'value') {
        params.push(
          `a${i}: ${p.type === 'tera' ? 'tera<wisdom>' : p.type === 'duplex' ? 'duplex<lead: wisdom>' : p.type}`,
        );
        args.push(`a${i}`);
      } else if (p.k === 'imm')
        // A *valid* immediate, per param. This used to be `'0.5'` for everything but `n`, which is right
        // for the unit-valued immediates and wrong for `lane` — and a builtin whose own immediate was
        // rejected reported that error instead of the one the caller of this helper is asking about.
        args.push(p.name === 'n' ? '4' : p.name === 'lane' ? '1' : '0.5');
      else if (p.k === 'lens') args.push('wisdom');
    });
    return { params: params.join(', '), call: `${b.name}(${args.join(', ')})` };
  };

  it('holds over the whole table: no row produces a token, and only wrow takes one', () => {
    for (const b of [...BUILTINS, ...INTERNAL, ...WEIGHTS]) {
      expect(b.result, `${b.name} returns a token`).not.toBe(INDEX_TYPE);
      const takes = b.params.some((p) => p.k === 'value' && p.type === INDEX_TYPE);
      expect(takes, `${b.name} takes a token`).toBe(b.name === 'wrow');
    }
    // The compiler-internal rows that write a u32 slot from nothing: constants only.
    expect(INTERNAL.filter((b) => b.params.length && b.params.every((p) => p.k === 'imm'))).toHaveLength(2);
  });

  it('refuses every builtin’s result as a row, executably', () => {
    let tried = 0;
    for (const b of BUILTINS) {
      if (b.result === 'tera' || b.result === 'tera-of-lens-arg') continue;
      const { params, call } = callOf(b);
      const got = errors(`${E}fn f(${params}) -> vec4 { return wrow(E, ${call}, 0) }`);
      expect(got[0], b.name).toMatch(/row must be a token/);
      tried++;
    }
    expect(tried).toBeGreaterThan(25);
  });

  it('refuses a parameter of every other type as a row, and every other type as a token', () => {
    for (const t of SCALAR_TYPES) {
      if (t === INDEX_TYPE) continue;
      expect(errors(`${E}fn f(x: ${t}) -> vec4 { return wrow(E, x, 0) }`)[0], t).toMatch(
        new RegExp(`row must be a token, got ${t}: a token is a parameter the host supplies`),
      );
      expect(errors(`${E}fn f(x: ${t}) -> vec4 { let k: token = x\n return wrow(E, k, 0) }`)[0], t).toMatch(
        `let k: token = ${t}`,
      );
    }
    expect(errors(`${E}fn f(a: tera<wisdom>) -> vec4 { return wrow(E, a, 0) }`)[0]).toMatch(
      /row must be a token/,
    );
    expect(errors(`${E}fn f(a: tera<wisdom>) -> vec4 { return wrow(E, ri(a) * 4, 0) }`)[0]).toMatch(
      /row must be a token, got f32/,
    );
  });

  it('gives a token no arithmetic, no select, no conversion, no other use and no return', () => {
    const P = `${E}fn f(t: token, u: token, c: u32, a: tera<wisdom>)`;
    expect(errors(`${P} -> vec4 { return wrow(E, t + 1, 0) }`)[0]).toMatch(
      /tokens and registers have no arithmetic/,
    );
    expect(errors(`${P} -> vec4 { return wrow(E, -t, 0) }`)[0]).toMatch(/no arithmetic/);
    expect(errors(`${P} -> vec4 { return wrow(E, select(c, t, u), 0) }`)[0]).toMatch(
      /select cannot choose a token/,
    );
    expect(errors(`${P} -> vec4 { return wrow(E, select(lt(ri(a), 0.5), t, 3), 0) }`)[0]).toMatch(
      /select cannot choose a token/,
    );
    expect(errors(`${P} -> vec4 { return wrow(E, t as wisdom, 0) }`)[0]).toMatch(/nothing else converts/);
    expect(errors(`${P} -> u32 { return state_dist(t, t) }`)[0]).toMatch(/must be cell, got token/);
    expect(errors(`${P} -> u32 { return sector(t, 4) }`)[0]).toMatch(/must be phase, got token/);
    expect(errors(`${P} -> f32 { return select(t, 1.0, 2.0) }`)[0]).toMatch(/condition is a u32/);
    expect(errors(`${E}fn f(t: token) -> token { return t }`)[0]).toMatch(
      /returns a token; no function produces one/,
    );
    expect(errors(`${E}fn f() -> token { return 3 }`)[0]).toMatch(/returns a token/);
    expect(errors(`${E}const K: token = 3`)[0]).toMatch(/a const is f32 or u32/);
    expect(errors(`${E}fn token(x: f32) -> f32 { return x }`)[0]).toMatch(/builtin or type name/);
  });

  it('admits exactly the two sources: a parameter, and a literal checked against the rows', () => {
    ok(`${E}fn f(t: token) -> vec4 { return wrow(E, t, 4) }`);
    ok(`${E}fn f() -> vec4 { let k: token = 3\n return wrow(E, k, 0) }`);
    ok(`${E}const K: u32 = 15\nfn f() -> vec4 { return wrow(E, K, 0) }`);
    ok(
      `${E}fn g(t: token) -> vec4 { return wrow(E, t, 0) }\nfn f(t: token) -> vec4 { return g(t) }\nfn h() -> vec4 { return g(2) }`,
    );
    expect(errors(`${E}fn f() -> vec4 { return wrow(E, 16, 0) }`)[0]).toMatch(
      /row 16 is outside a \[16, 8\] tensor/,
    );
    expect(errors(`${E}fn f() -> vec4 { let k: token = 16\n return wrow(E, k, 0) }`)[0]).toMatch(
      /row 16 is outside/,
    );
    expect(errors(`${E}fn f() -> vec4 { return wrow(E, 1.5, 0) }`)[0]).toMatch(/row 1.5 is outside/);
    expect(
      errors(`${E}fn g(t: token) -> vec4 { return wrow(E, t, 0) }\nfn h() -> vec4 { return g(99) }`)[0],
    ).toMatch(/row 99 is outside/);
  });
});

describe('totality', () => {
  it('rejects direct and mutual recursion, naming the cycle', () => {
    expect(errors('fn f(a: tera<wisdom>) -> f32 { return f(a) }')[0]).toMatch(/recursion: f → f/);
    expect(
      errors('fn f(a: tera<wisdom>) -> f32 { return g(a) }\nfn g(a: tera<wisdom>) -> f32 { return f(a) }')[0],
    ).toMatch(/recursion: f → g → f/);
  });
  it('requires one return, last', () => {
    expect(errors('fn f(a: tera<wisdom>) -> f32 { let x = ri(a) }')[0]).toMatch(/must end with return/);
    expect(errors('fn f(a: tera<wisdom>) -> f32 { return ri(a)\n return ri(a) }')[0]).toMatch(
      /return must be the last statement/,
    );
  });
});

describe('the yoke (WP-02)', () => {
  it('accepts weight / frequency ≤ 1 and rejects more, with the numbers', () => {
    ok('fn f(a: tera<wisdom>) -> f32 weight 32 under cap { return ri(a) }');
    expect(errors('fn f(a: tera<wisdom>) -> f32 weight 33 under cap { return ri(a) }')[0]).toMatch(
      /not evenly yoked: weight 33 \/ frequency cap = 32 is 1\.031 > 1/,
    );
  });
  it('requires a declared, positive frequency', () => {
    expect(errors('fn f(a: tera<wisdom>) -> f32 weight 1 under nothing { return ri(a) }')[0]).toMatch(
      /not a declared frequency/,
    );
    expect(errors('frequency dead = capacity(0)')[0]).toMatch(/must be positive/);
  });
  it('evaluates agent_frequency = RI · BC · 64', () => {
    ok(
      'frequency f = agent_frequency(0.5, 0.5)\nfn g(a: tera<wisdom>) -> f32 weight 16 under f { return ri(a) }',
    );
    expect(
      errors(
        'frequency f = agent_frequency(0.5, 0.5)\nfn g(a: tera<wisdom>) -> f32 weight 17 under f { return ri(a) }',
      )[0],
    ).toMatch(/1\.063 > 1/);
  });
});

describe('immediates and the limits of phase 1', () => {
  it('folds constant arithmetic into an immediate', () => {
    const r = compile(
      `module t\n${LENSES}\nconst half: f32 = 1 / 2\nfn f(a: tera<wisdom>, b: tera<wisdom>) -> tera<wisdom> { return geodesic(a, b, half * 0.5 + 0.25) }`,
    );
    expect(r.ok && r.module.functions[0]!.code[0]!.insn.imm).toBe(0.5);
  });
  it('range-checks immediates', () => {
    expect(
      errors('fn f(a: tera<wisdom>, b: tera<wisdom>) -> tera<wisdom> { return geodesic(a, b, 1.5) }')[0],
    ).toMatch(/t must be in \[0, 1\], got 1\.5/);
    expect(errors('fn f(a: tera<wisdom>) -> u32 { return vetoed(a, 0) }')[0]).toMatch(
      /floor must be in \(0, 1\)/,
    );
    expect(errors('fn f(x: vec4) -> f32 { return nu(x, 0) }')[0]).toMatch(/kappa must be in \(0, 1\]/);
  });
  it('requires immediates to be constants', () => {
    expect(
      errors('fn f(a: tera<wisdom>, b: tera<wisdom>) -> tera<wisdom> { return geodesic(a, b, ri(a)) }')[0],
    ).toMatch(/is a VM immediate and must be a compile-time constant/);
  });
  it('phase 3 lifts the phase 1 limit: runtime f32 arithmetic and constant results compile', () => {
    const r = compile(
      `module t\n${LENSES}\nfn f(a: tera<wisdom>) -> f32 { return ri(a) * 2 - -coherence(a) }\nfn g(a: tera<wisdom>) -> f32 { return 0.5 }`,
    );
    if (!r.ok) throw new Error(r.diagnostics[0]!.message);
    const [f, g] = r.module.functions;
    expect(f!.code.map((c) => c.builtin.name)).toEqual([
      'ri',
      '$const_f',
      '$mul',
      'coherence',
      '$const_f',
      '$mul',
      '$sub',
    ]);
    expect(g!.code.map((c) => c.builtin.name)).toEqual(['$const_f']);
  });
  it('keeps the limits that remain: no arithmetic outside f32, and no literal forges a register, cell or page', () => {
    expect(errors('fn f(a: tera<wisdom>) -> f32 { return fr(a, 0.5) }')[0]).toMatch(
      /must be a tera, not a constant/,
    );
    expect(errors('fn f(a: tera<wisdom>) -> u32 { return meji(a) + 1 }')[0]).toMatch(
      /arithmetic is on f32 only/,
    );
    expect(errors('fn f(p: phase, q: phase) -> phase { return p + q }')[0]).toMatch(
      /phases advance with advance/,
    );
    expect(errors('fn f(a: tera<wisdom>) -> cell { return 3 }')[0]).toMatch(/a constant cannot become cell/);
    expect(errors('fn f(a: tera<wisdom>) -> page { return parent_page(12) }')[0]).toMatch(
      /a constant cannot become page/,
    );
    expect(errors('fn f(a: tera<wisdom>) -> u32 { return 1.5 }')[0]).toMatch(
      /u32 constant: 1\.5 is not a u32/,
    );
  });
});

describe('names', () => {
  it('rejects duplicates, reserved words, redeclared builtins and module-level shadowing', () => {
    expect(errors('const x: f32 = 1\nconst x: f32 = 2')[0]).toMatch(/already declared at/);
    expect(errors('const class: f32 = 1')[0]).toMatch(/reserved/);
    expect(errors('fn fr(a: tera<wisdom>) -> f32 { return ri(a) }')[0]).toMatch(/builtin or type name/);
    expect(errors('fn f(cap: tera<wisdom>) -> f32 { return ri(cap) }')[0]).toMatch(
      /shadows a module-level name/,
    );
    expect(errors('fn f(a: tera<wisdom>) -> f32 { let x = ri(a)\n let x = ri(a)\n return x }')[0]).toMatch(
      /bound once/,
    );
  });
  it('allows builtin names as local values', () => {
    ok('fn f(v: tera<wisdom>) -> f32 { let page = ri(v)\n return page }');
  });
  it('reports every failing function, not just the first', () => {
    expect(
      errors('fn f(a: tera) -> f32 { return ri(a) }\nfn g(a: tera<wisdom>) -> f32 { return nope(a) }'),
    ).toHaveLength(2);
  });
});
