// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { makeReg } from '@aamt/vortex-vm';
import { nodeSha384 } from '@aamt/container/node';
import { MAX_EXPR_HEIGHT, MAX_NESTING, admit, invoke, packModule } from '../src/index';
import { lcg } from './helpers';

/**
 * Admission (design §9): a model proposes Yare; it runs only if it earns it.
 * The gate from the design: "admission rejects a fuzzed corpus of tainted /
 * unbounded programs" — and never crashes doing so.
 */

const HEAD = `module proposal
lens technical = (thought, energy, resonance, action)
lens wisdom    = (thought, emotion, reason, action)
frequency cap = capacity(0.5)
`;

const GOOD = `${HEAD}
fn settle(a: tera<technical>, b: tera<technical>) -> tera<technical> weight 8 under cap {
  return geodesic(a, b, 0.25)
}
fn calm(a: tera<technical>) -> f32 weight 2 under cap { return coherence(a) * 0.5 + 0.5 }`;

const reasons = (src: unknown, limits = {}): string => {
  const a = admit(src, limits);
  return a.admitted ? '' : a.reasons.join('\n');
};

describe('a well-formed proposal', () => {
  it('is admitted with a report, and runs from a container', () => {
    const a = admit(GOOD);
    expect(a.admitted).toBe(true);
    if (!a.admitted) return;
    expect(a.report).toMatchObject({ functions: 2, paritySamples: 64 });
    const x = makeReg([0.9, 0.1, 0.5, 0.5]);
    const y = makeReg([0.1, 0.9, 0.5, 0.5]);
    expect(invoke(packModule(a.module, nodeSha384), 'calm', [x])).toBeTypeOf('number');
    expect(invoke(packModule(a.module, nodeSha384), 'settle', [x, y])).toHaveProperty('theta');
  });
});

describe('the hostile corpus: every class refused, none crashes', () => {
  const BIG = { maxSourceBytes: 1_000_000 };
  const CASES: readonly (readonly [string, unknown, RegExp, object?])[] = [
    ['not text', 42, /source text/],
    ['an object pretending to be source', { toString: () => GOOD }, /source text/],
    ['oversized source', `${HEAD}// ${'x'.repeat(70_000)}`, /bytes; the limit is 65536/],
    [
      'parentheses nested 100,000 deep',
      `${HEAD}fn f(x: f32) -> f32 weight 1 under cap { return ${'('.repeat(100_000)}x${')'.repeat(100_000)} }`,
      new RegExp(`deeper than ${MAX_NESTING}`),
      BIG,
    ],
    [
      'a unary chain 100,000 long',
      `${HEAD}fn f(x: f32) -> f32 weight 1 under cap { return ${'-'.repeat(100_000)}x }`,
      new RegExp(`deeper than ${MAX_NESTING}`),
      BIG,
    ],
    [
      'an operator chain 10,000 long',
      `${HEAD}fn f(x: f32) -> f32 weight 1 under cap { return x${' + x'.repeat(10_000)} }`,
      new RegExp(`more than ${MAX_EXPR_HEIGHT}`),
    ],
    ['direct recursion', `${HEAD}fn f(x: f32) -> f32 weight 1 under cap { return f(x) }`, /recursion: f → f/],
    [
      'an inlining chain 40 functions deep',
      `${HEAD}${Array.from({ length: 40 }, (_, i) => `fn f${i}(x: f32) -> f32 weight 1 under cap { return ${i === 39 ? 'x * 2' : `f${i + 1}(x)`} }`).join('\n')}`,
      /calls nest deeper than 32/,
    ],
    [
      'an action that does not state its cost',
      `${HEAD}fn f(a: tera<technical>) -> f32 { return ri(a) }`,
      /does not declare its cost/,
    ],
    [
      'an action that is not evenly yoked',
      `${HEAD}fn f(a: tera<technical>) -> f32 weight 40 under cap { return ri(a) }`,
      /not evenly yoked/,
    ],
    [
      'a proposal that addresses memory',
      `${HEAD}fn f(c: coord) -> page weight 1 under cap { return page(c) }`,
      /not granted \(a proposal reasons about meaning/,
    ],
    [
      'meaning turned into an address',
      `${HEAD}fn f(a: tera<technical>) -> page weight 1 under cap { return parent_page(meji(a)) }`,
      /meaning never becomes an address/,
    ],
    [
      'two lenses silently merged',
      `${HEAD}fn f(a: tera<technical>, b: tera<wisdom>) -> f32 weight 1 under cap { return fr(a, b) }`,
      /lens mismatch/,
    ],
    [
      'too many functions',
      `${HEAD}${Array.from({ length: 65 }, (_, i) => `fn g${i}(a: tera<technical>) -> f32 weight 1 under cap { return ri(a) }`).join('\n')}`,
      /65 functions; the limit is 64/,
    ],
    [
      'a function too long',
      `${HEAD}fn f(x: f32) -> f32 weight 1 under cap {\n${Array.from({ length: 300 }, (_, i) => `let v${i} = ${i === 0 ? 'x' : `v${i - 1}`} * 1.5 + 1`).join('\n')}\nreturn v299 }`,
      /more than 256 registers/,
    ],
    [
      'a function over a lowered instruction limit',
      `${HEAD}fn f(x: f32) -> f32 weight 1 under cap {\n${Array.from({ length: 40 }, (_, i) => `let v${i} = ${i === 0 ? 'x' : `v${i - 1}`} * 1.5`).join('\n')}\nreturn v39 }`,
      /instructions; the limit is 50/,
      { maxInstructionsPerFunction: 50 },
    ],
    [
      'an identifier smuggling a $',
      `${HEAD}fn f(x$: f32) -> f32 weight 1 under cap { return x$ }`,
      /unexpected character '\$'/,
    ],
    [
      'a homoglyph identifier',
      `${HEAD}fn ｆ(x: f32) -> f32 weight 1 under cap { return x }`,
      /unexpected character/,
    ],
    [
      'a NUL byte',
      `${HEAD}fn f(x: f32) -> f32 weight 1 under cap { return x }\u0000`,
      /unexpected character/,
    ],
    ['an empty proposal', HEAD, /defines no functions/],
  ];

  for (const [name, src, why, limits] of CASES) {
    it(name, () => {
      let result: string | undefined;
      expect(() => (result = reasons(src, limits))).not.toThrow();
      expect(result).toMatch(why);
    });
  }

  it('grants the fabric only when explicitly asked', () => {
    const src = `${HEAD}fn f(c: coord) -> page weight 1 under cap { return page(c) }`;
    expect(admit(src, { allow: new Set(['page']) }).admitted).toBe(true);
  });
});

describe('random fuzz: admit never throws, and admits nothing it should not', () => {
  const ATOMS = [
    'fn',
    'let',
    'return',
    'weight',
    'under',
    'cap',
    'as',
    'technical',
    'wisdom',
    'tera<technical>',
    'f32',
    'u32',
    'coord',
    'page',
    'a',
    'b',
    'x',
    'f',
    'g',
    'ri',
    'fr',
    'geodesic',
    'page',
    'meji',
    'select',
    'lt',
    'osc',
    'duplex',
    'resonate',
    'swap',
    '(',
    ')',
    '{',
    '}',
    ',',
    ':',
    '->',
    '=',
    '+',
    '-',
    '*',
    '/',
    '.',
    ';',
    '<',
    '>',
    '0',
    '1',
    '0.5',
    '1e308',
    '-0',
    '@tera',
    '/*',
    '//',
    '\n',
  ];

  it('token soup: 2,000 seeded programs', () => {
    const rnd = lcg(0xf00d);
    let admitted = 0;
    for (let i = 0; i < 2000; i++) {
      const body = Array.from(
        { length: 1 + Math.floor(rnd() * 60) },
        () => ATOMS[Math.floor(rnd() * ATOMS.length)],
      ).join(' ');
      let a: ReturnType<typeof admit> | undefined;
      expect(() => (a = admit(`${HEAD}${body}`))).not.toThrow();
      if (a!.admitted) admitted++;
    }
    expect(admitted).toBeLessThan(2000);
  });

  it('mutations of a good proposal: 2,000 deletions, duplications and swaps', () => {
    const tokens = GOOD.split(/(\s+)/);
    const rnd = lcg(0xbeef);
    for (let i = 0; i < 2000; i++) {
      const t = [...tokens];
      for (let k = 0; k < 1 + Math.floor(rnd() * 3); k++) {
        const j = Math.floor(rnd() * t.length);
        const r = rnd();
        if (r < 0.33) t.splice(j, 1);
        else if (r < 0.66) t.splice(j, 0, t[Math.floor(rnd() * t.length)]!);
        else [t[j], t[(j + 1) % t.length]] = [t[(j + 1) % t.length]!, t[j]!];
      }
      const src = t.join('');
      let a: ReturnType<typeof admit> | undefined;
      expect(() => (a = admit(src))).not.toThrow();
      // Whatever survives mutation and is admitted is still yoked and still keeps off the fabric.
      if (a!.admitted) {
        for (const fn of a!.module.functions) {
          expect(fn.yoke).toBeDefined();
          expect(fn.code.some((c) => c.builtin.name === 'page' || c.builtin.name === 'parent_page')).toBe(
            false,
          );
        }
      }
    }
  });
});
