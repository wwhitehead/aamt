// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Examples in the source, checked at admission.
 *
 * A Yare function can say what it returns: `example ease(3.0) == 6.0`. The point is that this is **not a
 * comment** — admission runs it and compares bit-for-bit, so a module whose examples do not hold is
 * refused before it runs anywhere. The arguments and the claimed value are compile-time constants, which
 * is what makes an example checkable with no host, no clock and no randomness.
 *
 * The division of labour is the design's: the *checker* proves the shape (the function is in this module,
 * the arity matches, both sides are constants of the right type), and *admission* runs it. So a wrong
 * example still compiles — it is a claim about behaviour, not a type error — and it is exactly what
 * admission is for.
 */
import { describe, expect, it } from 'vitest';
import { admit } from '../src/admit';
import { compile } from '../src/compile';

const MODULE = `module ex
lens technical = (thought, energy, resonance, action)
lens wisdom = (thought, emotion, reason, action)
`;

const compiled = (src: string) => {
  const r = compile(`${MODULE}${src}`);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  return r.module;
};

const refusal = (src: string): string => {
  const r = compile(`${MODULE}${src}`);
  if (r.ok) throw new Error('expected a refusal, got a compile');
  return r.diagnostics.map((d) => d.message).join('\n');
};

/** Admit without a yoke, so an example's source stays about the example. */
const admitHere = (src: string) => admit(`${MODULE}${src}`, { requireYoke: false });

describe('an example is carried on the module', () => {
  it('names the function, its literal arguments, and the claimed value', () => {
    const m = compiled(`fn ease(x: f32) -> f32 { return x * 2.0 }
example ease(3.0) == 6.0
example ease(0.5) == 1.0`);
    expect(m.examples.map(({ fn, args, expected }) => ({ fn, args, expected }))).toEqual([
      { fn: 'ease', args: [3], expected: 6 },
      { fn: 'ease', args: [0.5], expected: 1 },
    ]);
    // The claim carries where it was written, so a check that fails can point at it.
    expect(m.examples[0]!.span).toEqual({ line: 5, col: 1 });
  });

  it('takes a proposal form as the claimed value, because a proposal word is a constant', () => {
    const m = compiled(`fn pick(h: f32) -> action { return select(lt(0.5, h), act_go_home(), act_wait()) }
example pick(0.9) == act_go_home()
example pick(0.1) == act_wait()`);
    expect(m.examples.map(({ fn, args, expected }) => ({ fn, args, expected }))).toEqual([
      { fn: 'pick', args: [0.9], expected: 4 },
      { fn: 'pick', args: [0.1], expected: 3 },
    ]);
  });

  it('carries no examples when the source makes no claim', () => {
    expect(compiled(`fn ease(x: f32) -> f32 { return x }`).examples).toEqual([]);
  });
});

describe('admission runs them', () => {
  it('admits a module whose examples hold, and says how many it ran', () => {
    const a = admitHere(`fn ease(x: f32) -> f32 { return x * 2.0 }
example ease(3.0) == 6.0
example ease(0.5) == 1.0`);
    expect(a.admitted).toBe(true);
    expect(a.admitted === true && a.report.examples).toBe(2);
  });

  it('refuses a module whose example does not hold, and shows both values', () => {
    const a = admitHere(`fn ease(x: f32) -> f32 { return x * 2.0 }
example ease(3.0) == 7.0`);
    expect(a.admitted).toBe(false);
    expect(a.admitted === false && a.reasons.join('\n')).toMatch(
      /example ease\(3\) == 7, but it returns 6\./,
    );
  });

  it('catches a function that is wrong but self-consistent — parity cannot, an example can', () => {
    // The Machine and the lowered code agree perfectly: they both add instead of multiply. Only the
    // author's own claim says what the answer was supposed to be.
    const src = `fn ease(x: f32) -> f32 { return x + 2.0 }
example ease(3.0) == 6.0`;
    expect(admitHere(src).admitted).toBe(false);
    expect(admitHere(`fn ease(x: f32) -> f32 { return x * 2.0 }
example ease(3.0) == 6.0`).admitted).toBe(true);
  });

  it('checks a decision’s own cases: the proposal a program chooses, stated in its source', () => {
    const good = `fn pick(h: f32) -> action { return select(lt(0.5, h), act_go_home(), act_wait()) }
example pick(0.9) == act_go_home()`;
    expect(admitHere(good).admitted).toBe(true);
    const wrong = `fn pick(h: f32) -> action { return select(lt(0.5, h), act_wait(), act_go_home()) }
example pick(0.9) == act_go_home()`;
    const a = admitHere(wrong);
    expect(a.admitted).toBe(false);
    expect(a.admitted === false && a.reasons.join('\n')).toMatch(/example pick\(0\.9\) == 4, but it returns 3\./);
  });

  it('compares exactly, not approximately: a claim is bit-for-bit', () => {
    // `x / 3.0` is 0.3333333333333333 as a double; the claim below is one digit short. An example that
    // passed "close enough" would not be a claim about the program at all.
    const a = admitHere(`fn third(x: f32) -> f32 { return x / 3.0 }
example third(1.0) == 0.333333333333333`);
    expect(a.admitted).toBe(false);
    expect(a.admitted === false && a.reasons.join('\n')).toMatch(/but it returns 0\.3333333333333333\./);
    expect(admitHere(`fn third(x: f32) -> f32 { return x / 3.0 }
example third(1.0) == 0.3333333333333333`).admitted).toBe(true);
  });
});


describe('what an example refuses, by name', () => {
  it('refuses a function that is not in this module', () => {
    expect(refusal(`fn ease(x: f32) -> f32 { return x }\nexample nowhere(1.0) == 1.0`)).toMatch(
      /example nowhere\(…\) names no function in this module: an example checks this module's own functions\./,
    );
  });

  it('refuses the wrong number of arguments', () => {
    expect(refusal(`fn ease(x: f32) -> f32 { return x }\nexample ease(1.0, 2.0) == 1.0`)).toMatch(
      /example ease\(…\) has 2 argument\(s\); ease takes 1\./,
    );
  });

  it('refuses an argument that is itself a call, and says what an example may be', () => {
    expect(refusal(`fn ease(x: f32) -> f32 { return x }\nexample ease(ease(2.0)) == 4.0`)).toMatch(
      /argument 1 must be a literal: an example runs with no host, no clock and no randomness/,
    );
  });

  it('refuses a literal argument that is not a scalar', () => {
    expect(refusal(`fn ease(x: f32) -> f32 { return x }\nexample ease([1.0, 2.0]) == 4.0`)).toMatch(
      /must be a scalar literal: an example runs with no host\./,
    );
  });

  it('refuses an argument type that has no literal at all', () => {
    // `tera` used to be in this position — an example could not name a register, which meant no
    // register-valued function could carry one. It is now literal-able (deriving θ from written-down
    // `v` is the exact direction of the round trip), so the type that proves the rule is `duplex`:
    // two strands, and *which* two is precisely what an example would be asserting.
    expect(refusal(`fn ease(d: duplex<lead: technical>) -> f32 { return diverge(d) }\nexample ease(1.0) == 1.0`)).toMatch(
      /argument 1 is duplex<lead: technical, mirror: wisdom>, and an example's arguments are written down: only a type with a literal can be one\./,
    );
  });

  it('takes a register as four lanes, and builds it', () => {
    // The corpus depends on this: 26 examples across four modules, every one of which passes a
    // `tera`. See packages/yare/corpus/friction.ts, entry `examples-could-not-take-a-register`.
    expect(refusal(`fn ease(a: tera<technical>) -> f32 { return coherence(a) }\nexample ease([0.1, 0.2]) == 1.0`)).toMatch(
      /is tera<technical> of 4 lanes, got 2\./,
    );
    expect(refusal(`fn ease(a: tera<technical>) -> f32 { return coherence(a) }\nexample ease(1.0) == 1.0`)).toMatch(
      /is tera<technical>, so it is written as four numbers: \[a, b, c, d\]\./,
    );
  });

  it('refuses a function that declares a context: an example has no host to supply it', () => {
    expect(refusal(`fn ease(x: f32) -> f32 ctx(hour) { return x + ctx.hour }\nexample ease(1.0) == 1.0`)).toMatch(
      /declares ctx\(hour\), and an example runs with no host to supply it\./,
    );
  });

  it('refuses a proposal compared against a function that does not return one', () => {
    expect(refusal(`fn ease(x: f32) -> f32 { return x }\nexample ease(1.0) == act_go_home()`)).toMatch(
      /is compared against act_go_home\(\), a proposal, and the function returns f32\./,
    );
  });

  it('refuses a claimed value that is a call', () => {
    expect(refusal(`fn ease(x: f32) -> f32 { return x }\nexample ease(1.0) == ease(2.0)`)).toMatch(
      /must be compared against a literal, or a proposal form like act_go_home\(\): an example is checked without a host\./,
    );
  });

  it('refuses `example` as a name', () => {
    expect(refusal(`fn f(example: f32) -> f32 { return example }`)).toMatch(/'example' is reserved/);
  });
});
