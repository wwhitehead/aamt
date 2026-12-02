// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Admission: Yare proposed by a model, an NPC or anyone else not trusted, and
 * run only after it has earned it (Yare design §9).
 *
 * > "Models propose, Yare admits. … It runs only after parse, lens/class check,
 * > taint, totality, yoke and parity. A model can never write a result directly."
 *
 * The pipeline, in order, every step a refusal point:
 *
 * 1. **Size**, before anything is parsed: a model can emit megabytes.
 * 2. **Compile**: lenses, coordinate classes, totality (no recursion; bounded
 *    nesting and inlining, so hostile source cannot overflow the stack), and the
 *    meaning-never-addresses rule, which the type system carries.
 * 3. **Limits**: functions, instructions per function and in total.
 * 4. **Yoke** (WP-02): every proposed function must declare `weight … under …`,
 *    and the checker has already proved `weight / frequency ≤ 1`. An action that
 *    cannot state its cost does not run.
 * 5. **Capabilities**: a proposal may use only the builtins it is granted. By
 *    default that excludes the fabric (`page`, `parent_page`): a proposal reasons
 *    about meaning, it does not address memory.
 * 6. **Substrate round trip**: packed as `YARB` records and lifted back through the
 *    verifier, exactly as it would be loaded from a container.
 * 7. **Parity**: every function run on the reference Machine and as lowered code
 *    over seeded inputs; any bit of disagreement refuses the whole proposal.
 * 8. **Examples**: the claims the source makes about its own functions
 *    (`example ease(3.0) == 6.0`) are run and compared bit-for-bit. An author who
 *    states what their function returns has said something checkable, and a module
 *    whose examples do not hold is refused before it runs anywhere.
 *
 * `admit` never throws on any input — hostile input is a refusal with reasons,
 * not a crash.
 */

import * as alu from '@aamt/vortex-vm';
import { makeReg, mejiDist, packTrit, type TeraReg } from '@aamt/vortex-vm';
import type { YType } from './builtins';
import { compile, type CompiledFn, type CompiledModule, type ExampleArg } from './compile';
import { toFunction } from './lower';
import { runOnMachine } from './run';
import { encodeFn, liftFn } from './substrate';

export interface AdmissionLimits {
  readonly maxSourceBytes: number;
  readonly maxFunctions: number;
  readonly maxInstructionsPerFunction: number;
  readonly maxInstructions: number;
  /** Every function must declare its cost (WP-02). */
  readonly requireYoke: boolean;
  /** Builtins a proposal may use. `undefined` = every builtin except the fabric. */
  readonly allow?: ReadonlySet<string>;
  /** Seeded samples per function for the parity check. */
  readonly paritySamples: number;
}

export const DEFAULT_LIMITS: AdmissionLimits = {
  maxSourceBytes: 64 * 1024,
  maxFunctions: 64,
  maxInstructionsPerFunction: 512,
  maxInstructions: 4096,
  requireYoke: true,
  paritySamples: 64,
};

/** Builtins that touch the fabric. Never granted by default. */
export const FABRIC_BUILTINS: ReadonlySet<string> = new Set(['page', 'parent_page']);

export type Admission =
  | {
      readonly admitted: true;
      readonly module: CompiledModule;
      readonly report: {
        readonly functions: number;
        readonly instructions: number;
        readonly paritySamples: number;
        /** How many `example` claims the source made, and admission therefore ran. */
        readonly examples: number;
      };
    }
  | { readonly admitted: false; readonly reasons: readonly string[] };

const refuse = (...reasons: string[]): Admission => ({ admitted: false, reasons });

/** Admit or refuse a proposed Yare module. Never throws. */
export function admit(source: unknown, limits: Partial<AdmissionLimits> = {}): Admission {
  const L: AdmissionLimits = { ...DEFAULT_LIMITS, ...limits };
  try {
    if (typeof source !== 'string') return refuse('a proposal is Yare source text.');
    const bytes = new TextEncoder().encode(source).byteLength;
    if (bytes > L.maxSourceBytes)
      return refuse(`source is ${bytes} bytes; the limit is ${L.maxSourceBytes}.`);

    const r = compile(source);
    if (!r.ok) return refuse(...r.diagnostics.map((d) => `${d.line}:${d.col}: ${d.message}`));
    const mod = r.module;
    const reasons: string[] = [];

    if (mod.functions.length === 0) reasons.push('the proposal defines no functions.');
    if (mod.functions.length > L.maxFunctions)
      reasons.push(`${mod.functions.length} functions; the limit is ${L.maxFunctions}.`);
    let total = 0;
    for (const fn of mod.functions) {
      total += fn.code.length;
      if (fn.code.length > L.maxInstructionsPerFunction) {
        reasons.push(
          `fn ${fn.name} is ${fn.code.length} instructions; the limit is ${L.maxInstructionsPerFunction}.`,
        );
      }
      if (L.requireYoke && !fn.yoke)
        reasons.push(
          `fn ${fn.name} does not declare its cost (weight … under …); WP-02 admits only yoked actions.`,
        );
      for (const c of fn.code) {
        const name = c.builtin.name;
        if (name.startsWith('$')) continue; // compiler-internal rows: operators, constants, select
        const granted = L.allow ? L.allow.has(name) : !FABRIC_BUILTINS.has(name);
        if (!granted)
          reasons.push(
            `fn ${fn.name} uses ${name}, which this proposal is not granted${FABRIC_BUILTINS.has(name) ? ' (a proposal reasons about meaning; it does not address memory)' : ''}.`,
          );
      }
    }
    if (total > L.maxInstructions)
      reasons.push(`${total} instructions in total; the limit is ${L.maxInstructions}.`);
    if (reasons.length) return refuse(...new Set(reasons));

    for (const fn of mod.functions) {
      const lifted = liftFn(encodeFn(mod, fn));
      const mismatch = parity(lifted, L.paritySamples);
      if (mismatch) reasons.push(`fn ${fn.name}: ${mismatch}`);
    }
    if (reasons.length) return refuse(...reasons);

    // 8. **Examples**: the claims the source makes about its own functions, run. The author wrote down
    // what `ease(3.0)` returns; this is where that stops being a comment.
    for (const r of checkExamples(mod)) reasons.push(`${r.line}:${r.col}: ${r.message}`);
    if (reasons.length) return refuse(...reasons);
    return {
      admitted: true,
      module: mod,
      report: {
        functions: mod.functions.length,
        instructions: total,
        paritySamples: L.paritySamples,
        examples: mod.examples.length,
      },
    };
  } catch (e) {
    // Belt and braces: every known failure is a diagnostic above, but a proposal
    // must never be able to crash its host.
    return refuse(`refused: ${(e as Error).message ?? String(e)}`);
  }
}

// ── the author's own claims ───────────────────────────────────────────────────

/**
 * The outcome of one `example` claim, for a report that wants passes as well as failures.
 *
 * `checkExamples` answers "what is wrong?"; a test runner also needs "what passed?", so both read
 * this one function rather than running the examples twice or keeping two copies of the rules.
 */
export interface ExampleResult {
  readonly fn: string;
  readonly args: readonly ExampleArg[];
  readonly expected: number;
  /** The value the call actually returned; absent when it trapped or named no function. */
  readonly actual?: number;
  readonly ok: boolean;
  /** Why it did not hold, in the same words `checkExamples` uses. */
  readonly reason?: string;
  readonly line: number;
  readonly col: number;
}

/**
 * Run every `example` a module carries, in source order.
 *
 * Compared with `Object.is`, not `==`: a claim is about the *answer*, and `0` and `-0` are different
 * answers to the same question. A trap is a result too — the claim failed because the program did
 * that — not an exception the runner should swallow.
 */
export function runExamples(mod: CompiledModule): ExampleResult[] {
  const byName = new Map(mod.functions.map((f) => [f.name, f]));
  const out: ExampleResult[] = [];
  for (const ex of mod.examples) {
    const base = { fn: ex.fn, args: ex.args, expected: ex.expected, line: ex.span.line, col: ex.span.col };
    const fn = byName.get(ex.fn);
    if (!fn) {
      out.push({ ...base, ok: false, reason: `example ${ex.fn}(…): no such function.` });
      continue;
    }
    let got: unknown;
    try {
      got = runOnMachine(fn, ex.args as never);
    } catch (e) {
      out.push({ ...base, ok: false, reason: `example ${ex.fn}(…): the function trapped: ${(e as Error).message ?? String(e)}` });
      continue;
    }
    if (!Object.is(got, ex.expected)) {
      out.push({
        ...base,
        ok: false,
        ...(typeof got === 'number' ? { actual: got } : {}),
        reason: `example ${ex.fn}(${ex.args.map((a) => (Array.isArray(a) ? `[${a.join(',')}]` : String(a))).join(', ')}) == ${ex.expected}, but it returns ${String(got)}.`,
      });
    } else {
      out.push({ ...base, ok: true, ...(typeof got === 'number' ? { actual: got } : {}) });
    }
  }
  return out;
}

/** Run the examples a module carries: one reason per claim that does not hold. */
export function checkExamples(mod: CompiledModule): { line: number; col: number; message: string }[] {
  return runExamples(mod)
    .filter((r) => !r.ok)
    .map((r) => ({ line: r.line, col: r.col, message: r.reason ?? 'example failed.' }));
}

// ── parity ────────────────────────────────────────────────────────────────────

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}

function sample(t: YType, rnd: () => number): unknown {
  const v4 = (): [number, number, number, number] => [rnd(), rnd(), rnd(), rnd()];
  switch (t.t) {
    case 'tera':
      return makeReg(v4());
    case 'duplex':
      return { forward: makeReg(v4()), mirror: makeReg(v4()) };
    case 'vec4':
    case 'fr4':
      return Float64Array.from(v4());
    case 'coord':
      return Float64Array.of(Math.floor(rnd() * 512), Math.floor(rnd() * 512), Math.floor(rnd() * 512), 0);
    case 'dist16':
      return mejiDist(makeReg(v4()));
    case 'trit':
      return packTrit({
        polarity: ([-1, 0, 1] as const)[Math.floor(rnd() * 3)]!,
        activation: rnd(),
        confidence: rnd(),
      }).packed;
    case 'cell':
      return Math.floor(rnd() * 64);
    case 'f32':
      return rnd() * 4 - 2;
    case 'u32':
    case 'page':
    case 'phase':
    case 'rate':
    case 'tick':
    case 'token':
      return Math.floor(rnd() * 2 ** 32);
  }
}

function same(a: unknown, b: unknown): boolean {
  if (typeof a === 'number' || typeof b === 'number') return Object.is(a, b);
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    if ('forward' in a && 'forward' in b) {
      const x = a as { forward: unknown; mirror: unknown };
      const y = b as { forward: unknown; mirror: unknown };
      return same(x.forward, y.forward) && same(x.mirror, y.mirror);
    }
    if ('theta' in a && 'theta' in b) {
      const x = a as TeraReg;
      const y = b as TeraReg;
      return (
        same(Array.from(x.theta), Array.from(y.theta)) &&
        same(Array.from(x.v), Array.from(y.v)) &&
        Object.is(x.kappa, y.kappa)
      );
    }
    const x = a as ArrayLike<number>;
    const y = b as ArrayLike<number>;
    return x.length === y.length && Array.from(x).every((v, i) => Object.is(v, y[i]));
  }
  return false;
}

/** `null` when the Machine and the lowered code agree on every sample; otherwise the first disagreement. */
function parity(fn: CompiledFn, samples: number): string | null {
  const lowered = toFunction(fn, alu);
  const rnd = lcg(0x5eed ^ fn.code.length);
  for (let s = 0; s < samples; s++) {
    const args = fn.params.map((p) => sample(p.type, rnd));
    let vm: unknown;
    let low: unknown;
    let vmThrew = false;
    let lowThrew = false;
    try {
      vm = runOnMachine(fn, args as never);
    } catch {
      vmThrew = true;
    }
    try {
      low = lowered(...args);
    } catch {
      lowThrew = true;
    }
    if (vmThrew !== lowThrew)
      return `parity: the Machine ${vmThrew ? 'trapped' : 'ran'} but the lowered code ${lowThrew ? 'threw' : 'ran'} (sample ${s}).`;
    if (!vmThrew && !same(vm, low))
      return `parity: the Machine and the lowered code disagree on sample ${s}.`;
  }
  return null;
}
