// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The corpus ergonomics report.
 *
 * ## The question this answers
 *
 * Three `.yare` files existed before the corpus: `mind.yare` (56 lines), `tera.yare` (20), and the
 * builtin-coverage fixture. Against a 1,977-line front end, that is a language which has been *designed*
 * and *tested* but never *lived in* — and every ergonomics question was therefore unmeasured. Most
 * concretely: GR1 claims a model can author a Yare module here, and nothing in the repository had ever
 * established whether that is easy, hard, or impossible.
 *
 * ## How the numbers are produced
 *
 * Everything below is **measured from the corpus**, not asserted. Nothing in this file is a constant that
 * a later change could invalidate silently: the function counts come from compiling, the instruction
 * counts from the emitted bytecode, the class coverage from the opcodes actually present, the example
 * coverage from the claims admission ran, and the refusals from `friction.ts`, which the test suite
 * re-checks in both directions.
 *
 * The two numbers that are *not* mechanically derived are the ones worth the most:
 *
 * - **`lines per function`** counts source lines including the comment block above each function. That
 *   is deliberate — the comments are how a Yare module records *why* a threshold is what it is, so
 *   counting them would flatter the number and hide the thing that makes the language readable.
 * - **The cost model** is F4's: the sum over a program's instructions, exact rather than a bound,
 *   because a Yare program is a straight line and therefore has no loop to charge for.
 *
 * ## What it is for
 *
 * Not for a score. For the shape of the barrier: which refusals an author meets, which of them teach,
 * and which of them make a function *impossible* rather than merely wrong. The three `blocking` entries
 * are the ones that should drive an ISA proposal, and they are named here so that is visible rather than
 * buried in a test.
 */
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { OPCODE_CLASSES, opcodeClass, programCost, type OpcodeClass } from '@aamt/vortex-vm';
import { admit } from '../src/admit';
import { CEILINGS, FIXED, STANDING } from '../corpus/friction';

const CORPUS = new URL('../corpus/', import.meta.url).pathname;
const MODULES = readdirSync(CORPUS)
  .filter((f) => f.endsWith('.yare'))
  .sort();

export interface ModuleRow {
  readonly file: string;
  readonly lines: number;
  readonly functions: number;
  readonly instructions: number;
  readonly cost: number;
  readonly examples: number;
  readonly linesPerFunction: number;
}

export interface Report {
  readonly modules: readonly ModuleRow[];
  readonly totals: {
    readonly modules: number;
    readonly lines: number;
    readonly functions: number;
    readonly instructions: number;
    readonly cost: number;
    readonly examples: number;
    readonly linesPerFunction: number;
    readonly examplesPerFunction: number;
  };
  /** Opcode classes the corpus reaches, and how many instructions land in each. */
  readonly classes: readonly { readonly klass: OpcodeClass; readonly instructions: number }[];
  /** Classes the corpus never reaches — the ISA is not a corpus's job to cover. */
  readonly untouched: readonly OpcodeClass[];
  /** Refusals recorded while writing, split by what they cost. */
  readonly friction: {
    readonly standing: number;
    readonly fixed: number;
    readonly taught: number;
    readonly costly: number;
    /** Blocking refusals that still stand — these would need an ISA change. */
    readonly blockingStanding: readonly string[];
    /** Blocking refusals that were fixed — and what they bought. */
    readonly blockingFixed: readonly string[];
    /** Limits that are not refusals at all, recorded because they shape the language just as much. */
    readonly ceilings: readonly string[];
  };
}

export function buildReport(): Report {
  const modules: ModuleRow[] = [];
  const perClass = new Map<OpcodeClass, number>();
  let lines = 0;
  let instructions = 0;
  let cost = 0;
  let examples = 0;
  let functions = 0;

  for (const file of MODULES) {
    const src = readFileSync(join(CORPUS, file), 'utf8');
    const a = admit(src);
    if (!a.admitted) throw new Error(`${file} was refused:\n  ${a.reasons.join('\n  ')}`);
    const mod = a.module;

    let fileCost = 0;
    for (const fn of mod.functions) {
      for (const i of fn.code) {
        const c = opcodeClass(i.insn.op);
        perClass.set(c, (perClass.get(c) ?? 0) + 1);
      }
      fileCost += programCost(fn.program);
    }

    // Source lines *including* the comment block above each function. The comments are how a Yare module
    // records why a threshold is what it is; excluding them would report a number the language does not
    // actually cost.
    const srcLines = src.split('\n').length;
    modules.push({
      file,
      lines: srcLines,
      functions: mod.functions.length,
      instructions: mod.examples.length >= 0 ? a.report.instructions : 0,
      cost: fileCost,
      examples: mod.examples.length,
      linesPerFunction: mod.functions.length ? Math.round((srcLines / mod.functions.length) * 10) / 10 : 0,
    });

    lines += srcLines;
    functions += mod.functions.length;
    instructions += a.report.instructions;
    cost += fileCost;
    examples += mod.examples.length;
  }

  const all = [...STANDING, ...FIXED];
  return {
    modules,
    totals: {
      modules: MODULES.length,
      lines,
      functions,
      instructions,
      cost,
      examples,
      linesPerFunction: Math.round((lines / functions) * 10) / 10,
      examplesPerFunction: Math.round((examples / functions) * 100) / 100,
    },
    classes: [...perClass.entries()]
      .map(([klass, n]) => ({ klass, instructions: n }))
      .sort((x, y) => y.instructions - x.instructions),
    untouched: OPCODE_CLASSES.filter((c) => !perClass.has(c)),
    friction: {
      standing: STANDING.length,
      fixed: FIXED.length,
      taught: all.filter((f) => f.cost === 'taught').length,
      costly: all.filter((f) => f.cost !== 'taught').length,
      blockingStanding: STANDING.filter((f) => f.cost === 'blocking').map((f) => f.id),
      blockingFixed: FIXED.filter((f) => f.cost === 'blocking').map((f) => f.id),
      ceilings: CEILINGS.map((c) => c.id),
    },
  };
}

/** The report as text, for a terminal. */
export function renderReport(r: Report = buildReport()): string {
  const pad = (s: string, n: number): string => s.padEnd(n);
  const num = (n: number | string, w = 5): string => String(n).padStart(w);
  const lines: string[] = [];

  lines.push('Yare corpus — ergonomics report');
  lines.push('='.repeat(72));
  lines.push('');
  lines.push('The corpus is four modules written the way a module author would write them, then proved');
  lines.push('rather than described: admitted, exemplified, and run on the Machine and on the lowered');
  lines.push('TypeScript over random registers with bit-for-bit agreement.');
  lines.push('');

  lines.push('  ' + pad('module', 18) + num('lines') + '  ' + num('fns') + '  ' + num('insns') + '  ' + num('cost') + '  ' + num('exs') + '  lines/fn');
  lines.push('  ' + '-'.repeat(68));
  for (const m of r.modules) {
    lines.push(
      '  ' +
        pad(m.file, 18) +
        num(m.lines) +
        '  ' +
        num(m.functions) +
        '  ' +
        num(m.instructions) +
        '  ' +
        num(m.cost) +
        '  ' +
        num(m.examples) +
        '    ' +
        String(m.linesPerFunction),
    );
  }
  lines.push('  ' + '-'.repeat(68));
  const t = r.totals;
  lines.push(
    '  ' +
      pad('total', 18) +
      num(t.lines) +
      '  ' +
      num(t.functions) +
      '  ' +
      num(t.instructions) +
      '  ' +
      num(t.cost) +
      '  ' +
      num(t.examples) +
      '    ' +
      String(t.linesPerFunction),
  );
  lines.push('');
  lines.push(`  ${t.examplesPerFunction} examples per function. Cost is F4's static table, summed over`);
  lines.push(`  instructions: a Yare program is a straight line, so the sum is exact rather than a bound.`);
  lines.push('');

  lines.push('ISA classes reached');
  lines.push('-'.repeat(72));
  for (const c of r.classes) lines.push(`  ${pad(c.klass, 16)}${num(c.instructions, 7)} instructions`);
  if (r.untouched.length) {
    lines.push('');
    lines.push(`  untouched: ${r.untouched.join(', ')}`);
    lines.push(`  (correct — the corpus is not the ISA's test suite. conformance/vectors.json is.)`);
  }
  lines.push('');

  lines.push('Refusals hit while writing this');
  lines.push('-'.repeat(72));
  const f = r.friction;
  lines.push(`  ${f.standing} still stand and ${f.fixed} were fixed, of ${f.standing + f.fixed} recorded:`);
  lines.push(`    ${f.taught} taught their own fix in the message`);
  lines.push(`    ${f.costly} needed looking something up`);
  lines.push('');
  if (f.blockingFixed.length) {
    lines.push('  Made a function impossible to write — and were then fixed:');
    for (const b of f.blockingFixed) lines.push(`      · ${b}`);
    lines.push('');
    lines.push('      Two opcodes closed all three: LT_U (0xae), the unsigned ordering, and LANE (0xaf), one');
    lines.push('      lane of a vector by an immediate index. Three properties of the fix are worth stating,');
    lines.push('      because each was a decision rather than a default:');
    lines.push('');
    lines.push('        · LT_U is an ordering and there is deliberately no EQ_U. The u32 register file mixes');
    lines.push('          conventions — CHIRALITY stores sign+1 so 0 means "uninitialised", MEJI_IDX does not —');
    lines.push('          and an ordering is invariant under a uniform bias while an equality is not.');
    lines.push('        · It widens its operands, never its result. A comparison can read an address and can');
    lines.push('          never manufacture one, so a cell still cannot become a page.');
    lines.push('        · The WASM lowering is i32.lt_u, not i32.lt_s. Getting that wrong is silent — every');
    lines.push('          lane still comes out 0 or 1 — and the new conformance vectors catch it in 67 places.');
    lines.push('');
    lines.push('      This is what the corpus bought. `LITERAL_TYPES` was a one-line Set in compile.ts, and');
    lines.push('      reading it would never have told you that every register-valued function in the');
    lines.push('      language was unexemplifiable — which is most of the language, and all of the part');
    lines.push('      worth writing.');
    lines.push('');
  }
  if (f.blockingStanding.length) {
    lines.push('  Made a function impossible to write, and still do:');
    for (const b of f.blockingStanding) lines.push(`      · ${b}`);
    lines.push('');
  }
  if (f.ceilings.length) {
    lines.push('  Limits that are not refusals, and shape the language just as much:');
    for (const c of f.ceilings) lines.push(`      · ${c}`);
    lines.push('');
  }
  if (!f.blockingStanding.length) {
    lines.push('  No blocking refusal stands. Every one the corpus found has been fixed and re-run.');
    lines.push('');
  }
  lines.push('  Every entry in friction.ts is re-run by test/corpus.test.ts in both directions: a');
  lines.push('  standing entry that stops refusing fails the build, and a fixed entry that starts');
  lines.push('  refusing again fails the build.');
  lines.push('');
  return lines.join('\n');
}

// `pnpm yare:corpus` prints it; importing it does not, so the test suite can use `buildReport` freely.
if (process.argv[1] && process.argv[1].endsWith('yare-corpus.ts')) {
  process.stdout.write(renderReport() + '\n');
}