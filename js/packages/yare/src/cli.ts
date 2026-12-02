#!/usr/bin/env -S npx tsx
// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * yarec — compile a .yare file.
 *
 *   yarec <in.yare> [out.ts]            the TypeScript module (default: <in>.gen.ts)
 *   yarec --check <in.yare> [out.ts]    refuse if out.ts is stale (CI drift gate)
 *   yarec --pack <in.yare> [out.aamt]   a .aamt container with the module in its code layer
 *                                       (default: <in>.aamt); bytecode only, no executable code
 *   yarec --explain [--fn=<name>] [--args=<a,b>]  what one function does, instruction by instruction,
 *                                       with its registers, its cost from the one table and the
 *                                       features it needs (guide L12); writes nothing
 *   yarec --conformance [--backend=<name>]  run the committed conformance vectors (guide F3) against
 *                                       one backend (machine, ts, wasm), and report what passed, what
 *                                       failed and what the backend cannot lower at all
 *   yarec --explain [--fn=<name>] [--args=<a,b>]  what one function does, instruction by instruction,
 *                                       with its registers, its cost from the one table and the
 *                                       features it needs (guide L12); writes nothing
 *
 * `--json` may appear anywhere: the same report goes to stdout as one JSON object, and nothing else.
 *
 * ## Exit codes that mean something
 *
 * A script has to be able to tell "the platform looked at your program and declined it" from "the tool
 * could not do its job" — the first is the author's to fix and the second is not. So:
 *
 *   0  ok
 *   1  **failed**     the tool could not do its job: the input could not be read, the output could not be
 *                     written, or the tool itself broke. Not a verdict on the program.
 *   2  **refused**    the source was read and declined: a diagnostic, or a stale output. The author's to fix.
 *   3  **transient**  it might work if tried again: the file is busy, locked, or a descriptor is short.
 *   4  usage         the command line was wrong.
 *
 * A refusal prints a reason and a position; a failure prints what could not be done. Neither prints a
 * stack trace, because a trap standing where a refusal belongs is the thing this exists to avoid.
 */

import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { basename, join } from 'node:path';
import { nodeSha384 } from '@aamt/container/node';
import { compile } from './compile';
import { BACKENDS, parseConformance, runConformance, type ConformanceReport } from './conformance';
import { explainRun, formatExplanation, type Explanation } from './explain';
import { emitTypeScript } from './lower';
import { packModule } from './substrate';

/** How this tool says no. The numbers are the ABI a script reads. */
const EXIT = { ok: 0, failed: 1, refused: 2, transient: 3, usage: 4 } as const;
type Status = keyof typeof EXIT;

/** Errno codes that mean "try again", as opposed to "this will not work". */
const TRANSIENT_ERRNO = new Set(['EBUSY', 'EAGAIN', 'EMFILE', 'ENFILE', 'ETXTBSY', 'ETIMEDOUT']);

interface Report {
  readonly ok: boolean;
  readonly status: Status;
  readonly input?: string;
  readonly output?: string;
  readonly functions?: number;
  readonly instructions?: number;
  readonly bytes?: number;
  readonly diagnostics?: readonly { line: number; col: number; message: string }[];
  readonly reason?: string;
  /** Set by `--conformance`. */
  readonly backend?: string;
  readonly passed?: number;
  readonly failed?: number;
  readonly skipped?: number;
  /** Per opcode class, so a caller can see which classes the file exercises at all. */
  readonly byClass?: unknown;
  /** Classes with no vectors — the coverage gap, named rather than left implicit in a skip count. */
  readonly uncovered?: readonly string[];
  /**
   * Classes with vectors but no **numeric** passes — `passed - trapped` is zero.
   *
   * The subtler version of the lie `uncovered` names. These report a healthy vector count, and every one of
   * those vectors counts as a pass, so the summary reads clean while not one of them is arithmetic. 336
   * committed vectors hid in exactly this shape once. Two causes are reported separately, because they mean
   * different things: `notLowered` is a gap in the backend, `refusalOnly` is a gap in the file.
   */
  readonly notLowered?: readonly string[];
  readonly refusalOnly?: readonly string[];
}

const json = process.argv.includes('--json');
const argv = process.argv.slice(2).filter((a) => a !== '--json');

/** Say what happened, on the right stream, and stop with the code that goes with it. */
function done(r: Report): never {
  if (json) {
    // One object, on stdout, whatever happened — so a caller never has to parse prose.
    console.log(JSON.stringify(r));
  } else if (r.ok) {
    console.log(r.reason ?? `${r.input} → ${r.output}`);
  } else {
    console.error(r.reason ?? `${r.status}: ${r.input ?? ''}`);
  }
  process.exit(EXIT[r.status]);
}

/** A failure the author cannot fix by editing their program: say what could not be done, and how. */
function failed(what: string, e: unknown): never {
  const code = (e as NodeJS.ErrnoException)?.code;
  const reason = `${what}: ${code ?? (e as Error)?.message ?? String(e)}`;
  return done({ ok: false, status: code && TRANSIENT_ERRNO.has(code) ? 'transient' : 'failed', reason });
}

/**
 * `--conformance` reads no source file: it runs the committed vectors against one backend. The number
 * worth reading is not the pass count — it is `skipped`, which is where a backend's coverage gap gets
 * measured instead of hidden.
 */
if (argv[0] === '--conformance') {
  const flag = argv.find((a) => a.startsWith('--backend='));
  const name = flag ? flag.slice('--backend='.length) : 'machine';
  const make = BACKENDS[name];
  if (!make) {
    done({ ok: false, status: 'usage', reason: `unknown backend "${name}"; try ${Object.keys(BACKENDS).join(', ')}.` });
  } else {
    const vectors = join(import.meta.dirname, '..', 'conformance', 'vectors.json');
    let report: ConformanceReport | null = null;
    try {
      report = runConformance(parseConformance(readFileSync(vectors, 'utf8')), make());
    } catch (e) {
      failed('conformance', e);
    }
    if (report) {
      const bad = report.failed.slice(0, 5).map((f) => `${f.id}: ${f.why}`);
      const more = report.failed.length > bad.length ? ` …and ${report.failed.length - bad.length} more` : '';
      // The classes with no vectors at all, named in the summary. Without this a report reading
      // "2160 passed, 0 skipped" is taken as full coverage, when it only ever means the file did not ask.
      const uncovered = (Object.entries(report.byClass) as [string, { vectors: number }][]).filter(([, c]) => c.vectors === 0).map(([name]) => name);
      // …and the classes with vectors but **no numeric passes**, which is the subtler version of the same lie:
      // they count toward `passed`, they report a healthy `vectors` number, and not one of them is arithmetic.
      // 336 vectors once hid here. Two distinct causes, named separately because they mean different things:
      // *skipped* means this backend declines to lower the class at all, while *refusal-only* means it does
      // run them and every vector is a trap.
      const noArithmetic = Object.entries(report.byClass) as [
        string,
        { vectors: number; passed: number; trapped: number; skipped: number },
      ][];
      const skippedClasses = noArithmetic.filter(([, c]) => c.vectors > 0 && c.passed === 0).map(([n]) => n);
      const refusalOnly = noArithmetic.filter(([, c]) => c.vectors > 0 && c.passed > 0 && c.passed - c.trapped === 0).map(([n]) => n);
      const names = (xs: readonly string[]): readonly string[] => (xs.length ? xs : []);
      done({
        ok: report.failed.length === 0,
        status: report.failed.length === 0 ? 'ok' : 'failed',
        backend: report.backend,
        passed: report.passed,
        failed: report.failed.length,
        skipped: report.skipped.length,
        uncovered: names(uncovered),
        notLowered: names(skippedClasses),
        refusalOnly: names(refusalOnly),
        byClass: report.byClass,
        reason:
          report.failed.length === 0
            ? `${report.passed} passed, 0 failed, ${report.skipped.length} skipped (${report.backend})` +
              `${uncovered.length ? `; no vectors for: ${uncovered.join(', ')}` : ''}` +
              `${skippedClasses.length ? `; not lowered for: ${skippedClasses.join(', ')}` : ''}` +
              `${refusalOnly.length ? `; refusal-only coverage for: ${refusalOnly.join(', ')}` : ''}`
            : `${report.passed} passed, ${report.failed.length} failed (${report.backend}): ${bad.join('; ')}${more}`,
      });
    }
  }
}

const mode = argv[0] === '--check' ? 'check' : argv[0] === '--pack' ? 'pack' : argv[0] === '--explain' ? 'explain' : 'emit';
const rest = mode === 'emit' ? argv : argv.slice(1);
const input = rest[0];
const output = rest[1] ?? input?.replace(/\.yare$/, mode === 'pack' ? '.aamt' : '.gen.ts') ?? '';
// `--explain` writes nothing, so it is the one mode that needs no output path.
if (!input || !input.endsWith('.yare') || (mode !== 'explain' && !output)) {
  const usage = 'usage: yarec [--check | --pack | --explain [--fn=<name>] [--args=<a,b>] | --conformance [--backend=<name>]] [--json] <in.yare> [out]';
  if (json) console.log(JSON.stringify({ ok: false, status: 'usage', reason: usage }));
  else console.error(usage);
  process.exit(EXIT.usage);
}

let source: string;
try {
  source = readFileSync(input, 'utf8');
} catch (e) {
  failed(`could not read ${input}`, e);
}

const result = compile(source);
if (!result.ok) {
  // A refusal, not a failure: the source was read, examined, and declined — with reasons.
  if (!json) for (const d of result.diagnostics) console.error(`${input}:${d.line}:${d.col}: ${d.message}`);
  done({
    ok: false,
    status: 'refused',
    input,
    diagnostics: result.diagnostics,
    reason: json ? undefined : `${input}: refused (${result.diagnostics.length} reason(s))`,
  });
}
const n = result.module.functions.reduce((s, f) => s + f.code.length, 0);


const count = result.module.functions.length;

/**
 * `--explain` shows what one function does, instruction by instruction (guide L12).
 *
 * It refuses a function whose parameters are not scalars, because a strand, a duplex or a vector needs a
 * value this command has no way to spell — and inventing one would explain a run nobody asked for.
 */
if (mode === 'explain') {
  const fnFlag = argv.find((a) => a.startsWith('--fn='));
  const argsFlag = argv.find((a) => a.startsWith('--args='));
  const wanted = fnFlag ? fnFlag.slice('--fn='.length) : undefined;
  const fn = wanted ? result.module.functions.find((f) => f.name === wanted) : result.module.functions[0];
  if (!fn) {
    const names = result.module.functions.map((f) => f.name).join(', ');
    done({
      ok: false,
      status: 'refused',
      input,
      reason: wanted ? `${input} has no function ${wanted}${names ? `; it has ${names}` : ''}.` : `${input} defines no functions.`,
    });
  }

  const awkward = fn.params.filter((p) => !['f32', 'u32', 'phase', 'rate', 'tick', 'token'].includes(p.type.t));
  if (awkward.length)
    done({
      ok: false,
      status: 'refused',
      input,
      reason: `${fn.name} takes ${awkward.map((p) => `${p.name}: ${p.type.t}`).join(', ')}, which this command cannot spell as a number. Explain a scalar function, or call explainRun from code.`,
    });

  const raw = argsFlag ? argsFlag.slice('--args='.length) : '';
  const args = raw === '' ? [] : raw.split(',').map((t) => Number(t.trim()));
  if (args.length !== fn.params.length)
    done({
      ok: false,
      status: 'usage',
      input,
      reason: `${fn.name} takes ${fn.params.length} argument(s); --args gave ${args.length}${raw ? ` ("${raw}")` : ''}.`,
    });
  if (args.some((a) => !Number.isFinite(a)))
    done({ ok: false, status: 'usage', input, reason: `--args must be numbers; got "${raw}".` });

  let explanation: Explanation | null = null;
  try {
    explanation = explainRun(fn, args);
  } catch (e) {
    // A trap is a real answer — the program did that — so it is a refusal, in the machine's own words.
    done({ ok: false, status: 'refused', input, reason: `${fn.name}(${args.join(', ')}): ${e instanceof Error ? e.message : String(e)}` });
  }
  if (explanation) {
    if (json) console.log(JSON.stringify({ ok: true, status: 'ok', input, ...explanation }));
    else console.log(formatExplanation(explanation));
    process.exit(EXIT.ok);
  }
}

if (mode === 'pack') {
  let bytes: Uint8Array;
  try {
    bytes = packModule(result.module, nodeSha384);
  } catch (e) {
    failed(`could not pack ${input}`, e);
  }
  try {
    writeFileSync(output, bytes);
  } catch (e) {
    failed(`could not write ${output}`, e);
  }
  done({
    ok: true,
    status: 'ok',
    input,
    output,
    functions: count,
    instructions: n,
    bytes: bytes.byteLength,
    reason: `${input} → ${output} (${count} fn, ${n} instructions, ${bytes.byteLength} bytes)`,
  });
}

let ts: string;
try {
  ts = emitTypeScript(result.module, { sourceName: basename(input) });
} catch (e) {
  failed(`could not lower ${input}`, e);
}

if (mode === 'check') {
  let current: string;
  try {
    current = existsSync(output) ? readFileSync(output, 'utf8') : '';
  } catch (e) {
    failed(`could not read ${output}`, e);
  }
  // A refusal, not a failure: the source and the output disagree, and that is the author's to fix.
  if (current !== ts) {
    done({
      ok: false,
      status: 'refused',
      input,
      output,
      functions: count,
      instructions: n,
      reason: `${output} is stale; run: pnpm yarec ${input}`,
    });
  }
  done({ ok: true, status: 'ok', input, output, functions: count, instructions: n, reason: `${output} is up to date.` });
}

try {
  writeFileSync(output, ts);
} catch (e) {
  failed(`could not write ${output}`, e);
}
done({
  ok: true,
  status: 'ok',
  input,
  output,
  functions: count,
  instructions: n,
  reason: `${input} → ${output} (${count} fn, ${n} instructions)`,
});
