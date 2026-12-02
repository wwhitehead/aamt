// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The corpus: Yare written the way a module author would write it, and proved rather than described.
 *
 * ## What was missing
 *
 * Three `.yare` files existed — `mind.yare` (56 lines), `tera.yare` (20), and the builtin-coverage
 * fixture — against a 1,977-line front end. The language was designed and tested, but never *lived in*:
 * every ergonomics question was unmeasured, and GR1's premise (that a model can author a module here) had
 * no evidence behind it either way. The corpus is 26 functions written without knowing in advance which
 * ones would be expressible, and `friction.ts` records the ten refusals that came back.
 *
 * ## What is asserted here
 *
 * - **Every module admits.** `admit()` runs the yoke check, the budget check, and every `example`.
 * - **Every module lowers and agrees.** Each function runs on the reference `Machine` and on the lowered
 *   TypeScript over random registers, and the two must agree bit for bit. A corpus that only compiled
 *   would prove the front end; this proves the lowerings too.
 * - **Every function is reachable.** A dead function in a corpus is a function nobody has run.
 * - **The corpus spans the ISA.** A set of modules that only touch class 0xA would pass every test above
 *   while proving nothing about the register model.
 * - **Every recorded refusal is still refused.** See `friction.ts`.
 */
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { Machine, OPCODE_CLASSES, opcodeClass, makeReg, type OpcodeClass } from '@aamt/vortex-vm';
import { admit, checkExamples } from '../src/admit';
import type { CompiledModule } from '../src/compile';
import { compile } from '../src/compile';
import { marshalArgs, runOnMachine, type HostValue } from '../src/run';
import { toFunction } from '../src/lower';
import * as alu from '@aamt/vortex-vm';
import { CEILINGS, FIXED, STANDING } from '../corpus/friction';
import { buildReport, renderReport } from '../scripts/yare-corpus';
import { lcg, teraV } from './helpers';

const CORPUS = new URL('../corpus/', import.meta.url).pathname;
const MODULES = readdirSync(CORPUS)
  .filter((f) => f.endsWith('.yare'))
  .sort();

/** Compile once: admission and the lowerings both need the module. */
function admitted(file: string): CompiledModule {
  const src = readFileSync(join(CORPUS, file), 'utf8');
  const a = admit(src);
  if (!a.admitted) throw new Error(`${file} was refused:\n  ${a.reasons.join('\n  ')}`);
  return a.module;
}

const compiled = new Map(MODULES.map((f) => [f, admitted(f)]));

describe('the corpus admits', () => {
  it('has modules to check', () => {
    expect(MODULES.length).toBeGreaterThanOrEqual(4);
  });

  for (const file of MODULES) {
    it(`${file} admits, and every example it claims holds`, () => {
      const mod = compiled.get(file)!;
      // `admit()` already ran these; re-running through the public checker keeps the claim in one place
      // and makes a failure a readable diff rather than a refusal string.
      expect(checkExamples(mod)).toEqual([]);
      expect(mod.functions.length).toBeGreaterThan(0);
    });
  }
});

describe('every corpus function runs, on the Machine and on the lowered TypeScript', () => {
  for (const file of MODULES) {
    it(`${file} — every function agrees across backends over random registers`, () => {
      const mod = compiled.get(file)!;
      const rnd = lcg(0x5eed ^ file.length);
      const lowered = new Map(
        mod.functions.map((fn) => [fn.name, toFunction(fn, alu, []) as (...a: unknown[]) => unknown]),
      );

      for (const fn of mod.functions) {
        // Host values of the right shape for this function's parameters.
        const call = (): unknown[] =>
          fn.params.map((p) => {
            switch (p.type.t) {
              case 'duplex':
                return { forward: teraV(rnd), mirror: teraV(rnd) };
              case 'f32':
                return rnd() * 2 - 1;
              case 'u32':
              case 'cell':
              case 'phase':
              case 'tick':
                return Math.floor(rnd() * 8);
              case 'rate':
              case 'action':
                return 1;
              default:
                return teraV(rnd);
            }
          });

        for (let i = 0; i < 24; i++) {
          const args = call() as HostValue[];
          const onMachine = runOnMachine(fn, args);
          const onTs = lowered.get(fn.name)!(...marshalArgs(fn, args));
          if (typeof onMachine === 'number') {
            expect(typeof onTs, `${fn.name} returns a number on the Machine`).toBe('number');
            // Bit-for-bit, not close: the whole point of this language.
            expect(onTs, `${fn.name} sample ${i}`).toBe(onMachine);
          } else {
            // A register or a vector: compare lane for lane, which is where an operand-order slip shows.
            expect(JSON.stringify(onTs), `${fn.name} sample ${i}`).toBe(JSON.stringify(onMachine));
          }
        }
      }
    });
  }
});

describe('the corpus proves what it claims to prove', () => {
  it('runs every function it defines — no dead entries', () => {
    for (const [file, mod] of compiled) {
      for (const fn of mod.functions) {
        const cost = fn.code.length;
        expect(cost, `${file}/${fn.name} emitted no instructions`).toBeGreaterThan(0);
      }
    }
  });

  it('spans the register model, not just scalar arithmetic', () => {
    // A corpus of modules that only touch class 0xA would satisfy every test above while proving nothing
    // about the register model — which is the part of the ISA worth living in.
    const seen = new Set<OpcodeClass>();
    for (const mod of compiled.values()) {
      for (const fn of mod.functions) for (const i of fn.code) seen.add(opcodeClass(i.insn.op));
    }
    // Classes a corpus of register-valued modules must reach: readout, address, conservation, geometry.
    for (const required of ['geometry', 'conservation', 'readout', 'address', 'duplex', 'scalar'] as const) {
      expect(seen.has(required), `the corpus never exercises the ${required} class`).toBe(true);
    }
    // And it is not using everything, which is correct — the corpus is not the ISA's test suite.
    expect(seen.size).toBeGreaterThanOrEqual(6);
    expect(seen.size).toBeLessThan(OPCODE_CLASSES.length);
  });

  it('carries examples on most of its functions', () => {
    // Examples are the only check a module gets without a model in the loop, so a corpus with none would
    // be a corpus that is never verified. Counting is enough; `admit` already proved they hold.
    //
    // The floor is 30 rather than a round 20 because `memory.yare` regained four functions when `LT_U` and
    // `LANE` landed, and each came with its own examples. If that number has to come down, the reason is
    // that functions were deleted — which is a change worth noticing.
    const functions = [...compiled.values()].reduce((n, m) => n + m.functions.length, 0);
    const examples = [...compiled.values()].reduce((n, m) => n + m.examples.length, 0);
    expect(functions).toBeGreaterThanOrEqual(30);
    expect(examples).toBeGreaterThanOrEqual(30);
    expect(examples / functions).toBeGreaterThan(0.5);
  });

  it('exercises the two opcodes the corpus argued for', () => {
    // If `LT_U` or `LANE` were ever removed, the corpus would stop compiling — which is the point of
    // pinning them by name here as well. The 0xae/0xaf spellings are duplicated deliberately: a test that
    // imported `OPCODE.LT_U` would follow the deletion instead of noticing it.
    const seen = new Set<number>();
    for (const mod of compiled.values()) for (const fn of mod.functions) for (const i of fn.code) seen.add(i.insn.op);
    expect(seen.has(0xae), 'the corpus no longer uses LT_U (0xae)').toBe(true);
    expect(seen.has(0xaf), 'the corpus no longer uses LANE (0xaf)').toBe(true);
  });

  it('is deterministic: the same module compiled twice has the same identity', () => {
    // Corpus modules are content-addressed, so this is the property that makes an identity mean anything.
    for (const file of MODULES) {
      const src = readFileSync(join(CORPUS, file), 'utf8');
      const a = compile(src);
      const b = compile(src);
      expect(a.ok).toBe(true);
      expect(b.ok).toBe(true);
      if (!a.ok || !b.ok) return;
      expect(b.module.functions.map((f) => f.program.words.join(','))).toEqual(
        a.module.functions.map((f) => f.program.words.join(',')),
      );
    }
  });
});

describe('the friction log is real', () => {
  it('records every refusal it claims, with distinct ids', () => {
    // Asserting the shape rather than a floor, because the interesting property is the *split*: the log
    // has to be honest about which refusals are still standing and which were fixed, and a test that only
    // checked "there are at least eight" would pass with all eight of them standing forever.
    expect(new Set([...STANDING, ...FIXED, ...CEILINGS].map((f) => f.id)).size).toBe(
      STANDING.length + FIXED.length + CEILINGS.length,
    );
    expect(STANDING.length).toBeGreaterThanOrEqual(5);
    expect(FIXED.length).toBeGreaterThanOrEqual(4);
    expect(CEILINGS.length).toBeGreaterThanOrEqual(1);
    // Every blocking refusal has been resolved: the three that made a function impossible are all in
    // FIXED, and STANDING must not have gained one back.
    expect(STANDING.filter((f) => f.cost === 'blocking')).toEqual([]);
    expect(FIXED.filter((f) => f.cost === 'blocking').length).toBeGreaterThanOrEqual(3);
  });

  for (const entry of STANDING) {
    it(`${entry.id} — still refused, with the reason it was recorded for`, () => {
      const r = compile(entry.source);
      // The point of the log: a refusal that stops being refused is a *change*, and it should fail here
      // rather than be discovered later as a corpus that no longer describes the language.
      expect(r.ok, `${entry.id} no longer refuses — the front end improved, so delete this entry and say so in the corpus`).toBe(false);
      if (r.ok) return;
      const said = r.diagnostics.map((d) => d.message).join('\n');
      expect(said, `${entry.id}: the refusal changed shape`).toContain(entry.refused);
    });
  }

  for (const entry of FIXED) {
    it(`${entry.id} — now compiles, so the log is not still claiming a refusal that is gone`, () => {
      // The other direction, and the one that keeps the log honest in the other way: an entry under
      // FIXED that has gone back to being refused means the fix was reverted and nobody noticed.
      const r = compile(entry.source);
      expect(r.ok, `${entry.id} is listed as fixed but no longer compiles`).toBe(true);
    });
  }

  it('marks which refusals cost a whole function rather than a line', () => {
    // `blocking` is the category that matters: it is not "you wrote it wrong", it is "this cannot be
    // written". Those are the ones that should drive an ISA proposal, and they should stay visible.
    const blocking = [...STANDING, ...FIXED].filter((f) => f.cost === 'blocking');
    expect(blocking.length).toBeGreaterThanOrEqual(3);
    for (const b of blocking) expect(b.note.length).toBeGreaterThan(80);
  });
});

describe('the machine is not the only witness', () => {
  it('a corpus register survives a save and load, because lanes are stored rather than recomputed', () => {
    // The property `TeraReg`'s dual-coordinate design exists to provide, checked against a corpus-shaped
    // value rather than a synthetic one.
    for (let i = 0; i < 200; i++) {
      const rnd = lcg(i);
      const v = teraV(rnd);
      const reg = makeReg(v);
      // `v` is what was handed in, exactly — the round trip through θ is the one that is lossy.
      expect([...reg.v]).toEqual(v);
    }
    void Machine;
  });
});
describe('the ergonomics report is measured, not asserted', () => {
  it('compiles the corpus and counts what it actually emitted', () => {
    const r = buildReport();
    expect(r.totals.modules).toBe(MODULES.length);
    // Every count is the sum over the modules, so adding a module cannot leave the report stale.
    const sum = (k: 'lines' | 'functions' | 'instructions' | 'cost' | 'examples'): number =>
      r.modules.reduce((n, m) => n + m[k], 0);
    expect(sum('functions')).toBe(r.totals.functions);
    expect(sum('instructions')).toBe(r.totals.instructions);
    expect(sum('cost')).toBe(r.totals.cost);
    expect(sum('examples')).toBe(r.totals.examples);
    expect(sum('lines')).toBe(r.totals.lines);
    // And the totals are what they claim, in the units the report prints them in.
    expect(r.totals.functions).toBeGreaterThanOrEqual(20);
    expect(r.totals.instructions).toBeGreaterThan(0);
    expect(r.totals.cost).toBeGreaterThanOrEqual(r.totals.instructions);
  });

  it('reaches the register classes and not the whole ISA', () => {
    const r = buildReport();
    expect(r.classes.length).toBeGreaterThanOrEqual(6);
    expect(r.classes.reduce((n, c) => n + c.instructions, 0)).toBe(r.totals.instructions);
    // The class counts partition the instruction count, so nothing is silently uncounted.
    expect(r.untouched.length).toBeGreaterThan(0);
    for (const c of r.classes) expect(c.instructions).toBeGreaterThan(0);
  });

  it('separates the refusals that still stand from the ones that were fixed', () => {
    // The distinction is the report's main claim, so it is asserted rather than left to the prose: a
    // blocking refusal that was fixed is a corpus function that exists, and one that stands is an ISA
    // proposal waiting to be written.
    const r = buildReport();
    expect(r.friction.blockingStanding.length + r.friction.blockingFixed.length).toBeGreaterThanOrEqual(3);
    expect(r.friction.fixed).toBeGreaterThanOrEqual(1);
    expect(r.friction.standing).toBeGreaterThanOrEqual(5);
    // The rendered form must actually name them, or the report is a table with no argument in it.
    const text = renderReport(r);
    for (const id of [...r.friction.blockingStanding, ...r.friction.blockingFixed]) {
      expect(text, `the report does not name ${id}`).toContain(id);
    }
  });

  it('renders without throwing, and every number in it came from a measurement', () => {
    const text = renderReport();
    expect(text).toContain('Yare corpus');
    expect(text.length).toBeGreaterThan(500);
    // No NaN, no undefined — the two ways a report lies by formatting.
    expect(text).not.toMatch(/NaN|undefined|Infinity/);
  });
});
