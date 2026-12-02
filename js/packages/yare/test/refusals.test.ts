// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Refusals instead of traps.
 *
 * A caller — a CLI, an RPC handler, an admission gate — knows how to read diagnostics and has no idea
 * what to do with an exception. So the compiler is **total**: any input produces a module or
 * diagnostics, and a hostile source cannot make the compiler itself the thing that fails. And `yarec`
 * says *how* it said no, in a number a script can read, so "the platform declined your program" and "the
 * tool could not do its job" are never the same answer.
 */
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, describe, expect, it } from 'vitest';
import { compile } from '../src/compile';

const MODULE = `module t\nlens technical = (thought, energy, resonance, action)\n`;

describe('the compiler is total: no input makes it throw', () => {
  it('answers a hostile source with diagnostics, never an exception', () => {
    // Every one of these has driven a compiler somewhere into a stack trace: truncation, deep nesting, a
    // huge bound, a name that is a builtin, a record that eats the register file.
    const hostile = [
      '',
      'module',
      'module t',
      'module t fn',
      'module t fn f(',
      'module t fn f() ->',
      `${MODULE}fn f() -> f32 { return`,
      `${MODULE}fn f() -> f32 { return ${'('.repeat(5000)}1.0${')'.repeat(5000)} }`,
      `${MODULE}fn f() -> f32 { return ${'1.0+'.repeat(5000)}1.0 }`,
      `${MODULE}fn f() -> f32 { let a = [0.0; 999999999] return a[0] }`,
      `${MODULE}fn f() -> f32 { let a = [0.0; 4096] return a[4095] }`,
      `${MODULE}fn f(x: f32) -> f32 { for i in 0..1000000 { x = x + 1.0 } return x }`,
      `${MODULE}record R { ${Array.from({ length: 300 }, (_, k) => `f${k}: f32`).join(', ')} }\nfn f(x: f32) -> f32 { return x }`,
      `${MODULE}fn f() -> f32 { return tera() }`,
      `${MODULE}fn f() -> f32 { return f() }`,
      `${MODULE}fn f(x: f32) -> f32 { return x }\nexample f(${'1.0,'.repeat(1000)}1.0) == 1.0`,
      `${MODULE}\u0000\u0001\u0002`,
      `${MODULE}fn f() -> f32 { return 0x1p+1000000 }`,
      `${MODULE}fn f() -> f32 { let a = [1.0, 2.0] return a[a[0]] }`,
      `${MODULE}fn f() -> action { return act_goto(99999999999999) }`,
    ];
    for (const src of hostile) {
      const r = compile(src);
      expect(typeof r.ok, JSON.stringify(src.slice(0, 60))).toBe('boolean');
      if (!r.ok) expect(Array.isArray(r.diagnostics)).toBe(true);
    }
  });

  it('never throws across a fuzz of mutations of a good source', () => {
    const good = `${MODULE}record Needs { hunger: f32, thirst: f32 }
fn ease(x: f32) -> f32 { return x * 2.0 }
example ease(3.0) == 6.0`;
    let seed = 7;
    const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
    const chars = [...good];
    for (let i = 0; i < 400; i++) {
      const mut = chars.slice();
      const edits = 1 + Math.floor(rnd() * 4);
      for (let k = 0; k < edits; k++) {
        const at = Math.floor(rnd() * mut.length);
        const what = Math.floor(rnd() * 3);
        if (what === 0) mut.splice(at, 1);
        else if (what === 1) mut.splice(at, 0, mut[Math.floor(rnd() * mut.length)]!);
        else mut[at] = '{}()[]<>.,;:+-*/=!@'.charAt(Math.floor(rnd() * 18));
      }
      expect(() => compile(mut.join('')), `mutation ${i}`).not.toThrow();
    }
  });
});

describe('yarec says how it said no', () => {
  const cli = fileURLToPath(new URL('../src/cli.ts', import.meta.url));
  const dir = mkdtempSync(join(tmpdir(), 'yarec-'));
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  const good = join(dir, 'good.yare');
  const bad = join(dir, 'bad.yare');
  const out = join(dir, 'good.gen.ts');
  writeFileSync(good, `${MODULE}fn ease(x: f32) -> f32 { return x * 2.0 }\nexample ease(3.0) == 6.0\n`);
  writeFileSync(bad, `${MODULE}fn ease(x: f32) -> f32 { return nowhere(x) }\n`);

  const run = (...args: string[]) => {
    const r = spawnSync('npx', ['tsx', cli, ...args], { encoding: 'utf8' });
    return { code: r.status, out: r.stdout.trim(), err: r.stderr.trim() };
  };
  const report = (...args: string[]) => JSON.parse(run(...args).out) as { ok: boolean; status: string };

  it('is 0 and reports what it did', () => {
    const r = run('--json', good, out);
    expect(r.code).toBe(0);
    expect(JSON.parse(r.out)).toMatchObject({ ok: true, status: 'ok', functions: 1, instructions: 2 });
  });

  it('is 2 — refused — when the source is declined, with the reasons', () => {
    const r = run('--json', bad, join(dir, 'bad.gen.ts'));
    expect(r.code).toBe(2);
    expect(JSON.parse(r.out)).toMatchObject({ ok: false, status: 'refused' });
    expect(JSON.parse(r.out).diagnostics[0].message).toMatch(/unknown function 'nowhere'/);
  });

  it('is 1 — failed — when the input cannot be read, and names the errno rather than a stack trace', () => {
    const r = run('--json', join(dir, 'nope.yare'), join(dir, 'x.ts'));
    expect(r.code).toBe(1);
    expect(JSON.parse(r.out)).toMatchObject({ ok: false, status: 'failed' });
    expect(JSON.parse(r.out).reason).toMatch(/could not read .*nope\.yare: ENOENT/);
    expect(r.out).not.toMatch(/at Object\.|node:internal/);
  });

  it('is 2 — refused — when a drift check finds the output stale', () => {
    expect(run(good, out).code).toBe(0);
    writeFileSync(out, 'stale\n');
    const r = run('--json', '--check', good, out);
    expect(r.code).toBe(2);
    expect(report('--json', '--check', good, out)).toMatchObject({ ok: false, status: 'refused' });
  });

  it('is 4 — usage — when the command line is wrong', () => {
    expect(run('--json').code).toBe(4);
    expect(run('--json', 'not-a-yare-file.txt').code).toBe(4);
  });
});
