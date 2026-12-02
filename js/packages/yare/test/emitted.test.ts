// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { compile, emitTypeScript, runOnMachine } from '../src/index';
import * as emitted from './fixtures/every-builtin.gen';
import { differ, hostValue, lcg } from './helpers';

/**
 * The real emitted module. `every-builtin.gen.ts` is checked in, type-checked by
 * this package's `tsc`, and must (1) match what the compiler emits today and
 * (2) agree bit for bit with the bytecode on the Machine, through its own
 * imports — not through the in-memory form.
 */
const source = readFileSync(new URL('./fixtures/every-builtin.yare', import.meta.url), 'utf8');
const onDisk = readFileSync(new URL('./fixtures/every-builtin.gen.ts', import.meta.url), 'utf8');
const result = compile(source);
if (!result.ok) throw new Error(result.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
const mod = result.module;

describe('the emitted module for every builtin', () => {
  it('is up to date with its .yare source (regenerate with: pnpm yarec packages/yare/test/fixtures/every-builtin.yare)', () => {
    expect(emitTypeScript(mod, { sourceName: 'every-builtin.yare' })).toBe(onDisk);
  });

  it('is deterministic', () => {
    const again = compile(source);
    if (!again.ok) throw new Error('recompile failed');
    expect(emitTypeScript(again.module, { sourceName: 'every-builtin.yare' })).toBe(onDisk);
  });

  for (const fn of mod.functions) {
    it(`${fn.name}: emitted TypeScript ≡ Machine bytecode`, () => {
      const lowered = (emitted as unknown as Record<string, (...a: unknown[]) => unknown>)[fn.name];
      expect(typeof lowered).toBe('function');
      const rnd = lcg(fn.name.length * 7919);
      const purpose = fn.name === 't_pack' || fn.name === 't_merge' ? 'trit' : '';
      for (let s = 0; s < 200; s++) {
        const args = fn.params.map((p) => hostValue(p.type.t, rnd, purpose));
        expect(differ(runOnMachine(fn, args), lowered!(...args)), `${fn.name} sample ${s}`).toBeNull();
      }
    });
  }

  it('gives each lens typed accessors over one register', () => {
    const w = { thought: 0.9, emotion: 0.2, reason: 0.6, action: 0.4 };
    expect(emitted.wisdom.fromV(emitted.wisdom.toV(w))).toEqual(w);
    expect(emitted.LENSES.technical).toEqual(['thought', 'energy', 'resonance', 'action']);
    // Same four numbers, read through the other lens: re-reading names, not values.
    const t = emitted.technical.fromV(emitted.wisdom.toV(w));
    expect([t.thought, t.energy, t.resonance, t.action]).toEqual([0.9, 0.2, 0.6, 0.4]);
    expect(emitted.g_fr(emitted.technical.reg(t), emitted.technical.reg(t))).toBe(0);
  });

  it('records the yoke and the instruction count in each doc comment', () => {
    expect(onDisk).toMatch(/fn g_geodesic.*weight 12 under cap = 32 \(0\.375 ≤ 1\)/);
    expect(onDisk).toMatch(/fn composed.*4 instructions/);
  });
});

it('a lens-branded register refuses the other lens at the TypeScript level', () => {
  const w = emitted.wisdom.reg({ thought: 0.5, emotion: 0.5, reason: 0.5, action: 0.5 });
  // @ts-expect-error — a wisdom register is not a technical one; re-read explicitly in Yare with `as`.
  emitted.g_fr(w, w);
  expect(hostValue('tera', lcg(1))).toBeTruthy();
});
