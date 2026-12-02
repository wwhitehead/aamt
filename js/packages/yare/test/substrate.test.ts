// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import { OPCODE, encodeProgram, insn } from '@aamt/vortex-vm';
import {
  RECORD_KIND_YARE_BYTECODE,
  RECORD_KIND_YARE_INDEX,
  packContainer,
  openContainer,
  sniffBytes,
  type ManifoldRecordInput,
  verifyContainer,
} from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import {
  YarbError,
  compile,
  encodeFn,
  invoke,
  liftFn,
  loadFunction,
  loadFunctions,
  packModule,
  codeLayer,
  runOnMachine,
  toFunction,
  type CompiledFn,
  type CompiledModule,
} from '../src/index';
import { differ, hostValue, lcg } from './helpers';

/**
 * Phase 3: Yare stored in the .aamt code layer and invoked from it. A container
 * carries bytecode and a signature — never executable code — and nothing runs
 * until the bytecode has been lifted and verified.
 */

const source = readFileSync(new URL('./fixtures/every-builtin.yare', import.meta.url), 'utf8');
const compiled = compile(source);
if (!compiled.ok) throw new Error(compiled.diagnostics.map((d) => d.message).join('\n'));
const mod: CompiledModule = compiled.module;
const bytes = packModule(mod, nodeSha384);

describe('a module in the code layer', () => {
  it('packs into a container that sniffs, opens and verifies', () => {
    expect(sniffBytes(bytes)).toMatchObject({ format: 'container' });
    expect(verifyContainer(bytes, nodeSha384)).toEqual({ ok: true, problems: [] });
    const code = openContainer(bytes).layer('code')!;
    expect(code.count).toBe(mod.functions.length + 1); // every function, plus the name index
    const kinds = [...code.records()].map((r) => r.kind);
    expect(kinds.filter((k) => k === RECORD_KIND_YARE_BYTECODE)).toHaveLength(mod.functions.length);
    expect(kinds.filter((k) => k === RECORD_KIND_YARE_INDEX)).toHaveLength(1);
  });

  it('carries no executable code: the lowered source is regenerated, never stored', () => {
    const text = new TextDecoder().decode(bytes);
    expect(text).not.toMatch(/\$\.frDist|\$\.geodesic|return \$r|function /);
  });

  it('locates a function in thought-space by its declared @tera (WP-34 tier: declared)', () => {
    const r = compile(`module m
lens technical = (thought, energy, resonance, action)
@tera(technical: 0.62, 0.4, 0.81, 0.3)
fn drift(a: tera<technical>, b: tera<technical>) -> tera<technical> { return geodesic(a, b, 0.15) }`);
    if (!r.ok) throw new Error('compile');
    const loc = openContainer(packModule(r.module, nodeSha384)).layer('code')!.record(0).locator;
    expect(loc).toMatchObject({ class: 'manifold', lens: 'technical', tier: 'declared' });
  });

  it('lifts every function back to the same bytecode and signature', () => {
    for (const fn of mod.functions) {
      const lifted = liftFn(encodeFn(mod, fn));
      expect(Array.from(lifted.program.words)).toEqual(Array.from(fn.program.words));
      expect(Array.from(lifted.program.constants)).toEqual(Array.from(fn.program.constants));
      expect(lifted.params).toEqual(fn.params);
      expect(lifted.result).toEqual(fn.result);
      expect(lifted.code.map((c) => c.builtin.name)).toEqual(fn.code.map((c) => c.builtin.name));
    }
  });

  it('runs every function loaded from the container bit-identically to the compiled one and the Machine', () => {
    const loaded = new Map(loadFunctions(openContainer(bytes)).map((f) => [f.name, f]));
    for (const fn of mod.functions) {
      const fromContainer = loaded.get(fn.name)!;
      const fresh = toFunction(fn, alu);
      const rnd = lcg(fn.name.length * 131);
      const purpose = fn.name === 't_pack' || fn.name === 't_merge' ? 'trit' : '';
      for (let s = 0; s < 100; s++) {
        const args = fn.params.map((p) => hostValue(p.type.t, rnd, purpose));
        const want = runOnMachine(fn, args);
        expect(differ(fromContainer.call(...args), want), `${fn.name} sample ${s}`).toBeNull();
        expect(differ(fresh(...args), want), `${fn.name} sample ${s}`).toBeNull();
      }
    }
  });

  it('invokes by name straight from bytes, lifting only that function', () => {
    const a = alu.makeReg([0.8, 0.2, 0.6, 0.4]);
    const b = alu.makeReg([0.1, 0.9, 0.3, 0.7]);
    expect(invoke(bytes, 'g_fr', [a, b])).toBe(alu.frDist(a, b));
    expect(() => invoke(bytes, 'no_such_fn', [])).toThrow(/no function no_such_fn/);
    expect(loadFunction(openContainer(bytes), 'g_fr').module).toBe('yare.fixtures.every_builtin');
  });
});

describe('verification refuses what it cannot trust, before anything runs', () => {
  const base = mod.functions.find((f) => f.name === 'g_fr')!;
  const forged = (patch: Partial<CompiledFn>): Uint8Array => encodeFn(mod, { ...base, ...patch });

  it('refuses a parameter name that would inject code — and the lowering cannot be made to inject one', () => {
    // Valid JavaScript both as a parameter and inside the body, so it would execute on call.
    const payload = "a = (globalThis.yarePwned = 'attacker code ran')";
    const g = globalThis as { yarePwned?: string };
    const unsafe = { ...base, params: [{ ...base.params[0]!, name: payload }, base.params[1]!] };

    // **The lowering sanitises a parameter name**, so even a forged signature that skipped verification
    // cannot name a parameter that executes: the payload becomes an ordinary identifier. This assertion
    // used to be the opposite (`yarePwned` was set here), which was the demonstrated hole; sanitising
    // closes it at the generator as well as at the verifier.
    try {
      toFunction(unsafe, alu)(alu.makeReg([0.5, 0.5, 0.5, 0.5]), alu.makeReg([0.2, 0.2, 0.2, 0.2]));
    } catch {
      /* the call itself may throw afterwards; the side effect is what is being checked */
    }
    expect(g.yarePwned).toBeUndefined();
    delete g.yarePwned;

    // The other half: the same record, read from a container, is refused before anything is generated.
    expect(() => liftFn(encodeFn(mod, unsafe))).toThrow(/not a usable identifier/);
    expect(g.yarePwned).toBeUndefined();
  });

  it('refuses a reserved word as a function name', () => {
    expect(() => liftFn(forged({ name: 'constructor' }))).not.toThrow(); // an identifier, and not reserved in Yare
    expect(() => liftFn(forged({ name: 'eval' }))).toThrow(/not a usable identifier/);
  });

  it('refuses an unknown opcode', () => {
    expect(() =>
      liftFn(forged({ program: encodeProgram([insn(0x7f, 2, 0, 1), insn(OPCODE.HALT)]) })),
    ).toThrow(/unknown opcode 0x7f/);
  });

  it('refuses a program whose register kinds do not line up (a geometry op on a scalar)', () => {
    const p = encodeProgram([insn(OPCODE.RI, 2, 0), insn(OPCODE.FR_DIST, 3, 2, 1), insn(OPCODE.HALT)]);
    expect(() => liftFn(forged({ program: p, result: { type: { t: 'f32' }, reg: 3 } }))).toThrow(
      /needs a tera in r2, which holds a f32/,
    );
  });

  it('refuses a read of a register nothing wrote', () => {
    const p = encodeProgram([insn(OPCODE.FR_DIST, 2, 0, 9), insn(OPCODE.HALT)]);
    expect(() => liftFn(forged({ program: p }))).toThrow(/reads r9 before anything writes it/);
  });

  it('refuses a register written twice, a missing HALT, and a stray immediate', () => {
    expect(() =>
      liftFn(
        forged({
          program: encodeProgram([
            insn(OPCODE.FR_DIST, 2, 0, 1),
            insn(OPCODE.FR_DIST, 2, 0, 1),
            insn(OPCODE.HALT),
          ]),
        }),
      ),
    ).toThrow(/writes r2 a second time/);
    expect(() => liftFn(forged({ program: encodeProgram([insn(OPCODE.FR_DIST, 2, 0, 1)]) }))).toThrow(
      /does not end in HALT/,
    );
    expect(() =>
      liftFn(forged({ program: encodeProgram([insn(OPCODE.FR_DIST, 2, 0, 1, 0.5), insn(OPCODE.HALT)]) })),
    ).toThrow(/carries an immediate it does not take/);
  });

  it('refuses an out-of-range immediate and a non-finite constant', () => {
    const geo = encodeProgram([insn(OPCODE.GEODESIC, 2, 0, 1, 1.5), insn(OPCODE.HALT)]);
    expect(() =>
      liftFn(forged({ program: geo, result: { type: { t: 'tera', lens: 'technical' }, reg: 2 } })),
    ).toThrow(/t must be in \[0, 1\]/);
    const inf = encodeProgram([insn(OPCODE.CONST_F, 2, 0, 0, Number.POSITIVE_INFINITY), insn(OPCODE.HALT)]);
    expect(() => liftFn(forged({ program: inf, result: { type: { t: 'f32' }, reg: 2 } }))).toThrow(
      /not finite/,
    );
  });

  it('refuses a SELECT that is not initialised by its MOVE', () => {
    const p = encodeProgram([insn(OPCODE.F_LT, 2, 0, 1), insn(OPCODE.SELECT, 3, 2, 0), insn(OPCODE.HALT)]);
    const f32 = { t: 'f32' } as const;
    const fn = {
      ...base,
      params: [
        { name: 'x', type: f32, reg: 0 },
        { name: 'y', type: f32, reg: 1 },
      ],
      result: { type: f32, reg: 3 },
      program: p,
    };
    expect(() => liftFn(encodeFn(mod, fn))).toThrow(/SELECT must follow the MOVE/);
  });

  it('refuses a lens the record does not declare, and a yoke that is not even', () => {
    const lensless = {
      ...base,
      params: [{ ...base.params[0]!, type: { t: 'tera', lens: 'mystic' } as const }, base.params[1]!],
    };
    expect(() => liftFn(encodeFn(mod, lensless))).toThrow(/not in the record's lens table/);
    expect(() => liftFn(forged({ yoke: { weight: 40, frequency: 32, under: 'cap' } }))).toThrow(
      /not evenly yoked/,
    );
  });

  it('refuses a truncated or relabelled record', () => {
    const good = encodeFn(mod, base);
    expect(() => liftFn(good.subarray(0, good.byteLength - 8))).toThrow(YarbError);
    const bad = good.slice();
    bad[0] = 0x58;
    expect(() => liftFn(bad)).toThrow(/not a YARB record/);
  });
});

describe('the name index', () => {
  it('finds a function through the index, and without one by scanning — the same function either way', () => {
    const indexed = openContainer(bytes);
    const plain = openContainer(packContainer({ layers: [codeLayer(mod)] }, nodeSha384)); // no hash port → no index
    expect([...plain.layer('code')!.records()].some((r) => r.kind === RECORD_KIND_YARE_INDEX)).toBe(false);
    for (const name of ['g_fr', 'd_resonate', 's_select']) {
      expect(Buffer.from(loadFunction(indexed, name).id)).toEqual(Buffer.from(loadFunction(plain, name).id));
    }
  });

  it('refuses an index that points a name at a different function', () => {
    const layer = codeLayer(mod, nodeSha384);
    const records = layer.records.map((r) => {
      if (r.kind !== RECORD_KIND_YARE_INDEX) return r;
      const entries = JSON.parse(new TextDecoder().decode(r.payload)) as { name: string; id: string }[];
      const fr = entries.find((e) => e.name === 'g_fr')!;
      const other = entries.find((e) => e.name === 'r_ri')!;
      fr.id = other.id; // forge: g_fr → r_ri's record
      return { ...r, payload: new TextEncoder().encode(JSON.stringify(entries)) };
    });
    const forged = openContainer(
      packContainer({ layers: [{ kind: 'code', records: records as ManifoldRecordInput[] }] }, nodeSha384),
    );
    expect(() => loadFunction(forged, 'g_fr')).toThrow(
      /points g_fr at yare\.fixtures\.every_builtin\.r_ri; refusing it/,
    );
  });
});
