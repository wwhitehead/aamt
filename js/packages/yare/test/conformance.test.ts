// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Conformance (guide F3). The committed `conformance/vectors.json` is the specification of the VM, so
 * the tests that matter are: the file is not stale, the reference still reproduces it, and every
 * backend either agrees with it bit for bit or says plainly that it cannot lower the vector.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  BACKENDS,
  CONFORMANCE_PROGRAMS,
  NotCoveredError,
  conformanceReceipt,
  decodeNumber,
  encodeNumber,
  generateConformance,
  loweredBackend,
  machineBackend,
  parseConformance,
  runConformance,
  sameBits,
  serializeConformance,
  wasmBackend,
  type ConformanceBackend,
  type ConformanceFile,
} from '../src/conformance';
import { OPCODE_CLASSES, f32Tensor, weightAt as machineWeightAt, type WeightTensor } from '@aamt/vortex-vm';
import { compile } from '../src/compile';
import { lowerToWasm, toWasmFunction } from '../src/wasm';
import { generateReceiptKey, outcomeIdentity, receiptId, replayVerdict, signReceipt, verifyReceipt } from '@aamt/receipts';

const COMMITTED = readFileSync(new URL('../conformance/vectors.json', import.meta.url), 'utf8');
const file: ConformanceFile = parseConformance(COMMITTED);

describe('the number encoding', () => {
  it('round-trips every interesting double, bit for bit', () => {
    for (const n of [0, -0, 1, -1, 0.1, 1e308, -1e308, 5e-324, Infinity, -Infinity, NaN]) {
      expect(sameBits(decodeNumber(encodeNumber(n)), n), String(n)).toBe(true);
    }
  });

  it('separates the two zeros, which === does not', () => {
    const zero = 0;
    const minusZero = -0;
    // `===` conflates them; a fingerprint must not, or a world hash depends on a sign nobody meant.
    expect(zero === minusZero).toBe(true);
    expect(sameBits(zero, minusZero)).toBe(false);
  });

  it('treats NaN as itself, so a NaN result is a stable expectation', () => {
    expect(sameBits(NaN, NaN)).toBe(true);
  });
});

describe('the committed file', () => {
  it('is a versioned conformance file with both programs and vectors', () => {
    expect(file.format).toBe('yare-conformance');
    // Version 2 carries weight tensors. A version-1 reader cannot bind them, so the bump is a promise
    // rather than a formality.
    expect(file.version).toBe(2);
    expect(file.programs.length).toBe(CONFORMANCE_PROGRAMS.length);
    expect(file.vectors.length).toBe(CONFORMANCE_PROGRAMS.length * 48);
  });

  it('is not stale: regenerating it produces the same bytes', () => {
    // This is what makes the file a specification rather than a snapshot. Change an opcode's behaviour
    // and this fails, and the diff of `vectors.json` is the review.
    expect(serializeConformance(generateConformance())).toBe(COMMITTED);
  });

  it('records what each program needs, so the file documents its own coverage', () => {
    for (const p of file.programs) {
      expect(p.features.length, p.id).toBeGreaterThan(0);
      expect(p.cost, p.id).toBeGreaterThanOrEqual(1);
    }
    // The math programs are exactly the ones that need the `math` feature (F4), which is how a reader
    // sees which part of the ISA the file exercises.
    const maths = file.programs.filter((p) => p.features.includes('math')).map((p) => p.id).sort();
    expect(maths).toEqual(['f32-exp', 'f32-floor', 'f32-rand', 'f32-sqrt']);
  });

  it('keeps exactly one program in the tolerant tier, and says why', () => {
    // A second tolerant vector would be a silent loosening of the bit-exactness claim.
    expect(file.programs.filter((p) => p.tier === 'tolerant').map((p) => p.id)).toEqual(['f32-osc']);
  });

  it('names a program that exists for every vector', () => {
    const ids = new Set(file.programs.map((p) => p.id));
    for (const v of file.vectors) expect(ids.has(v.program), v.id).toBe(true);
  });

  /**
   * The regression that matters most in this file.
   *
   * 336 committed vectors once expected `TypeError`, because a register-valued argument was cast to a
   * `TeraReg` instead of being built from its lanes: the slot was tagged `tera` with no `theta` behind
   * it, and `frDist` threw — identically on the Machine and on the lowered TypeScript, so every backend
   * agreed. Both traps read as passes, four ISA classes reported coverage they did not have, and the
   * count of passes could not tell the difference.
   *
   * Two things now hold it shut. Every expected fault is a `Trap`, because every fault the ISA defines
   * is one — `expect` used to raise `TypeError` for a slot-kind mismatch, which put a TypeScript
   * implementation detail into a specification file. And the generator refuses to record anything that is
   * not a `Trap`, so a harness defect fails the build instead of quietly becoming the spec.
   */
  it('expects only ISA traps, never a host-language error class', () => {
    const traps = file.vectors.filter((v) => 'trap' in v.expect);
    expect(traps.length).toBeGreaterThan(0);
    for (const v of traps) {
      if ('trap' in v.expect) expect(v.expect.trap, v.id).toBe('Trap');
    }
  });

  it('has numeric — not refusal-only — coverage of every class a full backend implements', () => {
    for (const name of ['machine', 'ts'] as const) {
      const r = runConformance(file, BACKENDS[name]!());
      expect(r.failed, `${name} failed`).toEqual([]);
      for (const c of OPCODE_CLASSES) {
        const k = r.byClass[c];
        // `vectors > 0` alone was the old check, and it is exactly what let four classes look healthy
        // while every one of their vectors was a refusal. The number that has to be non-zero is the
        // numeric one: passed minus the ones that expected a trap.
        expect(k.vectors - k.trapped, `${name}/${c}`).toBeGreaterThan(0);
      }
    }
  });

  it('counts trap-expectations per class, so a refusal cannot read as arithmetic', () => {
    // `trapped` is on the report precisely so this is checkable. If a future class were covered only by
    // refusals, `vectors` would stay healthy and this count would be the only thing that moved.
    const r = runConformance(file, BACKENDS.machine!());
    const trappedTotal = Object.values(r.byClass).reduce((n, k) => n + k.trapped, 0);
    const trapsInFile = file.vectors.filter((v) => 'trap' in v.expect).length;
    // The weight row programs span several classes each, so the per-class total is at least the file's.
    expect(trappedTotal).toBeGreaterThanOrEqual(trapsInFile);
    expect(trapsInFile).toBeGreaterThan(0);
  });
});

describe('every backend against the committed file', () => {
  it('the reference reproduces it, which is the file being self-consistent', () => {
    const r = runConformance(file, machineBackend());
    expect(r.failed.map((f) => `${f.id}: ${f.why}`)).toEqual([]);
    expect(r.passed).toBe(file.vectors.length);
  });

  it('the lowered TypeScript agrees on every vector, bit for bit', () => {
    const r = runConformance(file, loweredBackend());
    expect(r.failed.map((f) => `${f.id}: ${f.why}`)).toEqual([]);
    expect(r.passed).toBe(file.vectors.length);
  });

  it('the WASM lowering covers every vector it can, and the register programs are the ones it cannot', () => {
    const r = runConformance(file, wasmBackend());
    expect(r.failed.map((f) => `${f.id}: ${f.why}`)).toEqual([]);
    // This assertion has been through five states and each was a measurement. It named four uncovered
    // programs and was the reason `floor`, `sqrt`, `rand` and `exp` got lowered; then the four weight
    // programs; then it read empty once class 0x9 was done; then the *register* programs went out; and
    // now the *vector* programs have joined them, because `lane` reads a `vec4` and this lowering maps
    // registers to scalars.
    //
    // That last set is not a gap to close — a tera is not a scalar and a vec4 has no single local to read
    // a lane out of — so it is pinned **by program**: a new skip is a regression, and a shorter list means
    // the register model landed and this line must change. `LT_U` did *not* add to this list, which is the
    // point of it being a scalar: it went in as coverage, 144 vectors, with no new skip.
    expect([...new Set(r.skipped.map((s) => s.id.split('#')[0]))].sort()).toEqual([
      'addr-chirality',
      'addr-wellformed',
      'cons-nu',
      'duplex-mirror',
      'fabric-page',
      'geo-fr',
      'readout-coherence',
      'readout-entropy',
      'readout-ri',
      'vec4-lane-0',
      'vec4-lane-1',
      'vec4-lane-2',
      'vec4-lane-3',
      'vec4-lane-diff',
    ]);
    // Every skip is a refusal **by name** — the lowering says which builtin it cannot take, rather than
    // silently answering something else.
    expect(r.skipped.every((s) => /does not cover/.test(s.why))).toBe(true);
    expect(r.passed).toBe(file.vectors.length - r.skipped.length);
  });

  it('reads every kind as `weightAt` reads it, which is the function the lowering mirrors', () => {
    // Four kinds, four pieces of arithmetic: a load; a nibble minus a bias times a scale; a select inside a
    // select; and a select. Comparing against `weightAt` rather than against a literal is deliberate — the
    // lowering's job is to agree with the host function the Machine calls, so that is what it is held to.
    const packed = (kind: 'int4' | 'ternary' | '1bit'): WeightTensor => ({
      kind,
      rows: 4,
      cols: 8,
      groupSize: 32,
      scales: Float32Array.from([0.5]),
      packed: Uint32Array.from([0x76543210, 0xfedcba98, 0x01234567, 0x89abcdef]),
    });
    const cases: [string, WeightTensor][] = [
      ['f32', f32Tensor(Float32Array.from(Array.from({ length: 32 }, (_, i) => i / 8 - 2)), 4, 8)],
      ['int4', packed('int4')],
      ['ternary', packed('ternary')],
      ['1bit', packed('1bit')],
    ];
    for (const [kind, t] of cases) {
      const r = compile(`module m\nweights W: ${kind}[4, 8] = "conformance.w"\nfn f(a: f32) -> f32 {\n  return wat(W, 1, 2) * a\n}\n`);
      if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('; '));
      const fn = r.module.functions.find((x) => x.name === 'f')!;
      expect(toWasmFunction(fn, [t])(2), kind).toBe(machineWeightAt(t, 1 * 8 + 2) * 2);
    }
  });

  it('refuses a packed row, which is the one weight read the computed address cannot do', () => {
    // Class 0x9 is complete on this path now — `wrow` included. The one refusal left inside it is a *packed*
    // row: its address is computed at run time, so the word, the shift and the group's scale would all have to
    // be computed too, and the packing arithmetic is written for compile-time offsets.
    const r = compile('module m\nweights Q: int4[4, 8] = "conformance.q"\nfn f(t: token) -> f32 {\n  return wdot(Q, 0, 0, wrow(Q, t, 0))\n}\n');
    if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('; '));
    const fn = r.module.functions.find((x) => x.name === 'f')!;
    const q = { kind: 'int4' as const, rows: 4, cols: 8, groupSize: 32, scales: Float32Array.from([1]), packed: Uint32Array.from([0, 0, 0, 0]) };
    expect(() => lowerToWasm(fn, [q])).toThrowError(/wrow reads f32 rows only/);
  });

  it('names its backends, so a flag can select one', () => {
    for (const [name, make] of Object.entries(BACKENDS)) expect(make().name, name).toBe(name);
  });
});

describe('the runner can fail, or it would be worthless', () => {
  const one: ConformanceFile = {
    format: 'yare-conformance',
    version: 2,
    generatedBy: 'test',
    programs: [{ id: 'p', source: 'module m\nfn f(a: f32) -> f32 { return a }', fn: 'f', tier: 'exact', features: ['core'], cost: 1 }],
    vectors: [{ id: 'p#0', program: 'p', args: [encodeNumber(1)], expect: { value: encodeNumber(1) } }],
  };

  it('catches a backend that returns the wrong value', () => {
    const r = runConformance(one, { name: 'wrong', run: () => 2 });
    expect(r.failed).toHaveLength(1);
    expect(r.failed[0]!.why).toContain('is not');
    expect(r.passed).toBe(0);
  });

  it('counts a backend that cannot lower a vector as skipped, never as passed', () => {
    const r = runConformance(one, {
      name: 'partial',
      run: () => {
        throw new NotCoveredError('no lowering for this');
      },
    });
    expect(r.passed).toBe(0);
    expect(r.skipped).toHaveLength(1);
    expect(r.failed).toEqual([]);
  });

  it('catches a backend that returns where the reference trapped', () => {
    const trapped: ConformanceFile = { ...one, vectors: [{ id: 'p#0', program: 'p', args: [encodeNumber(1)], expect: { trap: 'Trap' } }] };
    expect(runConformance(trapped, { name: 'ok', run: () => 1 }).failed).toHaveLength(1);
    const throwsTrap: ConformanceBackend = {
      name: 'traps',
      run: () => {
        const e = new Error('trap');
        e.name = 'Trap';
        throw e;
      },
    };
    expect(runConformance(trapped, throwsTrap).passed).toBe(1);
  });

  it('skips a vector whose program is missing rather than inventing a pass', () => {
    const orphan: ConformanceFile = { ...one, vectors: [{ id: 'q#0', program: 'q', args: [], expect: { value: encodeNumber(0) } }] };
    const r = runConformance(orphan, machineBackend());
    expect(r.passed).toBe(0);
    expect(r.skipped).toHaveLength(1);
  });
});

/**
 * F1 and F3 together: a receipt for a conformance run, which is the smallest genuinely *challengeable*
 * thing this platform can hand another party. A second machine runs the same file on the same backend
 * and compares identities; a float that diverges changes the report, which changes the identity.
 */
describe('a receipt for a conformance run', () => {
  it('is identical for two runs of the same backend, so it replays', async () => {
    const report = runConformance(file, machineBackend());
    const a = await conformanceReceipt(file, report, { at: 1 });
    const b = await conformanceReceipt(file, report, { at: 1 });
    expect(await receiptId(a)).toBe(await receiptId(b));
    expect(replayVerdict(a, b).verdict).toBe('identical');
  });

  it('differs when a backend reports something else, which is the whole point', async () => {
    const machine = await conformanceReceipt(file, runConformance(file, machineBackend()), { at: 1 });
    const wasm = await conformanceReceipt(file, runConformance(file, wasmBackend()), { at: 1 });
    expect(outcomeIdentity(machine.outcome)).not.toBe(outcomeIdentity(wasm.outcome));
    expect(replayVerdict(machine, wasm).verdict).toBe('differs');
  });

  it('signs and verifies, and carries the cost and features from F4', async () => {
    const key = await generateReceiptKey();
    const r = await conformanceReceipt(file, runConformance(file, machineBackend()), { at: 1 });
    expect((await verifyReceipt(await signReceipt(r, key), key.publicKey)).ok).toBe(true);
    expect(r.cost).toBe(file.programs.reduce((n, p) => n + p.cost, 0));
    expect(r.features).toContain('math');
    expect(r.replay).toBe('exact');
  });

  it('records what it ran, so a reader can see the file changed', async () => {
    const report = runConformance(file, machineBackend());
    const r = await conformanceReceipt(file, report, { at: 1 });
    const other = await conformanceReceipt({ ...file, programs: file.programs.slice(1) }, report, { at: 1 });
    expect(r.code).not.toBe(other.code);
  });

  /*
   * Coverage, by opcode class.
   *
   * The report can say "2160 passed, 0 failed, 0 skipped" and a reader will take it for full coverage.
   * It is not, and this is the measurement that says so: a skip count only ever measures what the file
   * *asks*, and a class the file never touches is not passing, not skipped, and not mentioned.
   */
  it('names every opcode class, including the ones the file never exercises', () => {
    const report = runConformance(file, machineBackend());
    // Every class the ISA has appears, zeros included. A class that were simply absent would read as fine.
    expect(Object.keys(report.byClass).sort()).toEqual([...OPCODE_CLASSES].sort());

    // What the committed file actually covers. This is the pin, and it is deliberately a *set* rather than
    // a count: adding a class to the file must change this line, which is how a gap gets closed on purpose
    // instead of drifting shut. `weights` joined when class 0x9 got its first programs.
    const covered = Object.entries(report.byClass)
      .filter(([, c]) => c.vectors > 0)
      .map(([name]) => name)
      .sort();
    // **Every class of the ISA**, which is what three commits of "the file cannot express this" was standing
    // in the way of. The six that read as unwritten needed the file to carry a register; `duplex` needed a
    // program whose opcode is in that class but whose operands are not duplexes, because a duplex *value* is
    // two registers and this file carries one.
    expect(covered).toEqual(['address', 'conservation', 'control', 'duplex', 'fabric', 'geometry', 'readout', 'scalar', 'temporal', 'trit', 'weights']);
    expect(Object.values(report.byClass).filter((c) => c.vectors === 0)).toHaveLength(0);
  });

  it('carries a tensor for every program that declares a binding, so no vector is a binding trap', () => {
    // The failure this guards against is a generator mistake recorded as the *expected* answer: run a weight
    // program without its tensors and the machine traps with "slot not bound", and the file would pin that
    // trap as correct. The check is direct — every source that declares a binding must carry its tensor —
    // rather than counting traps, because traps are legitimate now: `wrow` refuses a row outside the tensor,
    // and a tera lane sampled from the float edges can be `NaN`.
    for (const p of file.programs) {
      const declares = /^weights /m.test(p.source);
      expect(Boolean(p.weights?.length), p.id).toBe(declares);
    }
    // And every trap comes from a program that *can* refuse by design, which a missing binding would not be.
    const traps = file.vectors.filter((v) => 'trap' in v.expect);
    expect(traps.length).toBeGreaterThan(0);
    for (const v of traps) expect(v.program, v.id).toMatch(/^w-row4|^(geo|readout|addr|cons|fabric|duplex)-/);
    const weightVectors = file.vectors.filter((v) => v.program.startsWith('w-at-'));
    expect(weightVectors.length).toBeGreaterThan(0);
    for (const v of weightVectors) expect('value' in v.expect).toBe(true);
    // And the file carries the data the vectors are answers about.
    const program = file.programs.find((p) => p.id === 'w-at-first')!;
    const spec = program.weights?.[0];
    expect(spec?.kind).toBe('f32');
    expect(spec?.rows).toBe(4);
    expect(spec?.kind === 'f32' ? spec.data.length : 0).toBe(32);
  });

  it('counts a vector once per class its program touches', () => {
    // A program spans classes, so a vector belongs to all of them: the question is whether a class is
    // exercised at all, not which single class owns the vector. Every vector must therefore appear in at
    // least one class, or the table would be understating what ran.
    const report = runConformance(file, machineBackend());
    const total = Object.values(report.byClass).reduce((n, c) => n + c.vectors, 0);
    expect(total).toBeGreaterThanOrEqual(file.vectors.length);
    const passed = Object.values(report.byClass).reduce((n, c) => n + c.passed, 0);
    expect(passed).toBeGreaterThanOrEqual(report.passed);
  });
});
