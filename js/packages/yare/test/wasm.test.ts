// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { Machine, f32Tensor } from '@aamt/vortex-vm';
import {
  WASM_COVERED,
  YareWasmError,
  compile,
  encodeFn,
  liftFn,
  lowerToWasm,
  runOnMachine,
  toWasmFunction,
  type CompiledFn,
  type CompiledModule,
} from '../src/index';

/** The WASM lowering: held to Object.is against the Machine, not to a tolerance. */

function mod(src: string): CompiledModule {
  const r = compile(src);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => `${d.line}:${d.col} ${d.message}`).join('\n'));
  return r.module;
}
function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}
const rnd = lcg(99);

const F_EDGE = [
  0,
  -0,
  1,
  -1,
  0.5,
  Number.NaN,
  Infinity,
  -Infinity,
  1e308,
  -1e308,
  5e-324,
  -5e-324,
  2 ** 53,
  1 / 3,
  // `exp`'s power-of-two scaling has a subnormal branch, and it is only reached around here: k =
  // ⌊x·log₂e⌋ lands in [−1074, −1023] for x in about [−745, −708]. Without these two the branch is
  // written, plausible and untested.
  -710,
  -744,
];
const U_EDGE = [0, 1, 2, 2 ** 31 - 1, 2 ** 31, 2 ** 32 - 1, 2 ** 32 - 2, 0x80000001, 0xdeadbeef];
const f32 = () =>
  rnd() < 0.3 ? F_EDGE[Math.floor(rnd() * F_EDGE.length)]! : (rnd() - 0.5) * 10 ** Math.floor(rnd() * 8 - 3);
const u32 = () => (rnd() < 0.3 ? U_EDGE[Math.floor(rnd() * U_EDGE.length)]! : Math.floor(rnd() * 2 ** 32));
const argsFor = (fn: CompiledFn) =>
  // A token is a row index, so it is drawn from a small range: a row sampled from all of `u32` is out of
  // range of any real tensor, and every row of this test would be the same vector — a trap. The refusal path
  // is the conformance file's job, where the vectors are pinned.
  fn.params.map((p) => (p.type.t === 'f32' ? f32() : p.type.t === 'token' ? Math.floor(rnd() * 4) : u32()));

function agree(fn: CompiledFn, rows = 3000): void {
  // The tensors are bound on **both** sides. A weight function compared without them would trap on the
  // machine and read zero from wasm, and the test would pass for the wrong reason.
  const weights = weightsFor(fn);
  const w = toWasmFunction(fn, weights);
  for (let k = 0; k < rows; k++) {
    const args = argsFor(fn);
    const want = runOnMachine(fn, args, weights.length ? new Machine({ weights }) : new Machine()) as number;
    const got = w(...args);
    if (!Object.is(got, want))
      throw new Error(`${fn.name}(${args.join(', ')}): wasm ${got}, machine ${want}`);
  }
}

const EVERY = mod(`module wasm.every
weights W: f32[4, 8] = "wasm.every.w"
fn add(x: f32, y: f32) -> f32 { return x + y }
fn sub(x: f32, y: f32) -> f32 { return x - y }
fn mul(x: f32, y: f32) -> f32 { return x * y }
fn div(x: f32, y: f32) -> f32 { return x / y }
fn neg(x: f32) -> f32 { return -x }
fn mn(x: f32, y: f32) -> f32 { return min(x, y) }
fn mx(x: f32, y: f32) -> f32 { return max(x, y) }
fn less(x: f32, y: f32) -> u32 { return lt(x, y) }
fn pick(c: u32, x: f32, y: f32) -> f32 { return select(c, x, y) }
fn pick_u(c: u32, x: phase, y: phase) -> phase { return select(c, x, y) }
fn konst() -> f32 { return 0.1 + 0.2 }
fn konst_u() -> u32 { let k: u32 = 4294967295
  return k }
fn adv(p: phase, q: phase) -> phase { return advance(p, q) }
fn dbl(p: phase) -> phase { return advance(p, p) }
fn adv3(p: phase, q: phase, r: phase) -> phase { return advance(advance(p, q), r) }
fn adv4(p: phase, q: phase, r: phase, s: phase) -> phase { return advance(advance(p, q), advance(r, s)) }
fn at(r: rate, t: tick) -> phase { return phase_at(r, t) }
fn s1(p: phase) -> u32 { return sector(p, 1) }
fn s3(p: phase) -> u32 { return sector(p, 3) }
fn s1000(p: phase) -> u32 { return sector(p, 1000) }
fn smax(p: phase) -> u32 { return sector(p, 65536) }
fn br(p: phase) -> u32 { return breath(p) }
fn wave(p: phase) -> f32 { return osc(p) }
fn fl(x: f32) -> f32 { return floor(x) }
fn sq(x: f32) -> f32 { return sqrt(x) }
fn die(s: u32, t: u32) -> f32 { return rand(s, t) }
fn ex(x: f32) -> f32 { return exp(x) }
fn mixed(x: f32, y: f32, r: rate, t: tick) -> f32 {
  let a = osc(phase_at(r, t)) * x
  return select(lt(a, y), max(a, y) * 2 - x / 3, min(a, y) + -y)
}
fn wread(x: f32) -> f32 { return wat(W, 1, 2) * x }
fn wread_last(x: f32) -> f32 { return wat(W, 3, 7) + x }
fn wdot4(t: trit) -> f32 { return wdot(W, 1, 2, trit_unpack(t)) }
fn wdot4_first(t: trit) -> f32 { return wdot(W, 0, 0, trit_unpack(t)) }
fn wmat4(t: trit) -> f32 { return wdot(W, 0, 4, wmat(W, 0, 0, trit_unpack(t))) }
fn wrow4(t: token) -> f32 { return wdot(W, 0, 0, wrow(W, t, 0)) }
// lt_u over the full u32 domain, including values above 2^31 — the only inputs that tell an unsigned
// compare from a signed one, and the reason the WASM form is i32.lt_u rather than i32.lt_s.
fn below(a: u32, b: u32) -> u32 { return lt_u(a, b) }
fn cell_below(a: cell, b: cell) -> u32 { return lt_u(a, b) }
fn sign_flip(x: u32) -> u32 { return lt_u(0, x) }`);

/**
 * The tensor `EVERY` reads: the same exact binary values the conformance file uses (`i / 8 - 2`), so a
 * disagreement here is about the lowering and not about how a decimal was rounded into an `f32`.
 */
const EVERY_WEIGHTS = [f32Tensor(Float32Array.from(Array.from({ length: 32 }, (_, i) => i / 8 - 2)), 4, 8)];
/** Bound only for the functions that read them: a function with no bindings must not pay for a memory. */
const weightsFor = (fn: CompiledFn) => (fn.weights?.length ? EVERY_WEIGHTS : []);

describe('the WASM lowering, bit for bit', () => {
  for (const fn of EVERY.functions)
    it(`${fn.name}: Object.is against the Machine over 3,000 inputs with IEEE edge cases`, () => agree(fn));

  it('covers every row it claims to, and each is exercised above', () => {
    const used = new Set(EVERY.functions.flatMap((f) => f.code.map((c) => c.builtin.name)));
    expect([...WASM_COVERED].filter((n) => !used.has(n))).toEqual([]);
  });

  it('runs the mind sandbox’s own policy functions exactly', () => {
    const src = readFileSync(fileURLToPath(new URL('./fixtures/mind.yare', import.meta.url)), 'utf8');
    const m = mod(src);
    const covered = ['next_lead', 'next_lead_naive', 'octo_sector', 'octo_advance'];
    for (const name of covered)
      agree(
        m.functions.find((f) => f.name === name)!,
        20_000,
      );
    // agree / spread take a duplex: refused by name, not approximated.
    expect(() => lowerToWasm(m.functions.find((f) => f.name === 'agree')!)).toThrow(
      /takes scalars only|does not cover/,
    );
  });

  it('lowers bytecode lifted from a container the same way (driven by opcode, not by the compiler)', () => {
    const fn = EVERY.functions.find((f) => f.name === 'mixed')!;
    agree(liftFn(encodeFn(EVERY, fn)) as CompiledFn, 500);
  });

  it('keeps every module under 4 KB, so an Electron renderer may compile it synchronously', () => {
    for (const fn of EVERY.functions) {
      // The tensors are handed over for the functions that read them: without them the lowering refuses
      // the slot, which is the right answer to a different question. The size claim is about the module,
      // and the module stays small *because* the tensors live in the memory the host imports.
      const l = lowerToWasm(fn, weightsFor(fn));
      expect(WebAssembly.validate(l.bytes as BufferSource)).toBe(true);
      expect(l.bytes.byteLength).toBeLessThan(4096);
    }
  });

  it('refuses what it does not cover, by name', () => {
    const m = mod(`module r
lens technical = (thought, energy, resonance, action)
fn geo(a: tera<technical>, b: tera<technical>) -> f32 { return fr(a, b) }
fn vec(x: vec4) -> f32 { return 1 }
fn tri(x: f32) -> trit { return verdict(x, 0.25) }`);
    expect(() => lowerToWasm(m.functions[0]!)).toThrow(YareWasmError);
    expect(() => lowerToWasm(m.functions[0]!)).toThrow(/fr/);
    expect(() => lowerToWasm(m.functions[1]!)).toThrow(/vec4; the WASM path takes scalars only/);
    expect(() => lowerToWasm(m.functions[2]!)).toThrow(/verdict/);
  });
});
