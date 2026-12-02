// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Interpreter vs lowered TypeScript, same program, same inputs.
 *
 *   pnpm --filter @aamt/yare bench
 *
 * Measures what the lowering removes — fetch/decode, the opcode switch, the tagged
 * Slot union and per-operand checks — and nothing else: both paths call the same
 * ALU functions. Reports the median of several runs. Numbers are for the machine
 * it runs on; they are not a claim about any other.
 */

import * as alu from '@aamt/vortex-vm';
import { Machine, makeReg, slotTera, slotVec4 } from '@aamt/vortex-vm';
import { compile, toFunction, type CompiledFn } from '../src/index';

const SRC = `module bench
lens technical = (thought, energy, resonance, action)
fn resonance(q: tera<technical>, n: tera<technical>) -> f32 { return fr(q, n) }
fn pipeline(a: tera<technical>, b: tera<technical>, fibre: vec4) -> cell {
  let m = geodesic(a, b, 0.3)
  let p = make(kappa_proj(v(m), 0.02), technical)
  return state64(store_kappa(p, 0.02), fibre)
}`;

const r = compile(SRC);
if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('\n'));
const byName = (n: string): CompiledFn => r.module.functions.find((f) => f.name === n)!;

const N = 200_000;
const RUNS = 7;
const regs = Array.from({ length: 64 }, (_, i) =>
  makeReg([((i * 37) % 97) / 97, ((i * 53) % 89) / 89, ((i * 71) % 83) / 83, ((i * 13) % 79) / 79]),
);
const fibre = Float64Array.of(0.3, 0.6, 0.2, 0.9);

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[s.length >> 1]!;
}

function time(f: () => void): number {
  const t0 = performance.now();
  f();
  return performance.now() - t0;
}

function bench(fn: CompiledFn, args: (i: number) => unknown[]): void {
  const lowered = toFunction(fn, alu);
  const m = new Machine();
  let sink = 0;
  const interp = (): void => {
    for (let i = 0; i < N; i++) {
      const a = args(i);
      fn.params.forEach((p, k) => {
        m.regs[p.reg] =
          p.type.t === 'tera' ? slotTera(a[k] as alu.TeraReg) : slotVec4(a[k] as ArrayLike<number>);
      });
      m.run(fn.program);
      const s = m.regs[fn.result.reg]!;
      sink += s.kind === 'f32' || s.kind === 'u32' ? s.v : 0;
    }
  };
  const low = (): void => {
    for (let i = 0; i < N; i++) sink += lowered(...args(i)) as number;
  };
  for (let w = 0; w < 2; w++) {
    interp();
    low();
  }
  const ti = median(Array.from({ length: RUNS }, () => time(interp)));
  const tl = median(Array.from({ length: RUNS }, () => time(low)));
  const ns = (ms: number): string => `${((ms * 1e6) / N).toFixed(0)} ns/call`;
  console.log(
    `${fn.name.padEnd(10)} ${String(fn.code.length).padStart(2)} insn   Machine ${ns(ti).padStart(13)}   lowered ${ns(tl).padStart(13)}   ${(ti / tl).toFixed(1)}×   (sink ${sink > 0 ? '+' : '0'})`,
  );
}

console.log(`node ${process.version} · ${N} calls × ${RUNS} runs, median\n`);
bench(byName('resonance'), (i) => [regs[i & 63], regs[(i * 7) & 63]]);
bench(byName('pipeline'), (i) => [regs[i & 63], regs[(i * 7) & 63], fibre]);
