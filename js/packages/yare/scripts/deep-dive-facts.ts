// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * What the language actually says and does, for the Yare deep-dive film: each line is the compiler's or
 * admission's own output on a small source, so the film can quote the refusal word for word instead of
 * paraphrasing it. packages/video/scripts/capture-receipts.mts (section yaredeep) parses the FACT lines and
 * throws if one is missing, so a renamed message cannot leave the film quoting something the compiler no
 * longer says.
 *
 *   pnpm --filter @aamt/yare exec tsx scripts/deep-dive-facts.ts
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { openContainer } from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import { admit, compile, loadFunctions, packModule, runExamples, runOnMachine } from '../src/index';

const HEAD = `module deep
lens wisdom    = (thought, emotion, reason,    action)
lens technical = (thought, energy,  resonance, action)
frequency cap = capacity(0.5)
`;
const fact = (key: string, value: string | number) => console.log(`FACT ${key} ${String(value).replace(/\s+/g, ' ')}`);
const refusal = (body: string): string => {
  const r = compile(HEAD + body);
  if (r.ok) throw new Error(`expected a refusal for: ${body}`);
  return r.diagnostics[0]!.message;
};
const compiled = (body: string) => {
  const r = compile(HEAD + body);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('\n'));
  return r.module;
};

// 1. Two readings of the same four numbers: mixing them is refused, an explicit re-read costs nothing.
fact('lens-mix', refusal('fn f(a: tera<wisdom>, b: tera<technical>) -> f32 { return fr(a, b) }'));
fact('lens-as-insns', compiled('fn f(a: tera<wisdom>, b: tera<technical>) -> f32 { return fr(a as technical, b) }').functions[0]!.code.length);

// 2. Total: no recursion, no unbounded loop, so every program ends.
fact('recursion', refusal('fn f(a: tera<wisdom>) -> f32 { return g(a) }\nfn g(a: tera<wisdom>) -> f32 { return f(a) }'));
fact('dynamic-index', refusal('fn f(x: f32, i: f32) -> f32 { let a = [1.0, 2.0] return a[i] }'));
const loop = compiled('fn sum4(x: f32) -> f32 { let a = [x, x, x, x] let s: f32 = 0.0 for i in 0..4 { s = s + a[i] } return s }');
fact('loop-insns', loop.functions[0]!.code.length);

// 3. The yoke: the cost is stated, and checked before anything runs.
fact('yoke-ok', compiled('fn f(a: tera<wisdom>) -> f32 weight 32 under cap { return ri(a) }').functions[0]!.yoke!.weight);
fact('yoke-refused', refusal('fn f(a: tera<wisdom>) -> f32 weight 33 under cap { return ri(a) }'));

// 4. Meaning never becomes an address.
fact('address', refusal('fn f(a: tera<wisdom>) -> page { return parent_page(meji(a)) }'));

// 5. Examples are claims admission runs; one catches what parity cannot.
const wrong = admit(`${HEAD}fn ease(x: f32) -> f32 { return x * 2.0 }\nexample ease(3.0) == 7.0`, { requireYoke: false });
if (wrong.admitted) throw new Error('a false example was admitted');
fact('example-refused', wrong.reasons.find((r) => r.includes('example')) ?? wrong.reasons[0]!);
const selfConsistent = admit(`${HEAD}fn ease(x: f32) -> f32 { return x + 2.0 }\nexample ease(3.0) == 6.0`, { requireYoke: false });
fact('self-consistent-caught', selfConsistent.admitted ? 'Admitted' : 'Refused');

// 6. A real decision module from the corpus: what it can do is fixed in its source.
const decideSrc = readFileSync(fileURLToPath(new URL('../corpus/decide.yare', import.meta.url)), 'utf8');
const decide = compile(decideSrc);
if (!decide.ok) throw new Error('corpus/decide.yare no longer compiles');
const ran = runExamples(decide.module);
fact('decide-functions', decide.module.functions.length);
fact('decide-examples', `${ran.filter((e) => e.ok).length} of ${ran.length}`);
const propose = decide.module.functions.find((f) => f.name === 'propose')!;
fact('decide-propose-insns', propose.code.length);
fact('decide-propose-weight', `${propose.yoke!.weight} / ${propose.yoke!.frequency}`);
fact('decide-propose-idle', runOnMachine(propose, [[0.5, 0.5, 0.5, 0.5]] as never) === 4 ? 'go home' : 'other');

// 7. Identity: the function's 48-byte id comes from its bytes. Change a threshold, the id moves.
const idOf = (src: string, name: string) => {
  const r = compile(src);
  if (!r.ok) throw new Error('identity source no longer compiles');
  const f = loadFunctions(openContainer(packModule(r.module, nodeSha384))).find((x) => x.name === name)!;
  return Buffer.from(f.id).toString('hex');
};
const before = idOf(decideSrc, 'propose');
const after = idOf(decideSrc.replace('const idle_at:   f32 = 0.25', 'const idle_at:   f32 = 0.26'), 'propose');
const again = idOf(decideSrc, 'propose');
fact('id-bits', (before.length / 2) * 8);
fact('id-head', before.slice(0, 16));
fact('id-after-head', after.slice(0, 16));
fact('id-threshold-changes', before !== after ? 'New identity' : 'Same identity');
fact('id-stable', before === again ? 'Same identity' : 'Different');
