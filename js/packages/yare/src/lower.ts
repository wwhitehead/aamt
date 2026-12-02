// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The TypeScript lowering: compiled Yare → straight-line code over the ALU.
 *
 * ## What "lowering" means here
 *
 * Each instruction becomes one `const` binding that calls the ALU function the
 * reference `Machine` calls for that opcode, with the same operand conversions
 * (`builtins.ts` holds the templates). What disappears is everything the
 * interpreter does *around* the math: fetching and decoding a `u32`, the opcode
 * `switch`, the tagged `Slot` union, and the per-operand `expect` check. The
 * checker has already proved what the interpreter re-checks at run time.
 *
 * Because both paths run the same ALU functions on the same `f64` values, the
 * lowering is held to `Object.is` on every output lane, not a tolerance
 * (`test/parity.test.ts`).
 *
 * ## Two forms
 *
 * - {@link emitTypeScript} — a module file importing `@aamt/vortex-vm`, with lens
 *   types and lens-branded registers, for checking in next to its `.yare` source.
 * - {@link toFunction} — an in-memory function over a supplied ALU namespace, for
 *   tests and tools. Same statements; only the prelude differs.
 */

import type { Lens, CompiledFn, CompiledModule } from './compile';
import { Machine, OPCODE, type WeightTensor } from '@aamt/vortex-vm';
import { rowByOp, typeName, type YType } from './builtins';
import { runOnMachine, type HostValue } from './run';

/**
 * The lowering is driven by opcode, not by the compiler's own records, so the
 * same code path lowers freshly compiled functions and bytecode lifted from a
 * container (substrate.ts). Executable code is always generated here, from
 * these fixed templates.
 */
const ROWS = rowByOp();

/** Exact `f64` literal: shortest round-trip form, with `-0` preserved. */
export function f64Literal(v: number): string {
  if (!Number.isFinite(v)) throw new Error(`yare: non-finite immediate ${v}.`);
  return Object.is(v, -0) ? '-0' : String(v);
}

const regName = (r: number): string => `$r${r}`;

/**
 * A parameter name the generated JavaScript can use.
 *
 * A context field's name is `ctx.hour`, which is what the journal and the host call it — and which is
 * not a legal identifier. `ctx_hour` is, and it still says which field it is.
 */
const jsName = (name: string): string => name.replace(/[^A-Za-z0-9_$]/g, '_');

/**
 * The statements of one function body: one `const` per live instruction, then a
 * return. In `ts` mode a returned register is branded with its lens; one that
 * came straight from a parameter (possibly re-read with `as`, or swapped) is
 * cast through `$.TeraReg`, because TypeScript rightly refuses to cast one lens
 * brand directly to another.
 */
function body(fn: CompiledFn, indent: string, mode: 'js' | 'ts'): string[] {
  const names = new Map<number, string>();
  for (const p of fn.params) {
    if (p.type.t === 'duplex') {
      names.set(p.reg, `${jsName(p.name)}.forward`);
      names.set(p.mirrorReg!, `${jsName(p.name)}.mirror`);
    } else names.set(p.reg, jsName(p.name));
  }
  const fromParam = new Set(names.keys());
  const name = (r: number): string => names.get(r) ?? regName(r);
  const lines = fn.code.map(({ insn }) => {
    const builtin = ROWS.get(insn.op);
    if (!builtin) throw new Error(`yare: no lowering for opcode 0x${insn.op.toString(16)}.`);
    // A class-0x9 read-out: rs2 is a binding slot, not a register, so B is the bound tensor.
    const isWeight = builtin.params[0]?.k === 'weights';
    const [a, b] = [name(insn.rs1), isWeight ? `$w[${insn.rs2}]` : name(insn.rs2)];
    const rd = regName(insn.rd);
    // A select is two statements over one register, mirroring the VM's two-address SELECT.
    if (insn.op === OPCODE.MOVE) {
      names.set(insn.rd, rd);
      return `${indent}let ${rd} = ${a};`;
    }
    if (insn.op === OPCODE.SELECT) return `${indent}if (${a} !== 0) ${rd} = ${b};`;
    const line = `${indent}const ${rd} = ${builtin.ts(a, b, insn.imm === undefined ? '' : f64Literal(insn.imm))};`;
    names.set(insn.rd, rd);
    return line;
  });
  const brand = (r: number, lens: string): string =>
    mode === 'js' ? name(r) : `${name(r)}${fromParam.has(r) ? ' as $.TeraReg' : ''} as LensReg<'${lens}'>`;
  const t = fn.result.type;
  const value =
    t.t === 'duplex'
      ? `{ forward: ${brand(fn.result.reg, t.lead)}, mirror: ${brand(fn.result.mirrorReg!, t.mirror)} }`
      : t.t === 'tera'
        ? brand(fn.result.reg, t.lens)
        : name(fn.result.reg);
  lines.push(`${indent}return ${value};`);
  return lines;
}

const HELPERS_JS = `const $tr = $.REFERENCE_TRANSCENDENTALS;
const $t4 = (a) => [a[0] ?? 0, a[1] ?? 0, a[2] ?? 0, a[3] ?? 0];
const $st = (a) => { const p = a[0] ?? 0; return { polarity: p === -1 || p === 1 ? p : 0, activation: a[1] ?? 0, confidence: a[2] ?? 0 }; };
const $unp = (w) => { const z = $.unpackTrit({ packed: w }); return Float64Array.from([z.polarity, z.activation, z.confidence]); };
const $pageOf = (c) => $.pageIndex({ x: Math.floor(c[0]), y: Math.floor(c[1]), z: Math.floor(c[2]) });
const $wr = (t, row, col) => { try { return $.weightRow4(t, row, col); } catch (e) { throw Object.assign(new Error(String((e && e.message) || e)), { name: 'Trap' }); } };`;

/** TypeScript helpers by name; a module includes only the ones its code uses. Each matches a helper in vortex-vm's machine.ts. */
const HELPERS_TS: readonly (readonly [string, string])[] = [
  ['$tr', 'const $tr = $.REFERENCE_TRANSCENDENTALS;'],
  ['$t4', 'const $t4 = (a: ArrayLike<number>): $.Tera => [a[0] ?? 0, a[1] ?? 0, a[2] ?? 0, a[3] ?? 0];'],
  [
    '$st',
    `const $st = (a: ArrayLike<number>): $.SignedState => {
  const p = a[0] ?? 0;
  return { polarity: (p === -1 || p === 1 ? p : 0) as $.Polarity, activation: a[1] ?? 0, confidence: a[2] ?? 0 };
};`,
  ],
  [
    '$unp',
    `const $unp = (w: number): Float64Array => {
  const z = $.unpackTrit({ packed: w });
  return Float64Array.from([z.polarity, z.activation, z.confidence]);
};`,
  ],
  [
    '$wr',
    `const $wr = (t: $.WeightTensor, row: number, col: number): Float64Array => {
  try {
    return $.weightRow4(t, row, col);
  } catch (e) {
    throw Object.assign(new Error((e as Error).message), { name: 'Trap' });
  }
};`,
  ],
  [
    '$pageOf',
    'const $pageOf = (c: $.Tera): number => $.pageIndex({ x: Math.floor(c[0]), y: Math.floor(c[1]), z: Math.floor(c[2]) });',
  ],
];

/**
 * An in-memory function for `fn`, over the ALU namespace `alu` (pass
 * `import * as alu from '@aamt/vortex-vm'`). A function that reads weights takes
 * its bound tensors in slot order; without them it returns a function that throws. Arguments in parameter order;
 * registers as `TeraReg`, vectors as `ArrayLike<number>`, scalars as numbers.
 */
export function toFunction(
  fn: CompiledFn,
  alu: object,
  weights?: readonly WeightTensor[],
): (...args: unknown[]) => unknown {
  const need = fn.weights?.length ?? 0;
  if (need && (weights?.length ?? 0) < need)
    return () => {
      throw new Error(
        `yare: ${fn.name} reads ${need} weights binding(s) (${fn.weights!.map((w) => w.tensor).join(', ')}); bind them first (bindWeights).`,
      );
    };
  const src = `${HELPERS_JS}\nreturn function ${fn.name}(${fn.params.map((p) => jsName(p.name)).join(', ')}) {\n${body(fn, '  ', 'js').join('\n')}\n};`;
  // A generated straight-line body over a closed namespace: no user strings reach it unescaped,
  // since every identifier is a checked Yare name or a compiler-chosen `$` name.
  // Under strict Content-Security-Policy (e.g. packaged Electron apps without 'unsafe-eval'),
  // `new Function` throws `EvalError`; fall back transparently to the reference Vortex `Machine`
  // (`runOnMachine`), which executes the exact same compiled Yare bytecode with bit-identical output.
  try {
    return new Function('$', '$w', src)(alu, weights ?? []) as (...args: unknown[]) => unknown;
  } catch {
    const vm = new Machine({ weights });
    return (...args: unknown[]) => runOnMachine(fn, args as readonly HostValue[], vm);
  }
}

const capital = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);
const lensInterface = (l: Lens): string => `Tera${capital(l.name)}`;

function tsType(t: YType): string {
  switch (t.t) {
    case 'tera':
      return `LensReg<'${t.lens}'>`;
    case 'duplex':
      return `Duplex<'${t.lead}', '${t.mirror}'>`;
    case 'array':
      // An array is a local, never a parameter or a result (the checker refuses one there), so this
      // is only reachable if that rule changes.
      return `ReadonlyArray<${tsType(t.element)}>`;
    case 'record':
      // A record is a local too, for the same reason: several registers, and a signature slot is one.
      return `{ ${t.fields.map((f) => `${f.name}: ${tsType(f.type)}`).join('; ')} }`;
    case 'f32':
    case 'u32':
    case 'cell':
    case 'trit':
    case 'page':
    case 'phase':
    case 'rate':
    case 'tick':
    case 'action':
    case 'token':
      return 'number';
    case 'vec4':
    case 'fr4':
    case 'coord':
    case 'dist16':
      return 'ArrayLike<number>';
  }
}

function tsResultType(t: YType): string {
  return t.t === 'vec4' || t.t === 'fr4' || t.t === 'coord' || t.t === 'dist16' ? 'Float64Array' : tsType(t);
}

function fnDoc(fn: CompiledFn): string {
  const sig = `fn ${fn.name}(${fn.params.map((p) => `${p.name}: ${typeName(p.type)}`).join(', ')}) -> ${typeName(fn.result.type)}`;
  const extra = [
    fn.tera ? `@tera(${fn.tera.lens}: ${fn.tera.v.join(', ')})` : '',
    fn.yoke
      ? `weight ${fn.yoke.weight} under ${fn.yoke.under} = ${fn.yoke.frequency} (${(fn.yoke.weight / fn.yoke.frequency).toFixed(3)} ≤ 1)`
      : '',
    fn.weights?.length
      ? `reads ${fn.weights.map((w, i) => `$w[${i}] = ${w.name}: ${w.kind}[${w.rows}, ${w.cols}] "${w.tensor}"`).join(', ')}`
      : '',
    `${fn.code.length} instruction${fn.code.length === 1 ? '' : 's'}`,
  ].filter(Boolean);
  return `/** \`${sig}\` · ${extra.join(' · ')} */`;
}

export interface EmitOptions {
  /** Shown in the header so a reader knows what to edit. */
  readonly sourceName: string;
  /** Module specifier for the ALU. Defaults to `@aamt/vortex-vm`. */
  readonly vortexImport?: string;
}

/** A complete TypeScript module for `mod`. Deterministic: the same module emits the same text. */
export function emitTypeScript(mod: CompiledModule, options: EmitOptions): string {
  const fnBlocks = mod.functions.map((fn) => {
    const resultIsParam = fn.params.some((p) => p.reg === fn.result.reg || p.mirrorReg === fn.result.reg);
    const lines = body(fn, '  ', 'ts');
    const ret = resultIsParam ? tsType(fn.result.type) : tsResultType(fn.result.type);
    return [
      '',
      fnDoc(fn),
      `export function ${fn.name}(${[
        ...(fn.weights?.length ? ['$w: readonly $.WeightTensor[]'] : []),
        ...fn.params.map((p) => `${jsName(p.name)}: ${tsType(p.type)}`),
      ].join(', ')}): ${ret} {`,
      ...lines,
      `}`,
    ];
  });
  // Lens `reg` constructors use $tr, so any module with a lens needs it.
  const code = fnBlocks.flat().join('\n') + (mod.lenses.length ? '\n$tr' : '');
  const helpers = HELPERS_TS.filter(([name]) => new RegExp(`\\${name}(?![A-Za-z0-9_])`).test(code));

  const out: string[] = [];
  out.push(
    `// GENERATED by yarec from ${options.sourceName} — do not edit. Edit the .yare source and regenerate.`,
    `// Yare module ${mod.name}. Every function is straight-line code over the Vortex ALU, proved`,
    `// bit-identical to its bytecode on the reference Machine (packages/yare/test/parity.test.ts).`,
    '',
    `import * as $ from '${options.vortexImport ?? '@aamt/vortex-vm'}';`,
    ...(helpers.length
      ? [
          '',
          '// Operand conversions, each matching its counterpart in vortex-vm machine.ts.',
          ...helpers.map(([, src]) => src),
        ]
      : []),
    '',
    'declare const lensBrand: unique symbol;',
    '/** A TERA register read through lens `L`. The brand makes passing one lens where another is expected a type error. */',
    'export type LensReg<L extends string> = $.TeraReg & { readonly [lensBrand]: L };',
    '/** Two strands of one experience (WP-37), possibly read through different lenses. Neither is authoritative. */',
    'export interface Duplex<F extends string, M extends string> {',
    '  readonly forward: LensReg<F>;',
    '  readonly mirror: LensReg<M>;',
    '}',
    '',
    `/** The lenses of ${mod.name}: two readings of one register. The axis index is the interface; the names are how each side reads it. */`,
    `export const LENSES = {`,
    ...mod.lenses.map((l) => `  ${l.name}: [${l.axes.map((a) => `'${a}'`).join(', ')}],`),
    `} as const;`,
  );
  for (const l of mod.lenses) {
    const I = lensInterface(l);
    out.push(
      '',
      `/** TERA in the ${l.name} lens, as probability coordinates in [0,1]. */`,
      `export interface ${I} {`,
      ...l.axes.map((a) => `  readonly ${a}: number;`),
      `}`,
      '',
      `export const ${l.name} = {`,
      `  axes: LENSES.${l.name},`,
      `  /** Probability coordinates in axis order. */`,
      `  toV: (t: ${I}): $.Tera => [${l.axes.map((a) => `t.${a}`).join(', ')}],`,
      `  /** Name the axes of probability coordinates through this lens. */`,
      `  fromV: (v: ArrayLike<number>): ${I} => ({ ${l.axes.map((a, i) => `${a}: v[${i}] ?? 0`).join(', ')} }),`,
      `  /** A register read through this lens. */`,
      `  reg: (t: ${I}): LensReg<'${l.name}'> => $.makeReg([${l.axes.map((a) => `t.${a}`).join(', ')}], $tr) as LensReg<'${l.name}'>,`,
      `} as const;`,
    );
  }
  for (const block of fnBlocks) out.push(...block);
  return `${out.join('\n')}\n`;
}
