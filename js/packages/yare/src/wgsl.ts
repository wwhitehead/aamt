// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The WGSL lowering: one compute kernel per Yare function, evaluating it over a
 * batch of inputs, one row per invocation (Yare design §8, phase 5).
 *
 * ## What it can and cannot promise
 *
 * The target GPU has no `f64` (`shader-f64` is absent on Apple Silicon; measured
 * in vortex-vm `wgsl.ts`), so float results cannot be bit-identical to the f64
 * reference Machine. They are held to a measured error bound instead, as the VM
 * already does for `FR_DIST`. **Integer results are a different matter:** phases,
 * Meji cells, chirality and packed verdict polarities are `u32` arithmetic and
 * comparisons, and the phase ops in particular must be bit-identical — that was
 * phase 3's claim for integer phase, and the GPU gate checks it on the device.
 *
 * Accumulations run in axis order 0,1,2,3, written out literally, because IEEE-754
 * addition is not associative and the reference sums in that order (the VM's own
 * WGSL convention). Transcendentals are the GPU's (`asin`, `sin`, `log2`), except
 * `osc`, which reads the VM's own sine table from a bound buffer.
 *
 * ## Coverage
 *
 * {@link WGSL_COVERED} lists the builtins that lower. Anything else is refused by
 * name — never approximated. The κ projection, the trit algebra beyond verdicts,
 * the fabric and the 16-cell Meji distribution are not lowered yet.
 */

import { OPCODE } from '@aamt/vortex-vm';
import type { YType } from './builtins';
import type { CompiledFn } from './compile';
import { WGSL_GRAPHICS_PRELUDE } from './graphics-types';

export class YareWgslError extends Error {
  constructor(message: string) {
    super(`yare wgsl: ${message}`);
    this.name = 'YareWgslError';
  }
}

/** Builtins (and compiler-internal rows) the WGSL lowering supports. */
export const WGSL_COVERED: ReadonlySet<string> = new Set([
  'fr',
  'geodesic',
  'axis_fr',
  'make',
  'ri',
  'coherence',
  'entropy',
  'vetoed',
  'meji',
  'chirality',
  'v',
  'store_kappa',
  'mirror',
  'diverge',
  'verdict',
  'advance',
  'phase_at',
  'osc',
  'sector',
  'lt',
  'lt_u',
  'lane',
  'min',
  'max',
  'floor',
  'sqrt',
  'exp',
  'rand',
  '$const_f',
  '$const_u',
  '$add',
  '$sub',
  '$mul',
  '$div',
  '$move',
  '$select',
]);

/** How one parameter or the result is laid out in its storage buffer. */
export interface WgslSlot {
  readonly type: YType;
  /** `f32` or `u32` elements. */
  readonly element: 'f32' | 'u32';
  /** Elements per row. */
  readonly stride: number;
}

export interface WgslKernel {
  readonly name: string;
  readonly entry: 'main';
  readonly code: string;
  /** One binding per parameter, in order, then the output, then (if `needsSinTable`) the table. */
  readonly params: readonly WgslSlot[];
  readonly result: WgslSlot;
  readonly needsSinTable: boolean;
  readonly workgroupSize: number;
}

const WORKGROUP = 64;
/** WebGPU's default `maxStorageBuffersPerShaderStage`. */
const MAX_BINDINGS = 8;
const F32_MAX = 3.4028234663852886e38;

function slot(t: YType): WgslSlot {
  switch (t.t) {
    case 'array':
    case 'record':
      // A block of registers, not a slot: neither ever becomes a WGSL binding.
      throw new Error(`a ${t.t} is a block of registers, not a WGSL slot.`);
    case 'tera':
      return { type: t, element: 'f32', stride: 9 };
    case 'duplex':
      return { type: t, element: 'f32', stride: 18 };
    case 'f32':
      return { type: t, element: 'f32', stride: 1 };
    case 'vec4':
    case 'fr4':
    case 'coord':
      return { type: t, element: 'f32', stride: 4 };
    case 'u32':
    case 'cell':
    case 'trit':
    case 'page':
    case 'phase':
    case 'rate':
    case 'tick':
    case 'action':
      return { type: t, element: 'u32', stride: 1 };
    case 'dist16':
      throw new YareWgslError('dist16 values are not lowered to WGSL.');
    case 'token':
      // Its one consumer, wrow (class 0x9), is not lowered either (ADR-021).
      throw new YareWgslError(
        'token values are not lowered to WGSL: the weight gather runs on the host paths only.',
      );
  }
}

/** A finite double as a WGSL f32 literal; refuses values outside f32 range rather than overflowing. */
function f32Literal(v: number): string {
  if (!Number.isFinite(v) || Math.abs(v) > F32_MAX)
    throw new YareWgslError(`constant ${v} is outside the f32 range.`);
  const s = Object.is(v, -0) ? '-0.0' : String(v);
  return /[.eE]/.test(s) ? s : `${s}.0`;
}

const PRELUDE = `struct Tera { theta: vec4<f32>, v: vec4<f32>, kappa: f32, }

const PI: f32 = 3.14159265358979323846;
const TWO_PI: f32 = 6.28318530717958647692;

fn to_theta(v: f32) -> f32 { return 2.0 * asin(sqrt(clamp(v, 0.0, 1.0))); }
fn from_theta(t: f32) -> f32 { let s = sin(t * 0.5); return s * s; }

fn make_reg(w: vec4<f32>) -> Tera {
  let th = vec4<f32>(to_theta(w.x), to_theta(w.y), to_theta(w.z), to_theta(w.w));
  return Tera(th, w, w.x * w.y * w.z * w.w);
}
fn reg_from_theta(theta: vec4<f32>) -> Tera {
  let th = clamp(theta, vec4<f32>(0.0), vec4<f32>(PI));
  let v = vec4<f32>(from_theta(th.x), from_theta(th.y), from_theta(th.z), from_theta(th.w));
  return Tera(th, v, v.x * v.y * v.z * v.w);
}
fn fr_dist(a: Tera, b: Tera) -> f32 {
  let d = a.theta - b.theta;
  var acc: f32 = 0.0;
  acc = acc + d.x * d.x;
  acc = acc + d.y * d.y;
  acc = acc + d.z * d.z;
  acc = acc + d.w * d.w;
  return sqrt(acc);
}
fn geodesic(a: Tera, b: Tera, t: f32) -> Tera {
  let u = clamp(t, 0.0, 1.0);
  return reg_from_theta(a.theta + (b.theta - a.theta) * u);
}
fn ri(a: Tera) -> f32 {
  let x = clamp(a.v, vec4<f32>(0.0), vec4<f32>(1.0));
  var r: f32 = 1.0;
  r = r * max(x.x, 1.0 - x.x);
  r = r * max(x.y, 1.0 - x.y);
  r = r * max(x.z, 1.0 - x.z);
  r = r * max(x.w, 1.0 - x.w);
  return r;
}
fn axis_entropy(x: f32) -> f32 {
  let v = clamp(x, 0.0, 1.0);
  if (v <= 0.0 || v >= 1.0) { return 0.0; }
  return -v * log2(v) - (1.0 - v) * log2(1.0 - v);
}
fn entropy(a: Tera) -> f32 {
  var h: f32 = 0.0;
  h = h + axis_entropy(a.v.x);
  h = h + axis_entropy(a.v.y);
  h = h + axis_entropy(a.v.z);
  h = h + axis_entropy(a.v.w);
  return h;
}
fn meji(a: Tera) -> u32 {
  return select(0u, 8u, a.v.x >= 0.5) | select(0u, 4u, a.v.y >= 0.5) | select(0u, 2u, a.v.z >= 0.5) | select(0u, 1u, a.v.w >= 0.5);
}
fn sgn_pair(d: f32) -> i32 { return select(select(-1, 1, d > 0.0), 0, d == 0.0); }
fn chirality(a: Tera) -> u32 {
  let v = a.v;
  let s = sgn_pair(v.x - v.y) * sgn_pair(v.x - v.z) * sgn_pair(v.x - v.w) * sgn_pair(v.y - v.z) * sgn_pair(v.y - v.w) * sgn_pair(v.z - v.w);
  return u32(s + 1);
}
fn vetoed(a: Tera, floor: f32) -> u32 {
  return select(0u, 1u, a.v.x < floor || a.v.y < floor || a.v.z < floor || a.v.w < floor);
}
fn q15(x: f32) -> u32 { return u32(floor(clamp(x, 0.0, 1.0) * 32767.0 + 0.5)) & 0x7fffu; }
fn verdict(d: f32, theta: f32) -> u32 {
  if (!(d >= 0.0 && d <= 1.0)) { return 1u << 30u; }
  if (d <= theta) { return (2u << 30u) | (q15(1.0) << 15u) | q15((theta - d) / theta); }
  return (q15(1.0) << 15u) | q15((d - theta) / (1.0 - theta));
}
fn mulhi(a: u32, b: u32) -> u32 {
  let al = a & 0xffffu; let ah = a >> 16u; let bl = b & 0xffffu; let bh = b >> 16u;
  let ll = al * bl; let hl = ah * bl; let lh = al * bh; let hh = ah * bh;
  let cross = (ll >> 16u) + (hl & 0xffffu) + (lh & 0xffffu);
  return hh + (hl >> 16u) + (lh >> 16u) + (cross >> 16u);
}
`;

const OSC_FN = `fn osc(p: u32) -> f32 {
  let i = p >> 19u;
  let frac = f32(p & 0x7ffffu) / 524288.0;
  let a = sin_table[i];
  let b = sin_table[i + 1u];
  return a + (b - a) * frac;
}
`;

const DRAND_FN = `fn drand(seed: u32, tick: u32) -> f32 {
  var h: u32 = seed ^ (tick * 0x9e3779b1u);
  h = (h ^ (h >> 16u)) * 0x85ebca6bu;
  h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
  h = h ^ (h >> 16u);
  return f32(h >> 8u) * (1.0 / 16777216.0);
}
`;

function load(name: string, s: WgslSlot, base: string): string[] {
  const at = (k: number): string => `${name}[${base} + ${k}u]`;
  const tera = (o: number): string =>
    `Tera(vec4<f32>(${at(o)}, ${at(o + 1)}, ${at(o + 2)}, ${at(o + 3)}), vec4<f32>(${at(o + 4)}, ${at(o + 5)}, ${at(o + 6)}, ${at(o + 7)}), ${at(o + 8)})`;
  if (s.type.t === 'tera') return [tera(0)];
  if (s.type.t === 'duplex') return [tera(0), tera(9)];
  if (s.stride === 4) return [`vec4<f32>(${at(0)}, ${at(1)}, ${at(2)}, ${at(3)})`];
  return [at(0)];
}

function store(s: WgslSlot, base: string, values: readonly string[]): string[] {
  const out = (k: number, v: string): string => `  out[${base} + ${k}u] = ${v};`;
  const tera = (o: number, r: string): string[] => [
    out(o, `${r}.theta.x`),
    out(o + 1, `${r}.theta.y`),
    out(o + 2, `${r}.theta.z`),
    out(o + 3, `${r}.theta.w`),
    out(o + 4, `${r}.v.x`),
    out(o + 5, `${r}.v.y`),
    out(o + 6, `${r}.v.z`),
    out(o + 7, `${r}.v.w`),
    out(o + 8, `${r}.kappa`),
  ];
  if (s.type.t === 'tera') return tera(0, values[0]!);
  if (s.type.t === 'duplex') return [...tera(0, values[0]!), ...tera(9, values[1]!)];
  if (s.stride === 4)
    return [
      out(0, `${values[0]}.x`),
      out(1, `${values[0]}.y`),
      out(2, `${values[0]}.z`),
      out(3, `${values[0]}.w`),
    ];
  return [out(0, values[0]!)];
}

/** Lower one compiled function to a batched WGSL compute kernel. Throws {@link YareWgslError} on anything not covered. */
export function lowerToWgsl(fn: CompiledFn): WgslKernel {
  const uncovered = [...new Set(fn.code.map((c) => c.builtin.name).filter((n) => !WGSL_COVERED.has(n)))];
  if (uncovered.length)
    throw new YareWgslError(`fn ${fn.name} uses ${uncovered.join(', ')}, not lowered to WGSL.`);
  if (fn.params.length + 2 > MAX_BINDINGS)
    throw new YareWgslError(`fn ${fn.name} needs more than ${MAX_BINDINGS} storage bindings.`);

  const params = fn.params.map((p) => slot(p.type));
  const result = slot(fn.result.type);
  const needsSinTable = fn.code.some((c) => c.builtin.name === 'osc');
  const needsDrand = fn.code.some((c) => c.builtin.name === 'rand');
  const names = new Map<number, string>();
  const body: string[] = [];

  fn.params.forEach((p, k) => {
    const loads = load(`p${k}`, params[k]!, `i * ${params[k]!.stride}u`);
    body.push(`  let a${k}_0 = ${loads[0]};`);
    names.set(p.reg, `a${k}_0`);
    if (p.type.t === 'duplex') {
      body.push(`  let a${k}_1 = ${loads[1]};`);
      names.set(p.mirrorReg!, `a${k}_1`);
    }
  });
  const reg = (r: number): string => {
    const n = names.get(r);
    if (!n) throw new YareWgslError(`r${r} is read before it is written.`);
    return n;
  };

  for (const { insn: i, builtin: b } of fn.code) {
    const A = (): string => reg(i.rs1);
    const B = (): string => reg(i.rs2);
    const I = (): string => f32Literal(i.imm!);
    const rd = `r${i.rd}`;
    let expr: string;
    switch (b.name) {
      case 'fr':
        expr = `fr_dist(${A()}, ${B()})`;
        break;
      case 'geodesic':
        expr = `geodesic(${A()}, ${B()}, ${I()})`;
        break;
      case 'axis_fr':
        expr = `abs(${A()}.theta - ${B()}.theta)`;
        break;
      case 'make':
        expr = `make_reg(${A()})`;
        break;
      case 'ri':
        expr = `ri(${A()})`;
        break;
      case 'coherence':
        expr = `(ri(${A()}) - 0.0625) / 0.9375`;
        break;
      case 'entropy':
        expr = `entropy(${A()})`;
        break;
      case 'vetoed':
        expr = `vetoed(${A()}, ${I()})`;
        break;
      case 'meji':
        expr = `meji(${A()})`;
        break;
      case 'chirality':
        expr = `chirality(${A()})`;
        break;
      case 'v':
        expr = `vec4<f32>(from_theta(${A()}.theta.x), from_theta(${A()}.theta.y), from_theta(${A()}.theta.z), from_theta(${A()}.theta.w))`;
        break;
      case 'store_kappa':
        expr = `Tera(${A()}.theta, ${A()}.v, ${I()})`;
        break;
      case 'mirror':
        expr = `make_reg(vec4<f32>(1.0 - ${A()}.v.x, ${A()}.v.y, ${A()}.v.z, ${A()}.v.w))`;
        break;
      case 'diverge':
        expr = `min(1.0, fr_dist(${A()}, ${B()}) / TWO_PI)`;
        break;
      case 'verdict':
        expr = `verdict(${A()}, ${I()})`;
        break;
      case 'advance':
        expr = `${A()} + ${B()}`;
        break;
      case 'phase_at':
        expr = `${A()} * ${B()}`;
        break;
      case 'osc':
        expr = `osc(${A()})`;
        break;
      case 'sector':
        expr = `mulhi(${A()}, ${i.imm!}u)`;
        break;
      case 'lt':
        expr = `select(0u, 1u, ${A()} < ${B()})`;
        break;
      case 'lt_u':
        expr = `select(0u, 1u, ${A()} < ${B()})`;
        break;
      case 'lane': {
        const laneAxis = ['x', 'y', 'z', 'w'][Math.max(0, Math.min(3, (i.imm ?? 0) | 0))]!;
        expr = `${A()}.${laneAxis}`;
        break;
      }
      case 'min':
        expr = `min(${A()}, ${B()})`;
        break;
      case 'max':
        expr = `max(${A()}, ${B()})`;
        break;
      case 'floor':
        expr = `floor(${A()})`;
        break;
      case 'sqrt':
        expr = `sqrt(${A()})`;
        break;
      case 'exp':
        expr = `exp(${A()})`;
        break;
      case 'rand':
        expr = `drand(${A()}, ${B()})`;
        break;
      case '$const_f':
        expr = I();
        break;
      case '$const_u':
        expr = `${i.imm! >>> 0}u`;
        break;
      case '$add':
        expr = `${A()} + ${B()}`;
        break;
      case '$sub':
        expr = `${A()} - ${B()}`;
        break;
      case '$mul':
        expr = `${A()} * ${B()}`;
        break;
      case '$div':
        expr = `${A()} / ${B()}`;
        break;
      case '$move':
        body.push(`  var ${rd} = ${A()};`);
        names.set(i.rd, rd);
        continue;
      case '$select':
        body.push(`  if (${A()} != 0u) { ${rd} = ${B()}; }`);
        continue;
      default:
        throw new YareWgslError(`no WGSL form for ${b.name}.`);
    }
    // The constant-typed rows need an explicit type so WGSL does not infer an abstract one.
    const typed = b.name === '$const_f' ? `: f32` : b.name === '$const_u' ? `: u32` : '';
    body.push(`  let ${rd}${typed} = ${expr};`);
    names.set(i.rd, rd);
  }

  const outValues =
    fn.result.type.t === 'duplex' ? [reg(fn.result.reg), reg(fn.result.mirrorReg!)] : [reg(fn.result.reg)];
  const bindings = params.map(
    (s, k) => `@group(0) @binding(${k}) var<storage, read> p${k}: array<${s.element}>;`,
  );
  bindings.push(
    `@group(0) @binding(${params.length}) var<storage, read_write> out: array<${result.element}>;`,
  );
  if (needsSinTable)
    bindings.push(`@group(0) @binding(${params.length + 1}) var<storage, read> sin_table: array<f32>;`);

  const code = `// GENERATED by yare from fn ${fn.name}: one row per invocation. f32 on this GPU; see src/wgsl.ts.
${PRELUDE}
${bindings.join('\n')}
${needsSinTable ? OSC_FN : ''}${needsDrand ? DRAND_FN : ''}
@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  // Bound against the OUTPUT (vortex-vm wgsl-kernels.ts explains why).
  if (i >= arrayLength(&out) / ${result.stride}u) { return; }
${body.join('\n')}
${store(result, `i * ${result.stride}u`, outValues).join('\n')}
}
`;
  return { name: fn.name, entry: 'main', code, params, result, needsSinTable, workgroupSize: WORKGROUP };
}

/* ───────────────────── Surface / Compute / Vertex Entry Module Wrapper (§6) ───────────────────── */

export type WgslEntryKind = 'compute' | 'fragment' | 'vertex';

export interface WgslBindingDescriptor {
  readonly group: number;
  readonly binding: number;
  readonly name: string;
  readonly storageClass: 'storage' | 'uniform';
  readonly access?: 'read' | 'read_write';
  readonly wgslType: string;
}

export interface WgslEntryModuleOptions {
  readonly entryPoint?: string;
  readonly workgroupSize?: number | readonly [number, number?, number?];
  readonly includeGraphicsPrelude?: boolean;
  /** Target attribute written by a scalar compute/vertex wrangle (`'P.y'`, `'P.x'`, `'P.z'`, `'N'`, `'pscale'`, `'Cd'`, `'density'`). */
  readonly targetAttribute?: 'P.x' | 'P.y' | 'P.z' | 'P.n' | 'pscale' | 'Cd.r' | 'Cd.g' | 'Cd.b' | 'Cd.a' | 'density';
  /** How a scalar `f32` return value maps to `@fragment` RGBA output. Defaults to `'surface_lit'`. */
  readonly fragmentMode?: 'surface_lit' | 'alpha' | 'grayscale';
}

export interface WgslEntryModule {
  readonly name: string;
  readonly kind: WgslEntryKind;
  readonly entryPoint: string;
  readonly fnName: string;
  readonly code: string;
  readonly bindings: readonly WgslBindingDescriptor[];
  readonly attributesBound: readonly ('@P' | '@N' | '@uv' | '@Cd' | '@pscale' | '@id')[];
  readonly workgroupSize?: readonly [number, number, number];
}

function wgslParamType(t: YType): string {
  switch (t.t) {
    case 'f32':
      return 'f32';
    case 'vec4':
    case 'fr4':
    case 'coord':
      return 'vec4<f32>';
    case 'tera':
      return 'Tera';
    case 'u32':
    case 'cell':
    case 'trit':
    case 'page':
    case 'phase':
    case 'rate':
    case 'tick':
    case 'action':
      return 'u32';
    default:
      throw new YareWgslError(`fn parameter/result type ${t.t} cannot be wrapped in WGSL entry signature.`);
  }
}

function lowerFnAsCallableWgsl(fn: CompiledFn): {
  readonly fnName: string;
  readonly fnCode: string;
  readonly needsSinTable: boolean;
  readonly needsDrand: boolean;
} {
  const uncovered = [...new Set(fn.code.map((c) => c.builtin.name).filter((n) => !WGSL_COVERED.has(n)))];
  if (uncovered.length) {
    throw new YareWgslError(`fn ${fn.name} uses ${uncovered.join(', ')}, not lowered to WGSL.`);
  }
  if (fn.result.type.t === 'duplex' || fn.params.some((p) => p.type.t === 'duplex')) {
    throw new YareWgslError(`fn ${fn.name} uses duplex registers; use lowerToWgsl batched storage path.`);
  }

  const needsSinTable = fn.code.some((c) => c.builtin.name === 'osc');
  const needsDrand = fn.code.some((c) => c.builtin.name === 'rand');
  const names = new Map<number, string>();
  const sigParams: string[] = [];

  fn.params.forEach((p, k) => {
    const pName = `arg_${k}`;
    sigParams.push(`${pName}: ${wgslParamType(p.type)}`);
    names.set(p.reg, pName);
  });

  const reg = (r: number): string => {
    const n = names.get(r);
    if (!n) throw new YareWgslError(`r${r} is read before it is written.`);
    return n;
  };

  const body: string[] = [];
  for (const { insn: i, builtin: b } of fn.code) {
    const A = (): string => reg(i.rs1);
    const B = (): string => reg(i.rs2);
    const I = (): string => f32Literal(i.imm!);
    const rd = `r${i.rd}`;
    let expr: string;
    switch (b.name) {
      case 'fr':
        expr = `fr_dist(${A()}, ${B()})`;
        break;
      case 'geodesic':
        expr = `geodesic(${A()}, ${B()}, ${I()})`;
        break;
      case 'axis_fr':
        expr = `abs(${A()}.theta - ${B()}.theta)`;
        break;
      case 'make':
        expr = `make_reg(${A()})`;
        break;
      case 'ri':
        expr = `ri(${A()})`;
        break;
      case 'coherence':
        expr = `(ri(${A()}) - 0.0625) / 0.9375`;
        break;
      case 'entropy':
        expr = `entropy(${A()})`;
        break;
      case 'vetoed':
        expr = `vetoed(${A()}, ${I()})`;
        break;
      case 'meji':
        expr = `meji(${A()})`;
        break;
      case 'chirality':
        expr = `chirality(${A()})`;
        break;
      case 'v':
        expr = `vec4<f32>(from_theta(${A()}.theta.x), from_theta(${A()}.theta.y), from_theta(${A()}.theta.z), from_theta(${A()}.theta.w))`;
        break;
      case 'store_kappa':
        expr = `Tera(${A()}.theta, ${A()}.v, ${I()})`;
        break;
      case 'mirror':
        expr = `make_reg(vec4<f32>(1.0 - ${A()}.v.x, ${A()}.v.y, ${A()}.v.z, ${A()}.v.w))`;
        break;
      case 'diverge':
        expr = `min(1.0, fr_dist(${A()}, ${B()}) / TWO_PI)`;
        break;
      case 'verdict':
        expr = `verdict(${A()}, ${I()})`;
        break;
      case 'advance':
        expr = `${A()} + ${B()}`;
        break;
      case 'phase_at':
        expr = `${A()} * ${B()}`;
        break;
      case 'osc':
        expr = `osc(${A()})`;
        break;
      case 'sector':
        expr = `mulhi(${A()}, ${i.imm!}u)`;
        break;
      case 'lt':
      case 'lt_u':
        expr = `select(0u, 1u, ${A()} < ${B()})`;
        break;
      case 'lane': {
        const laneAxis = ['x', 'y', 'z', 'w'][Math.max(0, Math.min(3, (i.imm ?? 0) | 0))]!;
        expr = `${A()}.${laneAxis}`;
        break;
      }
      case 'min':
        expr = `min(${A()}, ${B()})`;
        break;
      case 'max':
        expr = `max(${A()}, ${B()})`;
        break;
      case 'floor':
        expr = `floor(${A()})`;
        break;
      case 'sqrt':
        expr = `sqrt(${A()})`;
        break;
      case 'exp':
        expr = `exp(${A()})`;
        break;
      case 'rand':
        expr = `drand(${A()}, ${B()})`;
        break;
      case '$const_f':
        expr = I();
        break;
      case '$const_u':
        expr = `${i.imm! >>> 0}u`;
        break;
      case '$add':
        expr = `${A()} + ${B()}`;
        break;
      case '$sub':
        expr = `${A()} - ${B()}`;
        break;
      case '$mul':
        expr = `${A()} * ${B()}`;
        break;
      case '$div':
        expr = `${A()} / ${B()}`;
        break;
      case '$move':
        body.push(`  var ${rd} = ${A()};`);
        names.set(i.rd, rd);
        continue;
      case '$select':
        body.push(`  if (${A()} != 0u) { ${rd} = ${B()}; }`);
        continue;
      default:
        throw new YareWgslError(`no WGSL form for ${b.name}.`);
    }
    const typed = b.name === '$const_f' ? `: f32` : b.name === '$const_u' ? `: u32` : '';
    body.push(`  let ${rd}${typed} = ${expr};`);
    names.set(i.rd, rd);
  }

  const fnName = `yare_${fn.name.replace(/[^A-Za-z0-9_]/g, '_')}`;
  const retType = wgslParamType(fn.result.type);
  const fnCode = `fn ${fnName}(${sigParams.join(', ')}) -> ${retType} {\n${body.join('\n')}\n  return ${reg(fn.result.reg)};\n}`;
  return { fnName, fnCode, needsSinTable, needsDrand };
}

function resolveAttributeArgExpr(
  paramName: string,
  paramType: YType,
  extraIndexRef: { idx: number },
  uniformAccess: (idx: number, t: YType) => string,
): string {
  const key = paramName.toLowerCase();
  if (paramType.t === 'f32') {
    if (key === 'x' || key === 'px' || key === 'p_x') return 'attr_P_val.x';
    if (key === 'y' || key === 'py' || key === 'p_y') return 'attr_P_val.y';
    if (key === 'z' || key === 'pz' || key === 'p_z') return 'attr_P_val.z';
    if (key === 'nx' || key === 'n_x') return 'attr_N_val.x';
    if (key === 'ny' || key === 'n_y') return 'attr_N_val.y';
    if (key === 'nz' || key === 'n_z') return 'attr_N_val.z';
    if (key === 'u' || key === 'uv_u' || key === 'uv_x') return 'attr_uv_val.x';
    if (key === 'v' || key === 'uv_v' || key === 'uv_y') return 'attr_uv_val.y';
    if (key === 'cd_r' || key === 'cdr' || key === 'r') return 'attr_Cd_val.x';
    if (key === 'cd_g' || key === 'cdg' || key === 'g') return 'attr_Cd_val.y';
    if (key === 'cd_b' || key === 'cdb' || key === 'b') return 'attr_Cd_val.z';
    if (key === 'cd_a' || key === 'cda' || key === 'a') return 'attr_Cd_val.w';
    if (key === 'pscale') return 'attr_pscale_val';
  }
  if (paramType.t === 'u32' && (key === 'id' || key === 'ptnum' || key === 'idx')) {
    return 'elem_id';
  }
  if (paramType.t === 'vec4' && (key === 'cd' || key === 'color')) {
    return 'attr_Cd_val';
  }
  if (paramType.t === 'tera') {
    return 'make_reg(clamp(attr_Cd_val, vec4<f32>(0.0), vec4<f32>(1.0)))';
  }
  const slot = extraIndexRef.idx++;
  return uniformAccess(slot, paramType);
}

/**
 * Wrap a lowered Yare function `fn` in a complete, valid WGSL entry shader module:
 * - `'compute'`: `@compute @workgroup_size(...)` storage-buffer geometry/volume wrangle shader
 * - `'fragment'`: `@fragment` PBR/unlit material surface shader binding `@P`, `@N`, `@uv`, `@Cd`
 * - `'vertex'`: `@vertex` surface displacement shader binding `@P`, `@N`, `@uv`, `@Cd`
 */
export function emitWgslEntryModule(
  fn: CompiledFn,
  kind: WgslEntryKind,
  options: WgslEntryModuleOptions = {},
): WgslEntryModule {
  const callable = lowerFnAsCallableWgsl(fn);
  const includeGraphics = options.includeGraphicsPrelude ?? true;
  const entryPoint =
    options.entryPoint ??
    (kind === 'compute' ? 'main_cs' : kind === 'fragment' ? 'main_fs' : 'main_vs');

  const extraRef = { idx: 0 };
  const callArgs = fn.params.map((p) =>
    resolveAttributeArgExpr(p.name, p.type, extraRef, (slot, t) =>
      t.t === 'u32' ? `u32(u_params.p[${slot}u])` : `u_params.p[${slot}u]`,
    ),
  );
  const needsUniformParams = extraRef.idx > 0;
  const uniformStructCount = Math.max(4, Math.ceil(extraRef.idx / 4) * 4);

  const preludeParts = [
    `// GENERATED by yare emitWgslEntryModule (${kind}) from fn ${fn.name}`,
    PRELUDE,
    includeGraphics ? WGSL_GRAPHICS_PRELUDE : '',
    callable.needsDrand ? DRAND_FN : '',
  ].filter(Boolean);

  if (kind === 'compute') {
    const wgRaw = options.workgroupSize ?? 64;
    const wg: readonly [number, number, number] =
      typeof wgRaw === 'number'
        ? [Math.max(1, wgRaw | 0), 1, 1]
        : [Math.max(1, (wgRaw[0] ?? 64) | 0), Math.max(1, (wgRaw[1] ?? 1) | 0), Math.max(1, (wgRaw[2] ?? 1) | 0)];

    const bindings: WgslBindingDescriptor[] = [
      { group: 0, binding: 0, name: 'attr_P', storageClass: 'storage', access: 'read_write', wgslType: 'array<f32>' },
      { group: 0, binding: 1, name: 'attr_N', storageClass: 'storage', access: 'read', wgslType: 'array<f32>' },
      { group: 0, binding: 2, name: 'attr_uv', storageClass: 'storage', access: 'read', wgslType: 'array<f32>' },
      { group: 0, binding: 3, name: 'attr_Cd', storageClass: 'storage', access: 'read_write', wgslType: 'array<f32>' },
      { group: 0, binding: 4, name: 'attr_pscale', storageClass: 'storage', access: 'read_write', wgslType: 'array<f32>' },
    ];
    let nextBinding = 5;
    if (needsUniformParams) {
      bindings.push({
        group: 0,
        binding: nextBinding++,
        name: 'u_params',
        storageClass: 'uniform',
        wgslType: 'WrangleUniforms',
      });
    }
    if (callable.needsSinTable) {
      bindings.push({
        group: 0,
        binding: nextBinding++,
        name: 'sin_table',
        storageClass: 'storage',
        access: 'read',
        wgslType: 'array<f32>',
      });
    }

    const target = options.targetAttribute ?? (fn.name.includes('pscale') ? 'pscale' : 'P.y');
    let writeBackStmt: string;
    if (fn.result.type.t === 'vec4') {
      writeBackStmt = [
        `  attr_Cd[i4 + 0u] = result_val.x;`,
        `  attr_Cd[i4 + 1u] = result_val.y;`,
        `  attr_Cd[i4 + 2u] = result_val.z;`,
        `  attr_Cd[i4 + 3u] = result_val.w;`,
      ].join('\n');
    } else if (fn.result.type.t === 'tera') {
      writeBackStmt = [
        `  attr_Cd[i4 + 0u] = result_val.v.x;`,
        `  attr_Cd[i4 + 1u] = result_val.v.y;`,
        `  attr_Cd[i4 + 2u] = result_val.v.z;`,
        `  attr_Cd[i4 + 3u] = result_val.v.w;`,
      ].join('\n');
    } else if (target === 'pscale') {
      writeBackStmt = `  attr_pscale[idx] = f32(result_val);`;
    } else if (target === 'P.x') {
      writeBackStmt = `  attr_P[i3 + 0u] = attr_P_val.x + f32(result_val);`;
    } else if (target === 'P.z') {
      writeBackStmt = `  attr_P[i3 + 2u] = attr_P_val.z + f32(result_val);`;
    } else if (target === 'P.n') {
      writeBackStmt = [
        `  let disp = f32(result_val);`,
        `  attr_P[i3 + 0u] = attr_P_val.x + attr_N_val.x * disp;`,
        `  attr_P[i3 + 1u] = attr_P_val.y + attr_N_val.y * disp;`,
        `  attr_P[i3 + 2u] = attr_P_val.z + attr_N_val.z * disp;`,
      ].join('\n');
    } else if (target === 'Cd.r') {
      writeBackStmt = `  attr_Cd[i4 + 0u] = f32(result_val);`;
    } else if (target === 'Cd.g') {
      writeBackStmt = `  attr_Cd[i4 + 1u] = f32(result_val);`;
    } else if (target === 'Cd.b') {
      writeBackStmt = `  attr_Cd[i4 + 2u] = f32(result_val);`;
    } else if (target === 'Cd.a') {
      writeBackStmt = `  attr_Cd[i4 + 3u] = f32(result_val);`;
    } else if (target === 'density') {
      writeBackStmt = `  attr_pscale[idx] = f32(result_val);`;
    } else {
      writeBackStmt = `  attr_P[i3 + 1u] = attr_P_val.y + f32(result_val);`;
    }

    const bindingDecls = bindings
      .map((b) =>
        b.storageClass === 'uniform'
          ? `@group(${b.group}) @binding(${b.binding}) var<uniform> ${b.name}: ${b.wgslType};`
          : `@group(${b.group}) @binding(${b.binding}) var<storage, ${b.access}> ${b.name}: ${b.wgslType};`,
      )
      .join('\n');

    const code = [
      ...preludeParts,
      needsUniformParams ? `struct WrangleUniforms { p: array<f32, ${uniformStructCount}>, }` : '',
      bindingDecls,
      callable.needsSinTable ? OSC_FN : '',
      callable.fnCode,
      `@compute @workgroup_size(${wg[0]}, ${wg[1]}, ${wg[2]})`,
      `fn ${entryPoint}(@builtin(global_invocation_id) gid: vec3<u32>) {`,
      `  let idx = gid.x;`,
      `  let count = arrayLength(&attr_P) / 3u;`,
      `  if (idx >= count) { return; }`,
      `  let elem_id = idx;`,
      `  let i3 = idx * 3u;`,
      `  let i2 = idx * 2u;`,
      `  let i4 = idx * 4u;`,
      `  let attr_P_val = vec3<f32>(attr_P[i3 + 0u], attr_P[i3 + 1u], attr_P[i3 + 2u]);`,
      `  let attr_N_val = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(attr_N[i3 + 0u], attr_N[i3 + 1u], attr_N[i3 + 2u]), i3 + 2u < arrayLength(&attr_N));`,
      `  let attr_uv_val = select(attr_P_val.xz, vec2<f32>(attr_uv[i2 + 0u], attr_uv[i2 + 1u]), i2 + 1u < arrayLength(&attr_uv));`,
      `  let attr_Cd_val = select(vec4<f32>(1.0), vec4<f32>(attr_Cd[i4 + 0u], attr_Cd[i4 + 1u], attr_Cd[i4 + 2u], attr_Cd[i4 + 3u]), i4 + 3u < arrayLength(&attr_Cd));`,
      `  let attr_pscale_val = select(1.0, attr_pscale[idx], idx < arrayLength(&attr_pscale));`,
      `  let result_val = ${callable.fnName}(${callArgs.join(', ')});`,
      writeBackStmt,
      `}`,
    ]
      .filter(Boolean)
      .join('\n\n');

    return {
      name: fn.name,
      kind,
      entryPoint,
      fnName: callable.fnName,
      code,
      bindings,
      attributesBound: ['@P', '@N', '@uv', '@Cd', '@pscale', '@id'],
      workgroupSize: wg,
    };
  }

  if (kind === 'fragment') {
    const bindings: WgslBindingDescriptor[] = [];
    let nextBinding = 0;
    if (needsUniformParams) {
      bindings.push({
        group: 0,
        binding: nextBinding++,
        name: 'u_params',
        storageClass: 'uniform',
        wgslType: 'MaterialUniforms',
      });
    }
    if (callable.needsSinTable) {
      bindings.push({
        group: 0,
        binding: nextBinding++,
        name: 'sin_table',
        storageClass: 'storage',
        access: 'read',
        wgslType: 'array<f32>',
      });
    }

    const mode = options.fragmentMode ?? 'surface_lit';
    let fragReturn: string;
    if (fn.result.type.t === 'vec4') {
      fragReturn = `  return result_val;`;
    } else if (fn.result.type.t === 'tera') {
      fragReturn = `  return result_val.v;`;
    } else if (mode === 'alpha') {
      fragReturn = `  return vec4<f32>(attr_Cd_val.rgb, clamp(f32(result_val), 0.0, 1.0));`;
    } else if (mode === 'grayscale') {
      fragReturn = `  let g = clamp(f32(result_val), 0.0, 1.0);\n  return vec4<f32>(g, g, g, 1.0);`;
    } else {
      fragReturn = `  let shade = f32(result_val);\n  return vec4<f32>(attr_Cd_val.rgb * shade, attr_Cd_val.a);`;
    }

    const bindingDecls = bindings
      .map((b) =>
        b.storageClass === 'uniform'
          ? `@group(${b.group}) @binding(${b.binding}) var<uniform> ${b.name}: ${b.wgslType};`
          : `@group(${b.group}) @binding(${b.binding}) var<storage, ${b.access}> ${b.name}: ${b.wgslType};`,
      )
      .join('\n');

    const code = [
      ...preludeParts,
      `struct SurfaceFragmentInput {`,
      `  @builtin(position) frag_coord: vec4<f32>,`,
      `  @location(0) v_P: vec3<f32>,`,
      `  @location(1) v_N: vec3<f32>,`,
      `  @location(2) v_uv: vec2<f32>,`,
      `  @location(3) v_Cd: vec4<f32>,`,
      `}`,
      needsUniformParams ? `struct MaterialUniforms { p: array<f32, ${uniformStructCount}>, }` : '',
      bindingDecls,
      callable.needsSinTable ? OSC_FN : '',
      callable.fnCode,
      `@fragment`,
      `fn ${entryPoint}(in: SurfaceFragmentInput) -> @location(0) vec4<f32> {`,
      `  let attr_P_val = in.v_P;`,
      `  let n_len = length(in.v_N);`,
      `  let attr_N_val = select(vec3<f32>(0.0, 1.0, 0.0), in.v_N / n_len, n_len > 1e-12);`,
      `  let attr_uv_val = in.v_uv;`,
      `  let attr_Cd_val = in.v_Cd;`,
      `  let attr_pscale_val: f32 = 1.0;`,
      `  let elem_id: u32 = u32(in.frag_coord.x) + u32(in.frag_coord.y) * 4096u;`,
      `  let result_val = ${callable.fnName}(${callArgs.join(', ')});`,
      fragReturn,
      `}`,
    ]
      .filter(Boolean)
      .join('\n\n');

    return {
      name: fn.name,
      kind,
      entryPoint,
      fnName: callable.fnName,
      code,
      bindings,
      attributesBound: ['@P', '@N', '@uv', '@Cd'],
    };
  }

  // kind === 'vertex'
  const bindings: WgslBindingDescriptor[] = [
    { group: 0, binding: 0, name: 'u_scene', storageClass: 'uniform', wgslType: 'SceneUniforms' },
  ];
  let nextBinding = 1;
  if (needsUniformParams) {
    bindings.push({
      group: 0,
      binding: nextBinding++,
      name: 'u_params',
      storageClass: 'uniform',
      wgslType: 'VertexWrangleUniforms',
    });
  }
  if (callable.needsSinTable) {
    bindings.push({
      group: 0,
      binding: nextBinding++,
      name: 'sin_table',
      storageClass: 'storage',
      access: 'read',
      wgslType: 'array<f32>',
    });
  }

  const bindingDecls = bindings
    .map((b) =>
      b.storageClass === 'uniform'
        ? `@group(${b.group}) @binding(${b.binding}) var<uniform> ${b.name}: ${b.wgslType};`
        : `@group(${b.group}) @binding(${b.binding}) var<storage, ${b.access}> ${b.name}: ${b.wgslType};`,
    )
    .join('\n');

  const dispExpr =
    fn.result.type.t === 'vec4'
      ? `attr_P_val + result_val.xyz`
      : fn.result.type.t === 'tera'
        ? `attr_P_val + result_val.v.xyz`
        : `attr_P_val + attr_N_val * f32(result_val)`;

  const code = [
    ...preludeParts,
    `struct SceneUniforms { view_proj: mat4x4<f32>, }`,
    `struct SurfaceVertexInput {`,
    `  @builtin(vertex_index) vid: u32,`,
    `  @location(0) a_P: vec3<f32>,`,
    `  @location(1) a_N: vec3<f32>,`,
    `  @location(2) a_uv: vec2<f32>,`,
    `  @location(3) a_Cd: vec4<f32>,`,
    `}`,
    `struct SurfaceVertexOutput {`,
    `  @builtin(position) clip_pos: vec4<f32>,`,
    `  @location(0) v_P: vec3<f32>,`,
    `  @location(1) v_N: vec3<f32>,`,
    `  @location(2) v_uv: vec2<f32>,`,
    `  @location(3) v_Cd: vec4<f32>,`,
    `}`,
    needsUniformParams ? `struct VertexWrangleUniforms { p: array<f32, ${uniformStructCount}>, }` : '',
    bindingDecls,
    callable.needsSinTable ? OSC_FN : '',
    callable.fnCode,
    `@vertex`,
    `fn ${entryPoint}(in: SurfaceVertexInput) -> SurfaceVertexOutput {`,
    `  let elem_id = in.vid;`,
    `  let attr_P_val = in.a_P;`,
    `  let n_len = length(in.a_N);`,
    `  let attr_N_val = select(vec3<f32>(0.0, 1.0, 0.0), in.a_N / n_len, n_len > 1e-12);`,
    `  let attr_uv_val = in.a_uv;`,
    `  let attr_Cd_val = in.a_Cd;`,
    `  let attr_pscale_val: f32 = 1.0;`,
    `  let result_val = ${callable.fnName}(${callArgs.join(', ')});`,
    `  let world_P = ${dispExpr};`,
    `  var out: SurfaceVertexOutput;`,
    `  out.clip_pos = u_scene.view_proj * vec4<f32>(world_P, 1.0);`,
    `  out.v_P = world_P;`,
    `  out.v_N = attr_N_val;`,
    `  out.v_uv = attr_uv_val;`,
    `  out.v_Cd = attr_Cd_val;`,
    `  return out;`,
    `}`,
  ]
    .filter(Boolean)
    .join('\n\n');

  return {
    name: fn.name,
    kind,
    entryPoint,
    fnName: callable.fnName,
    code,
    bindings,
    attributesBound: ['@P', '@N', '@uv', '@Cd', '@id'],
  };
}

/** Opcodes this lowering emits integer arithmetic for: wrapping u32, identical on every backend. */
export const WGSL_EXACT_OPS: ReadonlySet<number> = new Set([
  OPCODE.PHASE_ADD,
  OPCODE.PHASE_AT,
  OPCODE.SECTOR,
  OPCODE.CONST_U,
]);
