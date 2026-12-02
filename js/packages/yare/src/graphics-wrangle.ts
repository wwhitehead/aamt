// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Yare Graphics Wrangle, Houdini-Style Attribute Tables, Prim/Volume Wrangles & Shared World-Math Kernels
 * (§6 of ENGINE-FIDELITY-AUDIT-AND-GUIDE).
 *
 * Unlike template emitters that ignore function bodies, every function here is compiled through Yare's
 * real type-checker, Vortex bytecode emitter (`compile`), lowered TypeScript/JS evaluator (`toFunction`),
 * and WGSL compute/surface kernel generator (`lowerToWgsl` / `emitWgslEntryModule`) — so CPU terrain/water/WayMaker
 * geometry and GPU shaders share ONE verified, total, deterministic source of truth.
 */
import * as alu from '@aamt/vortex-vm';
import { compile, type CompiledFn, type CompiledModule } from './compile';
import { cross, normalize, vec3, vecSub } from './graphics-types';
import { toFunction } from './lower';
import { lowerToWgsl, type WgslKernel } from './wgsl';

export interface CompiledGraphicsFn {
  readonly fn: CompiledFn;
  readonly run: (...args: unknown[]) => unknown;
  readonly wgsl: WgslKernel | null;
  readonly wgslError: string | null;
}

export interface CompiledGraphicsModule {
  readonly module: CompiledModule;
  readonly fns: Readonly<Record<string, CompiledGraphicsFn>>;
  readonly normalizedSource: string;
}

/**
 * Houdini-style SOP geometry attribute table (`@P`, `@N`, `@Cd`, `@uv`, `@pscale`, `@orient`, `@id`).
 * Backed by `Float32Array` / `Uint32Array` typed buffers for deterministic zero-GC evaluation.
 */
export interface AttributeTable {
  readonly count: number;
  /** `@P` — 3 floats per element `[x, y, z]`. */
  P: Float32Array;
  /** `@N` — 3 floats per element `[nx, ny, nz]`. */
  N?: Float32Array;
  /** `@Cd` — 3 or 4 floats per element (`[r, g, b]` or `[r, g, b, a]`, controlled by `cdStride`). */
  Cd?: Float32Array;
  readonly cdStride?: 3 | 4;
  /** `@uv` — 2 floats per element `[u, v]`. */
  uv?: Float32Array;
  /** `@pscale` — 1 float per element (uniform instance scale). */
  pscale?: Float32Array;
  /** `@orient` — 4 floats per element `[qx, qy, qz, qw]` unit quaternion. */
  orient?: Float32Array;
  /** `@id` — 1 integer ID per element. */
  id?: Uint32Array | Int32Array;
  /** Arbitrary named float tuple attributes. */
  custom?: Record<string, { data: Float32Array; tupleSize: 1 | 2 | 3 | 4 }>;
}

export interface AttributeTableInit {
  readonly count?: number;
  readonly P: ArrayLike<number>;
  readonly N?: ArrayLike<number>;
  readonly Cd?: ArrayLike<number>;
  readonly cdStride?: 3 | 4;
  readonly uv?: ArrayLike<number>;
  readonly pscale?: ArrayLike<number>;
  readonly orient?: ArrayLike<number>;
  readonly id?: ArrayLike<number>;
  readonly custom?: Record<string, { data: ArrayLike<number>; tupleSize: 1 | 2 | 3 | 4 }>;
}

export function isAttributeTable(value: unknown): value is AttributeTable {
  return (
    typeof value === 'object' &&
    value !== null &&
    'P' in value &&
    (value as AttributeTable).P instanceof Float32Array &&
    typeof (value as AttributeTable).count === 'number'
  );
}

export function createAttributeTable(init: AttributeTableInit): AttributeTable {
  const count = init.count ?? Math.floor(init.P.length / 3);
  const P = init.P instanceof Float32Array ? init.P : Float32Array.from(init.P);
  const cdStride: 3 | 4 =
    init.cdStride ?? (init.Cd && count > 0 && init.Cd.length === count * 4 ? 4 : 3);
  const table: AttributeTable = {
    count,
    P,
    cdStride,
  };
  if (init.N) table.N = init.N instanceof Float32Array ? init.N : Float32Array.from(init.N);
  if (init.Cd) table.Cd = init.Cd instanceof Float32Array ? init.Cd : Float32Array.from(init.Cd);
  if (init.uv) table.uv = init.uv instanceof Float32Array ? init.uv : Float32Array.from(init.uv);
  if (init.pscale) {
    table.pscale =
      init.pscale instanceof Float32Array ? init.pscale : Float32Array.from(init.pscale);
  }
  if (init.orient) {
    table.orient =
      init.orient instanceof Float32Array ? init.orient : Float32Array.from(init.orient);
  }
  if (init.id) {
    table.id =
      init.id instanceof Uint32Array || init.id instanceof Int32Array
        ? init.id
        : Uint32Array.from(init.id);
  }
  if (init.custom) {
    const custom: Record<string, { data: Float32Array; tupleSize: 1 | 2 | 3 | 4 }> = {};
    for (const [k, v] of Object.entries(init.custom)) {
      custom[k] = {
        data: v.data instanceof Float32Array ? v.data : Float32Array.from(v.data),
        tupleSize: v.tupleSize,
      };
    }
    table.custom = custom;
  }
  return table;
}

/** 3D scalar / SDF volume voxel grid for `runYareVolumeWrangle`. */
export interface VolumeGrid {
  readonly dims: readonly [number, number, number];
  readonly origin: readonly [number, number, number];
  readonly voxelSize: number;
  readonly name: string;
  data: Float32Array;
}

export interface VolumeGridInit {
  readonly dims: readonly [number, number, number];
  readonly origin?: readonly [number, number, number];
  readonly voxelSize?: number;
  readonly name?: string;
  readonly data?: ArrayLike<number>;
  readonly fill?: number;
}

export function createVolumeGrid(init: VolumeGridInit): VolumeGrid {
  const [nx, ny, nz] = init.dims;
  const total = Math.max(0, (nx | 0) * (ny | 0) * (nz | 0));
  const data =
    init.data instanceof Float32Array
      ? init.data
      : init.data
        ? Float32Array.from(init.data)
        : new Float32Array(total);
  if (!init.data && init.fill !== undefined && init.fill !== 0) {
    data.fill(init.fill);
  }
  return {
    dims: [nx | 0, ny | 0, nz | 0],
    origin: init.origin ?? [0, 0, 0],
    voxelSize: init.voxelSize ?? 1,
    name: init.name ?? 'sdf',
    data,
  };
}

/* ───────────────────── Houdini `@attr` Wrangle Snippet -> Verified `.yare` Transpiler ───────────────────── */

const ATTR_COMPONENT_TO_PARAM: Readonly<Record<string, { param: string; type: 'f32' | 'u32' }>> = {
  'P.x': { param: 'P_x', type: 'f32' },
  'P.y': { param: 'P_y', type: 'f32' },
  'P.z': { param: 'P_z', type: 'f32' },
  'N.x': { param: 'N_x', type: 'f32' },
  'N.y': { param: 'N_y', type: 'f32' },
  'N.z': { param: 'N_z', type: 'f32' },
  'Cd.r': { param: 'Cd_r', type: 'f32' },
  'Cd.g': { param: 'Cd_g', type: 'f32' },
  'Cd.b': { param: 'Cd_b', type: 'f32' },
  'Cd.a': { param: 'Cd_a', type: 'f32' },
  'Cd.x': { param: 'Cd_r', type: 'f32' },
  'Cd.y': { param: 'Cd_g', type: 'f32' },
  'Cd.z': { param: 'Cd_b', type: 'f32' },
  'Cd.w': { param: 'Cd_a', type: 'f32' },
  'uv.x': { param: 'uv_u', type: 'f32' },
  'uv.y': { param: 'uv_v', type: 'f32' },
  'uv.u': { param: 'uv_u', type: 'f32' },
  'uv.v': { param: 'uv_v', type: 'f32' },
  pscale: { param: 'pscale', type: 'f32' },
  'orient.x': { param: 'orient_x', type: 'f32' },
  'orient.y': { param: 'orient_y', type: 'f32' },
  'orient.z': { param: 'orient_z', type: 'f32' },
  'orient.w': { param: 'orient_w', type: 'f32' },
  id: { param: 'id', type: 'u32' },
  area: { param: 'area', type: 'f32' },
  density: { param: 'density', type: 'f32' },
  sdf: { param: 'sdf', type: 'f32' },
};

const TARGET_FN_BY_ATTR: Readonly<Record<string, string>> = {
  'P.x': 'wrangle_px',
  'P.y': 'wrangle_py',
  'P.z': 'wrangle_pz',
  'N.x': 'wrangle_nx',
  'N.y': 'wrangle_ny',
  'N.z': 'wrangle_nz',
  'Cd.r': 'wrangle_cdr',
  'Cd.g': 'wrangle_cdg',
  'Cd.b': 'wrangle_cdb',
  'Cd.a': 'wrangle_cda',
  'Cd.x': 'wrangle_cdr',
  'Cd.y': 'wrangle_cdg',
  'Cd.z': 'wrangle_cdb',
  'Cd.w': 'wrangle_cda',
  'uv.x': 'wrangle_u',
  'uv.y': 'wrangle_v',
  'uv.u': 'wrangle_u',
  'uv.v': 'wrangle_v',
  pscale: 'wrangle_pscale',
  'orient.x': 'wrangle_orient_x',
  'orient.y': 'wrangle_orient_y',
  'orient.z': 'wrangle_orient_z',
  'orient.w': 'wrangle_orient_w',
  density: 'wrangle_voxel',
  sdf: 'wrangle_voxel',
};

function expandAtRefsInExpr(expr: string, usedParams: Map<string, 'f32' | 'u32'>): string {
  // Replace `@P.x`, `@Cd.r`, `@uv.u`, `@orient.w`, etc. first, then whole-vector `@P`, `@N`, `@Cd`, `@uv`, `@orient`, `@pscale`, `@id`.
  let out = expr.replace(
    /@(P|N|Cd|uv|orient)\.(x|y|z|w|r|g|b|a|u|v)\b/g,
    (_m, attr: string, comp: string) => {
      const key = `${attr}.${comp}`;
      const spec = ATTR_COMPONENT_TO_PARAM[key];
      if (!spec) throw new Error(`yare wrangle: unsupported attribute component '@${key}'.`);
      usedParams.set(spec.param, spec.type);
      return spec.param;
    },
  );

  out = out.replace(/@(P|N|Cd|uv|orient|pscale|id|area|density|sdf)\b/g, (_m, attr: string) => {
    switch (attr) {
      case 'P':
        usedParams.set('P_x', 'f32');
        usedParams.set('P_y', 'f32');
        usedParams.set('P_z', 'f32');
        return 'vec3(P_x, P_y, P_z)';
      case 'N':
        usedParams.set('N_x', 'f32');
        usedParams.set('N_y', 'f32');
        usedParams.set('N_z', 'f32');
        return 'vec3(N_x, N_y, N_z)';
      case 'Cd':
        usedParams.set('Cd_r', 'f32');
        usedParams.set('Cd_g', 'f32');
        usedParams.set('Cd_b', 'f32');
        return 'vec3(Cd_r, Cd_g, Cd_b)';
      case 'uv':
        usedParams.set('uv_u', 'f32');
        usedParams.set('uv_v', 'f32');
        return 'vec2(uv_u, uv_v)';
      case 'orient':
        usedParams.set('orient_x', 'f32');
        usedParams.set('orient_y', 'f32');
        usedParams.set('orient_z', 'f32');
        usedParams.set('orient_w', 'f32');
        return 'vec4f(orient_x, orient_y, orient_z, orient_w)';
      default: {
        const spec = ATTR_COMPONENT_TO_PARAM[attr]!;
        usedParams.set(spec.param, spec.type);
        return spec.param;
      }
    }
  });
  return out;
}

function normalizeWrangleSource(source: string): string {
  const trimmed = source.trim();
  if (/^\s*module\b/.test(trimmed)) {
    return trimmed;
  }

  // Transpile a Houdini VEX-style `@attr = expr` wrangle script into a verified `.yare` module!
  const clean = trimmed
    .replace(/\/\/[^\n]*/g, '')
    .replace(/\/\*[\s\S]*?\*\//g, '');
  const rawStmts = clean
    .split(/[;\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);

  const sharedLets: string[] = [];
  const usedParams = new Map<string, 'f32' | 'u32'>();
  const outputs = new Map<string, { fnName: string; preStmts: string[]; retExpr: string }>();
  let tmpCounter = 0;

  for (const stmt of rawStmts) {
    const letMatch = stmt.match(/^let\s+([A-Za-z_][A-Za-z0-9_]*(?:\s*:\s*[A-Za-z0-9_;[\]\s<>]+)?)\s*=\s*(.+)$/);
    if (letMatch) {
      sharedLets.push(`  let ${letMatch[1]!.trim()} = ${expandAtRefsInExpr(letMatch[2]!.trim(), usedParams)}`);
      continue;
    }

    const compAssign = stmt.match(
      /^@(P|N|Cd|uv|orient)\.(x|y|z|w|r|g|b|a|u|v)\s*(\+|-|\*|\/)?=\s*(.+)$/,
    );
    if (compAssign) {
      const key = `${compAssign[1]!}.${compAssign[2]!}`;
      const fnName = TARGET_FN_BY_ATTR[key];
      const paramSpec = ATTR_COMPONENT_TO_PARAM[key];
      if (!fnName || !paramSpec) throw new Error(`yare wrangle: unsupported assignment target '@${key}'.`);
      const rhs = expandAtRefsInExpr(compAssign[4]!.trim(), usedParams);
      const op = compAssign[3];
      if (op) usedParams.set(paramSpec.param, paramSpec.type);
      const retExpr = op ? `(${paramSpec.param} ${op} (${rhs}))` : rhs;
      outputs.set(fnName, { fnName, preStmts: [...sharedLets], retExpr });
      continue;
    }

    const vecAssign = stmt.match(/^@(P|N|Cd|uv|orient|pscale|density|sdf)\s*(\+|-|\*|\/)?=\s*(.+)$/);
    if (vecAssign) {
      const attr = vecAssign[1]!;
      const op = vecAssign[2];
      const rhs = expandAtRefsInExpr(vecAssign[3]!.trim(), usedParams);
      if (attr === 'pscale' || attr === 'density' || attr === 'sdf') {
        const fnName = TARGET_FN_BY_ATTR[attr]!;
        const paramSpec = ATTR_COMPONENT_TO_PARAM[attr]!;
        if (op) usedParams.set(paramSpec.param, paramSpec.type);
        const retExpr = op ? `(${paramSpec.param} ${op} (${rhs}))` : rhs;
        outputs.set(fnName, { fnName, preStmts: [...sharedLets], retExpr });
        continue;
      }

      const tmpName = `_vec_out_${tmpCounter++}`;
      const vecLet = `  let ${tmpName} = ${rhs}`;
      const comps: readonly { comp: string; lane: number }[] =
        attr === 'P' || attr === 'N'
          ? [
              { comp: 'x', lane: 0 },
              { comp: 'y', lane: 1 },
              { comp: 'z', lane: 2 },
            ]
          : attr === 'Cd'
            ? [
                { comp: 'r', lane: 0 },
                { comp: 'g', lane: 1 },
                { comp: 'b', lane: 2 },
              ]
            : attr === 'uv'
              ? [
                  { comp: 'u', lane: 0 },
                  { comp: 'v', lane: 1 },
                ]
              : [
                  { comp: 'x', lane: 0 },
                  { comp: 'y', lane: 1 },
                  { comp: 'z', lane: 2 },
                  { comp: 'w', lane: 3 },
                ];

      for (const c of comps) {
        const key = `${attr}.${c.comp}`;
        const fnName = TARGET_FN_BY_ATTR[key]!;
        const paramSpec = ATTR_COMPONENT_TO_PARAM[key]!;
        if (op) usedParams.set(paramSpec.param, paramSpec.type);
        const laneRead = `${tmpName}[${c.lane}]`;
        const retExpr = op ? `(${paramSpec.param} ${op} ${laneRead})` : laneRead;
        outputs.set(fnName, { fnName, preStmts: [...sharedLets, vecLet], retExpr });
      }
      continue;
    }

    throw new Error(`yare wrangle: unrecognized statement '${stmt}'.`);
  }

  if (outputs.size === 0) {
    throw new Error('yare wrangle: snippet assigns no @attribute outputs.');
  }

  const paramSig = [...usedParams.entries()].map(([p, t]) => `${p}: ${t}`).join(', ');
  const fnDecls = [...outputs.values()].map((o) =>
    [`fn ${o.fnName}(${paramSig}) -> f32 {`, ...o.preStmts, `  return ${o.retExpr}`, `}`].join('\n'),
  );
  return [`module yare.wrangle.snippet`, ...fnDecls].join('\n\n');
}

/**
 * Compile a real `.yare` graphics module (or `@P`/`@N`/`@Cd`/`@uv`/`@pscale`/`@orient` wrangle snippet)
 * into verified JS/TS callables and WGSL compute kernels.
 * Throws on any type, lens, or syntax violation.
 */
export function compileYareGraphicsModule(source: string): CompiledGraphicsModule {
  const normalizedSource = normalizeWrangleSource(source);
  const res = compile(normalizedSource);
  if (!res.ok) {
    const msgs = res.diagnostics.map((d) => `L${d.line}:${d.col} ${d.message}`).join('; ');
    throw new Error(`yare graphics compile failed: ${msgs}`);
  }
  const mod = res.module;
  const fns: Record<string, CompiledGraphicsFn> = {};
  for (const fn of mod.functions) {
    const run = toFunction(fn, alu);
    let wgsl: WgslKernel | null = null;
    let wgslError: string | null = null;
    try {
      wgsl = lowerToWgsl(fn);
    } catch (e) {
      wgslError = e instanceof Error ? e.message : String(e);
    }
    fns[fn.name] = { fn, run, wgsl, wgslError };
  }
  return { module: mod, fns, normalizedSource };
}

interface ElementAttrSnapshot {
  readonly P_x: number;
  readonly P_y: number;
  readonly P_z: number;
  readonly N_x: number;
  readonly N_y: number;
  readonly N_z: number;
  readonly Cd_r: number;
  readonly Cd_g: number;
  readonly Cd_b: number;
  readonly Cd_a: number;
  readonly uv_u: number;
  readonly uv_v: number;
  readonly pscale: number;
  readonly orient_x: number;
  readonly orient_y: number;
  readonly orient_z: number;
  readonly orient_w: number;
  readonly id: number;
  readonly amp: number;
  readonly area: number;
  readonly density: number;
  readonly sdf: number;
  readonly ix: number;
  readonly iy: number;
  readonly iz: number;
}

function evalKernelWithAttrs(
  cfn: CompiledGraphicsFn,
  snap: ElementAttrSnapshot,
  extraParams: Readonly<Record<string, number>> | undefined,
): number {
  const args = cfn.fn.params.map((p) => {
    const name = p.name;
    if (extraParams && Object.prototype.hasOwnProperty.call(extraParams, name)) {
      return p.type.t === 'u32' ? extraParams[name]! >>> 0 : extraParams[name]!;
    }
    switch (name) {
      case 'x':
      case 'px':
      case 'P_x':
        return snap.P_x;
      case 'y':
      case 'py':
      case 'P_y':
        return snap.P_y;
      case 'z':
      case 'pz':
      case 'P_z':
        return snap.P_z;
      case 'nx':
      case 'N_x':
        return snap.N_x;
      case 'ny':
      case 'N_y':
        return snap.N_y;
      case 'nz':
      case 'N_z':
        return snap.N_z;
      case 'u':
      case 'uv_u':
      case 'uv_x':
        return snap.uv_u;
      case 'v':
      case 'uv_v':
      case 'uv_y':
        return snap.uv_v;
      case 'Cd_r':
      case 'cdr':
      case 'r':
        return snap.Cd_r;
      case 'Cd_g':
      case 'cdg':
      case 'g':
        return snap.Cd_g;
      case 'Cd_b':
      case 'cdb':
      case 'b':
        return snap.Cd_b;
      case 'Cd_a':
      case 'cda':
      case 'a':
        return snap.Cd_a;
      case 'pscale':
        return snap.pscale;
      case 'orient_x':
        return snap.orient_x;
      case 'orient_y':
        return snap.orient_y;
      case 'orient_z':
        return snap.orient_z;
      case 'orient_w':
        return snap.orient_w;
      case 'id':
      case 'ptnum':
      case 'primnum':
        return snap.id >>> 0;
      case 'amp':
      case 'amplitude':
        return snap.amp;
      case 'area':
        return snap.area;
      case 'density':
      case 'val':
        return snap.density;
      case 'sdf':
        return snap.sdf;
      case 'ix':
        return p.type.t === 'u32' ? snap.ix >>> 0 : snap.ix;
      case 'iy':
        return p.type.t === 'u32' ? snap.iy >>> 0 : snap.iy;
      case 'iz':
        return p.type.t === 'u32' ? snap.iz >>> 0 : snap.iz;
      default:
        return 0;
    }
  });
  return Number(cfn.run(...args)) || 0;
}

export interface PointWrangleOptions {
  readonly normals?: number[] | Float32Array;
  readonly uvs?: number[] | Float32Array;
  readonly amplitude?: number;
  readonly params?: Readonly<Record<string, number>>;
}

export interface PointWrangleResult {
  readonly verticesProcessed: number;
  readonly maxDisplacement: number;
  readonly attributesModified: readonly string[];
  readonly kernelsCompiled: readonly string[];
  readonly wgslReady: boolean;
}

/**
 * Execute a real compiled Yare point wrangle over either:
 *   1. Legacy raw `positions: number[] | Float32Array` (with optional `normals`, `uvs`, `amplitude`), OR
 *   2. A full Houdini-style `AttributeTable` (`@P`, `@N`, `@Cd`, `@uv`, `@pscale`, `@orient`, `@id`).
 *
 * Mutates buffers in place and returns summary stats (vertex count, max displacement, modified attributes, WGSL readiness).
 */
export function runYarePointWrangle(
  source: string,
  positionsOrAttrs: number[] | Float32Array | AttributeTable,
  options: PointWrangleOptions = {},
): PointWrangleResult {
  const compiled = compileYareGraphicsModule(source);
  const fns = compiled.fns;
  const dxFn = fns['displace_x'];
  const dyFn = fns['displace_y'];
  const dzFn = fns['displace_z'];
  const dnFn = fns['displace_n'];

  const pxFn = fns['wrangle_px'];
  const pyFn = fns['wrangle_py'];
  const pzFn = fns['wrangle_pz'];
  const nxFn = fns['wrangle_nx'];
  const nyFn = fns['wrangle_ny'];
  const nzFn = fns['wrangle_nz'];
  const cdrFn = fns['wrangle_cdr'] ?? fns['color_r'];
  const cdgFn = fns['wrangle_cdg'] ?? fns['color_g'];
  const cdbFn = fns['wrangle_cdb'] ?? fns['color_b'];
  const cdaFn = fns['wrangle_cda'] ?? fns['color_a'];
  const uFn = fns['wrangle_u'];
  const vFn = fns['wrangle_v'];
  const pscaleFn = fns['wrangle_pscale'] ?? fns['compute_pscale'];
  const oxFn = fns['wrangle_orient_x'];
  const oyFn = fns['wrangle_orient_y'];
  const ozFn = fns['wrangle_orient_z'];
  const owFn = fns['wrangle_orient_w'];

  const isTable = isAttributeTable(positionsOrAttrs);
  const positions = isTable ? positionsOrAttrs.P : positionsOrAttrs;
  const nVerts = isTable ? positionsOrAttrs.count : Math.floor(positions.length / 3);
  const normals = isTable ? positionsOrAttrs.N : options.normals;
  const uvs = isTable ? positionsOrAttrs.uv : options.uvs;
  const amp = options.amplitude ?? 0.08;
  const cdStride = isTable ? (positionsOrAttrs.cdStride ?? 3) : 3;

  // Allocate target attribute buffers on AttributeTable when written by the wrangle
  if (isTable) {
    if ((nxFn || nyFn || nzFn) && !positionsOrAttrs.N) {
      positionsOrAttrs.N = new Float32Array(nVerts * 3);
      for (let i = 0; i < nVerts; i++) positionsOrAttrs.N[i * 3 + 1] = 1;
    }
    if ((cdrFn || cdgFn || cdbFn || cdaFn) && !positionsOrAttrs.Cd) {
      const stride = cdaFn ? 4 : cdStride;
      positionsOrAttrs.Cd = new Float32Array(nVerts * stride).fill(1);
    }
    if ((uFn || vFn) && !positionsOrAttrs.uv) {
      positionsOrAttrs.uv = new Float32Array(nVerts * 2);
    }
    if (pscaleFn && !positionsOrAttrs.pscale) {
      positionsOrAttrs.pscale = new Float32Array(nVerts).fill(1);
    }
    if ((oxFn || oyFn || ozFn || owFn) && !positionsOrAttrs.orient) {
      positionsOrAttrs.orient = new Float32Array(nVerts * 4);
      for (let i = 0; i < nVerts; i++) positionsOrAttrs.orient[i * 4 + 3] = 1;
    }
  }

  let maxDisp = 0;
  for (let i = 0; i < nVerts; i++) {
    const i3 = i * 3;
    const i2 = i * 2;
    const i4 = i * 4;
    const x = positions[i3] ?? 0;
    const y = positions[i3 + 1] ?? 0;
    const z = positions[i3 + 2] ?? 0;
    const activeN = isTable ? positionsOrAttrs.N : normals;
    const activeUv = isTable ? positionsOrAttrs.uv : uvs;
    const nx = activeN && i3 < activeN.length ? activeN[i3]! : 0;
    const ny = activeN && i3 + 1 < activeN.length ? activeN[i3 + 1]! : 1;
    const nz = activeN && i3 + 2 < activeN.length ? activeN[i3 + 2]! : 0;
    const u = activeUv && i2 < activeUv.length ? activeUv[i2]! : x;
    const v = activeUv && i2 + 1 < activeUv.length ? activeUv[i2 + 1]! : z;

    const cdBuf = isTable ? positionsOrAttrs.Cd : undefined;
    const actualCdStride =
      cdBuf && nVerts > 0 && cdBuf.length === nVerts * 4 ? 4 : cdStride;
    const cdBase = i * actualCdStride;

    const snap: ElementAttrSnapshot = {
      P_x: x,
      P_y: y,
      P_z: z,
      N_x: nx,
      N_y: ny,
      N_z: nz,
      Cd_r: cdBuf ? (cdBuf[cdBase] ?? 1) : 1,
      Cd_g: cdBuf ? (cdBuf[cdBase + 1] ?? 1) : 1,
      Cd_b: cdBuf ? (cdBuf[cdBase + 2] ?? 1) : 1,
      Cd_a: cdBuf && actualCdStride === 4 ? (cdBuf[cdBase + 3] ?? 1) : 1,
      uv_u: u,
      uv_v: v,
      pscale: isTable && positionsOrAttrs.pscale ? (positionsOrAttrs.pscale[i] ?? 1) : 1,
      orient_x: isTable && positionsOrAttrs.orient ? (positionsOrAttrs.orient[i4] ?? 0) : 0,
      orient_y: isTable && positionsOrAttrs.orient ? (positionsOrAttrs.orient[i4 + 1] ?? 0) : 0,
      orient_z: isTable && positionsOrAttrs.orient ? (positionsOrAttrs.orient[i4 + 2] ?? 0) : 0,
      orient_w: isTable && positionsOrAttrs.orient ? (positionsOrAttrs.orient[i4 + 3] ?? 1) : 1,
      id: isTable && positionsOrAttrs.id ? (positionsOrAttrs.id[i] ?? i) : i,
      amp,
      area: 0,
      density: 0,
      sdf: 0,
      ix: i,
      iy: 0,
      iz: 0,
    };

    let newX = pxFn ? evalKernelWithAttrs(pxFn, snap, options.params) : x;
    let newY = pyFn ? evalKernelWithAttrs(pyFn, snap, options.params) : y;
    let newZ = pzFn ? evalKernelWithAttrs(pzFn, snap, options.params) : z;

    if (dxFn) newX += evalKernelWithAttrs(dxFn, snap, options.params);
    if (dyFn) newY += evalKernelWithAttrs(dyFn, snap, options.params);
    if (dzFn) newZ += evalKernelWithAttrs(dzFn, snap, options.params);
    if (dnFn) {
      const dn = evalKernelWithAttrs(dnFn, snap, options.params);
      newX += nx * dn;
      newY += ny * dn;
      newZ += nz * dn;
    }

    const mag = Math.hypot(newX - x, newY - y, newZ - z);
    if (mag > maxDisp) maxDisp = mag;
    positions[i3] = newX;
    positions[i3 + 1] = newY;
    positions[i3 + 2] = newZ;

    if (isTable) {
      if ((nxFn || nyFn || nzFn) && positionsOrAttrs.N) {
        positionsOrAttrs.N[i3] = nxFn ? evalKernelWithAttrs(nxFn, snap, options.params) : nx;
        positionsOrAttrs.N[i3 + 1] = nyFn ? evalKernelWithAttrs(nyFn, snap, options.params) : ny;
        positionsOrAttrs.N[i3 + 2] = nzFn ? evalKernelWithAttrs(nzFn, snap, options.params) : nz;
      }
      if ((cdrFn || cdgFn || cdbFn || cdaFn) && positionsOrAttrs.Cd) {
        if (cdrFn) positionsOrAttrs.Cd[cdBase] = evalKernelWithAttrs(cdrFn, snap, options.params);
        if (cdgFn) positionsOrAttrs.Cd[cdBase + 1] = evalKernelWithAttrs(cdgFn, snap, options.params);
        if (cdbFn) positionsOrAttrs.Cd[cdBase + 2] = evalKernelWithAttrs(cdbFn, snap, options.params);
        if (cdaFn && actualCdStride === 4) {
          positionsOrAttrs.Cd[cdBase + 3] = evalKernelWithAttrs(cdaFn, snap, options.params);
        }
      }
      if ((uFn || vFn) && positionsOrAttrs.uv) {
        if (uFn) positionsOrAttrs.uv[i2] = evalKernelWithAttrs(uFn, snap, options.params);
        if (vFn) positionsOrAttrs.uv[i2 + 1] = evalKernelWithAttrs(vFn, snap, options.params);
      }
      if (pscaleFn && positionsOrAttrs.pscale) {
        positionsOrAttrs.pscale[i] = evalKernelWithAttrs(pscaleFn, snap, options.params);
      }
      if ((oxFn || oyFn || ozFn || owFn) && positionsOrAttrs.orient) {
        if (oxFn) positionsOrAttrs.orient[i4] = evalKernelWithAttrs(oxFn, snap, options.params);
        if (oyFn) positionsOrAttrs.orient[i4 + 1] = evalKernelWithAttrs(oyFn, snap, options.params);
        if (ozFn) positionsOrAttrs.orient[i4 + 2] = evalKernelWithAttrs(ozFn, snap, options.params);
        if (owFn) positionsOrAttrs.orient[i4 + 3] = evalKernelWithAttrs(owFn, snap, options.params);
      }
    }
  }

  const modified: string[] = [];
  if (dxFn || dyFn || dzFn || dnFn || pxFn || pyFn || pzFn) modified.push('@P');
  if (isTable && (nxFn || nyFn || nzFn)) modified.push('@N');
  if (isTable && (cdrFn || cdgFn || cdbFn || cdaFn)) modified.push('@Cd');
  if (isTable && (uFn || vFn)) modified.push('@uv');
  if (isTable && pscaleFn) modified.push('@pscale');
  if (isTable && (oxFn || oyFn || ozFn || owFn)) modified.push('@orient');

  const names = Object.keys(fns);
  const wgslReady = names.length > 0 && names.every((k) => fns[k]!.wgsl !== null);
  return {
    verticesProcessed: nVerts,
    maxDisplacement: maxDisp,
    attributesModified: modified,
    kernelsCompiled: names,
    wgslReady,
  };
}

export interface PrimWrangleOptions {
  readonly primStride?: number;
  readonly primAttrs?: AttributeTable;
  readonly amplitude?: number;
  readonly params?: Readonly<Record<string, number>>;
}

export interface PrimWrangleResult {
  readonly primsProcessed: number;
  readonly attributesModified: readonly string[];
  readonly kernelsCompiled: readonly string[];
  readonly wgslReady: boolean;
  readonly primAttrs: AttributeTable;
}

/**
 * Execute a real compiled Yare primitive wrangle (`prim-wrangle` SOP node) over polygon/triangle primitives.
 * Computes per-primitive centroid `@P`, geometric face normal `@N`, and `@area` from `pointAttrs`,
 * then evaluates compiled Yare functions (`wrangle_cdr/cdg/cdb`, `wrangle_pscale`, `wrangle_nx/ny/nz`, `wrangle_px/py/pz`)
 * into the primitive `AttributeTable`.
 */
export function runYarePrimWrangle(
  source: string,
  primIndices: ArrayLike<number>,
  pointAttrs: AttributeTable,
  options: PrimWrangleOptions = {},
): PrimWrangleResult {
  const compiled = compileYareGraphicsModule(source);
  const fns = compiled.fns;
  const stride = Math.max(3, options.primStride ?? 3);
  const nPrims = Math.floor(primIndices.length / stride);
  const amp = options.amplitude ?? 0.08;

  // Build or reuse primitive AttributeTable initialized with face centroids & geometric face normals
  const primP = options.primAttrs?.P ?? new Float32Array(nPrims * 3);
  const primN = options.primAttrs?.N ?? new Float32Array(nPrims * 3);
  const areas = new Float32Array(nPrims);

  for (let p = 0; p < nPrims; p++) {
    const base = p * stride;
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (let k = 0; k < stride; k++) {
      const vi = (primIndices[base + k] ?? 0) * 3;
      cx += pointAttrs.P[vi] ?? 0;
      cy += pointAttrs.P[vi + 1] ?? 0;
      cz += pointAttrs.P[vi + 2] ?? 0;
    }
    primP[p * 3] = cx / stride;
    primP[p * 3 + 1] = cy / stride;
    primP[p * 3 + 2] = cz / stride;

    const i0 = (primIndices[base] ?? 0) * 3;
    const i1 = (primIndices[base + 1] ?? 0) * 3;
    const i2 = (primIndices[base + 2] ?? 0) * 3;
    const p0 = vec3(pointAttrs.P[i0] ?? 0, pointAttrs.P[i0 + 1] ?? 0, pointAttrs.P[i0 + 2] ?? 0);
    const p1 = vec3(pointAttrs.P[i1] ?? 0, pointAttrs.P[i1 + 1] ?? 0, pointAttrs.P[i1 + 2] ?? 0);
    const p2 = vec3(pointAttrs.P[i2] ?? 0, pointAttrs.P[i2 + 1] ?? 0, pointAttrs.P[i2 + 2] ?? 0);
    const cr = cross(vecSub(p1, p0), vecSub(p2, p0));
    const doubleArea = Math.hypot(cr[0]!, cr[1]!, cr[2]!);
    areas[p] = doubleArea * 0.5;
    const nrm = doubleArea > 1e-12 ? normalize(cr) : vec3(0, 1, 0);
    primN[p * 3] = nrm[0]!;
    primN[p * 3 + 1] = nrm[1]!;
    primN[p * 3 + 2] = nrm[2]!;
  }

  const primAttrs: AttributeTable =
    options.primAttrs ??
    createAttributeTable({
      count: nPrims,
      P: primP,
      N: primN,
      Cd: new Float32Array(nPrims * 3).fill(1),
      pscale: new Float32Array(nPrims).fill(1),
      id: Uint32Array.from({ length: nPrims }, (_, idx) => idx),
    });

  const pxFn = fns['wrangle_px'];
  const pyFn = fns['wrangle_py'];
  const pzFn = fns['wrangle_pz'];
  const dnFn = fns['displace_n'];
  const nxFn = fns['wrangle_nx'];
  const nyFn = fns['wrangle_ny'];
  const nzFn = fns['wrangle_nz'];
  const cdrFn = fns['wrangle_cdr'] ?? fns['color_r'];
  const cdgFn = fns['wrangle_cdg'] ?? fns['color_g'];
  const cdbFn = fns['wrangle_cdb'] ?? fns['color_b'];
  const pscaleFn = fns['wrangle_pscale'] ?? fns['compute_pscale'];

  if ((cdrFn || cdgFn || cdbFn) && !primAttrs.Cd) {
    primAttrs.Cd = new Float32Array(nPrims * 3).fill(1);
  }
  if (pscaleFn && !primAttrs.pscale) {
    primAttrs.pscale = new Float32Array(nPrims).fill(1);
  }

  for (let p = 0; p < nPrims; p++) {
    const p3 = p * 3;
    const snap: ElementAttrSnapshot = {
      P_x: primAttrs.P[p3] ?? 0,
      P_y: primAttrs.P[p3 + 1] ?? 0,
      P_z: primAttrs.P[p3 + 2] ?? 0,
      N_x: primAttrs.N?.[p3] ?? 0,
      N_y: primAttrs.N?.[p3 + 1] ?? 1,
      N_z: primAttrs.N?.[p3 + 2] ?? 0,
      Cd_r: primAttrs.Cd?.[p3] ?? 1,
      Cd_g: primAttrs.Cd?.[p3 + 1] ?? 1,
      Cd_b: primAttrs.Cd?.[p3 + 2] ?? 1,
      Cd_a: 1,
      uv_u: primAttrs.uv?.[p * 2] ?? 0,
      uv_v: primAttrs.uv?.[p * 2 + 1] ?? 0,
      pscale: primAttrs.pscale?.[p] ?? 1,
      orient_x: primAttrs.orient?.[p * 4] ?? 0,
      orient_y: primAttrs.orient?.[p * 4 + 1] ?? 0,
      orient_z: primAttrs.orient?.[p * 4 + 2] ?? 0,
      orient_w: primAttrs.orient?.[p * 4 + 3] ?? 1,
      id: primAttrs.id?.[p] ?? p,
      amp,
      area: areas[p] ?? 0,
      density: 0,
      sdf: 0,
      ix: p,
      iy: 0,
      iz: 0,
    };

    let npx = pxFn ? evalKernelWithAttrs(pxFn, snap, options.params) : snap.P_x;
    let npy = pyFn ? evalKernelWithAttrs(pyFn, snap, options.params) : snap.P_y;
    let npz = pzFn ? evalKernelWithAttrs(pzFn, snap, options.params) : snap.P_z;
    if (dnFn) {
      const dn = evalKernelWithAttrs(dnFn, snap, options.params);
      npx += snap.N_x * dn;
      npy += snap.N_y * dn;
      npz += snap.N_z * dn;
    }
    primAttrs.P[p3] = npx;
    primAttrs.P[p3 + 1] = npy;
    primAttrs.P[p3 + 2] = npz;

    if ((nxFn || nyFn || nzFn) && primAttrs.N) {
      if (nxFn) primAttrs.N[p3] = evalKernelWithAttrs(nxFn, snap, options.params);
      if (nyFn) primAttrs.N[p3 + 1] = evalKernelWithAttrs(nyFn, snap, options.params);
      if (nzFn) primAttrs.N[p3 + 2] = evalKernelWithAttrs(nzFn, snap, options.params);
    }
    if ((cdrFn || cdgFn || cdbFn) && primAttrs.Cd) {
      if (cdrFn) primAttrs.Cd[p3] = evalKernelWithAttrs(cdrFn, snap, options.params);
      if (cdgFn) primAttrs.Cd[p3 + 1] = evalKernelWithAttrs(cdgFn, snap, options.params);
      if (cdbFn) primAttrs.Cd[p3 + 2] = evalKernelWithAttrs(cdbFn, snap, options.params);
    }
    if (pscaleFn && primAttrs.pscale) {
      primAttrs.pscale[p] = evalKernelWithAttrs(pscaleFn, snap, options.params);
    }
  }

  const modified: string[] = [];
  if (pxFn || pyFn || pzFn || dnFn) modified.push('@P');
  if (nxFn || nyFn || nzFn) modified.push('@N');
  if (cdrFn || cdgFn || cdbFn) modified.push('@Cd');
  if (pscaleFn) modified.push('@pscale');

  const names = Object.keys(fns);
  const wgslReady = names.length > 0 && names.every((k) => fns[k]!.wgsl !== null);
  return {
    primsProcessed: nPrims,
    attributesModified: modified,
    kernelsCompiled: names,
    wgslReady,
    primAttrs,
  };
}

export interface VolumeWrangleOptions {
  readonly params?: Readonly<Record<string, number>>;
  readonly surfaceBand?: number;
}

export interface VolumeWrangleResult {
  readonly voxelsProcessed: number;
  readonly minValue: number;
  readonly maxValue: number;
  readonly activeSurfaceVoxels: number;
  readonly kernelsCompiled: readonly string[];
  readonly wgslReady: boolean;
}

/**
 * Execute a real compiled Yare 3D volume/SDF grid wrangle (`volume-wrangle` SOP node).
 * Evaluates the compiled Yare function (`wrangle_voxel`, `sample_volume`, `sdf_eval`, or first compiled fn,
 * or `@sdf = ...` / `@density = ...` snippet) at every voxel center `(origin + (i + 0.5) * voxelSize)`.
 */
export function runYareVolumeWrangle(
  source: string,
  grid: VolumeGrid,
  options: VolumeWrangleOptions = {},
): VolumeWrangleResult {
  const compiled = compileYareGraphicsModule(source);
  const fns = compiled.fns;
  const names = Object.keys(fns);
  const kernel =
    fns['wrangle_voxel'] ??
    fns['sample_volume'] ??
    fns['sdf_eval'] ??
    (names.length > 0 ? fns[names[0]!] : undefined);
  if (!kernel) {
    throw new Error('yare volume wrangle: module defines no callable volume function.');
  }

  const [nx, ny, nz] = grid.dims;
  const [ox, oy, oz] = grid.origin;
  const h = grid.voxelSize;
  const band = options.surfaceBand ?? h;

  let minVal = Infinity;
  let maxVal = -Infinity;
  let surfaceCount = 0;
  let count = 0;

  for (let iz = 0; iz < nz; iz++) {
    const wz = oz + (iz + 0.5) * h;
    for (let iy = 0; iy < ny; iy++) {
      const wy = oy + (iy + 0.5) * h;
      for (let ix = 0; ix < nx; ix++) {
        const idx = ix + nx * (iy + ny * iz);
        const wx = ox + (ix + 0.5) * h;
        const cur = grid.data[idx] ?? 0;
        const snap: ElementAttrSnapshot = {
          P_x: wx,
          P_y: wy,
          P_z: wz,
          N_x: 0,
          N_y: 1,
          N_z: 0,
          Cd_r: 1,
          Cd_g: 1,
          Cd_b: 1,
          Cd_a: 1,
          uv_u: nx > 0 ? (ix + 0.5) / nx : 0,
          uv_v: nz > 0 ? (iz + 0.5) / nz : 0,
          pscale: h,
          orient_x: 0,
          orient_y: 0,
          orient_z: 0,
          orient_w: 1,
          id: idx,
          amp: 1,
          area: h * h,
          density: cur,
          sdf: cur,
          ix,
          iy,
          iz,
        };
        const val = evalKernelWithAttrs(kernel, snap, options.params);
        grid.data[idx] = val;
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
        if (Math.abs(val) <= band) surfaceCount++;
        count++;
      }
    }
  }

  if (count === 0) {
    minVal = 0;
    maxVal = 0;
  }
  const wgslReady = names.length > 0 && names.every((k) => fns[k]!.wgsl !== null);
  return {
    voxelsProcessed: count,
    minValue: minVal,
    maxValue: maxVal,
    activeSurfaceVoxels: surfaceCount,
    kernelsCompiled: names,
    wgslReady,
  };
}

/* ───────────────────── Shipped Verified Yare Engine & Viewer Programs ───────────────────── */

/**
 * District Art-Direction & Fisher–Rao Geodesic Atmosphere Kernel (§7 of ENGINE-FIDELITY-AUDIT-AND-GUIDE).
 *
 * Uses Yare's real Fisher–Rao `geodesic(a, b, t)`, `coherence(r)`, and `v(r)` to interpolate district
 * mood on the statistical manifold rather than linear RGB lerps, outputting physical rendering parameters
 * (sun warmth, atmospheric haze scale, ACES saturation lift, and night lamp warmth).
 */
export const YARE_ATMOSPHERE_SOURCE = `
module teraworld.atmosphere

lens mood = (tranquility, energy, resonance, abundance)

fn blend_district(a: tera<mood>, b: tera<mood>, t: f32) -> tera<mood> {
  return geodesic(a, b, 0.5)
}

fn sun_warmth(m: tera<mood>) -> f32 {
  let coords = v(m)
  let energy = lane(coords, 1)
  let abundance = lane(coords, 3)
  let c = clamp(coherence(m), 0.0, 1.0)
  return clamp(lerp(0.88, 1.18, smoothstep(0.15, 0.85, energy * 0.6 + abundance * 0.4)) * lerp(0.95, 1.06, c), 0.82, 1.24)
}

fn haze_scale(m: tera<mood>, rain: f32) -> f32 {
  let coords = v(m)
  let tranquility = lane(coords, 0)
  let base = lerp(1.16, 0.82, smoothstep(0.1, 0.9, tranquility))
  return clamp(base + clamp(rain, 0.0, 1.0) * 0.45, 0.65, 1.85)
}

fn saturation_lift(m: tera<mood>) -> f32 {
  let coords = v(m)
  let energy = lane(coords, 1)
  let resonance = lane(coords, 2)
  return lerp(14.0, 32.0, smoothstep(0.15, 0.85, energy * 0.55 + resonance * 0.45))
}

fn lamp_warmth(m: tera<mood>) -> f32 {
  let coords = v(m)
  let abundance = lane(coords, 3)
  let resonance = lane(coords, 2)
  return clamp(lerp(0.75, 1.25, smoothstep(0.1, 0.9, abundance * 0.5 + resonance * 0.5)), 0.7, 1.3)
}
`.trim();

/**
 * Water Optical Depth, Shoreline Foam & Rain-Ripple Roughness Kernel (Phase 3.2).
 * Identical compiled math across Vortex Machine, TypeScript/JS (Desktop & Thin Viewer), and WGSL.
 */
export const YARE_WATER_SHADING_SOURCE = `
module teraworld.water

fn water_alpha(depth: f32) -> f32 {
  let d = max(0.0, depth)
  let absorb = 1.0 - exp(0.0 - d * 0.28)
  return clamp(lerp(0.28, 0.97, absorb), 0.0, 1.0)
}

fn shore_foam(depth: f32) -> f32 {
  let d = max(0.0, depth)
  return 1.0 - smoothstep(0.02, 0.42, d)
}

fn water_roughness(rain: f32, wind: f32) -> f32 {
  let r = clamp(rain, 0.0, 1.0)
  let w = clamp(wind, 0.0, 1.0)
  return clamp(0.04 + r * 0.09 + w * 0.05, 0.03, 0.28)
}

fn altitude_bump_level(base_level: f32, altitude_m: f32) -> f32 {
  let fade = 1.0 - smoothstep(28.0, 165.0, altitude_m)
  return base_level * lerp(0.16, 1.0, fade)
}
`.trim();

/**
 * Surface Rain-Wetness Weathering Kernel (Phase 3.4 — shared by Desktop PBR & StreetLife Thin Viewer).
 */
export const YARE_WEATHERING_SOURCE = `
module teraworld.weathering

fn wet_roughness(base_rough: f32, rain: f32, slope: f32) -> f32 {
  let puddle = clamp(rain, 0.0, 1.0) * (1.0 - smoothstep(0.12, 0.55, slope))
  return clamp(lerp(base_rough, 0.14, smoothstep(0.04, 0.65, puddle)), 0.08, 1.0)
}

fn wet_albedo_scale(rain: f32, slope: f32) -> f32 {
  let wet = clamp(rain, 0.0, 1.0) * (1.0 - smoothstep(0.2, 0.75, slope))
  return lerp(1.0, 0.72, smoothstep(0.04, 0.75, wet))
}
`.trim();

/** Built-in real Yare SOP geometry wrangles for WayMaker Omni-3D Studio (§12.2). */
export const YARE_WRANGLE_PRESETS: Readonly<Record<string, string>> = {
  cymatic_ripple: `
module waymaker.wrangle.cymatic

fn displace_x(x: f32, y: f32, z: f32, u: f32, v: f32, amp: f32) -> f32 {
  let r = sqrt(x * x + z * z + 0.0001)
  let wave = (1.0 - 2.0 * abs(mod(y * 1.4 + r * 0.8, 1.0) - 0.5))
  return (x / r) * wave * amp
}

fn displace_z(x: f32, y: f32, z: f32, u: f32, v: f32, amp: f32) -> f32 {
  let r = sqrt(x * x + z * z + 0.0001)
  let wave = (1.0 - 2.0 * abs(mod(y * 1.4 + r * 0.8, 1.0) - 0.5))
  return (z / r) * wave * amp
}
`.trim(),
  taper_arch: `
module waymaker.wrangle.taper

fn displace_x(x: f32, y: f32, z: f32, u: f32, v: f32, amp: f32) -> f32 {
  let s = smoothstep(0.0, 3.0, y)
  return 0.0 - x * s * clamp(amp * 3.0, 0.0, 0.45)
}

fn displace_z(x: f32, y: f32, z: f32, u: f32, v: f32, amp: f32) -> f32 {
  let s = smoothstep(0.0, 3.0, y)
  return 0.0 - z * s * clamp(amp * 3.0, 0.0, 0.45)
}
`.trim(),
  terrace_step: `
module waymaker.wrangle.terrace

fn displace_y(x: f32, y: f32, z: f32, u: f32, v: f32, amp: f32) -> f32 {
  let stepped = floor(y * 4.0) / 4.0
  return lerp(y, stepped, clamp(amp * 4.0, 0.0, 0.85)) - y
}
`.trim(),
};
