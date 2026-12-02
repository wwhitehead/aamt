// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import * as alu from '@aamt/vortex-vm';
import {
  GRAPHICS_WGSL_TYPES,
  WGSL_GRAPHICS_PRELUDE,
  color,
  compile,
  compileYareGraphicsModule,
  createAttributeTable,
  createVolumeGrid,
  cross,
  distance,
  dot,
  emitWgslEntryModule,
  evalWgslF32Noise2d,
  evalWgslF32Noise3d,
  fbm2d,
  fbm3d,
  length,
  linearToSrgb,
  lowerToWgsl,
  mat3,
  mat3Mul,
  mat3MulVec3,
  mat3Transpose,
  mat4,
  mat4FromQuat,
  mat4Mul,
  mat4TRS,
  mat4TransformDir,
  mat4TransformPoint,
  mat4Translation,
  mat4Transpose,
  noise2d,
  noise3d,
  normalize,
  quat,
  quatFromAxisAngle,
  quatMul,
  quatRotateVec3,
  quatSlerp,
  reflect,
  runOnMachine,
  runYarePointWrangle,
  runYarePrimWrangle,
  runYareVolumeWrangle,
  sdf_box,
  sdf_capsule,
  sdf_smooth_subtract,
  sdf_smooth_union,
  sdf_sphere,
  sdf_torus,
  srgbToLinear,
  swizzle,
  toFunction,
  vec2,
  vec3,
  vec4,
  vecAdd,
  vecClamp,
  vecLerp,
  wgslTypeOfGraphicsKind,
} from '../src';

describe('Yare Graphics Types, Vector/Matrix/Quat/Color & Swizzles (§6)', () => {
  it('constructs Float32Array-backed vec2/vec3/vec4/mat3/mat4/quat/color and maps native WGSL types', () => {
    const v2 = vec2(1.5, -2.5);
    const v3 = vec3(v2, 4.0);
    const v4 = vec4(v3, 1.0);
    expect(v2).toBeInstanceOf(Float32Array);
    expect(v3).toBeInstanceOf(Float32Array);
    expect(v4).toBeInstanceOf(Float32Array);
    expect(Array.from(v4)).toEqual([1.5, -2.5, 4.0, 1.0]);

    expect(wgslTypeOfGraphicsKind('vec2')).toBe('vec2<f32>');
    expect(wgslTypeOfGraphicsKind('vec3')).toBe('vec3<f32>');
    expect(wgslTypeOfGraphicsKind('vec4')).toBe('vec4<f32>');
    expect(wgslTypeOfGraphicsKind('mat3')).toBe('mat3x3<f32>');
    expect(wgslTypeOfGraphicsKind('mat4')).toBe('mat4x4<f32>');
    expect(GRAPHICS_WGSL_TYPES.quat.wgslType).toBe('vec4<f32>');
    expect(GRAPHICS_WGSL_TYPES.color.wgslType).toBe('vec4<f32>');

    // Mat3 multiply & transpose
    const m3 = mat3(vec3(1, 0, 0), vec3(0, 2, 0), vec3(0, 0, 3));
    expect(Array.from(mat3MulVec3(m3, vec3(2, 3, 4)))).toEqual([2, 6, 12]);
    expect(Array.from(mat3Transpose(mat3Mul(m3, m3)))).toEqual([1, 0, 0, 0, 4, 0, 0, 0, 9]);

    // Quat rotation + Mat4 TRS consistency
    const q90Y = quatFromAxisAngle(vec3(0, 1, 0), Math.PI / 2);
    const rotated = quatRotateVec3(q90Y, vec3(1, 0, 0));
    expect(rotated[0]).toBeCloseTo(0, 5);
    expect(rotated[1]).toBeCloseTo(0, 5);
    expect(rotated[2]).toBeCloseTo(-1, 5);

    const qHalf = quatSlerp(quat(), q90Y, 0.5);
    const qFull = quatMul(qHalf, qHalf);
    expect(qFull[1]).toBeCloseTo(q90Y[1]!, 5);
    expect(qFull[3]).toBeCloseTo(q90Y[3]!, 5);

    const trs = mat4TRS(vec3(10, 20, 30), q90Y, vec3(2, 2, 2));
    const pt = mat4TransformPoint(trs, vec3(1, 0, 0));
    expect(pt[0]).toBeCloseTo(10, 4);
    expect(pt[1]).toBeCloseTo(20, 4);
    expect(pt[2]).toBeCloseTo(28, 4);

    const dir = mat4TransformDir(mat4FromQuat(q90Y), vec3(1, 0, 0));
    expect(dir[2]).toBeCloseTo(-1, 5);
    expect(mat4Transpose(mat4Translation(vec3(1, 2, 3)))[3]).toBe(1);
    expect(mat4Mul(mat4(), trs)[12]).toBeCloseTo(10, 5);

    // Color hex & sRGB <-> linear roundtrip
    const c = color('#ff8000ff');
    expect(c[0]).toBeCloseTo(1, 4);
    expect(c[1]).toBeCloseTo(128 / 255, 4);
    expect(c[2]).toBeCloseTo(0, 4);
    expect(c[3]).toBeCloseTo(1, 4);
    const lin = srgbToLinear(c);
    const back = linearToSrgb(lin);
    expect(back[1]).toBeCloseTo(c[1]!, 4);

    // Vector helpers
    expect(Array.from(vecClamp(vecAdd(vec3(-2, 0.5, 3), vec3(0, 0, 0)), 0, 1))).toEqual([0, 0.5, 1]);
    expect(Array.from(vecLerp(vec2(0, 10), vec2(10, 20), 0.25))).toEqual([2.5, 12.5]);
  });

  it('supports swizzle(v, mask) in TypeScript and .xyz/.rgb/.xy swizzles in compiled .yare', () => {
    const v = vec4(10, 20, 30, 40);
    expect(swizzle(v, 'x')).toBe(10);
    expect(swizzle(v, 'a')).toBe(40);
    expect(Array.from(swizzle(v, 'xyz'))).toEqual([10, 20, 30]);
    expect(Array.from(swizzle(v, 'rgb'))).toEqual([10, 20, 30]);
    expect(Array.from(swizzle(v, 'zyx'))).toEqual([30, 20, 10]);
    expect(Array.from(swizzle(v, 'xy'))).toEqual([10, 20]);
    expect(Array.from(swizzle(v, 'wzyx'))).toEqual([40, 30, 20, 10]);
    expect(() => swizzle(vec2(1, 2), 'z')).toThrow(/out of bounds/);

    const mod = compileYareGraphicsModule(`
      module test.swizzle
      fn sum_swizzled(x: f32, y: f32, z: f32) -> f32 {
        let p = vec3(x, y, z)
        let rev = p.zyx
        let uv = p.xy
        return rev.x + uv.y
      }
    `);
    expect(mod.fns['sum_swizzled']!.run(2, 5, 9)).toBe(14);
    expect(mod.fns['sum_swizzled']!.wgsl).not.toBeNull();
  });

  it('proves dot, cross, normalize, length, distance, reflect parity across TS, Vortex Machine, and WGSL', () => {
    const a = vec3(1, 2, 2);
    const b = vec3(2, -1, 2);
    expect(dot(a, b)).toBe(4);
    expect(length(a)).toBe(3);
    expect(distance(a, b)).toBeCloseTo(Math.sqrt(1 + 9 + 0), 6);
    expect(Array.from(cross(vec3(1, 0, 0), vec3(0, 1, 0)))).toEqual([0, 0, 1]);

    const n = normalize(vec3(0, 3, 4));
    expect(n[1]).toBeCloseTo(0.6, 6);
    expect(n[2]).toBeCloseTo(0.8, 6);
    // Zero-vector normalization is total (never NaN)
    expect(Array.from(normalize(vec3(0, 0, 0)))).toEqual([0, 0, 0]);

    const refl = reflect(vec3(1, -1, 0), vec3(0, 1, 0));
    expect(Array.from(refl)).toEqual([1, 1, 0]);

    // Compile the exact same operations in .yare and prove bit-identical Machine == JS parity + WGSL lowering
    const yareRes = compile(`
      module test.vec_ops
      fn geom_probe(ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32) -> f32 {
        let va = vec3(ax, ay, az)
        let vb = vec3(bx, by, bz)
        let c = cross(va, vb)
        let n = normalize(vb)
        let r = reflect(va, n)
        return dot(va, vb) + length(c) + distance(va, vb) + r.y
      }
      fn zero_norm_safe(z: f32) -> f32 {
        let n = normalize(vec3(z, z, z))
        return n.x + n.y + n.z
      }
    `);
    expect(yareRes.ok).toBe(true);
    if (!yareRes.ok) return;

    const probeFn = yareRes.module.functions[0]!;
    const zeroFn = yareRes.module.functions[1]!;
    const probeJs = toFunction(probeFn, alu);
    const zeroJs = toFunction(zeroFn, alu);

    const vmVal = runOnMachine(probeFn, [1, 2, 2, 0, 3, 4]) as number;
    const jsVal = probeJs(1, 2, 2, 0, 3, 4) as number;
    expect(Object.is(vmVal, jsVal)).toBe(true);

    const expectedTs =
      dot(vec3(1, 2, 2), vec3(0, 3, 4)) +
      length(cross(vec3(1, 2, 2), vec3(0, 3, 4))) +
      distance(vec3(1, 2, 2), vec3(0, 3, 4)) +
      reflect(vec3(1, 2, 2), normalize(vec3(0, 3, 4)))[1]!;
    expect(vmVal).toBeCloseTo(expectedTs, 5);

    expect(runOnMachine(zeroFn, [0])).toBe(0);
    expect(zeroJs(0)).toBe(0);
    expect(lowerToWgsl(probeFn).code).toContain('@compute @workgroup_size(64)');
    expect(lowerToWgsl(zeroFn).code).toContain('@compute @workgroup_size(64)');
  });

  it('proves seeded noise2d, noise3d, fbm2d, fbm3d agree within < 1e-5 across TS, WGSL f32, and Yare VM', () => {
    const yareNoise = compileYareGraphicsModule(`
      module test.noise
      fn n2(x: f32, y: f32, s: f32) -> f32 { return noise2d(x, y, s) }
      fn n3(x: f32, y: f32, z: f32, s: f32) -> f32 { return noise3d(x, y, z, s) }
      fn f2(x: f32, y: f32, s: f32) -> f32 { return fbm2d(x, y, s, 3) }
      fn f3(x: f32, y: f32, z: f32, s: f32) -> f32 { return fbm3d(x, y, z, s, 2) }
    `);

    for (const k of ['n2', 'n3', 'f2', 'f3']) {
      expect(yareNoise.fns[k]!.wgsl, yareNoise.fns[k]!.wgslError ?? undefined).not.toBeNull();
    }

    let maxErr2d = 0;
    let maxErr3d = 0;
    for (let i = 0; i < 120; i++) {
      const x = (i - 60) * 0.731;
      const y = Math.sin(i * 0.37) * 42.5;
      const z = (i % 19) * -1.41 + 5.2;
      const seed = (i % 7) * 13;

      const ts2 = noise2d(x, y, seed);
      const wgsl2 = evalWgslF32Noise2d(x, y, seed);
      const yare2 = yareNoise.fns['n2']!.run(x, y, seed) as number;
      const vm2 = runOnMachine(yareNoise.fns['n2']!.fn, [x, y, seed]) as number;

      expect(ts2).toBeGreaterThanOrEqual(-1);
      expect(ts2).toBeLessThanOrEqual(1);
      expect(Object.is(yare2, vm2)).toBe(true);
      expect(Math.abs(ts2 - yare2)).toBeLessThan(1e-12);
      const err2 = Math.abs(ts2 - wgsl2);
      if (err2 > maxErr2d) maxErr2d = err2;
      expect(err2).toBeLessThan(1e-5);

      const ts3 = noise3d(x, y, z, seed);
      const wgsl3 = evalWgslF32Noise3d(x, y, z, seed);
      const yare3 = yareNoise.fns['n3']!.run(x, y, z, seed) as number;
      expect(ts3).toBeGreaterThanOrEqual(-1);
      expect(ts3).toBeLessThanOrEqual(1);
      expect(Math.abs(ts3 - yare3)).toBeLessThan(1e-12);
      const err3 = Math.abs(ts3 - wgsl3);
      if (err3 > maxErr3d) maxErr3d = err3;
      expect(err3).toBeLessThan(1e-5);

      expect(yareNoise.fns['f2']!.run(x, y, seed) as number).toBeCloseTo(fbm2d(x, y, seed, 3), 10);
      expect(yareNoise.fns['f3']!.run(x, y, z, seed) as number).toBeCloseTo(fbm3d(x, y, z, seed, 2), 10);
    }

    // Seed sensitivity & vector overload parity (Float32Array rounds non-dyadic 1.2 to f32)
    expect(noise2d(vec2(3.14, 2.71), 1)).not.toBe(noise2d(vec2(3.14, 2.71), 2));
    expect(fbm3d(vec3(1.25, 3.5, 5.75), 9, 4)).toBe(fbm3d(1.25, 3.5, 5.75, 9, 4));
    expect(fbm3d(vec3(1.2, 3.4, 5.6), 9, 4)).toBeCloseTo(fbm3d(1.2, 3.4, 5.6, 9, 4), 6);
    expect(WGSL_GRAPHICS_PRELUDE).toContain('fn yare_noise2d(');
    expect(WGSL_GRAPHICS_PRELUDE).toContain('fn yare_fbm3d(');
  });

  it('evaluates exact Euclidean SDF primitives and matches compiled .yare SDF kernels', () => {
    expect(sdf_sphere(vec3(0, 0, 0), 2)).toBe(-2);
    expect(sdf_sphere(vec3(3, 0, 0), 2)).toBe(1);

    expect(sdf_box(vec3(0, 0, 0), vec3(1, 2, 3))).toBe(-1);
    expect(sdf_box(vec3(2, 2, 3), vec3(1, 2, 3))).toBe(1);

    expect(sdf_capsule(vec3(0, 0.5, 0), vec3(0, 0, 0), vec3(0, 2, 0), 0.5)).toBe(-0.5);
    expect(sdf_capsule(vec3(1.5, 1.0, 0), vec3(0, 0, 0), vec3(0, 2, 0), 0.5)).toBeCloseTo(1.0, 6);

    expect(sdf_torus(vec3(2, 0, 0), 2, 0.5)).toBeCloseTo(-0.5, 6);
    expect(sdf_torus(vec3(2, 0.5, 0), vec2(2, 0.5))).toBeCloseTo(0, 6);

    // Smooth union is strictly less than min at overlap; smooth subtract carves d2 out of d1
    const d1 = sdf_sphere(vec3(0, 0, 0), 1.0);
    const d2 = sdf_sphere(vec3(0.5, 0, 0), 1.0);
    expect(sdf_smooth_union(0.1, 0.1, 0.4)).toBeLessThan(0.1);
    expect(sdf_smooth_union(d1, d2, 0)).toBe(Math.min(d1, d2));
    expect(sdf_smooth_subtract(-1.0, -0.5, 0)).toBe(0.5); // carved out -> positive outside!

    const yareSdf = compileYareGraphicsModule(`
      module test.sdf
      fn eval_csg(x: f32, y: f32, z: f32) -> f32 {
        let p = vec3(x, y, z)
        let sp = sdf_sphere(p, 1.5)
        let bx = sdf_box(p, vec3(1.0, 1.0, 1.0))
        let cp = sdf_capsule(p, vec3(0.0, -2.0, 0.0), vec3(0.0, 2.0, 0.0), 0.35)
        let tr = sdf_torus(p, 1.4, 0.25)
        let u = sdf_smooth_union(sp, tr, 0.25)
        return sdf_smooth_subtract(u, sdf_smooth_union(bx, cp, 0.15), 0.2)
      }
    `);
    const csgFn = yareSdf.fns['eval_csg']!;
    expect(csgFn.wgsl).not.toBeNull();

    for (const pt of [vec3(0, 0, 0), vec3(1.4, 0, 0), vec3(0.8, 0.9, -0.4), vec3(3, 2, 1)]) {
      const tsExpected = sdf_smooth_subtract(
        sdf_smooth_union(sdf_sphere(pt, 1.5), sdf_torus(pt, 1.4, 0.25), 0.25),
        sdf_smooth_union(
          sdf_box(pt, vec3(1, 1, 1)),
          sdf_capsule(pt, vec3(0, -2, 0), vec3(0, 2, 0), 0.35),
          0.15,
        ),
        0.2,
      );
      expect(csgFn.run(pt[0], pt[1], pt[2]) as number).toBeCloseTo(tsExpected, 6);
    }
  });
});

describe('Houdini-Style AttributeTable Wrangles & WGSL Entry Wrappers (§6)', () => {
  it('runs runYarePointWrangle over full AttributeTable (@P, @N, @Cd, @uv, @pscale, @orient, @id)', () => {
    const attrs = createAttributeTable({
      P: [0, 0, 0, 2, 1, -1, -1, 3, 2],
      N: [0, 1, 0, 0, 1, 0, 0, 1, 0],
      Cd: [0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4],
      uv: [0, 0, 0.5, 0.5, 1, 1],
      pscale: [1, 1, 1],
      orient: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
      id: [10, 20, 30],
    });

    const wrangleSnippet = `
      let n = noise2d(@P.x * 0.5, @P.z * 0.5, 42.0);
      @P.y += n * 0.5;
      @pscale = clamp(1.0 + @P.y * 0.2, 0.5, 2.5);
      @Cd = vec3(saturate(@uv.u + 0.1), saturate(@P.y * 0.25), 0.75);
      @orient = vec4f(0.0, 0.70710678, 0.0, 0.70710678);
    `;

    const res = runYarePointWrangle(wrangleSnippet, attrs);
    expect(res.verticesProcessed).toBe(3);
    expect(res.wgslReady).toBe(true);
    expect(res.attributesModified).toEqual(expect.arrayContaining(['@P', '@Cd', '@pscale', '@orient']));
    expect(attrs.pscale![2]).toBeCloseTo(1.6, 5);
    expect(attrs.Cd![6]).toBeCloseTo(1.0, 5); // uv.u = 1.0 + 0.1 -> saturate -> 1.0
    expect(attrs.orient![1]).toBeCloseTo(0.70710678, 5);
  });

  it('runs runYarePrimWrangle over triangle primitives and computes face normals, areas, and @Cd', () => {
    // Two right triangles forming a 2x2 quad on XZ plane (each area = 2.0)
    const points = createAttributeTable({
      P: [0, 0, 0, 2, 0, 0, 2, 0, 2, 0, 0, 2],
    });
    const indices = new Uint32Array([0, 2, 1, 0, 3, 2]);
    const res = runYarePrimWrangle(
      `
      @Cd.r = saturate(@area * 0.25);
      @Cd.g = saturate(abs(@N.y));
      @pscale = @area;
    `,
      indices,
      points,
    );

    expect(res.primsProcessed).toBe(2);
    expect(res.wgslReady).toBe(true);
    expect(res.primAttrs.pscale![0]).toBeCloseTo(2.0, 5);
    expect(res.primAttrs.pscale![1]).toBeCloseTo(2.0, 5);
    expect(res.primAttrs.Cd![0]).toBeCloseTo(0.5, 5);
    expect(res.primAttrs.Cd![1]).toBeCloseTo(1.0, 5);
  });

  it('runs runYareVolumeWrangle over a 3D SDF voxel grid', () => {
    const grid = createVolumeGrid({
      dims: [8, 8, 8],
      origin: [-2, -2, -2],
      voxelSize: 0.5,
      name: 'sdf',
    });

    const res = runYareVolumeWrangle(
      `
      @sdf = sdf_smooth_subtract(sdf_sphere(@P, 1.35), sdf_box(@P, vec3(0.45, 2.0, 0.45)), 0.1)
    `,
      grid,
    );

    expect(res.voxelsProcessed).toBe(512);
    expect(res.wgslReady).toBe(true);
    expect(res.minValue).toBeLessThan(0); // Interior of carved sphere shell exists
    expect(res.maxValue).toBeGreaterThan(0.5); // Exterior corners > 0
    expect(res.activeSurfaceVoxels).toBeGreaterThan(20);
  });

  it('wraps lowered Yare functions into @compute, @fragment, and @vertex WGSL entry modules', () => {
    const compiled = compile(`
      module shader.test
      fn surface_wave(P_x: f32, P_y: f32, P_z: f32, uv_u: f32, uv_v: f32, amp: f32, id: u32) -> f32 {
        let n = noise3d(P_x, P_y, P_z, 11.0)
        let r = rand(id, 3)
        return (n * 0.8 + r * 0.2) * amp + uv_u * 0.05
      }
    `);
    expect(compiled.ok).toBe(true);
    if (!compiled.ok) return;
    const fn = compiled.module.functions[0]!;

    const cs = emitWgslEntryModule(fn, 'compute', { workgroupSize: [64, 1, 1], targetAttribute: 'P.n' });
    expect(cs.code).toContain('@compute @workgroup_size(64, 1, 1)');
    expect(cs.code).toContain('var<storage, read_write> attr_P: array<f32>;');
    expect(cs.code).toContain('fn yare_surface_wave(');
    expect(cs.code).toContain('fn drand(');
    expect(cs.attributesBound).toContain('@P');

    const fs = emitWgslEntryModule(fn, 'fragment', { fragmentMode: 'surface_lit' });
    expect(fs.code).toContain('@fragment');
    expect(fs.code).toContain('struct SurfaceFragmentInput');
    expect(fs.code).toContain('@location(0) v_P: vec3<f32>');
    expect(fs.code).toContain('@location(1) v_N: vec3<f32>');
    expect(fs.code).toContain('@location(2) v_uv: vec2<f32>');
    expect(fs.code).toContain('@location(3) v_Cd: vec4<f32>');
    expect(fs.code).toContain('-> @location(0) vec4<f32>');

    const vs = emitWgslEntryModule(fn, 'vertex');
    expect(vs.code).toContain('@vertex');
    expect(vs.code).toContain('u_scene.view_proj * vec4<f32>(world_P, 1.0)');
  });
});
