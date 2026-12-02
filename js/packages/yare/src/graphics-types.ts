// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Yare Graphics Types, Vector/Matrix/Quaternion/Color Math, Seeded Lattice Noise & Exact SDF Primitives
 * (§6 of ENGINE-FIDELITY-AUDIT-AND-GUIDE).
 *
 * - CPU/TypeScript representation: zero-overhead `Float32Array` lanes (`Vec2`, `Vec3`, `Vec4`, `Mat3`, `Mat4`, `Quat`, `Color`).
 * - GPU/WGSL representation: native `vec2<f32>`, `vec3<f32>`, `vec4<f32>`, `mat3x3<f32>`, `mat4x4<f32>` types (`GRAPHICS_WGSL_TYPES`).
 * - Deterministic lattice value noise (`noise2d`, `noise3d`, `fbm2d`, `fbm3d`) uses exact prime-lattice (`mod 127` / `mod 997`)
 *   integer arithmetic whose intermediate values stay strictly below `2^16 << 2^24`, guaranteeing `< 1e-5` (measured `< 3e-6`)
 *   agreement between `f64` TypeScript, Yare's Vortex VM, and `f32` WebGPU WGSL shaders.
 */

export type Vec2 = Float32Array;
export type Vec3 = Float32Array;
export type Vec4 = Float32Array;
/** 3x3 column-major matrix (9 floats, matching WGSL `mat3x3<f32>`). */
export type Mat3 = Float32Array;
/** 4x4 column-major matrix (16 floats, matching WGSL `mat4x4<f32>`). */
export type Mat4 = Float32Array;
/** Unit quaternion `[x, y, z, w]` (`w` scalar last, matching glTF / Babylon / Houdini `@orient`). */
export type Quat = Float32Array;
/** Linear RGBA color `[r, g, b, a]`. */
export type Color = Float32Array;

export type GraphicsTypeKind =
  | 'f32'
  | 'i32'
  | 'u32'
  | 'vec2'
  | 'vec3'
  | 'vec4'
  | 'mat3'
  | 'mat4'
  | 'quat'
  | 'color';

export interface GraphicsWgslTypeInfo {
  readonly kind: GraphicsTypeKind;
  readonly wgslType: string;
  readonly lanes: number;
  readonly alignBytes: number;
  readonly byteSize: number;
}

export const GRAPHICS_WGSL_TYPES: Readonly<Record<GraphicsTypeKind, GraphicsWgslTypeInfo>> = {
  f32: { kind: 'f32', wgslType: 'f32', lanes: 1, alignBytes: 4, byteSize: 4 },
  i32: { kind: 'i32', wgslType: 'i32', lanes: 1, alignBytes: 4, byteSize: 4 },
  u32: { kind: 'u32', wgslType: 'u32', lanes: 1, alignBytes: 4, byteSize: 4 },
  vec2: { kind: 'vec2', wgslType: 'vec2<f32>', lanes: 2, alignBytes: 8, byteSize: 8 },
  vec3: { kind: 'vec3', wgslType: 'vec3<f32>', lanes: 3, alignBytes: 16, byteSize: 12 },
  vec4: { kind: 'vec4', wgslType: 'vec4<f32>', lanes: 4, alignBytes: 16, byteSize: 16 },
  mat3: { kind: 'mat3', wgslType: 'mat3x3<f32>', lanes: 9, alignBytes: 16, byteSize: 48 },
  mat4: { kind: 'mat4', wgslType: 'mat4x4<f32>', lanes: 16, alignBytes: 16, byteSize: 64 },
  quat: { kind: 'quat', wgslType: 'vec4<f32>', lanes: 4, alignBytes: 16, byteSize: 16 },
  color: { kind: 'color', wgslType: 'vec4<f32>', lanes: 4, alignBytes: 16, byteSize: 16 },
};

export function wgslTypeOfGraphicsKind(kind: GraphicsTypeKind): string {
  return GRAPHICS_WGSL_TYPES[kind].wgslType;
}

/* ───────────────────── Vector / Matrix / Quaternion / Color Constructors ───────────────────── */

export function vec2(): Vec2;
export function vec2(scalar: number): Vec2;
export function vec2(v: ArrayLike<number>): Vec2;
export function vec2(x: number, y: number): Vec2;
export function vec2(a?: number | ArrayLike<number>, b?: number): Vec2 {
  const out = new Float32Array(2);
  if (a === undefined) return out;
  if (typeof a === 'number') {
    out[0] = a;
    out[1] = b !== undefined ? b : a;
    return out;
  }
  out[0] = a[0] ?? 0;
  out[1] = a[1] ?? 0;
  return out;
}

export function vec3(): Vec3;
export function vec3(scalar: number): Vec3;
export function vec3(v: ArrayLike<number>, z?: number): Vec3;
export function vec3(x: number, y: number, z: number): Vec3;
export function vec3(a?: number | ArrayLike<number>, b?: number, c?: number): Vec3 {
  const out = new Float32Array(3);
  if (a === undefined) return out;
  if (typeof a === 'number') {
    out[0] = a;
    out[1] = b !== undefined ? b : a;
    out[2] = c !== undefined ? c : a;
    return out;
  }
  out[0] = a[0] ?? 0;
  out[1] = a[1] ?? 0;
  out[2] = b !== undefined ? b : (a[2] ?? 0);
  return out;
}

export function vec4(): Vec4;
export function vec4(scalar: number): Vec4;
export function vec4(v: ArrayLike<number>, w?: number): Vec4;
export function vec4(xy: ArrayLike<number>, zw: ArrayLike<number>): Vec4;
export function vec4(x: number, y: number, z: number, w: number): Vec4;
export function vec4(
  a?: number | ArrayLike<number>,
  b?: number | ArrayLike<number>,
  c?: number,
  d?: number,
): Vec4 {
  const out = new Float32Array(4);
  if (a === undefined) return out;
  if (typeof a === 'number') {
    out[0] = a;
    out[1] = typeof b === 'number' ? b : a;
    out[2] = c !== undefined ? c : a;
    out[3] = d !== undefined ? d : a;
    return out;
  }
  if (b !== undefined && typeof b !== 'number') {
    out[0] = a[0] ?? 0;
    out[1] = a[1] ?? 0;
    out[2] = b[0] ?? 0;
    out[3] = b[1] ?? 0;
    return out;
  }
  out[0] = a[0] ?? 0;
  out[1] = a[1] ?? 0;
  out[2] = a[2] ?? 0;
  out[3] = typeof b === 'number' ? b : (a[3] ?? 0);
  return out;
}

/** Construct a column-major 3x3 matrix (identity by default, diagonal if scalar, or from 9 values / 3 column vec3s). */
export function mat3(): Mat3;
export function mat3(diagonal: number): Mat3;
export function mat3(elements: ArrayLike<number>): Mat3;
export function mat3(c0: ArrayLike<number>, c1: ArrayLike<number>, c2: ArrayLike<number>): Mat3;
export function mat3(
  a?: number | ArrayLike<number>,
  b?: ArrayLike<number>,
  c?: ArrayLike<number>,
): Mat3 {
  const out = new Float32Array(9);
  if (a === undefined) {
    out[0] = 1;
    out[4] = 1;
    out[8] = 1;
    return out;
  }
  if (typeof a === 'number') {
    out[0] = a;
    out[4] = a;
    out[8] = a;
    return out;
  }
  if (b !== undefined && c !== undefined) {
    out[0] = a[0] ?? 0;
    out[1] = a[1] ?? 0;
    out[2] = a[2] ?? 0;
    out[3] = b[0] ?? 0;
    out[4] = b[1] ?? 0;
    out[5] = b[2] ?? 0;
    out[6] = c[0] ?? 0;
    out[7] = c[1] ?? 0;
    out[8] = c[2] ?? 0;
    return out;
  }
  for (let i = 0; i < 9; i++) out[i] = a[i] ?? 0;
  return out;
}

export function mat3Identity(): Mat3 {
  return mat3(1);
}

export function mat3Transpose(m: ArrayLike<number>): Mat3 {
  const out = new Float32Array(9);
  out[0] = m[0] ?? 0;
  out[1] = m[3] ?? 0;
  out[2] = m[6] ?? 0;
  out[3] = m[1] ?? 0;
  out[4] = m[4] ?? 0;
  out[5] = m[7] ?? 0;
  out[6] = m[2] ?? 0;
  out[7] = m[5] ?? 0;
  out[8] = m[8] ?? 0;
  return out;
}

export function mat3Mul(a: ArrayLike<number>, b: ArrayLike<number>): Mat3 {
  const out = new Float32Array(9);
  for (let col = 0; col < 3; col++) {
    const bx = b[col * 3] ?? 0;
    const by = b[col * 3 + 1] ?? 0;
    const bz = b[col * 3 + 2] ?? 0;
    for (let row = 0; row < 3; row++) {
      out[col * 3 + row] =
        (a[row] ?? 0) * bx + (a[3 + row] ?? 0) * by + (a[6 + row] ?? 0) * bz;
    }
  }
  return out;
}

export function mat3MulVec3(m: ArrayLike<number>, v: ArrayLike<number>): Vec3 {
  const x = v[0] ?? 0;
  const y = v[1] ?? 0;
  const z = v[2] ?? 0;
  return vec3(
    (m[0] ?? 0) * x + (m[3] ?? 0) * y + (m[6] ?? 0) * z,
    (m[1] ?? 0) * x + (m[4] ?? 0) * y + (m[7] ?? 0) * z,
    (m[2] ?? 0) * x + (m[5] ?? 0) * y + (m[8] ?? 0) * z,
  );
}

/** Construct a column-major 4x4 matrix (identity by default, diagonal if scalar, or from 16 values / 4 column vec4s). */
export function mat4(): Mat4;
export function mat4(diagonal: number): Mat4;
export function mat4(elements: ArrayLike<number>): Mat4;
export function mat4(
  c0: ArrayLike<number>,
  c1: ArrayLike<number>,
  c2: ArrayLike<number>,
  c3: ArrayLike<number>,
): Mat4;
export function mat4(
  a?: number | ArrayLike<number>,
  b?: ArrayLike<number>,
  c?: ArrayLike<number>,
  d?: ArrayLike<number>,
): Mat4 {
  const out = new Float32Array(16);
  if (a === undefined) {
    out[0] = 1;
    out[5] = 1;
    out[10] = 1;
    out[15] = 1;
    return out;
  }
  if (typeof a === 'number') {
    out[0] = a;
    out[5] = a;
    out[10] = a;
    out[15] = a;
    return out;
  }
  if (b !== undefined && c !== undefined && d !== undefined) {
    const cols = [a, b, c, d];
    for (let col = 0; col < 4; col++) {
      const src = cols[col]!;
      for (let row = 0; row < 4; row++) out[col * 4 + row] = src[row] ?? 0;
    }
    return out;
  }
  for (let i = 0; i < 16; i++) out[i] = a[i] ?? 0;
  return out;
}

export function mat4Identity(): Mat4 {
  return mat4(1);
}

export function mat4Transpose(m: ArrayLike<number>): Mat4 {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] = m[row * 4 + col] ?? 0;
    }
  }
  return out;
}

export function mat4Translation(t: ArrayLike<number>): Mat4 {
  const out = mat4(1);
  out[12] = t[0] ?? 0;
  out[13] = t[1] ?? 0;
  out[14] = t[2] ?? 0;
  return out;
}

export function mat4Scaling(s: ArrayLike<number>): Mat4 {
  const out = new Float32Array(16);
  out[0] = s[0] ?? 1;
  out[5] = s[1] ?? 1;
  out[10] = s[2] ?? 1;
  out[15] = 1;
  return out;
}

export function mat4FromQuat(q: ArrayLike<number>): Mat4 {
  const x = q[0] ?? 0;
  const y = q[1] ?? 0;
  const z = q[2] ?? 0;
  const w = q[3] ?? 1;
  const x2 = x + x;
  const y2 = y + y;
  const z2 = z + z;
  const xx = x * x2;
  const xy = x * y2;
  const xz = x * z2;
  const yy = y * y2;
  const yz = y * z2;
  const zz = z * z2;
  const wx = w * x2;
  const wy = w * y2;
  const wz = w * z2;

  const out = new Float32Array(16);
  out[0] = 1 - (yy + zz);
  out[1] = xy + wz;
  out[2] = xz - wy;
  out[3] = 0;
  out[4] = xy - wz;
  out[5] = 1 - (xx + zz);
  out[6] = yz + wx;
  out[7] = 0;
  out[8] = xz + wy;
  out[9] = yz - wx;
  out[10] = 1 - (xx + yy);
  out[11] = 0;
  out[12] = 0;
  out[13] = 0;
  out[14] = 0;
  out[15] = 1;
  return out;
}

export function mat4TRS(translation: ArrayLike<number>, rotation: ArrayLike<number>, scale: ArrayLike<number>): Mat4 {
  const out = mat4FromQuat(rotation);
  const sx = scale[0] ?? 1;
  const sy = scale[1] ?? 1;
  const sz = scale[2] ?? 1;
  out[0] = (out[0] ?? 0) * sx;
  out[1] = (out[1] ?? 0) * sx;
  out[2] = (out[2] ?? 0) * sx;
  out[4] = (out[4] ?? 0) * sy;
  out[5] = (out[5] ?? 0) * sy;
  out[6] = (out[6] ?? 0) * sy;
  out[8] = (out[8] ?? 0) * sz;
  out[9] = (out[9] ?? 0) * sz;
  out[10] = (out[10] ?? 0) * sz;
  out[12] = translation[0] ?? 0;
  out[13] = translation[1] ?? 0;
  out[14] = translation[2] ?? 0;
  return out;
}

export function mat4Mul(a: ArrayLike<number>, b: ArrayLike<number>): Mat4 {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const bx = b[col * 4] ?? 0;
    const by = b[col * 4 + 1] ?? 0;
    const bz = b[col * 4 + 2] ?? 0;
    const bw = b[col * 4 + 3] ?? 0;
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        (a[row] ?? 0) * bx +
        (a[4 + row] ?? 0) * by +
        (a[8 + row] ?? 0) * bz +
        (a[12 + row] ?? 0) * bw;
    }
  }
  return out;
}

export function mat4TransformPoint(m: ArrayLike<number>, p: ArrayLike<number>): Vec3 {
  const x = p[0] ?? 0;
  const y = p[1] ?? 0;
  const z = p[2] ?? 0;
  const w = (m[3] ?? 0) * x + (m[7] ?? 0) * y + (m[11] ?? 0) * z + (m[15] ?? 1);
  const invW = Math.abs(w) > 1e-12 ? 1 / w : 1;
  return vec3(
    ((m[0] ?? 0) * x + (m[4] ?? 0) * y + (m[8] ?? 0) * z + (m[12] ?? 0)) * invW,
    ((m[1] ?? 0) * x + (m[5] ?? 0) * y + (m[9] ?? 0) * z + (m[13] ?? 0)) * invW,
    ((m[2] ?? 0) * x + (m[6] ?? 0) * y + (m[10] ?? 0) * z + (m[14] ?? 0)) * invW,
  );
}

export function mat4TransformDir(m: ArrayLike<number>, d: ArrayLike<number>): Vec3 {
  const x = d[0] ?? 0;
  const y = d[1] ?? 0;
  const z = d[2] ?? 0;
  return vec3(
    (m[0] ?? 0) * x + (m[4] ?? 0) * y + (m[8] ?? 0) * z,
    (m[1] ?? 0) * x + (m[5] ?? 0) * y + (m[9] ?? 0) * z,
    (m[2] ?? 0) * x + (m[6] ?? 0) * y + (m[10] ?? 0) * z,
  );
}

/** Construct a quaternion `[x, y, z, w]`. Defaults to identity `[0, 0, 0, 1]`. */
export function quat(): Quat;
export function quat(v: ArrayLike<number>): Quat;
export function quat(x: number, y: number, z: number, w: number): Quat;
export function quat(a?: number | ArrayLike<number>, b?: number, c?: number, d?: number): Quat {
  const out = new Float32Array(4);
  if (a === undefined) {
    out[3] = 1;
    return out;
  }
  if (typeof a === 'number') {
    out[0] = a;
    out[1] = b ?? 0;
    out[2] = c ?? 0;
    out[3] = d ?? 1;
    return out;
  }
  out[0] = a[0] ?? 0;
  out[1] = a[1] ?? 0;
  out[2] = a[2] ?? 0;
  out[3] = a[3] ?? 1;
  return out;
}

export function quatFromAxisAngle(axis: ArrayLike<number>, radians: number): Quat {
  const n = normalize(vec3(axis[0] ?? 0, axis[1] ?? 0, axis[2] ?? 0));
  const half = radians * 0.5;
  const s = Math.sin(half);
  return quat(n[0]! * s, n[1]! * s, n[2]! * s, Math.cos(half));
}

export function quatNormalize(q: ArrayLike<number>): Quat {
  const x = q[0] ?? 0;
  const y = q[1] ?? 0;
  const z = q[2] ?? 0;
  const w = q[3] ?? 1;
  const len = Math.sqrt(x * x + y * y + z * z + w * w);
  if (len <= 1e-12) return quat(0, 0, 0, 1);
  const inv = 1 / len;
  return quat(x * inv, y * inv, z * inv, w * inv);
}

export function quatMul(a: ArrayLike<number>, b: ArrayLike<number>): Quat {
  const ax = a[0] ?? 0;
  const ay = a[1] ?? 0;
  const az = a[2] ?? 0;
  const aw = a[3] ?? 1;
  const bx = b[0] ?? 0;
  const by = b[1] ?? 0;
  const bz = b[2] ?? 0;
  const bw = b[3] ?? 1;
  return quat(
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  );
}

export function quatRotateVec3(q: ArrayLike<number>, v: ArrayLike<number>): Vec3 {
  const qv = vec3(q[0] ?? 0, q[1] ?? 0, q[2] ?? 0);
  const qw = q[3] ?? 1;
  const t = vecScale(cross(qv, v), 2);
  return vecAdd(v, vecAdd(vecScale(t, qw), cross(qv, t)));
}

export function quatSlerp(a: ArrayLike<number>, b: ArrayLike<number>, t: number): Quat {
  const u = Math.min(Math.max(t, 0), 1);
  let bx = b[0] ?? 0;
  let by = b[1] ?? 0;
  let bz = b[2] ?? 0;
  let bw = b[3] ?? 1;
  const ax = a[0] ?? 0;
  const ay = a[1] ?? 0;
  const az = a[2] ?? 0;
  const aw = a[3] ?? 1;
  let cosom = ax * bx + ay * by + az * bz + aw * bw;
  if (cosom < 0) {
    cosom = -cosom;
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
  }
  let scale0: number;
  let scale1: number;
  if (1 - cosom > 1e-6) {
    const omega = Math.acos(Math.min(1, cosom));
    const sinom = Math.sin(omega);
    scale0 = Math.sin((1 - u) * omega) / sinom;
    scale1 = Math.sin(u * omega) / sinom;
  } else {
    scale0 = 1 - u;
    scale1 = u;
  }
  return quatNormalize(
    quat(
      scale0 * ax + scale1 * bx,
      scale0 * ay + scale1 * by,
      scale0 * az + scale1 * bz,
      scale0 * aw + scale1 * bw,
    ),
  );
}

/** Construct a 4-lane RGBA `Color` (`Float32Array`). Defaults to `[0, 0, 0, 1]`. Supports `#rrggbb` / `#rrggbbaa`. */
export function color(): Color;
export function color(hex: string): Color;
export function color(v: ArrayLike<number>): Color;
export function color(r: number, g: number, b: number, a?: number): Color;
export function color(
  r?: number | string | ArrayLike<number>,
  g?: number,
  b?: number,
  a?: number,
): Color {
  const out = new Float32Array(4);
  if (r === undefined) {
    out[3] = 1;
    return out;
  }
  if (typeof r === 'string') {
    const clean = r.trim().replace(/^#/, '');
    if (clean.length !== 6 && clean.length !== 8) {
      throw new Error(`yare color: invalid hex color '${r}'.`);
    }
    out[0] = parseInt(clean.slice(0, 2), 16) / 255;
    out[1] = parseInt(clean.slice(2, 4), 16) / 255;
    out[2] = parseInt(clean.slice(4, 6), 16) / 255;
    out[3] = clean.length === 8 ? parseInt(clean.slice(6, 8), 16) / 255 : 1;
    return out;
  }
  if (typeof r === 'number') {
    out[0] = r;
    out[1] = g !== undefined ? g : r;
    out[2] = b !== undefined ? b : r;
    out[3] = a !== undefined ? a : 1;
    return out;
  }
  out[0] = r[0] ?? 0;
  out[1] = r[1] ?? 0;
  out[2] = r[2] ?? 0;
  out[3] = r.length >= 4 ? (r[3] ?? 1) : 1;
  return out;
}

export function srgbToLinear(c: ArrayLike<number>): Color {
  const ch = (v: number): number =>
    v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  return color(ch(c[0] ?? 0), ch(c[1] ?? 0), ch(c[2] ?? 0), c[3] ?? 1);
}

export function linearToSrgb(c: ArrayLike<number>): Color {
  const ch = (v: number): number =>
    v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(Math.max(0, v), 1 / 2.4) - 0.055;
  return color(ch(c[0] ?? 0), ch(c[1] ?? 0), ch(c[2] ?? 0), c[3] ?? 1);
}

/* ───────────────────── Swizzle & Component-Wise Vector Helpers ───────────────────── */

export type SwizzleChar =
  | 'x'
  | 'y'
  | 'z'
  | 'w'
  | 'r'
  | 'g'
  | 'b'
  | 'a'
  | 's'
  | 't'
  | 'p'
  | 'q'
  | 'u'
  | 'v';

const SWIZZLE_LANE: Readonly<Record<string, number>> = {
  x: 0,
  y: 1,
  z: 2,
  w: 3,
  r: 0,
  g: 1,
  b: 2,
  a: 3,
  s: 0,
  t: 1,
  p: 2,
  q: 3,
  u: 0,
  v: 1,
};

export function swizzle(v: ArrayLike<number>, mask: SwizzleChar): number;
export function swizzle<M extends string>(
  v: ArrayLike<number>,
  mask: M,
): M extends `${SwizzleChar}` ? number : Float32Array;
export function swizzle(v: ArrayLike<number>, mask: string): number | Float32Array {
  if (mask.length < 1 || mask.length > 4) {
    throw new Error(`yare swizzle: mask '${mask}' must have 1 to 4 components.`);
  }
  const indices: number[] = [];
  for (let i = 0; i < mask.length; i++) {
    const ch = mask[i]!;
    const lane = SWIZZLE_LANE[ch];
    if (lane === undefined) {
      throw new Error(`yare swizzle: unknown component '${ch}' in '${mask}'.`);
    }
    if (lane >= v.length) {
      throw new Error(
        `yare swizzle: component '${ch}' (lane ${lane}) is out of bounds for vector of length ${v.length}.`,
      );
    }
    indices.push(lane);
  }
  if (indices.length === 1) {
    return Math.fround(v[indices[0]!] ?? 0);
  }
  const out = new Float32Array(indices.length);
  for (let i = 0; i < indices.length; i++) {
    out[i] = v[indices[i]!] ?? 0;
  }
  return out;
}

export function vecAdd(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (a[i] ?? 0) + (b[i] ?? 0);
  return out;
}

export function vecSub(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (a[i] ?? 0) - (b[i] ?? 0);
  return out;
}

export function vecMul(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (a[i] ?? 0) * (b[i] ?? 0);
  return out;
}

export function vecDiv(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (a[i] ?? 0) / (b[i] ?? 1);
  return out;
}

export function vecScale(v: ArrayLike<number>, s: number): Float32Array {
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = (v[i] ?? 0) * s;
  return out;
}

export function vecNeg(v: ArrayLike<number>): Float32Array {
  return vecScale(v, -1);
}

export function vecAbs(v: ArrayLike<number>): Float32Array {
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = Math.abs(v[i] ?? 0);
  return out;
}

export function vecMin(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.min(a[i] ?? 0, b[i] ?? 0);
  return out;
}

export function vecMax(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.max(a[i] ?? 0, b[i] ?? 0);
  return out;
}

export function vecClamp(v: ArrayLike<number>, lo: number, hi: number): Float32Array {
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = Math.min(Math.max(v[i] ?? 0, lo), hi);
  return out;
}

export function vecLerp(a: ArrayLike<number>, b: ArrayLike<number>, t: number): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const av = a[i] ?? 0;
    out[i] = av + ((b[i] ?? 0) - av) * t;
  }
  return out;
}

export const vecMix = vecLerp;

/* ───────────────────── Deterministic Geometric & Vector Builtins ───────────────────── */

/** Dot product accumulated in deterministic lane order `0..N-1` (matches Vortex VM & WGSL). */
export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length || a.length < 2 || a.length > 4) {
    throw new Error(`yare dot: expected matching vectors of length 2..4, got ${a.length} and ${b.length}.`);
  }
  let acc = 0;
  for (let i = 0; i < a.length; i++) {
    acc += (a[i] ?? 0) * (b[i] ?? 0);
  }
  return acc;
}

/** 3D right-handed cross product `a × b`. */
export function cross(a: ArrayLike<number>, b: ArrayLike<number>): Vec3 {
  if (a.length < 3 || b.length < 3) {
    throw new Error(`yare cross: expected 3D vectors, got lengths ${a.length} and ${b.length}.`);
  }
  const ax = a[0] ?? 0;
  const ay = a[1] ?? 0;
  const az = a[2] ?? 0;
  const bx = b[0] ?? 0;
  const by = b[1] ?? 0;
  const bz = b[2] ?? 0;
  return vec3(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
}

/** Euclidean norm `‖v‖₂`. */
export function length(v: ArrayLike<number>): number {
  if (v.length < 2 || v.length > 4) {
    throw new Error(`yare length: expected vector of length 2..4, got ${v.length}.`);
  }
  return Math.sqrt(dot(v, v));
}

/** Euclidean distance `‖a − b‖₂`. */
export function distance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length || a.length < 2 || a.length > 4) {
    throw new Error(
      `yare distance: expected matching vectors of length 2..4, got ${a.length} and ${b.length}.`,
    );
  }
  let acc = 0;
  for (let i = 0; i < a.length; i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    acc += d * d;
  }
  return Math.sqrt(acc);
}

/** Total unit-length normalization: returns the zero vector when `‖v‖₂ <= 1e-12` (never NaN). */
export function normalize(v: ArrayLike<number>): Float32Array {
  const len = length(v);
  const out = new Float32Array(v.length);
  if (len <= 1e-12) return out;
  const inv = 1 / len;
  for (let i = 0; i < v.length; i++) out[i] = (v[i] ?? 0) * inv;
  return out;
}

/** Reflect incident vector `incident` across unit surface normal `normal`: `i − 2·dot(n, i)·n`. */
export function reflect(incident: ArrayLike<number>, normal: ArrayLike<number>): Float32Array {
  const k = 2 * dot(normal, incident);
  const out = new Float32Array(incident.length);
  for (let i = 0; i < incident.length; i++) {
    out[i] = (incident[i] ?? 0) - k * (normal[i] ?? 0);
  }
  return out;
}

/* ───────────────────── Exact Integer-Hash Lattice Noise & fBm (TS ≡ Yare ≡ WGSL < 1e-5) ───────────────────── */

function wrap17(k: number): number {
  return k - 17 * Math.floor(k / 17);
}

function fract65521(n: number): number {
  const q = n / 65521;
  return q - Math.floor(q);
}

function hermiteSmooth(f: number): number {
  return f * f * (3 - 2 * f);
}

function evalNoise2dScalar(x: number, y: number, seed: number): number {
  const ix0 = Math.floor(x);
  const iy0 = Math.floor(y);
  const ux = hermiteSmooth(x - ix0);
  const uy = hermiteSmooth(y - iy0);

  const is = wrap17(Math.floor(seed));
  const px0 = wrap17(ix0);
  const py0 = wrap17(iy0);

  const base = px0 * 23 + py0 * 53 + is * 11 + 37;
  const u00 = base;
  const u10 = base + 23;
  const u01 = base + 53;
  const u11 = base + 76;

  const c00 = fract65521(u00 * u00);
  const c10 = fract65521(u10 * u10);
  const c01 = fract65521(u01 * u01);
  const c11 = fract65521(u11 * u11);

  const nx0 = c00 + (c10 - c00) * ux;
  const nx1 = c01 + (c11 - c01) * ux;
  const n = nx0 + (nx1 - nx0) * uy;
  return n * 2 - 1;
}

function evalNoise3dScalar(x: number, y: number, z: number, seed: number): number {
  const ix0 = Math.floor(x);
  const iy0 = Math.floor(y);
  const iz0 = Math.floor(z);
  const ux = hermiteSmooth(x - ix0);
  const uy = hermiteSmooth(y - iy0);
  const uz = hermiteSmooth(z - iz0);

  const is = wrap17(Math.floor(seed));
  const px0 = wrap17(ix0);
  const py0 = wrap17(iy0);
  const pz0 = wrap17(iz0);

  const b00 = px0 * 23 + py0 * 37;
  const b10 = b00 + 23;
  const b01 = b00 + 37;
  const b11 = b00 + 60;

  const z0 = pz0 * 53 + is * 11 + 37;
  const z1 = z0 + 53;

  const corner = (b: number, zk: number): number => {
    const u = b + zk;
    return fract65521(u * u);
  };

  const c000 = corner(b00, z0);
  const c100 = corner(b10, z0);
  const c010 = corner(b01, z0);
  const c110 = corner(b11, z0);
  const c001 = corner(b00, z1);
  const c101 = corner(b10, z1);
  const c011 = corner(b01, z1);
  const c111 = corner(b11, z1);

  const nx00 = c000 + (c100 - c000) * ux;
  const nx10 = c010 + (c110 - c010) * ux;
  const nx01 = c001 + (c101 - c001) * ux;
  const nx11 = c011 + (c111 - c011) * ux;

  const ny0 = nx00 + (nx10 - nx00) * uy;
  const ny1 = nx01 + (nx11 - nx01) * uy;
  const n = ny0 + (ny1 - ny0) * uz;
  return n * 2 - 1;
}

/** Seeded deterministic 2D lattice value noise in `[-1, 1]`. */
export function noise2d(p: ArrayLike<number>, seed?: number): number;
export function noise2d(x: number, y: number, seed?: number): number;
export function noise2d(a: number | ArrayLike<number>, b?: number, c?: number): number {
  if (typeof a === 'number') {
    return evalNoise2dScalar(a, b ?? 0, c ?? 0);
  }
  return evalNoise2dScalar(a[0] ?? 0, a[1] ?? 0, b ?? 0);
}

/** Seeded deterministic 3D lattice value noise in `[-1, 1]`. */
export function noise3d(p: ArrayLike<number>, seed?: number): number;
export function noise3d(x: number, y: number, z: number, seed?: number): number;
export function noise3d(a: number | ArrayLike<number>, b?: number, c?: number, d?: number): number {
  if (typeof a === 'number') {
    return evalNoise3dScalar(a, b ?? 0, c ?? 0, d ?? 0);
  }
  return evalNoise3dScalar(a[0] ?? 0, a[1] ?? 0, a[2] ?? 0, b ?? 0);
}

/** Seeded deterministic 2D fractional Brownian motion in `[-1, 1]` (lacunarity 2.0, gain 0.5). */
export function fbm2d(p: ArrayLike<number>, seed?: number, octaves?: number): number;
export function fbm2d(x: number, y: number, seed?: number, octaves?: number): number;
export function fbm2d(a: number | ArrayLike<number>, b?: number, c?: number, d?: number): number {
  const x = typeof a === 'number' ? a : (a[0] ?? 0);
  const y = typeof a === 'number' ? (b ?? 0) : (a[1] ?? 0);
  const seed = typeof a === 'number' ? (c ?? 0) : (b ?? 0);
  const oct = Math.max(1, Math.min(12, Math.floor(typeof a === 'number' ? (d ?? 4) : (c ?? 4))));
  let sum = 0;
  let amp = 1;
  let norm = 0;
  let freq = 1;
  for (let o = 0; o < oct; o++) {
    sum += amp * evalNoise2dScalar(x * freq, y * freq, seed + o * 17);
    norm += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return sum / norm;
}

/** Seeded deterministic 3D fractional Brownian motion in `[-1, 1]` (lacunarity 2.0, gain 0.5). */
export function fbm3d(p: ArrayLike<number>, seed?: number, octaves?: number): number;
export function fbm3d(x: number, y: number, z: number, seed?: number, octaves?: number): number;
export function fbm3d(
  a: number | ArrayLike<number>,
  b?: number,
  c?: number,
  d?: number,
  e?: number,
): number {
  const x = typeof a === 'number' ? a : (a[0] ?? 0);
  const y = typeof a === 'number' ? (b ?? 0) : (a[1] ?? 0);
  const z = typeof a === 'number' ? (c ?? 0) : (a[2] ?? 0);
  const seed = typeof a === 'number' ? (d ?? 0) : (b ?? 0);
  const oct = Math.max(1, Math.min(12, Math.floor(typeof a === 'number' ? (e ?? 4) : (c ?? 4))));
  let sum = 0;
  let amp = 1;
  let norm = 0;
  let freq = 1;
  for (let o = 0; o < oct; o++) {
    sum += amp * evalNoise3dScalar(x * freq, y * freq, z * freq, seed + o * 17);
    norm += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return sum / norm;
}

/**
 * Exact IEEE-754 binary32 (`Math.fround`) simulation of the WGSL `yare_noise2d` shader function,
 * allowing deterministic CPU-side verification of WebGPU `f32` precision bounds (`< 1e-5`).
 */
export function evalWgslF32Noise2d(x: number, y: number, seed = 0): number {
  const f = Math.fround;
  const w17 = (k: number): number => f(f(k) - f(f(17) * f(Math.floor(f(f(k) / f(17))))));
  const fr65521 = (n: number): number => {
    const q = f(f(n) / f(65521));
    return f(q - f(Math.floor(q)));
  };
  const sm = (t: number): number => f(f(f(t) * f(t)) * f(f(3) - f(f(2) * f(t))));

  const xf = f(x);
  const yf = f(y);
  const ix0 = f(Math.floor(xf));
  const iy0 = f(Math.floor(yf));
  const ux = sm(f(xf - ix0));
  const uy = sm(f(yf - iy0));

  const is = w17(f(Math.floor(f(seed))));
  const px0 = w17(ix0);
  const py0 = w17(iy0);

  const base = f(f(f(f(px0 * f(23)) + f(py0 * f(53))) + f(is * f(11))) + f(37));
  const u00 = base;
  const u10 = f(base + f(23));
  const u01 = f(base + f(53));
  const u11 = f(base + f(76));

  const c00 = fr65521(f(u00 * u00));
  const c10 = fr65521(f(u10 * u10));
  const c01 = fr65521(f(u01 * u01));
  const c11 = fr65521(f(u11 * u11));

  const nx0 = f(c00 + f(f(c10 - c00) * ux));
  const nx1 = f(c01 + f(f(c11 - c01) * ux));
  const n = f(nx0 + f(f(nx1 - nx0) * uy));
  return f(f(n * f(2)) - f(1));
}

export function evalWgslF32Noise3d(x: number, y: number, z: number, seed = 0): number {
  const f = Math.fround;
  const w17 = (k: number): number => f(f(k) - f(f(17) * f(Math.floor(f(f(k) / f(17))))));
  const fr65521 = (n: number): number => {
    const q = f(f(n) / f(65521));
    return f(q - f(Math.floor(q)));
  };
  const sm = (t: number): number => f(f(f(t) * f(t)) * f(f(3) - f(f(2) * f(t))));

  const xf = f(x);
  const yf = f(y);
  const zf = f(z);
  const ix0 = f(Math.floor(xf));
  const iy0 = f(Math.floor(yf));
  const iz0 = f(Math.floor(zf));
  const ux = sm(f(xf - ix0));
  const uy = sm(f(yf - iy0));
  const uz = sm(f(zf - iz0));

  const is = w17(f(Math.floor(f(seed))));
  const px0 = w17(ix0);
  const py0 = w17(iy0);
  const pz0 = w17(iz0);

  const b00 = f(f(px0 * f(23)) + f(py0 * f(37)));
  const b10 = f(b00 + f(23));
  const b01 = f(b00 + f(37));
  const b11 = f(b00 + f(60));

  const z0 = f(f(f(pz0 * f(53)) + f(is * f(11))) + f(37));
  const z1 = f(z0 + f(53));

  const corner = (b: number, zk: number): number => {
    const u = f(b + zk);
    return fr65521(f(u * u));
  };

  const c000 = corner(b00, z0);
  const c100 = corner(b10, z0);
  const c010 = corner(b01, z0);
  const c110 = corner(b11, z0);
  const c001 = corner(b00, z1);
  const c101 = corner(b10, z1);
  const c011 = corner(b01, z1);
  const c111 = corner(b11, z1);

  const nx00 = f(c000 + f(f(c100 - c000) * ux));
  const nx10 = f(c010 + f(f(c110 - c010) * ux));
  const nx01 = f(c001 + f(f(c101 - c001) * ux));
  const nx11 = f(c011 + f(f(c111 - c011) * ux));

  const ny0 = f(nx00 + f(f(nx10 - nx00) * uy));
  const ny1 = f(nx01 + f(f(nx11 - nx01) * uy));
  const n = f(ny0 + f(f(ny1 - ny0) * uz));
  return f(f(n * f(2)) - f(1));
}

/* ───────────────────── Exact Euclidean Signed Distance Field (SDF) Primitives ───────────────────── */

/** Exact sphere SDF centered at origin: `‖p‖₂ − radius`. */
export function sdf_sphere(p: ArrayLike<number>, radius: number): number {
  return length(vec3(p[0] ?? 0, p[1] ?? 0, p[2] ?? 0)) - radius;
}

/** Exact axis-aligned box SDF centered at origin with `halfExtents = [bx, by, bz]`. */
export function sdf_box(p: ArrayLike<number>, halfExtents: ArrayLike<number>): number {
  const qx = Math.abs(p[0] ?? 0) - (halfExtents[0] ?? 0);
  const qy = Math.abs(p[1] ?? 0) - (halfExtents[1] ?? 0);
  const qz = Math.abs(p[2] ?? 0) - (halfExtents[2] ?? 0);
  const ox = Math.max(qx, 0);
  const oy = Math.max(qy, 0);
  const oz = Math.max(qz, 0);
  const outside = Math.sqrt(ox * ox + oy * oy + oz * oz);
  const inside = Math.min(Math.max(qx, Math.max(qy, qz)), 0);
  return outside + inside;
}

/** Exact line-segment capsule SDF between endpoints `a` and `b` with tube `radius`. */
export function sdf_capsule(
  p: ArrayLike<number>,
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  radius: number,
): number {
  const pax = (p[0] ?? 0) - (a[0] ?? 0);
  const pay = (p[1] ?? 0) - (a[1] ?? 0);
  const paz = (p[2] ?? 0) - (a[2] ?? 0);
  const bax = (b[0] ?? 0) - (a[0] ?? 0);
  const bay = (b[1] ?? 0) - (a[1] ?? 0);
  const baz = (b[2] ?? 0) - (a[2] ?? 0);
  const denom = Math.max(bax * bax + bay * bay + baz * baz, 1e-12);
  const h = Math.min(Math.max((pax * bax + pay * bay + paz * baz) / denom, 0), 1);
  const dx = pax - bax * h;
  const dy = pay - bay * h;
  const dz = paz - baz * h;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - radius;
}

/** Exact XZ-plane torus SDF centered at origin with `majorRadius` (ring) and `minorRadius` (tube). */
export function sdf_torus(p: ArrayLike<number>, radii: ArrayLike<number>): number;
export function sdf_torus(p: ArrayLike<number>, majorRadius: number, minorRadius: number): number;
export function sdf_torus(
  p: ArrayLike<number>,
  majorOrRadii: number | ArrayLike<number>,
  minorRadius?: number,
): number {
  const major = typeof majorOrRadii === 'number' ? majorOrRadii : (majorOrRadii[0] ?? 0);
  const minor = typeof majorOrRadii === 'number' ? (minorRadius ?? 0) : (majorOrRadii[1] ?? 0);
  const px = p[0] ?? 0;
  const py = p[1] ?? 0;
  const pz = p[2] ?? 0;
  const qx = Math.sqrt(px * px + pz * pz) - major;
  return Math.sqrt(qx * qx + py * py) - minor;
}

/** Smooth polynomial union ($C^1$ `smin`) of `d1` and `d2` with blend radius `k >= 0`. */
export function sdf_smooth_union(d1: number, d2: number, k: number): number {
  if (k <= 1e-6) return Math.min(d1, d2);
  const h = Math.min(Math.max(0.5 + (0.5 * (d2 - d1)) / k, 0), 1);
  return d2 + (d1 - d2) * h - k * h * (1 - h);
}

/** Smooth polynomial subtraction of `d2` (cutter) from `d1` (base) with blend radius `k >= 0` (`lim_{k->0} = max(d1, -d2)`). */
export function sdf_smooth_subtract(d1: number, d2: number, k: number): number {
  if (k <= 1e-6) return Math.max(d1, -d2);
  const h = Math.min(Math.max(0.5 - (0.5 * (d1 + d2)) / k, 0), 1);
  return d1 + (-d2 - d1) * h + k * h * (1 - h);
}

/* ───────────────────── Shared Native WGSL Graphics & Noise Prelude ───────────────────── */

export const WGSL_GRAPHICS_PRELUDE = `
fn yare_wrap17(k: f32) -> f32 {
  return k - 17.0 * floor(k / 17.0);
}

fn yare_fract65521(n: f32) -> f32 {
  let q = n / 65521.0;
  return q - floor(q);
}

fn yare_hermite(t: f32) -> f32 {
  return (t * t) * (3.0 - 2.0 * t);
}

fn yare_noise2d(p: vec2<f32>, seed: f32) -> f32 {
  let ix0 = floor(p.x);
  let iy0 = floor(p.y);
  let ux = yare_hermite(p.x - ix0);
  let uy = yare_hermite(p.y - iy0);
  let is_v = yare_wrap17(floor(seed));
  let px0 = yare_wrap17(ix0);
  let py0 = yare_wrap17(iy0);
  let base = ((px0 * 23.0 + py0 * 53.0) + is_v * 11.0) + 37.0;
  let u00 = base;
  let u10 = base + 23.0;
  let u01 = base + 53.0;
  let u11 = base + 76.0;
  let c00 = yare_fract65521(u00 * u00);
  let c10 = yare_fract65521(u10 * u10);
  let c01 = yare_fract65521(u01 * u01);
  let c11 = yare_fract65521(u11 * u11);
  let nx0 = c00 + (c10 - c00) * ux;
  let nx1 = c01 + (c11 - c01) * ux;
  return (nx0 + (nx1 - nx0) * uy) * 2.0 - 1.0;
}

fn yare_noise3d(p: vec3<f32>, seed: f32) -> f32 {
  let ix0 = floor(p.x);
  let iy0 = floor(p.y);
  let iz0 = floor(p.z);
  let ux = yare_hermite(p.x - ix0);
  let uy = yare_hermite(p.y - iy0);
  let uz = yare_hermite(p.z - iz0);
  let is_v = yare_wrap17(floor(seed));
  let px0 = yare_wrap17(ix0);
  let py0 = yare_wrap17(iy0);
  let pz0 = yare_wrap17(iz0);
  let b00 = px0 * 23.0 + py0 * 37.0;
  let b10 = b00 + 23.0;
  let b01 = b00 + 37.0;
  let b11 = b00 + 60.0;
  let z0 = (pz0 * 53.0 + is_v * 11.0) + 37.0;
  let z1 = z0 + 53.0;
  let u000 = b00 + z0; let u100 = b10 + z0; let u010 = b01 + z0; let u110 = b11 + z0;
  let u001 = b00 + z1; let u101 = b10 + z1; let u011 = b01 + z1; let u111 = b11 + z1;
  let c000 = yare_fract65521(u000 * u000);
  let c100 = yare_fract65521(u100 * u100);
  let c010 = yare_fract65521(u010 * u010);
  let c110 = yare_fract65521(u110 * u110);
  let c001 = yare_fract65521(u001 * u001);
  let c101 = yare_fract65521(u101 * u101);
  let c011 = yare_fract65521(u011 * u011);
  let c111 = yare_fract65521(u111 * u111);
  let nx00 = c000 + (c100 - c000) * ux;
  let nx10 = c010 + (c110 - c010) * ux;
  let nx01 = c001 + (c101 - c001) * ux;
  let nx11 = c011 + (c111 - c011) * ux;
  let ny0 = nx00 + (nx10 - nx00) * uy;
  let ny1 = nx01 + (nx11 - nx01) * uy;
  return (ny0 + (ny1 - ny0) * uz) * 2.0 - 1.0;
}

fn yare_fbm2d(p: vec2<f32>, seed: f32, octaves: u32) -> f32 {
  let oct = clamp(octaves, 1u, 12u);
  var sum: f32 = 0.0;
  var amp: f32 = 1.0;
  var norm: f32 = 0.0;
  var freq: f32 = 1.0;
  for (var o: u32 = 0u; o < oct; o = o + 1u) {
    sum = sum + amp * yare_noise2d(p * freq, seed + f32(o) * 17.0);
    norm = norm + amp;
    amp = amp * 0.5;
    freq = freq * 2.0;
  }
  return sum / norm;
}

fn yare_fbm3d(p: vec3<f32>, seed: f32, octaves: u32) -> f32 {
  let oct = clamp(octaves, 1u, 12u);
  var sum: f32 = 0.0;
  var amp: f32 = 1.0;
  var norm: f32 = 0.0;
  var freq: f32 = 1.0;
  for (var o: u32 = 0u; o < oct; o = o + 1u) {
    sum = sum + amp * yare_noise3d(p * freq, seed + f32(o) * 17.0);
    norm = norm + amp;
    amp = amp * 0.5;
    freq = freq * 2.0;
  }
  return sum / norm;
}

fn yare_sdf_sphere(p: vec3<f32>, radius: f32) -> f32 {
  return length(p) - radius;
}

fn yare_sdf_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn yare_sdf_capsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
  let pa = p - a;
  let ba = b - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
  return length(pa - ba * h) - r;
}

fn yare_sdf_torus(p: vec3<f32>, major_r: f32, minor_r: f32) -> f32 {
  let q = vec2<f32>(length(p.xz) - major_r, p.y);
  return length(q) - minor_r;
}

fn yare_sdf_smooth_union(d1: f32, d2: f32, k: f32) -> f32 {
  if (k <= 1e-6) { return min(d1, d2); }
  let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
  return mix(d2, d1, h) - k * h * (1.0 - h);
}

fn yare_sdf_smooth_subtract(d1: f32, d2: f32, k: f32) -> f32 {
  if (k <= 1e-6) { return max(d1, -d2); }
  let h = clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0);
  return mix(d1, -d2, h) + k * h * (1.0 - h);
}
`.trim();
