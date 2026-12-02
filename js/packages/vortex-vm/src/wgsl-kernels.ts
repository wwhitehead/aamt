// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The WGSL source, generated per precision.
 *
 * Kept as a function rather than two `.wgsl` files because the two differ in exactly
 * one token — the scalar type — and a divergent pair of hand-maintained files is how
 * they come to differ in something else. The signature is identical, the group
 * layout is identical, and only the numbers they compute are allowed to differ.
 *
 * ## Why this is `f32` on the target hardware
 *
 * `shader-f64` is not offered by Apple Silicon adapters, and an `f64` shader fails
 * to compile there outright. So the kernel that actually runs is `f32`, and the ISA's
 * `f64` reference is reached with ~1e-7 absolute error — enough to agree on every
 * greedy token, nowhere near enough to claim `Object.is`.
 */

/** The one place the two precisions differ. */
export type Precision = 'f64' | 'f32';

const scalar = (p: Precision): string => (p === 'f64' ? 'f64' : 'f32');

/**
 * `FR_DIST` — Fisher–Rao distance over the 4 TERA axes.
 *
 * `sqrt(Σ_axis (a − b)²)`, accumulated in **axis order 0,1,2,3**. That order is not
 * incidental: IEEE-754 addition is not associative, so reassociating changes the
 * answer, and the scalar reference in `alu.ts` accumulates in this order. A kernel
 * that reassociates is still correct and still fails parity, which is why the order
 * is written out literally rather than left to a `for` loop a compiler may reorder.
 *
 * `let i = gid.x` and the bounds check rather than a `for` over the workgroup: one
 * row per invocation, so the early `return` is safe **because there is no barrier in
 * this kernel**. The preflight gate checks barrier-plus-return together for exactly
 * this reason — a return is only a hazard where a barrier has to be reached
 * afterwards.
 */
export function frDistWGSL(p: Precision = 'f32'): string {
  const T = scalar(p);
  return `// FR_DIST — Fisher–Rao distance over 4 TERA axes.
// Generated for ${T}; see src/wgsl-kernels.ts for why the two precisions exist.
@group(0) @binding(0) var<storage, read> a: array<${T}>;
@group(0) @binding(1) var<storage, read> b: array<${T}>;
@group(0) @binding(2) var<storage, read_write> out: array<${T}>;

@compute @workgroup_size(64)
fn fr_dist(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  // Bound against the OUTPUT, not the input. The 'a' buffer is the whole
  // 4n-element array while 'out' is n elements, so arrayLength(&a) / 4u bounds to
  // n/4 rows: the upper three quarters are never written and read back as whatever
  // was in the buffer. A real bug, found by the gate on hardware rather than by
  // review — the unwritten tail is invisible to a test that only checks row 0.
  let n = arrayLength(&out);
  if (i >= n) { return; }
  var acc: ${T} = 0.0;
  // Axis order is load-bearing: the scalar reference sums in this order and
  // IEEE-754 addition is not associative.
  acc = acc + (a[i * 4u + 0u] - b[i * 4u + 0u]) * (a[i * 4u + 0u] - b[i * 4u + 0u]);
  acc = acc + (a[i * 4u + 1u] - b[i * 4u + 1u]) * (a[i * 4u + 1u] - b[i * 4u + 1u]);
  acc = acc + (a[i * 4u + 2u] - b[i * 4u + 2u]) * (a[i * 4u + 2u] - b[i * 4u + 2u]);
  acc = acc + (a[i * 4u + 3u] - b[i * 4u + 3u]) * (a[i * 4u + 3u] - b[i * 4u + 3u]);
  out[i] = sqrt(acc);
}
`;
}

/** The entry points each generated module exports. */
export const FR_DIST_ENTRY = 'fr_dist';
