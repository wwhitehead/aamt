/**
 * Vortex VM — the SIMD datapath.
 *
 * The θ-native geometry ops of the ISA, expressed over a **population** of
 * registers rather than one at a time. This is the CPU-side twin of what the
 * WGSL backend does on a GPU, and it exists to answer one question with a number
 * instead of an argument: *is the register file worth vectorising, and by how
 * much?*
 *
 * ## The register file IS the linear memory
 *
 * There is no copy step. `memory` is exported, the register file is written into
 * it once, and the kernels read and write it in place. With
 * `Cross-Origin-Embedder-Policy: require-corp` on the shell that memory can be a
 * `SharedArrayBuffer` backing store shared with a worker pool — which is what
 * turns "N registers" from a loop over copies into one object several threads
 * advance at once.
 *
 * ## Layout — structure of arrays, per axis
 *
 * ```
 *   theta0 .. theta3 : n × f64    the four angle lanes, one array per axis
 *   v0     .. v3     : n × f64    the four probability lanes
 *   kappa            : n × f64    cached conservation constant
 *   out              : n × f64    kernel results
 * ```
 *
 * One contiguous array **per axis**, not one interleaved record per register.
 * That is the layout that makes the Fisher–Rao reduction vectorise:
 *
 * ```
 *   for i in 0..n step 2:                 // two registers per v128
 *     d0 = θ0[i..] − o0[i..];  d0 = d0·d0
 *     d1 = θ1[i..] − o1[i..];  d1 = d1·d1
 *     d2 = θ2[i..] − o2[i..];  d2 = d2·d2
 *     d3 = θ3[i..] − o3[i..];  d3 = d3·d3
 *     acc = d0 + d1;  acc = acc + d2;  acc = acc + d3
 * ```
 *
 * Four `v128` ops per **two** registers, where an interleaved layout would need
 * a lane shuffle per register and would end up scalar at the reduction anyway —
 * the four axes of one register live in two halves of a `f64x2`, so an
 * axis-per-array layout is the only one where the reduction stays in vector code.
 * The per-axis arrangement costs four base pointers instead of one; that is the
 * trade, and it is the trade that wins.
 *
 * ## Bit-exactness is a constraint here, not a happy accident
 *
 * `acc = d0 + d1; acc = acc + d2; acc = acc + d3` is one instruction longer than
 * the reassociated tree `(d0+d1) + (d2+d3)`. It is written the long way because
 * **IEEE-754 addition is not associative** and the scalar reference sums in axis
 * order.
 *
 * That costs an instruction and buys **bit-identical output**, which
 * `test/simd.test.ts` asserts with `Object.is` rather than a tolerance. The
 * reason is that this datapath is destined to be trusted with a world hash, and a
 * kernel that is right to 1e-16 is not the same function as one that is right to
 * 1e-16 *the same way twice*.
 *
 * The only scalar anywhere is `sqrt`, and IEEE-754 requires `sqrt` to be
 * correctly rounded — so it is bit-identical by specification.
 *
 * ## Every kernel takes an explicit base
 *
 * `fr_sq_batch`, `geodesic_batch`, `ri_batch` and `meji_batch` each take a `base`
 * register index in addition to the count. It is neither optional nor defaulted,
 * because a kernel that always reads from register 0 makes a tiled sweep
 * re-process the same prefix `tiles` times — which yields a plausible-looking
 * benchmark and no residency whatsoever. That mistake was made here, and it was
 * caught by asking what the tiled numbers actually *computed* rather than by
 * reading them.
 *
 * ## What is deliberately absent
 *
 * No transcendentals. `entropy`, `chiralMargin` and `kappaProj` all need a
 * logarithm and WASM has no vectorised log; a table would be a *different*
 * function from `Math.log`, and the ISA's `Transcendentals` port exists to keep
 * that decision explicit and swappable. Those ops stay on the scalar reference
 * until a port is chosen and proved against `TRANSCENDENTAL_FIXTURES`.
 *
 * That is the same reason `RI` and `MEJI_IDX` are in here and `ENTROPY` is not,
 * and it is a property of the mathematics rather than of the toolchain.
 */

#include <wasm_simd128.h>
#include <stdint.h>

/* Bytes per axis per population: 8 bytes × n. */
#define AXIS_STRIDE(n) ((n) * 8u)

__attribute__((export_name("axis_stride"))) uint32_t axis_stride(uint32_t n) { return AXIS_STRIDE(n); }

/*
 * Byte offsets of every region. All are 8-byte aligned; `out` is additionally
 * 16-byte aligned because the kernels store `v128` results into it.
 *
 * The JS loader asserts each of these against its own arithmetic, so a layout
 * change made in one place only fails at instantiation rather than producing
 * plausible garbage.
 */
#define OFF0 0u
#define OFF1(n) (OFF0 + AXIS_STRIDE(n))
#define OFF2(n) (OFF1(n) + AXIS_STRIDE(n))
#define OFF3(n) (OFF2(n) + AXIS_STRIDE(n))
#define OFF_V0(n) (OFF3(n) + AXIS_STRIDE(n))
#define OFF_V1(n) (OFF_V0(n) + AXIS_STRIDE(n))
#define OFF_V2(n) (OFF_V1(n) + AXIS_STRIDE(n))
#define OFF_V3(n) (OFF_V2(n) + AXIS_STRIDE(n))
#define OFF_KAPPA(n) (OFF_V3(n) + AXIS_STRIDE(n))
#define OFF_OUT(n) (OFF_KAPPA(n) + AXIS_STRIDE(n))
/*
 * The `b` side of a pairwise kernel, resident.
 *
 * It has to live in the module's own memory, not in a host-side array. A
 * `Float64Array` the loader holds has its own address space; passing its
 * byteOffset as a wasm pointer addresses *the module's* memory at that offset,
 * which for a scratch buffer happens to collide with the resident `theta`
 * region — so the kernel reads `a` back as `b` and returns a distance of exactly
 * zero. Silent, plausible, and wrong. Both sides are therefore resident, which
 * also means a worker can see the `b` population too.
 */
#define OFF_B0(n) (OFF_OUT(n) + AXIS_STRIDE(n))
#define OFF_B1(n) (OFF_B0(n) + AXIS_STRIDE(n))
#define OFF_B2(n) (OFF_B1(n) + AXIS_STRIDE(n))
#define OFF_B3(n) (OFF_B2(n) + AXIS_STRIDE(n))

__attribute__((export_name("off_theta0"))) uint32_t off_theta0(uint32_t n) { return OFF0; }
__attribute__((export_name("off_theta3"))) uint32_t off_theta3(uint32_t n) { return OFF3(n); }
__attribute__((export_name("off_v0"))) uint32_t off_v0(uint32_t n) { return OFF_V0(n); }
__attribute__((export_name("off_v3"))) uint32_t off_v3(uint32_t n) { return OFF_V3(n); }
__attribute__((export_name("off_kappa"))) uint32_t off_kappa(uint32_t n) { return OFF_KAPPA(n); }
__attribute__((export_name("off_out"))) uint32_t off_out(uint32_t n) { return OFF_OUT(n); }
__attribute__((export_name("off_b0"))) uint32_t off_b0(uint32_t n) { return OFF_B0(n); }
__attribute__((export_name("off_b3"))) uint32_t off_b3(uint32_t n) { return OFF_B3(n); }

/** Total bytes the register file needs for `n` registers. */
__attribute__((export_name("footprint")))
uint32_t footprint(uint32_t n) { return OFF_B3(n) + AXIS_STRIDE(n); }

/* ── θ-native geometry ──────────────────────────────────────────────────── */

/*
 * `d_FR(a, b) = sqrt(Σ_d (θ_d(a) − θ_d(b))²)`, unsquared, for every register.
 *
 * The square root is applied by the caller in a second pass so the reduction
 * stays in vector code; this function writes the sums. Axis order preserved —
 * see the header comment.
 */
__attribute__((export_name("fr_sq_batch")))
void fr_sq_batch(const double* __restrict a0, const double* __restrict a1, const double* __restrict a2, const double* __restrict a3,
                 const double* __restrict b0, const double* __restrict b1, const double* __restrict b2, const double* __restrict b3,
                 double* __restrict out, uint32_t base, uint32_t n) {
  for (uint32_t i = 0; i < n; i += 2) {
    const v128_t d0 = wasm_f64x2_sub(wasm_v128_load(a0 + base + i), wasm_v128_load(b0 + base + i));
    const v128_t d1 = wasm_f64x2_sub(wasm_v128_load(a1 + base + i), wasm_v128_load(b1 + base + i));
    const v128_t d2 = wasm_f64x2_sub(wasm_v128_load(a2 + base + i), wasm_v128_load(b2 + base + i));
    const v128_t d3 = wasm_f64x2_sub(wasm_v128_load(a3 + base + i), wasm_v128_load(b3 + base + i));
    v128_t acc = wasm_f64x2_mul(d0, d0);
    acc = wasm_f64x2_add(acc, wasm_f64x2_mul(d1, d1));
    acc = wasm_f64x2_add(acc, wasm_f64x2_mul(d2, d2));
    acc = wasm_f64x2_add(acc, wasm_f64x2_mul(d3, d3));
    wasm_v128_store(out + base + i, acc);
  }
}

/** `geodesic(a, b, t) = θ + t·(θ_b − θ_a)` per axis, for every register. */
__attribute__((export_name("geodesic_batch")))
void geodesic_batch(const double* __restrict a0, const double* __restrict a1, const double* __restrict a2, const double* __restrict a3,
                    const double* __restrict b0, const double* __restrict b1, const double* __restrict b2, const double* __restrict b3,
                    double* __restrict o0, double* __restrict o1, double* __restrict o2, double* __restrict o3,
                    uint32_t base, uint32_t n, double t) {
  const v128_t vt = wasm_f64x2_splat(t);
  for (uint32_t i = 0; i < n; i += 2) {
    wasm_v128_store(o0 + base + i, wasm_f64x2_add(wasm_v128_load(a0 + base + i), wasm_f64x2_mul(vt, wasm_f64x2_sub(wasm_v128_load(b0 + base + i), wasm_v128_load(a0 + base + i)))));
    wasm_v128_store(o1 + base + i, wasm_f64x2_add(wasm_v128_load(a1 + base + i), wasm_f64x2_mul(vt, wasm_f64x2_sub(wasm_v128_load(b1 + base + i), wasm_v128_load(a1 + base + i)))));
    wasm_v128_store(o2 + base + i, wasm_f64x2_add(wasm_v128_load(a2 + base + i), wasm_f64x2_mul(vt, wasm_f64x2_sub(wasm_v128_load(b2 + base + i), wasm_v128_load(a2 + base + i)))));
    wasm_v128_store(o3 + base + i, wasm_f64x2_add(wasm_v128_load(a3 + base + i), wasm_f64x2_mul(vt, wasm_f64x2_sub(wasm_v128_load(b3 + base + i), wasm_v128_load(a3 + base + i)))));
  }
}

/* ── v-native per-axis readouts ─────────────────────────────────────────── */

/*
 * `RI = Π_d max(v_d, 1 − v_d)`.
 *
 * As `Π_d (1 + |2·v_d − 1|)·½`. `max(a,b) = (a+b+|a−b|)/2` is exact in IEEE-754
 * for finite inputs, and `a+b == 1` for `a = v`, `b = 1−v`, which collapses the
 * identity to `(1+|2v−1|)/2`. The scaling by ½ is exact because it is a power of
 * two, so the whole rewrite is bit-identical to the scalar `Math.max` while
 * costing one `f64x2_abs` per axis instead of four comparisons.
 *
 * **The sign is load-bearing and was wrong on the first attempt.** `(1 − |2v−1|)/2`
 * is the *complementary* quantity — it returns `min(v, 1−v)`, which is 0.1 for
 * `v = 0.9` where `RI` needs 0.9. It fails by a factor, not by an epsilon, and it
 * still passes any tolerance that was not written with this specific case in
 * mind. The parity test caught it.
 */
__attribute__((export_name("ri_batch")))
void ri_batch(const double* __restrict v0, const double* __restrict v1, const double* __restrict v2, const double* __restrict v3,
              double* __restrict out, uint32_t base, uint32_t n) {
  const v128_t one = wasm_f64x2_splat(1.0);
  const v128_t two = wasm_f64x2_splat(2.0);
  const v128_t half = wasm_f64x2_splat(0.5);
  for (uint32_t i = 0; i < n; i += 2) {
    const v128_t m0 = wasm_f64x2_abs(wasm_f64x2_sub(wasm_f64x2_mul(wasm_v128_load(v0 + base + i), two), one));
    const v128_t m1 = wasm_f64x2_abs(wasm_f64x2_sub(wasm_f64x2_mul(wasm_v128_load(v1 + base + i), two), one));
    const v128_t m2 = wasm_f64x2_abs(wasm_f64x2_sub(wasm_f64x2_mul(wasm_v128_load(v2 + base + i), two), one));
    const v128_t m3 = wasm_f64x2_abs(wasm_f64x2_sub(wasm_f64x2_mul(wasm_v128_load(v3 + base + i), two), one));
    v128_t acc = wasm_f64x2_mul(wasm_f64x2_add(one, m0), half);
    acc = wasm_f64x2_mul(acc, wasm_f64x2_mul(wasm_f64x2_add(one, m1), half));
    acc = wasm_f64x2_mul(acc, wasm_f64x2_mul(wasm_f64x2_add(one, m2), half));
    acc = wasm_f64x2_mul(acc, wasm_f64x2_mul(wasm_f64x2_add(one, m3), half));
    wasm_v128_store(out + base + i, acc);
  }
}

/*
 * The Meji cell index per register, `k = 8b₀ + 4b₁ + 2b₂ + b₃`.
 *
 * `f64x2.ge` yields a 2-bit mask per `v128`, so four axes × two registers
 * collapse into four integer bitmasks and four shifts. Branchless, which is the
 * point: a gate over a population must not diverge per lane.
 *
 * The `≥ ½` rule is the ISA's `Ox` tie-break — the boundary is closed on the
 * upper side, so a fully neutral register lands on cell 15 rather than cell 0.
 */
__attribute__((export_name("meji_batch")))
void meji_batch(const double* __restrict v0, const double* __restrict v1, const double* __restrict v2, const double* __restrict v3,
                uint32_t* __restrict out, uint32_t base, uint32_t n) {
  const v128_t half = wasm_f64x2_splat(0.5);
  for (uint32_t i = 0; i < n; i += 2) {
    const uint32_t b0 = (uint32_t)wasm_i64x2_bitmask(wasm_f64x2_ge(wasm_v128_load(v0 + base + i), half));
    const uint32_t b1 = (uint32_t)wasm_i64x2_bitmask(wasm_f64x2_ge(wasm_v128_load(v1 + base + i), half));
    const uint32_t b2 = (uint32_t)wasm_i64x2_bitmask(wasm_f64x2_ge(wasm_v128_load(v2 + base + i), half));
    const uint32_t b3 = (uint32_t)wasm_i64x2_bitmask(wasm_f64x2_ge(wasm_v128_load(v3 + base + i), half));
    out[base + i] = ((b0 & 1u) << 3) | ((b1 & 1u) << 2) | ((b2 & 1u) << 1) | (b3 & 1u);
    if (i + 1 < n) {
      out[base + i + 1] = (((b0 >> 1) & 1u) << 3) | (((b1 >> 1) & 1u) << 2) | (((b2 >> 1) & 1u) << 1) | ((b3 >> 1) & 1u);
    }
  }
}

/* ── population bookkeeping ─────────────────────────────────────────────── */

/** Fill `n` identical registers — the replay and benchmark harness. */
__attribute__((export_name("broadcast_axis")))
void broadcast_axis(double* p, uint32_t n, double value) {
  const v128_t r = wasm_f64x2_splat(value);
  for (uint32_t i = 0; i < n; i += 2) wasm_v128_store(p + i, r);
}
