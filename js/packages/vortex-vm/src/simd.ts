// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — the SIMD binding.
 *
 * Binds the compiled `v128` datapath to the ISA's register file, and is the
 * proof that the register file is a **specification** rather than a description
 * of one TypeScript implementation: a kernel written against the layout, in
 * another language, on another execution model, produces **bit-identical**
 * results to the scalar reference.
 *
 * ## What this establishes
 *
 * `test/simd.test.ts` asserts `Object.is` equality against `src/alu.ts` — not a
 * tolerance. That is only possible because of two decisions in `kernel.c`:
 *
 * - The kernels sum in **axis order**, matching the scalar reference, even though
 *   a `v128` kernel is free to reassociate. IEEE-754 addition is not associative,
 *   so reassociating would change the answer in the last bits.
 * - There are **no transcendentals**. Every operation is add, subtract, multiply,
 *   compare or `sqrt`, all of which IEEE-754 pins exactly, `sqrt` by requiring
 *   correct rounding.
 *
 * So this is not "the SIMD path agrees to 1e-6". It is *the same function*, and
 * that is the only claim worth making about a datapath destined to be trusted
 * with a world hash.
 *
 * ## Residency
 *
 * The register file is the module's own linear memory, addressed as one
 * `Float64Array` per axis. Nothing is copied except at `load`/`read`, and those
 * are explicit.
 *
 * The memory is **always** `SharedArrayBuffer`-backed, including for a
 * single-threaded caller, because the module is linked `--shared-memory` and its
 * `env.memory` import *declares* shared state — WebAssembly rejects a private
 * memory outright (`mismatch in shared state of memory, declared = 1, imported =
 * 0`). That single fact is what makes a worker pool possible: several workers
 * can be handed {@link SimdDatapath.memory} and advance one register file, rather
 * than each holding a copy that has to be reconciled.
 *
 * The renderer can only create such a memory when `crossOriginIsolated` is true,
 * which is what the COOP and COEP headers in
 * `apps/desktop/src/main/protocols.ts` exist to arrange.
 *
 * ## Scope
 *
 * Deliberately not a general binding. Every exported kernel is validated against
 * the scalar reference in `test/simd.test.ts`, so the validated set is exactly
 * {@link VALIDATED_KERNELS}. An export in `kernel.c` that nobody proved is not
 * offered here — a binding whose coverage nobody checks is how a "fast path"
 * quietly becomes a divergent one.
 */

import { EXPORTS, instantiate } from './simd/module';
import { REFERENCE_TRANSCENDENTALS, type Transcendentals } from './alu';
import type { Tera, TeraReg } from './register';

const AXES = 4;

/**
 * Bytes per axis for a population of `n`. Ten regions of `n × 8` bytes:
 * θ₀…θ₃, v₀…v₃, κ, out, and the resident `b` population θ'₀…θ'₃.
 */
export const REGION_COUNT = 14;

/** Maximum resident population, from the module's compiled 64 MB ceiling. */
export const MAX_PAGES = 1024;

/** Region byte offsets. */
export interface Layout {
  readonly n: number;
  /** The four resident angle axes. */
  readonly theta: readonly [number, number, number, number];
  /** The four resident probability axes. */
  readonly v: readonly [number, number, number, number];
  readonly kappa: number;
  readonly out: number;
  /**
   * The `b` side of a pairwise kernel, **resident**.
   *
   * It cannot be a host-side array: a `Float64Array`'s `byteOffset` is an offset
   * into *its own* buffer, and handing it to a wasm export addresses the
   * *module's* memory at that offset — which lands on the resident `theta`
   * region, so the kernel reads `a` back as `b` and returns a distance of exactly
   * zero. That failure is silent, plausible, and was found here.
   */
  readonly b: readonly [number, number, number, number];
  readonly bytes: number;
}

/**
 * Compute the layout in JS.
 *
 * Kept as an *independent* implementation of the arithmetic the module exports,
 * because "the loader checks itself against the module" only catches drift if the
 * loader has its own answer to compare to. {@link SimdDatapath.verifyLayout}
 * checks every offset at instantiation.
 */
export function computeLayout(n: number): Layout {
  if (!Number.isInteger(n) || n < 2 || n % 2 !== 0) {
    throw new RangeError(`vortex-vm: SIMD population must be a positive even integer ≥ 2 (got ${n}). The kernels advance two registers per v128.`);
  }
  const stride = n * 8;
  const theta = [0, 1, 2, 3].map((i) => i * stride) as unknown as readonly [number, number, number, number];
  const v = [4, 5, 6, 7].map((i) => i * stride) as unknown as readonly [number, number, number, number];
  const kappa = 8 * stride;
  const out = 9 * stride;
  const b = [10, 11, 12, 13].map((i) => i * stride) as unknown as readonly [number, number, number, number];
  return { n, theta, v, kappa, out, b, bytes: REGION_COUNT * stride };
}

/** Kernels this binding has been proved reproduces the scalar reference exactly. */
export const VALIDATED_KERNELS = ['fr_sq_batch', 'geodesic_batch', 'ri_batch', 'meji_batch'] as const;

/** Raised when the module and the loader disagree about the register layout. */
export class LayoutMismatchError extends Error {
  constructor(field: string, mine: number, theirs: number) {
    super(`vortex-vm: SIMD layout mismatch on '${field}' — loader says ${mine}, kernel says ${theirs}. Regenerate with \`pnpm --filter @aamt/vortex-vm gen:simd\` and check whether kernel.c changed.`);
    this.name = 'LayoutMismatchError';
  }
}

/** Raised when a kernel is asked for a population it cannot hold. */
export class PopulationError extends Error {
  constructor(want: number, have: number) {
    super(`vortex-vm: SIMD datapath holds ${have} registers, asked for ${want}. Allocate the right population up front — the register file is the module's linear memory, so resizing means a new instance.`);
    this.name = 'PopulationError';
  }
}

interface Exports {
  memory: WebAssembly.Memory;
  footprint(n: number): number;
  off_theta0(n: number): number;
  off_theta3(n: number): number;
  off_v0(n: number): number;
  off_v3(n: number): number;
  off_kappa(n: number): number;
  off_out(n: number): number;
  off_b0(n: number): number;
  off_b3(n: number): number;
  fr_sq_batch(a0: number, a1: number, a2: number, a3: number, b0: number, b1: number, b2: number, b3: number, out: number, base: number, n: number): void;
  geodesic_batch(
    a0: number, a1: number, a2: number, a3: number,
    b0: number, b1: number, b2: number, b3: number,
    o0: number, o1: number, o2: number, o3: number,
    base: number, n: number, t: number,
  ): void;
  ri_batch(v0: number, v1: number, v2: number, v3: number, out: number, base: number, n: number): void;
  meji_batch(v0: number, v1: number, v2: number, v3: number, out: number, base: number, n: number): void;
  broadcast_axis(p: number, n: number, value: number): void;
}

/**
 * A population of TERA registers resident in the SIMD datapath.
 *
 * Four axis views over one shared memory. `load` and `read` are the only places a
 * register crosses the boundary; inside a kernel nothing is copied.
 */
export class SimdDatapath {
  readonly n: number;
  readonly layout: Layout;
  /** Host-supplied memory, always shared. Post it to a worker pool. */
  readonly memory: WebAssembly.Memory;
  /** The four resident angle axes. */
  readonly theta: Float64Array[];
  /** The four resident probability axes. */
  readonly v: Float64Array[];
  /** The resident conservation constant. */
  readonly kappa: Float64Array;
  /** The resident `b` angle population. */
  readonly otherTheta: Float64Array[];
  /** Scratch for kernel results, reused by every kernel. */
  readonly out: Float64Array;

  private readonly ex: Exports;
  private readonly outU32: Uint32Array;

  private constructor(instance: WebAssembly.Instance, n: number, memory: WebAssembly.Memory) {
    this.ex = instance.exports as unknown as Exports;
    this.memory = memory;
    this.n = n;
    this.layout = computeLayout(n);
    const L = this.layout;
    const buf = memory.buffer;
    this.theta = L.theta.map((off) => new Float64Array(buf, off, n));
    this.v = L.v.map((off) => new Float64Array(buf, off, n));
    this.kappa = new Float64Array(buf, L.kappa, n);
    this.otherTheta = L.b.map((off) => new Float64Array(buf, off, n));
    this.out = new Float64Array(buf, L.out, n);
    this.outU32 = new Uint32Array(buf, L.out, n);
  }

  /** Pages of memory a population needs. Never below 16, the module's declared minimum. */
  static pagesFor(n: number): number {
    return Math.max(16, Math.ceil(computeLayout(n).bytes / 65536));
  }

  /**
   * Allocate host memory for `n` registers.
   *
   * Always shared, and always with a `maximum` — shared memory cannot grow
   * without one, and a maximum is what makes the buffer a `SharedArrayBuffer` at
   * all. {@link MAX_PAGES} is the module's own compiled ceiling, so 64 MB —
   * roughly 460k registers — is the hard limit on a resident population, and it
   * is a compile-time fact rather than something discovered at run time.
   */
  static allocate(n: number): WebAssembly.Memory {
    return new WebAssembly.Memory({ initial: SimdDatapath.pagesFor(n), maximum: MAX_PAGES, shared: true });
  }

  /**
   * Create a datapath over a host-supplied memory, or a fresh one.
   *
   * Passing the same memory to two datapaths points two views at one register
   * file, which is how a worker pool is meant to be built.
   */
  static create(n: number, options: { memory?: WebAssembly.Memory } = {}): SimdDatapath {
    const layout = computeLayout(n);
    const memory = options.memory ?? SimdDatapath.allocate(n);
    if (memory.buffer.byteLength < layout.bytes) {
      throw new RangeError(`vortex-vm: supplied memory has ${memory.buffer.byteLength} bytes, need ${layout.bytes} for ${n} registers.`);
    }
    const dp = new SimdDatapath(instantiate(memory), n, memory);
    dp.verifyLayout();
    return dp;
  }

  /**
   * Create a datapath and hand back everything a worker needs to join it.
   *
   * `buffer` is returned rather than kept private because a shared memory the
   * caller cannot name is not shared in any useful sense — the whole point is
   * that this exact buffer gets posted to other workers.
   */
  static createShared(n: number): { datapath: SimdDatapath; memory: WebAssembly.Memory; buffer: SharedArrayBuffer } {
    const memory = SimdDatapath.allocate(n);
    const buffer = memory.buffer as unknown as SharedArrayBuffer;
    return { datapath: SimdDatapath.create(n, { memory }), memory, buffer };
  }

  /** Whether this datapath's memory really is shareable with other threads. */
  get shared(): boolean {
    return typeof SharedArrayBuffer === 'function' && this.memory.buffer instanceof SharedArrayBuffer;
  }

  /**
   * Check every layout constant against the module's own arithmetic.
   *
   * Once per instance, and it converts a whole class of "why did the weights look
   * wrong" into an immediate, named failure.
   */
  verifyLayout(): void {
    const L = this.layout;
    const check = (field: string, mine: number, theirs: number): void => {
      if (mine !== theirs) throw new LayoutMismatchError(field, mine, theirs);
    };
    check('footprint', L.bytes, this.ex.footprint(L.n));
    check('off_theta0', L.theta[0], this.ex.off_theta0(L.n));
    check('off_theta3', L.theta[3], this.ex.off_theta3(L.n));
    check('off_v0', L.v[0], this.ex.off_v0(L.n));
    check('off_v3', L.v[3], this.ex.off_v3(L.n));
    check('off_kappa', L.kappa, this.ex.off_kappa(L.n));
    check('off_out', L.out, this.ex.off_out(L.n));
    check('off_b0', L.b[0], this.ex.off_b0(L.n));
    check('off_b3', L.b[3], this.ex.off_b3(L.n));
  }

  // ── Population I/O ──────────────────────────────────────────────────────

  /** Write registers into the datapath, up to its population. */
  load(registers: readonly TeraReg[]): this {
    this.require(registers.length);
    for (let d = 0; d < AXES; d++) {
      const thetaLane = this.theta[d]!;
      const vLane = this.v[d]!;
      for (let i = 0; i < registers.length; i++) {
        const r = registers[i]!;
        thetaLane[i] = r.theta[d]!;
        vLane[i] = r.v[d]!;
      }
    }
    for (let i = 0; i < registers.length; i++) this.kappa[i] = registers[i]!.kappa;
    return this;
  }

  /** Write probability coordinates, building θ through the port. */
  loadTera(vectors: readonly Tera[], tr: Transcendentals = REFERENCE_TRANSCENDENTALS): this {
    this.require(vectors.length);
    for (let d = 0; d < AXES; d++) {
      const thetaLane = this.theta[d]!;
      const vLane = this.v[d]!;
      for (let i = 0; i < vectors.length; i++) {
        const x = Math.min(1, Math.max(0, vectors[i]![d]!));
        thetaLane[i] = tr.toTheta(x);
        vLane[i] = x;
      }
    }
    for (let i = 0; i < vectors.length; i++) {
      const v = [this.v[0]![i]!, this.v[1]![i]!, this.v[2]![i]!, this.v[3]![i]!] as Tera;
      this.kappa[i] = v[0] * v[1] * v[2] * v[3];
    }
    return this;
  }

  /** Write the resident `b` population from probability coordinates. */
  loadOther(vectors: readonly Tera[], tr: Transcendentals = REFERENCE_TRANSCENDENTALS): this {
    this.require(vectors.length);
    for (let d = 0; d < AXES; d++) {
      const lane = this.otherTheta[d]!;
      for (let i = 0; i < vectors.length; i++) lane[i] = tr.toTheta(Math.min(1, Math.max(0, vectors[i]![d]!)));
    }
    return this;
  }

  /**
   * Copy the resident θ population out.
   *
   * `θ` returns **exactly** — it is the resident format. `v` is *recomputed*
   * through the port and is **not** exact: the round trip costs 1.47e-7 per
   * traversal and accumulates linearly. That is precisely why the register format
   * carries both coordinate systems, and why a caller needing `v` bit-exact must
   * keep the original rather than make this round trip.
   *
   * `κ` is likewise recomputed from the recovered lanes, so a register that came
   * through here reports the invariant of what it now holds rather than of what it
   * once held. {@link readKappa} returns the resident field for callers that need
   * that instead.
   */
  readTheta(count = this.n): TeraReg[] {
    const out: TeraReg[] = new Array<TeraReg>(count);
    for (let i = 0; i < count; i++) {
      const theta = [this.theta[0]![i]!, this.theta[1]![i]!, this.theta[2]![i]!, this.theta[3]![i]!] as [number, number, number, number];
      const v = [REFERENCE_TRANSCENDENTALS.fromTheta(theta[0]), REFERENCE_TRANSCENDENTALS.fromTheta(theta[1]), REFERENCE_TRANSCENDENTALS.fromTheta(theta[2]), REFERENCE_TRANSCENDENTALS.fromTheta(theta[3])] as [number, number, number, number];
      out[i] = { theta, v, kappa: v[0] * v[1] * v[2] * v[3] };
    }
    return out;
  }

  /** The resident κ field, read exactly. */
  readKappa(count = this.n): number[] {
    const out: number[] = new Array<number>(count);
    for (let i = 0; i < count; i++) out[i] = this.kappa[i]!;
    return out;
  }

  private require(count: number): void {
    if (count > this.n) throw new PopulationError(count, this.n);
  }

  /** A `[base, base+count)` window must be inside the population and even-length. */
  private requireRange(base: number, count: number): void {
    if (base < 0 || count < 0 || base + count > this.n) throw new PopulationError(base + count, this.n);
    if (count % 2 !== 0) throw new RangeError(`vortex-vm: tile count must be even — the kernels stride two registers per v128 (got ${count} at base ${base}).`);
  }

  // ── Kernels ─────────────────────────────────────────────────────────────

  /**
   * Fisher–Rao distance from every register to the resident `b` register.
   *
   * The kernel writes the squared sum in axis order and this applies `sqrt`,
   * which IEEE-754 requires to be correctly rounded — so the result is
   * bit-identical to the scalar reference's `Math.sqrt`, not merely close.
   */
  frDist(count = this.n, base = 0): number[] {
    this.requireRange(base, count);
    const L = this.layout;
    this.ex.fr_sq_batch(L.theta[0], L.theta[1], L.theta[2], L.theta[3], L.b[0], L.b[1], L.b[2], L.b[3], L.out, base, count);
    const out: number[] = new Array<number>(count);
    for (let i = 0; i < count; i++) out[i] = Math.sqrt(this.out[base + i]!);
    return out;
  }

  /**
   * Run a kernel over the population in cache-sized tiles.
   *
   * This is the **residency primitive**, and the benchmark is the argument for it.
   * At 16,384 registers `FR_DIST` measures 1.02× against the scalar reference
   * untiled and **1.88×** at a 32 KiB working set — the same bytes, the same
   * kernel, visited in a different order. `fr_sq_batch` reads eight concurrent
   * arrays, which exceeds what the load/store machinery keeps in flight once the
   * population outgrows L1, so untiled it spends its time waiting on memory rather
   * than on the four `v128` operations that are its whole body.
   *
   * So the machine's job is not a wider vector unit. It is a **smaller working
   * set**, chosen by the caller because the right size is hardware — an L1 way on
   * this class of core, a different one elsewhere.
   *
   * `tileBytes` is a *budget*, not a count: the driver rounds down to an even
   * register count, because the kernels stride two registers per `v128`. A budget
   * that would round to an odd count is reduced by one rather than rounded up,
   * so a tile never overruns the cache it was sized for.
   */
  forEachTile(tileBytes: number, fn: (count: number, offset: number) => void): this {
    if (tileBytes <= 0 || Number.isNaN(tileBytes)) throw new RangeError(`vortex-vm: tileBytes must be positive (got ${tileBytes}).`);
    // `Infinity` is the documented way to say "one tile", so it is allowed through
    // to `tileSize`, which resolves it to the whole population.
    const perTile = this.tileSize(tileBytes);
    for (let offset = 0; offset < this.n; offset += perTile) {
      const count = Math.min(perTile, this.n - offset);
      // A trailing partial tile may be odd; the kernels stride two, so the last
      // one carries one fewer register rather than being padded with garbage.
      fn(count % 2 === 0 ? count : count - 1, offset);
    }
    return this;
  }

  /**
   * Registers per tile for a byte budget.
   *
   * Rounded **down** to an even count. Down because a tile that overruns the
   * cache it was sized for defeats the entire point; even because the kernels
   * stride two registers per `v128`. `Infinity` means the whole population,
   * which the bitmask would otherwise turn into 2.
   */
  tileSize(tileBytes: number): number {
    if (!Number.isFinite(tileBytes)) return this.n;
    if (tileBytes <= 0) throw new RangeError(`vortex-vm: tileBytes must be positive (got ${tileBytes}).`);
    return Math.max(2, Math.min(this.n, Math.floor(tileBytes / REGION_COUNT / 8) & ~1));
  }

  /** Advance every register toward the resident `b` register by `t`, in θ. */
  geodesic(t: number, count = this.n, base = 0): this {
    this.requireRange(base, count);
    const L = this.layout;
    this.ex.geodesic_batch(
      L.theta[0], L.theta[1], L.theta[2], L.theta[3],
      L.b[0], L.b[1], L.b[2], L.b[3],
      L.theta[0], L.theta[1], L.theta[2], L.theta[3],
      base, count, t,
    );
    return this;
  }

  /** Resonant Integrity for every register. */
  resonantIntegrity(count = this.n, base = 0): number[] {
    this.requireRange(base, count);
    const L = this.layout;
    this.ex.ri_batch(L.v[0], L.v[1], L.v[2], L.v[3], L.out, base, count);
    const out: number[] = new Array<number>(count);
    for (let i = 0; i < count; i++) out[i] = this.out[base + i]!;
    return out;
  }

  /** Meji cell index for every register, as integers. */
  mejiIndex(count = this.n, base = 0): number[] {
    this.requireRange(base, count);
    const L = this.layout;
    this.ex.meji_batch(L.v[0], L.v[1], L.v[2], L.v[3], L.out, base, count);
    const out: number[] = new Array<number>(count);
    for (let i = 0; i < count; i++) out[i] = this.outU32[base + i]!;
    return out;
  }

  /** This build's exports, for the coverage test to walk. */
  get exportedNames(): readonly string[] {
    return EXPORTS;
  }
}

/**
 * Whether this environment can host the SIMD datapath.
 *
 * Probes by **executing** rather than by reading a feature string: feature
 * strings are advisory by specification and have been wrong in practice, and a
 * `v128.construct` that runs is the only thing that actually decides it.
 */
export function simdSupport(): { wasm: boolean; simd: boolean; sharedArrayBuffer: boolean; crossOriginIsolated: boolean; ready: boolean } {
  const wasm = typeof WebAssembly === 'object' && typeof WebAssembly.Instance === 'function';
  let simd = false;
  if (wasm) {
    try {
      // (module (func (result v128) v128.const i32x4 0 0 0 0))
      new WebAssembly.Instance(
        new WebAssembly.Module(Uint8Array.from([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11])),
      );
      simd = true;
    } catch {
      simd = false;
    }
  }
  const sharedArrayBuffer = typeof SharedArrayBuffer === 'function';
  const crossOriginIsolated = typeof (globalThis as { crossOriginIsolated?: unknown }).crossOriginIsolated === 'boolean' ? (globalThis as { crossOriginIsolated: boolean }).crossOriginIsolated : false;
  // `ready` must gate on the shared-memory preconditions, not just on wasm+simd.
  // `SimdDatapath.allocate` calls `new WebAssembly.Memory({ shared: true })`, and
  // that throws without `SharedArrayBuffer` — which, *in a browser*, is only
  // exposed to a cross-origin-isolated context. Reporting `ready: true` there
  // produced a capability row claiming the datapath was available on a context
  // where `create()` cannot succeed. Found by running this on hardware rather
  // than by reading it: the two flags said false and `ready` said true, in the
  // same object.
  //
  // In **Node**, though, `crossOriginIsolated` does not exist — it is `undefined`,
  // so the expression above reads it as `false`, and gating on it made `ready`
  // permanently false outside a browser. That is not a conservative answer, it is
  // a wrong one, and it cost this repository its single strongest bit-exactness
  // claim: the 22 lane-for-lane `Object.is` tests against the C `v128` kernel were
  // skipped in CI, and the SIMD path is where a reassociating compiler would
  // actually differ. Node exposes `SharedArrayBuffer` unconditionally and
  // `new WebAssembly.Memory({ shared: true })` succeeds there (measured on v22), so
  // the browser-only gate is simply absent and must not be required.
  const isBrowserSharedMemoryGate = typeof (globalThis as { document?: unknown }).document === 'object';
  const sharedMemoryGate = isBrowserSharedMemoryGate ? sharedArrayBuffer && crossOriginIsolated : sharedArrayBuffer;
  return {
    wasm,
    simd,
    sharedArrayBuffer,
    crossOriginIsolated,
    ready: wasm && simd && sharedMemoryGate,
  };
}
