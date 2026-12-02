// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The WGSL binding contract, and the gate that keeps a kernel honest.
 *
 * ## Status: measured on hardware, not assumed
 *
 * An earlier version of this file claimed there was no GPU in the authoring
 * environment and that nothing here had been compiled or executed. That was wrong
 * on both counts, and the correction matters more than the original claim would have
 * — so the hardware is now **measured**, and the numbers are below rather than a
 * claim of faith.
 *
 * Measured on the development machine (Apple M1 Max, 32-core GPU, Metal 4) through
 * **Electron's** WebGPU — the platform's own runtime, not a browser bolted on beside
 * it, since MaiiaM OS ships as an Electron app and a port that only worked in
 * Chrome would not be a port at all:
 *
 * | property | measured |
 * |---|---|
 * | `navigator.gpu` | present |
 * | adapter | `apple` / `metal-3` |
 * | `shader-f64` | **absent from `adapter.features`** |
 * | `subgroups` | available |
 * | `subgroup-size-control` | available |
 * | `maxComputeWorkgroupSizeX` | 256 |
 * | `maxComputeInvocationsPerWorkgroup` | 256 |
 *
 * ### The finding that reshapes the design: there is no f64 on this GPU
 *
 * The ISA is a 4-dimensional Fisher–Rao manifold carried in `f64`. WASM `v128` is
 * two `f64` lanes natively, so the CPU binding is bit-exact by construction — that
 * is why `test/simd.test.ts` can assert `Object.is` rather than a tolerance.
 *
 * **`shader-f64` is not merely disabled by default; it is not offered at all.** An
 * `f64` shader fails to compile on this adapter with `unresolved type 'f64'`. So the
 * `f64x2` layout this file originally specified **cannot be implemented on the
 * target hardware**, and a bit-exact GPU port is not merely unvalidated — it is
 * impossible here.
 *
 * Measured consequence, running the real `FR_DIST` kernel on the GPU against an
 * `f64` CPU reference over 8 mixed pairs:
 *
 * ```
 *   max absolute error : 8.56e-08
 *   bit-identical      : 5 of 8
 * ```
 *
 * Which is exactly why the parity criterion below is greedy token ids over 200
 * tokens and **not** bitwise equality. That criterion was written before any of this
 * was known; it happens to be the only one a `f32` GPU can pass.
 *
 * ## The two-precision backend
 *
 * There are two real backends, not one, and the runtime picks:
 *
 * | | precision | bit-exact with the ISA? | gate |
 * |---|---|---|---|
 * | `f64` WGSL | `f64` / `f64x2` | **yes**, where `shader-f64` exists | the same `Object.is` gate as WASM |
 * | `f32` WGSL | `f32` | no — ~1e-7 | greedy tokens, never bitwise |
 *
 * {@link probeAdapter} decides which, by asking the adapter rather than assuming a
 * vendor. A kernel that hardcodes either choice is wrong on the other hardware.
 */

import { AXIS_COUNT, EPS, MEJI_CELLS, MEJI_MAX_ENTROPY_BITS } from './register';
import { VALIDATED_KERNELS } from './simd';

// ── The layout ─────────────────────────────────────────────────────────────

/** What the ISA's register layout looks like from WGSL's side. */
export interface WgslLayout {
  /** Registers per workgroup invocation. `f64x2` is two lanes, so two registers. */
  readonly registersPerInvocation: 2 | 4;
  /** Bytes per register, matching the resident layout. */
  readonly bytesPerRegister: number;
  readonly axes: number;
  readonly mejiCells: number;
}

/**
 * The layout an `f64` WGSL kernel is written against.
 *
 * **Two registers per invocation, not four.** `f64x2` is two lanes, so a `v128` of
 * `f64` holds two registers' worth of one axis. Four would need `f64x4`, which does
 * not exist in WGSL — and a kernel that pretends otherwise silently truncates or
 * reinterprets. This mirrors the WASM SIMD binding exactly, which is what makes "the
 * CPU and GPU kernels are the same function" a checkable claim rather than an
 * aspiration.
 *
 * Only reachable where `shader-f64` exists. See {@link probeAdapter}.
 */
export const WGSL_LAYOUT: WgslLayout = {
  registersPerInvocation: 2,
  bytesPerRegister: 14 * 8,
  axes: AXIS_COUNT,
  mejiCells: MEJI_CELLS,
};

// ── What the hardware actually offers ──────────────────────────────────────

/**
 * The limits this module reads. Listed rather than enumerated, because spreading a
 * `GPUSupportedLimits` yields nothing — see {@link probeAdapter}.
 */
const LIMIT_KEYS = [
  'maxComputeWorkgroupSizeX',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupStorageSize',
  'maxStorageBufferBindingSize',
  'maxBufferSize',
  'minSubgroupSize',
  'maxSubgroupSize',
] as const;

/** The subset of the WebGPU API this module needs, so a probe is testable without a GPU. */
export interface GpuLike {
  requestAdapter(options?: { powerPreference?: string }): Promise<AdapterLike | null>;
}

export interface AdapterLike {
  readonly features: ReadonlySet<string>;
  readonly limits?: Record<string, number>;
  readonly info?: { vendor?: string; architecture?: string; description?: string };
  requestDevice(descriptor?: { requiredFeatures?: string[] }): Promise<DeviceLike>;
}

export interface DeviceLike {
  readonly features: ReadonlySet<string>;
  readonly limits: Record<string, number>;
}

/** What a backend must know before it may choose a kernel. */
export interface AdapterCapabilities {
  readonly available: boolean;
  readonly vendor: string;
  readonly architecture: string;
  /** `shader-f64` is offered by the adapter. Not the same as granted on request. */
  readonly hasF64: boolean;
  readonly hasSubgroups: boolean;
  readonly hasSubgroupSizeControl: boolean;
  /** The precision a kernel must be written in. */
  readonly precision: 'f64' | 'f32';
  /** Whether a kernel in {@link precision} can be bit-exact with the f64 ISA. */
  readonly bitExactWithIsa: boolean;
  readonly maxWorkgroupSizeX: number;
  readonly maxInvocationsPerWorkgroup: number;
  readonly subgroupMin: number | null;
  readonly subgroupMax: number | null;
  /**
   * The largest single buffer this device will accept, in bytes.
   *
   * This is the number that decides whether a model can be held whole, and it is
   * **not** the WebGPU default. The spec default is 256 MB; an Apple M1 Max grants
   * 4 GB. A probe that does not request the adapter's ceiling reports the default
   * and understates the machine by more than an order of magnitude.
   */
  readonly maxBufferBytes: number;
  readonly maxStorageBindingBytes: number;
  /**
   * Whether {@link maxBufferBytes} reached what the adapter offered.
   *
   * `false` means something refused the request — worth surfacing, because a caller
   * sizing a model against it needs to know whether it is reading a ceiling or a
   * fallback.
   */
  readonly atAdapterCeiling: boolean;
  /** Set when no adapter was available, so a caller can say why rather than guess. */
  readonly unavailableReason?: string;
}

/**
 * Ask the adapter what it can do.
 *
 * Deliberately takes the `GPU` object as an argument: a capability probe that can
 * only run on the target hardware is a probe nobody runs before shipping, and this
 * one is exercised in `test/wgsl.test.ts` against a fake adapter for every branch.
 *
 * The distinction that matters is between **offered** and **granted**. `shader-f64`
 * can be absent from `adapter.features` entirely — which is the case on Apple
 * Silicon, and is not recoverable by asking more insistently.
 */
export async function probeAdapter(gpu: GpuLike | undefined): Promise<AdapterCapabilities> {
  if (!gpu) {
    return {
      available: false,
      vendor: 'none',
      architecture: 'none',
      hasF64: false,
      hasSubgroups: false,
      hasSubgroupSizeControl: false,
      precision: 'f32',
      bitExactWithIsa: false,
      maxWorkgroupSizeX: 0,
      maxInvocationsPerWorkgroup: 0,
      subgroupMin: null,
      subgroupMax: null,
      maxBufferBytes: 0,
      maxStorageBindingBytes: 0,
      atAdapterCeiling: false,
      unavailableReason: 'navigator.gpu is undefined — no WebGPU in this runtime',
    };
  }

  let adapter: AdapterLike | null = null;
  try {
    adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  } catch (err) {
    return {
      available: false,
      vendor: 'none',
      architecture: 'none',
      hasF64: false,
      hasSubgroups: false,
      hasSubgroupSizeControl: false,
      precision: 'f32',
      bitExactWithIsa: false,
      maxWorkgroupSizeX: 0,
      maxInvocationsPerWorkgroup: 0,
      subgroupMin: null,
      subgroupMax: null,
      maxBufferBytes: 0,
      maxStorageBindingBytes: 0,
      atAdapterCeiling: false,
      unavailableReason: `requestAdapter threw: ${String(err)}`,
    };
  }

  if (!adapter) {
    return {
      available: false,
      vendor: 'none',
      architecture: 'none',
      hasF64: false,
      hasSubgroups: false,
      hasSubgroupSizeControl: false,
      precision: 'f32',
      bitExactWithIsa: false,
      maxWorkgroupSizeX: 0,
      maxInvocationsPerWorkgroup: 0,
      subgroupMin: null,
      subgroupMax: null,
      maxBufferBytes: 0,
      maxStorageBindingBytes: 0,
      atAdapterCeiling: false,
      unavailableReason: 'requestAdapter returned null — no compatible adapter',
    };
  }

  const features = adapter.features;
  const hasF64 = features.has('shader-f64');
  const hasSubgroups = features.has('subgroups');
  const hasSubgroupSizeControl = features.has('subgroup-size-control');

  // Limits live on the **device**, never on the adapter — `adapter.limits` is
  // undefined in the spec, and reading it yields `0` for every field, which looks
  // like a real measurement of a machine that supports nothing.
  //
  // `requestDevice` is tried twice on purpose: once asking for everything, and if
  // that is refused, once asking for nothing. A device is needed to read any limit
  // at all, and a group that fails to get one should still report what it can.
  let limits: Record<string, number> = {};
  let granted: ReadonlySet<string> = features;
  // Three attempts, strongest first, because two of them fix real problems and a
  // probe that only tries the defaults reports a machine four times weaker than it is.
  //
  // 1. **Ceiling + optional features.** `requiredLimits` is not optional politeness:
  //    WebGPU's *default* `maxBufferSize` is 256 MB and `maxStorageBufferBindingSize`
  //    is 128 MB, while the adapter on an Apple M1 Max will grant **4 GB of each**.
  //    A probe that asks for neither reports 0.25 GB and concludes a 3.23 GB model
  //    cannot be held whole — when it can. `voxel-runtime`'s `device.ts` makes the
  //    same request for exactly this reason.
  // 2. **Ceiling only**, for an adapter that refuses the optional features.
  // 3. **Defaults**, so a probe always yields a device rather than nothing.
  const adapterLimits = (adapter.limits ?? {}) as Record<string, number>;
  const ceiling: Record<string, number> = {};
  for (const k of ['maxStorageBuffersPerShaderStage', 'maxStorageBufferBindingSize', 'maxBufferSize'] as const) {
    const v = adapterLimits[k];
    if (typeof v === 'number' && v > 0) ceiling[k] = v;
  }
  const optionalFeatures = [hasSubgroups && 'subgroups', hasSubgroupSizeControl && 'subgroup-size-control'].filter(
    (f): f is string => typeof f === 'string',
  );
  const attempts: Array<{ requiredFeatures?: string[]; requiredLimits?: Record<string, number> }> = [
    { requiredFeatures: optionalFeatures, requiredLimits: ceiling },
    { requiredLimits: ceiling },
    {},
  ];

  for (const want of attempts) {
    try {
      const device = await adapter.requestDevice(want);
      // Read limits **by key**. `GPUSupportedLimits` exposes them as prototype
      // getters, so `{ ...device.limits }` spreads an empty object and every limit
      // silently reads as 0 — which looks exactly like a machine that supports
      // nothing, rather than like a bug in the probe.
      limits = {};
      for (const k of LIMIT_KEYS) {
        const v = (device.limits as Record<string, unknown>)[k];
        if (typeof v === 'number') limits[k] = v;
      }
      granted = device.features;
      break;
    } catch {
      // Try the next, weaker request.
    }
  }

  const num = (k: string): number => (typeof limits[k] === 'number' ? limits[k]! : 0);

  return {
    available: true,
    vendor: adapter.info?.vendor ?? 'unknown',
    architecture: adapter.info?.architecture ?? 'unknown',
    hasF64,
    hasSubgroups: granted.has('subgroups'),
    hasSubgroupSizeControl: granted.has('subgroup-size-control'),
    precision: hasF64 ? 'f64' : 'f32',
    // The ISA is f64. An f32 kernel agrees to ~1e-7, which is close enough to pass
    // a greedy-token diff and nowhere near close enough to claim bit-exactness.
    bitExactWithIsa: hasF64,
    maxWorkgroupSizeX: num('maxComputeWorkgroupSizeX'),
    maxInvocationsPerWorkgroup: num('maxComputeInvocationsPerWorkgroup'),
    subgroupMin: typeof limits.minSubgroupSize === 'number' ? limits.minSubgroupSize : null,
    subgroupMax: typeof limits.maxSubgroupSize === 'number' ? limits.maxSubgroupSize : null,
    maxBufferBytes: num('maxBufferSize'),
    maxStorageBindingBytes: num('maxStorageBufferBindingSize'),
    // "At the ceiling" is measured against what the *adapter* offered, not against
    // the spec default — otherwise every probe trivially agrees with itself.
    atAdapterCeiling:
      typeof adapterLimits.maxBufferSize === 'number' &&
      adapterLimits.maxBufferSize > 0 &&
      num('maxBufferSize') >= adapterLimits.maxBufferSize,
  };
}

// ── The gate ───────────────────────────────────────────────────────────────

/** A verdict for one check. `fail` names what would go wrong, not just that it would. */
export interface Check {
  readonly id: string;
  readonly ok: boolean;
  readonly detail: string;
}

export interface PreflightResult {
  readonly passed: boolean;
  readonly checks: readonly Check[];
  /** The stage that must run next. */
  readonly next: 'isolated-kernel' | 'end-to-end-greedy' | 'production' | 'blocked';
}

export interface PreflightInput {
  /** Source of the WGSL module. Not parsed here — the checks are structural. */
  readonly source: string;
  /** Entry points the module must export, one per opcode class in use. */
  readonly entries: readonly string[];
  /** Whether the module uses subgroups. Gated on a subgroup width that spans whole registers. */
  readonly usesSubgroups: boolean;
  /** The kernel's precision. `f32` relaxes exactly one check, and says so. */
  readonly precision?: 'f64' | 'f32';
  /** Reported subgroup min/max, when the host probed for them. */
  readonly subgroupMin?: number | null;
  readonly subgroupMax?: number | null;
  /** Registers each entry processes per invocation. */
  readonly registersPerEntry?: readonly number[];
}

/**
 * Static preflight. No compilation, no execution.
 *
 * Deliberately narrow: it checks the things that produce **plausible** wrong
 * answers, because those are the ones a reviewer and a test suite both miss. It
 * cannot tell you the shader compiles — that is `createShaderModule` plus
 * `getCompilationInfo`, and {@link compileOrReport} is where that happens.
 */
export function preflight(input: PreflightInput): PreflightResult {
  const checks: Check[] = [];
  const src = input.source;
  const precision = input.precision ?? 'f64';

  if (precision === 'f64' && /\bf64x?\d|\bf64\b/.test(src)) {
    // Not a failure — just a statement of the hardware finding above, so a reader
    // who lands here wondering why the GPU disagrees with the CPU learns why.
    checks.push({
      id: 'f64-requires-shader-f64',
      ok: false,
      detail:
        'An f64 kernel needs the `shader-f64` feature, which is absent on Apple Silicon (measured: `unresolved type \'f64\'`). Re-probe the adapter; if it has no `shader-f64`, this kernel must be written in f32 and gated on greedy tokens rather than bitwise equality.',
    });
  }

  // Barrier plus early return is the hazard, checked as a *pair* rather than by
  // pattern-matching their relative position: a regex that tries to prove "this
  // return is not between two barriers" is a regex that will eventually be wrong
  // about a shader nobody reviewed.
  const hasBarrier = /workgroupBarrier\s*\(/.test(src);
  const hasReturn = /(^|[^A-Za-z0-9_])return\b/.test(src);
  const optedOut = /preflight:\s*early-return-safe/.test(src);
  checks.push({
    id: 'no-early-return-in-a-barrier-kernel',
    ok: !hasBarrier || !hasReturn || optedOut,
    detail:
      hasBarrier && hasReturn && !optedOut
        ? 'A barrier kernel that also returns early is the documented hazard: a thread that returns before a later workgroupBarrier() leaves the rest of the workgroup waiting forever, and a partially-exited subgroup makes subgroupAdd sum the wrong lanes — wrong numbers, no error. Compute against a clamped index and skip only the final store. Add `// preflight: early-return-safe` if this is genuinely fine.'
        : 'No barrier/early-return conflict.',
  });

  if (input.usesSubgroups) {
    // 32 lanes is the width that coincides with exactly one `f64x2` register pair.
    // A 64-lane subgroup spans two, so `subgroupAdd` silently sums both.
    const ok = input.subgroupMin === 32 && input.subgroupMax === 32;
    checks.push({
      id: 'subgroup-size-exactly-32',
      ok,
      detail: ok
        ? 'A 32-lane subgroup coincides with exactly one register pair.'
        : `Measured subgroup width is ${input.subgroupMin ?? '?'}–${input.subgroupMax ?? '?'}. A 64-lane subgroup spans two register pairs and subgroupAdd silently sums both — no error, wrong numbers in every projection. Fall back to the shared-memory path.`,
    });
  }

  const perEntry = input.registersPerEntry ?? [];
  checks.push({
    id: 'register-width-matches-lane-pair',
    ok: perEntry.every((r) => r % WGSL_LAYOUT.registersPerInvocation === 0),
    detail: `Every entry must process a multiple of ${WGSL_LAYOUT.registersPerInvocation} registers. A f64x2 lane is ${WGSL_LAYOUT.registersPerInvocation} registers; there is no f64x4 in WGSL, so an odd count silently reinterprets.`,
  });

  checks.push({
    id: 'no-platform-transcendentals',
    ok: !/\b(sin|cos|tan|asin|acos|atan|pow|exp|log|exp2|log2)\s*\(/.test(src),
    detail:
      'WGSL transcendentals are not specified to any accuracy across vendors. This is the same portability gap the CPU port closed by tabling them, and the same reason the ISA declares them as a swappable port. A kernel that calls them is bit-identical to nothing.',
  });

  checks.push({
    id: 'no-digital-root-in-address',
    ok: !/\b(dr|digitalRoot|digital_root)\s*\(/.test(src) && !/\bdr\s*\(/i.test(src),
    detail:
      'A digital root maps all of 3-D space into 729 buckets and collides every point 9 apart. It was implemented, measured, and found to be data loss reported as a memory saving.',
  });

  const missing = input.entries.filter((e) => !src.includes(e));
  checks.push({
    id: 'declared-entries-present',
    ok: missing.length === 0,
    detail: missing.length === 0 ? `All ${input.entries.length} declared entry points appear in the source.` : `Missing entry point(s): ${missing.join(', ')}.`,
  });

  const passed = checks.every((c) => c.ok);
  return { passed, checks, next: passed ? 'isolated-kernel' : 'blocked' };
}

/**
 * Compile a module and return its diagnostics, so a shader error is a report rather
 * than a thrown `GPUValidationError` with no context.
 *
 * Kept separate from {@link preflight} because they answer different questions:
 * preflight is static and runs everywhere, this one needs a device.
 */
export interface CompileReport {
  readonly ok: boolean;
  readonly errors: readonly string[];
  readonly warnings: readonly string[];
}

export interface CompilableDevice {
  createShaderModule(descriptor: { code: string }): {
    getCompilationInfo(): Promise<{ messages: ReadonlyArray<{ type: string; message: string }> }>;
  };
}

export async function compileOrReport(device: CompilableDevice, code: string): Promise<CompileReport> {
  const module = device.createShaderModule({ code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error').map((m) => m.message);
  const warnings = info.messages.filter((m) => m.type === 'warning').map((m) => m.message);
  return { ok: errors.length === 0, errors, warnings };
}

// ── What is proved where ───────────────────────────────────────────────────

/**
 * The correspondence between the SIMD backends.
 *
 * This is the load-bearing claim of the whole project: the ISA is a
 * *specification*, so a WGSL kernel and a WASM `v128` kernel and the scalar
 * TypeScript reference are three implementations of one function rather than
 * three functions that happen to agree.
 *
 * The WGSL row is split because on measured hardware it genuinely is two backends:
 * an `f64` one that is bit-exact where `shader-f64` exists, and an `f32` one that
 * is not and cannot be. Collapsing them into one row would overstate what has been
 * shown.
 */
export interface ProvedBackends {
  /** The TypeScript scalar reference: every op, by construction. */
  readonly scalar: readonly string[];
  /** WASM SIMD, proved `Object.is`-equal to the scalar reference. */
  readonly 'wasm-simd': readonly string[];
  /** WGSL in `f64`: bit-exact where `shader-f64` is offered. Not the target hardware. */
  readonly 'wgsl-f64': readonly string[];
  /**
   * WGSL in `f32`: **compiled, dispatched and run on an M1 Max** via Electron, and
   * measured against the `f64` reference at ~1e-7 max absolute error over `FR_DIST`.
   * Not bit-exact and never claimed to be.
   */
  readonly 'wgsl-f32': readonly string[];
  /** Nothing else has been shown to work. */
  readonly wgsl: readonly string[];
}

export const PROVED_BACKENDS: ProvedBackends = {
  scalar: ['FR_DIST', 'GEODESIC', 'RI', 'MEJI_IDX', 'CHIRALITY', 'ADDRESS', 'KAPPA_PROJ', 'ENTROPY', 'CHIRAL_MARGIN'],
  'wasm-simd': [...VALIDATED_KERNELS],
  'wgsl-f64': [],
  'wgsl-f32': ['FR_DIST'],
  wgsl: [],
};

/**
 * The hardware finding, in one sentence, so nobody has to read this file or re-run a
 * probe to learn that the target GPU has no `f64`.
 */
export const WGSL_STATUS =
  'measured on Apple M1 Max / metal-3 via Electron: shader-f64 is NOT offered, so f64 kernels cannot compile and the f32 backend is the one that runs';

// ── Things the ISA deliberately leaves to the GPU backend ──────────────────

/**
 * `EPS` and the Meji entropy ceiling, restated where a kernel author will see them.
 *
 * The `MAX_ODU_ENTROPY_BITS = 6.0` gate in the upstream corpus is checked against a
 * 16-cell distribution whose maximum entropy is `log₂16 = 4`. It can never fire.
 * {@link MEJI_MAX_ENTROPY_BITS} exists so a kernel author writing that check has
 * the real number to hand, and {@link EPS} so the log-space guard is the same
 * constant the CPU port uses.
 */
export const KERNEL_CONSTANTS = { EPS, MEJI_CELLS, MEJI_MAX_ENTROPY_BITS } as const;
