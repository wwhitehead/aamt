// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The GPU gate, run against real hardware.
 *
 * `test/wgsl.test.ts` proves the pure logic against a fake adapter. This proves the
 * part that cannot be faked: that the kernel **compiles, dispatches, and returns
 * numbers that agree with the `f64` reference**. Run inside Electron, because that
 * is the platform's runtime — a backend that only worked in a browser would not be
 * a backend.
 *
 * ## Running it
 *
 * ```
 * node --experimental-strip-types packages/vortex-vm/scripts/gpu-gate.ts
 * ```
 *
 * Launched through Electron by `scripts/gpu-gate.sh`, which sets up the preload
 * bridge. Exits non-zero on any failure, so it is usable as a CI gate.
 *
 * ## What it reports, and what it does not claim
 *
 * On an `f64` adapter the comparison is `Object.is` — bit-exact, the same gate as
 * the WASM binding. On `f32` it is a tolerance, and the number is **printed** rather
 * than hidden, because a tolerance that silently widens is how an `f32` kernel ends
 * up presented as equivalent to an `f64` one. The ISA is `f64`; an `f32` kernel that
 * agrees to 1e-7 is a different thing, and this harness is careful never to imply
 * otherwise.
 */

import { frDistWGSL, FR_DIST_ENTRY } from '../src/wgsl-kernels.ts';
import { compileOrReport, preflight, probeAdapter, type GpuLike } from '../src/wgsl.ts';

/** The ISA's scalar `FR_DIST`, summed in axis order — the reference being tested. */
function frDistRef(a: number[], b: number[], i: number): number {
  let acc = 0;
  acc = acc + (a[i * 4 + 0]! - b[i * 4 + 0]!) * (a[i * 4 + 0]! - b[i * 4 + 0]!);
  acc = acc + (a[i * 4 + 1]! - b[i * 4 + 1]!) * (a[i * 4 + 1]! - b[i * 4 + 1]!);
  acc = acc + (a[i * 4 + 2]! - b[i * 4 + 2]!) * (a[i * 4 + 2]! - b[i * 4 + 2]!);
  acc = acc + (a[i * 4 + 3]! - b[i * 4 + 3]!) * (a[i * 4 + 3]! - b[i * 4 + 3]!);
  return Math.sqrt(acc);
}

/** Deterministic pairs, including the exact-equality and near-tie cases. */
function fixture(n: number): { a: Float64Array; b: Float64Array } {
  const a = new Float64Array(n * 4);
  const b = new Float64Array(n * 4);
  // A 32-bit LCG. Deliberately plain Number arithmetic: the first version used
  // BigInt, and esbuild's downleveling dropped the `n` suffixes on the literals,
  // producing "Cannot mix BigInt and other types" in the bundled output while the
  // TypeScript source type-checked clean. A fixture does not need 64 bits of state.
  let s = 0x2545f491;
  const next = (): number => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 4; k++) {
      a[i * 4 + k] = next();
      b[i * 4 + k] = next();
    }
  }
  // A pair that must be exactly zero — an identity distance is where a wrong axis
  // order or a dropped square root would show first.
  for (let k = 0; k < 4; k++) {
    a[k] = 0.5;
    b[k] = 0.5;
  }
  return { a, b };
}

const TOLERANCE_F32 = 1e-5;

export interface GateResult {
  ok: boolean;
  lines: string[];
}

export async function runGpuGate(gpu: GpuLike | undefined): Promise<GateResult> {
  const lines: string[] = [];
  const say = (s: string) => lines.push(s);

  const caps = await probeAdapter(gpu);
  if (!caps.available) {
    return { ok: false, lines: [`UNAVAILABLE: ${caps.unavailableReason}`] };
  }

  say(`adapter          : ${caps.vendor} / ${caps.architecture}`);
  say(`precision        : ${caps.precision}`);
  say(`shader-f64       : ${caps.hasF64 ? 'offered' : 'NOT offered'}`);
  say(`subgroups        : ${caps.hasSubgroups} (size control: ${caps.hasSubgroupSizeControl})`);
  say(`workgroup max    : ${caps.maxWorkgroupSizeX} x ${caps.maxInvocationsPerWorkgroup}`);
  say(`bit-exact w/ ISA : ${caps.bitExactWithIsa}`);
  say(`subgroup width   : ${caps.subgroupMin ?? '?'}–${caps.subgroupMax ?? '?'}`);

  const precision = caps.precision;
  const source = frDistWGSL(precision);

  const pre = preflight({
    source,
    entries: [FR_DIST_ENTRY],
    usesSubgroups: false,
    precision,
    registersPerEntry: [4],
  });
  for (const c of pre.checks) say(`preflight ${c.ok ? 'ok  ' : 'FAIL'} ${c.id}`);
  if (!pre.passed) {
    return { ok: false, lines: [...lines, 'BLOCKED at preflight — kernel must be fixed before it runs'] };
  }

  // Minimal structural view of the WebGPU device this harness needs, so the gate
  // body is readable and the real API surface it depends on is explicit.
  const full = gpu as unknown as { requestAdapter(o?: unknown): Promise<unknown> };
  const adapter = (await full.requestAdapter({ powerPreference: 'high-performance' })) as {
    requestDevice(d: { requiredFeatures?: string[] }): Promise<{
      features: ReadonlySet<string>;
      limits: Record<string, number>;
      createShaderModule(d: { code: string }): {
        getCompilationInfo(): Promise<{ messages: ReadonlyArray<{ type: string; message: string }> }>;
      };
      createBuffer(d: { size: number; usage: number }): { mapAsync(m: number): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void };
      queue: { writeBuffer(b: unknown, o: number, d: ArrayBufferView): void; submit(c: unknown[]): void };
      createComputePipeline(d: unknown): { getBindGroupLayout(i: number): unknown };
      createBindGroup(d: unknown): unknown;
      createCommandEncoder(): {
        beginComputePass(): {
          setPipeline(p: unknown): void;
          setBindGroup(i: number, g: unknown): void;
          dispatchWorkgroups(n: number): void;
          end(): void;
        };
        copyBufferToBuffer(a: unknown, ao: number, b: unknown, bo: number, size: number): void;
        finish(): unknown;
      };
    }>;
  };
  const device = await adapter.requestDevice({ requiredFeatures: [] });

  const report = await compileOrReport(device, source);
  for (const e of report.errors) say(`compile ERROR: ${e}`);
  for (const w of report.warnings) say(`compile warn : ${w}`);
  if (!report.ok) return { ok: false, lines: [...lines, 'BLOCKED — the shader did not compile'] };
  say('compile          : ok');

  const n = 1024;
  const { a, b } = fixture(n);
  const St = (globalThis as unknown as { GPUBufferUsage: Record<string, number> }).GPUBufferUsage;
  const src = precision === 'f64' ? Float64Array : Float32Array;

  // Convert, do not reinterpret. `new Float32Array(f64.buffer, …)` reuses the same
  // bytes and reads every double as a float, which produces denormals, NaN and
  // Infinity — an `Infinity` in the output that looks like a shader bug and is
  // actually the harness.
  const upload = (data: Float64Array) => {
    const view = precision === 'f64' ? new Float64Array(data) : Float32Array.from(data);
    const buf = device.createBuffer({ size: view.byteLength, usage: St.STORAGE | St.COPY_DST });
    device.queue.writeBuffer(buf, 0, view);
    return buf;
  };
  const ab = upload(a);
  const bb = upload(b);
  const ob = device.createBuffer({ size: n * src.BYTES_PER_ELEMENT, usage: St.STORAGE | St.COPY_SRC });
  const rb = device.createBuffer({ size: n * src.BYTES_PER_ELEMENT, usage: St.COPY_DST | St.MAP_READ });

  const module = device.createShaderModule({ code: source });
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: FR_DIST_ENTRY },
  });
  const bind = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: ab } },
      { binding: 1, resource: { buffer: bb } },
      { binding: 2, resource: { buffer: ob } },
    ],
  });

  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bind);
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  enc.copyBufferToBuffer(ob, 0, rb, 0, n * src.BYTES_PER_ELEMENT);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(1);

  const got = Array.from(new src(rb.getMappedRange() as ArrayBuffer) as Float32Array | Float64Array);
  rb.unmap();

  let exact = 0;
  let worst = 0;
  let worstAt = -1;
  for (let i = 0; i < n; i++) {
    const want = frDistRef(Array.from(a), Array.from(b), i);
    if (Object.is(got[i], want)) exact++;
    const err = Math.abs(got[i]! - want);
    if (err > worst) {
      worst = err;
      worstAt = i;
    }
  }

  say(`pairs            : ${n}`);
  say(`bit-identical    : ${exact}/${n}`);
  say(`max abs error    : ${worst.toExponential(3)}${worstAt >= 0 ? ` (at row ${worstAt}: gpu ${got[worstAt]} vs f64 ref ${frDistRef(Array.from(a), Array.from(b), worstAt)})` : ''}`);

  if (precision === 'f64') {
    say('gate             : Object.is against the f64 reference');
    const ok = exact === n;
    say(ok ? 'PASS' : `FAIL — only ${exact}/${n} bit-identical, which for f64 means a real bug`);
    return { ok, lines };
  }

  say(`gate             : |gpu − f64 ref| < ${TOLERANCE_F32} (f32 has no f64 lanes on this adapter)`);
  const ok = worst < TOLERANCE_F32 && got[0] === 0;
  say(
    ok
      ? `PASS — agrees to ${worst.toExponential(3)}, which is f32 precision, not ISA precision`
      : `FAIL — worst error ${worst.toExponential(3)} exceeds ${TOLERANCE_F32}`,
  );
  return { ok, lines };
}
