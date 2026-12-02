// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
"use strict";
(() => {
  // packages/vortex-vm/src/wgsl-kernels.ts
  var scalar = (p) => p === "f64" ? "f64" : "f32";
  function frDistWGSL(p = "f32") {
    const T = scalar(p);
    return `// FR_DIST \u2014 Fisher\u2013Rao distance over 4 TERA axes.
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
  // review \u2014 the unwritten tail is invisible to a test that only checks row 0.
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
  var FR_DIST_ENTRY = "fr_dist";

  // packages/vortex-vm/src/deterministic.ts
  var TRIG_BITS = 13;
  var TRIG_SIZE = 1 << TRIG_BITS;
  var TRIG_MASK = TRIG_SIZE - 1;
  var TRIG_SCALE = TRIG_SIZE / (Math.PI * 2);
  var SIN_TABLE = new Float64Array(TRIG_SIZE + 1);
  for (let i = 0; i <= TRIG_SIZE; i++) SIN_TABLE[i] = Math.sin(i / TRIG_SIZE * Math.PI * 2);
  var ASIN_EDGE = 0.9;
  var ASIN_SIZE = TRIG_SIZE;
  var ASIN_SCALE = (ASIN_SIZE - 1) / (2 * ASIN_EDGE);
  var ASIN_TABLE = new Float64Array(ASIN_SIZE);
  for (let i = 0; i < ASIN_SIZE; i++) {
    ASIN_TABLE[i] = Math.asin(i / (ASIN_SIZE - 1) * 2 * ASIN_EDGE - ASIN_EDGE);
  }
  var ATAN_SIZE = TRIG_SIZE;
  var ATAN_SCALE = (ATAN_SIZE - 1) / 2;
  var ATAN_TABLE = new Float64Array(ATAN_SIZE);
  for (let i = 0; i < ATAN_SIZE; i++) {
    ATAN_TABLE[i] = Math.atan(i / (ATAN_SIZE - 1) * 2 - 1);
  }

  // packages/vortex-vm/src/register.ts
  var AXIS_COUNT = 4;
  var MEJI_CELLS = 16;
  var ODU_CELLS = 256;

  // packages/vortex-vm/src/simd/module.ts
  var BASE64 = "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";
  var BIN = Uint8Array.from(atob(BASE64), (c) => c.charCodeAt(0));

  // packages/vortex-vm/src/alu.ts
  var ODU_IS_MEJI_SQUARED = ODU_CELLS === MEJI_CELLS * MEJI_CELLS;
  var HYP8_IS_HYP4_SQUARED = ODU_CELLS === 1 << 8;

  // packages/vortex-vm/src/simd.ts
  var VALIDATED_KERNELS = ["fr_sq_batch", "geodesic_batch", "ri_batch", "meji_batch"];

  // packages/vortex-vm/src/wgsl.ts
  var WGSL_LAYOUT = {
    registersPerInvocation: 2,
    bytesPerRegister: 14 * 8,
    axes: AXIS_COUNT,
    mejiCells: MEJI_CELLS
  };
  var LIMIT_KEYS = [
    "maxComputeWorkgroupSizeX",
    "maxComputeInvocationsPerWorkgroup",
    "maxComputeWorkgroupStorageSize",
    "maxStorageBufferBindingSize",
    "minSubgroupSize",
    "maxSubgroupSize"
  ];
  async function probeAdapter(gpu) {
    if (!gpu) {
      return {
        available: false,
        vendor: "none",
        architecture: "none",
        hasF64: false,
        hasSubgroups: false,
        hasSubgroupSizeControl: false,
        precision: "f32",
        bitExactWithIsa: false,
        maxWorkgroupSizeX: 0,
        maxInvocationsPerWorkgroup: 0,
        subgroupMin: null,
        subgroupMax: null,
        unavailableReason: "navigator.gpu is undefined \u2014 no WebGPU in this runtime"
      };
    }
    let adapter = null;
    try {
      adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    } catch (err) {
      return {
        available: false,
        vendor: "none",
        architecture: "none",
        hasF64: false,
        hasSubgroups: false,
        hasSubgroupSizeControl: false,
        precision: "f32",
        bitExactWithIsa: false,
        maxWorkgroupSizeX: 0,
        maxInvocationsPerWorkgroup: 0,
        subgroupMin: null,
        subgroupMax: null,
        unavailableReason: `requestAdapter threw: ${String(err)}`
      };
    }
    if (!adapter) {
      return {
        available: false,
        vendor: "none",
        architecture: "none",
        hasF64: false,
        hasSubgroups: false,
        hasSubgroupSizeControl: false,
        precision: "f32",
        bitExactWithIsa: false,
        maxWorkgroupSizeX: 0,
        maxInvocationsPerWorkgroup: 0,
        subgroupMin: null,
        subgroupMax: null,
        unavailableReason: "requestAdapter returned null \u2014 no compatible adapter"
      };
    }
    const features = adapter.features;
    const hasF64 = features.has("shader-f64");
    const hasSubgroups = features.has("subgroups");
    const hasSubgroupSizeControl = features.has("subgroup-size-control");
    let limits = {};
    let granted = features;
    for (const want of [
      [hasSubgroups && "subgroups", hasSubgroupSizeControl && "subgroup-size-control"].filter((f) => typeof f === "string"),
      []
    ]) {
      try {
        const device = await adapter.requestDevice({ requiredFeatures: want });
        limits = {};
        for (const k of LIMIT_KEYS) {
          const v = device.limits[k];
          if (typeof v === "number") limits[k] = v;
        }
        granted = device.features;
        break;
      } catch {
      }
    }
    const num = (k) => typeof limits[k] === "number" ? limits[k] : 0;
    return {
      available: true,
      vendor: adapter.info?.vendor ?? "unknown",
      architecture: adapter.info?.architecture ?? "unknown",
      hasF64,
      hasSubgroups: granted.has("subgroups"),
      hasSubgroupSizeControl: granted.has("subgroup-size-control"),
      precision: hasF64 ? "f64" : "f32",
      // The ISA is f64. An f32 kernel agrees to ~1e-7, which is close enough to pass
      // a greedy-token diff and nowhere near close enough to claim bit-exactness.
      bitExactWithIsa: hasF64,
      maxWorkgroupSizeX: num("maxComputeWorkgroupSizeX"),
      maxInvocationsPerWorkgroup: num("maxComputeInvocationsPerWorkgroup"),
      subgroupMin: typeof limits.minSubgroupSize === "number" ? limits.minSubgroupSize : null,
      subgroupMax: typeof limits.maxSubgroupSize === "number" ? limits.maxSubgroupSize : null
    };
  }
  function preflight(input) {
    const checks = [];
    const src = input.source;
    const precision = input.precision ?? "f64";
    if (precision === "f64" && /\bf64x?\d|\bf64\b/.test(src)) {
      checks.push({
        id: "f64-requires-shader-f64",
        ok: false,
        detail: "An f64 kernel needs the `shader-f64` feature, which is absent on Apple Silicon (measured: `unresolved type 'f64'`). Re-probe the adapter; if it has no `shader-f64`, this kernel must be written in f32 and gated on greedy tokens rather than bitwise equality."
      });
    }
    const hasBarrier = /workgroupBarrier\s*\(/.test(src);
    const hasReturn = /(^|[^A-Za-z0-9_])return\b/.test(src);
    const optedOut = /preflight:\s*early-return-safe/.test(src);
    checks.push({
      id: "no-early-return-in-a-barrier-kernel",
      ok: !hasBarrier || !hasReturn || optedOut,
      detail: hasBarrier && hasReturn && !optedOut ? "A barrier kernel that also returns early is the documented hazard: a thread that returns before a later workgroupBarrier() leaves the rest of the workgroup waiting forever, and a partially-exited subgroup makes subgroupAdd sum the wrong lanes \u2014 wrong numbers, no error. Compute against a clamped index and skip only the final store. Add `// preflight: early-return-safe` if this is genuinely fine." : "No barrier/early-return conflict."
    });
    if (input.usesSubgroups) {
      const ok = input.subgroupMin === 32 && input.subgroupMax === 32;
      checks.push({
        id: "subgroup-size-exactly-32",
        ok,
        detail: ok ? "A 32-lane subgroup coincides with exactly one register pair." : `Measured subgroup width is ${input.subgroupMin ?? "?"}\u2013${input.subgroupMax ?? "?"}. A 64-lane subgroup spans two register pairs and subgroupAdd silently sums both \u2014 no error, wrong numbers in every projection. Fall back to the shared-memory path.`
      });
    }
    const perEntry = input.registersPerEntry ?? [];
    checks.push({
      id: "register-width-matches-lane-pair",
      ok: perEntry.every((r) => r % WGSL_LAYOUT.registersPerInvocation === 0),
      detail: `Every entry must process a multiple of ${WGSL_LAYOUT.registersPerInvocation} registers. A f64x2 lane is ${WGSL_LAYOUT.registersPerInvocation} registers; there is no f64x4 in WGSL, so an odd count silently reinterprets.`
    });
    checks.push({
      id: "no-platform-transcendentals",
      ok: !/\b(sin|cos|tan|asin|acos|atan|pow|exp|log|exp2|log2)\s*\(/.test(src),
      detail: "WGSL transcendentals are not specified to any accuracy across vendors. This is the same portability gap the CPU port closed by tabling them, and the same reason the ISA declares them as a swappable port. A kernel that calls them is bit-identical to nothing."
    });
    checks.push({
      id: "no-digital-root-in-address",
      ok: !/\b(dr|digitalRoot|digital_root)\s*\(/.test(src) && !/\bdr\s*\(/i.test(src),
      detail: "A digital root maps all of 3-D space into 729 buckets and collides every point 9 apart. It was implemented, measured, and found to be data loss reported as a memory saving."
    });
    const missing = input.entries.filter((e) => !src.includes(e));
    checks.push({
      id: "declared-entries-present",
      ok: missing.length === 0,
      detail: missing.length === 0 ? `All ${input.entries.length} declared entry points appear in the source.` : `Missing entry point(s): ${missing.join(", ")}.`
    });
    const passed = checks.every((c) => c.ok);
    return { passed, checks, next: passed ? "isolated-kernel" : "blocked" };
  }
  async function compileOrReport(device, code) {
    const module = device.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error").map((m) => m.message);
    const warnings = info.messages.filter((m) => m.type === "warning").map((m) => m.message);
    return { ok: errors.length === 0, errors, warnings };
  }
  var PROVED_BACKENDS = {
    scalar: ["FR_DIST", "GEODESIC", "RI", "MEJI_IDX", "CHIRALITY", "ADDRESS", "KAPPA_PROJ", "ENTROPY", "CHIRAL_MARGIN"],
    "wasm-simd": [...VALIDATED_KERNELS],
    "wgsl-f64": [],
    "wgsl-f32": ["FR_DIST"],
    wgsl: []
  };

  // packages/vortex-vm/scripts/gpu-gate.ts
  function frDistRef(a, b, i) {
    let acc = 0;
    acc = acc + (a[i * 4 + 0] - b[i * 4 + 0]) * (a[i * 4 + 0] - b[i * 4 + 0]);
    acc = acc + (a[i * 4 + 1] - b[i * 4 + 1]) * (a[i * 4 + 1] - b[i * 4 + 1]);
    acc = acc + (a[i * 4 + 2] - b[i * 4 + 2]) * (a[i * 4 + 2] - b[i * 4 + 2]);
    acc = acc + (a[i * 4 + 3] - b[i * 4 + 3]) * (a[i * 4 + 3] - b[i * 4 + 3]);
    return Math.sqrt(acc);
  }
  function fixture(n) {
    const a = new Float64Array(n * 4);
    const b = new Float64Array(n * 4);
    let s = 625341585;
    const next = () => {
      s = Math.imul(s, 1664525) + 1013904223 >>> 0;
      return s / 4294967296;
    };
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 4; k++) {
        a[i * 4 + k] = next();
        b[i * 4 + k] = next();
      }
    }
    for (let k = 0; k < 4; k++) {
      a[k] = 0.5;
      b[k] = 0.5;
    }
    return { a, b };
  }
  var TOLERANCE_F32 = 1e-5;
  async function runGpuGate(gpu) {
    const lines = [];
    const say = (s) => lines.push(s);
    const caps = await probeAdapter(gpu);
    if (!caps.available) {
      return { ok: false, lines: [`UNAVAILABLE: ${caps.unavailableReason}`] };
    }
    say(`adapter          : ${caps.vendor} / ${caps.architecture}`);
    say(`precision        : ${caps.precision}`);
    say(`shader-f64       : ${caps.hasF64 ? "offered" : "NOT offered"}`);
    say(`subgroups        : ${caps.hasSubgroups} (size control: ${caps.hasSubgroupSizeControl})`);
    say(`workgroup max    : ${caps.maxWorkgroupSizeX} x ${caps.maxInvocationsPerWorkgroup}`);
    say(`bit-exact w/ ISA : ${caps.bitExactWithIsa}`);
    say(`subgroup width   : ${caps.subgroupMin ?? "?"}\u2013${caps.subgroupMax ?? "?"}`);
    const precision = caps.precision;
    const source = frDistWGSL(precision);
    const pre = preflight({
      source,
      entries: [FR_DIST_ENTRY],
      usesSubgroups: false,
      precision,
      registersPerEntry: [4]
    });
    for (const c of pre.checks) say(`preflight ${c.ok ? "ok  " : "FAIL"} ${c.id}`);
    if (!pre.passed) {
      return { ok: false, lines: [...lines, "BLOCKED at preflight \u2014 kernel must be fixed before it runs"] };
    }
    const full = gpu;
    const adapter = await full.requestAdapter({ powerPreference: "high-performance" });
    const device = await adapter.requestDevice({ requiredFeatures: [] });
    const report = await compileOrReport(device, source);
    for (const e of report.errors) say(`compile ERROR: ${e}`);
    for (const w of report.warnings) say(`compile warn : ${w}`);
    if (!report.ok) return { ok: false, lines: [...lines, "BLOCKED \u2014 the shader did not compile"] };
    say("compile          : ok");
    const n = 1024;
    const { a, b } = fixture(n);
    const St = globalThis.GPUBufferUsage;
    const src = precision === "f64" ? Float64Array : Float32Array;
    const upload = (data) => {
      const view = precision === "f64" ? new Float64Array(data) : Float32Array.from(data);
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
      layout: "auto",
      compute: { module, entryPoint: FR_DIST_ENTRY }
    });
    const bind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ab } },
        { binding: 1, resource: { buffer: bb } },
        { binding: 2, resource: { buffer: ob } }
      ]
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
    const got = Array.from(new src(rb.getMappedRange()));
    rb.unmap();
    let exact = 0;
    let worst = 0;
    let worstAt = -1;
    for (let i = 0; i < n; i++) {
      const want = frDistRef(Array.from(a), Array.from(b), i);
      if (Object.is(got[i], want)) exact++;
      const err = Math.abs(got[i] - want);
      if (err > worst) {
        worst = err;
        worstAt = i;
      }
    }
    say(`pairs            : ${n}`);
    say(`bit-identical    : ${exact}/${n}`);
    say(`max abs error    : ${worst.toExponential(3)}${worstAt >= 0 ? ` (at row ${worstAt}: gpu ${got[worstAt]} vs f64 ref ${frDistRef(Array.from(a), Array.from(b), worstAt)})` : ""}`);
    if (precision === "f64") {
      say("gate             : Object.is against the f64 reference");
      const ok2 = exact === n;
      say(ok2 ? "PASS" : `FAIL \u2014 only ${exact}/${n} bit-identical, which for f64 means a real bug`);
      return { ok: ok2, lines };
    }
    say(`gate             : |gpu \u2212 f64 ref| < ${TOLERANCE_F32} (f32 has no f64 lanes on this adapter)`);
    const ok = worst < TOLERANCE_F32 && got[0] === 0;
    say(
      ok ? `PASS \u2014 agrees to ${worst.toExponential(3)}, which is f32 precision, not ISA precision` : `FAIL \u2014 worst error ${worst.toExponential(3)} exceeds ${TOLERANCE_F32}`
    );
    return { ok, lines };
  }

  // packages/vortex-vm/scripts/gpu/entry.ts
  window.__runGate = () => runGpuGate(navigator.gpu);
})();
