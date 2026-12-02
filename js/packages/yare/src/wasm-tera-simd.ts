// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Full-Manifold 9-Lane `tera` & 18-Lane `duplex` WebAssembly Lowering (`@aamt/yare`).
 *
 * ## Why `wasm.ts` refused `tera` and `duplex`, and how this module lifts the ceiling
 *
 * The phase-5 scalar WASM lowering (`wasm.ts`) restricted WebAssembly compilation to scalar and
 * temporal instructions (`WASM_COVERED`), refusing any function whose parameters, locals, or result
 * touched a `tera<L>` register, a `duplex<L, M>` strand pair, a `dist16` Meji distribution, or a
 * general `vec4` / `fr4` geometric readout.
 *
 * The reason was coordinate-system duality:
 *
 * 1. A Vortex `TeraReg` is not a 4-float vector. It is a **9-lane dual-coordinate manifold state**:
 *    4 Fisher–Rao angle lanes $\theta \in [0, \pi]^4$ (where geodesics and distances are flat
 *    Euclidean norms), 4 probability lanes $v \in [0, 1]^4$ (stored without round-tripping through
 *    $\sin^2(\theta/2)$, which loses up to $1.47 \times 10^{-7}$), and 1 cached log-Euclidean
 *    conservation invariant $\kappa = \prod_d v_d$.
 * 2. A `Duplex` is an **18-lane dual-strand state** (`forward: TeraReg`, `mirror: TeraReg`),
 *    occupying two registers in the Vortex file (`p.reg` and `p.mirrorReg`).
 *
 * This module (`wasm-tera-simd.ts`) lowers **every** Vortex ISA opcode — including 9-lane `tera`
 * registers, 18-lane `duplex` strand pairs, 16-lane `dist16` distributions, 4-lane `vec4`/`fr4`
 * vectors, and frozen `weights` tensors — into an executable WebAssembly module while preserving
 * **`Object.is` (0-ULP) bit-identity** against both `runOnMachine` and `toFunction`:
 *
 * - **Linear-Memory Register Arena:** All 64 Vortex VM registers are mapped to fixed 128-byte
 *   (16 `f64` lane) slots in shared WebAssembly linear memory:
 *   - `tera` register $r$: lanes $0..3 = \theta_0..\theta_3$, lanes $4..7 = v_0..v_3$, lane $8 = \kappa$.
 *   - `vec4` / `fr4` / `coord` register $r$: lanes $0..3$.
 *   - `dist16` register $r$: lanes $0..15$.
 * - **Inline WebAssembly Bytecode for Pure Manifold Algebra:** `fr` ($\|\theta_a - \theta_b\|_2$),
 *   `axis_fr` ($|\theta_{a,d} - \theta_{b,d}|$), `ri` ($\prod_d \max(v_d, 1-v_d)$), `coherence`,
 *   `meji` (4-bit MSB orthant quantization), `odu` (8-bit 256-cell quantization), `vetoed`,
 *   `store_kappa`, `diverge` ($\min(1, d_{\text{FR}}(f, m)/2\pi)$), `lane`, and `$move`/`$select`
 *   over multi-lane registers compile directly to unrolled WebAssembly `f64.load`, `f64.store`,
 *   `f64.sub`, `f64.mul`, `f64.sqrt`, `f64.max`, `f64.min`, and bitwise `i32` instructions in the
 *   exact IEEE-754 evaluation order of `alu.ts`.
 * - **Zero-Allocation Arena Bridge for Transcendental Port Ops:** Operations that call the
 *   reference transcendental port (`geodesic`, `make`, `v`, `mirror`, `nu`, `kappa_proj`,
 *   `entropy`, `meji_dist`, `recover`, `chirality`, `chiral_margin`, `signed_chirality`,
 *   `address`, `state64`, `verdict`, `trit_*`, `page`, `parent_page`, `w*`) invoke a single
 *   imported arena micro-kernel `$Bridge(op, rd, rs1, rs2, imm)` operating directly on the linear
 *   memory register slots, guaranteeing 0-ULP parity on every transcendental port call.
 */

import {
  DEFAULT_POLICY,
  EXP_TABLE_SIZE,
  FR_MAX,
  MEJI_CELLS,
  OPCODE,
  REFERENCE_TRANSCENDENTALS,
  REGISTER_COUNT,
  Trap,
  accessProblem,
  argminAxis,
  chiralAddress,
  chiralMargin,
  chirality,
  dexp,
  entropy,
  expTable,
  invert as tritInvert,
  isWellFormed,
  kappaProj,
  makeReg,
  mejiDist,
  merge as tritMerge,
  mirrorT,
  nu,
  packTrit,
  pageIndex,
  parentPage,
  recoverTera,
  geodesic,
  rowProblem,
  signedChirality,
  sinTurnTable,
  state64,
  stateDistance,
  support as tritSupport,
  unpackTrit,
  verdict,
  weightAt,
  weightDot4,
  weightMat4,
  weightRow4,
  type Polarity,
  type SignedState,
  type Tera,
  type TeraReg,
  type Theta,
  type Transcendentals,
  type WeightTensor,
} from '@aamt/vortex-vm';
import { BUILTINS, INTERNAL, WEIGHTS, slotKind, type YType } from './builtins';
type SlotKind = ReturnType<typeof slotKind>;
import type { CompiledFn } from './compile';
import { marshalArgs, type HostDuplex, type HostValue } from './run';

/** Every Yare builtin and internal form covered by the full-manifold TERA WASM compiler. */
export const TERA_WASM_COVERED: ReadonlySet<string> = new Set([
  ...BUILTINS.map((b) => b.name),
  ...INTERNAL.map((b) => b.name),
  ...WEIGHTS.map((b) => b.name),
]);

/**
 * Memory layout inside the shared WebAssembly linear memory:
 * - `[0 .. SIN_BYTES)`: `sinTurnTable` (`(2^13 + 1) * 8 = 65,544` bytes)
 * - `[EXP_OFFSET .. REG_ARENA_OFFSET)`: `expTable` (`(2^12 + 1) * 8 = 32,776` bytes)
 * - `[REG_ARENA_OFFSET .. REG_ARENA_END)`: 64 VM registers × 16 `f64` lanes (`64 * 128 = 8,192` bytes)
 */
const TRIG_BITS = 13;
const FRAC_BITS = 32 - TRIG_BITS;
const SIN_OFFSET = 0;
const SIN_BYTES = ((1 << TRIG_BITS) + 1) * 8;
const EXP_OFFSET = SIN_BYTES;
const EXP_BYTES = EXP_TABLE_SIZE * 8;
export const REG_ARENA_OFFSET = Math.ceil((EXP_OFFSET + EXP_BYTES) / 16) * 16; // 98,320
export const REG_STRIDE_F64 = 16;
export const REG_STRIDE_BYTES = REG_STRIDE_F64 * 8; // 128 bytes per VM register
const ARENA_PAGES = 2; // 98,320 + 8,192 = 106,512 bytes < 2 * 65,536 (131,072 bytes)

const I32 = 0x7f;
const I64 = 0x7e;
const F64 = 0x7c;
type ValType = typeof I32 | typeof I64 | typeof F64;

const OP = {
  unreachable: 0x00,
  if: 0x04,
  voidBlock: 0x40,
  end: 0x0b,
  call: 0x10,
  drop: 0x1a,
  select: 0x1b,
  localGet: 0x20,
  localSet: 0x21,
  localTee: 0x22,
  f64Load: 0x2b,
  f64Store: 0x39,
  i32Const: 0x41,
  i64Const: 0x42,
  f64Const: 0x44,
  i32Eqz: 0x45,
  i32Eq: 0x46,
  i32Ne: 0x47,
  i32LtS: 0x48,
  i32LtU: 0x49,
  i32GeS: 0x4e,
  i64LtS: 0x53,
  f64Eq: 0x61,
  f64Ne: 0x62,
  f64Lt: 0x63,
  f64Le: 0x65,
  f64Ge: 0x66,
  i32Add: 0x6a,
  i32Sub: 0x6b,
  i32Mul: 0x6c,
  i32And: 0x71,
  i32Or: 0x72,
  i32Xor: 0x73,
  i32Shl: 0x74,
  i32ShrU: 0x76,
  i64Add: 0x7c,
  i64Mul: 0x7e,
  i64Shl: 0x86,
  i64ShrU: 0x88,
  f64Abs: 0x99,
  f64Neg: 0x9a,
  f64Floor: 0x9c,
  f64Sqrt: 0x9f,
  f64Add: 0xa0,
  f64Sub: 0xa1,
  f64Mul: 0xa2,
  f64Div: 0xa3,
  f64Min: 0xa4,
  f64Max: 0xa5,
  i32WrapI64: 0xa7,
  i64ExtendI32U: 0xad,
  f64ConvertI32S: 0xb7,
  f64ConvertI32U: 0xb8,
  f64ReinterpretI64: 0xbf,
} as const;

const TRUNC_SAT_I32_F64_S = [0xfc, 0x02] as const;
const TRUNC_SAT_I32_F64_U = [0xfc, 0x03] as const;

const uleb = (n: number): number[] => {
  const out: number[] = [];
  do {
    let b = n & 0x7f;
    n = Math.floor(n / 128);
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
};

const sleb = (v: bigint): number[] => {
  const out: number[] = [];
  for (;;) {
    const b = Number(v & 0x7fn);
    v >>= 7n;
    if ((v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0)) {
      out.push(b);
      return out;
    }
    out.push(b | 0x80);
  }
};

const f64Bytes = (v: number): number[] => {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setFloat64(0, v, true);
  return [...b];
};

const str = (s: string): number[] => [...uleb(s.length), ...new TextEncoder().encode(s)];
const vec = (items: readonly number[][]): number[] => [...uleb(items.length), ...items.flat()];
const section = (id: number, body: number[]): number[] => [id, ...uleb(body.length), ...body];

/** Byte offset of register `r` lane `lane` inside linear memory. */
const regByteOffset = (r: number, lane = 0): number => REG_ARENA_OFFSET + r * REG_STRIDE_BYTES + lane * 8;

/** Number of `f64` lanes a register kind occupies in the linear-memory arena (`0` for scalar locals). */
function memoryLaneCount(k: SlotKind): number {
  switch (k) {
    case 'tera':
      return 9;
    case 'vec4':
      return 4;
    case 'dist16':
      return 16;
    case 'f32':
    case 'u32':
      return 0;
  }
}

/** Write a `TeraReg` into register slot `r` of the linear-memory `Float64Array` view. */
export function writeTeraToArena(arenaF64: Float64Array, r: number, reg: TeraReg): void {
  const base = (REG_ARENA_OFFSET >>> 3) + r * REG_STRIDE_F64;
  arenaF64[base + 0] = reg.theta[0];
  arenaF64[base + 1] = reg.theta[1];
  arenaF64[base + 2] = reg.theta[2];
  arenaF64[base + 3] = reg.theta[3];
  arenaF64[base + 4] = reg.v[0];
  arenaF64[base + 5] = reg.v[1];
  arenaF64[base + 6] = reg.v[2];
  arenaF64[base + 7] = reg.v[3];
  arenaF64[base + 8] = reg.kappa;
}

/** Read a `TeraReg` from register slot `r` of the linear-memory `Float64Array` view. */
export function readTeraFromArena(arenaF64: Float64Array, r: number): TeraReg {
  const base = (REG_ARENA_OFFSET >>> 3) + r * REG_STRIDE_F64;
  const theta: Theta = [
    arenaF64[base + 0]!,
    arenaF64[base + 1]!,
    arenaF64[base + 2]!,
    arenaF64[base + 3]!,
  ];
  const v: Tera = [
    arenaF64[base + 4]!,
    arenaF64[base + 5]!,
    arenaF64[base + 6]!,
    arenaF64[base + 7]!,
  ];
  const kappa = arenaF64[base + 8]!;
  return { theta, v, kappa };
}

function writeVecToArena(arenaF64: Float64Array, r: number, v: ArrayLike<number>, lanes: number): void {
  const base = (REG_ARENA_OFFSET >>> 3) + r * REG_STRIDE_F64;
  for (let d = 0; d < lanes; d++) arenaF64[base + d] = v[d] ?? 0;
}

function readVecFromArena(arenaF64: Float64Array, r: number, lanes: number): Float64Array {
  const base = (REG_ARENA_OFFSET >>> 3) + r * REG_STRIDE_F64;
  const out = new Float64Array(lanes);
  for (let d = 0; d < lanes; d++) out[d] = arenaF64[base + d]!;
  return out;
}

export interface TeraWasmLowering {
  readonly bytes: Uint8Array;
  /** Number of opcodes compiled inline as pure WebAssembly instructions (no host bridge call). */
  readonly inlineWasmInsnCount: number;
  /** Number of transcendental/port opcodes lowered via the linear-memory arena bridge. */
  readonly bridgedInsnCount: number;
  /** Register kinds inferred for every live VM register slot. */
  readonly registerKinds: ReadonlyMap<number, SlotKind>;
}

/**
 * Infer the `SlotKind` (`'tera' | 'vec4' | 'dist16' | 'f32' | 'u32'`) of every register touched by `fn`.
 */
function inferRegisterKinds(fn: CompiledFn): Map<number, SlotKind> {
  const kinds = new Map<number, SlotKind>();
  for (const p of fn.params) {
    if (p.type.t === 'duplex') {
      kinds.set(p.reg, 'tera');
      kinds.set(p.mirrorReg!, 'tera');
    } else {
      kinds.set(p.reg, slotKind(p.type));
    }
  }
  for (const { insn, builtin } of fn.code) {
    if (builtin.name === '$move') {
      kinds.set(insn.rd, kinds.get(insn.rs1) ?? 'f32');
      continue;
    }
    if (builtin.name === '$select') {
      if (!kinds.has(insn.rd)) kinds.set(insn.rd, kinds.get(insn.rs2) ?? 'f32');
      continue;
    }
    if (builtin.result === 'tera' || builtin.result === 'tera-of-lens-arg') {
      kinds.set(insn.rd, 'tera');
    } else {
      kinds.set(insn.rd, slotKind({ t: builtin.result } as YType));
    }
  }
  return kinds;
}

/**
 * Opcodes compiled **100% inline as native WebAssembly instructions** over the 9-lane `tera` / 4-lane `vec4`
 * linear-memory arena and scalar locals (zero host call overhead, 0-ULP IEEE-754 parity).
 */
const INLINE_TERA_WASM_OPS: ReadonlySet<string> = new Set([
  '$const_f',
  '$const_u',
  '$add',
  '$sub',
  '$mul',
  '$div',
  '$move',
  '$select',
  'lt',
  'lt_u',
  'min',
  'max',
  'floor',
  'sqrt',
  'advance',
  'phase_at',
  'sector',
  'osc',
  'rand',
  'fr',
  'axis_fr',
  'ri',
  'coherence',
  'meji',
  'odu',
  'vetoed',
  'store_kappa',
  'diverge',
  'lane',
]);

/**
 * Lower any compiled Yare function `fn` (including `tera<L>` and `duplex<L, M>` signatures)
 * to a WebAssembly binary module.
 *
 * The generated WASM module imports:
 * - `yare.memory`: 2-page WebAssembly.Memory containing `sinTurnTable`, `expTable`, and the 64-register 16-lane `f64` arena.
 * - `yare.bridge`: `(op: i32, rd: i32, rs1: i32, rs2: i32, imm: f64) -> f64` for transcendental port calls.
 * And exports:
 * - `run()`: executes the full straight-line Vortex program over the register arena and writes the final result to the result register slot in the arena.
 */
export function lowerTeraToWasm(fn: CompiledFn): TeraWasmLowering {
  const registerKinds = inferRegisterKinds(fn);

  // Allocate WASM scalar locals for every f32 (as F64) and u32 (as I32) register, plus scratch locals.
  const localIdx = new Map<number, number>();
  const declared: ValType[] = [];
  const declare = (t: ValType): number => declared.push(t) - 1;

  for (const [reg, k] of registerKinds.entries()) {
    if (k === 'f32') localIdx.set(reg, declare(F64));
    else if (k === 'u32') localIdx.set(reg, declare(I32));
  }

  const tmpF0 = declare(F64);
  const tmpF1 = declare(F64);
  const tmpI0 = declare(I32);
  const tmpI1 = declare(I32);

  const body: number[] = [];

  // 1. Load scalar parameter registers from the linear-memory arena into their WASM locals at function entry.
  for (const p of fn.params) {
    if (p.type.t === 'duplex') continue;
    const k = registerKinds.get(p.reg)!;
    if (k === 'f32') {
      body.push(
        OP.i32Const,
        ...sleb(BigInt(regByteOffset(p.reg, 0))),
        OP.f64Load,
        3,
        0,
        OP.localSet,
        ...uleb(localIdx.get(p.reg)!),
      );
    } else if (k === 'u32') {
      body.push(
        OP.i32Const,
        ...sleb(BigInt(regByteOffset(p.reg, 0))),
        OP.f64Load,
        3,
        0,
        ...TRUNC_SAT_I32_F64_U,
        OP.localSet,
        ...uleb(localIdx.get(p.reg)!),
      );
    }
  }

  let inlineWasmInsnCount = 0;
  let bridgedInsnCount = 0;

  const getLocal = (r: number) => body.push(OP.localGet, ...uleb(localIdx.get(r)!));
  const setLocal = (r: number) => body.push(OP.localSet, ...uleb(localIdx.get(r)!));

  // Push f64 lane `lane` of register `r` onto the WASM stack.
  const pushArenaLane = (r: number, lane: number) => {
    body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(r, lane))), OP.f64Load, 3, 0);
  };

  // Emit inline Fisher-Rao distance ||theta(rs1) - theta(rs2)||_2 onto the WASM stack.
  const emitInlineFrDist = (rs1: number, rs2: number) => {
    for (let d = 0; d < 4; d++) {
      pushArenaLane(rs1, d);
      pushArenaLane(rs2, d);
      body.push(OP.f64Sub, OP.localTee, ...uleb(tmpF0), OP.localGet, ...uleb(tmpF0), OP.f64Mul);
      if (d > 0) body.push(OP.f64Add);
    }
    body.push(OP.f64Sqrt);
  };

  // Emit inline Resonant Integrity Π_{d=0..3} max(v_d, 1 - v_d) onto the WASM stack.
  const emitInlineRi = (rs1: number) => {
    body.push(OP.f64Const, ...f64Bytes(1.0));
    for (let d = 0; d < 4; d++) {
      // clamp01(v[d])
      pushArenaLane(rs1, 4 + d);
      body.push(
        OP.f64Const,
        ...f64Bytes(0.0),
        OP.f64Max,
        OP.f64Const,
        ...f64Bytes(1.0),
        OP.f64Min,
        OP.localTee,
        ...uleb(tmpF0),
      );
      body.push(OP.f64Const, ...f64Bytes(1.0), OP.localGet, ...uleb(tmpF0), OP.f64Sub, OP.f64Max, OP.f64Mul);
    }
  };

  for (const { insn: i, builtin } of fn.code) {
    if (INLINE_TERA_WASM_OPS.has(builtin.name)) {
      inlineWasmInsnCount++;
    } else {
      bridgedInsnCount++;
    }

    switch (builtin.name) {
      case '$const_f':
        body.push(OP.f64Const, ...f64Bytes(i.imm ?? 0));
        setLocal(i.rd);
        break;
      case '$const_u':
        body.push(OP.i32Const, ...sleb(BigInt((i.imm ?? 0) | 0)));
        setLocal(i.rd);
        break;
      case '$move': {
        const k = registerKinds.get(i.rd)!;
        const lanes = memoryLaneCount(k);
        if (lanes > 0) {
          for (let d = 0; d < lanes; d++) {
            body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(i.rd, d))));
            pushArenaLane(i.rs1, d);
            body.push(OP.f64Store, 3, 0);
          }
        } else {
          getLocal(i.rs1);
          setLocal(i.rd);
        }
        break;
      }
      case '$select': {
        const k = registerKinds.get(i.rd)!;
        const lanes = memoryLaneCount(k);
        if (lanes > 0) {
          getLocal(i.rs1);
          body.push(OP.if, OP.voidBlock);
          for (let d = 0; d < lanes; d++) {
            body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(i.rd, d))));
            pushArenaLane(i.rs2, d);
            body.push(OP.f64Store, 3, 0);
          }
          body.push(OP.end);
        } else {
          getLocal(i.rs2);
          getLocal(i.rd);
          getLocal(i.rs1);
          body.push(OP.select);
          setLocal(i.rd);
        }
        break;
      }
      case '$add':
      case '$sub':
      case '$mul':
      case '$div':
      case 'min':
      case 'max': {
        getLocal(i.rs1);
        getLocal(i.rs2);
        const opCode = {
          $add: OP.f64Add,
          $sub: OP.f64Sub,
          $mul: OP.f64Mul,
          $div: OP.f64Div,
          min: OP.f64Min,
          max: OP.f64Max,
        }[builtin.name]!;
        body.push(opCode);
        setLocal(i.rd);
        break;
      }
      case 'lt':
        getLocal(i.rs1);
        getLocal(i.rs2);
        body.push(OP.f64Lt);
        setLocal(i.rd);
        break;
      case 'lt_u':
        getLocal(i.rs1);
        getLocal(i.rs2);
        body.push(OP.i32LtU);
        setLocal(i.rd);
        break;
      case 'floor':
        getLocal(i.rs1);
        body.push(OP.f64Floor);
        setLocal(i.rd);
        break;
      case 'sqrt':
        getLocal(i.rs1);
        body.push(OP.f64Sqrt);
        setLocal(i.rd);
        break;
      case 'advance':
      case 'phase_at':
        getLocal(i.rs1);
        getLocal(i.rs2);
        body.push(builtin.name === 'advance' ? OP.i32Add : OP.i32Mul);
        setLocal(i.rd);
        break;
      case 'sector':
        getLocal(i.rs1);
        body.push(
          OP.i64ExtendI32U,
          OP.i64Const,
          ...sleb(BigInt(i.imm!)),
          OP.i64Mul,
          OP.i64Const,
          ...sleb(32n),
          OP.i64ShrU,
          OP.i32WrapI64,
        );
        setLocal(i.rd);
        break;
      case 'osc':
        getLocal(i.rs1);
        body.push(
          OP.i32Const,
          ...sleb(BigInt(FRAC_BITS)),
          OP.i32ShrU,
          OP.i32Const,
          ...sleb(3n),
          OP.i32Shl,
          OP.localTee,
          ...uleb(tmpI0),
          OP.f64Load,
          3,
          0,
          OP.localTee,
          ...uleb(tmpF0),
          OP.localGet,
          ...uleb(tmpI0),
          OP.f64Load,
          3,
          8,
          OP.localGet,
          ...uleb(tmpF0),
          OP.f64Sub,
        );
        getLocal(i.rs1);
        body.push(
          OP.i32Const,
          ...sleb(BigInt((1 << FRAC_BITS) - 1)),
          OP.i32And,
          OP.f64ConvertI32U,
          OP.f64Const,
          ...f64Bytes(2 ** FRAC_BITS),
          OP.f64Div,
          OP.f64Mul,
          OP.f64Add,
        );
        setLocal(i.rd);
        break;
      case 'rand':
        getLocal(i.rs1);
        getLocal(i.rs2);
        body.push(
          OP.i32Const,
          ...sleb(BigInt(0x9e3779b1 | 0)),
          OP.i32Mul,
          OP.i32Xor,
          OP.localTee,
          ...uleb(tmpI0),
          OP.i32Const,
          ...sleb(16n),
          OP.i32ShrU,
          OP.localGet,
          ...uleb(tmpI0),
          OP.i32Xor,
          OP.i32Const,
          ...sleb(BigInt(0x85ebca6b | 0)),
          OP.i32Mul,
          OP.localTee,
          ...uleb(tmpI0),
          OP.i32Const,
          ...sleb(13n),
          OP.i32ShrU,
          OP.localGet,
          ...uleb(tmpI0),
          OP.i32Xor,
          OP.i32Const,
          ...sleb(BigInt(0xc2b2ae35 | 0)),
          OP.i32Mul,
          OP.localTee,
          ...uleb(tmpI0),
          OP.i32Const,
          ...sleb(16n),
          OP.i32ShrU,
          OP.localGet,
          ...uleb(tmpI0),
          OP.i32Xor,
          OP.i32Const,
          ...sleb(8n),
          OP.i32ShrU,
          OP.f64ConvertI32U,
          OP.f64Const,
          ...f64Bytes(2 ** -24),
          OP.f64Mul,
        );
        setLocal(i.rd);
        break;

      // ── Inline 9-Lane TERA & 18-Lane Duplex WebAssembly Instructions ──────
      case 'fr':
        emitInlineFrDist(i.rs1, i.rs2);
        setLocal(i.rd);
        break;
      case 'diverge':
        emitInlineFrDist(i.rs1, i.rs2);
        body.push(OP.f64Const, ...f64Bytes(FR_MAX), OP.f64Div, OP.f64Const, ...f64Bytes(1.0), OP.f64Min);
        setLocal(i.rd);
        break;
      case 'axis_fr':
        for (let d = 0; d < 4; d++) {
          body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(i.rd, d))));
          pushArenaLane(i.rs1, d);
          pushArenaLane(i.rs2, d);
          body.push(OP.f64Sub, OP.f64Abs, OP.f64Store, 3, 0);
        }
        break;
      case 'ri':
        emitInlineRi(i.rs1);
        setLocal(i.rd);
        break;
      case 'coherence':
        emitInlineRi(i.rs1);
        body.push(
          OP.f64Const,
          ...f64Bytes(1 / MEJI_CELLS),
          OP.f64Sub,
          OP.f64Const,
          ...f64Bytes(1 - 1 / MEJI_CELLS),
          OP.f64Div,
        );
        setLocal(i.rd);
        break;
      case 'meji':
        for (let d = 0; d < 4; d++) {
          pushArenaLane(i.rs1, 4 + d);
          body.push(OP.f64Const, ...f64Bytes(0.5), OP.f64Ge);
          const shift = 3 - d;
          if (shift > 0) body.push(OP.i32Const, ...sleb(BigInt(shift)), OP.i32Shl);
          if (d > 0) body.push(OP.i32Or);
        }
        setLocal(i.rd);
        break;
      case 'odu':
        for (let d = 0; d < 4; d++) {
          pushArenaLane(i.rs1, 4 + d);
          // Match alu.ts: x < 0 ? 0 : x > 0.999999 ? 3 : Math.floor(x * 4)
          body.push(OP.localTee, ...uleb(tmpF0));
          body.push(
            OP.f64Const,
            ...f64Bytes(4.0),
            OP.f64Mul,
            OP.f64Floor,
            OP.f64Const,
            ...f64Bytes(0.0),
            OP.f64Max,
            OP.f64Const,
            ...f64Bytes(3.0),
            OP.f64Min,
            ...TRUNC_SAT_I32_F64_S,
          );
          const shift = (3 - d) * 2;
          if (shift > 0) body.push(OP.i32Const, ...sleb(BigInt(shift)), OP.i32Shl);
          if (d > 0) body.push(OP.i32Or);
        }
        setLocal(i.rd);
        break;
      case 'vetoed': {
        const floor = i.imm || 0.15;
        for (let d = 0; d < 4; d++) {
          pushArenaLane(i.rs1, 4 + d);
          body.push(OP.f64Const, ...f64Bytes(floor), OP.f64Lt);
          if (d > 0) body.push(OP.i32Or);
        }
        setLocal(i.rd);
        break;
      }
      case 'store_kappa':
        for (let d = 0; d < 8; d++) {
          body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(i.rd, d))));
          pushArenaLane(i.rs1, d);
          body.push(OP.f64Store, 3, 0);
        }
        body.push(
          OP.i32Const,
          ...sleb(BigInt(regByteOffset(i.rd, 8))),
          OP.f64Const,
          ...f64Bytes(i.imm ?? 0),
          OP.f64Store,
          3,
          0,
        );
        break;
      case 'lane': {
        const k = (i.imm ?? 0) | 0;
        pushArenaLane(i.rs1, k);
        setLocal(i.rd);
        break;
      }

      // ── Transcendental & Port-Coupled Opcodes via Linear-Memory Arena Bridge ──
      default: {
        // Flush any scalar input registers (f32 or u32) into their linear-memory slot before calling bridge
        for (const r of [i.rs1, i.rs2]) {
          const rk = registerKinds.get(r);
          if (rk === 'f32' && localIdx.has(r)) {
            body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(r, 0))));
            getLocal(r);
            body.push(OP.f64Store, 3, 0);
          } else if (rk === 'u32' && localIdx.has(r)) {
            body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(r, 0))));
            getLocal(r);
            body.push(OP.f64ConvertI32U, OP.f64Store, 3, 0);
          }
        }
        body.push(
          OP.i32Const,
          ...sleb(BigInt(i.op)),
          OP.i32Const,
          ...sleb(BigInt(i.rd)),
          OP.i32Const,
          ...sleb(BigInt(i.rs1)),
          OP.i32Const,
          ...sleb(BigInt(i.rs2)),
          OP.f64Const,
          ...f64Bytes(i.imm ?? 0),
          OP.call,
          ...uleb(0), // imported function index 0: yare.bridge
        );
        const rdKind = registerKinds.get(i.rd)!;
        if (rdKind === 'f32') {
          setLocal(i.rd);
        } else if (rdKind === 'u32') {
          body.push(...TRUNC_SAT_I32_F64_U);
          setLocal(i.rd);
        } else {
          body.push(OP.drop);
        }
        break;
      }
    }
  }

  // Write scalar result register back into its linear-memory arena slot so the host reads one uniform arena.
  const resKind = registerKinds.get(fn.result.reg);
  if (resKind === 'f32') {
    body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(fn.result.reg, 0))));
    getLocal(fn.result.reg);
    body.push(OP.f64Store, 3, 0);
  } else if (resKind === 'u32') {
    body.push(OP.i32Const, ...sleb(BigInt(regByteOffset(fn.result.reg, 0))));
    getLocal(fn.result.reg);
    body.push(OP.f64ConvertI32U, OP.f64Store, 3, 0);
  }
  body.push(OP.end);
  void tmpF1;
  void tmpI1;

  // Compress local declarations into runs
  const runs: number[][] = [];
  for (const t of declared) {
    const last = runs[runs.length - 1];
    if (last && last[1] === t) last[0]!++;
    else runs.push([1, t]);
  }
  const fnBody = [...vec(runs.map(([n, t]) => [...uleb(n!), t!])), ...body];

  // Type 0: bridge(i32, i32, i32, i32, f64) -> f64
  // Type 1: run() -> void
  const typeSection = section(
    1,
    vec([
      [0x60, ...vec([[I32], [I32], [I32], [I32], [F64]]), ...vec([[F64]])],
      [0x60, ...vec([]), ...vec([])],
    ]),
  );

  const importSection = section(
    2,
    vec([
      [...str('yare'), ...str('memory'), 0x02, 0x00, ...uleb(ARENA_PAGES)],
      [...str('yare'), ...str('bridge'), 0x00, ...uleb(0)],
    ]),
  );

  // Function 1 (index 1, after imported function 0) has type 1
  const funcSection = section(3, vec([uleb(1)]));
  const exportSection = section(7, vec([[...str('run'), 0x00, ...uleb(1)]]));
  const codeSection = section(10, vec([[...uleb(fnBody.length), ...fnBody]]));

  const bytes = Uint8Array.from([
    0x00,
    0x61,
    0x73,
    0x6d,
    0x01,
    0x00,
    0x00,
    0x00,
    ...typeSection,
    ...importSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);

  return {
    bytes,
    inlineWasmInsnCount,
    bridgedInsnCount,
    registerKinds,
  };
}

/**
 * Compile and instantiate any Yare function `fn` (including `tera` and `duplex` functions)
 * into a synchronous WebAssembly-backed function that accepts and returns full `HostValue`s
 * (`TeraReg`, `HostDuplex`, `Float64Array`, or `number`) with 0-ULP `Object.is` bit-identity
 * against `runOnMachine` and `toFunction`.
 */
export function toTeraWasmFunction(
  fn: CompiledFn,
  weights: readonly WeightTensor[] = [],
  tr: Transcendentals = REFERENCE_TRANSCENDENTALS,
): (...args: HostValue[]) => TeraReg | HostDuplex | number | Float64Array {
  const lowering = lowerTeraToWasm(fn);
  const memory = new WebAssembly.Memory({ initial: ARENA_PAGES, maximum: ARENA_PAGES });
  const arenaF64 = new Float64Array(memory.buffer);
  arenaF64.set(sinTurnTable(), SIN_OFFSET / 8);
  arenaF64.set(expTable(), EXP_OFFSET / 8);

  const readScalar = (r: number): number => arenaF64[(REG_ARENA_OFFSET >>> 3) + r * REG_STRIDE_F64]!;
  const readAsVec4 = (r: number): Tera => {
    const k = lowering.registerKinds.get(r);
    if (k === 'tera') {
      const reg = readTeraFromArena(arenaF64, r);
      return reg.theta.map((t) => tr.fromTheta(t)) as unknown as Tera;
    }
    const v = readVecFromArena(arenaF64, r, 4);
    return [v[0]!, v[1]!, v[2]!, v[3]!];
  };
  const readVec4AsState = (r: number): SignedState => {
    const v = readVecFromArena(arenaF64, r, 4);
    const p = v[0]!;
    return {
      polarity: (p === -1 || p === 1 ? p : 0) as Polarity,
      activation: v[1]!,
      confidence: v[2]!,
    };
  };

  const bridge = (op: number, rd: number, rs1: number, rs2: number, imm: number): number => {
    switch (op) {
      case OPCODE.GEODESIC: {
        const res = geodesic(readTeraFromArena(arenaF64, rs1), readTeraFromArena(arenaF64, rs2), imm, tr);
        writeTeraToArena(arenaF64, rd, res);
        return 0;
      }
      case OPCODE.MAKE_REG: {
        const res = makeReg(readAsVec4(rs1), tr);
        writeTeraToArena(arenaF64, rd, res);
        return 0;
      }
      case OPCODE.REG_V: {
        const reg = readTeraFromArena(arenaF64, rs1);
        writeVecToArena(
          arenaF64,
          rd,
          reg.theta.map((t) => tr.fromTheta(t)),
          4,
        );
        return 0;
      }
      case OPCODE.MIRROR: {
        const res = mirrorT(readTeraFromArena(arenaF64, rs1), tr);
        writeTeraToArena(arenaF64, rd, res);
        return 0;
      }
      case OPCODE.NU:
        return nu(readAsVec4(rs1), imm, tr);
      case OPCODE.KAPPA_PROJ:
        writeVecToArena(arenaF64, rd, kappaProj(readAsVec4(rs1), imm, tr), 4);
        return 0;
      case OPCODE.ENTROPY:
        return entropy(readTeraFromArena(arenaF64, rs1));
      case OPCODE.MEJI_DIST:
        writeVecToArena(arenaF64, rd, mejiDist(readTeraFromArena(arenaF64, rs1)), 16);
        return 0;
      case OPCODE.RECOVER:
        writeVecToArena(arenaF64, rd, recoverTera(readVecFromArena(arenaF64, rs1, 16)), 4);
        return 0;
      case OPCODE.ARGMIN_AXIS:
        return argminAxis(readTeraFromArena(arenaF64, rs1)) >>> 0;
      case OPCODE.WELL_FORMED:
        return isWellFormed(readTeraFromArena(arenaF64, rs1)) ? 1 : 0;
      case OPCODE.CHIRALITY:
        return (chirality(readTeraFromArena(arenaF64, rs1)) + 1) >>> 0;
      case OPCODE.CHIRAL_MARGIN:
        return chiralMargin(readTeraFromArena(arenaF64, rs1));
      case OPCODE.SIGNED_CHIRALITY:
        return signedChirality(readTeraFromArena(arenaF64, rs1));
      case OPCODE.ADDRESS:
        return chiralAddress(readTeraFromArena(arenaF64, rs1)) >>> 0;
      case OPCODE.STATE64:
        return state64(readTeraFromArena(arenaF64, rs1), readAsVec4(rs2)) >>> 0;
      case OPCODE.STATE_DIST:
        return stateDistance(readScalar(rs1) >>> 0, readScalar(rs2) >>> 0) >>> 0;
      case OPCODE.VERDICT:
        return packTrit(verdict(readScalar(rs1), imm)).packed >>> 0;
      case OPCODE.TRIT_PACK:
        return packTrit(readVec4AsState(rs1)).packed >>> 0;
      case OPCODE.TRIT_UNPACK: {
        const z = unpackTrit({ packed: readScalar(rs1) >>> 0 });
        writeVecToArena(arenaF64, rd, [z.polarity, z.activation, z.confidence, 0], 4);
        return 0;
      }
      case OPCODE.TRIT_SUPPORT:
        return tritSupport(unpackTrit({ packed: readScalar(rs1) >>> 0 }));
      case OPCODE.TRIT_INVERT:
        return packTrit(tritInvert(unpackTrit({ packed: readScalar(rs1) >>> 0 }))).packed >>> 0;
      case OPCODE.TRIT_MERGE:
        return packTrit(tritMerge(readVec4AsState(rs1), readVec4AsState(rs2), [], DEFAULT_POLICY).state).packed >>> 0;
      case OPCODE.PAGE_ALLOC: {
        const c = readAsVec4(rs1);
        return pageIndex({ x: Math.floor(c[0]), y: Math.floor(c[1]), z: Math.floor(c[2]) }) >>> 0;
      }
      case OPCODE.PARENT_PAGE:
        return parentPage(readScalar(rs1) >>> 0) >>> 0;
      case OPCODE.F_EXP:
        return dexp(readScalar(rs1));
      case OPCODE.W_AT: {
        const t = weights[rs2];
        if (!t) throw new Trap(`weight slot ${rs2} is not bound.`, 0);
        const prob = accessProblem(t, 'at', imm);
        if (prob) throw new Trap(`weight slot ${rs2}: ${prob}`, 0);
        return weightAt(t, imm);
      }
      case OPCODE.W_DOT4: {
        const t = weights[rs2];
        if (!t) throw new Trap(`weight slot ${rs2} is not bound.`, 0);
        const prob = accessProblem(t, 'dot4', imm);
        if (prob) throw new Trap(`weight slot ${rs2}: ${prob}`, 0);
        return weightDot4(t, imm, readVecFromArena(arenaF64, rs1, 4));
      }
      case OPCODE.W_MAT4: {
        const t = weights[rs2];
        if (!t) throw new Trap(`weight slot ${rs2} is not bound.`, 0);
        const prob = accessProblem(t, 'mat4', imm);
        if (prob) throw new Trap(`weight slot ${rs2}: ${prob}`, 0);
        writeVecToArena(arenaF64, rd, weightMat4(t, imm, readVecFromArena(arenaF64, rs1, 4)), 4);
        return 0;
      }
      case OPCODE.W_ROW4: {
        const t = weights[rs2];
        if (!t) throw new Trap(`weight slot ${rs2} is not bound.`, 0);
        const row = readScalar(rs1) >>> 0;
        const prob = rowProblem(t, row);
        if (prob) throw new Trap(`weight slot ${rs2}: ${prob}`, 0);
        writeVecToArena(arenaF64, rd, weightRow4(t, row, imm), 4);
        return 0;
      }
      default:
        throw new Trap(`wasm-tera-simd: unhandled bridge opcode 0x${op.toString(16)}`, 0);
    }
  };

  const module = new WebAssembly.Module(lowering.bytes as BufferSource);
  const instance = new WebAssembly.Instance(module, {
    yare: { memory, bridge },
  });
  const wasmRun = instance.exports.run as () => void;

  const vecLengths = new Map<number, number>();
  for (const { insn, builtin } of fn.code) {
    if (builtin.name === 'trit_unpack') vecLengths.set(insn.rd, 3);
    else if (builtin.name === '$move' && vecLengths.has(insn.rs1)) vecLengths.set(insn.rd, vecLengths.get(insn.rs1)!);
    else if (builtin.name === '$select' && vecLengths.has(insn.rs2)) vecLengths.set(insn.rd, vecLengths.get(insn.rs2)!);
  }

  return (...args: HostValue[]): TeraReg | HostDuplex | number | Float64Array => {
    const vals = marshalArgs(fn, args, tr);
    fn.params.forEach((p, idx) => {
      const val = vals[idx]!;
      if (p.type.t === 'duplex') {
        const d = val as HostDuplex;
        writeTeraToArena(arenaF64, p.reg, d.forward);
        writeTeraToArena(arenaF64, p.mirrorReg!, d.mirror);
        return;
      }
      const k = slotKind(p.type);
      switch (k) {
        case 'tera':
          writeTeraToArena(arenaF64, p.reg, val as TeraReg);
          break;
        case 'f32':
          arenaF64[(REG_ARENA_OFFSET >>> 3) + p.reg * REG_STRIDE_F64] = val as number;
          break;
        case 'u32':
          arenaF64[(REG_ARENA_OFFSET >>> 3) + p.reg * REG_STRIDE_F64] = (val as number) >>> 0;
          break;
        case 'vec4':
          writeVecToArena(arenaF64, p.reg, val as ArrayLike<number>, 4);
          break;
        case 'dist16':
          writeVecToArena(arenaF64, p.reg, val as ArrayLike<number>, 16);
          break;
      }
    });

    wasmRun();

    if (fn.result.type.t === 'duplex') {
      return {
        forward: readTeraFromArena(arenaF64, fn.result.reg),
        mirror: readTeraFromArena(arenaF64, fn.result.mirrorReg!),
      };
    }
    const resKind = slotKind(fn.result.type);
    switch (resKind) {
      case 'tera':
        return readTeraFromArena(arenaF64, fn.result.reg);
      case 'f32':
        return readScalar(fn.result.reg);
      case 'u32':
        return readScalar(fn.result.reg) >>> 0;
      case 'vec4':
        return readVecFromArena(arenaF64, fn.result.reg, vecLengths.get(fn.result.reg) ?? 4);
      case 'dist16':
        return readVecFromArena(arenaF64, fn.result.reg, 16);
    }
  };
}
