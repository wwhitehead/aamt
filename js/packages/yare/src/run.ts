// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Running compiled Yare on the reference Vortex `Machine` — the oracle every
 * lowering is proved against.
 */

import {
  Machine,
  OPCODE,
  REFERENCE_TRANSCENDENTALS,
  decodeAt,
  featureNames,
  makeReg,
  opcodeClass,
  opcodeName,
  programCost,
  requiredFeatures,
  slotDist16,
  slotTera,
  type FeatureName,
  type OpcodeClass,
  type Slot,
  type TeraReg,
  type Transcendentals,
  type WeightTensor,
} from '@aamt/vortex-vm';
import { slotKind } from './builtins';
import type { CompiledFn } from './compile';

/** Two strands as host values. */
export interface HostDuplex {
  readonly forward: TeraReg;
  readonly mirror: TeraReg;
}

/** A host value for a Yare parameter or result. */
export type HostValue = TeraReg | HostDuplex | number | ArrayLike<number>;

/**
 * Load `args` into a fresh machine's parameter registers, run the program, and
 * return the result as a host value: a `TeraReg`, a `{ forward, mirror }` pair,
 * a number, or a `Float64Array`.
 */
export function runOnMachine(
  fn: CompiledFn,
  args: readonly HostValue[],
  machine = new Machine(),
): TeraReg | HostDuplex | number | Float64Array {
  loadArgs(machine, fn, args);
  machine.run(fn.program);
  return resultOf(machine, fn);
}

/** Is this a four-lane vector rather than an already-built register? */
const isLanes = (a: unknown): a is ArrayLike<number> =>
  Array.isArray(a) || ArrayBuffer.isView(a as ArrayBufferView);

/**
 * Resolve one host value to a register, or refuse it by name.
 *
 * A parameter whose slot kind is `tera` can arrive two ways, and both are legitimate: as an
 * already-built {@link TeraReg} (a host that has one), or as **four probability lanes** (a host that has
 * only numbers — a conformance vector, a decoder, a GPU buffer). The second form used to be cast to
 * `TeraReg` rather than built, which installed a slot tagged `tera` whose `theta` was `undefined`: the
 * tag passed, and the first read of `x.theta[0]` threw `TypeError` deep inside `frDist`. That is a
 * malformed register in a file whose whole job is to model a statically typed one — and it failed
 * *identically* on the Machine and on the lowered TypeScript, so every backend agreed and 336 committed
 * conformance vectors asserted nothing while reporting four ISA classes as covered.
 *
 * θ is computed through the port the caller names, so the register is built by the same transcendentals
 * the run itself will use. Anything else is a refusal rather than a cast.
 */
function teraArg(fn: CompiledFn, p: CompiledFn['params'][number], a: unknown, tr: Transcendentals): TeraReg {
  if (a !== null && typeof a === 'object' && !isLanes(a) && 'theta' in a && 'v' in a) return a as TeraReg;
  if (isLanes(a)) {
    if (a.length !== 4)
      throw new Error(`yare: ${fn.name}: parameter '${p.name}' is a tera of 4 lanes, got ${a.length}.`);
    return makeReg([a[0]!, a[1]!, a[2]!, a[3]!], tr);
  }
  throw new Error(
    `yare: ${fn.name}: parameter '${p.name}' is a tera, which is a register or its 4 lanes, got ${a === null ? 'null' : typeof a}.`,
  );
}

/**
 * Normalise a call's arguments into the shapes a backend's entry point actually takes.
 *
 * ## Why this is one function and not two
 *
 * The Machine wants a `tera` parameter as a built `TeraReg` in a `tera` slot; the lowered TypeScript
 * wants one as a `LensReg` in a function parameter. They are the *same* value, but they are reached by
 * different code, and when each backend normalised its own arguments they drifted — the Machine installed
 * a malformed slot while the lowered path passed lanes straight into `frDist`, and both raised the same
 * `TypeError`, so a comparison between them agreed and hid the defect.
 *
 * So the normalisation lives here, once, and every entry point goes through it. A backend that needs a
 * different shape converts from *this* output rather than from the raw host value.
 */
export function marshalArgs(
  fn: CompiledFn,
  args: readonly HostValue[],
  tr: Transcendentals = REFERENCE_TRANSCENDENTALS,
): unknown[] {
  if (args.length !== fn.params.length)
    throw new Error(`yare: ${fn.name} takes ${fn.params.length} argument(s), got ${args.length}.`);
  return fn.params.map((p, i) => {
    const a: unknown = args[i]!;
    if (p.type.t === 'duplex') {
      const d = a as { forward?: unknown; mirror?: unknown };
      if (d === null || typeof d !== 'object' || !('forward' in d) || !('mirror' in d))
        throw new Error(
          `yare: ${fn.name}: parameter '${p.name}' is a duplex, which is a {forward, mirror} pair, got ${a === null ? 'null' : typeof a}.`,
        );
      return { forward: teraArg(fn, p, d.forward, tr), mirror: teraArg(fn, p, d.mirror, tr) };
    }
    return slotKind(p.type) === 'tera' ? teraArg(fn, p, a, tr) : a;
  });
}

/**
 * Load `args` into a machine's parameter registers.
 *
 * Shared by running and by tracing, because a trace that loaded its arguments differently from the way
 * the machine loads them would explain a program that does not exist.
 *
 * The values come from {@link marshalArgs}, which is also what the lowered backends use, so the Machine
 * and the lowerings cannot disagree about what a register-valued argument *is*.
 */
export function loadArgs(machine: Machine, fn: CompiledFn, args: readonly HostValue[]): void {
  const vals = marshalArgs(fn, args, machine.transcendentals);
  fn.params.forEach((p, i) => {
    const a = vals[i]!;
    if (p.type.t === 'duplex') {
      const d = a as HostDuplex;
      machine.regs[p.reg] = slotTera(d.forward);
      machine.regs[p.mirrorReg!] = slotTera(d.mirror);
      return;
    }
    switch (slotKind(p.type)) {
      case 'tera':
        machine.regs[p.reg] = slotTera(a as TeraReg);
        break;
      case 'f32':
        machine.loadF32(p.reg, a as number);
        break;
      case 'u32':
        // A token is the host's row index (ADR-021). The u32 slot would wrap or
        // truncate a bad one (−1 → 2³² − 1, 1.5 → 1, NaN → 0), so it is refused here
        // instead, as the lowered code's weightRow4 refuses it: both paths throw.
        if (
          p.type.t === 'token' &&
          !(Number.isInteger(a) && (a as number) >= 0 && (a as number) <= 0xffffffff)
        )
          throw new Error(
            `yare: ${fn.name}: token ${p.name} must be an integer in [0, 2^32), got ${String(a)}.`,
          );
        machine.loadU32(p.reg, a as number);
        break;
      case 'vec4':
        machine.loadVec4(p.reg, a as ArrayLike<number>);
        break;
      case 'dist16':
        machine.regs[p.reg] = slotDist16(a as ArrayLike<number>);
        break;
    }
  });
}

/** Read a finished machine's result as a host value. The same read as {@link runOnMachine}'s. */
export function resultOf(machine: Machine, fn: CompiledFn): TeraReg | HostDuplex | number | Float64Array {
  if (fn.result.type.t === 'duplex') {
    return { forward: teraAt(machine, fn.result.reg), mirror: teraAt(machine, fn.result.mirrorReg!) };
  }
  const s = machine.regs[fn.result.reg]!;
  switch (s.kind) {
    case 'tera':
      return s.reg;
    case 'f32':
    case 'u32':
      return s.v;
    case 'vec4':
    case 'dist16':
      return s.v;
  }
}

function teraAt(m: Machine, r: number): TeraReg {
  const s = m.regs[r]!;
  if (s.kind !== 'tera') throw new Error(`yare: r${r} should hold a strand, holds '${s.kind}'.`);
  return s.reg;
}

// ── L12 — the execution trace ────────────────────────────────────────────────

/** A register a step changed, and the slot it now holds. Slots are immutable, so holding one is safe. */
export interface RegisterChange {
  readonly reg: number;
  readonly slot: Slot;
}

export interface TraceStep {
  readonly pc: number;
  readonly opcode: number;
  /** The opcode's name, so an explanation does not say `0xa4`. */
  readonly op: string;
  readonly klass: OpcodeClass;
  readonly rd: number;
  readonly rs1: number;
  readonly rs2: number;
  readonly imm?: number;
  /** Every register the step changed. Usually one; a comparison changes one, and a store changes none. */
  readonly changed: readonly RegisterChange[];
}

export interface TracedRun {
  readonly fn: string;
  readonly steps: readonly TraceStep[];
  /** The program's cost from the one cost table (F4). */
  readonly cost: number;
  readonly features: readonly FeatureName[];
  /** The result, as a host value — the same one {@link runOnMachine} would return. */
  readonly result: TeraReg | HostDuplex | number | Float64Array;
}

/**
 * Run `fn` one instruction at a time and record what each step changed.
 *
 * The Machine can already trace an execution, but its trace records the pc and the opcode — enough to
 * prove coverage and not enough to explain anything. This walks the program through the public
 * `prepare`/`step`/`regs` API and diffs the register file around each instruction, which is cheap and
 * exact because a slot is *replaced* rather than mutated: an identity comparison is a complete answer to
 * "did this change", with no need to know what each opcode writes.
 */
export function traceOnMachine(
  fn: CompiledFn,
  args: readonly HostValue[],
  opts: { readonly weights?: readonly WeightTensor[] } = {},
): TracedRun {
  const machine = new Machine(opts.weights ? { weights: opts.weights } : {});
  loadArgs(machine, fn, args);
  const steps: TraceStep[] = [];
  const words = fn.program.words.length;
  for (let pc = 0; pc < words; pc++) {
    const insn = decodeAt(fn.program, pc);
    if (insn.op === OPCODE.HALT) break;
    // `prepare` per step so a trap raised by this instruction names *its* pc rather than the first one.
    machine.prepare(fn.program, pc);
    const before = machine.regs.slice();
    machine.step(insn);
    const changed: RegisterChange[] = [];
    for (let r = 0; r < machine.regs.length; r++) {
      const now = machine.regs[r]!;
      if (now !== before[r]) changed.push({ reg: r, slot: now });
    }
    steps.push({
      pc,
      opcode: insn.op,
      op: opcodeName(insn.op),
      klass: opcodeClass(insn.op),
      rd: insn.rd,
      rs1: insn.rs1,
      rs2: insn.rs2,
      ...(insn.imm === undefined ? {} : { imm: insn.imm }),
      changed,
    });
  }
  return {
    fn: fn.name,
    steps,
    cost: programCost(fn.program),
    features: featureNames(requiredFeatures(fn.program)),
    result: resultOf(machine, fn),
  };
}
