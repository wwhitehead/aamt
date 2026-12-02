// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The disassembler and the explanation (guide L12): what a function compiled to, and what it did.
 *
 * ## Why this exists
 *
 * Everything else in this package produces a *verdict* — the checker refuses, the prover proves,
 * admission admits, the conformance suite passes. None of them answers "what is this program actually
 * doing", and the person who needs that answer is the one reading somebody else's Yare, or their own
 * from a month ago, or an agent's.
 *
 * So: a listing, and a run with its registers shown. The cost line is F4's one cost table and the
 * feature line is F4's feature bits, which is the point of having one table — the explanation cannot
 * disagree with the budget, because it reads the same numbers.
 */
import { NO_IMMEDIATE, OPCODE, decodeAt, opcodeClass, opcodeName, type Slot, type WeightTensor } from '@aamt/vortex-vm';
import type { CompiledFn } from './compile';
import { traceOnMachine, type HostValue, type TracedRun } from './run';

/**
 * One instruction of a listing.
 *
 * `constant` is the **value**, because `decodeAt` resolves the pool for us — the pool index is a raw
 * encoding detail, and it is offered separately as `poolIndex` for anyone reading the words themselves.
 */
export interface DisassembledInsn {
  readonly pc: number;
  readonly op: string;
  readonly opcode: number;
  readonly klass: string;
  readonly rd: number;
  readonly rs1: number;
  readonly rs2: number;
  /** The constant this instruction uses, resolved. Absent when it uses none. */
  readonly constant?: number;
  /** Where that constant lives in the pool, for a reader comparing against the raw words. */
  readonly poolIndex?: number;
}

/** What a function compiled to, instruction by instruction, without running it. */
export function disassemble(fn: CompiledFn): DisassembledInsn[] {
  const out: DisassembledInsn[] = [];
  for (let pc = 0; pc < fn.program.words.length; pc++) {
    const insn = decodeAt(fn.program, pc);
    if (insn.op === OPCODE.HALT) break;
    const poolIndex = fn.program.pool[pc];
    const hasConstant = insn.imm !== undefined && poolIndex !== undefined && poolIndex !== NO_IMMEDIATE;
    out.push({
      pc,
      op: opcodeName(insn.op),
      opcode: insn.op,
      klass: opcodeClass(insn.op),
      rd: insn.rd,
      rs1: insn.rs1,
      rs2: insn.rs2,
      ...(hasConstant ? { constant: insn.imm, poolIndex } : {}),
    });
  }
  return out;
}

/**
 * A register's value, as a person should read it.
 *
 * Numbers are printed with JavaScript's shortest round-trip form, which is exact rather than rounded —
 * `0.1 + 0.2` shows as `0.30000000000000004`, because that is the number, and a trace that tidied it
 * would be lying about the one thing this platform cares about.
 */
export function formatSlot(slot: Slot): string {
  switch (slot.kind) {
    case 'f32':
    case 'u32':
      return String(slot.v);
    case 'tera':
      return `tera(v=[${[...slot.reg.v].map(String).join(', ')}], κ=${String(slot.reg.kappa)})`;
    case 'vec4':
    case 'dist16':
      return `[${[...slot.v].map(String).join(', ')}]`;
  }
}

/** A host value, for the argument list of an explanation. */
export function formatHostValue(v: HostValue): string {
  if (typeof v === 'number') return String(v);
  if (Array.isArray(v) || ArrayBuffer.isView(v)) return `[${Array.from(v as ArrayLike<number>).map(String).join(', ')}]`;
  const o = v as { forward?: unknown; v?: unknown; kappa?: number };
  if (o.forward !== undefined) return `duplex(${formatHostValue(o.forward as HostValue)})`;
  return `tera(v=[${Array.from(o.v as ArrayLike<number>).map(String).join(', ')}], κ=${String(o.kappa)})`;
}

export interface ExplainedStep {
  readonly pc: number;
  readonly op: string;
  readonly klass: string;
  /** `r2 ← 42`, or `—` for a step that changed no register. */
  readonly change: string;
}

export interface Explanation {
  readonly fn: string;
  readonly args: string;
  readonly result: string;
  readonly steps: readonly ExplainedStep[];
  /** From F4's one cost table, so an explanation cannot disagree with a budget. */
  readonly cost: number;
  readonly instructions: number;
  readonly features: readonly string[];
  /** How many frozen tensors the program reads. Zero is worth saying out loud. */
  readonly weights: number;
  /** Always `exact` here: this is the reference machine, whose whole purpose is to be the oracle. */
  readonly replay: 'exact';
}

const stepOf = (step: TracedRun['steps'][number]): ExplainedStep => ({
  pc: step.pc,
  op: step.op,
  klass: step.klass,
  change: step.changed.length ? step.changed.map((c) => `r${c.reg} ← ${formatSlot(c.slot)}`).join(', ') : '—',
});

/**
 * Run a function on the reference machine and explain what it did.
 *
 * `weights` bind the frozen tensors the program reads, exactly as a machine would be given them: a
 * read-out that cannot be explained is the interesting kind, so the explainer has to be able to bind one.
 */
export function explainRun(
  fn: CompiledFn,
  args: readonly HostValue[],
  opts: { readonly weights?: readonly WeightTensor[] } = {},
): Explanation {
  const traced = traceOnMachine(fn, args, opts);
  return {
    fn: fn.name,
    args: args.map(formatHostValue).join(', '),
    result: traced.result instanceof Float64Array ? `[${[...traced.result].map(String).join(', ')}]` : formatHostValue(traced.result as HostValue),
    steps: traced.steps.map(stepOf),
    cost: traced.cost,
    instructions: traced.steps.length,
    features: traced.features,
    weights: fn.weights?.length ?? 0,
    replay: 'exact',
  };
}

/**
 * The listing, as text: the doc's shape.
 *
 * ```
 * dbl(21) → 42
 *   0  CONST_F  r1 ← 2
 *   1  F_MUL    r2 ← 42
 *   cost 3 from the cost table · 2 steps executed · features: core, scalar · no weights read · replayable
 * ```
 *
 * Two numbers, because they are two facts and quietly printing one of them would be a puzzle: the cost
 * table charges one for the trailing `HALT`, which is a real instruction the machine executes and not
 * one a person needs to read, so a program of *n* steps costs *n* + 1.
 */
export function formatExplanation(e: Explanation): string {
  const width = Math.max(4, ...e.steps.map((s) => s.op.length));
  const head = `${e.fn}(${e.args}) → ${e.result}`;
  const body = e.steps.map((s) => `  ${String(s.pc).padStart(3)}  ${s.op.padEnd(width)}  ${s.change}`);
  const cost = `  cost ${e.cost} from the cost table · ${e.instructions} step${e.instructions === 1 ? '' : 's'} executed`;
  const features = e.features.length ? ` · features: ${e.features.join(', ')}` : '';
  const weights = e.weights === 0 ? ' · no weights read' : ` · ${e.weights} weight(s) read`;
  const replay = e.replay === 'exact' ? ' · replayable' : ' · not replayable';
  return [head, ...body, `${cost}${features}${weights}${replay}`].join('\n');
}
