// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Check and emit: Yare syntax tree → Vortex VM bytecode.
 *
 * ## What the checker enforces
 *
 * - **Lenses.** `tera<wisdom>` and `tera<technical>` are different types. A lens-
 *   generic builtin binds one lens across its arguments; a mismatch is an error
 *   that says so. Re-reading through another lens is explicit (`x as wisdom`) and
 *   costs no instruction — it is the same register read another way (design §4).
 * - **Coordinate classes.** See `builtins.ts`: `fr4` is not `vec4`, `cell` is not
 *   `page`. The VM's "never mixed" rule is a type error here, not a `Trap` at run time.
 * - **Totality.** No recursion; user functions are inlined, so a program is a
 *   straight line and always terminates (design §6). The ISA has no branch.
 * - **The yoke.** `weight W under F` must satisfy `W / F ≤ 1` (WP-02 evenly yoked).
 *   In phase 1 both are compile-time constants, so the check is static.
 * - **Weights.** A `weights` binding names a frozen model tensor by kind, shape and
 *   name. `wat` / `wdot` / `wmat` read it at a row and column that must be
 *   constants, bounds-checked here; the binding becomes a slot, the position one
 *   static offset. No runtime value ever chooses which weight is read (ADR-015),
 *   with one typed exception: `wrow(W, t, col)` reads the row named by a `token`,
 *   which only a parameter (the host's token id) or a literal can be. No builtin
 *   produces a token, it has no arithmetic, `select` refuses it and no function
 *   returns one, so meaning never becomes that row (ADR-021).
 * - **Immediates.** Arguments the VM takes from its constant pool (a geodesic `t`,
 *   a `κ`, a veto floor) must be compile-time constants, range-checked.
 *
 * ## What phase 1 cannot express, and says so
 *
 * The Vortex ISA has **no arithmetic opcodes and no load-immediate**. So
 * arithmetic is folded at compile time over constants, and a constant can only
 * reach the machine as an immediate. Writing `fr(a, b) * 2`, or returning `0.5`,
 * is an error naming that limit rather than a silent approximation. Phase 3's
 * opcode classes (design §8) lift it.
 */

import {
  OPCODE,
  accessProblem,
  encodeProgram,
  rowProblem,
  insn,
  REGISTER_COUNT,
  type Insn,
  type Program,
} from '@aamt/vortex-vm';
import {
  BUILTIN,
  CONST_FUNCTIONS,
  CONTEXT_FIELDS,
  DUPLEX_FORMS,
  GRAPHICS_FORMS,
  MATH_FORMS,
  INDEX_TYPE,
  INTERNAL,
  OTHER_FORMS,
  PROPOSALS,
  SCALAR_TYPES,
  WEIGHT_FORMS,
  isU32Backed,
  sameType,
  typeName,
  type Builtin,
  type RecordField,
  type ScalarTypeName,
  type YType,
} from './builtins';
import { PROPOSAL_DRIVES, encodeProposal } from './proposal';
import {
  parse,
  YareSyntaxError,
  type Decl,
  type Expr,
  type ModuleAst,
  type Span,
  type Stmt,
  type TypeRef,
} from './syntax';

export interface Diagnostic {
  readonly line: number;
  readonly col: number;
  readonly message: string;
}

export interface Lens {
  readonly name: string;
  readonly axes: readonly [string, string, string, string];
}

export interface CompiledParam {
  readonly name: string;
  readonly type: YType;
  /** The register (for a duplex: the forward strand). */
  readonly reg: number;
  /** A duplex parameter's mirror strand. */
  readonly mirrorReg?: number;
}

/** One emitted instruction, with the builtin it came from (the lowering needs both). */
export interface EmittedInsn {
  readonly insn: Insn;
  readonly builtin: Builtin;
  /** Operand registers actually read, in rs1, rs2 order. */
  readonly reads: readonly number[];
}

/** A frozen model tensor a function reads (class 0x9). Its slot is its index in {@link CompiledFn.weights}. */
export interface WeightBinding {
  readonly name: string;
  readonly kind: 'int4' | 'ternary' | '1bit' | 'f32';
  readonly rows: number;
  readonly cols: number;
  /** The tensor's name in the model layer. */
  readonly tensor: string;
}

export interface CompiledFn {
  readonly name: string;
  readonly params: readonly CompiledParam[];
  /** The result register (for a duplex: the forward strand, with `mirrorReg` the mirror). */
  readonly result: { readonly type: YType; readonly reg: number; readonly mirrorReg?: number };
  /** Live instructions in execution order (dead code removed), without the trailing HALT. */
  readonly code: readonly EmittedInsn[];
  /** The encoded program, ending in HALT. */
  readonly program: Program;
  /** Where this function sits in thought-space (design §3); a search key, never an address. */
  readonly tera?: { readonly lens: string; readonly v: readonly [number, number, number, number] };
  readonly yoke?: { readonly weight: number; readonly frequency: number; readonly under: string };
  /** The tensors this function reads, by slot. Absent when it reads none. */
  readonly weights?: readonly WeightBinding[];
  /**
   * The context fields this function reads, in the order its `ctx(…)` clause named them. Each is a
   * parameter the host fills, and the journal records their values beside the weights identities, so a
   * replay re-runs against the hour and weather the decision was actually made in.
   */
  readonly context?: readonly string[];
}

export interface CompiledModule {
  readonly name: string;
  readonly lenses: readonly Lens[];
  readonly functions: readonly CompiledFn[];
  /**
   * The claims the source makes about its own functions, ready to run (`example ease(3.0) == 6.0`).
   *
   * Carried rather than checked here, because checking the *value* means running the program and
   * `compile` does not run anything — admission does (`admit.ts`), which is where untrusted source is
   * gated. The checker's half is the shape: the function exists, the arity matches, and both sides are
   * compile-time constants of the right type.
   */
  readonly examples: readonly CompiledExample[];
}

/** One `example`: a call with literal arguments, and the value the author claims it returns. */
/** A literal argument to an `example`: one number, or the four lanes of a `vec4`. */
export type ExampleArg = number | readonly [number, number, number, number];

export interface CompiledExample {
  /** The function the example calls. */
  readonly fn: string;
  /**
   * The literal arguments, in parameter order.
   *
   * A scalar is one number; a `vec4` is its four lanes, because the file carries numbers and a vector
   * register *is* four of them. Keeping both shapes here rather than adapting at the call is what lets
   * `checkExamples` hand them straight to `loadArgs`, which builds the register from the lanes.
   */
  readonly args: readonly ExampleArg[];
  /** The value the author claims the call returns, compared bit-for-bit. */
  readonly expected: number;
  /** Where the claim is written, so a check that fails can point at it. */
  readonly span: Span;
}

export type CompileResult =
  | { readonly ok: true; readonly module: CompiledModule; readonly diagnostics: readonly Diagnostic[] }
  | { readonly ok: false; readonly diagnostics: readonly Diagnostic[] };

class CompileError extends Error {
  constructor(
    readonly span: Span,
    message: string,
  ) {
    super(message);
  }
}

const INTERNAL_BY_NAME: ReadonlyMap<string, Builtin> = new Map(INTERNAL.map((b) => [b.name, b]));
type DuplexType = Extract<YType, { t: 'duplex' }>;
type ArrayType = Extract<YType, { t: 'array' }>;
type RecordType = Extract<YType, { t: 'record' }>;
type Val =
  /** `lit` is the value of a literal materialised as a token, so its row is checked statically. */
  | { readonly k: 'reg'; readonly reg: number; readonly type: YType; readonly lit?: number }
  | { readonly k: 'duplex'; readonly fwd: number; readonly mir: number; readonly type: DuplexType }
  | { readonly k: 'const'; readonly value: number }
  /**
   * The `ctx` namespace: the read-only context fields this function declared, each already a register
   * the host fills. Not a value — it is only ever read through a field (`ctx.hour`).
   */
  | { readonly k: 'ctx'; readonly fields: ReadonlyMap<string, number> }
  /**
   * A fixed-size array: one register per element, in order.
   *
   * Every element is a register of its own, so `a[i] = e` binds a **fresh** register (SSA, not a
   * store) and `a[i]` is a register read resolved at compile time. That is what lets an array exist
   * at all in an ISA with no addressing mode: the index is never a runtime value, because the only
   * loop is unrolled. Nothing here introduces `[base + index·scale]`, so the rule the ISA exists to
   * keep — that no semantic quantity reaches a load — is untouched.
   */
  | { readonly k: 'array'; readonly type: ArrayType; readonly regs: readonly number[] }
  /**
   * A record: one register per field, in declaration order.
   *
   * The same shape as an array, with names instead of an index — so `r.f` is a static register read and
   * `r.f = e` binds a fresh register. A record inside an array (`[Needs; 4]`) is a slice of the array's
   * registers, which is what makes a *table* of a citizen's state possible at all.
   */
  | { readonly k: 'record'; readonly type: RecordType; readonly regs: readonly number[] };

/**
 * What compiling a body carries: the emitter, the stack of functions being inlined, and — while a
 * library function's body is being inlined — the module whose bare names resolve first.
 */
interface BodyCtx {
  readonly emit: Emitter;
  readonly stack: readonly string[];
  /**
   * The module a bare call resolves in, set only while inlining a library function.
   *
   * A library function written as `fn ease(a: tera<technical>) -> f32 { return helper(a) }` means *its*
   * `helper`, not the caller's — so its own module is looked up before this module's own functions. The
   * caller's own bodies have no `mod`, and resolve as they always have.
   */
  readonly mod?: string;
}

/**
 * What an expression evaluates to. `expr` never returns the `ctx` namespace — a bare `ctx` is refused
 * and a field is a register read — so the rest of the checker never has to ask whether it is holding one.
 */
type Value = Exclude<Val, { k: 'ctx' }>;

/** The type of a runtime value, or null for a constant. */
const typeOf = (v: Val): YType | null => (v.k === 'const' || v.k === 'ctx' ? null : v.type);
const describeVal = (v: Val): string =>
  v.k === 'const' ? 'a constant' : v.k === 'ctx' ? 'the ctx namespace' : typeName(v.type);
type FnDecl = Extract<Decl, { kind: 'fn' }>;

/** Names the generated TypeScript cannot use. Yare identifiers never contain `$`, so helpers are safe. */
/** How deep user functions may inline into one another. */
export const MAX_INLINE_DEPTH = 32;
/**
 * The longest a `for` may unroll.
 *
 * A loop is unrolled, so its iterations are instructions, and the admission cap (512) is what
 * actually bounds a function. This is the guard in front of that: it stops a hostile source making
 * the *compiler* emit a program far past anything that could be admitted, without changing what a
 * legitimate function is allowed to do.
 */
export const MAX_UNROLL = 4096;
/**
 * The most elements one array may hold.
 *
 * Every element is a register, and the file holds 256, so this is a guard in front of the register
 * allocator's own refusal: a source that asks for a million-element array should be told that arrays
 * are registers, not spend a gigabyte finding out.
 */
export const MAX_ARRAY_LEN = 4096;
/**
 * The most fields one record may have.
 *
 * A field is a register and the file holds 256, so this is a guard in front of the register allocator's
 * own refusal — the same reason `MAX_ARRAY_LEN` exists. A record that needs more than this is a table,
 * and a table is an array of records.
 */
export const MAX_RECORD_FIELDS = 256;

export const RESERVED: ReadonlySet<string> = new Set(
  (
    'module lens record const frequency example weights fn let return weight under as tera ctx for in ' +
    'break case catch class continue debugger default delete do else enum export extends false finally for function if import in instanceof new null super switch this throw true try typeof var void while with yield implements interface package private protected public static await arguments eval undefined NaN Infinity'
  ).split(' '),
);

const NO_ARITH =
  'arithmetic is on f32 only; phases advance with advance / phase_at, and cells, pages, tokens and registers have no arithmetic.';
const TOKEN_ONLY =
  'a token is a parameter the host supplies, or a literal; nothing computes one, so meaning never becomes a weight index (ADR-021).';

/**
 * The types a literal can be written as — the ones `materialize` accepts.
 *
 * An example's arguments and its claimed result must be among these, because an example is checked with
 * no host: there is nobody to supply a `tera`, a `duplex` or a `cell`.
 */
/**
 * The types an `example` argument may be written as.
 *
 * Every type here has a **literal form in the grammar** — a number, or a name that reads as a constant —
 * which is what "an example's arguments are written down" means. It is deliberately a short list, and it
 * is short for a reason: an example runs with no host, no clock and no randomness, so anything that would
 * have to be *computed* or *supplied* cannot be one.
 *
 * `vec4` is here because a bracket literal `[0.1, 0.2, 0.3, 0.4]` is written down, and because without it
 * the entire register-oriented half of the language could carry no example at all — every function worth
 * exemplifying takes a register, and examples are the only check a module gets without a model in the loop.
 * It is a *narrowing*, though: `vec4` is a probability vector or a metric vector, and none of its
 * neighbours are added with it.
 *
 * Explicitly **not** here, and each for a stated reason:
 *
 * - `duplex` — two strands, and "which two" is the thing under test.
 * - `coord`, `page` — these are *addresses*. A literal here would be a semantic quantity reaching an
 *   address by way of the example syntax, which is the one route the ISA closes everywhere else.
 * - `trit` — a packed word, readable only through `trit_unpack`.
 * - `fr4`, `dist16` — derived read-outs rather than inputs, and both are four of something already
 *   writeable.
 *
 * `tera` is here alongside `vec4`, and it took a correction to see why. A bracket literal pins `v` and
 * derives `θ` from it, and that derivation is **exact** — `θ = 2·arcsin√v`. The lossy direction is the
 * other one: recovering `v` from a stored `θ` costs `sin²(θ/2)` and is not exact, which is the whole
 * reason `TeraReg` stores both. So building a register from written-down lanes is the *safe* half of the
 * round trip, and refusing it would have left every register-valued function — which is most of the
 * language, and all of the interesting part — unable to carry an example at all.
 */
const LITERAL_TYPES: ReadonlySet<string> = new Set([
  'f32',
  'u32',
  'phase',
  'rate',
  'tick',
  'action',
  'vec4',
  'tera',
  INDEX_TYPE,
]);

/**
 * What a module may be compiled against.
 *
 * `library` is other modules' **source**, and it exists so one module can call another: `calm.ease(a)`.
 * Each library module is compiled on its own first — a broken library is refused rather than
 * half-merged — and its declarations (lenses, records, consts, frequencies, weights) join this
 * module's, so a caller and a callee agree on what a `Needs` is.
 *
 * A call into the library is **inlined**: the callee's instructions become part of the caller's
 * function. So there is no CALL instruction and no stack, every program still ends (the recursion guard
 * covers the whole library), and the caller's own 384-bit identity changes when the callee's content
 * does. That is what a *call by content identity* means in a language with no call: the callee's
 * content is folded into the caller's, so a replay re-executes the bytecode the call was made against.
 *
 * The library is **flat**: a module in it may call its own functions and builtins, not another library
 * module. Composition is the caller's business, and one level is enough to keep the identity story
 * simple.
 */
export interface CompileOptions {
  readonly library?: readonly string[];
}

/**
 * Compile Yare source. **Total**: any input produces either a module or diagnostics.
 *
 * That is the point of the function, not an implementation detail. A caller — a CLI, an RPC handler, an
 * admission gate — knows how to read diagnostics and has no idea what to do with an exception, so an
 * exception out of here would be a *trap* standing where a *refusal* belongs: the caller would either
 * crash or have to guess. So a hostile source cannot make the compiler itself the thing that fails; the
 * worst it gets is a refusal with a reason and a position.
 */
export function compile(source: string, options?: CompileOptions): CompileResult {
  try {
    let ast: ModuleAst;
    try {
      ast = parse(source);
    } catch (e) {
      if (!(e instanceof YareSyntaxError)) throw e;
      return { ok: false, diagnostics: [{ ...e.span, message: e.message.replace(/^\d+:\d+: /, '') }] };
    }
    return new Checker(ast, options?.library ?? []).run();
  } catch (e) {
    // Reached only by a failure the checker did not classify — a hostile source that found something the
    // guards did not anticipate, or a bug. Either way the answer is a refusal that says so, never a throw.
    return {
      ok: false,
      diagnostics: [
        { line: 1, col: 1, message: `the compiler could not finish: ${(e as Error)?.message ?? String(e)}` },
      ],
    };
  }
}

class Checker {
  private readonly diagnostics: Diagnostic[] = [];
  private readonly lenses = new Map<string, Lens>();
  private readonly records = new Map<string, RecordType>();
  private readonly consts = new Map<string, number>();
  private readonly frequencies = new Map<string, number>();
  private readonly weightDecls = new Map<string, WeightBinding>();
  private readonly fns = new Map<string, FnDecl>();
  /** Functions of other modules, keyed `module.fn`. Reachable only through a qualified call. */
  private readonly libraryFns = new Map<string, { fn: FnDecl; mod: string; span: Span }>();
  /** The module names the library declared, so a local cannot be named after one. */
  private readonly libraryModules = new Set<string>();

  constructor(
    private readonly ast: ModuleAst,
    private readonly library: readonly string[] = [],
  ) {}

  run(): CompileResult {
    this.guard(() => this.loadLibrary());
    if (this.diagnostics.length) return { ok: false, diagnostics: this.diagnostics };
    const seen = new Map<string, Span>();
    for (const d of this.ast.decls) {
      this.guard(() => {
        // An example declares no name of its own: it names a function, which may have several examples.
        if (d.kind === 'example') return;
        if (RESERVED.has(d.name)) throw new CompileError(d.span, `'${d.name}' is reserved.`);
        if (
          BUILTIN.has(d.name) ||
          DUPLEX_FORMS.has(d.name) ||
          OTHER_FORMS.has(d.name) ||
          WEIGHT_FORMS.has(d.name) ||
          CONST_FUNCTIONS.has(d.name) ||
          (SCALAR_TYPES as readonly string[]).includes(d.name)
        ) {
          throw new CompileError(d.span, `'${d.name}' is a builtin or type name and cannot be redeclared.`);
        }
        const prev = seen.get(d.name);
        if (prev)
          throw new CompileError(d.span, `'${d.name}' is already declared at ${prev.line}:${prev.col}.`);
        seen.set(d.name, d.span);
      });
    }

    // Lenses, constants and frequencies are evaluated in source order; functions may refer to any of them.
    for (const d of this.ast.decls) {
      this.guard(() => {
        if (d.kind === 'lens') {
          if (new Set(d.axes).size !== 4)
            throw new CompileError(d.span, `lens ${d.name} repeats an axis name.`);
          this.lenses.set(d.name, { name: d.name, axes: d.axes });
        } else if (d.kind === 'record') {
          this.records.set(d.name, this.recordType(d));
        } else if (d.kind === 'const') {
          const t = this.type(d.type);
          if (t.t !== 'f32' && t.t !== 'u32')
            throw new CompileError(d.type.span, `a const is f32 or u32, not ${typeName(t)}.`);
          const v = this.constant(d.value, `const ${d.name}`);
          if (t.t === 'u32' && !(Number.isInteger(v) && v >= 0 && v <= 0xffffffff))
            throw new CompileError(d.span, `const ${d.name}: ${v} is not a u32.`);
          this.consts.set(d.name, v);
        } else if (d.kind === 'weights') {
          this.weightDecls.set(d.name, this.weightsDecl(d));
        } else if (d.kind === 'frequency') {
          const v = this.constant(d.value, `frequency ${d.name}`);
          if (!(v > 0))
            throw new CompileError(
              d.span,
              `frequency ${d.name} must be positive (it is a capacity, WP-02), got ${v}.`,
            );
          this.frequencies.set(d.name, v);
        } else if (d.kind === 'fn') {
          this.fns.set(d.name, d);
        }
      });
    }

    const functions: CompiledFn[] = [];
    for (const d of this.fns.values()) {
      this.guard(() => functions.push(this.compileFn(d)));
    }
    // Examples last: each one names a function, so every function must be known before any is checked.
    const examples: CompiledExample[] = [];
    for (const d of this.ast.decls) {
      if (d.kind === 'example') this.guard(() => examples.push(this.example(d)));
    }
    if (this.diagnostics.length) return { ok: false, diagnostics: this.diagnostics };
    return {
      ok: true,
      module: { name: this.ast.name, lenses: [...this.lenses.values()], functions, examples },
      diagnostics: [],
    };
  }

  /**
   * Merge the library: the modules this one may call into.
   *
   * Each module is compiled **on its own** first, so a library that does not stand up is refused here
   * rather than half-merged into this module — and a library that fails says which module it was. Then
   * its declarations join this module's, and its functions are registered under `module.fn`.
   *
   * A name declared twice is refused rather than silently resolved to one of them: two modules that both
   * declare `Needs` are two different shapes, and a caller that merged them would be checking one
   * against the other's fields.
   */
  private loadLibrary(): void {
    for (const source of this.library) {
      let ast: ModuleAst;
      try {
        ast = parse(source);
      } catch (e) {
        if (e instanceof YareSyntaxError) {
          // A module whose source does not even parse has no AST to take a name from, so the name is read
          // off the source where it is written — which is what makes the message point at the right module.
          const named = /^\s*module\s+([A-Za-z_][A-Za-z0-9_.]*)/.exec(source)?.[1];
          const why = e.message.replace(/^\d+:\d+: /, '');
          throw new CompileError(
            e.span,
            named ? `library module ${named} does not parse: ${why}` : `a library module does not parse: ${why}`,
          );
        }
        throw e;
      }
      const alone = compile(source);
      if (!alone.ok) {
        const first = alone.diagnostics[0]!;
        throw new CompileError(
          { line: first.line, col: first.col },
          `library module ${ast.name} does not compile on its own: ${first.message}`,
        );
      }
      if (ast.name === this.ast.name)
        throw new CompileError({ line: 1, col: 1 }, `library module ${ast.name} has this module's name.`);
      this.libraryModules.add(ast.name);
      for (const d of ast.decls) this.mergeDecl(ast.name, d);
    }
  }

  /** One declaration from a library module, merged by name — or refused for clashing with one already. */
  private mergeDecl(mod: string, d: Decl): void {
    const clash = (what: string, name: string, span: Span): never => {
      throw new CompileError(span, `${what} ${name} is declared twice: this module and ${mod} disagree about it.`);
    };
    if (d.kind === 'lens') {
      const had = this.lenses.get(d.name);
      if (had && had.axes.join(',') !== d.axes.join(',')) clash('lens', d.name, d.span);
      this.lenses.set(d.name, { name: d.name, axes: d.axes });
      return;
    }
    if (d.kind === 'record') {
      const mine = this.recordType(d);
      const had = this.records.get(d.name);
      if (had && typeName(had) !== typeName(mine)) clash('record', d.name, d.span);
      this.records.set(d.name, mine);
      return;
    }
    if (d.kind === 'const') {
      const t = this.type(d.type);
      if (t.t !== 'f32' && t.t !== 'u32') throw new CompileError(d.type.span, `a const is f32 or u32, not ${typeName(t)}.`);
      const v = this.constant(d.value, `const ${d.name}`);
      if (this.consts.has(d.name) && this.consts.get(d.name) !== v) clash('const', d.name, d.span);
      this.consts.set(d.name, v);
      return;
    }
    if (d.kind === 'frequency') {
      const v = this.constant(d.value, `frequency ${d.name}`);
      if (!(v > 0)) throw new CompileError(d.span, `frequency ${d.name} must be positive (it is a capacity, WP-02), got ${v}.`);
      if (this.frequencies.has(d.name) && this.frequencies.get(d.name) !== v) clash('frequency', d.name, d.span);
      this.frequencies.set(d.name, v);
      return;
    }
    if (d.kind === 'weights') {
      if (this.weightDecls.has(d.name)) clash('weights binding', d.name, d.span);
      this.weightDecls.set(d.name, this.weightsDecl(d));
      return;
    }
    // An example is a claim about its own module, checked when *that* module is admitted — not something
    // a caller inherits. Everything else that reaches here is a function.
    if (d.kind !== 'fn') return;
    const key = `${mod}.${d.name}`;
    if (this.libraryFns.has(key)) throw new CompileError(d.span, `${key} is declared twice in the library.`);
    this.libraryFns.set(key, { fn: d, mod, span: d.span });
  }

  /**
   * `example ease(3.0) == 6.0` — the shape of a claim, checked here; its value is checked at admission.
   *
   * Everything knowable without running anything is knowable here: the function is in this module, the
   * arity matches, and both sides are compile-time constants of the right type. A result that cannot be
   * written down — a tera, a duplex — cannot be claimed about, and saying so is better than carrying an
   * example nobody could ever check.
   */
  private example(d: Extract<Decl, { kind: 'example' }>): CompiledExample {
    const fn = this.fns.get(d.name);
    if (!fn)
      throw new CompileError(
        d.span,
        this.libraryModules.has(d.name)
          ? `example ${d.name}(…) names a module; an example calls a function.`
          : `example ${d.name}(…) names no function in this module: an example checks this module's own functions.`,
      );
    if (d.args.length !== fn.params.length)
      throw new CompileError(
        d.span,
        `example ${d.name}(…) has ${d.args.length} argument(s); ${d.name} takes ${fn.params.length}.`,
      );
    // A context is supplied by the host, and an example runs with no host. Saying so is better than
    // checking a decision against an hour nobody chose.
    if (fn.context?.length)
      throw new CompileError(
        d.span,
        `example ${d.name}(…) names a function that declares ctx(${fn.context.join(', ')}), and an example runs with no host to supply it.`,
      );
    const args = fn.params.map((p, i) => {
      const at = d.args[i]!;
      const where = `example ${d.name}(…) argument ${i + 1}`;
      const want = this.type(p.type);
      if (!LITERAL_TYPES.has(want.t))
        throw new CompileError(
          at.span,
          `${where} is ${typeName(want)}, and an example's arguments are written down: only a type with a literal can be one.`,
        );
      // A `vec4` or `tera` argument is a bracket literal, which is the one composite form that *is* written
      // down: four numbers, no host, nothing computed. Both become four lanes here — `marshalArgs` builds
      // the register from them at the call, which is the same path every host takes.
      if (want.t === 'vec4' || want.t === 'tera') {
        if (at.kind !== 'arraylit')
          throw new CompileError(
            at.span,
            `${where} is ${typeName(want)}, so it is written as four numbers: [a, b, c, d].`,
          );
        const lanes = this.exprList(at, `${where}`);
        if (lanes.length !== 4)
          throw new CompileError(at.span, `${where} is ${typeName(want)} of 4 lanes, got ${lanes.length}.`);
        const [l0, l1, l2, l3] = lanes as [number, number, number, number];
        return [l0, l1, l2, l3] as const;
      }
      if (at.kind === 'arraylit' || at.kind === 'arraysplat' || at.kind === 'recordlit')
        throw new CompileError(at.span, `${where} must be a scalar literal: an example runs with no host.`);
      // A call is refused by name rather than by the constant folder's message: an example's arguments
      // are the case being checked, so they cannot themselves be computed.
      if (at.kind === 'call' && !CONST_FUNCTIONS.has(at.callee))
        throw new CompileError(
          at.span,
          `${where} must be a literal: an example runs with no host, no clock and no randomness, so every argument is written down.`,
        );
      const v = this.expr(at, new Map(), null);
      if (v.k !== 'const')
        throw new CompileError(
          at.span,
          `${where} must be a literal: an example runs with no host, no clock and no randomness, so every argument is written down.`,
        );
      return v.value;
    });
    return {
      fn: d.name,
      args,
      expected: this.expectedOf(d.expected, this.type(fn.result), `example ${d.name}(…)`),
      span: d.span,
    };
  }

/**
 * The constant lanes of a bracket literal, for an `example`'s `vec4` argument.
 *
 * Separate from {@link expr} because a `vec4` literal is not a *register* — there is no θ, no cached κ
 * and no slot — it is four numbers that become lanes at the call. Every lane must be a `const`, for the
 * same reason the scalar path insists: an example's arguments are the case being checked, so they cannot
 * themselves be computed.
 */
private exprList(e: Extract<Expr, { kind: 'arraylit' }>, where: string): number[] {
  return e.items.map((x, i) => {
    const v = this.expr(x, new Map(), null);
    if (v.k !== 'const')
      throw new CompileError(
        x.span,
        `${where} lane ${i + 1} must be a literal: an example runs with no host, no clock and no randomness, so every argument is written down.`,
      );
    return v.value;
  });
}

/**
 * The value an example claims: a literal, or a proposal form.
   *
   * A proposal form belongs here because the language already calls it a compile-time constant — which
   * place or drive a proposal names is the author's decision, and only the choice *between* proposals is
   * a run-time one. So `example propose(0.5) == act_go_home()` is a claim that can be checked, and a
   * decision function can carry its own cases in its own source.
   */
  private expectedOf(e: Expr, want: YType, where: string): number {
    if (e.kind === 'call') {
      const p = PROPOSALS.get(e.callee);
      if (p) {
        if (want.t !== 'action')
          throw new CompileError(
            e.span,
            `${where} is compared against ${e.callee}(), a proposal, and the function returns ${typeName(want)}.`,
          );
        if (e.args.length !== (p.arg === 'none' ? 0 : 1))
          throw new CompileError(
            e.span,
            `${e.callee} takes ${p.arg === 'none' ? 'no arguments' : `1 argument (${p.arg})`}, got ${e.args.length}.`,
          );
        if (p.arg === 'none') return encodeProposal(p.kind);
        const v = this.expr(e.args[0]!, new Map(), null);
        if (v.k !== 'const' || !Number.isInteger(v.value) || v.value < 0)
          throw new CompileError(e.args[0]!.span, `${e.callee}'s ${p.arg} is a compile-time constant.`);
        return encodeProposal(p.kind, v.value);
      }
    }
    if (!LITERAL_TYPES.has(want.t))
      throw new CompileError(
        e.span,
        `${where} claims ${typeName(want)}, which cannot be written down, so the claim could never be checked. Return a type that has a literal.`,
      );
    // Named rather than left to the constant folder, so the message says what an example may be.
    if (e.kind === 'call' && !CONST_FUNCTIONS.has(e.callee))
      throw new CompileError(
        e.span,
        `${where} must be compared against a literal, or a proposal form like act_go_home(): an example is checked without a host.`,
      );
    const v = this.expr(e, new Map(), null);
    if (v.k !== 'const')
      throw new CompileError(
        e.span,
        `${where} must be compared against a literal, or a proposal form like act_go_home(): an example is checked without a host.`,
      );
    return v.value;
  }

  private guard(f: () => void): void {
    try {
      f();
    } catch (e) {
      if (!(e instanceof CompileError)) throw e;
      this.diagnostics.push({ line: e.span.line, col: e.span.col, message: e.message });
    }
  }

  /**
   * `record Needs { hunger: f32, thirst: f32 }` — the declaration, checked once.
   *
   * Fields are **scalars**, for the same reason an array's elements are: a field is a register, and only
   * a scalar is a register. So a field cannot be a record, an array, a tera or a duplex, and the refusal
   * says so by name rather than nesting something the emitter has no shape for.
   */
  private recordType(d: Extract<Decl, { kind: 'record' }>): RecordType {
    if (d.fields.length === 0) throw new CompileError(d.span, `record ${d.name} has no fields.`);
    if (d.fields.length > MAX_RECORD_FIELDS)
      throw new CompileError(
        d.span,
        `record ${d.name} has ${d.fields.length} fields; a field is a register, and a record holds at most ${MAX_RECORD_FIELDS}.`,
      );
    const fields: RecordField[] = [];
    const seen = new Set<string>();
    for (const f of d.fields) {
      if (seen.has(f.name)) throw new CompileError(f.span, `record ${d.name} names the field '${f.name}' twice.`);
      seen.add(f.name);
      const type = this.type(f.type);
      if (!(SCALAR_TYPES as readonly string[]).includes(type.t))
        throw new CompileError(
          f.type.span,
          `field ${f.name} is ${typeName(type)}, and a field is a register: only a scalar can be one (f32, u32, vec4, …).`,
        );
      fields.push({ name: f.name, type });
    }
    return { t: 'record', name: d.name, fields };
  }

  /**
   * A parameter or `let` name: not reserved, and not shadowing a module-level
   * value. Builtin names are allowed (`v`, `page`): calls and values resolve
   * separately, so `let page = page(c)` is unambiguous.
   */
  private local(name: string, span: Span): void {
    if (RESERVED.has(name)) throw new CompileError(span, `'${name}' is reserved.`);
    // A local named after a library module would make `calm.ease(a)` ambiguous: the call is parsed as a
    // cross-module call, so the local could never be read as a record or a duplex anyway.
    if (this.libraryModules.has(name))
      throw new CompileError(span, `'${name}' is a module in the library, so a local cannot be named after it.`);
    if (
      this.lenses.has(name) ||
      this.records.has(name) ||
      this.consts.has(name) ||
      this.frequencies.has(name) ||
      this.weightDecls.has(name) ||
      this.fns.has(name)
    ) {
      throw new CompileError(span, `'${name}' shadows a module-level name.`);
    }
  }

  private type(ref: TypeRef): YType {
    if (ref.name === 'array') {
      if (!ref.element || ref.len === undefined)
        throw new CompileError(ref.span, 'an array type is written [element; length], e.g. [f32; 64].');
      const element = this.type(ref.element);
      // An element is a register, and only a scalar or a record is one. A record element makes a
      // **table** — `[Needs; 4]` is four citizens' needs — which is what state keyed by index needs.
      if (!(SCALAR_TYPES as readonly string[]).includes(element.t) && element.t !== 'record')
        throw new CompileError(
          ref.element.span,
          `an array holds scalars or records, and ${typeName(element)} is neither: an element is a register, and only a scalar or a record is one.`,
        );
      return { t: 'array', element, len: ref.len };
    }
    if (ref.name === 'tera') {
      if (!ref.arg)
        throw new CompileError(
          ref.span,
          'tera needs a lens: tera<wisdom>, tera<technical>, … Both readings are valid; a value says which it is.',
        );
      if (!this.lenses.has(ref.arg)) throw new CompileError(ref.span, `unknown lens '${ref.arg}'.`);
      return { t: 'tera', lens: ref.arg };
    }
    if (ref.name === 'duplex') return this.duplexType(ref);
    if (ref.arg || ref.named) throw new CompileError(ref.span, `${ref.name} takes no type argument.`);
    // A record is nominal: it must be declared in this module, and it takes no type argument.
    const record = this.records.get(ref.name);
    if (record) return record;
    if (!(SCALAR_TYPES as readonly string[]).includes(ref.name))
      throw new CompileError(ref.span, `unknown type '${ref.name}'.`);
    return { t: ref.name as ScalarTypeName };
  }

  /**
   * `duplex<lead: L>` or `duplex<lead: L, mirror: M>`. Every program says which
   * lens leads — there is no default (design §4). The mirror lens may be left
   * out only when the module declares exactly two lenses, so "the other one" is
   * unambiguous; a same-lens duplex (e.g. a strand and its `mirror`) names both.
   */
  private duplexType(ref: TypeRef): DuplexType {
    const named = ref.named ?? {};
    if (ref.arg || named.lead === undefined) {
      throw new CompileError(
        ref.span,
        'a duplex must say which lens leads: duplex<lead: technical>. There is no default side; each program decides.',
      );
    }
    const extra = Object.keys(named).filter((k) => k !== 'lead' && k !== 'mirror');
    if (extra.length)
      throw new CompileError(ref.span, `duplex takes lead and mirror, not ${extra.join(', ')}.`);
    const lead = named.lead;
    if (!this.lenses.has(lead)) throw new CompileError(ref.span, `unknown lens '${lead}'.`);
    let mirror = named.mirror;
    if (mirror === undefined) {
      if (this.lenses.size !== 2) {
        throw new CompileError(
          ref.span,
          `this module declares ${this.lenses.size} lenses, so the mirror is ambiguous: write duplex<lead: ${lead}, mirror: …>.`,
        );
      }
      mirror = [...this.lenses.keys()].find((l) => l !== lead)!;
    }
    if (!this.lenses.has(mirror)) throw new CompileError(ref.span, `unknown lens '${mirror}'.`);
    return { t: 'duplex', lead, mirror };
  }

  /** Evaluate a compile-time constant expression (no function scope). */
  private constant(e: Expr, what: string): number {
    const v = this.expr(e, new Map(), null);
    if (v.k !== 'const') throw new CompileError(e.span, `${what} must be a compile-time constant.`);
    if (!Number.isFinite(v.value)) throw new CompileError(e.span, `${what} is not finite.`);
    return v.value;
  }

  // ── Functions ─────────────────────────────────────────────────────────────

  private compileFn(d: FnDecl): CompiledFn {
    const emit = new Emitter();
    const scope = new Map<string, Val>();
    const params: CompiledParam[] = d.params.map((p) => {
      this.local(p.name, p.span);
      if (scope.has(p.name)) throw new CompileError(p.span, `parameter '${p.name}' is repeated.`);
      const type = this.type(p.type);
      if (type.t === 'array' || type.t === 'record')
        throw new CompileError(
          p.span,
          `parameter ${p.name} is ${typeName(type)}; a parameter is one register, so ${type.t === 'array' ? 'an array' : 'a record'} is a local (bind it in the body).`,
        );
      const reg = emit.alloc(p.span);
      if (type.t === 'duplex') {
        const mirrorReg = emit.alloc(p.span);
        scope.set(p.name, { k: 'duplex', fwd: reg, mir: mirrorReg, type });
        return { name: p.name, type, reg, mirrorReg };
      }
      scope.set(p.name, { k: 'reg', reg, type });
      return { name: p.name, type, reg };
    });
    // The `ctx(…)` clause: one parameter per declared field, in the order written, so the host fills
    // exactly the list the journal will record. The field names are a closed vocabulary — a value
    // nobody can interpret on replay is not context, it is noise.
    const context = d.context ?? [];
    const fields = new Map<string, number>();
    for (const field of context) {
      if (!CONTEXT_FIELDS.has(field))
        throw new CompileError(
          d.span,
          `ctx(${field}) is not a context field; the ones there are: ${[...CONTEXT_FIELDS.keys()].join(', ')}.`,
        );
      if (fields.has(field)) throw new CompileError(d.span, `ctx(${field}) is named twice.`);
      const reg = emit.alloc(d.span);
      fields.set(field, reg);
      params.push({ name: `ctx.${field}`, type: { t: 'f32' }, reg });
    }
    if (fields.size) scope.set('ctx', { k: 'ctx', fields });
    const resultType = this.type(d.result);
    if (resultType.t === INDEX_TYPE)
      throw new CompileError(
        d.result.span,
        `fn ${d.name} returns a token; no function produces one. ${TOKEN_ONLY}`,
      );

    let yoke: CompiledFn['yoke'];
    if (d.yoke) {
      const weight = this.constant(d.yoke.weight, 'a weight');
      const frequency = this.frequencies.get(d.yoke.under);
      if (frequency === undefined)
        throw new CompileError(d.yoke.span, `'${d.yoke.under}' is not a declared frequency.`);
      if (weight < 0) throw new CompileError(d.yoke.span, `weight must be non-negative, got ${weight}.`);
      if (weight / frequency > 1) {
        throw new CompileError(
          d.yoke.span,
          `fn ${d.name} is not evenly yoked: weight ${weight} / frequency ${d.yoke.under} = ${frequency} is ${(weight / frequency).toFixed(3)} > 1 (WP-02).`,
        );
      }
      yoke = { weight, frequency, under: d.yoke.under };
    }

    let tera: CompiledFn['tera'];
    if (d.tera) {
      if (!this.lenses.has(d.tera.lens))
        throw new CompileError(d.tera.span, `unknown lens '${d.tera.lens}' in @tera.`);
      if (d.tera.v.some((x) => !(x >= 0 && x <= 1)))
        throw new CompileError(d.tera.span, '@tera values are probability coordinates in [0,1].');
      tera = { lens: d.tera.lens, v: d.tera.v };
    }

    const raw = this.body(d, scope, emit, [d.name]);
    const result = raw.k === 'const' ? this.materialize(raw, resultType, d.result.span, emit) : raw;
    if (!sameType(result.type, resultType))
      throw new CompileError(
        d.result.span,
        `fn ${d.name} declares -> ${typeName(resultType)} but returns ${typeName(result.type)}.`,
      );

    if (result.k === 'array' || result.k === 'record')
      throw new CompileError(
        d.result.span,
        result.k === 'array'
          ? `fn ${d.name} returns an array, and a result is one register. Return an element (a[i]), or give the elements names.`
          : `fn ${d.name} returns a record, and a result is one register. Return a field (r.f), or give the fields names.`,
      );
    const resultRegs = result.k === 'duplex' ? [result.fwd, result.mir] : [result.reg];
    const { code, weights } = compactWeights(emit.live(resultRegs), emit.bindings);
    const program = encodeProgram([...code.map((c) => c.insn), insn(OPCODE.HALT)]);
    return {
      name: d.name,
      params,
      result:
        result.k === 'duplex'
          ? { type: resultType, reg: result.fwd, mirrorReg: result.mir }
          : { type: resultType, reg: result.reg },
      code,
      program,
      ...(tera ? { tera } : {}),
      ...(yoke ? { yoke } : {}),
      ...(weights.length ? { weights } : {}),
      ...(context.length ? { context } : {}),
    };
  }

  private body(d: FnDecl, scope: Map<string, Val>, emit: Emitter, stack: readonly string[], mod?: string): Value {
    const last = d.body[d.body.length - 1];
    if (!last || last.kind !== 'return') throw new CompileError(d.span, `fn ${d.name} must end with return.`);
    for (const s of d.body) {
      if (s.kind === 'return' && s !== last)
        throw new CompileError(s.span, 'return must be the last statement: a Yare function is one straight line.');
    }
    const ctx: BodyCtx = { emit, stack, ...(mod === undefined ? {} : { mod }) };
    this.stmts(d.body.slice(0, -1), scope, ctx, d.name);
    return this.expr((last as Extract<Stmt, { kind: 'return' }>).value, scope, ctx);
  }

  /**
   * Statements that are not the trailing `return`: `let`, `a[i] = e`, and an unrolled `for`.
   *
   * `scope` is mutable because `let` binds into it and an array assignment *replaces* the array's
   * binding (SSA renaming). A `for` body runs in a child scope per iteration, so an iteration-local
   * `let` is fresh each time, and only arrays the loop actually mutated are copied back out.
   */
  private stmts(
    list: readonly Stmt[],
    scope: Map<string, Val>,
    ctx: BodyCtx,
    fn: string,
    inLoop = false,
  ): void {
    for (const s of list) {
      if (s.kind === 'return')
        throw new CompileError(
          s.span,
          'return must be the last statement of the function: a Yare function is one straight line, and a loop has no branch.',
        );
      if (s.kind === 'for') {
        this.forLoop(s, scope, ctx, fn);
        continue;
      }
      if (s.kind === 'assign') {
        this.assign(s, scope, ctx, inLoop);
        continue;
      }
      this.local(s.name, s.span);
      if (scope.has(s.name))
        throw new CompileError(s.span, `'${s.name}' is already defined in fn ${fn}; Yare names are bound once.`);
      const v = this.expr(s.value, scope, ctx);
      if (s.type) {
        const want = this.type(s.type);
        const got = typeOf(v);
        if (v.k === 'const') {
          // An annotated constant becomes a register of that type (CONST_F / CONST_U).
          scope.set(s.name, this.materialize(v, want, s.span, ctx.emit));
          continue;
        }
        if (got === null) throw new CompileError(s.span, 'unreachable');
        if (!sameType(got, want))
          throw new CompileError(s.span, `let ${s.name}: ${typeName(want)} = ${describeVal(v)}.`);
      }
      scope.set(s.name, v);
    }
  }

  /**
   * `for i in a..b { … }` — unrolled at compile time, and that is the whole implementation.
   *
   * The bound is a literal, so the loop is a fixed-length straight line: `i` is a **compile-time
   * constant** in every iteration, which is exactly what makes `a[i]` a static register read and
   * `a[i] = e` a fresh register. Cost is `(b − a) × body`, counted like any other instruction, so the
   * admission cap still bounds a function. There is no branch to add to the ISA and none is added.
   */
  private forLoop(
    s: Extract<Stmt, { kind: 'for' }>,
    scope: Map<string, Val>,
    ctx: BodyCtx,
    fn: string,
  ): void {
    if (!Number.isInteger(s.from) || !Number.isInteger(s.to))
      throw new CompileError(s.span, 'a loop bound is a whole number.');
    const count = s.to - s.from;
    if (count < 0) throw new CompileError(s.span, `for ${s.name} in ${s.from}..${s.to} counts backwards.`);
    if (count > MAX_UNROLL)
      throw new CompileError(
        s.span,
        `for ${s.name} in ${s.from}..${s.to} unrolls ${count} times, past the ${MAX_UNROLL} a function may unroll to. The admission cap is 512 instructions, so a longer loop could not be admitted anyway.`,
      );
    this.local(s.name, s.span);
    for (let k = s.from; k < s.to; k++) {
      const iter = new Map(scope);
      iter.set(s.name, { k: 'const', value: k });
      this.stmts(s.body, iter, ctx, fn, true);
      // Copy back only what the loop carried: a binding the outer scope already had, whose value the
      // body replaced. The loop variable itself is not carried, and an iteration-local `let` cannot
      // share an outer name (that is refused as a rebind), so nothing else can leak.
      for (const [name, v] of iter) {
        if (name === s.name) continue;
        if (!scope.has(name) || scope.get(name) === v) continue;
        scope.set(name, v);
      }
    }
  }

  /**
   * `a[i] = e` — element assignment, by SSA renaming rather than a store.
   *
   * The element's register is replaced by a **fresh** one holding the new value, so the register file
   * stays single-assignment and `Emitter.live()`'s one backward pass still finds every live
   * instruction. There is no store instruction in the ISA and none is needed; `i` is a constant, so
   * no addressing arithmetic exists for a meaning to reach.
   */
  /**
   * `a[i] = e` (an array element) or `name = e` inside a `for` (a loop-carried value).
   *
   * Both are SSA renaming rather than a store: the binding is replaced by a **fresh** register, so the
   * register file stays single-assignment and `Emitter.live()`'s one backward pass still finds every
   * live instruction. There is no store instruction in the ISA and none is needed; an array index is a
   * constant, so no addressing arithmetic exists for a meaning to reach.
   *
   * A bare `name = e` is refused *outside* a loop: Yare names are bound once. Inside a `for` the
   * binding is carried from one iteration to the next, which is what a sum, a running maximum or a
   * count is. The carried name must have a type — `let total: f32 = 0.0`, not `let total = 0.0` —
   * because a value carried across iterations has to know what it is.
   */
  private assign(
    s: Extract<Stmt, { kind: 'assign' }>,
    scope: Map<string, Val>,
    ctx: BodyCtx,
    inLoop: boolean,
  ): void {
    if (s.target.kind === 'ref') {
      const name = s.target.name;
      if (!inLoop)
        throw new CompileError(
          s.span,
          `'${name}' cannot be reassigned: Yare names are bound once. An array element (a[i] = e) is writable anywhere, and a for loop carries a name with \`${name} = e\`.`,
        );
      const cur = scope.get(name);
      if (!cur)
        throw new CompileError(
          s.target.span,
          `'${name}' is not bound here, so the loop cannot carry it. Bind it before the loop.`,
        );
      if (cur.k !== 'reg')
        throw new CompileError(
          s.target.span,
          cur.k === 'const'
            ? `'${name}' is a constant, so it has no type for the loop to carry. Write it with one — let ${name}: f32 = … — and the loop can carry it.`
            : `'${name}' is ${describeVal(cur)}; a loop carries a value that has a type.`,
        );
      const reg = this.coerce(this.expr(s.value, scope, ctx), cur.type, s.value.span, ctx);
      scope.set(name, { k: 'reg', reg, type: cur.type });
      return;
    }
    // `r.f = e` and `a[i].f = e` — a field of a record. A fresh register for that field's position, so
    // the file stays single-assignment and `Emitter.live()`'s one backward pass still holds.
    if (s.target.kind === 'member') {
      const t = s.target;
      // `a[i].f = e`: a field of a record inside an array, at a static position in the array's block.
      if (t.operand.kind === 'index' && t.operand.operand.kind === 'ref') {
        const arrName = t.operand.operand.name;
        const arr = scope.get(arrName);
        if (!arr || arr.k !== 'array' || arr.type.element.t !== 'record')
          throw new CompileError(
            t.span,
            `${arrName}[…].${t.field} writes a field of a record in an array; '${arrName}' is ${arr ? describeVal(arr) : 'not bound here'}.`,
          );
        const element = arr.type.element;
        const at = this.staticIndex(t.operand.index, arr.type, arrName, scope, ctx);
        const fi = this.fieldIndex(element, t.field, t.span);
        const reg = this.coerce(this.expr(s.value, scope, ctx), element.fields[fi]!.type, s.value.span, ctx);
        const regs = arr.regs.slice();
        regs[at * element.fields.length + fi] = reg;
        scope.set(arrName, { k: 'array', type: arr.type, regs });
        return;
      }
      if (t.operand.kind === 'ref') {
        const recName = t.operand.name;
        const rec = scope.get(recName);
        if (!rec || rec.k !== 'record')
          throw new CompileError(
            t.span,
            `${recName}.${t.field} writes a field of a record; '${recName}' is ${rec ? describeVal(rec) : 'not bound here'}.`,
          );
        const fi = this.fieldIndex(rec.type, t.field, t.span);
        const reg = this.coerce(this.expr(s.value, scope, ctx), rec.type.fields[fi]!.type, s.value.span, ctx);
        const regs = rec.regs.slice();
        regs[fi] = reg;
        scope.set(recName, { k: 'record', type: rec.type, regs });
        return;
      }
      throw new CompileError(t.span, 'a field is written on a name: r.f = e, or a[i].f = e.');
    }
    if (s.target.kind !== 'index' || s.target.operand.kind !== 'ref')
      throw new CompileError(
        s.span,
        'assignment writes an array element (a[i] = e), a record field (r.f = e, a[i].f = e), or carries a name inside a for (x = e).',
      );
    const name = s.target.operand.name;
    const arr = scope.get(name);
    if (!arr || arr.k !== 'array')
      throw new CompileError(
        s.target.span,
        `'${name}' is not an array, so ${name}[…] cannot be assigned. Yare names are bound once; only an array element is writable.`,
      );
    const at = this.staticIndex(s.target.index, arr.type, name, scope, ctx);
    const regs = arr.regs.slice();
    // A whole row of a table: `a[0] = Needs { … }` replaces every field's register at once.
    if (arr.type.element.t === 'record') {
      const v = this.expr(s.value, scope, ctx);
      if (v.k !== 'record' || !sameType(v.type, arr.type.element))
        throw new CompileError(
          s.value.span,
          `${name}[…] holds ${typeName(arr.type.element)}, and ${describeVal(v)} is not that.`,
        );
      const from = at * v.type.fields.length;
      v.regs.forEach((r, k) => {
        regs[from + k] = r;
      });
      scope.set(name, { k: 'array', type: arr.type, regs });
      return;
    }
    const value = this.coerce(this.expr(s.value, scope, ctx), arr.type.element, s.value.span, ctx);
    regs[at] = value;
    scope.set(name, { k: 'array', type: arr.type, regs });
  }

  /** A register holding `v` as `want`: materialise a constant, or check a register's type. */
  private coerce(v: Val, want: YType, span: Span, ctx: { emit: Emitter }): number {
    if (v.k === 'const') return this.materialize(v, want, span, ctx.emit).reg;
    if (v.k === 'reg' && sameType(v.type, want)) return v.reg;
    throw new CompileError(span, `expected ${typeName(want)}, got ${describeVal(v)}.`);
  }

  /**
   * The index of an array read or write, which must be a compile-time constant.
   *
   * A constant is what a loop variable *is* after unrolling, so `a[i]` inside `for i in 0..N` works;
   * an index that would need a runtime value is refused by name rather than approximated, because a
   * runtime index is exactly the addressing mode the ISA does not have.
   */
  private staticIndex(
    e: Expr,
    arr: ArrayType,
    name: string,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx,
  ): number {
    const i = this.expr(e, scope, ctx);
    if (i.k !== 'const' || !Number.isInteger(i.value))
      throw new CompileError(
        e.span,
        `an array index is a compile-time constant: ${name}[…] inside a for loop works because the loop is unrolled, but a value computed at run time cannot choose an element (there is no addressing mode, and that is the rule the ISA exists to keep).`,
      );
    if (i.value < 0 || i.value >= arr.len)
      throw new CompileError(e.span, `index ${i.value} is outside ${name}'s ${arr.len} element(s).`);
    return i.value;
  }

  /**
   * The position of a field in a record, refused by name when the record does not have it.
   *
   * A field is a **static** position, like an array index, and for the same reason: it is a register in a
   * block, so there is nothing to look up at run time and nothing for a computed name to reach.
   */
  private fieldIndex(type: RecordType, field: string, span: Span): number {
    const at = type.fields.findIndex((f) => f.name === field);
    if (at < 0)
      throw new CompileError(
        span,
        `${type.name} has no field '${field}'; it has ${type.fields.map((f) => f.name).join(', ')}.`,
      );
    return at;
  }

  // ── Expressions ───────────────────────────────────────────────────────────

  private expr(
    e: Expr,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx | null,
  ): Value {
    switch (e.kind) {
      case 'num':
        return { k: 'const', value: e.value };
      case 'ref': {
        // A bare `ctx` is refused whether or not a clause declared it, so the message is about the
        // namespace rather than about a name that happens to be undefined.
        if (e.name === 'ctx')
          throw new CompileError(
            e.span,
            'ctx is a namespace, not a value: read a field (ctx.hour, ctx.weather, ctx.nearby, ctx.stuck).',
          );
        const local = scope.get(e.name);
        // `ctx` is refused just above and is the only name that can hold the namespace, so this is a
        // narrowing for the type checker rather than a runtime path.
        if (local) return local as Value;
        const c = this.consts.get(e.name) ?? this.frequencies.get(e.name);
        if (c !== undefined) return { k: 'const', value: c };
        if (this.lenses.has(e.name)) throw new CompileError(e.span, `'${e.name}' is a lens, not a value.`);
        if (this.weightDecls.has(e.name))
          throw new CompileError(
            e.span,
            `'${e.name}' is a weights binding, not a value; read it with wat, wdot, wmat or wrow.`,
          );
        throw new CompileError(
          e.span,
          `'${e.name}' is not defined${ctx ? '' : ' (constants may only refer to constants declared above them)'}.`,
        );
      }
      case 'neg': {
        const v = this.expr(e.operand, scope, ctx);
        if (v.k === 'const') return { k: 'const', value: -v.value };
        // −x is x · (−1): exact in IEEE 754, including −0 and NaN, where 0 − x is not.
        return this.arith('*', v, { k: 'const', value: -1 }, e.span, ctx);
      }
      case 'bin': {
        const l = this.expr(e.left, scope, ctx);
        const r = this.expr(e.right, scope, ctx);
        if (l.k !== 'const' || r.k !== 'const') return this.arith(e.op, l, r, e.span, ctx);
        if (e.op === '/' && r.value === 0) throw new CompileError(e.span, 'division by zero in a constant.');
        const value =
          e.op === '+'
            ? l.value + r.value
            : e.op === '-'
              ? l.value - r.value
              : e.op === '*'
                ? l.value * r.value
                : l.value / r.value;
        return { k: 'const', value };
      }
      case 'as': {
        const v = this.expr(e.operand, scope, ctx);
        if (v.k !== 'reg' || v.type.t !== 'tera')
          throw new CompileError(
            e.span,
            '`as` re-reads a tera register through another lens; nothing else converts.',
          );
        if (!this.lenses.has(e.lens)) throw new CompileError(e.span, `unknown lens '${e.lens}'.`);
        return { k: 'reg', reg: v.reg, type: { t: 'tera', lens: e.lens } };
      }
      case 'member': {
        // `ctx.hour` is a read of a register the host filled, not a field of a value.
        if (e.operand.kind === 'ref' && e.operand.name === 'ctx') {
          const c = scope.get('ctx');
          if (!c || c.k !== 'ctx')
            throw new CompileError(
              e.span,
              `ctx.${e.field} is read, but this function declares no context. Add a clause to its signature: -> … ctx(${e.field}).`,
            );
          const reg = c.fields.get(e.field);
          if (reg === undefined)
            throw new CompileError(
              e.span,
              `this function's ctx(…) clause does not name '${e.field}'; it names ${[...c.fields.keys()].join(', ') || 'nothing'}. The fields there are: ${[...CONTEXT_FIELDS.keys()].join(', ')}.`,
            );
          return { k: 'reg', reg, type: { t: 'f32' } };
        }
        const v = this.expr(e.operand, scope, ctx);
        // A field of a record is a register read at a static position, like `a[i]`.
        if (v.k === 'record') {
          const at = this.fieldIndex(v.type, e.field, e.span);
          return { k: 'reg', reg: v.regs[at]!, type: v.type.fields[at]!.type };
        }
        // Vector swizzle read (`.x`, `.xyz`, `.rgb`, `.xy`, etc.) on a 2..4 lane `[f32; N]` vector.
        if (
          v.k === 'array' &&
          v.type.element.t === 'f32' &&
          v.type.len >= 2 &&
          v.type.len <= 4 &&
          /^[xyzwrgbastpquv]{1,4}$/.test(e.field)
        ) {
          const laneMap: Record<string, number> = {
            x: 0, y: 1, z: 2, w: 3,
            r: 0, g: 1, b: 2, a: 3,
            s: 0, t: 1, p: 2, q: 3,
            u: 0, v: 1,
          };
          const lanes = [...e.field].map((ch) => {
            const idx = laneMap[ch]!;
            if (idx >= v.type.len) {
              throw new CompileError(
                e.span,
                `swizzle '.${e.field}' reads component '${ch}' (lane ${idx}) outside a ${v.type.len}-lane vector.`,
              );
            }
            return v.regs[idx]!;
          });
          if (lanes.length === 1) {
            return { k: 'reg', reg: lanes[0]!, type: { t: 'f32' } };
          }
          return {
            k: 'array',
            type: { t: 'array', element: { t: 'f32' }, len: lanes.length },
            regs: lanes,
          };
        }
        if (v.k !== 'duplex')
          throw new CompileError(e.span, `.${e.field} reads a strand of a duplex, not of ${describeVal(v)}.`);
        if (e.field === 'forward') return { k: 'reg', reg: v.fwd, type: { t: 'tera', lens: v.type.lead } };
        if (e.field === 'mirror') return { k: 'reg', reg: v.mir, type: { t: 'tera', lens: v.type.mirror } };
        throw new CompileError(e.span, `a duplex has .forward and .mirror, not .${e.field}.`);
      }
      case 'arraylit': {
        if (!ctx) throw new CompileError(e.span, 'an array literal needs a function body.');
        const vals = e.items.map((x) => this.expr(x, scope, ctx));
        const first = vals.find((v) => v.k !== 'const');
        // All constants default to f32 (the language's numeric literal); otherwise the first runtime
        // element says what the array holds and the rest are checked against it.
        const element: YType = first ? typeOf(first)! : { t: 'f32' };
        if (element.t === 'duplex' || element.t === 'array')
          throw new CompileError(e.span, `an array holds scalars or records, and ${typeName(element)} is neither.`);
        if (vals.length > MAX_ARRAY_LEN)
          throw new CompileError(e.span, `an array holds at most ${MAX_ARRAY_LEN} elements.`);
        // A record element contributes one register per field, so `[Needs; 4]` is a flat block of 4×F.
        const regs = vals.flatMap((v) => (v.k === 'record' ? [...v.regs] : [this.coerce(v, element, e.span, ctx)]));
        return { k: 'array', type: { t: 'array', element, len: vals.length }, regs };
      }
      case 'arraysplat': {
        if (!ctx) throw new CompileError(e.span, 'an array literal needs a function body.');
        const n = this.expr(e.count, scope, ctx);
        if (n.k !== 'const' || !Number.isInteger(n.value) || n.value < 1)
          throw new CompileError(e.count.span, 'an array length is a whole number of elements, at least 1.');
        if (n.value > MAX_ARRAY_LEN)
          throw new CompileError(e.count.span, `an array holds at most ${MAX_ARRAY_LEN} elements.`);
        const v = this.expr(e.value, scope, ctx);
        const element: YType = v.k === 'const' ? { t: 'f32' } : typeOf(v)!;
        if (element.t === 'duplex' || element.t === 'array')
          throw new CompileError(e.span, `an array holds scalars or records, and ${typeName(element)} is neither.`);
        // One register, referenced N times: registers are single-assignment, so sharing is exact and
        // free, and a later `a[i] = e` replaces only that element's reference. A record element is
        // shared the same way, one register per field.
        if (v.k === 'record') return { k: 'array', type: { t: 'array', element, len: n.value }, regs: Array.from({ length: n.value }, () => [...v.regs]).flat() };
        const reg = this.coerce(v, element, e.span, ctx);
        return { k: 'array', type: { t: 'array', element, len: n.value }, regs: new Array<number>(n.value).fill(reg) };
      }
      case 'recordlit': {
        if (!ctx) throw new CompileError(e.span, 'a record literal needs a function body.');
        const type = this.records.get(e.name);
        if (!type)
          throw new CompileError(
            e.span,
            this.lenses.has(e.name)
              ? `${e.name} is a lens, not a record: a lens names the four coordinates of one tera, and a record groups named fields.`
              : `unknown record '${e.name}'. Declare it: record ${e.name} { … }.`,
          );
        const given = new Map<string, { value: Expr; span: Span }>();
        for (const f of e.fields) {
          if (given.has(f.name))
            throw new CompileError(f.span, `record ${type.name} names the field '${f.name}' twice.`);
          this.fieldIndex(type, f.name, f.span);
          given.set(f.name, { value: f.value, span: f.span });
        }
        const missing = type.fields.filter((f) => !given.has(f.name));
        if (missing.length)
          throw new CompileError(
            e.span,
            `${type.name} needs every field: ${missing.map((f) => f.name).join(', ')} ${missing.length === 1 ? 'is' : 'are'} missing.`,
          );
        // One register per field, in **declaration** order, so `r.f` is a static position and two
        // literals written in different orders are the same value.
        const regs = type.fields.map((f) => {
          const g = given.get(f.name)!;
          return this.coerce(this.expr(g.value, scope, ctx), f.type, g.span, ctx);
        });
        return { k: 'record', type, regs };
      }
      case 'index': {
        if (!ctx) throw new CompileError(e.span, 'an array read needs a function body.');
        const arr = this.expr(e.operand, scope, ctx);
        if (arr.k !== 'array')
          throw new CompileError(
            e.span,
            e.operand.kind === 'ref'
              ? `'${e.operand.name}' is ${describeVal(arr)}, not an array.`
              : `${describeVal(arr)} is not an array.`,
          );
        const name = e.operand.kind === 'ref' ? e.operand.name : 'this array';
        const at = this.staticIndex(e.index, arr.type, name, scope, ctx);
        // A table: `a[i]` of an array of records is the i-th slice of the block, one register per field.
        if (arr.type.element.t === 'record') {
          const element = arr.type.element;
          const from = at * element.fields.length;
          return { k: 'record', type: element, regs: arr.regs.slice(from, from + element.fields.length) };
        }
        return { k: 'reg', reg: arr.regs[at]!, type: arr.type.element };
      }
      case 'call':
        return this.call(e, scope, ctx);
    }
  }

  /**
   * Put a constant into a register of type `want` (phase 3). Only number-like
   * types qualify: `f32` via CONST_F; `u32`, `phase`, `rate`, `tick` and `token`
   * via CONST_U. A constant never becomes a `cell`, `trit` or `page` — those come
   * only from geometry or from a lattice coordinate, so a literal cannot forge one.
   * A literal token remembers its value, so a `wrow` row is checked statically.
   */
  private materialize(
    v: Extract<Val, { k: 'const' }>,
    want: YType,
    span: Span,
    emit: Emitter,
  ): Extract<Val, { k: 'reg' }> {
    const row =
      want.t === 'f32'
        ? INTERNAL_BY_NAME.get('$const_f')!
        : want.t === 'u32' ||
            want.t === 'phase' ||
            want.t === 'rate' ||
            want.t === 'tick' ||
            want.t === 'action' ||
            want.t === INDEX_TYPE
          ? INTERNAL_BY_NAME.get('$const_u')!
          : undefined;
    if (!row)
      throw new CompileError(
        span,
        `a constant cannot become ${typeName(want)}; only f32, u32, phase, rate, tick, action and token take literals.`,
      );
    const spec = row.params[0]!;
    const problem = spec.k === 'imm' ? spec.check(v.value) : null;
    if (problem) throw new CompileError(span, `${typeName(want)} constant: ${problem}`);
    const rd = emit.alloc(span);
    emit.push({ insn: insn(row.op, rd, 0, 0, v.value), builtin: row, reads: [] });
    return { k: 'reg', reg: rd, type: want, ...(want.t === INDEX_TYPE ? { lit: v.value } : {}) };
  }

  /** Runtime arithmetic: f32 only. Phases advance with `advance` / `phase_at`, never with `+`. */
  private arith(
    op: '+' | '-' | '*' | '/',
    l: Val,
    r: Val,
    span: Span,
    ctx: BodyCtx | null,
  ): Value {
    if (!ctx) throw new CompileError(span, 'a constant expression cannot use runtime values.');
    const f32: YType = { t: 'f32' };
    const side = (v: Val): Extract<Val, { k: 'reg' }> => {
      if (v.k === 'const') return this.materialize(v, f32, span, ctx.emit);
      if (v.k !== 'reg' || v.type.t !== 'f32') {
        throw new CompileError(span, `${NO_ARITH} Got ${describeVal(v)}.`);
      }
      return v;
    };
    const [a, b] = [side(l), side(r)];
    const row = INTERNAL_BY_NAME.get(
      op === '+' ? '$add' : op === '-' ? '$sub' : op === '*' ? '$mul' : '$div',
    )!;
    const rd = ctx.emit.alloc(span);
    ctx.emit.push({ insn: insn(row.op, rd, a.reg, b.reg), builtin: row, reads: [a.reg, b.reg] });
    return { k: 'reg', reg: rd, type: f32 };
  }

  /**
   * Apply a unary f32 builtin to a value that is **already evaluated**.
   *
   * `arith` and `call` compose over syntax; this composes over values, so a derived form (`mod`,
   * `sigmoid`, `tanh`) evaluates its operand once and reuses the register rather than re-emitting the
   * expression at every mention.
   */
  private unaryF32(name: string, v: Val, span: Span, ctx: { emit: Emitter }): Value {
    const row = BUILTIN.get(name)!;
    const x = this.coerce(v, { t: 'f32' }, span, ctx);
    const rd = ctx.emit.alloc(span);
    ctx.emit.push({ insn: insn(row.op, rd, x, 0, 0), builtin: row, reads: [x] });
    return { k: 'reg', reg: rd, type: { t: 'f32' } };
  }

  /** Apply a binary f32 builtin (`min`/`max`) to already-evaluated values without re-evaluating operands. */
  private binaryF32(name: string, l: Val, r: Val, span: Span, ctx: { emit: Emitter }): Value {
    const row = BUILTIN.get(name)!;
    const a = this.coerce(l, { t: 'f32' }, span, ctx);
    const b = this.coerce(r, { t: 'f32' }, span, ctx);
    const rd = ctx.emit.alloc(span);
    ctx.emit.push({ insn: insn(row.op, rd, a, b, 0), builtin: row, reads: [a, b] });
    return { k: 'reg', reg: rd, type: { t: 'f32' } };
  }

  /** `1 / (1 + e^−x)` over an already-evaluated value. One `exp`, so one table serves sigmoid and tanh. */
  private sigmoidOf(x: Val, span: Span, ctx: BodyCtx): Value {
    const neg = this.arith('*', x, { k: 'const', value: -1 }, span, ctx);
    const denom = this.arith('+', { k: 'const', value: 1 }, this.unaryF32('exp', neg, span, ctx), span, ctx);
    return this.arith('/', { k: 'const', value: 1 }, denom, span, ctx);
  }

  /** `breath(p)` = `sector(p, 4)`; `select(c, a, b)` = MOVE rd ← b, SELECT rd, c, a. */
  private otherForm(
    e: Extract<Expr, { kind: 'call' }>,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx,
  ): Value {
    if (e.callee === 'breath') {
      if (e.args.length !== 1)
        throw new CompileError(e.span, `breath takes 1 argument, got ${e.args.length}.`);
      return this.call(
        {
          kind: 'call',
          callee: 'sector',
          args: [e.args[0]!, { kind: 'num', value: 4, span: e.span }],
          span: e.span,
        },
        scope,
        ctx,
      );
    }
    const proposal = PROPOSALS.get(e.callee);
    if (proposal) {
      if (proposal.arg === 'none') {
        if (e.args.length !== 0)
          throw new CompileError(e.span, `${e.callee} takes no arguments, got ${e.args.length}.`);
        return this.materialize({ k: 'const', value: encodeProposal(proposal.kind) }, { t: 'action' }, e.span, ctx.emit);
      }
      if (e.args.length !== 1)
        throw new CompileError(e.span, `${e.callee} takes 1 argument (${proposal.arg}), got ${e.args.length}.`);
      const index = this.expr(e.args[0]!, scope, ctx);
      if (index.k !== 'const' || !Number.isInteger(index.value) || index.value < 0)
        throw new CompileError(
          e.args[0]!.span,
          `${e.callee}'s ${proposal.arg} is a compile-time constant: which ${proposal.arg} a proposal names is the author's decision, and only the choice *between* proposals is a run-time one.`,
        );
      if (proposal.arg === 'drive' && index.value >= PROPOSAL_DRIVES.length)
        throw new CompileError(
          e.args[0]!.span,
          `act_meet_need's drive ${index.value} is outside the ${PROPOSAL_DRIVES.length} drives (${PROPOSAL_DRIVES.join(', ')}).`,
        );
      return this.materialize(
        { k: 'const', value: encodeProposal(proposal.kind, index.value) },
        { t: 'action' },
        e.span,
        ctx.emit,
      );
    }
    if (e.callee === 'mod') {
      if (e.args.length !== 2)
        throw new CompileError(e.span, `mod takes 2 arguments (a, b), got ${e.args.length}.`);
      const x = this.expr(e.args[0]!, scope, ctx);
      const y = this.expr(e.args[1]!, scope, ctx);
      // a − b·floor(a/b): flooring the quotient is what gives mod the sign of b rather than of a.
      const q = this.arith('/', x, y, e.span, ctx);
      const f = this.unaryF32('floor', q, e.span, ctx);
      const scaled = this.arith('*', y, f, e.span, ctx);
      return this.arith('-', x, scaled, e.span, ctx);
    }
    if (e.callee === 'sigmoid') {
      if (e.args.length !== 1)
        throw new CompileError(e.span, `sigmoid takes 1 argument, got ${e.args.length}.`);
      return this.sigmoidOf(this.expr(e.args[0]!, scope, ctx), e.span, ctx);
    }
    if (e.callee === 'tanh') {
      if (e.args.length !== 1)
        throw new CompileError(e.span, `tanh takes 1 argument, got ${e.args.length}.`);
      // tanh(x) = 2·sigmoid(2x) − 1, so one table (`exp`) serves exp, sigmoid and tanh.
      const doubled = this.arith('*', this.expr(e.args[0]!, scope, ctx), { k: 'const', value: 2 }, e.span, ctx);
      const sig = this.sigmoidOf(doubled, e.span, ctx);
      const twice = this.arith('*', { k: 'const', value: 2 }, sig, e.span, ctx);
      return this.arith('-', twice, { k: 'const', value: 1 }, e.span, ctx);
    }
    if (e.callee === 'abs') {
      // |x| = max(x, −x). `neg` is already x · (−1), exact in IEEE 754 including −0 and NaN.
      if (e.args.length !== 1) throw new CompileError(e.span, `abs takes 1 argument, got ${e.args.length}.`);
      const span = e.span;
      const x = e.args[0]!;
      return this.call({ kind: 'call', callee: 'max', args: [x, { kind: 'neg', operand: x, span }], span }, scope, ctx);
    }
    if (e.callee === 'clamp') {
      if (e.args.length !== 3)
        throw new CompileError(e.span, `clamp takes 3 arguments (x, lo, hi), got ${e.args.length}.`);
      const span = e.span;
      const [x, lo, hi] = e.args;
      // max(min(x, hi), lo) — and the bound order is checked by the arithmetic, not here, so
      // clamp(x, 2, 1) is 1 rather than a compile error, exactly as min/max compose.
      return this.call(
        {
          kind: 'call',
          callee: 'max',
          args: [{ kind: 'call', callee: 'min', args: [x!, hi!], span }, lo!],
          span,
        },
        scope,
        ctx,
      );
    }
    if (e.callee === 'lerp' || e.callee === 'mix') {
      if (e.args.length !== 3)
        throw new CompileError(e.span, `${e.callee} takes 3 arguments (a, b, t), got ${e.args.length}.`);
      const a = this.expr(e.args[0]!, scope, ctx);
      const b = this.expr(e.args[1]!, scope, ctx);
      const t = this.expr(e.args[2]!, scope, ctx);
      const diff = this.arith('-', b, a, e.span, ctx);
      const scaled = this.arith('*', diff, t, e.span, ctx);
      return this.arith('+', a, scaled, e.span, ctx);
    }
    if (e.callee === 'smoothstep') {
      if (e.args.length !== 3)
        throw new CompileError(e.span, `smoothstep takes 3 arguments (edge0, edge1, x), got ${e.args.length}.`);
      const span = e.span;
      const e0 = this.expr(e.args[0]!, scope, ctx);
      const e1 = this.expr(e.args[1]!, scope, ctx);
      const x = this.expr(e.args[2]!, scope, ctx);
      const denom = this.arith('-', e1, e0, span, ctx);
      const num = this.arith('-', x, e0, span, ctx);
      const raw = this.arith('/', num, denom, span, ctx);
      const clampedHi = this.binaryF32('min', raw, { k: 'const', value: 1 }, span, ctx);
      const t = this.binaryF32('max', clampedHi, { k: 'const', value: 0 }, span, ctx);
      const t2 = this.arith('*', t, t, span, ctx);
      const twoT = this.arith('*', { k: 'const', value: 2 }, t, span, ctx);
      const hermite = this.arith('-', { k: 'const', value: 3 }, twoT, span, ctx);
      return this.arith('*', t2, hermite, span, ctx);
    }
    if (e.args.length !== 3)
      throw new CompileError(
        e.span,
        `select takes 3 arguments (condition, then, else), got ${e.args.length}.`,
      );
    let [c, a, b] = e.args.map((x) => this.expr(x, scope, ctx)) as [Val, Val, Val];
    if (c.k === 'const') c = this.materialize(c, { t: 'u32' }, e.span, ctx.emit);
    if (c.k !== 'reg' || c.type.t !== 'u32')
      throw new CompileError(e.span, `select's condition is a u32 (e.g. lt(a, b)), got ${describeVal(c)}.`);
    // Two constant arms take their type from how they were written: integer literals (`select(c, 1, 2)`) are u32,
    // anything else (`select(c, 1.0, 0.0)`, a folded constant) is f32. This used to be refused, which cost a visual
    // graph its constant branches when it targeted Yare (friction log: select-needs-a-runtime-arm, now FIXED).
    if (a.k === 'const' && b.k === 'const') {
      const intLit = (x: Expr | undefined) => x?.kind === 'num' && !x.float && Number.isInteger(x.value) && x.value >= 0;
      const armType: YType = intLit(e.args[1]) && intLit(e.args[2]) ? { t: 'u32' } : { t: 'f32' };
      a = this.materialize(a, armType, e.span, ctx.emit);
      b = this.materialize(b, armType, e.span, ctx.emit);
    }
    if (typeOf(a)?.t === INDEX_TYPE || typeOf(b)?.t === INDEX_TYPE)
      throw new CompileError(
        e.span,
        `select cannot choose a token: a computed condition would pick the weight index. ${TOKEN_ONLY}`,
      );
    if (a.k === 'const') a = this.materialize(a, typeOf(b)!, e.span, ctx.emit);
    if (b.k === 'const') b = this.materialize(b, typeOf(a)!, e.span, ctx.emit);
    if (!sameType(typeOf(a)!, typeOf(b)!))
      throw new CompileError(e.span, `select's arms differ: ${describeVal(a)} and ${describeVal(b)}.`);
    const pick = (then: number, otherwise: number): number => {
      const rd = ctx.emit.alloc(e.span);
      const move = INTERNAL_BY_NAME.get('$move')!;
      const sel = INTERNAL_BY_NAME.get('$select')!;
      ctx.emit.push({ insn: insn(move.op, rd, otherwise), builtin: move, reads: [otherwise] });
      ctx.emit.push({ insn: insn(sel.op, rd, c.reg, then), builtin: sel, reads: [c.reg, then, rd] });
      return rd;
    };
    if (a.k === 'duplex' && b.k === 'duplex') {
      return { k: 'duplex', fwd: pick(a.fwd, b.fwd), mir: pick(a.mir, b.mir), type: a.type };
    }
    if (a.k !== 'reg' || b.k !== 'reg') throw new CompileError(e.span, 'unreachable select arms.');
    return { k: 'reg', reg: pick(a.reg, b.reg), type: a.type };
  }

  /* ───────────────────── Graphics Vector, Lattice Noise & SDF Forms (§6) ───────────────────── */

  private vecRegs(v: Val, span: Span, ctx: BodyCtx): readonly number[] {
    if (v.k === 'array' && v.type.element.t === 'f32' && v.type.len >= 2 && v.type.len <= 4) {
      return v.regs;
    }
    if (v.k === 'reg' && v.type.t === 'vec4') {
      const laneRow = BUILTIN.get('lane')!;
      return [0, 1, 2, 3].map((idx) => {
        const rd = ctx.emit.alloc(span);
        ctx.emit.push({ insn: insn(laneRow.op, rd, v.reg, 0, idx), builtin: laneRow, reads: [v.reg] });
        return rd;
      });
    }
    throw new CompileError(span, `expected a 2..4 lane f32 vector, got ${describeVal(v)}.`);
  }

  private regVal(reg: number): Extract<Val, { k: 'reg' }> {
    return { k: 'reg', reg, type: { t: 'f32' } };
  }

  private emitDotRegs(va: readonly number[], vb: readonly number[], span: Span, ctx: BodyCtx): Value {
    if (va.length !== vb.length) {
      throw new CompileError(span, `vector lengths differ (${va.length} vs ${vb.length}).`);
    }
    let acc = this.arith('*', this.regVal(va[0]!), this.regVal(vb[0]!), span, ctx);
    for (let i = 1; i < va.length; i++) {
      const prod = this.arith('*', this.regVal(va[i]!), this.regVal(vb[i]!), span, ctx);
      acc = this.arith('+', acc, prod, span, ctx);
    }
    return acc;
  }

  private emitLerpVal(a: Val, b: Val, t: Val, span: Span, ctx: BodyCtx): Value {
    const diff = this.arith('-', b, a, span, ctx);
    const scaled = this.arith('*', diff, t, span, ctx);
    return this.arith('+', a, scaled, span, ctx);
  }

  private emitClampVal(x: Val, lo: Val, hi: Val, span: Span, ctx: BodyCtx): Value {
    const clampedHi = this.binaryF32('min', x, hi, span, ctx);
    return this.binaryF32('max', clampedHi, lo, span, ctx);
  }

  private emitAbsVal(x: Val, span: Span, ctx: BodyCtx, negOne: Val): Value {
    const nx = this.arith('*', x, negOne, span, ctx);
    return this.binaryF32('max', x, nx, span, ctx);
  }

  private emitSelectF32(condReg: number, thenVal: Val, elseVal: Val, span: Span, ctx: BodyCtx): Value {
    const tReg = this.coerce(thenVal, { t: 'f32' }, span, ctx);
    const eReg = this.coerce(elseVal, { t: 'f32' }, span, ctx);
    const rd = ctx.emit.alloc(span);
    const move = INTERNAL_BY_NAME.get('$move')!;
    const sel = INTERNAL_BY_NAME.get('$select')!;
    ctx.emit.push({ insn: insn(move.op, rd, eReg), builtin: move, reads: [eReg] });
    ctx.emit.push({ insn: insn(sel.op, rd, condReg, tReg), builtin: sel, reads: [condReg, tReg, rd] });
    return this.regVal(rd);
  }

  private emitLtF32(a: Val, b: Val, span: Span, ctx: BodyCtx): number {
    const ltRow = BUILTIN.get('lt')!;
    const ra = this.coerce(a, { t: 'f32' }, span, ctx);
    const rb = this.coerce(b, { t: 'f32' }, span, ctx);
    const rd = ctx.emit.alloc(span);
    ctx.emit.push({ insn: insn(ltRow.op, rd, ra, rb, 0), builtin: ltRow, reads: [ra, rb] });
    return rd;
  }

  private allocNoiseConstants(span: Span, ctx: BodyCtx, is3d: boolean) {
    const c = (v: number): Val => this.materialize({ k: 'const', value: v }, { t: 'f32' }, span, ctx.emit);
    return {
      c1: c(1),
      c2: c(2),
      c3: c(3),
      c11: c(11),
      c17: c(17),
      c23: c(23),
      c37: c(37),
      c53: c(53),
      c60: is3d ? c(60) : null,
      c76: is3d ? null : c(76),
      c65521: c(65521),
    };
  }

  private emitLatticeNoise2d(
    x: Val,
    y: Val,
    seed: Val,
    K: ReturnType<Checker['allocNoiseConstants']>,
    span: Span,
    ctx: BodyCtx,
  ): Value {
    const wrap17 = (k: Val): Value => {
      const q = this.arith('/', k, K.c17, span, ctx);
      const fl = this.unaryF32('floor', q, span, ctx);
      const prod = this.arith('*', K.c17, fl, span, ctx);
      return this.arith('-', k, prod, span, ctx);
    };
    const fract65521 = (n: Val): Value => {
      const q = this.arith('/', n, K.c65521, span, ctx);
      const fl = this.unaryF32('floor', q, span, ctx);
      return this.arith('-', q, fl, span, ctx);
    };
    const hermite = (f: Val): Value => {
      const f2 = this.arith('*', f, f, span, ctx);
      const twoF = this.arith('*', K.c2, f, span, ctx);
      const threeMinus = this.arith('-', K.c3, twoF, span, ctx);
      return this.arith('*', f2, threeMinus, span, ctx);
    };

    const ix0 = this.unaryF32('floor', x, span, ctx);
    const iy0 = this.unaryF32('floor', y, span, ctx);
    const ux = hermite(this.arith('-', x, ix0, span, ctx));
    const uy = hermite(this.arith('-', y, iy0, span, ctx));

    const isVal = wrap17(this.unaryF32('floor', seed, span, ctx));
    const px0 = wrap17(ix0);
    const py0 = wrap17(iy0);

    const xyTerm = this.arith('+', this.arith('*', px0, K.c23, span, ctx), this.arith('*', py0, K.c53, span, ctx), span, ctx);
    const base = this.arith('+', this.arith('+', xyTerm, this.arith('*', isVal, K.c11, span, ctx), span, ctx), K.c37, span, ctx);

    const u00 = base;
    const u10 = this.arith('+', base, K.c23, span, ctx);
    const u01 = this.arith('+', base, K.c53, span, ctx);
    const u11 = this.arith('+', base, K.c76!, span, ctx);

    const c00 = fract65521(this.arith('*', u00, u00, span, ctx));
    const c10 = fract65521(this.arith('*', u10, u10, span, ctx));
    const c01 = fract65521(this.arith('*', u01, u01, span, ctx));
    const c11 = fract65521(this.arith('*', u11, u11, span, ctx));

    const nx0 = this.emitLerpVal(c00, c10, ux, span, ctx);
    const nx1 = this.emitLerpVal(c01, c11, ux, span, ctx);
    const n = this.emitLerpVal(nx0, nx1, uy, span, ctx);
    return this.arith('-', this.arith('*', n, K.c2, span, ctx), K.c1, span, ctx);
  }

  private emitLatticeNoise3d(
    x: Val,
    y: Val,
    z: Val,
    seed: Val,
    K: ReturnType<Checker['allocNoiseConstants']>,
    span: Span,
    ctx: BodyCtx,
  ): Value {
    const wrap17 = (k: Val): Value => {
      const q = this.arith('/', k, K.c17, span, ctx);
      const fl = this.unaryF32('floor', q, span, ctx);
      const prod = this.arith('*', K.c17, fl, span, ctx);
      return this.arith('-', k, prod, span, ctx);
    };
    const fract65521 = (n: Val): Value => {
      const q = this.arith('/', n, K.c65521, span, ctx);
      const fl = this.unaryF32('floor', q, span, ctx);
      return this.arith('-', q, fl, span, ctx);
    };
    const hermite = (f: Val): Value => {
      const f2 = this.arith('*', f, f, span, ctx);
      const twoF = this.arith('*', K.c2, f, span, ctx);
      const threeMinus = this.arith('-', K.c3, twoF, span, ctx);
      return this.arith('*', f2, threeMinus, span, ctx);
    };

    const ix0 = this.unaryF32('floor', x, span, ctx);
    const iy0 = this.unaryF32('floor', y, span, ctx);
    const iz0 = this.unaryF32('floor', z, span, ctx);
    const ux = hermite(this.arith('-', x, ix0, span, ctx));
    const uy = hermite(this.arith('-', y, iy0, span, ctx));
    const uz = hermite(this.arith('-', z, iz0, span, ctx));

    const isVal = wrap17(this.unaryF32('floor', seed, span, ctx));
    const px0 = wrap17(ix0);
    const py0 = wrap17(iy0);
    const pz0 = wrap17(iz0);

    const b00 = this.arith('+', this.arith('*', px0, K.c23, span, ctx), this.arith('*', py0, K.c37, span, ctx), span, ctx);
    const b10 = this.arith('+', b00, K.c23, span, ctx);
    const b01 = this.arith('+', b00, K.c37, span, ctx);
    const b11 = this.arith('+', b00, K.c60!, span, ctx);

    const z0 = this.arith('+', this.arith('+', this.arith('*', pz0, K.c53, span, ctx), this.arith('*', isVal, K.c11, span, ctx), span, ctx), K.c37, span, ctx);
    const z1 = this.arith('+', z0, K.c53, span, ctx);

    const corner = (b: Val, zk: Val): Value => {
      const u = this.arith('+', b, zk, span, ctx);
      return fract65521(this.arith('*', u, u, span, ctx));
    };

    const c000 = corner(b00, z0);
    const c100 = corner(b10, z0);
    const c010 = corner(b01, z0);
    const c110 = corner(b11, z0);
    const c001 = corner(b00, z1);
    const c101 = corner(b10, z1);
    const c011 = corner(b01, z1);
    const c111 = corner(b11, z1);

    const nx00 = this.emitLerpVal(c000, c100, ux, span, ctx);
    const nx10 = this.emitLerpVal(c010, c110, ux, span, ctx);
    const nx01 = this.emitLerpVal(c001, c101, ux, span, ctx);
    const nx11 = this.emitLerpVal(c011, c111, ux, span, ctx);

    const ny0 = this.emitLerpVal(nx00, nx10, uy, span, ctx);
    const ny1 = this.emitLerpVal(nx01, nx11, uy, span, ctx);
    const n = this.emitLerpVal(ny0, ny1, uz, span, ctx);
    return this.arith('-', this.arith('*', n, K.c2, span, ctx), K.c1, span, ctx);
  }

  // ── math & logic derived forms (MATH_FORMS) ───────────────────────────────────────────────────
  // Each composes from instructions already proved across Machine, TS, WASM and WGSL; none adds an opcode.

  /** lt(a, b) over already-evaluated values: a u32 condition. */
  private ltOf(a: Val, b: Val, span: Span, ctx: BodyCtx): Value {
    const row = BUILTIN.get('lt')!;
    const ra = this.coerce(a, { t: 'f32' }, span, ctx);
    const rb = this.coerce(b, { t: 'f32' }, span, ctx);
    const rd = ctx.emit.alloc(span);
    ctx.emit.push({ insn: insn(row.op, rd, ra, rb, 0), builtin: row, reads: [ra, rb] });
    return { k: 'reg', reg: rd, type: { t: 'u32' } };
  }

  /** select(c, a, b) over already-evaluated values of a known type (constants materialised). */
  private selectOf(c: Val, a: Val, b: Val, type: YType, span: Span, ctx: BodyCtx): Value {
    const cr = this.coerce(c, { t: 'u32' }, span, ctx);
    const ar = this.coerce(a, type, span, ctx);
    const br = this.coerce(b, type, span, ctx);
    const rd = ctx.emit.alloc(span);
    const move = INTERNAL_BY_NAME.get('$move')!;
    const sel = INTERNAL_BY_NAME.get('$select')!;
    ctx.emit.push({ insn: insn(move.op, rd, br), builtin: move, reads: [br] });
    ctx.emit.push({ insn: insn(sel.op, rd, cr, ar), builtin: sel, reads: [cr, ar, rd] });
    return { k: 'reg', reg: rd, type };
  }

  /** A condition operand: a u32 register, or a constant (non-zero holds). */
  private condOf(v: Val, span: Span, ctx: BodyCtx): Val {
    if (v.k === 'const') return { k: 'const', value: v.value !== 0 ? 1 : 0 };
    if (v.k === 'reg' && v.type.t === 'u32') return v;
    throw new CompileError(span, `a condition is a u32 (e.g. lt(a, b), gt, and, not), got ${describeVal(v)}.`);
  }

  private notOf(c: Val, span: Span, ctx: BodyCtx): Value {
    return this.selectOf(this.condOf(c, span, ctx), { k: 'const', value: 0 }, { k: 'const', value: 1 }, { t: 'u32' }, span, ctx);
  }

  private b2fOf(c: Val, span: Span, ctx: BodyCtx): Value {
    return this.selectOf(this.condOf(c, span, ctx), { k: 'const', value: 1 }, { k: 'const', value: 0 }, { t: 'f32' }, span, ctx);
  }

  /** Horner: c0 + x·(c1 + x·(c2 + …)). */
  private horner(x: Val, coeffs: readonly number[], span: Span, ctx: BodyCtx): Value {
    let acc: Val = { k: 'const', value: coeffs[coeffs.length - 1]! };
    for (let i = coeffs.length - 2; i >= 0; i--) {
      acc = this.arith('+', { k: 'const', value: coeffs[i]! }, this.arith('*', x, acc, span, ctx), span, ctx);
    }
    return acc.k === 'const' ? this.materialize(acc, { t: 'f32' }, span, ctx.emit) : (acc as Value);
  }

  /** x − 2π·round(x / 2π), Cody–Waite split so the subtraction does not lose the low bits of 2π. */
  private reduceTwoPi(x: Val, span: Span, ctx: BodyCtx): Value {
    const k = this.unaryF32('floor', this.arith('+', this.arith('*', x, { k: 'const', value: 1 / (2 * Math.PI) }, span, ctx), { k: 'const', value: 0.5 }, span, ctx), span, ctx);
    const P1 = 6.28125; // exactly representable
    const P2 = 2 * Math.PI - P1;
    const hi = this.arith('-', x, this.arith('*', k, { k: 'const', value: P1 }, span, ctx), span, ctx);
    return this.arith('-', hi, this.arith('*', k, { k: 'const', value: P2 }, span, ctx), span, ctx);
  }

  private sinOf(x: Val, span: Span, ctx: BodyCtx): Value {
    const t = this.reduceTwoPi(x, span, ctx);
    const t2 = this.arith('*', t, t, span, ctx);
    // sin t = t·(1 − t²/3! + t⁴/5! − …), through t¹⁵ — truncation below 1e-9 on [−π, π].
    const c: number[] = [];
    let f = 1;
    for (let n = 0; n < 8; n++) {
      if (n > 0) f *= (2 * n) * (2 * n + 1);
      c.push((n % 2 === 0 ? 1 : -1) / f);
    }
    return this.arith('*', t, this.horner(t2, c, span, ctx), span, ctx);
  }

  private cosOf(x: Val, span: Span, ctx: BodyCtx): Value {
    const t = this.reduceTwoPi(x, span, ctx);
    const t2 = this.arith('*', t, t, span, ctx);
    // cos t = 1 − t²/2! + t⁴/4! − …, through t¹⁸.
    const c: number[] = [];
    let f = 1;
    for (let n = 0; n < 10; n++) {
      if (n > 0) f *= (2 * n - 1) * (2 * n);
      c.push((n % 2 === 0 ? 1 : -1) / f);
    }
    return this.horner(t2, c, span, ctx);
  }

  private signOf(x: Val, span: Span, ctx: BodyCtx): Value {
    const pos = this.b2fOf(this.ltOf({ k: 'const', value: 0 }, x, span, ctx), span, ctx);
    const neg = this.b2fOf(this.ltOf(x, { k: 'const', value: 0 }, span, ctx), span, ctx);
    return this.arith('-', pos, neg, span, ctx);
  }

  private atanOf(x: Val, span: Span, ctx: BodyCtx): Value {
    const a = this.binaryF32('max', x, this.arith('*', x, { k: 'const', value: -1 }, span, ctx), span, ctx);
    const inv = this.ltOf({ k: 'const', value: 1 }, a, span, ctx);
    const recip = this.arith('/', { k: 'const', value: 1 }, a, span, ctx);
    const z = this.selectOf(inv, recip, a, { t: 'f32' }, span, ctx);
    // Half-angle: atan z = 2·atan(z / (1 + sqrt(1 + z²))), so |w| ≤ tan(π/8) ≈ 0.4142 for |z| ≤ 1.
    const root = this.unaryF32('sqrt', this.arith('+', { k: 'const', value: 1 }, this.arith('*', z, z, span, ctx), span, ctx), span, ctx);
    const w = this.arith('/', z, this.arith('+', { k: 'const', value: 1 }, root, span, ctx), span, ctx);
    const w2 = this.arith('*', w, w, span, ctx);
    const series = this.arith('*', w, this.horner(w2, [1, -1 / 3, 1 / 5, -1 / 7, 1 / 9, -1 / 11, 1 / 13, -1 / 15], span, ctx), span, ctx);
    const s = this.arith('*', { k: 'const', value: 2 }, series, span, ctx);
    const r = this.selectOf(inv, this.arith('-', { k: 'const', value: Math.PI / 2 }, s, span, ctx), s, { t: 'f32' }, span, ctx);
    return this.arith('*', r, this.signOf(x, span, ctx), span, ctx);
  }

  private atan2Of(y: Val, x: Val, span: Span, ctx: BodyCtx): Value {
    const base = this.atanOf(this.arith('/', y, x, span, ctx), span, ctx);
    const xneg = this.ltOf(x, { k: 'const', value: 0 }, span, ctx);
    const yneg = this.ltOf(y, { k: 'const', value: 0 }, span, ctx);
    const turn = this.selectOf(yneg, { k: 'const', value: -Math.PI }, { k: 'const', value: Math.PI }, { t: 'f32' }, span, ctx);
    const adj = this.selectOf(xneg, turn, { k: 'const', value: 0 }, { t: 'f32' }, span, ctx);
    const r = this.arith('+', base, adj, span, ctx);
    // x = 0: y/x is ±∞ and atan gives ±π/2 with the sign of y — already right. x = y = 0: 0/0, so 0 by definition.
    const x0 = this.selectOf(this.ltOf(x, { k: 'const', value: 0 }, span, ctx), { k: 'const', value: 0 }, this.selectOf(this.ltOf({ k: 'const', value: 0 }, x, span, ctx), { k: 'const', value: 0 }, { k: 'const', value: 1 }, { t: 'u32' }, span, ctx), { t: 'u32' }, span, ctx);
    const y0 = this.selectOf(this.ltOf(y, { k: 'const', value: 0 }, span, ctx), { k: 'const', value: 0 }, this.selectOf(this.ltOf({ k: 'const', value: 0 }, y, span, ctx), { k: 'const', value: 0 }, { k: 'const', value: 1 }, { t: 'u32' }, span, ctx), { t: 'u32' }, span, ctx);
    const both = this.selectOf(x0, y0, { k: 'const', value: 0 }, { t: 'u32' }, span, ctx);
    return this.selectOf(both, { k: 'const', value: 0 }, r, { t: 'f32' }, span, ctx);
  }

  private logOf(x: Val, span: Span, ctx: BodyCtx): Value {
    // Estimate: z = x^(1/256) by eight square roots, ln z ≈ 2·atanh((z − 1)/(z + 1)); ln x = 256·ln z.
    let z: Val = x;
    for (let i = 0; i < 8; i++) z = this.unaryF32('sqrt', z, span, ctx);
    const u = this.arith('/', this.arith('-', z, { k: 'const', value: 1 }, span, ctx), this.arith('+', z, { k: 'const', value: 1 }, span, ctx), span, ctx);
    const u2 = this.arith('*', u, u, span, ctx);
    const at = this.arith('*', u, this.horner(u2, [1, 1 / 3, 1 / 5, 1 / 7], span, ctx), span, ctx);
    let y: Value = this.arith('*', { k: 'const', value: 512 }, at, span, ctx);
    // Two Halley steps on exp: y ← y + 2·(x − eʸ)/(x + eʸ). Cubic convergence recovers what f32 sqrt lost.
    for (let i = 0; i < 2; i++) {
      const ey = this.unaryF32('exp', y, span, ctx);
      const num = this.arith('*', { k: 'const', value: 2 }, this.arith('-', x, ey, span, ctx), span, ctx);
      y = this.arith('+', y, this.arith('/', num, this.arith('+', x, ey, span, ctx), span, ctx), span, ctx);
    }
    return y;
  }

  private mathForm(e: Extract<Expr, { kind: 'call' }>, scope: ReadonlyMap<string, Val>, ctx: BodyCtx): Value {
    const span = e.span;
    const arity: Record<string, number> = {
      gt: 2, ge: 2, le: 2, eq: 2, ne: 2, not: 1, and: 2, or: 2, b2f: 1, sign: 1, step: 2, ceil: 1, round: 1, trunc: 1,
      sin: 1, cos: 1, tan: 1, atan: 1, atan2: 2, asin: 1, acos: 1, log: 1, log2: 1, log10: 1, exp2: 1, pow: 2,
      steno_chord_resonance: 4,
    };
    const want = arity[e.callee]!;
    if (e.args.length !== want) throw new CompileError(span, `${e.callee} takes ${want} argument${want === 1 ? '' : 's'}, got ${e.args.length}.`);
    const args = e.args.map((a) => this.expr(a, scope, ctx));
    const [a, b] = args as [Val, Val];
    const C = (value: number): Val => ({ k: 'const', value });
    const u32: YType = { t: 'u32' };
    const f32: YType = { t: 'f32' };
    switch (e.callee) {
      case 'gt': return this.ltOf(b, a, span, ctx);
      case 'ge': return this.notOf(this.ltOf(a, b, span, ctx), span, ctx);
      case 'le': return this.notOf(this.ltOf(b, a, span, ctx), span, ctx);
      case 'eq': {
        const neither = this.selectOf(this.ltOf(a, b, span, ctx), C(0), this.notOf(this.ltOf(b, a, span, ctx), span, ctx), u32, span, ctx);
        return neither;
      }
      case 'ne': {
        const eq = this.selectOf(this.ltOf(a, b, span, ctx), C(0), this.notOf(this.ltOf(b, a, span, ctx), span, ctx), u32, span, ctx);
        return this.notOf(eq, span, ctx);
      }
      case 'not': return this.notOf(a, span, ctx);
      case 'and': return this.selectOf(this.condOf(a, span, ctx), this.condOf(b, span, ctx), C(0), u32, span, ctx);
      case 'or': return this.selectOf(this.condOf(a, span, ctx), C(1), this.condOf(b, span, ctx), u32, span, ctx);
      case 'b2f': return this.b2fOf(a, span, ctx);
      case 'sign': return this.signOf(a, span, ctx);
      case 'step': return this.b2fOf(this.notOf(this.ltOf(b, a, span, ctx), span, ctx), span, ctx);
      case 'ceil': return this.arith('*', this.unaryF32('floor', this.arith('*', a, C(-1), span, ctx), span, ctx), C(-1), span, ctx);
      case 'round': return this.unaryF32('floor', this.arith('+', a, C(0.5), span, ctx), span, ctx);
      case 'trunc': {
        const fl = this.unaryF32('floor', a, span, ctx);
        const ce = this.arith('*', this.unaryF32('floor', this.arith('*', a, C(-1), span, ctx), span, ctx), C(-1), span, ctx);
        return this.selectOf(this.ltOf(a, C(0), span, ctx), ce, fl, f32, span, ctx);
      }
      case 'sin': return this.sinOf(a, span, ctx);
      case 'cos': return this.cosOf(a, span, ctx);
      case 'tan': return this.arith('/', this.sinOf(a, span, ctx), this.cosOf(a, span, ctx), span, ctx);
      case 'atan': return this.atanOf(a, span, ctx);
      case 'atan2': return this.atan2Of(a, b, span, ctx);
      case 'asin': {
        const c = this.unaryF32('sqrt', this.arith('-', C(1), this.arith('*', a, a, span, ctx), span, ctx), span, ctx);
        return this.atan2Of(a, c, span, ctx);
      }
      case 'acos': {
        const s = this.unaryF32('sqrt', this.arith('-', C(1), this.arith('*', a, a, span, ctx), span, ctx), span, ctx);
        return this.atan2Of(s, a, span, ctx);
      }
      case 'log': return this.logOf(a, span, ctx);
      case 'log2': return this.arith('*', this.logOf(a, span, ctx), C(1 / Math.LN2), span, ctx);
      case 'log10': return this.arith('*', this.logOf(a, span, ctx), C(1 / Math.LN10), span, ctx);
      case 'exp2': return this.unaryF32('exp', this.arith('*', a, C(Math.LN2), span, ctx), span, ctx);
      case 'pow': {
        if (b.k === 'const' && Number.isInteger(b.value) && Math.abs(b.value) <= 32) {
          // Exact repeated squaring: works for any sign of x, which exp(y·log x) cannot.
          let n = Math.abs(b.value);
          if (n === 0) return this.materialize({ k: 'const', value: 1 }, f32, span, ctx.emit);
          let base: Val = a;
          let acc: Val | null = null;
          while (n > 0) {
            if (n & 1) acc = acc === null ? base : this.arith('*', acc, base, span, ctx);
            n >>= 1;
            if (n > 0) base = this.arith('*', base, base, span, ctx);
          }
          const r = acc!.k === 'const' ? this.materialize(acc as Extract<Val, { k: 'const' }>, f32, span, ctx.emit) : (acc as Value);
          return b.value < 0 ? this.arith('/', C(1), r, span, ctx) : r;
        }
        return this.unaryF32('exp', this.arith('*', b, this.logOf(a, span, ctx), span, ctx), span, ctx);
      }
      case 'steno_chord_resonance': {
        const [, , cArg, dArg] = args as [Val, Val, Val, Val];
        const dFrPos = this.binaryF32('max', C(0), a, span, ctx);
        const hamPos = this.binaryF32('max', C(0), b, span, ctx);
        const freqPos = this.binaryF32('max', C(0), cArg, span, ctx);
        const stridePos = this.binaryF32('max', C(0), this.arith('-', dArg, C(1), span, ctx), span, ctx);
        const numer = this.arith(
          '*',
          this.arith('+', C(1), freqPos, span, ctx),
          this.arith('+', C(1), this.arith('*', C(0.12), stridePos, span, ctx), span, ctx),
          span,
          ctx,
        );
        const denom = this.arith(
          '*',
          this.arith('+', C(1), dFrPos, span, ctx),
          this.arith('+', C(1), this.arith('*', C(0.35), hamPos, span, ctx), span, ctx),
          span,
          ctx,
        );
        return this.arith('/', numer, denom, span, ctx);
      }
      default:
        throw new CompileError(span, `${e.callee} is not a math form.`);
    }
  }

  private graphicsForm(
    e: Extract<Expr, { kind: 'call' }>,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx,
  ): Value {
    const span = e.span;
    const f32: YType = { t: 'f32' };
    const args = e.args.map((a) => this.expr(a, scope, ctx));

    switch (e.callee) {
      case 'vec2': {
        if (args.length !== 1 && args.length !== 2) {
          throw new CompileError(span, `vec2 takes 1 or 2 arguments, got ${args.length}.`);
        }
        const r0 = this.coerce(args[0]!, f32, span, ctx);
        const r1 = args.length === 2 ? this.coerce(args[1]!, f32, span, ctx) : r0;
        return { k: 'array', type: { t: 'array', element: f32, len: 2 }, regs: [r0, r1] };
      }
      case 'vec3': {
        if (args.length !== 1 && args.length !== 3) {
          throw new CompileError(span, `vec3 takes 1 or 3 arguments, got ${args.length}.`);
        }
        const r0 = this.coerce(args[0]!, f32, span, ctx);
        const r1 = args.length === 3 ? this.coerce(args[1]!, f32, span, ctx) : r0;
        const r2 = args.length === 3 ? this.coerce(args[2]!, f32, span, ctx) : r0;
        return { k: 'array', type: { t: 'array', element: f32, len: 3 }, regs: [r0, r1, r2] };
      }
      case 'vec4f': {
        if (args.length !== 1 && args.length !== 4) {
          throw new CompileError(span, `vec4f takes 1 or 4 arguments, got ${args.length}.`);
        }
        const r0 = this.coerce(args[0]!, f32, span, ctx);
        const r1 = args.length === 4 ? this.coerce(args[1]!, f32, span, ctx) : r0;
        const r2 = args.length === 4 ? this.coerce(args[2]!, f32, span, ctx) : r0;
        const r3 = args.length === 4 ? this.coerce(args[3]!, f32, span, ctx) : r0;
        return { k: 'array', type: { t: 'array', element: f32, len: 4 }, regs: [r0, r1, r2, r3] };
      }
      case 'fract': {
        if (args.length !== 1) throw new CompileError(span, `fract takes 1 argument, got ${args.length}.`);
        const x = args[0]!;
        const fl = this.unaryF32('floor', x, span, ctx);
        return this.arith('-', x, fl, span, ctx);
      }
      case 'saturate': {
        if (args.length !== 1) throw new CompileError(span, `saturate takes 1 argument, got ${args.length}.`);
        return this.emitClampVal(args[0]!, { k: 'const', value: 0 }, { k: 'const', value: 1 }, span, ctx);
      }
      case 'dot': {
        if (args.length === 2) {
          const va = this.vecRegs(args[0]!, span, ctx);
          const vb = this.vecRegs(args[1]!, span, ctx);
          return this.emitDotRegs(va, vb, span, ctx);
        }
        if (args.length === 4) {
          const r = args.map((v) => this.coerce(v, f32, span, ctx));
          return this.emitDotRegs([r[0]!, r[1]!], [r[2]!, r[3]!], span, ctx);
        }
        if (args.length === 6) {
          const r = args.map((v) => this.coerce(v, f32, span, ctx));
          return this.emitDotRegs([r[0]!, r[1]!, r[2]!], [r[3]!, r[4]!, r[5]!], span, ctx);
        }
        throw new CompileError(span, `dot takes 2 vector arguments (or 4/6 f32 scalars), got ${args.length}.`);
      }
      case 'cross': {
        if (args.length !== 2) throw new CompileError(span, `cross takes 2 3D vectors, got ${args.length}.`);
        const va = this.vecRegs(args[0]!, span, ctx);
        const vb = this.vecRegs(args[1]!, span, ctx);
        if (va.length !== 3 || vb.length !== 3) {
          throw new CompileError(span, `cross requires 3D vectors, got lengths ${va.length} and ${vb.length}.`);
        }
        const [ax, ay, az] = va.map((r) => this.regVal(r)) as [Val, Val, Val];
        const [bx, by, bz] = vb.map((r) => this.regVal(r)) as [Val, Val, Val];
        const cx = this.arith(
          '-',
          this.arith('*', ay, bz, span, ctx),
          this.arith('*', az, by, span, ctx),
          span,
          ctx,
        );
        const cy = this.arith(
          '-',
          this.arith('*', az, bx, span, ctx),
          this.arith('*', ax, bz, span, ctx),
          span,
          ctx,
        );
        const cz = this.arith(
          '-',
          this.arith('*', ax, by, span, ctx),
          this.arith('*', ay, bx, span, ctx),
          span,
          ctx,
        );
        return {
          k: 'array',
          type: { t: 'array', element: f32, len: 3 },
          regs: [
            this.coerce(cx, f32, span, ctx),
            this.coerce(cy, f32, span, ctx),
            this.coerce(cz, f32, span, ctx),
          ],
        };
      }
      case 'length': {
        if (args.length === 1) {
          const vv = this.vecRegs(args[0]!, span, ctx);
          return this.unaryF32('sqrt', this.emitDotRegs(vv, vv, span, ctx), span, ctx);
        }
        if (args.length === 2 || args.length === 3) {
          const regs = args.map((v) => this.coerce(v, f32, span, ctx));
          return this.unaryF32('sqrt', this.emitDotRegs(regs, regs, span, ctx), span, ctx);
        }
        throw new CompileError(span, `length takes 1 vector (or 2..3 f32 scalars), got ${args.length}.`);
      }
      case 'distance': {
        if (args.length === 2) {
          const va = this.vecRegs(args[0]!, span, ctx);
          const vb = this.vecRegs(args[1]!, span, ctx);
          if (va.length !== vb.length) {
            throw new CompileError(span, `distance vector lengths differ (${va.length} vs ${vb.length}).`);
          }
          const diffs = va.map((ra, i) =>
            this.coerce(this.arith('-', this.regVal(ra), this.regVal(vb[i]!), span, ctx), f32, span, ctx),
          );
          return this.unaryF32('sqrt', this.emitDotRegs(diffs, diffs, span, ctx), span, ctx);
        }
        if (args.length === 4 || args.length === 6) {
          const half = args.length / 2;
          const diffs: number[] = [];
          for (let i = 0; i < half; i++) {
            diffs.push(this.coerce(this.arith('-', args[i]!, args[i + half]!, span, ctx), f32, span, ctx));
          }
          return this.unaryF32('sqrt', this.emitDotRegs(diffs, diffs, span, ctx), span, ctx);
        }
        throw new CompileError(span, `distance takes 2 vectors (or 4/6 f32 scalars), got ${args.length}.`);
      }
      case 'normalize': {
        if (args.length !== 1) throw new CompileError(span, `normalize takes 1 vector, got ${args.length}.`);
        const vv = this.vecRegs(args[0]!, span, ctx);
        const len = this.unaryF32('sqrt', this.emitDotRegs(vv, vv, span, ctx), span, ctx);
        const cond = this.emitLtF32({ k: 'const', value: 1e-12 }, len, span, ctx);
        const zero = this.materialize({ k: 'const', value: 0 }, f32, span, ctx.emit);
        const safeLen = this.emitSelectF32(cond, len, { k: 'const', value: 1 }, span, ctx);
        const outRegs = vv.map((r) => {
          const q = this.arith('/', this.regVal(r), safeLen, span, ctx);
          return this.coerce(this.emitSelectF32(cond, q, zero, span, ctx), f32, span, ctx);
        });
        return { k: 'array', type: { t: 'array', element: f32, len: vv.length }, regs: outRegs };
      }
      case 'reflect': {
        if (args.length !== 2) throw new CompileError(span, `reflect takes 2 vectors (i, n), got ${args.length}.`);
        const vi = this.vecRegs(args[0]!, span, ctx);
        const vn = this.vecRegs(args[1]!, span, ctx);
        if (vi.length !== vn.length) {
          throw new CompileError(span, `reflect vector lengths differ (${vi.length} vs ${vn.length}).`);
        }
        const twoDot = this.arith('*', { k: 'const', value: 2 }, this.emitDotRegs(vn, vi, span, ctx), span, ctx);
        const outRegs = vi.map((ri, k) => {
          const scaled = this.arith('*', twoDot, this.regVal(vn[k]!), span, ctx);
          return this.coerce(this.arith('-', this.regVal(ri), scaled, span, ctx), f32, span, ctx);
        });
        return { k: 'array', type: { t: 'array', element: f32, len: vi.length }, regs: outRegs };
      }
      case 'noise2d': {
        const K = this.allocNoiseConstants(span, ctx, false);
        if (args.length === 1 || (args.length === 2 && args[0]!.k === 'array')) {
          const vp = this.vecRegs(args[0]!, span, ctx);
          if (vp.length < 2) throw new CompileError(span, 'noise2d expects a 2D vector.');
          const seed = args[1] ?? { k: 'const', value: 0 };
          return this.emitLatticeNoise2d(this.regVal(vp[0]!), this.regVal(vp[1]!), seed, K, span, ctx);
        }
        if (args.length === 2 || args.length === 3) {
          return this.emitLatticeNoise2d(args[0]!, args[1]!, args[2] ?? { k: 'const', value: 0 }, K, span, ctx);
        }
        throw new CompileError(span, `noise2d takes (p, seed?) or (x, y, seed?), got ${args.length} arguments.`);
      }
      case 'noise3d': {
        const K = this.allocNoiseConstants(span, ctx, true);
        if (args.length === 1 || (args.length === 2 && args[0]!.k === 'array')) {
          const vp = this.vecRegs(args[0]!, span, ctx);
          if (vp.length < 3) throw new CompileError(span, 'noise3d expects a 3D vector.');
          const seed = args[1] ?? { k: 'const', value: 0 };
          return this.emitLatticeNoise3d(
            this.regVal(vp[0]!),
            this.regVal(vp[1]!),
            this.regVal(vp[2]!),
            seed,
            K,
            span,
            ctx,
          );
        }
        if (args.length === 3 || args.length === 4) {
          return this.emitLatticeNoise3d(
            args[0]!,
            args[1]!,
            args[2]!,
            args[3] ?? { k: 'const', value: 0 },
            K,
            span,
            ctx,
          );
        }
        throw new CompileError(span, `noise3d takes (p, seed?) or (x, y, z, seed?), got ${args.length} arguments.`);
      }
      case 'fbm2d': {
        const K = this.allocNoiseConstants(span, ctx, false);
        let px: Val;
        let py: Val;
        let seed: Val;
        let octArg: Val | undefined;
        if (args.length >= 1 && args[0]!.k === 'array') {
          const vp = this.vecRegs(args[0]!, span, ctx);
          if (vp.length < 2) throw new CompileError(span, 'fbm2d expects a 2D vector.');
          px = this.regVal(vp[0]!);
          py = this.regVal(vp[1]!);
          seed = args[1] ?? { k: 'const', value: 0 };
          octArg = args[2];
        } else if (args.length >= 2 && args.length <= 4) {
          px = args[0]!;
          py = args[1]!;
          seed = args[2] ?? { k: 'const', value: 0 };
          octArg = args[3];
        } else {
          throw new CompileError(span, `fbm2d takes (p, seed?, octaves?) or (x, y, seed?, octaves?).`);
        }
        if (octArg && (octArg.k !== 'const' || !Number.isInteger(octArg.value) || octArg.value < 1 || octArg.value > 3)) {
          throw new CompileError(span, 'fbm2d octaves in Yare must be a compile-time integer in [1, 3].');
        }
        const octaves = octArg && octArg.k === 'const' ? octArg.value : 3;
        let sum: Val | null = null;
        let amp = 1;
        let norm = 0;
        let freq = 1;
        for (let o = 0; o < octaves; o++) {
          const ox = freq === 1 ? px : this.arith('*', px, { k: 'const', value: freq }, span, ctx);
          const oy = freq === 1 ? py : this.arith('*', py, { k: 'const', value: freq }, span, ctx);
          const os = o === 0 ? seed : this.arith('+', seed, { k: 'const', value: o * 17 }, span, ctx);
          const n = this.emitLatticeNoise2d(ox, oy, os, K, span, ctx);
          const term = amp === 1 ? n : this.arith('*', n, { k: 'const', value: amp }, span, ctx);
          sum = sum ? this.arith('+', sum, term, span, ctx) : term;
          norm += amp;
          amp *= 0.5;
          freq *= 2;
        }
        return this.arith('/', sum!, { k: 'const', value: norm }, span, ctx);
      }
      case 'fbm3d': {
        const K = this.allocNoiseConstants(span, ctx, true);
        let px: Val;
        let py: Val;
        let pz: Val;
        let seed: Val;
        let octArg: Val | undefined;
        if (args.length >= 1 && args[0]!.k === 'array') {
          const vp = this.vecRegs(args[0]!, span, ctx);
          if (vp.length < 3) throw new CompileError(span, 'fbm3d expects a 3D vector.');
          px = this.regVal(vp[0]!);
          py = this.regVal(vp[1]!);
          pz = this.regVal(vp[2]!);
          seed = args[1] ?? { k: 'const', value: 0 };
          octArg = args[2];
        } else if (args.length >= 3 && args.length <= 5) {
          px = args[0]!;
          py = args[1]!;
          pz = args[2]!;
          seed = args[3] ?? { k: 'const', value: 0 };
          octArg = args[4];
        } else {
          throw new CompileError(span, `fbm3d takes (p, seed?, octaves?) or (x, y, z, seed?, octaves?).`);
        }
        if (octArg && (octArg.k !== 'const' || !Number.isInteger(octArg.value) || octArg.value < 1 || octArg.value > 2)) {
          throw new CompileError(span, 'fbm3d octaves in Yare must be a compile-time integer in [1, 2].');
        }
        const octaves = octArg && octArg.k === 'const' ? octArg.value : 2;
        let sum: Val | null = null;
        let amp = 1;
        let norm = 0;
        let freq = 1;
        for (let o = 0; o < octaves; o++) {
          const ox = freq === 1 ? px : this.arith('*', px, { k: 'const', value: freq }, span, ctx);
          const oy = freq === 1 ? py : this.arith('*', py, { k: 'const', value: freq }, span, ctx);
          const oz = freq === 1 ? pz : this.arith('*', pz, { k: 'const', value: freq }, span, ctx);
          const os = o === 0 ? seed : this.arith('+', seed, { k: 'const', value: o * 17 }, span, ctx);
          const n = this.emitLatticeNoise3d(ox, oy, oz, os, K, span, ctx);
          const term = amp === 1 ? n : this.arith('*', n, { k: 'const', value: amp }, span, ctx);
          sum = sum ? this.arith('+', sum, term, span, ctx) : term;
          norm += amp;
          amp *= 0.5;
          freq *= 2;
        }
        return this.arith('/', sum!, { k: 'const', value: norm }, span, ctx);
      }
      case 'sdf_sphere': {
        let vp: readonly number[];
        let rad: Val;
        if (args.length === 2) {
          vp = this.vecRegs(args[0]!, span, ctx);
          if (vp.length !== 3) throw new CompileError(span, 'sdf_sphere expects a 3D point.');
          rad = args[1]!;
        } else if (args.length === 4) {
          vp = [
            this.coerce(args[0]!, f32, span, ctx),
            this.coerce(args[1]!, f32, span, ctx),
            this.coerce(args[2]!, f32, span, ctx),
          ];
          rad = args[3]!;
        } else {
          throw new CompileError(span, `sdf_sphere takes (p, r) or (px, py, pz, r), got ${args.length}.`);
        }
        const len = this.unaryF32('sqrt', this.emitDotRegs(vp, vp, span, ctx), span, ctx);
        return this.arith('-', len, rad, span, ctx);
      }
      case 'sdf_box': {
        let vp: readonly number[];
        let vb: readonly number[];
        if (args.length === 2) {
          vp = this.vecRegs(args[0]!, span, ctx);
          vb = this.vecRegs(args[1]!, span, ctx);
          if (vp.length !== 3 || vb.length !== 3) throw new CompileError(span, 'sdf_box expects 3D vectors.');
        } else if (args.length === 6) {
          const rs = args.map((a) => this.coerce(a, f32, span, ctx));
          vp = [rs[0]!, rs[1]!, rs[2]!];
          vb = [rs[3]!, rs[4]!, rs[5]!];
        } else {
          throw new CompileError(span, `sdf_box takes (p, b) or 6 scalars, got ${args.length}.`);
        }
        const negOne = this.materialize({ k: 'const', value: -1 }, f32, span, ctx.emit);
        const zero = this.materialize({ k: 'const', value: 0 }, f32, span, ctx.emit);
        const qx = this.arith('-', this.emitAbsVal(this.regVal(vp[0]!), span, ctx, negOne), this.regVal(vb[0]!), span, ctx);
        const qy = this.arith('-', this.emitAbsVal(this.regVal(vp[1]!), span, ctx, negOne), this.regVal(vb[1]!), span, ctx);
        const qz = this.arith('-', this.emitAbsVal(this.regVal(vp[2]!), span, ctx, negOne), this.regVal(vb[2]!), span, ctx);
        const ox = this.coerce(this.binaryF32('max', qx, zero, span, ctx), f32, span, ctx);
        const oy = this.coerce(this.binaryF32('max', qy, zero, span, ctx), f32, span, ctx);
        const oz = this.coerce(this.binaryF32('max', qz, zero, span, ctx), f32, span, ctx);
        const outside = this.unaryF32('sqrt', this.emitDotRegs([ox, oy, oz], [ox, oy, oz], span, ctx), span, ctx);
        const inside = this.binaryF32('min', this.binaryF32('max', qx, this.binaryF32('max', qy, qz, span, ctx), span, ctx), zero, span, ctx);
        return this.arith('+', outside, inside, span, ctx);
      }
      case 'sdf_capsule': {
        if (args.length !== 4) {
          throw new CompileError(span, `sdf_capsule takes 4 arguments (p, a, b, r), got ${args.length}.`);
        }
        const vp = this.vecRegs(args[0]!, span, ctx);
        const va = this.vecRegs(args[1]!, span, ctx);
        const vb = this.vecRegs(args[2]!, span, ctx);
        if (vp.length !== 3 || va.length !== 3 || vb.length !== 3) {
          throw new CompileError(span, 'sdf_capsule expects 3D vectors (p, a, b).');
        }
        const pa = vp.map((rp, i) =>
          this.coerce(this.arith('-', this.regVal(rp), this.regVal(va[i]!), span, ctx), f32, span, ctx),
        );
        const ba = vb.map((rb, i) =>
          this.coerce(this.arith('-', this.regVal(rb), this.regVal(va[i]!), span, ctx), f32, span, ctx),
        );
        const paba = this.emitDotRegs(pa, ba, span, ctx);
        const baba = this.binaryF32('max', this.emitDotRegs(ba, ba, span, ctx), { k: 'const', value: 1e-12 }, span, ctx);
        const h = this.emitClampVal(this.arith('/', paba, baba, span, ctx), { k: 'const', value: 0 }, { k: 'const', value: 1 }, span, ctx);
        const dRegs = pa.map((rpa, i) =>
          this.coerce(
            this.arith('-', this.regVal(rpa), this.arith('*', this.regVal(ba[i]!), h, span, ctx), span, ctx),
            f32,
            span,
            ctx,
          ),
        );
        return this.arith('-', this.unaryF32('sqrt', this.emitDotRegs(dRegs, dRegs, span, ctx), span, ctx), args[3]!, span, ctx);
      }
      case 'sdf_torus': {
        let vp: readonly number[];
        let majorR: Val;
        let minorR: Val;
        if (args.length === 3) {
          vp = this.vecRegs(args[0]!, span, ctx);
          if (vp.length !== 3) throw new CompileError(span, 'sdf_torus expects a 3D point.');
          majorR = args[1]!;
          minorR = args[2]!;
        } else if (args.length === 5) {
          vp = [
            this.coerce(args[0]!, f32, span, ctx),
            this.coerce(args[1]!, f32, span, ctx),
            this.coerce(args[2]!, f32, span, ctx),
          ];
          majorR = args[3]!;
          minorR = args[4]!;
        } else {
          throw new CompileError(span, `sdf_torus takes (p, majorR, minorR) or 5 scalars, got ${args.length}.`);
        }
        const xzLen = this.unaryF32('sqrt', this.emitDotRegs([vp[0]!, vp[2]!], [vp[0]!, vp[2]!], span, ctx), span, ctx);
        const qx = this.coerce(this.arith('-', xzLen, majorR, span, ctx), f32, span, ctx);
        const qLen = this.unaryF32('sqrt', this.emitDotRegs([qx, vp[1]!], [qx, vp[1]!], span, ctx), span, ctx);
        return this.arith('-', qLen, minorR, span, ctx);
      }
      case 'sdf_smooth_union': {
        if (args.length !== 3) {
          throw new CompileError(span, `sdf_smooth_union takes 3 arguments (d1, d2, k), got ${args.length}.`);
        }
        const [d1, d2, k] = args as [Val, Val, Val];
        const cond = this.emitLtF32({ k: 'const', value: 1e-6 }, k, span, ctx);
        const safeK = this.binaryF32('max', k, { k: 'const', value: 1e-6 }, span, ctx);
        const halfDiff = this.arith('*', { k: 'const', value: 0.5 }, this.arith('-', d2, d1, span, ctx), span, ctx);
        const rawH = this.arith('+', { k: 'const', value: 0.5 }, this.arith('/', halfDiff, safeK, span, ctx), span, ctx);
        const h = this.emitClampVal(rawH, { k: 'const', value: 0 }, { k: 'const', value: 1 }, span, ctx);
        const blended = this.emitLerpVal(d2, d1, h, span, ctx);
        const roundTerm = this.arith('*', this.arith('*', safeK, h, span, ctx), this.arith('-', { k: 'const', value: 1 }, h, span, ctx), span, ctx);
        const smoothVal = this.arith('-', blended, roundTerm, span, ctx);
        return this.emitSelectF32(cond, smoothVal, this.binaryF32('min', d1, d2, span, ctx), span, ctx);
      }
      case 'sdf_smooth_subtract': {
        if (args.length !== 3) {
          throw new CompileError(span, `sdf_smooth_subtract takes 3 arguments (d1, d2, k), got ${args.length}.`);
        }
        const [d1, d2, k] = args as [Val, Val, Val];
        const negD2 = this.arith('*', d2, { k: 'const', value: -1 }, span, ctx);
        const cond = this.emitLtF32({ k: 'const', value: 1e-6 }, k, span, ctx);
        const safeK = this.binaryF32('max', k, { k: 'const', value: 1e-6 }, span, ctx);
        const halfSum = this.arith('*', { k: 'const', value: 0.5 }, this.arith('+', d1, d2, span, ctx), span, ctx);
        const rawH = this.arith('-', { k: 'const', value: 0.5 }, this.arith('/', halfSum, safeK, span, ctx), span, ctx);
        const h = this.emitClampVal(rawH, { k: 'const', value: 0 }, { k: 'const', value: 1 }, span, ctx);
        const blended = this.emitLerpVal(d1, negD2, h, span, ctx);
        const roundTerm = this.arith('*', this.arith('*', safeK, h, span, ctx), this.arith('-', { k: 'const', value: 1 }, h, span, ctx), span, ctx);
        const smoothVal = this.arith('+', blended, roundTerm, span, ctx);
        return this.emitSelectF32(cond, smoothVal, this.binaryF32('max', d1, negD2, span, ctx), span, ctx);
      }
      default:
        throw new CompileError(span, `unsupported graphics form '${e.callee}'.`);
    }
  }

  /**
   * The compile-time duplex forms. `duplex` pairs, `swap` re-labels; neither
   * emits an instruction. `resonate(d, θ)` is `verdict(diverge(d), θ)`.
   */
  private duplexForm(
    e: Extract<Expr, { kind: 'call' }>,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx,
  ): Value {
    const arity = e.callee === 'swap' ? 1 : 2;
    if (e.args.length !== arity)
      throw new CompileError(e.span, `${e.callee} takes ${arity} argument(s), got ${e.args.length}.`);
    if (e.callee === 'resonate') {
      const span = e.span;
      return this.call(
        {
          kind: 'call',
          callee: 'verdict',
          args: [{ kind: 'call', callee: 'diverge', args: [e.args[0]!], span }, e.args[1]!],
          span,
        },
        scope,
        ctx,
      );
    }
    const vals = e.args.map((a) => this.expr(a, scope, ctx));
    if (e.callee === 'swap') {
      const d = vals[0]!;
      if (d.k !== 'duplex') throw new CompileError(e.span, `swap takes a duplex, got ${describeVal(d)}.`);
      return {
        k: 'duplex',
        fwd: d.mir,
        mir: d.fwd,
        type: { t: 'duplex', lead: d.type.mirror, mirror: d.type.lead },
      };
    }
    const [f, m] = vals;
    if (f!.k !== 'reg' || f!.type.t !== 'tera' || m!.k !== 'reg' || m!.type.t !== 'tera') {
      throw new CompileError(
        e.span,
        `duplex pairs two tera strands, got ${describeVal(f!)} and ${describeVal(m!)}.`,
      );
    }
    return {
      k: 'duplex',
      fwd: f!.reg,
      mir: m!.reg,
      type: { t: 'duplex', lead: f!.type.lens, mirror: m!.type.lens },
    };
  }

  /** A `weights` declaration: a kind the VM binds, and a shape of two positive integers. */
  private weightsDecl(d: Extract<Decl, { kind: 'weights' }>): WeightBinding {
    if (d.tensorKind !== 'int4' && d.tensorKind !== 'ternary' && d.tensorKind !== '1bit' && d.tensorKind !== 'f32')
      throw new CompileError(
        d.span,
        `weights ${d.name}: kind ${d.tensorKind} is not bound; int4, ternary, 1bit and f32 are.`,
      );
    for (const [what, n] of [
      ['rows', d.rows],
      ['cols', d.cols],
    ] as const)
      if (!(Number.isInteger(n) && n >= 1 && n <= 2 ** 24))
        throw new CompileError(
          d.span,
          `weights ${d.name}: ${what} must be an integer in [1, 2^24], got ${n}.`,
        );
    if (d.rows * d.cols > 2 ** 31)
      throw new CompileError(d.span, `weights ${d.name}: ${d.rows} × ${d.cols} is more than 2^31 weights.`);
    return { name: d.name, kind: d.tensorKind, rows: d.rows, cols: d.cols, tensor: d.tensor };
  }

  /**
   * `wat(W, row, col)`, `wdot(W, row, col, x)`, `wmat(W, row, col, x)` (class 0x9).
   * The binding becomes a slot (rs2); row and col must be compile-time constants and
   * become one static element offset in the pool. A runtime value never picks a weight.
   *
   * `wrow(W, t, col)` is the one typed exception (ADR-021): the row is a `token` in
   * rs1, a parameter or a literal, and only the column is a static offset. A literal
   * row is bounds-checked here; a parameter's is checked at run time, on every path.
   */
  private weightForm(
    e: Extract<Expr, { kind: 'call' }>,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx,
  ): Value {
    const b = WEIGHT_FORMS.get(e.callee)!;
    const spec = b.params[0]!;
    if (spec.k !== 'weights') throw new CompileError(e.span, 'unreachable weight row.');
    const gather = spec.access === 'row4';
    const takesX = spec.access === 'dot4' || spec.access === 'mat4';
    const arity = takesX ? 4 : 3;
    if (e.args.length !== arity)
      throw new CompileError(
        e.span,
        `${b.name} takes ${arity} arguments (weights, ${gather ? 'token' : 'row'}, col${takesX ? ', x' : ''}), got ${e.args.length}.`,
      );
    const [w, rowE, colE, xE] = e.args;
    const binding = w!.kind === 'ref' ? this.weightDecls.get(w!.name) : undefined;
    if (!binding) throw new CompileError(w!.span, `${b.name}'s first argument names a weights binding.`);
    const index = (arg: Expr, what: 'row' | 'col', limit: number): number => {
      const v = this.expr(arg, scope, ctx);
      if (v.k !== 'const')
        throw new CompileError(
          arg.span,
          `${b.name}: ${what} must be a compile-time constant. Which weight is read is fixed in the program; a runtime value never becomes a weight index${what === 'row' ? ' (wrow reads a row by token)' : ''}.`,
        );
      if (!(Number.isInteger(v.value) && v.value >= 0 && v.value < limit))
        throw new CompileError(
          arg.span,
          `${b.name}: ${what} ${v.value} is outside ${binding.name}'s ${limit} ${what}s.`,
        );
      return v.value;
    };
    const reads: number[] = [];
    let offset: number;
    if (gather) {
      offset = index(colE!, 'col', binding.cols);
      reads.push(this.token(b, binding, rowE!, scope, ctx).reg);
    } else {
      offset = index(rowE!, 'row', binding.rows) * binding.cols + index(colE!, 'col', binding.cols);
    }
    const problem = accessProblem(binding, spec.access, offset);
    if (problem) throw new CompileError(e.span, `${b.name} on ${binding.name}: ${problem}`);
    if (xE) {
      const x = this.expr(xE, scope, ctx);
      if (x.k !== 'reg' || x.type.t !== 'vec4')
        throw new CompileError(xE.span, `${b.name}'s x must be a vec4, got ${describeVal(x)}.`);
      reads.push(x.reg);
    }
    const rd = ctx.emit.alloc(e.span);
    ctx.emit.push({
      insn: insn(b.op, rd, reads[0] ?? 0, ctx.emit.weightSlot(binding, e.span), offset),
      builtin: b,
      reads,
    });
    return { k: 'reg', reg: rd, type: { t: b.result as ScalarTypeName } };
  }

  /**
   * The row of a `wrow`: a token parameter, or a literal (checked against the rows
   * here and materialised as a token). Anything else — a `u32`, a cell, a phase, an
   * `f32`, a computed value — is refused: meaning never becomes the index.
   */
  private token(
    b: Builtin,
    binding: WeightBinding,
    arg: Expr,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx,
  ): Extract<Val, { k: 'reg' }> {
    let v = this.expr(arg, scope, ctx);
    const literal = v.k === 'const' ? v.value : v.k === 'reg' ? v.lit : undefined;
    if (literal !== undefined) {
      const problem = rowProblem(binding, literal);
      if (problem) throw new CompileError(arg.span, `${b.name} on ${binding.name}: ${problem}`);
    }
    if (v.k === 'const') v = this.materialize(v, { t: INDEX_TYPE }, arg.span, ctx.emit);
    if (v.k !== 'reg' || v.type.t !== INDEX_TYPE)
      throw new CompileError(
        arg.span,
        `${b.name}'s row must be a token, got ${describeVal(v)}: ${TOKEN_ONLY}`,
      );
    return v;
  }

  private call(
    e: Extract<Expr, { kind: 'call' }>,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx | null,
  ): Value {
    const cf = CONST_FUNCTIONS.get(e.callee);
    if (cf) {
      if (e.args.length !== cf.arity)
        throw new CompileError(e.span, `${e.callee} takes ${cf.arity} argument(s).`);
      const args = e.args.map((a) => this.expr(a, scope, ctx));
      if (args.some((a) => a.k !== 'const'))
        throw new CompileError(
          e.span,
          `${e.callee} is evaluated at compile time; its arguments must be constants.`,
        );
      return { k: 'const', value: cf.fn(...args.map((a) => (a as Extract<Val, { k: 'const' }>).value)) };
    }
    if (!ctx) throw new CompileError(e.span, `${e.callee}(…) is not a compile-time constant.`);

    // A bare call inside a library function means *that function's own* module — never the caller's, and
    // never another library module's. The library is closed: it was compiled and verified on its own, so
    // a call graph that stays inside it is total by construction.
    const here = ctx.mod === undefined ? undefined : this.libraryFns.get(`${ctx.mod}.${e.callee}`);
    if (here) return this.inline(here.fn, e, scope, ctx, `${here.mod}.${here.fn.name}`, here.mod);
    const user = ctx.mod === undefined ? this.fns.get(e.callee) : undefined;
    if (user) return this.inline(user, e, scope, ctx);
    const lib = this.libraryFns.get(e.callee);
    if (lib) return this.inline(lib.fn, e, scope, ctx, `${lib.mod}.${lib.fn.name}`, lib.mod);
    // Nothing else takes a dotted callee, so a cross-module call resolves here or is refused by name:
    // the module it names, or the function in it.
    if (e.callee.includes('.')) {
      const [mod, name] = e.callee.split('.') as [string, string];
      throw new CompileError(
        e.span,
        this.libraryModules.has(mod)
          ? `${mod} has no function '${name}'.`
          : `${mod} is not a module this one was compiled against: pass its source in compile()'s library option.`,
      );
    }
    if (DUPLEX_FORMS.has(e.callee)) return this.duplexForm(e, scope, ctx);
    if (OTHER_FORMS.has(e.callee)) return this.otherForm(e, scope, ctx);
    if (GRAPHICS_FORMS.has(e.callee)) return this.graphicsForm(e, scope, ctx);
    if (MATH_FORMS.has(e.callee)) return this.mathForm(e, scope, ctx);
    if (WEIGHT_FORMS.has(e.callee)) return this.weightForm(e, scope, ctx);

    const b = BUILTIN.get(e.callee);
    if (!b)
      throw new CompileError(
        e.span,
        ctx.mod === undefined
          ? `unknown function '${e.callee}'.`
          : `${ctx.mod} has no function '${e.callee}', and it is not a builtin: a library function calls its own module's functions and the builtins.`,
      );
    if (e.args.length !== b.params.length)
      throw new CompileError(e.span, `${b.name} takes ${b.params.length} argument(s), got ${e.args.length}.`);

    let lens: string | undefined;
    let lensArg: string | undefined;
    let imm: number | undefined;
    const reads: number[] = [];
    b.params.forEach((spec, i) => {
      const arg = e.args[i]!;
      const where = `${b.name} argument ${i + 1}`;
      if (spec.k === 'weights')
        throw new CompileError(arg.span, 'unreachable: weight rows are resolved by weightForm.');
      if (spec.k === 'lens') {
        if (arg.kind !== 'ref' || !this.lenses.has(arg.name))
          throw new CompileError(arg.span, `${where} names a lens (e.g. technical).`);
        lensArg = arg.name;
        return;
      }
      let v = this.expr(arg, scope, ctx);
      if (v.k === 'array' || v.k === 'record')
        throw new CompileError(
          arg.span,
          `${where} is ${v.k === 'array' ? 'an array' : 'a record'}, and a builtin takes one register per argument. Pass ${v.k === 'array' ? 'an element (a[i])' : 'a field (r.f)'}; ${v.k === 'array' ? 'an index' : 'a field'} is a compile-time constant.`,
        );
      if (spec.k === 'imm') {
        if (v.k !== 'const')
          throw new CompileError(
            arg.span,
            `${where} (${spec.name}) is a VM immediate and must be a compile-time constant.`,
          );
        const problem = spec.check(v.value);
        if (problem) throw new CompileError(arg.span, `${b.name}: ${problem}`);
        imm = v.value;
        return;
      }
      if (v.k === 'const') {
        if (spec.type === 'tera' || spec.type === 'duplex')
          throw new CompileError(arg.span, `${where} must be a ${spec.type}, not a constant.`);
        v = this.materialize(v, { t: spec.type }, arg.span, ctx.emit);
      }
      if (spec.type === 'duplex') {
        // The sanctioned meeting point of two lenses: strands may be read differently.
        if (v.k !== 'duplex')
          throw new CompileError(arg.span, `${where} must be a duplex, got ${describeVal(v)}.`);
        reads.push(v.fwd, v.mir);
        return;
      }
      if (v.k === 'duplex')
        throw new CompileError(
          arg.span,
          `${where} takes one strand, not a duplex; read one with .forward or .mirror, or compare them with diverge / resonate.`,
        );
      if (spec.type === 'tera') {
        if (v.type.t !== 'tera')
          throw new CompileError(arg.span, `${where} must be a tera register, got ${typeName(v.type)}.`);
        if (lens === undefined) lens = v.type.lens;
        else if (lens !== v.type.lens) {
          throw new CompileError(
            arg.span,
            `${b.name}: lens mismatch — tera<${lens}> and tera<${v.type.lens}>. Both readings are valid, but one value never silently becomes the other; re-read explicitly with \`as ${lens}\`.`,
          );
        }
      } else if (v.type.t !== spec.type) {
        // `lt_u` is an *ordering* over unsigned words, so it accepts any type the register file backs with
        // one — a `cell`, a `page`, a `token`. That is a widening of the operand, never of the result: the
        // row's result is `u32`, so nothing here can produce an address from meaning, and the taint rule
        // that forbids it is untouched. It exists because `meji(a) == meji(b)` had no expression at all,
        // which is recorded in packages/yare/corpus/friction.ts as `cells-have-no-arithmetic`.
        //
        // `select` is excluded on purpose: it *moves* a whole value between the arms, so widening it would
        // let a `cell` be written into a `u32` slot and read back as a page.
        const ordered = b.op === OPCODE.LT_U && spec.type === 'u32' && isU32Backed(v.type.t);
        if (!ordered) {
          throw new CompileError(
            arg.span,
            `${where} must be ${spec.type}, got ${typeName(v.type)}${classHint(spec.type, v.type)}.`,
          );
        }
      }
      reads.push(v.reg);
    });

    const resultType: YType =
      b.result === 'tera'
        ? { t: 'tera', lens: lens! }
        : b.result === 'tera-of-lens-arg'
          ? { t: 'tera', lens: lensArg! }
          : { t: b.result };
    const rd = ctx.emit.alloc(e.span);
    ctx.emit.push({ insn: insn(b.op, rd, reads[0] ?? 0, reads[1] ?? 0, imm), builtin: b, reads });
    return { k: 'reg', reg: rd, type: resultType };
  }

  private inline(
    callee: FnDecl,
    e: Extract<Expr, { kind: 'call' }>,
    scope: ReadonlyMap<string, Val>,
    ctx: BodyCtx,
    label = callee.name,
    mod?: string,
  ): Value {
    if (ctx.stack.length >= MAX_INLINE_DEPTH)
      throw new CompileError(
        e.span,
        `calls nest deeper than ${MAX_INLINE_DEPTH} functions; inlining stops here.`,
      );
    if (ctx.stack.includes(label)) {
      throw new CompileError(
        e.span,
        `recursion: ${[...ctx.stack, label].join(' → ')}. Yare programs are total — every call is inlined and every program ends.`,
      );
    }
    // A callee's `ctx(…)` clause becomes parameters when *it* is compiled, but an inlined call has no
    // parameters of its own: its `ctx.hour` would read whichever register the caller's clause put there,
    // or none at all. Refused by name rather than silently reading the wrong hour — a decision made in a
    // made-up hour is a decision nobody can replay.
    if (callee.context?.length)
      throw new CompileError(
        e.span,
        `${label} declares ctx(${callee.context.join(', ')}), and an inlined call has no context of its own: its fields would become the caller's registers. Declare the same fields on the calling function, and read ctx there.`,
      );
    if (e.args.length !== callee.params.length)
      throw new CompileError(
        e.span,
        `${callee.name} takes ${callee.params.length} argument(s), got ${e.args.length}.`,
      );
    const inner = new Map<string, Val>();
    callee.params.forEach((p, i) => {
      const v = this.expr(e.args[i]!, scope, ctx);
      const want = this.type(p.type);
      const got = typeOf(v);
      if (
        got === null ? want.t !== 'f32' && want.t !== 'u32' && want.t !== INDEX_TYPE : !sameType(got, want)
      ) {
        throw new CompileError(
          e.args[i]!.span,
          `${callee.name}(${p.name}: ${typeName(want)}) given ${describeVal(v)}.`,
        );
      }
      inner.set(p.name, v);
    });
    const out = this.body(callee, inner, ctx.emit, [...ctx.stack, label], mod);
    const want = this.type(callee.result);
    const got = typeOf(out);
    if (got !== null && !sameType(got, want))
      throw new CompileError(
        callee.result.span,
        `fn ${callee.name} declares -> ${typeName(want)} but returns ${typeName(got)}.`,
      );
    return out;
  }
}

function classHint(want: ScalarTypeName, got: YType): string {
  const pair = `${want}/${got.t}`;
  if (pair === 'vec4/fr4')
    return ': fr4 is per-axis Fisher–Rao distances (θ-class), not probability coordinates — coordinate classes never mix';
  if (pair === 'page/cell' || pair === 'coord/vec4' || pair === 'coord/fr4')
    return ': meaning never becomes an address (Vortex ARCHITECTURE.md §3.1)';
  if (want === INDEX_TYPE) return `: ${TOKEN_ONLY}`;
  return '';
}

class Emitter {
  private next = 0;
  private readonly code: EmittedInsn[] = [];
  /** Weight bindings in first-use order; a binding's slot is its index. */
  readonly bindings: WeightBinding[] = [];

  weightSlot(b: WeightBinding, span: Span): number {
    const at = this.bindings.findIndex((x) => x.name === b.name);
    if (at >= 0) return at;
    if (this.bindings.length >= 256)
      throw new CompileError(span, 'a function may read at most 256 weights bindings.');
    return this.bindings.push(b) - 1;
  }

  alloc(span: Span): number {
    if (this.next >= REGISTER_COUNT)
      throw new CompileError(span, `program needs more than ${REGISTER_COUNT} registers.`);
    return this.next++;
  }

  push(e: EmittedInsn): void {
    this.code.push(e);
  }

  /** Instructions that contribute to the result registers, in order. Registers are single-assignment, so one backward pass suffices. */
  live(results: readonly number[]): EmittedInsn[] {
    const need = new Set(results);
    const keep: EmittedInsn[] = [];
    for (let i = this.code.length - 1; i >= 0; i--) {
      const c = this.code[i]!;
      if (!need.has(c.insn.rd)) continue;
      keep.push(c);
      for (const r of c.reads) need.add(r);
    }
    return keep.reverse();
  }
}

/**
 * Keep only the bindings live code reads, renumbered in order of first use, so a
 * function never asks to bind a tensor that only dead code touched.
 */
function compactWeights(
  code: readonly EmittedInsn[],
  bindings: readonly WeightBinding[],
): { code: EmittedInsn[]; weights: WeightBinding[] } {
  const slots = new Map<number, number>();
  const weights: WeightBinding[] = [];
  const out = code.map((c) => {
    if (c.builtin.params[0]?.k !== 'weights') return c;
    let s = slots.get(c.insn.rs2);
    if (s === undefined) {
      s = weights.push(bindings[c.insn.rs2]!) - 1;
      slots.set(c.insn.rs2, s);
    }
    return { ...c, insn: insn(c.insn.op, c.insn.rd, c.insn.rs1, s, c.insn.imm) };
  });
  return { code: out, weights };
}
