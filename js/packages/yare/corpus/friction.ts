// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The refusals hit while writing the corpus, as data.
 *
 * ## Why this file exists
 *
 * Three `.yare` files existed before the corpus: `mind.yare` (56 lines), `tera.yare` (20), and the
 * builtin-coverage fixture. Against a 1,977-line front end that is a language which has been *designed*
 * and *tested* but never *lived in* — and it means every ergonomics question was unmeasured. Most
 * concretely: GR1 claims a model can author a Yare module here, and nothing in the repository had ever
 * established whether that is easy, hard, or impossible.
 *
 * The corpus in `packages/yare/corpus/` is the answer to that. This file is the other half: the
 * **friction log**, recording every refusal the compiler produced while it was written.
 *
 * It is data rather than prose on purpose, because `corpus.test.ts` **re-runs every one of them, in both
 * directions**. A `STANDING` entry that stops refusing fails the test and says so, and a `FIXED` entry
 * that starts refusing again fails it too. A friction log that cannot go stale is a friction log that
 * cannot lie.
 *
 * ## Reading the entries
 *
 * Cost is what they cost: `taught` means the message itself said what to do, `friction` means looking
 * something up, and `blocking` means a function could not be written at all. The blocking ones are the
 * only ones that argue for a change, and all three of them have now been argued for and won.
 */
export interface FrictionEntry {
  /** Stable id, so a test failure names one row rather than a wall of text. */
  readonly id: string;
  /** A runnable refusal. Compiled on its own, with no library. */
  readonly source: string;
  /** A substring of the diagnostic the compiler actually produced. */
  readonly refused: string;
  /** What it cost. */
  readonly cost: 'taught' | 'friction' | 'blocking';
  /** Why, in one or two sentences. */
  readonly note: string;
}

/**
 * Refusals that **still stand**, and which `corpus.test.ts` re-runs.
 *
 * If one of these stops being refused the test fails and names the row, because a front-end change that
 * silently invalidates the corpus's account of itself is exactly the thing nobody notices.
 */
export const STANDING: readonly FrictionEntry[] = [
  {
    id: 'no-if',
    source: `module f
frequency cap = capacity(0.5)
fn g(x: f32) -> u32 weight 4 under cap {
  if lt(0.5, x) { return 1 }
  return 0
}`,
    refused: "expected 'let', 'return', 'for' or an assignment",
    cost: 'taught',
    note:
      'There is no `if`. `select` is the conditional. This is the language working as designed — a program is ' +
      'a straight line — but an author arriving from any other language tries `if` first, every time.',
  },
  {
    id: 'const-needs-a-type',
    source: `module f
const ceiling = 0.5
frequency cap = capacity(ceiling)
fn g(x: f32) -> f32 weight 4 under cap { return x }`,
    refused: "expected ':', found '='",
    cost: 'friction',
    note:
      'Every `const` needs `: f32`. There is no inference for a module-level binding, which is the one place ' +
      'in the language where the type is obvious from context and is nevertheless required.',
  },
  {
    id: 'cap-is-reserved',
    source: `module f
const cap = 0.5
frequency c = capacity(cap)
fn g(x: f32) -> f32 weight 4 under c { return x }`,
    refused: "expected ':', found '='",
    cost: 'friction',
    note:
      '`cap` is reserved — it is the `under cap` of the yoke clause — so naming a frequency ceiling `cap` ' +
      'fails with a syntax error about a missing colon, which sends you looking in entirely the wrong place.',
  },
  {
    id: 'conservation-budget-must-be-constant',
    source: `module f
frequency cap = capacity(0.5)
fn g(x: vec4, budget: f32) -> f32 weight 4 under cap { return nu(x, budget) }`,
    refused: 'is a VM immediate and must be a compile-time constant',
    cost: 'friction',
    note:
      'The conservation budget cannot be chosen by the caller. κ reaches the instruction through the constant ' +
      'pool, which is the same reason every other operand is a register — but it means `nu` and `kappa_proj` ' +
      'are the only operations in the language whose *policy* is frozen at compile time. `routing.yare` takes a ' +
      'constant budget instead, so a caller cannot ask "would this fit under a tighter budget?".',
  },
  {
    id: 'examples-cannot-claim-an-address',
    source: `module f
lens technical = (thought, energy, resonance, action)
frequency cap = capacity(0.5)
fn cell_of(a: tera<technical>) -> cell weight 4 under cap { return meji(a) }
example cell_of([0.1, 0.2, 0.3, 0.4]) == 3`,
    refused: 'which cannot be written down',
    cost: 'friction',
    note:
      'An example may take an address as an *argument* but not claim one as a *result*, so the address- ' +
      'producing functions in `memory.yare` still carry no example for their output. `cell` has a perfectly ' +
      'good small domain (0–15) and is simply missing from the result side of `LITERAL_TYPES`.',
  },
];

/**
 * Refusals that were hit, and then **fixed** — which the corpus now depends on.
 *
 * This is the half that says what the exercise bought, so it is the half worth keeping. Each entry keeps
 * the refusal as it was, because that is what makes it evidence rather than a changelog line.
 *
 * Three of these were `blocking` and needed an ISA change, and all three found the same thing: the corpus
 * was asking questions the encoding had no answer for. Two opcodes closed them —
 *
 * - **`LT_U` (0xae)**, the unsigned ordering, and **only** the ordering. The u32 register file mixes
 *   conventions — `CHIRALITY` stores `sign + 1` so that 0 means "uninitialised", while `MEJI_IDX` and
 *   `STATE_DIST` store their value directly — and an ordering is invariant under a uniform bias while an
 *   equality is not. There is deliberately no `eq_u`.
 * - **`LANE` (0xaf)**, one lane of a vector by an **immediate** index. An immediate is a constant-pool
 *   entry, never a register, so it cannot be computed and it is not an addressing mode.
 *
 * `LT_U` widens its *operands* to every unsigned-word type and its *result* stays `u32`, which is the whole
 * safety property: a comparison can read an address and can never manufacture one.
 */
export const FIXED: readonly (FrictionEntry & { readonly nowCompiles: boolean })[] = [
  {
    id: 'select-needs-a-runtime-arm',
    source: `module f
frequency cap = capacity(0.5)
fn g(x: f32) -> u32 weight 4 under cap {
  let c = lt(0.5, x)
  return select(c, 1, 2)
}`,
    refused: 'select needs at least one runtime arm to know its type',
    cost: 'taught',
    nowCompiles: true,
    note:
      'Two bare literals gave `select` nothing to infer from. Fixed (2026-11-23) for Yare\'s Wata, whose visual graphs ' +
      'routinely branch between constants: two constant arms take their type from how they were written — integer ' +
      'literals are u32, anything else f32 (the parser now records `float` on a number literal).',
  },
  {
    id: 'examples-could-not-take-a-register',
    source: `module f
lens technical = (thought, energy, resonance, action)
frequency cap = capacity(0.5)
fn g(a: tera<technical>) -> f32 weight 4 under cap { return ri(a) }
example g([0.1, 0.2, 0.3, 0.4]) == 1.0`,
    refused: "only a type with a literal can be one",
    cost: 'blocking',
    nowCompiles: true,
    note:
      'Before the corpus, an `example` could not take a `vec4` or a `tera` — so *no* register-valued function ' +
      'could carry one, which is most of the language and all of the interesting part. Fixed by adding both to ' +
      '`LITERAL_TYPES`, and the first attempt at the reasoning was backwards: it assumed writing down `v` and ' +
      'deriving θ was the lossy direction. It is the *exact* direction — θ = 2·arcsin√v — and it is `v` from θ ' +
      'that costs sin²(θ/2), which is the whole reason `TeraReg` stores both. The corpus now carries 33 ' +
      'examples that could not have existed before it.',
  },
  {
    id: 'cells-have-no-arithmetic',
    // The source as it stands **now** — this is what the test compiles. The `refused` field keeps the
  // diagnostic it used to produce, which is why the entry is evidence rather than a changelog line.
  source: `module f
lens technical = (thought, energy, resonance, action)
frequency cap = capacity(0.5)
fn same(a: tera<technical>, b: tera<technical>) -> u32 weight 4 under cap {
  let ca = meji(a)
  let cb = meji(b)
  let less = lt_u(ca, cb)
  let more = lt_u(cb, ca)
  let yes: u32 = 1
  return select(less, 0, select(more, 0, yes))
}`,
    refused: 'arithmetic is on f32 only',
    cost: 'blocking',
    nowCompiles: true,
    note:
      'You could not compare two cells: `lt` took `f32`, and `cell`/`page`/`token` had no arithmetic at all, so ' +
      '`meji(a) == meji(b)` — "are these two states on the same shelf" — had no expression. `memory.yare` was ' +
      'first written around this by keeping every address inside and pushing the comparison to the host. Fixed ' +
      'by `LT_U`, and the work-around is gone: `same_cell` is back, spelled as two orderings. Note the fix did ' +
      'not add arithmetic — an ordering carries no information forward and returns a `u32`, so the rule that a ' +
      'cell cannot become a page is untouched.',
  },
  {
    id: 'u32-distances-have-no-arithmetic',
    source: `module f
lens technical = (thought, energy, resonance, action)
frequency cap = capacity(0.5)
fn close(a: tera<technical>, b: tera<technical>) -> u32 weight 4 under cap {
  let x = state64(a, v(a))
  let y = state64(b, v(b))
  let near: u32 = 2
  return lt_u(state_dist(x, y), near)
}`,
    refused: 'arithmetic is on f32 only',
    cost: 'blocking',
    nowCompiles: true,
    note:
      'The same wall reached the other way: `state_dist` returns a Hamming distance as a `u32`, so the natural ' +
      'threshold on it was inexpressible. Fixed by `LT_U`, and `closely_related` is back. Restoring it also ' +
      'turned up something the refusal had been hiding — `state64` is declared `u64` and named for 64 bits, ' +
      'but produces only 16 distinct values over 20,000 random registers with a maximum distance of 6. The first ' +
      'threshold written, 4, made the function return 1 for every input. That is a finding about existing code, ' +
      'not about the missing opcode, and it is recorded in `memory.yare`.',
  },
  {
    id: 'vec4-has-no-lane-index',
    source: `module f
lens technical = (thought, energy, resonance, action)
frequency cap = capacity(0.5)
fn first(a: tera<technical>) -> f32 weight 4 under cap {
  let back = recover(meji_dist(a))
  return lane(back, 0)
}`,
    refused: "'back' is vec4, not an array",
    cost: 'blocking',
    nowCompiles: true,
    note:
      'A `vec4` had no subscript: no `lane(v, i)` and no way to reach one lane, so anything comparing two ' +
      'vectors lane-by-lane had to project the whole vector and give up on the number. Fixed by `LANE`, whose ' +
      'index is an immediate and therefore a constant-pool entry. `axis_fr` already existed for the vector form ' +
      'and the error message did not say so; `recovery_error` in `memory.yare` is the function that wanted this.',
  },
];

/**
 * Limits that are **not** refusals, recorded because they are as much a part of the language's shape as
 * the refusals are.
 *
 * This one came out of restoring `recovery_error` with `LANE`. The function now exists and is exemplified
 * — and the first attempt at its example was `== 0.0`, which could never have held, because an `example` is
 * compared with `Object.is` and the 16-cell round trip is not bit-exact. The ceiling is real, it is not a
 * compiler message, and pretending otherwise would have put a wrong number in a committed file.
 */
export const CEILINGS: readonly { readonly id: string; readonly note: string }[] = [
  {
    id: 'examples-claim-bit-exactness',
    note:
      'Not a refusal: a *ceiling* on what an example can claim. An example is compared with `Object.is`, so it ' +
      'is bit-exact, and the 16-cell round trip is not bit-exact — `REG_V` recovers `v` from stored θ, which is ' +
      "the machine's one lossy direction. So `memory.yare`'s `recovery_error` can be exemplified at a *measured* " +
      'value (3.879103387463556e-9) but never claimed to be zero, and the tolerance in `is_lossless` has to be a ' +
      'named constant taken from the ISA\'s own parity suite rather than a number picked to make a test pass.',
  },
];
