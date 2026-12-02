// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * What a model needs to write Yare that a library will admit (ADR-029).
 *
 * A model that has never seen the language needs three things: the shape of a proposal, the rules
 * admission enforces, and the vocabulary. The first two are prose, kept short; the vocabulary is
 * generated from the compiler's own builtin table, so it cannot drift from what the compiler
 * accepts. {@link EXAMPLE} is a complete proposal, and a test holds that it is admitted: a primer
 * whose example is refused would teach models to fail.
 *
 * This lives in the language's own package rather than in the kernel because **both** tiers of the
 * `yare_guide` tool need it: the running OS serves it from its MCP host, and the published `aamt`
 * CLI serves it with no kernel at all. Two copies of a primer that must stay true to a compiler is
 * two chances for one of them to be describing a language that no longer exists.
 */

import { BUILTINS, type ParamSpec } from './builtins';
import { FABRIC_BUILTINS } from './admit';

/** A complete module that admission accepts. */
export const EXAMPLE = `module mood.examples
lens technical = (thought, energy, resonance, action)
lens wisdom    = (thought, emotion, reason,    action)
frequency cap = capacity(0.5)

// Where this function sits in thought-space (optional): four numbers in [0, 1].
@tera(technical: 0.62, 0.40, 0.81, 0.30)
fn settle(a: tera<technical>, b: tera<technical>) -> tera<technical> weight 8 under cap {
  return geodesic(a, b, 0.25)
}

fn calm(a: tera<technical>) -> f32 weight 2 under cap {
  return coherence(a) * 0.5 + 0.5
}`;

const param = (p: ParamSpec): string => {
  switch (p.k) {
    case 'value':
      return p.type === 'tera' ? 'tera<L>' : p.type === 'duplex' ? 'duplex<…>' : p.type;
    case 'imm':
      return `${p.name}`; // an immediate: a literal number written in the source
    case 'lens':
      return 'lens';
    case 'weights':
      return 'weights';
  }
};

/** The builtins a proposal may use, one line each, from the compiler's own table. */
export function builtinLines(): string[] {
  return BUILTINS.filter((b) => !FABRIC_BUILTINS.has(b.name) && !b.params.some((p) => p.k === 'weights'))
    .map(
      (b) =>
        `${b.name}(${b.params.map(param).join(', ')}) -> ${b.result === 'tera' || b.result === 'tera-of-lens-arg' ? 'tera<L>' : b.result}: ${b.doc.split('\n')[0]!.trim()}`,
    )
    .sort();
}

export function yareGuide(): string {
  return [
    'Yare is the language this OS uses for small, safe programs over thought-space. A program is a MODULE of functions.',
    '',
    'Rules the library enforces on code you propose:',
    '- Every function must declare its cost: `weight N under <frequency>`, and the frequency must allow it (N <= capacity * 64).',
    '- Total: no recursion and no unbounded loops, so every program terminates. Nothing can be written outside its result.',
    '- Typed by lens: `tera<technical>` and `tera<wisdom>` are different types and cannot be mixed without an explicit conversion.',
    '- No `page` or `parent_page` (they address memory; a proposal reasons about meaning, not addresses).',
    '- At most 64 functions and 64 KiB of source. Anything refused comes back with its reasons: fix them and try again.',
    '',
    'A complete module that is admitted:',
    '',
    EXAMPLE,
    '',
    'Workflow: write the module, call yare_check for compile errors with line and column, yare_test to run the examples you wrote',
    'about your own functions, yare_explain to read what one function compiled to and did, yare_admit to dry-run the full gate, then',
    'yare_propose to submit it (give a one-line description per function in `docs`: search finds your code by those words).',
    'yare_search finds existing functions by meaning before you write a new one. yare_run runs an admitted function on arguments (one per parameter) and returns its result (a function that reads weights also needs `model`, a registered model id). Each run is charged to your instruction allowance.',
    '',
    'Builtins (L is a lens such as technical or wisdom):',
    ...builtinLines().map((l) => `  ${l}`),
  ].join('\n');
}
