// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Proposals: the closed set of actions a Yare function may return.
 *
 * A Yare function that decides what a citizen should do does not *do* it. It returns a value from this
 * set, and the host validates that value and carries it out through the world's own gates — the same
 * path a player's spoken request already takes (`world-service.ts`'s `actOn`). That is the platform's
 * rule applied to behaviour: **models propose, Yare admits, the world acts.**
 *
 * ## Why the set is closed, and why it is this one
 *
 * The set is `conversation.ts`'s `ConversationAction`, mirrored here kind-for-kind. That type is
 * already the world's own answer to "what can the simulation really do", so a citizen can never
 * propose something the world cannot carry out — which is what keeps "the reply is words, the action
 * is real" true when the decision comes from a program instead of a sentence.
 *
 * ## The encoding
 *
 * One `u32`: the kind in the low byte, an index in the rest (`kind | arg << 8`). A function builds one
 * with the `act_*` builtins and chooses between them with `select`, so the only learned decision
 * remains `select(lt(…))`. Arguments are **compile-time constants** — which place, which drive — since
 * a proposal's shape is an author's decision; what varies at run time is which proposal is returned.
 */

/** The kind of a proposal. The numbers are the ABI: the host decodes them. */
export const PROPOSAL_KIND = {
  none: 0,
  follow: 1,
  stop_following: 2,
  wait: 3,
  go_home: 4,
  go_work: 5,
  meet_need: 6,
  goto: 7,
  task: 8,
} as const;

export type ProposalKind = keyof typeof PROPOSAL_KIND;

/** Kinds by number, derived once so the two directions cannot drift apart. */
const KIND_BY_NUMBER: ReadonlyMap<number, ProposalKind> = new Map(
  (Object.keys(PROPOSAL_KIND) as ProposalKind[]).map((k) => [PROPOSAL_KIND[k], k]),
);

/** The four drives `meet_need` can name, in the order the index uses. */
export const PROPOSAL_DRIVES = ['hunger', 'thirst', 'energy', 'warmth'] as const;
export type ProposalDrive = (typeof PROPOSAL_DRIVES)[number];

export interface Proposal {
  readonly kind: ProposalKind;
  /** The index: a drive, a place, or a task. `0` when the kind takes none. */
  readonly arg: number;
}

/** Build the `u32` a function returns. `arg` must be a non-negative integer below 2²⁴. */
export function encodeProposal(kind: ProposalKind, arg = 0): number {
  if (!(Number.isInteger(arg) && arg >= 0 && arg < 2 ** 24))
    throw new Error(`yare: a proposal argument must be an integer in [0, 2^24), got ${arg}.`);
  return (PROPOSAL_KIND[kind] | (arg << 8)) >>> 0;
}

/**
 * Read a `u32` back. `null` for a word the host cannot act on — an unknown kind, or an argument out of
 * range — because a world handed something it cannot do must say so rather than guess.
 */
export function decodeProposal(word: number): Proposal | null {
  if (!(Number.isInteger(word) && word >= 0 && word < 2 ** 32)) return null;
  const kind = KIND_BY_NUMBER.get(word & 0xff);
  if (!kind) return null;
  return { kind, arg: word >>> 8 };
}

/** What a `u32` proposal word needs: the citizen's world, as indexable lists. */
export interface ProposalContext {
  /** District names a citizen could be sent to, in the order `act_goto`'s index uses. */
  readonly places: readonly string[];
  /** Task names, in the order `act_task`'s index uses. */
  readonly tasks: readonly string[];
}
