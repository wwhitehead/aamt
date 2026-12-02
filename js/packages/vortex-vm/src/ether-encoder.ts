// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * BeyondSight Ether — the learned, deterministic encoder.
 *
 * ## What this adds to `ether.ts`
 *
 * `ether.ts` is a lexical/geometric scorer: it ranks an enumerated candidate set from words and
 * TERA coordinates. This file is the *calibrated* tier: a two-layer int8/Q16.16 encoder whose
 * weights are learned offline (QAT with a margin-ranking loss), baked into a checkpoint, and then
 * evaluated in integer arithmetic only. It answers the same question — of these typed candidates,
 * which one? — but from a 32-dimensional state vector rather than from text.
 *
 * ## Why integer, to the last multiply
 *
 * The output feeds a world hash that is required to be *equal* across an AVX2 machine and an ARM
 * NEON machine, not close. A float dot product may be reassociated differently by two compilers, so
 * this path never uses one: every multiply is `Math.imul` (two's-complement i32), every shift is
 * arithmetic, and every addition is bounded so it cannot wrap. The bounds are part of the format:
 *
 *   - `x[i] ∈ [0, 65536]` (Q16.16),
 *   - `W1 ∈ Int8`, `|W1·x| ≤ 49 · 128 · 65536 < 2^29` (49 is the v2 width; v1 is 32),
 *   - `h = clamp((W1·x >> 8) + b1, 0, 32767)` — `h` is **int16**, which is what makes
 *     `_mm256_madd_epi16` and a NEON widening pair exact analogues,
 *   - `E ∈ Int8`, `|h·E| ≤ 64 · 32767 · 128 < 2^28`,
 *   - `z = (h·E + b_action) >> 16`.
 *
 * Because every partial sum is below 2^31, integer addition is associative across SIMD lane
 * groupings. {@link encodeEtherHiddenSimd} and {@link encodeEtherHidden} therefore produce identical
 * integers, and `test/ether-encoder.test.ts` asserts it rather than assuming it.
 *
 * ## Admission is still the caller's
 *
 * The encoder scores only the candidates it is handed, and it refuses a candidate it has no
 * embedding row for (`unknown_action`) instead of inventing a logit. The Ma'at gate belongs in
 * front of this: a forbidden action must be absent, never merely unlikely.
 */
import { decide, type Decision, type DecisionRecord } from './decision';
import { etherApportionQ16, etherSoftmaxWeights } from './ether';

/** The v1 encoder's fixed input width. */
export const ETHER_INPUT_DIM_V1 = 32;

/** The v2 width: v1's 32 slots plus Odu/Meji/tau/coherence features at 32–48. */
export const ETHER_INPUT_DIM_V2 = 49;

/** Backwards-compatible name for the v1 width. */
export const ETHER_INPUT_DIM = ETHER_INPUT_DIM_V1;

/** Both checkpoint widths this runtime decodes. The width is part of the checkpoint header. */
export const ETHER_INPUT_DIMS = [ETHER_INPUT_DIM_V1, ETHER_INPUT_DIM_V2] as const;

/** The hidden width. 64 keeps `h·E` inside int32 even at the int16 clamp. */
export const ETHER_HIDDEN_DIM = 64;

/** Q16.16 one. */
export const ETHER_Q16_ONE = 65536;

/** `h` is stored as int16 so the AVX2 `madd_epi16` path is exact. */
export const ETHER_HIDDEN_MAX = 32767;

/** Logit differences at or beyond this all quantise to the same weight (`1 << 30`). */
export const ETHER_MAX_LOGIT_DELTA = 30;

/** Left shift applied to the Layer-1 accumulator before the bias. */
const LAYER1_SHIFT = 8;

/** Right shift applied to the Layer-2 dot product. */
const LAYER2_SHIFT = 16;

/**
 * Why a candidate was not scored.
 *
 * `gate` is the caller's refusal; `unknown_action` is the encoder's. They are kept distinct because
 * "the actor may not do this" and "this checkpoint never learned this action" need different fixes.
 */
export type EtherEncoderRejection = 'gate' | 'empty' | 'unknown_action';

/** The eight learned role inputs, in the order the checkpoint expects them. */
export const ETHER_ROLES = [
  'labourer',
  'merchant',
  'artisan',
  'guard',
  'clerk',
  'healer',
  'hunter',
  'drifter',
] as const;

export type EtherRole = (typeof ETHER_ROLES)[number];

/**
 * The 32 inputs, named by what fills them.
 *
 * | slot | meaning |
 * |---|---|
 * | 0–3 | agent TERA `(T, E, R, A)` |
 * | 4–7 | district / voxel TERA centroid |
 * | 8–15 | the eight role profile weights |
 * | 16 | current hour-band work share |
 * | 17 | health |
 * | 18 | hostile fold |
 * | 19 | affinity tier |
 * | 20 | navigation reached |
 * | 21 | physics collision |
 * | 22 | acoustics intensity |
 * | 23 | needs pressure (the seventh observable) |
 * | 24–26 | Octo-Phase index, as three bits |
 * | 27 | phase progress |
 * | 28 | Ma'at authority headroom `(frequency − weight) / 64` |
 * | 29 | Ma'at pass (`ratio ≤ 1`) |
 * | 30 | frequency / 64 |
 * | 31 | reserved, zero |
 */
export interface EtherFeatureInput {
  readonly tera?: readonly [number, number, number, number];
  readonly districtTera?: readonly [number, number, number, number];
  readonly roles?: Partial<Record<EtherRole, number>>;
  readonly workShare?: number;
  readonly health?: number;
  readonly hostileFold?: number;
  readonly affinityTier?: number;
  readonly navReached?: number | boolean;
  readonly physicsCollision?: number | boolean;
  readonly acoustics?: number;
  readonly needsPressure?: number;
  /** 0–7. The encoder is only invoked during phase 7 (Evaluation) by the engine. */
  readonly octoPhase?: number;
  readonly phaseProgress?: number;
  readonly authorityHeadroom?: number;
  /** `weight / frequency`. `1` passes; anything above is unyoked. */
  readonly maatRatio?: number;
  readonly frequency?: number;
}

/**
 * The v2 inputs append the Odu-derived block to the v1 slots:
 *
 * | slot | meaning |
 * |---|---|
 * | 32–39 | Morton Odu cell bits, most significant first |
 * | 40–43 | Meji bits, most significant first |
 * | 44–45 | tau shell bits, high then low |
 * | 46 | resonance index |
 * | 47 | breath coherence |
 * | 48 | tau permanence |
 *
 * The caller computes the Odu/Meji/tau values from the same TERA vector with
 * `@maiiam/engine`'s `teraToOdu`, `teraToMeji` and `tauShellOfOdu`. This package stays
 * dependency-free; the checkpoint header decides which width a file uses.
 */
export interface EtherFeatureInputV2 extends EtherFeatureInput {
  readonly oduCell?: number;
  readonly meji?: number;
  readonly tauShell?: number;
  readonly resonanceIndex?: number;
  readonly breathCoherence?: number;
  readonly tauPermanence?: number;
}

/**
 * A decoded encoder. `actions` is the embedding row order: row `i` belongs to `actions[i]`.
 *
 * `descriptor` is the SHA-384 of the five payload sections, hex. An in-memory fixture may leave it
 * empty; a checkpoint loaded from disk must carry one.
 */
export interface EtherCheckpoint {
  readonly inputDim: number;
  readonly hiddenDim: number;
  readonly actions: readonly string[];
  /** `hiddenDim × inputDim`, row-major. */
  readonly w1: Int8Array;
  /** `hiddenDim` int32 biases. */
  readonly b1: Int32Array;
  /** `actions.length × hiddenDim`, row-major. */
  readonly actionEmbeddings: Int8Array;
  /** `actions.length` int32 biases, in Q16.16. */
  readonly actionBias: Int32Array;
  /** SHA-384 over the five payload sections, 96 hex characters; empty for a fixture. */
  readonly descriptor: string;
}

/** A checkpoint plus the action-id lookup the hot path needs. */
export interface EtherModel {
  readonly checkpoint: EtherCheckpoint;
  readonly actionIndex: ReadonlyMap<string, number>;
}

export interface EtherScoreRequest {
  readonly model: EtherModel;
  /** Integers in Q16.16 at the checkpoint's `inputDim` (32 or 49). Use the packers to build one. */
  readonly state: Int32Array | readonly number[];
  /** Admitted candidates, in the caller's order. `weight` is only used by the caller's gate. */
  readonly candidates: readonly { readonly id: string; readonly weight?: number }[];
  /** Admission, applied before any arithmetic. */
  readonly gate?: (id: string) => boolean;
  /** Ties are resolved by a seeded FNV-1a draw when present; without it a tie abstains. */
  readonly seed?: string | number | bigint;
  /** Absolute floor on the winner, Q16.16. Default 0 (act on a clear favourite). */
  readonly threshold?: number;
  /** Abstention band either side of the cutoff, Q16.16. Default hard. */
  readonly margin?: number;
  readonly model_?: string | null;
}

export interface EtherScoreResult {
  readonly choice: string | null;
  /** The winner's probability, Q16.16. */
  readonly score: number;
  /** Scored candidates only, summing to exactly `PROB_ONE`. */
  readonly probs: Readonly<Record<string, number>>;
  readonly scored: readonly string[];
  readonly rejected: readonly { readonly id: string; readonly reason: EtherEncoderRejection }[];
  /** The raw integer logits, for diagnostics and for a replay to compare. */
  readonly logits: Readonly<Record<string, number>>;
  readonly decision: Decision;
}


const clampInt = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);

/** A unit input to Q16.16, clamped. `undefined` is zero; NaN is zero rather than a poisoned logit. */
export function q16Unit(v: number | boolean | undefined): number {
  if (typeof v === 'boolean') return v ? ETHER_Q16_ONE : 0;
  if (v === undefined || !Number.isFinite(v)) return 0;
  return Math.round(clampInt(v, 0, 1) * ETHER_Q16_ONE);
}

/**
 * Pack the named inputs into the 32-slot Q16.16 vector, deterministically.
 *
 * Every field is optional and defaults to zero. Nothing here reads a clock or a random source: the
 * caller supplies `octoPhase`, the hour band and the Ma'at numbers from its own tick.
 */
export function packEtherFeatures(input: EtherFeatureInput): Int32Array {
  const x = new Int32Array(ETHER_INPUT_DIM);
  const tera = input.tera ?? [0, 0, 0, 0];
  const district = input.districtTera ?? [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) {
    x[i] = q16Unit(tera[i]);
    x[4 + i] = q16Unit(district[i]);
  }
  for (let i = 0; i < ETHER_ROLES.length; i++) x[8 + i] = q16Unit(input.roles?.[ETHER_ROLES[i]!]);
  x[16] = q16Unit(input.workShare);
  x[17] = q16Unit(input.health);
  x[18] = q16Unit(input.hostileFold);
  x[19] = q16Unit(input.affinityTier);
  x[20] = q16Unit(input.navReached);
  x[21] = q16Unit(input.physicsCollision);
  x[22] = q16Unit(input.acoustics);
  x[23] = q16Unit(input.needsPressure);

  const phase = Math.trunc(clampInt(input.octoPhase ?? 0, 0, 7));
  x[24] = phase & 1 ? ETHER_Q16_ONE : 0;
  x[25] = phase & 2 ? ETHER_Q16_ONE : 0;
  x[26] = phase & 4 ? ETHER_Q16_ONE : 0;
  x[27] = q16Unit(input.phaseProgress);
  x[28] = q16Unit(input.authorityHeadroom);
  x[29] = input.maatRatio === undefined ? ETHER_Q16_ONE : input.maatRatio <= 1 ? ETHER_Q16_ONE : 0;
  x[30] = q16Unit((input.frequency ?? 64) / 64);
  x[31] = 0;
  return x;
}

/**
 * Pack the 49-slot v2 vector. The first 32 slots are byte-for-byte the v1 vector; the appended
 * block is the Odu/Meji/tau/coherence state. Callers that only have TERA should compute the three
 * lattice fields with `@maiiam/engine` rather than duplicating the codebook here.
 */
export function packEtherFeaturesV2(input: EtherFeatureInputV2): Int32Array {
  const x = new Int32Array(ETHER_INPUT_DIM_V2);
  x.set(packEtherFeatures(input));
  const odu = Math.trunc(clampInt(input.oduCell ?? 0, 0, 255));
  const meji = Math.trunc(clampInt(input.meji ?? 0, 0, 15));
  const tau = Math.trunc(clampInt(input.tauShell ?? 0, 0, 3));
  for (let bit = 0; bit < 8; bit++) x[32 + bit] = odu & (1 << (7 - bit)) ? ETHER_Q16_ONE : 0;
  for (let bit = 0; bit < 4; bit++) x[40 + bit] = meji & (1 << (3 - bit)) ? ETHER_Q16_ONE : 0;
  x[44] = tau & 2 ? ETHER_Q16_ONE : 0;
  x[45] = tau & 1 ? ETHER_Q16_ONE : 0;
  x[46] = q16Unit(input.resonanceIndex);
  x[47] = q16Unit(input.breathCoherence);
  x[48] = q16Unit(input.tauPermanence);
  return x;
}

/** Assert the input width and integer-ness once, at the boundary, instead of on every multiply. */
function checkedState(
  state: Int32Array | readonly number[],
  expected: number = ETHER_INPUT_DIM,
): Int32Array | readonly number[] {
  if (state.length !== expected)
    throw new RangeError(`ether: expected ${expected} inputs, got ${state.length}.`);
  for (let i = 0; i < state.length; i++) {
    const v = state[i];
    if (v === undefined || !Number.isInteger(v))
      throw new RangeError(`ether: input ${i} is not an integer (${String(v)}); this tier is Q16.16 only.`);
  }
  return state;
}

/**
 * Layer 1, scalar: `h = clamp((W1·x >> 8) + b1, 0, 32767)`.
 *
 * The accumulation is a running `|0` sum. The bound above proves it cannot overflow; the `|0` makes
 * the two's-complement semantics explicit for a reader and for a SIMD lowering that keeps i32 lanes.
 */
export function encodeEtherHidden(state: Int32Array | readonly number[], checkpoint: EtherCheckpoint): Int32Array {
  const x = checkedState(state, checkpoint.inputDim);
  const h = new Int32Array(checkpoint.hiddenDim);
  for (let row = 0; row < checkpoint.hiddenDim; row++) {
    let sum = 0;
    const base = row * checkpoint.inputDim;
    for (let i = 0; i < checkpoint.inputDim; i++) {
      sum = (sum + Math.imul(checkpoint.w1[base + i] ?? 0, x[i] ?? 0)) | 0;
    }
    const withBias = ((sum >> LAYER1_SHIFT) + (checkpoint.b1[row] ?? 0)) | 0;
    h[row] = clampInt(withBias, 0, ETHER_HIDDEN_MAX);
  }
  return h;
}

/**
 * Layer 1, lane-grouped: the same integers, accumulated in eight independent lanes and folded at the
 * end. This is the shape a NEON `vpaddq_s32` / AVX2 `_mm256_madd_epi16` lowering produces; because
 * every partial is far below 2^31, the fold is exact and equals {@link encodeEtherHidden}.
 */
export function encodeEtherHiddenSimd(state: Int32Array | readonly number[], checkpoint: EtherCheckpoint): Int32Array {
  const x = checkedState(state, checkpoint.inputDim);
  const h = new Int32Array(checkpoint.hiddenDim);
  const lanes = new Int32Array(8);
  for (let row = 0; row < checkpoint.hiddenDim; row++) {
    lanes.fill(0);
    const base = row * checkpoint.inputDim;
    for (let i = 0; i < checkpoint.inputDim; i++) {
      const lane = i & 7;
      lanes[lane] = ((lanes[lane] ?? 0) + Math.imul(checkpoint.w1[base + i] ?? 0, x[i] ?? 0)) | 0;
    }
    let sum = 0;
    for (let lane = 0; lane < 8; lane++) sum = (sum + (lanes[lane] ?? 0)) | 0;
    const withBias = ((sum >> LAYER1_SHIFT) + (checkpoint.b1[row] ?? 0)) | 0;
    h[row] = clampInt(withBias, 0, ETHER_HIDDEN_MAX);
  }
  return h;
}

/** Layer 2 for one action: `(h·E[a] + b[a]) >> 16`. */
export function encodeEtherLogit(hidden: Int32Array | readonly number[], checkpoint: EtherCheckpoint, action: number): number {
  const base = action * checkpoint.hiddenDim;
  let sum = 0;
  for (let j = 0; j < checkpoint.hiddenDim; j++) {
    sum = (sum + Math.imul(hidden[j] ?? 0, checkpoint.actionEmbeddings[base + j] ?? 0)) | 0;
  }
  return (((sum + (checkpoint.actionBias[action] ?? 0)) | 0) >> LAYER2_SHIFT) | 0;
}

/** Build the action lookup once per loaded checkpoint, never per tick. */
export function makeEtherModel(checkpoint: EtherCheckpoint): EtherModel {
  const actionIndex = new Map<string, number>();
  for (let i = 0; i < checkpoint.actions.length; i++) {
    const id = checkpoint.actions[i]!;
    if (actionIndex.has(id)) throw new Error(`ether: checkpoint repeats the action id "${id}".`);
    actionIndex.set(id, i);
  }
  return { checkpoint, actionIndex };
}


/**
 * FNV-1a-64 over a UTF-8 string or bytes.
 *
 * A named hash rather than `Math.random`: a replay must draw the same tie-break on every machine,
 * and a seed that produced a different action after a save/load would desync a world for a reason
 * no log could explain.
 */
export function fnv1a64(input: string | Uint8Array): bigint {
  const bytes = typeof input === 'string' ? new TextEncoder().encode(input) : input;
  let hash = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (const byte of bytes) {
    hash = (hash ^ BigInt(byte)) & mask;
    hash = (hash * prime) & mask;
  }
  return hash;
}

/** The seed as canonical bytes. A `number` must be a safe integer, so it cannot silently truncate. */
function seedBytes(seed: string | number | bigint): Uint8Array {
  if (typeof seed === 'string') return new TextEncoder().encode(seed);
  if (typeof seed === 'bigint') return new TextEncoder().encode(seed.toString(10));
  if (!Number.isSafeInteger(seed)) throw new RangeError(`ether: seed ${seed} is not a safe integer.`);
  return new TextEncoder().encode(String(seed));
}

/**
 * Select among the highest logits. A unique maximum wins. A tie is a draw among the tied indices,
 * not the first one: apportionment hands the leftover unit to the earliest candidate, so reading a
 * winner out of `probs` would invent a preference the encoder never expressed.
 */
function chooseIndex(
  logits: readonly number[],
  seed: string | number | bigint | undefined,
): { index: number; tied: boolean } {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if ((logits[i] ?? 0) > (logits[best] ?? 0)) best = i;
  const top = logits[best] ?? 0;
  const tied = logits.map((z, i) => (z === top ? i : -1)).filter((i) => i >= 0);
  if (tied.length <= 1) return { index: best, tied: false };
  if (seed === undefined) return { index: best, tied: true };
  const draw = Number(fnv1a64(seedBytes(seed)) % BigInt(tied.length));
  return { index: tied[draw] ?? best, tied: true };
}

/**
 * Score an admitted candidate set with the learned encoder.
 *
 * Order of operations is the contract: gate → membership → Layer 1 → Layer 2 → shifted softmax →
 * largest-remainder apportionment. A gated or unknown candidate is absent from `probs`, not present
 * with a low number.
 */
export function scoreEtherEncoded(req: EtherScoreRequest): EtherScoreResult {
  const { model } = req;
  const rejected: { id: string; reason: EtherEncoderRejection }[] = [];
  const admissible: { id: string; row: number }[] = [];
  for (const c of req.candidates) {
    if (!c.id) {
      rejected.push({ id: c.id, reason: 'empty' });
      continue;
    }
    if (req.gate && !req.gate(c.id)) {
      rejected.push({ id: c.id, reason: 'gate' });
      continue;
    }
    const row = model.actionIndex.get(c.id);
    if (row === undefined) {
      rejected.push({ id: c.id, reason: 'unknown_action' });
      continue;
    }
    admissible.push({ id: c.id, row });
  }

  if (!admissible.length) {
    const record: DecisionRecord = {
      p: 0,
      threshold: req.threshold ?? 0,
      margin: req.margin ?? 0,
      model: req.model_ ?? null,
    };
    return { choice: null, score: 0, probs: {}, scored: [], rejected, logits: {}, decision: decide(record) };
  }

  const hidden = encodeEtherHidden(req.state, model.checkpoint);
  const logits = admissible.map((c) => encodeEtherLogit(hidden, model.checkpoint, c.row));
  const probs = etherApportionQ16(etherSoftmaxWeights(logits));
  const { index: best, tied } = chooseIndex(logits, req.seed);
  const top = probs[best] ?? 0;
  const record: DecisionRecord = {
    p: top,
    threshold: req.threshold ?? 0,
    margin: req.margin ?? 0,
    model: req.model_ ?? null,
  };
  const decision = decide(record);
  // A tie without a seed is indifference. A seeded tie has been drawn, so it is a choice.
  const choice = (!tied || req.seed !== undefined) && decision.verdict === 'combine' ? admissible[best]!.id : null;
  const probsById: Record<string, number> = {};
  const logitsById: Record<string, number> = {};
  for (let i = 0; i < admissible.length; i++) {
    probsById[admissible[i]!.id] = probs[i] ?? 0;
    logitsById[admissible[i]!.id] = logits[i] ?? 0;
  }
  return {
    choice,
    score: choice ? top : 0,
    probs: probsById,
    scored: admissible.map((c) => c.id),
    rejected,
    logits: logitsById,
    decision,
  };
}
/** `PROB_ONE` is exported by `decision.ts`; `ether-encoder.ts` re-uses it but does not re-export it. */

