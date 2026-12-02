// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The seam for a BeyondSight embedder: an {@link EmbeddingPort} built from a model's hidden states
 * (ADR-024).
 *
 * ## What this is
 *
 * The platform rule is BeyondSight models only (ADR-020 §1). A BeyondSight model is a causal language model
 * with no embedding head, so the embedding the rule allows is a *pooled hidden state*: run the text through
 * the model, take the final-norm residual stream at every token, and reduce it to one vector. This file is
 * that reduction. It does not run a model: the states come from a {@link HiddenStateSource} the caller
 * supplies, so this package still depends on no model and no GPU. `@maiiam/voxel-runtime` provides one
 * (`qwenHiddenStateSource`, over `QwenForward.embedHiddenStates`).
 *
 * It works. Read from the final layer it is weak; read from a middle layer (`embedHiddenStates`' `layer`
 * option, about half way up) the right function is first about half the time on unseen text, and in the top
 * ten about nine times in ten (chance 1 in 48, a bag-of-tokens baseline 1 in 16). ADR-024 has the method, the
 * holdout and what is untried.
 *
 * ## The reduction
 *
 * - `mean` (default): the mean of the token rows, accumulated in `f64` so the sum does not depend on
 *   the order of float32 additions.
 * - `last`: the final token's row. For a causal model that is the one state that has attended to the
 *   whole text.
 *
 * Both are then L2-normalised, so cosine similarity is a dot product, and rounded once to `f32`. The
 * model id the port reports names the pooling (`BeyondSight-GaIaN.aamt#mean`), because vectors
 * pooled two ways are different spaces, and `search` refuses to compare across model ids.
 */

import { EmbeddingError, checkVector, type EmbeddingPort } from './embedding';

/** What a model gives for one text: its final-norm hidden state at every token. */
export interface HiddenStates {
  /** `tokens × dim` values, row-major, one row per token in order. */
  readonly rows: Float32Array;
  readonly tokens: number;
}

export interface HiddenStateSource {
  /** Names the model (and, if it matters, its quantisation): the pooled id is built from this. */
  readonly modelId: string;
  /** Residual-stream width. */
  readonly dim: number;
  /** The hidden states of `text`. Called once per text, never concurrently. */
  hiddenStates(text: string): HiddenStates | Promise<HiddenStates>;
}

export type Pooling = 'mean' | 'last';

export interface PooledEmbedderOptions {
  readonly pooling?: Pooling;
  /**
   * Token rows to leave out of a mean, from the front. A model that prepends a begin-of-text token
   * gives it a row that depends on nothing in the text; skip it with `1`. Default 0. Never skips
   * every row: a one-token text keeps its token. Ignored by `last`.
   */
  readonly skipTokens?: number;
}

/** Reduce one text's states to a unit vector. Exported for testing; `pooledEmbedder` is the API. */
export function poolStates(
  states: HiddenStates,
  dim: number,
  pooling: Pooling,
  skipTokens: number,
  what: string,
): Float32Array {
  const { rows, tokens } = states;
  if (!Number.isInteger(tokens) || tokens < 1) throw new EmbeddingError(`${what}: the model returned ${tokens} tokens.`);
  if (rows.length !== tokens * dim)
    throw new EmbeddingError(`${what}: ${rows.length} values for ${tokens} tokens of width ${dim}.`);
  const first = pooling === 'last' ? tokens - 1 : Math.min(skipTokens, tokens - 1);
  const acc = new Float64Array(dim);
  for (let t = first; t < tokens; t++) {
    const at = t * dim;
    for (let i = 0; i < dim; i++) acc[i]! += rows[at + i]!;
  }
  const n = tokens - first;
  let norm = 0;
  for (let i = 0; i < dim; i++) {
    const x = acc[i]! / n;
    if (!Number.isFinite(x)) throw new EmbeddingError(`${what}: the hidden state has a non-finite value at ${i}.`);
    acc[i] = x;
    norm += x * x;
  }
  if (!(norm > 0)) throw new EmbeddingError(`${what}: the pooled state is the zero vector; it has no direction.`);
  const scale = 1 / Math.sqrt(norm);
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) out[i] = acc[i]! * scale;
  checkVector(out, dim, what);
  return out;
}

/** An {@link EmbeddingPort} over a model's hidden states. Texts are embedded one at a time, in order. */
export function pooledEmbedder(source: HiddenStateSource, options: PooledEmbedderOptions = {}): EmbeddingPort {
  const pooling = options.pooling ?? 'mean';
  const skipTokens = options.skipTokens ?? 0;
  if (pooling !== 'mean' && pooling !== 'last') throw new EmbeddingError(`unknown pooling '${String(pooling)}'.`);
  if (!Number.isInteger(skipTokens) || skipTokens < 0)
    throw new EmbeddingError('skipTokens must be a non-negative integer.');
  if (!Number.isInteger(source.dim) || source.dim < 1)
    throw new EmbeddingError('a hidden-state source needs an integer width of at least 1.');
  if (source.modelId === '' || source.modelId.includes('#'))
    throw new EmbeddingError("a hidden-state source's model id must be non-empty and contain no '#'.");
  // `#` separates the model from how its states are reduced; `skip` is part of the space too.
  const modelId = `${source.modelId}#${pooling}${pooling === 'mean' && skipTokens > 0 ? `+skip${skipTokens}` : ''}`;
  return {
    modelId,
    dim: source.dim,
    async embed(texts) {
      const out: Float32Array[] = [];
      for (const [i, text] of texts.entries()) {
        const states = await source.hiddenStates(text);
        out.push(poolStates(states, source.dim, pooling, skipTokens, `text ${i}`));
      }
      return out;
    },
  };
}
