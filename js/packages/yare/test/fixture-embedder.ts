// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import type { EmbeddingPort } from '../src/index';

/**
 * TEST FIXTURE, NOT A MODEL. A deterministic hashed bag of tokens: each lowercase
 * alphanumeric token of the text is FNV-1a hashed to one of `dim` signed buckets, and
 * the sum is L2-normalised. It knows nothing about meaning. Two texts are similar
 * exactly when they share tokens. It exists so the fine stage's mechanics (storage,
 * binding, ranking) can be tested and measured without any model. The platform rule
 * is BeyondSight models only, and no BeyondSight embedder exists in this repository.
 */
export function fixtureEmbedder(
  dim = 128,
  modelId = `test-fixture:hashed-bag-of-tokens/${dim}`,
): EmbeddingPort {
  const one = (text: string): Float32Array => {
    const v = new Float32Array(dim);
    for (const tok of text.toLowerCase().split(/[^a-z0-9]+/)) {
      if (!tok) continue;
      let h = 0x811c9dc5;
      for (let i = 0; i < tok.length; i++) h = Math.imul(h ^ tok.charCodeAt(i), 0x01000193) >>> 0;
      v[h % dim]! += h & 0x80000000 ? -1 : 1;
    }
    let n = 0;
    for (const x of v) n += x * x;
    // An empty text still gets a direction, so it can be compared.
    if (n === 0) v[0] = 1;
    const norm = Math.sqrt(Math.max(n, 1));
    for (let i = 0; i < dim; i++) v[i]! /= norm;
    return v;
  };
  return { modelId, dim, embed: (texts) => texts.map(one) };
}
