// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { nodeSha384 } from '@aamt/container/node';
import { openContainer } from '@aamt/container';
import {
  EmbeddingError,
  compile,
  embedModule,
  packModule,
  pooledEmbedder,
  poolStates,
  search,
  type HiddenStateSource,
  type HiddenStates,
} from '../src/index';
import { lcg } from './helpers';

/** The pooled-hidden-state embedder seam (ADR-024). Nothing here runs a model: the source is a stand-in. */

const rows = (...xs: number[][]): HiddenStates => ({
  rows: Float32Array.from(xs.flat()),
  tokens: xs.length,
});
const source = (dim: number, f: (text: string) => HiddenStates | Promise<HiddenStates>, modelId = 'stand-in.aamt'): HiddenStateSource => ({
  modelId,
  dim,
  hiddenStates: f,
});
const norm = (v: Float32Array): number => Math.sqrt(v.reduce((s, x) => s + x * x, 0));

describe('poolStates: the reduction, by hand', () => {
  it('mean: two identical rows (3,4) pool to the unit vector (0.6, 0.8)', () => {
    const v = poolStates(rows([3, 4], [3, 4]), 2, 'mean', 0, 't');
    expect(Array.from(v)).toEqual([Math.fround(0.6), Math.fround(0.8)]);
  });

  it('mean of (1,0) and (0,1) is the diagonal; mean of (2,0) and (0,0) is the x axis', () => {
    expect(Array.from(poolStates(rows([1, 0], [0, 1]), 2, 'mean', 0, 't'))).toEqual(
      Array.from(Float32Array.of(Math.SQRT1_2, Math.SQRT1_2)),
    );
    expect(Array.from(poolStates(rows([2, 0], [0, 0]), 2, 'mean', 0, 't'))).toEqual([1, 0]);
  });

  it('last takes only the final row; skipTokens drops leading rows from a mean and nothing else', () => {
    const t = rows([100, -100], [3, 4], [3, 4]);
    expect(Array.from(poolStates(t, 2, 'last', 0, 't'))).toEqual([Math.fround(0.6), Math.fround(0.8)]);
    expect(Array.from(poolStates(t, 2, 'mean', 1, 't'))).toEqual([Math.fround(0.6), Math.fround(0.8)]);
    expect(Array.from(poolStates(t, 2, 'last', 1, 't'))).toEqual([Math.fround(0.6), Math.fround(0.8)]);
    expect(poolStates(t, 2, 'mean', 0, 't')[0]).not.toBe(Math.fround(0.6)); // the first row does count unless skipped
  });

  it('skipTokens never skips every row', () => {
    const v = poolStates(rows([0, 5]), 2, 'mean', 4, 't');
    expect(Array.from(v)).toEqual([0, 1]);
  });

  it('is a unit vector, and independent of the order of the tokens, bit for bit (f64 accumulation)', () => {
    const rnd = lcg(5);
    const dim = 64;
    for (let trial = 0; trial < 50; trial++) {
      const n = 3 + Math.floor(rnd() * 40);
      const toks = Array.from({ length: n }, () =>
        Array.from({ length: dim }, () => (rnd() - 0.5) * 10 ** Math.floor(rnd() * 6 - 2)),
      );
      const a = poolStates(rows(...toks), dim, 'mean', 0, 't');
      const shuffled = [...toks].sort(() => rnd() - 0.5);
      const b = poolStates(rows(...shuffled), dim, 'mean', 0, 't');
      expect(Array.from(a)).toEqual(Array.from(b));
      expect(Math.abs(norm(a) - 1)).toBeLessThan(1e-6);
    }
  });

  it('refuses what has no direction or no meaning', () => {
    expect(() => poolStates(rows([0, 0], [0, 0]), 2, 'mean', 0, 't')).toThrow(/zero vector/);
    expect(() => poolStates(rows([1, NaN]), 2, 'mean', 0, 't')).toThrow(/non-finite/);
    expect(() => poolStates(rows([1, Infinity]), 2, 'last', 0, 't')).toThrow(/non-finite/);
    expect(() => poolStates({ rows: new Float32Array(5), tokens: 2 }, 2, 'mean', 0, 't')).toThrow(/5 values for 2 tokens/);
    expect(() => poolStates({ rows: new Float32Array(0), tokens: 0 }, 2, 'mean', 0, 't')).toThrow(/0 tokens/);
    expect(() => poolStates({ rows: new Float32Array(2), tokens: 1.5 }, 2, 'mean', 0, 't')).toThrow(EmbeddingError);
  });
});

describe('pooledEmbedder: the port', () => {
  const calls: string[] = [];
  let inFlight = 0;
  let maxInFlight = 0;
  const src = source(4, async (text) => {
    calls.push(text);
    inFlight++;
    maxInFlight = Math.max(maxInFlight, inFlight);
    await Promise.resolve();
    inFlight--;
    return rows([text.length, 1, 0, 0], [1, text.length, 0, 0]);
  });

  it('reports the model and how it was pooled — vectors pooled two ways are different spaces', () => {
    expect(pooledEmbedder(src).modelId).toBe('stand-in.aamt#mean');
    expect(pooledEmbedder(src, { pooling: 'last' }).modelId).toBe('stand-in.aamt#last');
    expect(pooledEmbedder(src, { skipTokens: 1 }).modelId).toBe('stand-in.aamt#mean+skip1');
    expect(pooledEmbedder(src, { pooling: 'last', skipTokens: 1 }).modelId).toBe('stand-in.aamt#last');
    expect(pooledEmbedder(src).dim).toBe(4);
  });

  it('embeds one text at a time, in order, and each result depends only on its own text', async () => {
    const port = pooledEmbedder(src);
    const together = await port.embed(['a', 'bb', 'ccc']);
    expect(calls.slice(-3)).toEqual(['a', 'bb', 'ccc']);
    expect(maxInFlight).toBe(1);
    const alone = await port.embed(['bb']);
    expect(Array.from(together[1]!)).toEqual(Array.from(alone[0]!));
    expect(together.every((v) => v.length === 4 && Math.abs(norm(v) - 1) < 1e-6)).toBe(true);
  });

  it('refuses a source or options that cannot make a vector space', () => {
    expect(() => pooledEmbedder(source(0, () => rows([1])))).toThrow(/width/);
    expect(() => pooledEmbedder(source(2, () => rows([1, 1]), ''))).toThrow(/model id/);
    expect(() => pooledEmbedder(source(2, () => rows([1, 1]), 'a#b'))).toThrow(/model id/);
    expect(() => pooledEmbedder(src, { pooling: 'max' as never })).toThrow(/unknown pooling/);
    expect(() => pooledEmbedder(src, { skipTokens: -1 })).toThrow(/skipTokens/);
    expect(() => pooledEmbedder(src, { skipTokens: 0.5 })).toThrow(/skipTokens/);
  });

  it('a source that returns the wrong shape is an error naming the text, not a wrong vector', async () => {
    const port = pooledEmbedder(source(3, () => rows([1, 2])));
    await expect(port.embed(['x'])).rejects.toThrow(/text 0: 2 values for 1 tokens of width 3/);
  });
});

describe('it plugs into the fine stage like any other port', () => {
  // A stand-in "model": each token has a fixed pseudo-random state; a text's states are its tokens' states.
  const DIM = 48;
  const tokenState = (tok: string): number[] => {
    let h = 0x811c9dc5;
    for (let i = 0; i < tok.length; i++) h = Math.imul(h ^ tok.charCodeAt(i), 0x01000193) >>> 0;
    const rnd = lcg(h);
    return Array.from({ length: DIM }, () => rnd() - 0.5);
  };
  const stand = source(DIM, (text) => {
    const toks = text.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
    return rows(...(toks.length ? toks : ['']).map(tokenState));
  });
  const port = pooledEmbedder(stand);

  const r = compile(`module thoughts
lens technical = (thought, energy, resonance, action)
@tera(technical: 0.62, 0.40, 0.81, 0.30)
fn ease(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.60, 0.42, 0.80, 0.31)
fn strain(a: tera<technical>) -> f32 { return entropy(a) }`);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('\n'));

  it('embedModule stores vectors under the pooled model id, and search ranks by them', async () => {
    const docs = { ease: 'how calm and settled a thought is', strain: 'how scattered strained and tense a thought is' };
    const embeddings = await embedModule(r.module, port, docs);
    expect(embeddings.modelId).toBe('stand-in.aamt#mean');
    const code = openContainer(packModule(r.module, nodeSha384, [], { embeddings }));
    const hits = await search(
      code,
      { v: [0.61, 0.41, 0.8, 0.3], lens: 'technical', text: 'calm settled' },
      { sha384: nodeSha384, port, k: 2 },
    );
    expect(hits.hits.map((h) => h.name)).toEqual(['ease', 'strain']);
  });
});
