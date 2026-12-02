// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  CONTEXT,
  RECORD_KIND_YARE_BYTECODE,
  RECORD_KIND_YARE_EMBEDDING,
  identify,
  idHex,
  openContainer,
  packContainer,
  u32le,
  verifyContainer,
  type LayerInput,
  type ManifoldRecordInput,
} from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import {
  EmbeddingError,
  codeLayer,
  compile,
  cosine,
  decodeEmbedding,
  embedModule,
  encodeEmbedding,
  encodeFn,
  functionText,
  loadFunction,
  near,
  packModule,
  search,
  signatureLine,
  type CompiledModule,
  type ModuleEmbeddings,
} from '../src/index';
import { fixtureEmbedder } from './fixture-embedder';

/** The fine stage of code search: stored embeddings, bound to their functions, ranking coarse candidates. */

const r = compile(`module thoughts
lens technical = (thought, energy, resonance, action)
lens wisdom    = (thought, emotion, reason, action)
@tera(technical: 0.62, 0.40, 0.81, 0.30)
fn drift(a: tera<technical>, b: tera<technical>) -> tera<technical> { return geodesic(a, b, 0.15) }
@tera(technical: 0.60, 0.42, 0.80, 0.31)
fn ease(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.10, 0.90, 0.20, 0.85)
fn strain(a: tera<technical>) -> f32 { return entropy(a) }
@tera(technical: 0.95, 0.05, 0.10, 0.90)
fn settle(a: tera<technical>) -> f32 { return coherence(a) }
@tera(wisdom: 0.62, 0.40, 0.81, 0.30)
fn reflect(a: tera<wisdom>) -> tera<wisdom> { return mirror(a) }
fn untagged(a: tera<technical>) -> f32 { return ri(a) }`);
if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('\n'));
const mod = r.module;

const docs = {
  drift: 'move one thought a little way along the geodesic toward another',
  ease: 'how calm a thought is',
  strain: 'how scattered and strained a thought is',
  settle: 'a calm coherent thought',
  reflect: 'a calm coherent thought, in the wisdom lens',
};
const port = fixtureEmbedder();
const embeddings = await embedModule(mod, port, docs);
const bytes = packModule(mod, nodeSha384, [], { embeddings });
const code = openContainer(bytes);
const at = [0.62, 0.4, 0.81, 0.3] as const;
const calm = { v: at, lens: 'technical' as const, text: 'calm coherent thought' };
const opts = { sha384: nodeSha384, port };

const fnId = (m: CompiledModule, name: string): Uint8Array =>
  identify(nodeSha384, CONTEXT.code, [
    u32le(RECORD_KIND_YARE_BYTECODE),
    encodeFn(
      m,
      m.functions.find((f) => f.name === name)!,
    ),
  ]);
const vec = async (text: string): Promise<Float32Array> => (await port.embed([text]))[0]!;
const codeRecords = (layer: LayerInput): readonly ManifoldRecordInput[] =>
  (layer as { readonly records: readonly ManifoldRecordInput[] }).records;
/** A code layer without embeddings, plus the given extra records. */
const withRecords = (extra: ManifoldRecordInput[]): ReturnType<typeof openContainer> => {
  const base = codeRecords(codeLayer(mod, nodeSha384));
  return openContainer(
    packContainer({ layers: [{ kind: 'code', records: [...base, ...extra] }] }, nodeSha384),
  );
};
const yaem = (
  target: Uint8Array,
  text: string,
  vector: Float32Array,
  modelId = port.modelId,
): ManifoldRecordInput => ({
  kind: RECORD_KIND_YARE_EMBEDDING,
  payload: encodeEmbedding({ target, modelId, text, vector }),
});

describe('search: ranking', () => {
  it('re-ranks the coarse candidates by embedding: ease beats the nearer drift on a calm query', async () => {
    const res = await search(code, calm, { ...opts, zoom: 'shell', widen: false });
    expect(res.stage).toBe('fine');
    expect(near(code, calm, 'shell').map((h) => h.name)).toEqual(['drift', 'ease']);
    expect(res.hits.map((h) => h.name)).toEqual(['ease', 'drift']);
    const q = await vec(calm.text);
    for (const h of res.hits) {
      const text = functionText(
        'thoughts',
        mod.functions.find((f) => f.name === h.name)!,
        docs[h.name as 'ease'],
      );
      expect(h.similarity).toBeCloseTo(cosine(q, await vec(text)), 6);
    }
    expect(res.hits[0]!.similarity!).toBeGreaterThan(res.hits[1]!.similarity!);
    expect(res.hits[1]!.distance).toBeGreaterThanOrEqual(0);
  });

  it('is gated by the coarse stage: a better match outside the radius is not returned', async () => {
    const res = await search(code, calm, { ...opts, zoom: 'shell', widen: false });
    expect(res.hits.map((h) => h.name)).not.toContain('settle');
    expect(res.radius).toBe(0.3);
    expect(res.candidates).toBe(2);
  });

  it('widens up the zoom ladder until it holds k candidates, and reports the radius it used', async () => {
    const res = await search(code, calm, { ...opts, zoom: 'exact', k: 2 });
    expect(res.candidates).toBeGreaterThanOrEqual(2);
    expect(['local', 'shell']).toContain(res.zoom);
    const wide = await search(code, calm, { ...opts, k: 10 });
    expect(wide.zoom).toBe('wide');
    // Once settle is a candidate, its closer description outranks ease.
    expect(wide.hits.map((h) => h.name)).toEqual(['settle', 'ease', 'strain', 'drift']);
  });

  it('takes a precomputed query vector, and k bounds the result', async () => {
    const res = await search(
      code,
      { v: at, lens: 'technical', embedding: { modelId: port.modelId, vector: await vec(calm.text) } },
      { sha384: nodeSha384, k: 1 },
    );
    expect(res.hits.map((h) => h.name)).toEqual(['ease']); // shell already holds k = 1, so no widening
    await expect(search(code, calm, { ...opts, k: 0 })).rejects.toThrow(RangeError);
  });
});

describe('search: invariants', () => {
  it('respects lenses: a perfect description in the wisdom lens is never a technical hit', async () => {
    const res = await search(code, { ...calm, text: docs.reflect }, { ...opts, zoom: 'wide' });
    expect(res.hits.map((h) => h.name)).not.toContain('reflect');
    const w = await search(code, { ...calm, lens: 'wisdom' }, opts);
    expect(w.hits.map((h) => h.name)).toEqual(['reflect']);
  });

  it('never returns an untagged function, even one with an embedding', async () => {
    const res = await search(code, { ...calm, text: 'ri untagged' }, { ...opts, zoom: 'wide' });
    expect(res.hits.map((h) => h.name)).not.toContain('untagged');
  });

  it('passes the WP-34 tier through: a reconstructed coordinate is never reported as declared', async () => {
    const driftPayload = encodeFn(
      mod,
      mod.functions.find((f) => f.name === 'drift')!,
    );
    const records = codeRecords(codeLayer(mod, nodeSha384, embeddings)).map((rec) =>
      idHex(rec.payload) === idHex(driftPayload) ? { ...rec, tier: 'reconstructed' as const } : rec,
    );
    const c = openContainer(packContainer({ layers: [{ kind: 'code', records }] }, nodeSha384));
    const res = await search(c, calm, opts);
    expect(res.hits.find((h) => h.name === 'drift')!.tier).toBe('reconstructed');
    expect(res.hits.filter((h) => h.name !== 'drift').every((h) => h.tier === 'declared')).toBe(true);
  });

  it('never compares vectors across models: another model id falls back to the coarse stage', async () => {
    const other = fixtureEmbedder(128, 'test-fixture:another-model');
    const res = await search(code, calm, { sha384: nodeSha384, port: other });
    expect(res.stage).toBe('coarse');
    expect(res.why).toMatch(/no candidate has an embedding under test-fixture:another-model/);
    expect(res.hits.every((h) => h.similarity === null)).toBe(true);
  });

  it('refuses an embedding of the right model id but the wrong dim', async () => {
    const res = search(code, calm, { sha384: nodeSha384, port: fixtureEmbedder(64, port.modelId) });
    await expect(res).rejects.toThrow(/has dim 128; the query has 64/);
  });
});

describe('search: refusing forged embedding records', () => {
  it('refuses a record that names one function but describes another', async () => {
    const forged = functionText(
      'thoughts',
      mod.functions.find((f) => f.name === 'strain')!,
      docs.ease,
    );
    const c = withRecords([yaem(fnId(mod, 'ease'), forged, await vec(forged))]);
    await expect(search(c, calm, opts)).rejects.toThrow(
      /claims "fn thoughts.ease.*" but describes something else/,
    );
  });

  it('refuses a record that points at no function in the layer', async () => {
    const text = functionText('thoughts', mod.functions[1]!, docs.ease);
    const c = withRecords([yaem(new Uint8Array(48).fill(7), text, await vec(text))]);
    await expect(search(c, calm, opts)).rejects.toThrow(/names a function that is not in this layer/);
  });

  it('refuses when the bytecode under the id has changed (an opened container does not recheck ids)', async () => {
    const copy = bytes.slice();
    const ease = [...openContainer(copy).layer('code')!.records()].find(
      (rec) => rec.kind === RECORD_KIND_YARE_BYTECODE && rec.id.every((b, i) => b === fnId(mod, 'ease')[i]),
    )!;
    copy[ease.payload.byteOffset + ease.payload.byteLength - 1]! ^= 0x01;
    const tampered = openContainer(copy);
    expect(verifyContainer(copy, nodeSha384).ok).toBe(false);
    await expect(search(tampered, calm, { ...opts, widen: false })).rejects.toThrow(
      /no longer hashes to that id/,
    );
  });

  it('refuses two records under one model claiming the same function', async () => {
    const a = functionText('thoughts', mod.functions[1]!, docs.ease);
    const b = functionText('thoughts', mod.functions[1]!, 'something else entirely');
    const c = withRecords([
      yaem(fnId(mod, 'ease'), a, await vec(a)),
      yaem(fnId(mod, 'ease'), b, await vec(b)),
    ]);
    await expect(search(c, calm, opts)).rejects.toThrow(/claim the same function/);
  });

  it("refuses a forged vector under verify: 'reembed' (the binding alone cannot see it)", async () => {
    const text = functionText('thoughts', mod.functions[1]!, docs.ease);
    const c = withRecords([yaem(fnId(mod, 'ease'), text, await vec('totally unrelated words'))]);
    await expect(search(c, calm, { ...opts, widen: false })).resolves.toMatchObject({ stage: 'fine' });
    await expect(search(c, calm, { ...opts, widen: false, verify: 'reembed' })).rejects.toThrow(
      /does not match what .* gives for its own text/,
    );
    await expect(search(code, calm, { ...opts, verify: 'reembed' })).resolves.toMatchObject({
      stage: 'fine',
    });
  });

  it('refuses malformed records: a NaN, a short vector, a bad magic, non-zero padding', async () => {
    const text = functionText('thoughts', mod.functions[1]!, docs.ease);
    const good = encodeEmbedding({
      target: fnId(mod, 'ease'),
      modelId: port.modelId,
      text,
      vector: await vec(text),
    });
    expect(decodeEmbedding(good).text).toBe(text);
    const nan = good.slice();
    new DataView(nan.buffer).setFloat32(nan.byteLength - 4, NaN, true);
    expect(() => decodeEmbedding(nan)).toThrow(/non-finite/);
    expect(() => decodeEmbedding(good.subarray(0, good.byteLength - 4))).toThrow(/length does not match/);
    const magic = good.slice();
    magic[0] = 0;
    expect(() => decodeEmbedding(magic)).toThrow(/not a YAEM record/);
    const zero = encodeEmbedding({
      target: fnId(mod, 'ease'),
      modelId: port.modelId,
      text: 'x',
      vector: Float32Array.of(1),
    });
    zero[72 + port.modelId.length + 1] = 9; // inside the padding before the vector
    expect(() => decodeEmbedding(zero)).toThrow(/padding is not zero/);
    expect(() =>
      encodeEmbedding({
        target: fnId(mod, 'ease'),
        modelId: port.modelId,
        text,
        vector: new Float32Array(4),
      }),
    ).toThrow(/zero vector/);
  });

  it('refuses at pack time an embedding whose text does not lead with the function signature', async () => {
    const wrong: ModuleEmbeddings = {
      ...embeddings,
      byName: new Map([['ease', { text: 'how calm a thought is', vector: await vec('calm') }]]),
    };
    expect(() => packModule(mod, nodeSha384, [], { embeddings: wrong })).toThrow(EmbeddingError);
    const stray: ModuleEmbeddings = {
      ...embeddings,
      byName: new Map([['nope', embeddings.byName.get('ease')!]]),
    };
    expect(() => packModule(mod, nodeSha384, [], { embeddings: stray })).toThrow(/names nope/);
    expect(() => codeLayer(mod, undefined, embeddings)).toThrow(/needs the hash port/);
  });
});

describe('search: through a packed container, and without embeddings', () => {
  it('round-trips every embedding, bound to its own record id, in a container that verifies', () => {
    expect(verifyContainer(bytes, nodeSha384).ok).toBe(true);
    const layer = code.layer('code')!;
    const stored = [...layer.records()].filter((rec) => rec.kind === RECORD_KIND_YARE_EMBEDDING);
    // An embedding has no place in thought-space of its own: no point, no lens, no tier.
    for (const rec of stored)
      expect(rec.locator).toEqual({ class: 'manifold', tera: null, lens: 'none', tier: 'none' });
    const recs = stored.map((rec) => decodeEmbedding(rec.payload));
    expect(recs).toHaveLength(mod.functions.length);
    for (const fn of mod.functions) {
      const e = recs.find((x) => idHex(x.target) === idHex(fnId(mod, fn.name)))!;
      const want = embeddings.byName.get(fn.name)!;
      expect(e.modelId).toBe(port.modelId);
      expect(e.text).toBe(want.text);
      expect(e.text.split('\n')[0]).toBe(signatureLine({ ...fn, module: 'thoughts' }));
      expect([...e.vector]).toEqual([...want.vector]);
      expect(layer.get(e.target)!.kind).toBe(RECORD_KIND_YARE_BYTECODE);
    }
    expect(packModule(mod, nodeSha384, [], { embeddings })).toEqual(bytes); // deterministic
  });

  it('leaves the rest of the code layer as it was: near, the name index and loading are unchanged', () => {
    const plain = openContainer(packModule(mod, nodeSha384));
    for (const z of ['shell', 'wide'] as const)
      expect(near(code, calm, z).map((h) => [h.name, h.distance])).toEqual(
        near(plain, calm, z).map((h) => [h.name, h.distance]),
      );
    expect(loadFunction(code, 'ease').name).toBe('ease');
    expect(loadFunction(code, 'drift').id).toEqual(fnId(mod, 'drift'));
  });

  it('is the coarse stage, and says so, when the container has no embeddings', async () => {
    const plain = openContainer(packModule(mod, nodeSha384));
    const res = await search(plain, calm, opts);
    expect(res.stage).toBe('coarse');
    expect(res.hits.map((h) => h.name)).toEqual(near(plain, calm, res.zoom).map((h) => h.name));
    expect(res.hits.every((h) => h.similarity === null)).toBe(true);
    expect(res.unembedded).toBe(res.candidates);
  });

  it('is the coarse stage when the query has no text or vector', async () => {
    const res = await search(code, { v: at, lens: 'technical' }, { sha384: nodeSha384 });
    expect(res).toMatchObject({ stage: 'coarse', why: 'no query embedding' });
    expect(res.hits.map((h) => h.name)).toEqual(['drift', 'ease', 'strain', 'settle']);
    await expect(search(code, calm, { sha384: nodeSha384 })).rejects.toThrow(/needs an embedding port/);
  });

  it('ranks embedded candidates first and keeps unembedded ones, labelled, after them', async () => {
    const some: ModuleEmbeddings = {
      ...embeddings,
      byName: new Map([...embeddings.byName].filter(([n]) => n === 'strain' || n === 'drift')),
    };
    const c = openContainer(packModule(mod, nodeSha384, [], { embeddings: some }));
    const res = await search(c, calm, opts);
    expect(res.stage).toBe('fine');
    expect(res.hits.map((h) => h.similarity === null)).toEqual([false, false, true, true]);
    expect(new Set(res.hits.slice(0, 2).map((h) => h.name))).toEqual(new Set(['drift', 'strain']));
    expect(res.hits[0]!.similarity!).toBeGreaterThanOrEqual(res.hits[1]!.similarity!);
    expect(res.hits.slice(2).map((h) => h.name)).toEqual(['ease', 'settle']); // by distance
    expect(res.unembedded).toBe(2);
  });
});
