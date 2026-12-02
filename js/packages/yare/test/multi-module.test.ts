// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { openContainer, verifyContainer } from '@aamt/container';
import { nodeSha384 } from '@aamt/container/node';
import { YarbError, codeLayer, codeLayerOf, compile, embedModule, loadFunction, near, packModule, packModules, search } from '../src/index';
import { fixtureEmbedder } from './fixture-embedder';

/** One code layer for several modules (ADR-028): a library of modules lives in a single container. */

const mk = (src: string) => {
  const r = compile(src);
  if (!r.ok) throw new Error(r.diagnostics.map((d) => d.message).join('\n'));
  return r.module;
};
const calm = mk(`module calm
lens technical = (thought, energy, resonance, action)
@tera(technical: 0.62, 0.40, 0.81, 0.30)
fn ease(a: tera<technical>) -> f32 { return coherence(a) }
@tera(technical: 0.60, 0.42, 0.80, 0.31)
fn settle(a: tera<technical>) -> f32 { return coherence(a) }`);
const strain = mk(`module strain
lens technical = (thought, energy, resonance, action)
@tera(technical: 0.10, 0.90, 0.20, 0.85)
fn ease(a: tera<technical>) -> f32 { return entropy(a) }
@tera(technical: 0.12, 0.88, 0.22, 0.80)
fn fray(a: tera<technical>) -> f32 { return entropy(a) }`);
const docs = {
  calm: { ease: 'how calm and settled a thought is', settle: 'a calm coherent thought' },
  strain: { ease: 'relief from a scattered strained thought', fray: 'how scattered and strained a thought is' },
};

describe('one module: nothing changed', () => {
  it('packModules([m]) is byte-for-byte packModule(m), with and without embeddings and a tree', async () => {
    const embeddings = await embedModule(calm, fixtureEmbedder(), docs.calm);
    expect(packModules([{ mod: calm }], nodeSha384)).toEqual(packModule(calm, nodeSha384));
    expect(packModules([{ mod: calm, embeddings }], nodeSha384)).toEqual(packModule(calm, nodeSha384, [], { embeddings }));
    expect(packModules([{ mod: calm }], nodeSha384, [], { treeIndex: true })).toEqual(packModule(calm, nodeSha384, [], { treeIndex: true }));
    expect(codeLayerOf([{ mod: calm }])).toEqual(codeLayer(calm));
  });
});

describe('two modules in one code layer', () => {
  const port = fixtureEmbedder();
  const bytesP = (async () =>
    packModules(
      [
        { mod: calm, embeddings: await embedModule(calm, port, docs.calm) },
        { mod: strain, embeddings: await embedModule(strain, port, docs.strain) },
      ],
      nodeSha384,
    ))();

  it('is a sound container holding all four functions and both embeddings sets', async () => {
    const bytes = await bytesP;
    expect(verifyContainer(bytes, nodeSha384)).toEqual({ ok: true, problems: [] });
    const c = openContainer(bytes);
    expect(c.layer('code')!.odu!.entryCount).toBe(4);
  });

  it('loadFunction finds a function by module, and refuses an ambiguous bare name', async () => {
    const c = openContainer(await bytesP);
    expect(loadFunction(c, 'ease', 'calm').module).toBe('calm');
    expect(loadFunction(c, 'ease', 'strain').module).toBe('strain');
    expect(loadFunction(c, 'fray').name).toBe('fray'); // unambiguous without a module
    expect(() => loadFunction(c, 'ease')).toThrow(/more than one module/);
    expect(loadFunction(c, 'ease', 'calm').id).not.toEqual(loadFunction(c, 'ease', 'strain').id);
  });

  it('near sees both modules, each hit naming its own', async () => {
    const c = openContainer(await bytesP);
    const all = near(c, { v: [0.5, 0.5, 0.5, 0.5], lens: 'technical' }, 'wide').map((h) => `${h.module}.${h.name}`).sort();
    expect(all).toEqual(['calm.ease', 'calm.settle', 'strain.ease', 'strain.fray']);
    const calmSide = near(c, { v: [0.61, 0.41, 0.8, 0.3], lens: 'technical' }, 'shell').map((h) => `${h.module}.${h.name}`);
    expect(calmSide).toEqual(expect.arrayContaining(['calm.ease', 'calm.settle']));
    expect(calmSide).not.toContain('strain.fray');
  });

  it('search ranks across modules by their own descriptions; the two ease functions are told apart', async () => {
    const c = openContainer(await bytesP);
    const q = { v: [0.5, 0.5, 0.5, 0.5] as [number, number, number, number], lens: 'technical' as const };
    const calmQ = await search(c, { ...q, text: 'calm settled thought' }, { sha384: nodeSha384, port, k: 4, zoom: 'wide' });
    expect(`${calmQ.hits[0]!.module}.${calmQ.hits[0]!.name}`).toMatch(/^calm\./);
    const strainQ = await search(c, { ...q, text: 'scattered strained thought' }, { sha384: nodeSha384, port, k: 4, zoom: 'wide' });
    expect(`${strainQ.hits[0]!.module}.${strainQ.hits[0]!.name}`).toMatch(/^strain\./);
    expect(calmQ.unembedded).toBe(0);
    // Both `ease` functions are present and distinguishable in one result.
    const eases = calmQ.hits.filter((h) => h.name === 'ease').map((h) => h.module).sort();
    expect(eases).toEqual(['calm', 'strain']);
  });

  it('a module without embeddings is unembedded, not wrong', async () => {
    const bytes = packModules([{ mod: calm, embeddings: await embedModule(calm, port, docs.calm) }, { mod: strain }], nodeSha384);
    const c = openContainer(bytes);
    const r = await search(c, { v: [0.5, 0.5, 0.5, 0.5], lens: 'technical', text: 'calm settled thought' }, { sha384: nodeSha384, port, k: 4, zoom: 'wide' });
    expect(r.unembedded).toBe(2);
    expect(r.hits.slice(0, 2).every((h) => h.module === 'calm' && h.similarity !== null)).toBe(true);
  });

  it('refuses two modules with the same name, and the order of modules does not change the container', async () => {
    expect(() => packModules([{ mod: calm }, { mod: calm }], nodeSha384)).toThrow(YarbError);
    expect(packModules([{ mod: calm }, { mod: strain }], nodeSha384)).toEqual(packModules([{ mod: strain }, { mod: calm }], nodeSha384));
  });
});

describe('locating functions that declare no @tera', () => {
  const bare = mk(`module bare
lens wisdom = (thought, emotion, reason, action)
fn soothe(a: tera<wisdom>) -> f32 { return coherence(a) }
@tera(wisdom: 0.2, 0.8, 0.3, 0.4)
fn declared(a: tera<wisdom>) -> f32 { return coherence(a) }`);

  it('without a locator a function has no coordinate and near cannot reach it', () => {
    const c = openContainer(packModules([{ mod: bare }], nodeSha384));
    expect(near(c, { v: [0.5, 0.5, 0.5, 0.5], lens: 'wisdom' }, 'wide').map((h) => h.name)).toEqual(['declared']);
  });

  it('with one, it is stored as reconstructed — never declared — and the declared one is untouched', () => {
    const c = openContainer(packModules([{ mod: bare, locate: (fn) => (fn.name === 'soothe' ? { lens: 'wisdom', v: [0.3, 0.7, 0.4, 0.5] } : undefined) }], nodeSha384));
    const hits = near(c, { v: [0.3, 0.7, 0.4, 0.5], lens: 'wisdom' }, 'wide');
    expect(hits.find((h) => h.name === 'soothe')?.tier).toBe('reconstructed');
    expect(hits.find((h) => h.name === 'declared')?.tier).toBe('declared');
    expect(hits[0]!.name).toBe('soothe'); // at distance ~0
  });

  it('a locator is never consulted for a function that declares its own, and the bytecode does not change', () => {
    const seen: string[] = [];
    const withLoc = packModules([{ mod: bare, locate: (fn) => (seen.push(fn.name), { lens: 'wisdom', v: [0.9, 0.9, 0.9, 0.9] }) }], nodeSha384);
    expect(seen).toEqual(['soothe']);
    const ids = (b: Uint8Array) => [...openContainer(b).layer('code')!.records()].map((r) => r.id).map((i) => Buffer.from(i).toString('hex')).sort();
    // A manifold record's id hashes its kind and payload but not its locator (the container's rule: a TERA point is a
    // search key, never an address), so locating a function does not change its identity.
    expect(ids(withLoc)).toEqual(ids(packModules([{ mod: bare }], nodeSha384)));
  });
});
