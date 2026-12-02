// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  sealLibraryBundle,
  openLibraryBundle,
  mergeModules,
  type BundleModuleEntry,
} from '../src/sealed-bundle';

describe('H7: Sealed state across devices (Yare bundle)', () => {
  const modA: BundleModuleEntry = {
    name: 'modA',
    source: 'fn add(a: f32, b: f32) -> f32 { return a + b }',
    docs: { add: 'Adds two floats' },
    origin: 'user',
  };

  const modB: BundleModuleEntry = {
    name: 'modB',
    source: 'fn sub(a: f32, b: f32) -> f32 { return a - b }',
    docs: { sub: 'Subtracts two floats' },
    origin: 'user',
  };

  const modC: BundleModuleEntry = {
    name: 'modC',
    source: 'fn mul(a: f32, b: f32) -> f32 { return a * b }',
    docs: { mul: 'Multiplies two floats' },
    origin: 'proposed:agent.math',
  };

  it('seals and opens with correct passphrase, restoring identical modules and identities', () => {
    const modules = [modA, modB];
    const passphrase = 'correct horse battery staple 42';

    const bundleJson = sealLibraryBundle(modules, passphrase, { iterations: 10_000 });
    expect(typeof bundleJson).toBe('string');
    expect(bundleJson).toContain('maiiam-sealed-bundle');

    // Opening with correct passphrase succeeds
    const opened = openLibraryBundle(bundleJson, passphrase);
    expect(opened.version).toBe(1);
    expect(opened.kind).toBe('yare-library');
    expect(opened.modules.length).toBe(2);
    expect(opened.modules[0]?.name).toBe('modA');
    expect(opened.modules[0]?.source).toBe(modA.source);
    expect(opened.modules[0]?.identity).toBeDefined();
    expect(opened.modules[1]?.name).toBe('modB');
  });

  it('fails loudly and yields nothing when opened with an incorrect passphrase', () => {
    const bundleJson = sealLibraryBundle([modA], 'secret-passphrase-alpha', { iterations: 5_000 });

    expect(() => openLibraryBundle(bundleJson, 'wrong-passphrase')).toThrow(
      /authentication failed/
    );
  });

  it('fails loudly when the encrypted bundle is tampered with (bit flip in ciphertext)', () => {
    const bundleJson = sealLibraryBundle([modA, modB], 'passphrase-integrity', { iterations: 5_000 });
    const envelope = JSON.parse(bundleJson);

    // Tamper with the ciphertext by flipping one hex character
    const rawCiphertext = envelope.ciphertext as string;
    const tamperedChar = rawCiphertext[10] === 'a' ? 'b' : 'a';
    envelope.ciphertext = rawCiphertext.slice(0, 10) + tamperedChar + rawCiphertext.slice(11);

    expect(() => openLibraryBundle(JSON.stringify(envelope), 'passphrase-integrity')).toThrow(
      /authentication failed/
    );
  });

  it('merging modules is commutative and set-union associative', () => {
    const set1 = [modA, modB];
    const set2 = [modB, modC];

    const merge1 = mergeModules(set1, set2);
    const merge2 = mergeModules(set2, set1);

    // Both should contain modA, modB, modC
    expect(merge1.merged.map((m) => m.name)).toEqual(['modA', 'modB', 'modC']);
    expect(merge2.merged.map((m) => m.name)).toEqual(['modA', 'modB', 'modC']);

    // Identical module sources and identities
    expect(merge1.merged).toEqual(merge2.merged);
  });

  it('two simulated profiles converge to identical library after exchanging bundles in either order', () => {
    const passphrase = 'cross-device-sync-passphrase';

    // Profile 1 starts with A and B
    const profile1Modules = [modA, modB];
    // Profile 2 starts with B and C
    const profile2Modules = [modB, modC];

    // Device 1 exports bundle 1, Device 2 exports bundle 2
    const bundle1 = sealLibraryBundle(profile1Modules, passphrase, { iterations: 5_000 });
    const bundle2 = sealLibraryBundle(profile2Modules, passphrase, { iterations: 5_000 });

    // Scenario 1: Device 1 imports bundle 2, Device 2 imports bundle 1
    const p1Imported = openLibraryBundle(bundle2, passphrase);
    const p1Converged = mergeModules(profile1Modules, p1Imported.modules);

    const p2Imported = openLibraryBundle(bundle1, passphrase);
    const p2Converged = mergeModules(profile2Modules, p2Imported.modules);

    expect(p1Converged.merged.map((m) => m.name)).toEqual(['modA', 'modB', 'modC']);
    expect(p2Converged.merged.map((m) => m.name)).toEqual(['modA', 'modB', 'modC']);
    expect(p1Converged.merged).toEqual(p2Converged.merged);

    // Scenario 2: Fresh node C imports bundle 1 then bundle 2, vs bundle 2 then bundle 1
    const order1 = mergeModules(mergeModules([], p1Imported.modules).merged, p2Imported.modules).merged;
    const order2 = mergeModules(mergeModules([], p2Imported.modules).merged, p1Imported.modules).merged;

    expect(order1).toEqual(order2);
    expect(order1.map((m) => m.name)).toEqual(['modA', 'modB', 'modC']);
  });
});
