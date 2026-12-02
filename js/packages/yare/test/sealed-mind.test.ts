// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { sealConversationMind, unsealConversationMind } from '../src/sealed-mind';

describe('SealedMindTeleport', () => {
  const sampleSnapshot = new Uint8Array([
    0x4d, 0x41, 0x49, 0x49, 0x41, 0x4d, 0x43, 0x53, // MAIIAMCS
    1, 0, 0, 0, 16, 0, 0, 0,
    9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
  ]);

  const baseOpts = {
    passphrase: 'sovereign-test-passphrase',
    checkpoint: 'BeyondSight Flow 2',
    layout: 'qwen3.5-27b-kvint8-linf16-v1',
    prefixHash: 'a1b2c3d4e5f60718',
    tokenCount: 4096,
    originDevice: 'macbook-m1-max',
    iterations: 1000,
  };

  it('seals and unseals live conversation snapshot bytes across devices', () => {
    const capsule = sealConversationMind(sampleSnapshot, baseOpts);
    const parsed = JSON.parse(capsule);
    expect(parsed.header.format).toBe('maiiam-sealed-mind');
    expect(parsed.header.cipher).toBe('aes-256-gcm');

    const unsealed = unsealConversationMind(capsule, baseOpts.passphrase, {
      checkpoint: baseOpts.checkpoint,
      layout: baseOpts.layout,
      prefixHash: baseOpts.prefixHash,
    });
    expect(unsealed.meta.checkpoint).toBe('BeyondSight Flow 2');
    expect(unsealed.meta.tokenCount).toBe(4096);
    expect(Array.from(unsealed.snapshotBytes)).toEqual(Array.from(sampleSnapshot));
  });

  it('rejects wrong passphrase, tampered AAD metadata, and layout mismatches', () => {
    const capsule = sealConversationMind(sampleSnapshot, baseOpts);

    expect(() => unsealConversationMind(capsule, 'wrong-passphrase')).toThrow();
    expect(() =>
      unsealConversationMind(capsule, baseOpts.passphrase, { layout: 'wrong-layout' }),
    ).toThrow(/layout mismatch/);

    // Tamper with header metadata bound into AAD
    const parsed = JSON.parse(capsule);
    parsed.header.meta.checkpoint = 'Tampered-Model';
    expect(() => unsealConversationMind(JSON.stringify(parsed), baseOpts.passphrase)).toThrow();
  });
});
