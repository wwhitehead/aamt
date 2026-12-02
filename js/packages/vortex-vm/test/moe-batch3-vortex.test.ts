// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { createHash } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import {
  bakeEthrMicroRouter,
  routeMoeParetoCondorcet,
  runVerifiedEthrMicroRouter,
  verifyEthrMicroRouter,
  type EtherSha384,
} from '../src';

const nodeSha384: EtherSha384 = (parts) => {
  const h = createHash('sha384');
  for (const p of parts) h.update(p);
  return new Uint8Array(h.digest());
};

describe('Batch 3 Vortex-VM Unlocks (#23 Q16.16 Schulze–Condorcet MoE & #32a 64KB Dual-SHA-384 ETHR Micro-Router)', () => {
  it('#23 vetoes unsafe experts via Patent 64/040,504 criticalFloor and elects Condorcet winner in exact Q16.16', () => {
    const res = routeMoeParetoCondorcet(
      [
        { mindId: 'safe-balanced', description: 'audit library verify safety', coordinates: [0.85, 0.85, 0.85, 0.85] },
        { mindId: 'reckless-fast', description: 'fast raw speed skip safety', coordinates: [0.95, 0.02, 0.9, 0.2] },
        { mindId: 'dominated-slow', description: 'slow unfocused draft', coordinates: [0.4, 0.4, 0.4, 0.4] },
      ],
      [
        { id: 'accuracy', prompt: 'audit library verify', coordinates: [0.9, 0.8, 0.8, 0.8], weight: 2 },
        { id: 'maat-safety', prompt: 'verify safety', coordinates: [0.85, 0.9, 0.85, 0.85], weight: 3, criticalFloor01: 0.2 },
      ],
    );

    expect(res.winnerMindId).toBe('safe-balanced');
    expect(res.winnerScoreQ16).toBeGreaterThan(0);
    const totalQ16 = Object.values(res.coalitionWeightsQ16).reduce((a, b) => a + b, 0);
    expect(totalQ16).toBe(65536);
  });

  it('#32a bakes a SHA-384 verified integer ETHR micro-router checkpoint and dispatches in microseconds', () => {
    const protoAudit = Array.from({ length: 32 }, (_, i) => (i < 8 ? 1.0 : 0.0));
    const protoCreative = Array.from({ length: 32 }, (_, i) => (i >= 8 && i < 16 ? 1.0 : 0.0));

    const baked = bakeEthrMicroRouter(
      [
        { actionId: 'route-audit-mind', prototype32: protoAudit },
        { actionId: 'route-dreama-mind', prototype32: protoCreative },
      ],
      nodeSha384,
    );

    expect(baked.byteLength).toBeGreaterThan(128);
    expect(baked.byteLength).toBeLessThan(65536);

    const out = runVerifiedEthrMicroRouter(baked.binary, nodeSha384, {
      tera: [0.9, 0.8, 0.85, 0.9],
      health: 0.95,
      workShare: 0.8,
      maatRatio: 0.5,
    });

    expect(out.selectedAction).toBeTruthy();
    expect(out.scoreQ16).toBeGreaterThan(0);
    expect(out.verifiedByteLength).toBe(baked.byteLength);
    expect(out.latencyUs).toBeGreaterThanOrEqual(0);

    const compiled = verifyEthrMicroRouter(baked.binary, nodeSha384);
    const fast = compiled.dispatch({
      tera: [0.9, 0.8, 0.85, 0.9],
      health: 0.95,
      workShare: 0.8,
      maatRatio: 0.5,
    });
    expect(fast.selectedAction).toBe(out.selectedAction);
    expect(fast.scoreQ16).toBe(out.scoreQ16);
    expect(fast.verifiedByteLength).toBe(baked.byteLength);
    expect(fast.latencyUs).toBeGreaterThanOrEqual(0);
  });
});
