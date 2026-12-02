// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { arbitrateDuplexMoeStrands, planDuplexMirrorCoalitions, type DuplexMindDescriptor } from '../src';

describe('Batch 2 Unlock #6: Duplex Householder Mirror-Adversarial MoE', () => {
  const minds: DuplexMindDescriptor[] = [
    { mindId: 'forward-builder', tera: [0.88, 0.72, 0.65, 0.7] },
    { mindId: 'forward-architect', tera: [0.82, 0.68, 0.62, 0.66] },
    { mindId: 'mirror-auditor', tera: [0.12, 0.72, 0.65, 0.7] },
    { mindId: 'mirror-redteam', tera: [0.18, 0.69, 0.61, 0.67] },
  ];

  it('plans involutive det=-1 Householder mirror coalitions (H(H(v)) = v)', () => {
    const plan = planDuplexMirrorCoalitions([0.85, 0.7, 0.64, 0.68], minds, { topK: 2 });

    expect(plan.involutionError).toBeLessThan(1e-5);
    expect(plan.mirrorReg.v[0]).toBeCloseTo(0.15, 5);
    expect(plan.mirrorReg.v[1]).toBeCloseTo(0.7, 5);
    expect(plan.mirrorSeparation).toBeGreaterThan(0.15);

    expect(plan.forwardCoalition.map((x) => x.mindId)).toContain('forward-builder');
    expect(plan.mirrorCoalition.map((x) => x.mindId)).toContain('mirror-auditor');
  });

  it('commits fast on resonant strands (+1) and blocks silent blending on divergent strands (-1)', () => {
    const resonant = arbitrateDuplexMoeStrands(
      { strandId: 'f1', coalition: 'forward', outputTera: [0.7, 0.65, 0.6, 0.62], summary: 'Agree A' },
      { strandId: 'm1', coalition: 'mirror', outputTera: [0.72, 0.64, 0.61, 0.63], summary: 'Agree B' },
      { threshold: 0.18 },
    );
    expect(resonant.verdict.polarity).toBe(1);
    expect(resonant.resolution).toBe('commit-fast');
    expect(resonant.silentBlendingBlocked).toBe(false);
    expect(resonant.committedTera).not.toBeNull();
    expect(resonant.verificationTrigger.required).toBe(false);

    const divergent = arbitrateDuplexMoeStrands(
      { strandId: 'f2', coalition: 'forward', outputTera: [0.92, 0.7, 0.65, 0.65], summary: 'Claim X is safe' },
      { strandId: 'm2', coalition: 'mirror', outputTera: [0.08, 0.7, 0.65, 0.65], summary: 'Claim X has critical vulnerability' },
      { threshold: 0.18 },
    );
    expect(divergent.verdict.polarity).toBe(-1);
    expect(divergent.resolution).toBe('preserve-dialectical-siblings');
    expect(divergent.silentBlendingBlocked).toBe(true);
    expect(divergent.committedTera).toBeNull();
    expect(divergent.dominantDivergentAxis).toBe('T');
    expect(divergent.verificationTrigger.required).toBe(true);
    expect(divergent.siblings).toHaveLength(2);
  });
});
