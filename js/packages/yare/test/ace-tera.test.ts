// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { lowerTeraProjection, parseTeraProjectionArtifact, readTeraProjection } from '../src/ace-tera';

const raw = JSON.parse(
  readFileSync(new URL('../datasets/tera-projection-trained.json', import.meta.url), 'utf8'),
);
const artifact = parseTeraProjectionArtifact(raw);

describe('trained TERA projection artifact', () => {
  it('is the held-out Bonsai probe, not a synthetic matrix', () => {
    expect(artifact.hiddenDim).toBe(4096);
    expect(artifact.teraDim).toBe(4);
    expect(artifact.projectionMatrix).toHaveLength(4 * 4096);
    expect(artifact.trainedOn).toMatchObject({ model: 'Bonsai-8B-1bit.aamt', nTrain: 4767, nHeldout: 2400 });
    expect(artifact.heldOutMetrics?.probeHitRate).toBeGreaterThan(
      artifact.heldOutMetrics?.majorityHitRate ?? 0,
    );
  });

  it('lowers the four rows into an eight-channel padded ANE projection', () => {
    const lowered = lowerTeraProjection(artifact, { bucket: 64, name: 'trained_tera' });
    expect(lowered.program.inputChannels).toBe(4096);
    expect(lowered.program.outputChannels).toBe(8);
    expect(lowered.program.inputBytes).toBe(4096 * 64 * 2);
    expect(lowered.program.outputBytes).toBe(8 * 64 * 2);
    expect(lowered.program.mil).toContain('tensor<fp16, [8, 4096, 1, 1]>');
  });

  it('applies the trained bias and sigmoid on the host', () => {
    const output = new Float32Array(8 * 64);
    const read = readTeraProjection(output, artifact, 64, 0);
    for (let i = 0; i < 4; i++) {
      expect(read.coords[i]).toBeCloseTo(1 / (1 + Math.exp(-artifact.bias[i]!)), 6);
    }
  });

  it('refuses a mismatched artifact', () => {
    expect(() =>
      parseTeraProjectionArtifact({ hiddenDim: 4096, teraDim: 4, projectionMatrix: [], bias: [] }),
    ).toThrow(/projectionMatrix/);
  });
});
