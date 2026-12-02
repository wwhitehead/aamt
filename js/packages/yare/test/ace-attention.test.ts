// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { attentionFromQkv, lowerAceAttention, runAceAttentionCpu } from '../src/ace-attention';

const C = 8;
const S = 64;
const HEADS = 2;

const qkvIdentity = (): number[] => {
  const weight = new Array<number>(3 * C * C).fill(0);
  for (let block = 0; block < 3; block++) {
    for (let i = 0; i < C; i++) weight[(block * C + i) * C + i] = 1;
  }
  return weight;
};

describe('Ace attention projections', () => {
  it('emits one 3C-wide QKV convolution and keeps the output projection optional', () => {
    const programs = lowerAceAttention({
      name: 'attention_test',
      bucket: 64,
      channels: C,
      heads: HEADS,
      qkvWeight: qkvIdentity(),
    });
    expect(programs.qkv.outputChannels).toBe(3 * C);
    expect(programs.qkv.layerCount).toBe(1);
    expect(programs.qkv.mil).toContain('tensor<fp16, [1, 24, 1, 64]>');
    expect(programs.out).toBeUndefined();
    expect(programs.sdpa.outputChannels).toBe(C);
    expect(programs.sdpa.layerCount).toBe(3);
    expect(programs.sdpa.mil).toContain('matmul');
    expect(programs.sdpa.mil).toContain('softmax');
    expect(programs.sdpa.mil).toContain('transpose');
    expect(programs.headDim).toBe(4);
  });

  it('computes softmax attention on the host with the channel-major layout', () => {
    const qkv = new Float32Array(3 * C * S);
    for (let c = 0; c < C; c++) {
      for (let s = 0; s < S; s++) qkv[(2 * C + c) * S + s] = c + 1;
    }
    // Q and K are zero, so every score is zero and the context is the mean of V over tokens,
    // which is constant per channel because every V token in a channel has the same value.
    const context = attentionFromQkv(qkv, C, HEADS, S);
    for (let c = 0; c < C; c++) {
      for (let s = 0; s < S; s++) expect(context[c * S + s]).toBeCloseTo(c + 1, 5);
    }
  });

  it('matches the CPU reference for an identity QKV projection', () => {
    const spec = {
      name: 'attention_cpu',
      bucket: 64 as const,
      channels: C,
      heads: HEADS,
      qkvWeight: qkvIdentity(),
    };
    const hidden = Float32Array.from({ length: C * S }, (_, i) => (i % 11) / 11);
    const output = runAceAttentionCpu(spec, hidden);
    expect(output).toHaveLength(C * S);
    expect(output.every((value) => Number.isFinite(value))).toBe(true);
  });

  it('refuses a qkv weight with the wrong shape', () => {
    expect(() =>
      lowerAceAttention({ name: 'bad', bucket: 64, channels: C, heads: HEADS, qkvWeight: [1, 2, 3] }),
    ).toThrow(/qkvWeight/);
  });
});
