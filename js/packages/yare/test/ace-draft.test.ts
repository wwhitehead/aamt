// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { lowerAceDraftHead, topDraftCandidates } from '../src/ace-draft';

describe('Ace draft head', () => {
  it('pads the vocabulary to a multiple of eight and keeps the real size', () => {
    const hidden = 8;
    const vocab = 13;
    const weight = new Array<number>(vocab * hidden).fill(0);
    for (let i = 0; i < vocab; i++) weight[i * hidden] = i + 1;
    const program = lowerAceDraftHead({
      name: 'draft',
      bucket: 64,
      hiddenChannels: hidden,
      vocabSize: vocab,
      weight,
    });
    expect(program.paddedVocab).toBe(16);
    expect(program.head.outputChannels).toBe(16);
    expect(program.head.mil).toContain('tensor<fp16, [16, 8, 1, 1]>');
    expect(program.head.weights.length).toBe(64 + 64 + 16 * hidden * 2);
  });

  it('turns logits into a softmaxed top-k over the real vocabulary only', () => {
    const vocab = 4;
    const bucket = 2;
    const logits = [
      0,
      10, // token 0
      1,
      0, // token 1
      4,
      0, // token 2
      2,
      0, // token 3
    ];
    const top = topDraftCandidates(logits, vocab, bucket, 0, 2);
    expect(top.map((c) => c.id)).toEqual([2, 3]);
    expect(top[0]!.probability + top[1]!.probability).toBeLessThanOrEqual(1);
    expect(top[0]!.probability).toBeGreaterThan(top[1]!.probability);
  });

  it('refuses a weight with the wrong shape or a non-finite value', () => {
    expect(() =>
      lowerAceDraftHead({ name: 'bad', bucket: 64, hiddenChannels: 8, vocabSize: 4, weight: [1] }),
    ).toThrow(/expected 4 \* 8/);
    expect(() =>
      lowerAceDraftHead({
        name: 'bad',
        bucket: 64,
        hiddenChannels: 8,
        vocabSize: 1,
        weight: [1, 2, 3, 4, 5, 6, 7, Number.NaN],
      }),
    ).toThrow(/not finite/);
  });
});
