// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * A one-layer draft head for speculative decoding.
 *
 * The ANE runs `hidden [C, S] * Wᵀ [vocab, C]` as a 1x1 convolution and returns vocabulary logits
 * for each token position. The host turns the last position into k candidates; acceptance remains
 * the target model's job. The repository has no trained draft-head weight file, so this module
 * defines and validates the shape and never invents logits.
 */
import { lowerAceDense, type AceBucket, type AceDenseProgram } from './ace';

export interface AceDraftSpec {
  readonly name: string;
  readonly bucket: AceBucket;
  readonly hiddenChannels: number;
  readonly vocabSize: number;
  /** Row-major `[vocabSize][hiddenChannels]`. */
  readonly weight: ArrayLike<number>;
}

export interface AceDraftProgram {
  readonly name: string;
  readonly bucket: AceBucket;
  readonly hiddenChannels: number;
  readonly vocabSize: number;
  readonly paddedVocab: number;
  readonly head: AceDenseProgram;
}

export interface DraftCandidate {
  readonly id: number;
  readonly logit: number;
  readonly probability: number;
}

export function lowerAceDraftHead(spec: AceDraftSpec): AceDraftProgram {
  if (!Number.isInteger(spec.hiddenChannels) || spec.hiddenChannels < 8 || spec.hiddenChannels % 8 !== 0) {
    throw new Error('ace draft: hiddenChannels must be a multiple of 8, at least 8.');
  }
  if (!Number.isInteger(spec.vocabSize) || spec.vocabSize < 1) {
    throw new Error('ace draft: vocabSize must be a positive integer.');
  }
  if (spec.weight.length !== spec.vocabSize * spec.hiddenChannels) {
    throw new Error(
      `ace draft: weight has ${spec.weight.length} values; expected ${spec.vocabSize} * ${spec.hiddenChannels}.`,
    );
  }
  const paddedVocab = Math.ceil(spec.vocabSize / 8) * 8;
  const weight = new Float32Array(paddedVocab * spec.hiddenChannels);
  for (let i = 0; i < spec.weight.length; i++) {
    const value = spec.weight[i];
    if (value === undefined || !Number.isFinite(value))
      throw new Error(`ace draft: weight ${i} is not finite.`);
    weight[i] = value;
  }
  const head = lowerAceDense({
    name: `${spec.name}_head`,
    bucket: spec.bucket,
    inputChannels: spec.hiddenChannels,
    layers: [{ weight, inChannels: spec.hiddenChannels, outChannels: paddedVocab }],
  });
  return {
    name: spec.name,
    bucket: spec.bucket,
    hiddenChannels: spec.hiddenChannels,
    vocabSize: spec.vocabSize,
    paddedVocab,
    head,
  };
}

/** Softmax over the real vocabulary (padding lanes are ignored) and top-k by logit. */
export function topDraftCandidates(
  logits: ArrayLike<number>,
  vocabSize: number,
  bucket: number,
  tokenIndex: number,
  k = 5,
): DraftCandidate[] {
  if (!Number.isInteger(tokenIndex) || tokenIndex < 0 || tokenIndex >= bucket) {
    throw new Error(`ace draft: tokenIndex must be in [0, ${bucket}).`);
  }
  if (logits.length < vocabSize * bucket) {
    throw new Error(
      `ace draft: logits has ${logits.length} values; expected at least ${vocabSize * bucket}.`,
    );
  }
  const at = (id: number): number => logits[id * bucket + tokenIndex] ?? -Infinity;
  let max = -Infinity;
  for (let id = 0; id < vocabSize; id++) max = Math.max(max, at(id));
  const exps = new Float64Array(vocabSize);
  let sum = 0;
  for (let id = 0; id < vocabSize; id++) {
    exps[id] = Math.exp(at(id) - max);
    sum += exps[id]!;
  }
  const take = Math.max(1, Math.min(Math.floor(k), vocabSize));
  const ids = Array.from({ length: vocabSize }, (_, id) => id)
    .sort((a, b) => at(b) - at(a))
    .slice(0, take);
  return ids.map((id) => ({ id, logit: at(id), probability: sum > 0 ? exps[id]! / sum : 0 }));
}
