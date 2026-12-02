// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Shape contracts for the four AAMT primitives on Ace.
 *
 * These functions do not contain trained weights. They validate the caller's matrix and emit the
 * padded ANE layout; provenance and training belong to the caller. That is deliberate: a made-up
 * projection matrix would be a fabricated model, not a faster one.
 */
import { lowerAceDense, type AceBucket, type AceDenseProgram } from './ace';

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

export interface VortexGateSpec {
  readonly name?: string;
  readonly bucket: AceBucket;
  readonly inputChannels: number;
  /** Row-major `[5][inputChannels]`: four TERA logits then the gate logit. */
  readonly weight: ArrayLike<number>;
}

/** 512→8: four TERA coordinates, one gate, three padding lanes. */
export function lowerVortexGate(spec: VortexGateSpec): AceDenseProgram {
  const inputChannels = spec.inputChannels;
  if (!Number.isInteger(inputChannels) || inputChannels < 8 || inputChannels % 8 !== 0) {
    throw new Error('ace vortex gate: inputChannels must be a multiple of 8, at least 8.');
  }
  if (spec.weight.length !== 5 * inputChannels) {
    throw new Error(
      `ace vortex gate: weight has ${spec.weight.length} values; expected 5 * ${inputChannels}.`,
    );
  }
  const weight = new Float32Array(8 * inputChannels);
  for (let i = 0; i < spec.weight.length; i++) {
    const value = spec.weight[i];
    if (value === undefined || !Number.isFinite(value))
      throw new Error(`ace vortex gate: weight ${i} is not finite.`);
    weight[i] = value;
  }
  return lowerAceDense({
    name: spec.name ?? 'vortex_gate',
    bucket: spec.bucket,
    inputChannels,
    layers: [{ weight, inChannels: inputChannels, outChannels: 8 }],
  });
}

export interface VortexGateRead {
  readonly coords: readonly [number, number, number, number];
  readonly gate: number;
}

/** Read one token position from the channel-major 8-channel output. */
export function readVortexGate(output: ArrayLike<number>, bucket: number, tokenIndex = 0): VortexGateRead {
  if (!Number.isInteger(tokenIndex) || tokenIndex < 0 || tokenIndex >= bucket) {
    throw new Error(`ace vortex gate: tokenIndex must be in [0, ${bucket}).`);
  }
  if (output.length < 5 * bucket) {
    throw new Error(`ace vortex gate: output has ${output.length} values; expected at least ${5 * bucket}.`);
  }
  const at = (channel: number): number => output[channel * bucket + tokenIndex] ?? 0;
  return {
    coords: [sigmoid(at(0)), sigmoid(at(1)), sigmoid(at(2)), sigmoid(at(3))],
    gate: sigmoid(at(4)),
  };
}

export interface NpcPopulationSpec {
  readonly name?: string;
  readonly inputChannels: number;
  readonly actionChannels: number;
  /** Row-major `[actionChannels][inputChannels]`. */
  readonly weight: ArrayLike<number>;
}

/** 64 agents in the spatial lane; the action width is padded to a multiple of eight. */
export function lowerNpcPopulation(spec: NpcPopulationSpec): AceDenseProgram {
  const inputChannels = spec.inputChannels;
  const actionChannels = spec.actionChannels;
  if (!Number.isInteger(inputChannels) || inputChannels < 8 || inputChannels % 8 !== 0) {
    throw new Error('ace npc population: inputChannels must be a multiple of 8, at least 8.');
  }
  if (!Number.isInteger(actionChannels) || actionChannels < 1) {
    throw new Error('ace npc population: actionChannels must be a positive integer.');
  }
  if (spec.weight.length !== actionChannels * inputChannels) {
    throw new Error(
      `ace npc population: weight has ${spec.weight.length} values; expected ${actionChannels} * ${inputChannels}.`,
    );
  }
  const paddedActions = Math.ceil(actionChannels / 8) * 8;
  const weight = new Float32Array(paddedActions * inputChannels);
  for (let i = 0; i < spec.weight.length; i++) {
    const value = spec.weight[i];
    if (value === undefined || !Number.isFinite(value))
      throw new Error(`ace npc population: weight ${i} is not finite.`);
    weight[i] = value;
  }
  return lowerAceDense({
    name: spec.name ?? 'npc_population',
    bucket: 64,
    inputChannels,
    layers: [{ weight, inChannels: inputChannels, outChannels: paddedActions }],
  });
}

export interface LoraDeltaSpec {
  readonly name?: string;
  readonly bucket: AceBucket;
  readonly inputChannels: number;
  readonly rank: number;
  /** Row-major `[rank][inputChannels]`. */
  readonly down: ArrayLike<number>;
  /** Row-major `[inputChannels][rank]`. */
  readonly up: ArrayLike<number>;
}

/**
 * One LoRA adapter's delta as a two-conv MIL: `B(Ax)`. A 9-expert bank is the caller's loop over
 * nine of these programs (or a combined weight if the caller trained one); this function does not
 * silently sum experts.
 */
export function lowerLoraDelta(spec: LoraDeltaSpec): AceDenseProgram {
  const inputChannels = spec.inputChannels;
  const rank = spec.rank;
  if (!Number.isInteger(inputChannels) || inputChannels < 8 || inputChannels % 8 !== 0) {
    throw new Error('ace lora: inputChannels must be a multiple of 8, at least 8.');
  }
  if (!Number.isInteger(rank) || rank < 8 || rank % 8 !== 0) {
    throw new Error('ace lora: rank must be a multiple of 8, at least 8.');
  }
  if (spec.down.length !== rank * inputChannels) {
    throw new Error(`ace lora: down has ${spec.down.length} values; expected ${rank} * ${inputChannels}.`);
  }
  if (spec.up.length !== inputChannels * rank) {
    throw new Error(`ace lora: up has ${spec.up.length} values; expected ${inputChannels} * ${rank}.`);
  }
  return lowerAceDense({
    name: spec.name ?? 'lora_delta',
    bucket: spec.bucket,
    inputChannels,
    layers: [
      { weight: spec.down, inChannels: inputChannels, outChannels: rank },
      { weight: spec.up, inChannels: rank, outChannels: inputChannels },
    ],
  });
}
