// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * A trained LoRA bank, with the checkpoint and the exact rank/scale it was trained at.
 *
 * The bytes here come from the Co-Worker QLoRA run on the local Bonsai-8B-1bit (NightOwl) MLX
 * checkpoint. MLX names the down projection `lora_b` (`rank × in`) and the up projection `lora_a`
 * (`in × rank`); this artifact stores them in the order `ane.loraDelta` evaluates — `down` first,
 * then `up` — so there is exactly one interpretation of the pair.
 *
 * Only square `q_proj`/`o_proj` adapters can be expressed by `ane.loraDelta` (its output width is
 * the input width). The artifact therefore carries the eight trained `q_proj` layers, not a claim
 * that the k/v/mlp adapters do not exist. `scale` is part of the trained adapter; the ANE kernel
 * returns `up(down(x))` and the host must multiply by it.
 */
import type { AceBucket, AceDenseProgram } from './ace';
import {
  assertAceModelCompatibility,
  parseAceModelBinding,
  type AceCheckpointIdentity,
  type AceModelBinding,
} from './ace-model';
import { lowerLoraDelta } from './ace-primitives';

export interface LoraBankLayer {
  /** Zero-based transformer layer. */
  readonly layer: number;
  /** Row-major `[rank][hiddenDim]`. */
  readonly down: readonly number[];
  /** Row-major `[hiddenDim][rank]`. */
  readonly up: readonly number[];
}

export interface LoraBankArtifact {
  readonly kind: 'lora-bank';
  readonly modelBinding: AceModelBinding;
  readonly hiddenDim: number;
  readonly rank: number;
  /** MLX's LoRA scale. The effective delta is `scale * up(down(x))`. */
  readonly scale: number;
  readonly module: string;
  readonly layers: readonly LoraBankLayer[];
  readonly trainedOn: Record<string, string | number>;
  readonly heldOutMetrics?: Record<string, number>;
  readonly trainedAt?: string;
  readonly note?: string;
}

const isFiniteArray = (value: unknown, length: number): value is number[] =>
  Array.isArray(value) &&
  value.length === length &&
  value.every((entry) => typeof entry === 'number' && Number.isFinite(entry));

export function parseLoraBankArtifact(value: unknown): LoraBankArtifact {
  if (!value || typeof value !== 'object') {
    throw new Error('lora bank: artifact must be an object.');
  }
  const artifact = value as Record<string, unknown>;
  if (artifact.kind !== 'lora-bank') throw new Error("lora bank: kind must be 'lora-bank'.");
  const modelBinding = parseAceModelBinding(artifact.modelBinding);
  if (artifact.hiddenDim !== modelBinding.hiddenDim) {
    throw new Error(
      `lora bank: hiddenDim ${String(artifact.hiddenDim)} does not match the binding's ${modelBinding.hiddenDim}.`,
    );
  }
  const hiddenDim = modelBinding.hiddenDim;
  const rank = artifact.rank;
  if (!Number.isInteger(rank) || (rank as number) < 8 || (rank as number) % 8 !== 0) {
    throw new Error('lora bank: rank must be a multiple of 8, at least 8.');
  }
  const actualRank = rank as number;
  if (!Number.isFinite(artifact.scale) || (artifact.scale as number) <= 0) {
    throw new Error('lora bank: scale must be a positive finite number.');
  }
  if (typeof artifact.module !== 'string' || artifact.module.length === 0) {
    throw new Error('lora bank: module is required.');
  }
  if (!Array.isArray(artifact.layers) || artifact.layers.length === 0) {
    throw new Error('lora bank: at least one layer is required.');
  }
  const seen = new Set<number>();
  const layers: LoraBankLayer[] = [];
  for (const raw of artifact.layers) {
    if (!raw || typeof raw !== 'object') throw new Error('lora bank: every layer must be an object.');
    const entry = raw as Record<string, unknown>;
    if (!Number.isInteger(entry.layer) || (entry.layer as number) < 0) {
      throw new Error('lora bank: layer must be a non-negative integer.');
    }
    const layer = entry.layer as number;
    if (seen.has(layer)) throw new Error(`lora bank: duplicate layer ${layer}.`);
    seen.add(layer);
    if (!isFiniteArray(entry.down, actualRank * hiddenDim)) {
      throw new Error(`lora bank: layer ${layer} down must contain rank * ${hiddenDim} finite numbers.`);
    }
    if (!isFiniteArray(entry.up, hiddenDim * actualRank)) {
      throw new Error(`lora bank: layer ${layer} up must contain ${hiddenDim} * rank finite numbers.`);
    }
    layers.push({ layer, down: entry.down, up: entry.up });
  }
  layers.sort((a, b) => a.layer - b.layer);
  const trainedOn = artifact.trainedOn;
  if (!trainedOn || typeof trainedOn !== 'object') {
    throw new Error('lora bank: trainedOn is required.');
  }
  return {
    kind: 'lora-bank',
    modelBinding,
    hiddenDim,
    rank: actualRank,
    scale: artifact.scale as number,
    module: artifact.module,
    layers,
    trainedOn: trainedOn as Record<string, string | number>,
    ...(artifact.heldOutMetrics && typeof artifact.heldOutMetrics === 'object'
      ? { heldOutMetrics: artifact.heldOutMetrics as Record<string, number> }
      : {}),
    ...(typeof artifact.trainedAt === 'string' ? { trainedAt: artifact.trainedAt } : {}),
    ...(typeof artifact.note === 'string' ? { note: artifact.note } : {}),
  };
}

export function loraBankLayer(artifact: LoraBankArtifact, layer: number): LoraBankLayer {
  const found = artifact.layers.find((entry) => entry.layer === layer);
  if (!found) throw new Error(`lora bank: no trained adapter for layer ${layer}.`);
  return found;
}

/** Lower one trained adapter to the two-conv MIL `down → up`; `scale` stays on the host. */
export function lowerLoraBankLayer(
  artifact: LoraBankArtifact,
  layer: number,
  options: { name?: string; bucket: AceBucket },
): AceDenseProgram {
  const found = loraBankLayer(artifact, layer);
  return lowerLoraDelta({
    name: options.name ?? `co_worker_qproj_l${layer}`,
    bucket: options.bucket,
    inputChannels: artifact.hiddenDim,
    rank: artifact.rank,
    down: found.down,
    up: found.up,
  });
}

/** Multiply the kernel's `up(down(x))` by the adapter's trained scale. */
export function readLoraDelta(output: ArrayLike<number>, artifact: LoraBankArtifact): Float32Array {
  const scaled = new Float32Array(output.length);
  for (let i = 0; i < output.length; i++) scaled[i] = (output[i] ?? 0) * artifact.scale;
  return scaled;
}

/** Host reference for one adapter, used by tests and the CLI to verify the ANE output. */
export function loraDeltaCpu(
  artifact: LoraBankArtifact,
  layer: number,
  hidden: ArrayLike<number>,
  bucket: number,
): Float32Array {
  const found = loraBankLayer(artifact, layer);
  if (hidden.length !== artifact.hiddenDim * bucket) {
    throw new Error(
      `lora bank: hidden has ${hidden.length} values; expected ${artifact.hiddenDim * bucket}.`,
    );
  }
  const mid = new Float64Array(artifact.rank * bucket);
  for (let r = 0; r < artifact.rank; r++) {
    for (let s = 0; s < bucket; s++) {
      let sum = 0;
      for (let c = 0; c < artifact.hiddenDim; c++) {
        sum += found.down[r * artifact.hiddenDim + c]! * (hidden[c * bucket + s] ?? 0);
      }
      mid[r * bucket + s] = sum;
    }
  }
  const out = new Float32Array(artifact.hiddenDim * bucket);
  for (let c = 0; c < artifact.hiddenDim; c++) {
    for (let s = 0; s < bucket; s++) {
      let sum = 0;
      for (let r = 0; r < artifact.rank; r++) {
        sum += found.up[c * artifact.rank + r]! * mid[r * bucket + s]!;
      }
      out[c * bucket + s] = sum * artifact.scale;
    }
  }
  return out;
}

export function assertLoraCheckpoint(artifact: LoraBankArtifact, checkpoint: AceCheckpointIdentity): void {
  assertAceModelCompatibility(artifact.modelBinding, checkpoint);
}
