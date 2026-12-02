// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Which `.aamt` checkpoint a trained head belongs to.
 *
 * A shape match is not a model match. GaIaN, its expert checkpoints and Bonsai-8B-1bit are all
 * 4,096-wide Qwen3 checkpoints, so every 4096→4 matrix has the right *shape* for every one of them;
 * only the weights that produced the matrix decide whether its output means anything. The binding
 * therefore carries the SHA-256 of the checkpoint's sorted `{name, shape, kind}` tensor manifest —
 * offsets, lengths and manifest metadata are excluded, because NightOwl and Bonsai are the same
 * weights with different chat-contract metadata and different chat-contract metadata must not make
 * a trained head look incompatible.
 *
 * This module only describes and compares bindings. Reading an `.aamt` footer belongs to the host
 * that has the file (`packages/ane/scripts/lib/aamt.ts`), so the Yare core stays filesystem-free.
 */

export interface AceModelBinding {
  /** Human label for the checkpoint the head was trained against. */
  readonly model: string;
  /** Other names the same tensor manifest is installed under, e.g. the app-facing NightOwl name. */
  readonly aliases?: readonly string[];
  readonly architecture: string;
  readonly hiddenDim: number;
  readonly vocabSize?: number;
  /** SHA-256 of the sorted weight-tensor manifest; see the module comment for what is excluded. */
  readonly tensorManifestSha256: string;
  /** SHA-256 of the checkpoint's tensor-data region, excluding the AMDL manifest/tail. */
  readonly tensorDataSha256?: string;
}

const isNonEmptyString = (value: unknown): value is string =>
  typeof value === 'string' && value.trim().length > 0;

const isPositiveInteger = (value: unknown): value is number =>
  Number.isInteger(value) && (value as number) > 0;

/** Validate a binding read from a dataset or supplied by a host. */
export function parseAceModelBinding(value: unknown): AceModelBinding {
  if (!value || typeof value !== 'object') throw new Error('ace model: binding must be an object.');
  const binding = value as Record<string, unknown>;
  if (!isNonEmptyString(binding.model)) throw new Error('ace model: model is required.');
  if (!isNonEmptyString(binding.architecture)) throw new Error('ace model: architecture is required.');
  if (!isPositiveInteger(binding.hiddenDim))
    throw new Error('ace model: hiddenDim must be a positive integer.');
  if (binding.vocabSize !== undefined && !isPositiveInteger(binding.vocabSize)) {
    throw new Error('ace model: vocabSize must be a positive integer when present.');
  }
  if (
    !isNonEmptyString(binding.tensorManifestSha256) ||
    !/^[0-9a-f]{64}$/.test(binding.tensorManifestSha256)
  ) {
    throw new Error('ace model: tensorManifestSha256 must be a lowercase SHA-256 hex digest.');
  }
  if (
    binding.tensorDataSha256 !== undefined &&
    (!isNonEmptyString(binding.tensorDataSha256) || !/^[0-9a-f]{64}$/.test(binding.tensorDataSha256))
  ) {
    throw new Error('ace model: tensorDataSha256 must be a lowercase SHA-256 hex digest when present.');
  }
  const aliases = binding.aliases;
  if (aliases !== undefined && (!Array.isArray(aliases) || !aliases.every(isNonEmptyString))) {
    throw new Error('ace model: aliases must be an array of non-empty strings when present.');
  }
  return {
    model: binding.model,
    ...(aliases ? { aliases: [...aliases] } : {}),
    architecture: binding.architecture,
    hiddenDim: binding.hiddenDim,
    ...(binding.vocabSize !== undefined ? { vocabSize: binding.vocabSize } : {}),
    tensorManifestSha256: binding.tensorManifestSha256,
    ...(binding.tensorDataSha256 !== undefined ? { tensorDataSha256: binding.tensorDataSha256 } : {}),
  };
}

export interface AceCheckpointIdentity {
  readonly model: string;
  readonly architecture?: string;
  readonly hiddenDim: number;
  readonly vocabSize?: number;
  readonly tensorManifestSha256: string;
  readonly tensorDataSha256?: string;
}

export interface AceModelCompatibility {
  readonly compatible: boolean;
  readonly reason: string;
}

/**
 * Compare a trained head's binding with a loaded checkpoint.
 *
 * The tensor-manifest hash rejects a different architecture or quantization layout. When both sides
 * carry a tensor-data hash, that hash is compared too: two checkpoints can share the same names,
 * shapes and quantization kinds while holding different weights, and a manifest alone would accept
 * them. Bonsai-8B-1bit and NightOwl have the same data hash; GaIaN does not.
 */
export function checkAceModelCompatibility(
  binding: AceModelBinding,
  checkpoint: AceCheckpointIdentity,
): AceModelCompatibility {
  if (binding.tensorManifestSha256 !== checkpoint.tensorManifestSha256) {
    return {
      compatible: false,
      reason: `trained on ${binding.model} (manifest ${binding.tensorManifestSha256.slice(0, 12)}…), but this checkpoint is ${checkpoint.model} (manifest ${checkpoint.tensorManifestSha256.slice(0, 12)}…)`,
    };
  }
  if (
    binding.tensorDataSha256 !== undefined &&
    checkpoint.tensorDataSha256 !== undefined &&
    binding.tensorDataSha256 !== checkpoint.tensorDataSha256
  ) {
    return {
      compatible: false,
      reason: `trained on ${binding.model} (data ${binding.tensorDataSha256.slice(0, 12)}…), but this checkpoint is ${checkpoint.model} (data ${checkpoint.tensorDataSha256.slice(0, 12)}…)`,
    };
  }
  if (binding.hiddenDim !== checkpoint.hiddenDim) {
    return {
      compatible: false,
      reason: `trained on a ${binding.hiddenDim}-wide hidden state, but this checkpoint is ${checkpoint.hiddenDim}-wide`,
    };
  }
  if (
    binding.vocabSize !== undefined &&
    checkpoint.vocabSize !== undefined &&
    binding.vocabSize !== checkpoint.vocabSize
  ) {
    return {
      compatible: false,
      reason: `trained on a vocabulary of ${binding.vocabSize}, but this checkpoint has ${checkpoint.vocabSize}`,
    };
  }
  if (
    binding.architecture &&
    checkpoint.architecture !== undefined &&
    binding.architecture !== checkpoint.architecture
  ) {
    return {
      compatible: false,
      reason: `trained on ${binding.architecture}, but this checkpoint is ${checkpoint.architecture}`,
    };
  }
  return { compatible: true, reason: '' };
}

/** Throwing form of {@link checkAceModelCompatibility}, for a path that must not continue silently. */
export function assertAceModelCompatibility(
  binding: AceModelBinding,
  checkpoint: AceCheckpointIdentity,
): void {
  const result = checkAceModelCompatibility(binding, checkpoint);
  if (!result.compatible) throw new Error(`ace model: ${result.reason}.`);
}

/** All labels a binding answers to, including its canonical model name. */
export function aceModelNames(binding: AceModelBinding): readonly string[] {
  return [binding.model, ...(binding.aliases ?? [])];
}
