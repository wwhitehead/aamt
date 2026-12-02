// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The trained TERA projection artifact and its Ace lowering.
 *
 * This is the real 4096→4 probe trained on Bonsai-8B-1bit hidden states (see the provenance file).
 * The ANE kernel pads the four TERA rows to eight output channels; the four bias values are added
 * on the host before the sigmoid. Nothing here is a universal VortexGate: the artifact names its
 * checkpoint, and a caller must use that checkpoint's raw hidden states.
 */
import { lowerAceDense, type AceBucket, type AceDenseProgram } from './ace';
import { parseAceModelBinding, type AceModelBinding } from './ace-model';

export interface TeraProjectionArtifact {
  readonly kind?: 'tera-projection' | 'vortex-gate';
  readonly hiddenDim: number;
  readonly teraDim: 4;
  readonly projectionMatrix: readonly number[];
  readonly bias: readonly [number, number, number, number];
  readonly trainedOn: { model: string; nTrain: number; nHeldout: number };
  /** The checkpoint identity the head is valid for. Present on versioned artifacts written after 2026-10. */
  readonly modelBinding?: AceModelBinding;
  readonly heldOutMetrics?: {
    probeHitRate: number;
    majorityHitRate: number;
    mutualInformationBits: number;
  };
  readonly trainedAt?: string;
  readonly note?: string;
}

export interface TeraProjectionProgram {
  readonly program: AceDenseProgram;
  readonly artifact: TeraProjectionArtifact;
  readonly hiddenDim: number;
  readonly bucket: AceBucket;
}

const isFiniteArray = (value: unknown, length: number): value is number[] =>
  Array.isArray(value) &&
  value.length === length &&
  value.every((entry) => typeof entry === 'number' && Number.isFinite(entry));

export function parseTeraProjectionArtifact(value: unknown): TeraProjectionArtifact {
  if (!value || typeof value !== 'object') throw new Error('tera projection: artifact must be an object.');
  const artifact = value as Record<string, unknown>;
  if (!Number.isInteger(artifact.hiddenDim) || (artifact.hiddenDim as number) < 8) {
    throw new Error('tera projection: hiddenDim must be an integer >= 8.');
  }
  if (artifact.teraDim !== 4) throw new Error('tera projection: teraDim must be 4.');
  const hiddenDim = artifact.hiddenDim as number;
  if (!isFiniteArray(artifact.projectionMatrix, 4 * hiddenDim)) {
    throw new Error(`tera projection: projectionMatrix must contain 4 * ${hiddenDim} finite numbers.`);
  }
  if (!isFiniteArray(artifact.bias, 4))
    throw new Error('tera projection: bias must contain four finite numbers.');
  const trainedOn = artifact.trainedOn as
    { model?: unknown; nTrain?: unknown; nHeldout?: unknown } | undefined;
  if (!trainedOn || typeof trainedOn.model !== 'string') {
    throw new Error('tera projection: trainedOn.model is required.');
  }
  if (
    artifact.kind !== undefined &&
    artifact.kind !== 'tera-projection' &&
    artifact.kind !== 'vortex-gate'
  ) {
    throw new Error("tera projection: kind must be 'tera-projection' or 'vortex-gate' when present.");
  }
  const modelBinding =
    artifact.modelBinding === undefined ? undefined : parseAceModelBinding(artifact.modelBinding);
  if (modelBinding && modelBinding.hiddenDim !== hiddenDim) {
    throw new Error(
      `tera projection: modelBinding.hiddenDim is ${modelBinding.hiddenDim}, but the matrix is ${hiddenDim}-wide.`,
    );
  }
  return {
    ...(artifact.kind !== undefined ? { kind: artifact.kind } : {}),
    hiddenDim,
    teraDim: 4,
    projectionMatrix: artifact.projectionMatrix,
    bias: [artifact.bias[0]!, artifact.bias[1]!, artifact.bias[2]!, artifact.bias[3]!],
    trainedOn: {
      model: trainedOn.model,
      nTrain: typeof trainedOn.nTrain === 'number' ? trainedOn.nTrain : 0,
      nHeldout: typeof trainedOn.nHeldout === 'number' ? trainedOn.nHeldout : 0,
    },
    ...(modelBinding ? { modelBinding } : {}),
    ...(artifact.heldOutMetrics && typeof artifact.heldOutMetrics === 'object'
      ? { heldOutMetrics: artifact.heldOutMetrics as TeraProjectionArtifact['heldOutMetrics'] }
      : {}),
    ...(typeof artifact.trainedAt === 'string' ? { trainedAt: artifact.trainedAt } : {}),
    ...(typeof artifact.note === 'string' ? { note: artifact.note } : {}),
  };
}

/** 4→8 padded projection; the bias is applied on the host so the ANE graph has no bias input. */
export function lowerTeraProjection(
  artifact: TeraProjectionArtifact,
  options: { name?: string; bucket: AceBucket },
): TeraProjectionProgram {
  if (!Number.isInteger(artifact.hiddenDim) || artifact.hiddenDim < 8 || artifact.hiddenDim % 8 !== 0) {
    throw new Error('tera projection: hiddenDim must be a multiple of 8.');
  }
  if (artifact.projectionMatrix.length !== 4 * artifact.hiddenDim) {
    throw new Error('tera projection: matrix shape does not match hiddenDim.');
  }
  const weight = new Float32Array(8 * artifact.hiddenDim);
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < artifact.hiddenDim; col++) {
      weight[row * artifact.hiddenDim + col] = artifact.projectionMatrix[row * artifact.hiddenDim + col] ?? 0;
    }
  }
  return {
    artifact,
    hiddenDim: artifact.hiddenDim,
    bucket: options.bucket,
    program: lowerAceDense({
      name: options.name ?? 'tera_projection',
      bucket: options.bucket,
      inputChannels: artifact.hiddenDim,
      layers: [{ weight, inChannels: artifact.hiddenDim, outChannels: 8 }],
    }),
  };
}

export interface TeraProjectionRead {
  readonly coords: readonly [number, number, number, number];
}

/** Add the artifact's four biases and squash each TERA axis. */
export function readTeraProjection(
  output: ArrayLike<number>,
  artifact: TeraProjectionArtifact,
  bucket: number,
  tokenIndex = 0,
): TeraProjectionRead {
  if (!Number.isInteger(tokenIndex) || tokenIndex < 0 || tokenIndex >= bucket) {
    throw new Error(`tera projection: tokenIndex must be in [0, ${bucket}).`);
  }
  if (output.length < 4 * bucket) {
    throw new Error(`tera projection: output has ${output.length} values; expected at least ${4 * bucket}.`);
  }
  const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));
  const value = (channel: number): number =>
    sigmoid((output[channel * bucket + tokenIndex] ?? 0) + artifact.bias[channel]!);
  return { coords: [value(0), value(1), value(2), value(3)] };
}
