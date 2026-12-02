// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * VortexGate on Ace, from the trained TERA projection.
 *
 * The trained part of the alchemist `VortexGate` is `tera_proj: Linear(D, 4)`; the 16-cell Meji
 * distribution that follows is the deterministic product-of-bits formula, not a second learned
 * matrix. The ANE therefore runs the four trained rows, and the host applies the trained bias,
 * sigmoid and {@link mejiDistribution}. Inventing a fifth trained gate row would be a different
 * model from the one that was trained.
 *
 * The gate is only valid for the checkpoint named in the artifact's `modelBinding`. On this
 * machine that is `BeyondSight-NightOwl.aamt`, whose weight-tensor manifest is identical to
 * `Bonsai-8B-1bit.aamt` (SHA-256 `1b0c3f1b…`); GaIaN and its experts are the same width but a
 * different manifest, so they are refused rather than silently accepted.
 */
import type { AceBucket } from './ace';
import { assertAceModelCompatibility, type AceCheckpointIdentity } from './ace-model';
import {
  lowerTeraProjection,
  parseTeraProjectionArtifact,
  readTeraProjection,
  type TeraProjectionArtifact,
  type TeraProjectionProgram,
} from './ace-tera';

/**
 * The 16 canonical Meji cells, in catalog order, as four TERA bits. Mirrors
 * `voxel-runtime/src/shaders/tera_project.wgsl` and `harmonic_engine.vortex.engine._BITS`.
 * The gate is `∏_d tera[d]` where the bit is 1 and `∏_d (1 - tera[d])` where it is 0.
 */
export const MEJI_BITS: readonly (readonly [number, number, number, number])[] = Object.freeze([
  [1, 1, 1, 1],
  [0, 0, 0, 0],
  [0, 1, 1, 0],
  [1, 0, 0, 1],
  [1, 1, 0, 0],
  [0, 0, 1, 1],
  [1, 0, 1, 0],
  [0, 1, 0, 1],
  [1, 1, 1, 0],
  [0, 0, 0, 1],
  [1, 0, 1, 1],
  [0, 1, 0, 0],
  [1, 1, 0, 1],
  [0, 0, 1, 0],
  [0, 1, 1, 1],
  [1, 0, 0, 0],
] as const);

/** Product-of-bits Meji distribution over 16 cells. The result sums to 1 for coords in [0, 1]. */
export function mejiDistribution(coords: readonly [number, number, number, number]): number[] {
  const out = new Array<number>(16).fill(0);
  let total = 0;
  for (let cell = 0; cell < 16; cell++) {
    let p = 1;
    const bits = MEJI_BITS[cell]!;
    for (let axis = 0; axis < 4; axis++) {
      const x = coords[axis]!;
      p *= bits[axis] === 1 ? x : 1 - x;
    }
    out[cell] = p;
    total += p;
  }
  if (total > 0) for (let cell = 0; cell < 16; cell++) out[cell] = out[cell]! / total;
  return out;
}

export interface VortexGateArtifactRead {
  readonly coords: readonly [number, number, number, number];
  readonly gate: readonly number[];
}

/** Parse the versioned TERA artifact as a VortexGate artifact, accepting the older untyped form. */
export function parseVortexGateArtifact(value: unknown): TeraProjectionArtifact {
  const artifact = parseTeraProjectionArtifact(value);
  if (artifact.kind !== undefined && artifact.kind !== 'vortex-gate') {
    throw new Error(`vortex gate: artifact kind is '${artifact.kind}', not 'vortex-gate'.`);
  }
  return { ...artifact, kind: 'vortex-gate' };
}

/** Lower the four trained TERA rows; the Meji distribution is host-side and deterministic. */
export function lowerVortexGateArtifact(
  artifact: TeraProjectionArtifact,
  options: { name?: string; bucket: AceBucket },
): TeraProjectionProgram {
  return lowerTeraProjection(artifact, {
    name: options.name ?? 'trained_vortex_gate',
    bucket: options.bucket,
  });
}

/** Read four TERA coordinates and their 16-cell Meji gate for one token position. */
export function readVortexGateArtifact(
  output: ArrayLike<number>,
  artifact: TeraProjectionArtifact,
  bucket: number,
  tokenIndex = 0,
): VortexGateArtifactRead {
  const read = readTeraProjection(output, artifact, bucket, tokenIndex);
  return { coords: read.coords, gate: mejiDistribution(read.coords) };
}

/** Refuse a checkpoint whose weight manifest is not the one the artifact was trained on. */
export function assertVortexGateCheckpoint(
  artifact: TeraProjectionArtifact,
  checkpoint: AceCheckpointIdentity,
): void {
  if (!artifact.modelBinding) {
    throw new Error('vortex gate: artifact has no modelBinding; refusing to run an unbound trained head.');
  }
  assertAceModelCompatibility(artifact.modelBinding, checkpoint);
}
