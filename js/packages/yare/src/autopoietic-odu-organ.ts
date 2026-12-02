// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Batch 2 Unlock #9: Autopoietic Odu-Void Organ Genesis
 * (`@aamt/yare/src/autopoietic-odu-organ.ts`).
 *
 * Bridges Batch 1's Hodge routing void detector with `autopoietic-capsule.ts` and
 * `self-distilling-experts.ts` so that whenever the live MoE encounters an uncovered 256-Odu
 * blind spot with elevated harmonic/curl residual:
 *
 *   1. Detects the exact uncovered Odu cell `o*` via `detectOduRoutingVoid`.
 *   2. Calls `evolveAutopoieticCapsule` to synthesize a conservation-preserving restorative
 *      anchor `a* ∈ Σ_κ`, pass all 8 formal `admit()` gates, tri-compile simultaneously to
 *      `YARB` Vortex-VM bytecode + 9-lane SIMD WASM + `<ios16>` ANE MIL, append to `.aamt`,
 *      and seal provenance with an Ed25519 receipt.
 *   3. Optionally synthesizes and binds a paired closed-form rank-r `.nvfm` neural residual shard
 *      for that exact Odu cell — producing a unified `AutopoieticNeuroSymbolicOrgan`.
 */
import type { Sha384 } from '@aamt/container';
import { makeReg, oduIndex, REFERENCE_TRANSCENDENTALS, type OduIndex, type Tera } from '@aamt/vortex-vm';
import type { AceModelBinding } from './ace-model';
import {
  createSeedSkillCapsule,
  evolveAutopoieticCapsule,
  type AutopoieticEvolutionResult,
} from './autopoietic-capsule';
import {
  synthesizeDistilledShard,
  type BornNavFieldShard,
  type CascadeEscalationSample,
} from './self-distilling-experts';

export interface HodgeVoidTelemetry {
  /** Fraction of nav-field routing flow trapped in harmonic holes (`||h||² / ||F||²`). */
  readonly harmonicEnergyRatio: number;
  /** Fraction of nav-field routing flow trapped in rotational curl loops (`||curl||² / ||F||²`). */
  readonly curlEnergyRatio: number;
}

export interface OduRoutingVoidReport {
  readonly voidDetected: boolean;
  readonly uncoveredOduCells: readonly OduIndex[];
  readonly primaryVoidCell: OduIndex | null;
  readonly primaryVoidTera: Tera | null;
  readonly nonGradientResidual: number;
  readonly reason: string;
}

export interface AutopoieticNeuroSymbolicOrgan {
  readonly organId: string;
  readonly targetOduCell: OduIndex;
  readonly evolution: AutopoieticEvolutionResult;
  readonly pairedNeuralShard: BornNavFieldShard | null;
  readonly triCompiledTargets: {
    readonly yarbInstructionCount: number;
    readonly wasmByteLength: number;
    readonly aneMilCharLength: number;
  };
  readonly sealedContainerIdHex: string;
}

/**
 * Inspect live Hodge non-gradient residual + observed TERA coordinates against covered 256-Odu cells
 * to detect a genuine routing blind spot warranting autopoietic organ genesis.
 */
export function detectOduRoutingVoid(
  hodge: HodgeVoidTelemetry,
  observedTeras: readonly Tera[],
  coveredOduCells: ReadonlySet<number>,
  options: {
    readonly nonGradientThreshold?: number;
  } = {},
): OduRoutingVoidReport {
  const nonGradientResidual = Math.max(0, hodge.harmonicEnergyRatio + hodge.curlEnergyRatio);
  const threshold = options.nonGradientThreshold ?? 0.2;

  const uncovered: OduIndex[] = [];
  const seen = new Set<number>();
  let primaryVoidTera: Tera | null = null;

  for (const tera of observedTeras) {
    const reg = makeReg(tera, REFERENCE_TRANSCENDENTALS);
    const cell = oduIndex(reg);
    if (!coveredOduCells.has(cell) && !seen.has(cell)) {
      seen.add(cell);
      uncovered.push(cell);
      if (!primaryVoidTera) primaryVoidTera = tera;
    }
  }

  const voidDetected = uncovered.length > 0 && nonGradientResidual >= threshold;
  const primaryVoidCell = uncovered[0] ?? null;

  return {
    voidDetected,
    uncoveredOduCells: uncovered,
    primaryVoidCell,
    primaryVoidTera,
    nonGradientResidual,
    reason: voidDetected
      ? `Detected ${uncovered.length} uncovered Odu cell(s) (primary=${primaryVoidCell}) with Hodge non-gradient residual ${nonGradientResidual.toFixed(3)} >= ${threshold}.`
      : uncovered.length === 0
        ? 'All observed trajectories reside inside covered Odu cells.'
        : `Non-gradient residual ${nonGradientResidual.toFixed(3)} below genesis threshold ${threshold}.`,
  };
}

/**
 * Autonomously synthesize, 8-gate formally verify, tri-compile (`YARB` + 9-lane WASM + `<ios16>` ANE MIL),
 * Ed25519-seal into `.aamt`, and optionally bind a paired closed-form `.nvfm` neural shard for an
 * uncovered Odu routing blind spot.
 */
export async function synthesizeAutopoieticNeuroSymbolicOrgan(options: {
  readonly parentContainerBytes?: Uint8Array;
  readonly seedKnownTeras?: readonly Tera[];
  readonly voidObservations: readonly Tera[];
  readonly neuralCalibrationSamples?: readonly CascadeEscalationSample[];
  readonly modelBinding?: AceModelBinding;
  readonly layer?: number;
  readonly rank?: number;
  readonly stepBlendT?: number;
  readonly keyPair?: CryptoKeyPair;
  readonly sha384?: Sha384;
}): Promise<AutopoieticNeuroSymbolicOrgan> {
  if (options.voidObservations.length === 0) {
    throw new Error('autopoietic-odu-organ: voidObservations must contain at least one TERA state.');
  }

  const containerBytes =
    options.parentContainerBytes ??
    createSeedSkillCapsule(
      (options.seedKnownTeras ?? [[0.5, 0.5, 0.5, 0.5]]).map((t) =>
        makeReg(t, REFERENCE_TRANSCENDENTALS),
      ),
      options.sha384,
    );

  const observations = options.voidObservations.map((t, idx) => ({
    state: makeReg(t, REFERENCE_TRANSCENDENTALS),
    stepIndex: idx,
  }));

  const evolution = await evolveAutopoieticCapsule({
    containerBytes,
    observations,
    stepBlendT: options.stepBlendT ?? 0.5,
    keyPair: options.keyPair,
    sha384: options.sha384,
  });

  let pairedNeuralShard: BornNavFieldShard | null = null;
  if (
    options.neuralCalibrationSamples &&
    options.neuralCalibrationSamples.length > 0 &&
    options.modelBinding
  ) {
    pairedNeuralShard = synthesizeDistilledShard(options.neuralCalibrationSamples, {
      shardId: `organ-odu-${evolution.targetOduCell}-shard`,
      modelBinding: options.modelBinding,
      layer: options.layer ?? 0,
      rank: options.rank ?? 4,
    });
  }

  return {
    organId: `autopoietic-organ-odu-${evolution.targetOduCell}`,
    targetOduCell: evolution.targetOduCell,
    evolution,
    pairedNeuralShard,
    triCompiledTargets: {
      yarbInstructionCount: evolution.compiledFn.program.words.length,
      wasmByteLength: evolution.wasmBinary.byteLength,
      aneMilCharLength: evolution.aneProgram.aneProgram.mil.length,
    },
    sealedContainerIdHex: evolution.childContainerIdHex,
  };
}
