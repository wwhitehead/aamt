// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Unlock #1: Zero-Backprop Online Self-Distillation (27B Master -> 4B `.nvfm` Shard Birth)
 * (`@aamt/yare`).
 *
 * Whenever `InnerSight-2-4B` escalates to `BeyondSight Flow 2 (27B)` at a holonomy wall or
 * entropy spike, the runtime already has the exact paired tensors `(hidden4B, delta27B)` at
 * the escalated tokens. Instead of discarding that supervision after the turn:
 *
 * 1. `EscalationDistillationCollector` buffers escalation pairs by Fisher–Rao neighborhood.
 * 2. When a neighborhood accumulates `minSamples`, `synthesizeDistilledShard` calls
 *    `trainClosedFormLoraLayer` (`ace-riemannian-trainer.ts`) — solving the exact dual
 *    `N × N` ridge operator + thin-QR Jacobi SVD in milliseconds with **zero SGD / backprop**.
 * 3. Emits a ready-to-mount `.nvfm` shard descriptor (centroid TERA, quantized signature,
 *    `(down, up)` rank-`r` factors, and compiled `<ios16>` ANE MIL `AceDenseProgram`) so the
 *    4B apprentice permanently absorbs the 27B lesson at 40+ tok/s.
 */
import { frDist, makeReg, REFERENCE_TRANSCENDENTALS, type Tera } from '@aamt/vortex-vm';
import type { AceBucket, AceDenseProgram } from './ace';
import type { LoraBankArtifact, LoraBankLayer } from './ace-lora';
import type { AceModelBinding } from './ace-model';
import { trainClosedFormLoraLayer, type LoraCalibrationSample } from './ace-riemannian-trainer';

export interface CascadeEscalationSample {
  /** 4B hidden state at the escalated token (`length === hiddenDim`). */
  readonly hidden4B: Float32Array;
  /** Target residual correction `y_27B_projected - y_4B` (`length === hiddenDim`). */
  readonly targetDelta27B: Float32Array;
  /** Query 4D TERA coordinate where escalation occurred. */
  readonly tera: Tera;
  /** Fine subspace signature for Stage-2 Nav-Field directory indexing. */
  readonly signature: Float32Array;
  /** Optional domain tag or escalation trigger reason (e.g. `holonomy_wall`, `high_entropy`). */
  readonly reason?: string;
}

export interface BornNavFieldShard {
  readonly shardId: string;
  readonly layer: number;
  readonly rank: number;
  readonly hiddenDim: number;
  readonly centroidTera: Tera;
  readonly meanSignature: Float32Array;
  readonly sampleCount: number;
  readonly artifact: LoraBankArtifact;
  readonly layerEntry: LoraBankLayer;
  readonly aneProgram: AceDenseProgram;
  /** Baseline residual L2 error before distillation vs after applying the born shard. */
  readonly errorBefore: number;
  readonly errorAfter: number;
  readonly errorReductionRatio: number;
  readonly retainedSpectralEnergy: number;
}

export interface DistillationClusterOptions {
  readonly modelBinding: AceModelBinding;
  readonly layer: number;
  readonly rank: number;
  readonly bucket?: AceBucket;
  readonly clusterFrRadius?: number;
  readonly minSamples?: number;
  readonly ridgeLambda?: number;
}

function meanTera(items: readonly CascadeEscalationSample[]): Tera {
  let t0 = 0;
  let t1 = 0;
  let t2 = 0;
  let t3 = 0;
  for (const s of items) {
    t0 += s.tera[0];
    t1 += s.tera[1];
    t2 += s.tera[2];
    t3 += s.tera[3];
  }
  const inv = 1 / Math.max(1, items.length);
  return [t0 * inv, t1 * inv, t2 * inv, t3 * inv];
}

function meanUnitSignature(items: readonly CascadeEscalationSample[]): Float32Array {
  const dim = items[0]?.signature.length ?? 0;
  const out = new Float32Array(dim);
  for (const s of items) {
    for (let i = 0; i < dim; i++) out[i] = out[i]! + (s.signature[i] ?? 0);
  }
  let n2 = 0;
  for (let i = 0; i < dim; i++) n2 += out[i]! * out[i]!;
  if (n2 > 1e-18) {
    const inv = 1 / Math.sqrt(n2);
    for (let i = 0; i < dim; i++) out[i] = out[i]! * inv;
  }
  return out;
}

function evalLoraError(
  samples: readonly LoraCalibrationSample[],
  layer: LoraBankLayer,
  hiddenDim: number,
  rank: number,
  scale: number,
): { before: number; after: number } {
  let errBefore2 = 0;
  let errAfter2 = 0;
  const mid = new Float64Array(rank);

  for (const s of samples) {
    for (let r = 0; r < rank; r++) {
      let acc = 0;
      const off = r * hiddenDim;
      for (let c = 0; c < hiddenDim; c++) acc += (layer.down[off + c] ?? 0) * (s.hidden[c] ?? 0);
      mid[r] = acc * scale;
    }
    for (let d = 0; d < hiddenDim; d++) {
      let pred = 0;
      const uOff = d * rank;
      for (let r = 0; r < rank; r++) pred += (layer.up[uOff + r] ?? 0) * mid[r]!;
      const target = s.targetDelta[d] ?? 0;
      errBefore2 += target * target;
      const diff = target - pred;
      errAfter2 += diff * diff;
    }
  }
  return { before: Math.sqrt(errBefore2), after: Math.sqrt(errAfter2) };
}

/**
 * Directly synthesize a `.nvfm`-ready LoRA shard + compiled `<ios16>` ANE MIL program
 * from a batch of 4B -> 27B cascade escalations in closed form (zero backprop).
 */
export function synthesizeDistilledShard(
  samples: readonly CascadeEscalationSample[],
  options: {
    readonly shardId: string;
    readonly modelBinding: AceModelBinding;
    readonly layer: number;
    readonly rank: number;
    readonly bucket?: AceBucket;
    readonly ridgeLambda?: number;
  },
): BornNavFieldShard {
  if (samples.length === 0) {
    throw new Error('synthesizeDistilledShard: at least one escalation sample is required.');
  }
  const calSamples: LoraCalibrationSample[] = samples.map((s) => ({
    hidden: s.hidden4B,
    targetDelta: s.targetDelta27B,
  }));

  const trained = trainClosedFormLoraLayer({
    modelBinding: options.modelBinding,
    layer: options.layer,
    rank: options.rank,
    samples: calSamples,
    ridgeLambda: options.ridgeLambda ?? 1e-3,
    bucket: options.bucket ?? 64,
  });

  const errs = evalLoraError(
    calSamples,
    trained.layerEntry,
    options.modelBinding.hiddenDim,
    trained.artifact.rank,
    trained.artifact.scale,
  );
  const errorReductionRatio = errs.before > 1e-12 ? Math.max(0, 1 - errs.after / errs.before) : 1;

  return {
    shardId: options.shardId,
    layer: options.layer,
    rank: trained.artifact.rank,
    hiddenDim: options.modelBinding.hiddenDim,
    centroidTera: meanTera(samples),
    meanSignature: meanUnitSignature(samples),
    sampleCount: samples.length,
    artifact: trained.artifact,
    layerEntry: trained.layerEntry,
    aneProgram: trained.program,
    errorBefore: errs.before,
    errorAfter: errs.after,
    errorReductionRatio,
    retainedSpectralEnergy: trained.metrics.retainedSpectralEnergy,
  };
}

/**
 * Stateful online collector that groups 4B -> 27B cascade escalations by Fisher–Rao neighborhood
 * and automatically births new `.nvfm` micro-experts whenever a neighborhood hits `minSamples`.
 */
export class EscalationDistillationCollector {
  private readonly clusters: Array<{ anchor: Tera; samples: CascadeEscalationSample[] }> = [];
  private seq = 0;

  constructor(private readonly opts: DistillationClusterOptions) {}

  get bufferedClusterCount(): number {
    return this.clusters.length;
  }

  /** Record one escalated token pair; returns a newly born `.nvfm` shard if its cluster matured. */
  record(sample: CascadeEscalationSample): BornNavFieldShard | null {
    const radius = this.opts.clusterFrRadius ?? 0.45;
    const minSamples = this.opts.minSamples ?? 4;
    const sampleReg = makeReg(sample.tera, REFERENCE_TRANSCENDENTALS);

    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < this.clusters.length; i++) {
      const anchorReg = makeReg(this.clusters[i]!.anchor, REFERENCE_TRANSCENDENTALS);
      const d = frDist(sampleReg, anchorReg);
      if (d <= radius && d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }

    if (bestIdx === -1) {
      this.clusters.push({ anchor: sample.tera, samples: [sample] });
      bestIdx = this.clusters.length - 1;
    } else {
      this.clusters[bestIdx]!.samples.push(sample);
    }

    const cluster = this.clusters[bestIdx]!;
    if (cluster.samples.length < minSamples) return null;

    const batch = cluster.samples.splice(0, cluster.samples.length);
    this.clusters.splice(bestIdx, 1);
    const shardId = `distilled-l${this.opts.layer}-${++this.seq}`;

    return synthesizeDistilledShard(batch, {
      shardId,
      modelBinding: this.opts.modelBinding,
      layer: this.opts.layer,
      rank: this.opts.rank,
      bucket: this.opts.bucket,
      ridgeLambda: this.opts.ridgeLambda,
    });
  }
}
