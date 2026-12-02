// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  EscalationDistillationCollector,
  synthesizeDistilledShard,
} from '../src/self-distilling-experts';
import { executeSplitPlaneMoeLayer } from '../src/split-plane-moe';
import { runDialecticalTreeSpeculation } from '../src/dialectical-tree-speculation';
import type { AceModelBinding } from '../src/ace-model';
import type { NavFieldMindOperatorLike } from '../src/navfield-ace-bridge';
import { compile as compileYare } from '../src/compile';
import { trainClosedFormLoraLayer } from '../src/ace-riemannian-trainer';
import { verifyVortexAneParity } from '../src/vortex-to-ane';
import { makeReg } from '@aamt/vortex-vm';

const TEST_BINDING: AceModelBinding = {
  model: 'InnerSight-2-4B',
  architecture: 'qwen3_5_hybrid',
  hiddenDim: 32,
  vocabSize: 64,
  tensorManifestSha256: 'a'.repeat(64),
};

describe('Unlock #1: Zero-Backprop Online Self-Distillation (27B -> 4B .nvfm Shard Birth)', () => {
  it('absorbs a 27B linear residual correction into a rank-4 ANE MIL shard in closed form (>95% error cut)', () => {
    const D = 32;
    // Ground-truth rank-2 teacher correction operator W_true = U_t * D_t
    const Ut = Float32Array.from({ length: D * 2 }, (_, i) => Math.sin(i * 0.41) * 0.5);
    const Dt = Float32Array.from({ length: 2 * D }, (_, i) => Math.cos(i * 0.27) * 0.5);

    const collector = new EscalationDistillationCollector({
      modelBinding: TEST_BINDING,
      layer: 12,
      rank: 8,
      minSamples: 6,
      clusterFrRadius: 0.5,
      ridgeLambda: 1e-5,
    });

    let born = null;
    for (let n = 0; n < 6; n++) {
      const h = Float32Array.from({ length: D }, (_, c) => Math.sin((n + 1) * (c + 1) * 0.23));
      const mid0 = h.reduce((s, v, c) => s + v * Dt[c]!, 0);
      const mid1 = h.reduce((s, v, c) => s + v * Dt[D + c]!, 0);
      const delta = Float32Array.from({ length: D }, (_, d) => Ut[d * 2]! * mid0 + Ut[d * 2 + 1]! * mid1);
      born = collector.record({
        hidden4B: h,
        targetDelta27B: delta,
        tera: [0.82, 0.22, 0.85, 0.74],
        signature: Float32Array.from({ length: 16 }, (_, i) => (i === 0 ? 1 : 0)),
        reason: 'holonomy_wall',
      });
    }

    expect(born).not.toBeNull();
    expect(born!.errorReductionRatio).toBeGreaterThan(0.95);
    expect(born!.aneProgram.mil).toContain('conv(');
    expect(born!.sampleCount).toBe(6);

    // Direct synthesis check
    const direct = synthesizeDistilledShard(
      [
        {
          hidden4B: Float32Array.from({ length: D }, (_, i) => (i === 0 ? 1 : 0)),
          targetDelta27B: Float32Array.from({ length: D }, (_, i) => (i === 1 ? 2 : 0)),
          tera: [0.5, 0.5, 0.5, 0.5],
          signature: new Float32Array(8),
        },
      ],
      { shardId: 'direct-1', modelBinding: TEST_BINDING, layer: 4, rank: 8 },
    );
    expect(direct.errorReductionRatio).toBeGreaterThan(0.9);
  });
});

describe('Unlock #2: Dual-Silicon Split-Plane MoE Scheduler (WebGPU Trunk || ANE Minds)', () => {
  it('overlaps WebGPU trunk and ANE Mind dispatches concurrently and sums exact residuals', async () => {
    const D = 16;
    const x = Float32Array.from({ length: D }, (_, i) => (i + 1) * 0.1);
    const mindA: NavFieldMindOperatorLike = {
      mindId: 'mind-A',
      hiddenDim: D,
      fusedRank: 8,
      shardCount: 3,
      fusedDown: Float32Array.from({ length: 8 * D }, (_, i) => (i % 5 === 0 ? 0.2 : 0)),
      fusedUp: Float32Array.from({ length: D * 8 }, (_, i) => (i % 3 === 0 ? 0.25 : 0)),
    };

    const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));
    const res = await executeSplitPlaneMoeLayer({
      inputActivation: x,
      brainstorm: {
        mode: 'harmonic-consensus',
        branches: [{ mindId: 'mind-A', weight: 1, holonomyBridges: 0 }],
        maxTension: 0.05,
        hasUnresolvedHolonomy: false,
      },
      mindOperators: new Map([['mind-A', mindA]]),
      bucket: 64,
      runWebGpuTrunk: async (inp) => {
        await delay(30);
        return Float32Array.from(inp, (v) => v * 2);
      },
      runAneMind: async (_prog, inp) => {
        await delay(25);
        return Float32Array.from(inp, () => 0.5);
      },
    });

    // Wall-clock time overlaps both planes (~30ms instead of 55ms sequential!)
    expect(res.telemetry.overlappedMs).toBeGreaterThan(10);
    expect(res.telemetry.activeAnePrograms).toBe(1);
    expect(res.combinedOutput[0]).toBeCloseTo(x[0]! * 2 + 0.5, 5);
  });
});

describe('Unlock #6: Multi-Mind Speculative Dialectical Draft Trees', () => {
  it('verifies opposing Mind branches in ONE target pass and arbitrates via Pareto-Ether Ma-at', () => {
    const bucket = 64;
    const vocabSize = 16;
    // Target model agrees with Mind B (tokens [5, 6, 7]) AND Mind A (tokens [2, 3]) at their parent slots!
    // Mind A is slots 1 (parent 0, tok 2) -> 2 (parent 1, tok 3)
    // Mind B is slots 3 (parent 0, tok 5) -> 4 (parent 3, tok 6) -> 5 (parent 4, tok 7)
    // Suppose target prefers tok 5 at slot 0, tok 6 at slot 3, tok 7 at slot 4 -> Mind B gets 3/3 accepted!
    // Channel-first `[vocabSize, bucket]` layout matching `verifySpeculativeDraftTree`
    const targetLogits = new Float32Array(vocabSize * bucket).fill(-5);
    targetLogits[5 * bucket + 0] = 8.0; // root -> 5 (Mind B wins slot 0)
    targetLogits[6 * bucket + 3] = 8.0; // slot 3 -> 6
    targetLogits[7 * bucket + 4] = 8.0; // slot 4 -> 7
    targetLogits[9 * bucket + 5] = 8.0; // bonus token 9

    const result = runDialecticalTreeSpeculation({
      bucket,
      rootTokenId: 1,
      rootTera: [0.6, 0.6, 0.6, 0.6],
      vocabSize,
      targetLogits,
      hypotheses: [
        {
          mindId: 'mind-recursive',
          tokenIds: [2, 3],
          draftLogits: [4, 4],
          stepTeras: [
            [0.65, 0.55, 0.7, 0.6],
            [0.68, 0.52, 0.72, 0.6],
          ],
          maatAlignment: 0.85,
          mindWeight: 0.5,
        },
        {
          mindId: 'mind-dp',
          tokenIds: [5, 6, 7],
          draftLogits: [4.5, 4.5, 4.5],
          stepTeras: [
            [0.62, 0.62, 0.68, 0.64],
            [0.64, 0.64, 0.7, 0.66],
            [0.66, 0.66, 0.72, 0.68],
          ],
          maatAlignment: 0.92,
          mindWeight: 0.5,
        },
      ],
    });

    expect(result.singlePassTokensVerified).toBe(5);
    expect(result.winningMindId).toBe('mind-dp');
    expect(result.winningTokens).toEqual([5, 6, 7]);
    expect(result.bonusTokenId).toBe(9);
  });

  it('prevents slot cross-contamination after geodesic pruning and emits winner-specific bonusTokenId', () => {
    const bucket = 64;
    const vocabSize = 16;
    // Mind A jumps far in TERA (> maxStepFrDistance) so it is pruned in buildGeodesicDraftTree;
    // Mind B survives and shifts to slot 1 -> slot 2!
    const targetLogits = new Float32Array(vocabSize * bucket).fill(-5);
    targetLogits[5 * bucket + 0] = 8.0; // root slot 0 -> token 5 (Mind B step 0, placed at slot 1)
    targetLogits[6 * bucket + 1] = 8.0; // Mind B step 0 (slot 1) -> token 6 (Mind B step 1, placed at slot 2)
    targetLogits[11 * bucket + 2] = 8.0; // bonus token 11 at Mind B's terminal slot 2

    const result = runDialecticalTreeSpeculation({
      bucket,
      rootTokenId: 1,
      rootTera: [0.5, 0.5, 0.5, 0.5],
      vocabSize,
      targetLogits,
      maxStepFrDistance: 0.4,
      hypotheses: [
        {
          mindId: 'mind-pruned',
          tokenIds: [2, 3],
          draftLogits: [4, 4],
          stepTeras: [
            [0.99, 0.01, 0.99, 0.01], // pruned by FR budget (> 0.4)
            [0.99, 0.01, 0.99, 0.01],
          ],
          maatAlignment: 0.9,
          mindWeight: 0.5,
        },
        {
          mindId: 'mind-survivor',
          tokenIds: [5, 6],
          draftLogits: [4.5, 4.5],
          stepTeras: [
            [0.52, 0.52, 0.52, 0.52],
            [0.54, 0.54, 0.54, 0.54],
          ],
          maatAlignment: 0.92,
          mindWeight: 0.5,
        },
      ],
    });

    expect(result.tree.prunedCount).toBe(2);
    expect(result.winningMindId).toBe('mind-survivor');
    expect(result.winningTokens).toEqual([5, 6]);
    expect(result.bonusTokenId).toBe(11);
  });

  it('trains closed-form LoRA at hiddenDim=256 in O(C*N^2 + N^3) without C x C blowup', () => {
    const D = 256;
    const binding: AceModelBinding = { ...TEST_BINDING, hiddenDim: D };
    const samples = Array.from({ length: 4 }, (_, n) => {
      const hidden = Float32Array.from({ length: D }, (_, c) => Math.sin((n + 1) * (c + 1) * 0.13));
      const targetDelta = Float32Array.from({ length: D }, (_, c) => hidden[c]! * 0.5 + (c % 2 === 0 ? 0.1 : -0.1));
      return { hidden, targetDelta };
    });
    const res = trainClosedFormLoraLayer({ modelBinding: binding, layer: 1, rank: 8, samples });
    expect(res.metrics.relativeFrobeniusError).toBeLessThan(1e-3);
    expect(res.metrics.singularValues).toHaveLength(8);
  });

  it('lowers unary coherence(a) and clamped diverge(d) to ANE MIL matching Vortex-VM within fp16 tolerance', () => {
    const src = [
      'module m',
      'lens technical = (thought, energy, resonance, action)',
      'fn coh(a: tera<technical>) -> f32 { return coherence(a) }',
      'fn div(d: duplex<lead: technical, mirror: technical>) -> f32 { return diverge(d) }',
    ].join('\n');
    const compiled = compileYare(src);
    if (!compiled.ok) throw new Error(JSON.stringify(compiled.diagnostics));
    expect(compiled.ok).toBe(true);
    if (!compiled.ok) return;
    const cohFn = compiled.module.functions.find((f) => f.name === 'coh')!;
    const divFn = compiled.module.functions.find((f) => f.name === 'div')!;
    const regs = [
      makeReg([0.5, 0.5, 0.5, 0.5]),
      makeReg([0.85, 0.25, 0.75, 0.9]),
      makeReg([0.99, 0.01, 0.99, 0.01]),
    ];
    const mirrors = [
      makeReg([0.5, 0.5, 0.5, 0.5]),
      makeReg([0.15, 0.25, 0.75, 0.9]),
      makeReg([0.01, 0.99, 0.01, 0.99]),
    ];
    const cohParity = verifyVortexAneParity(cohFn, [regs], 64);
    expect(cohParity.withinFp16Tolerance).toBe(true);
    expect(cohParity.sampleOutputs.aneFirst as number).toBeLessThan(0.05);

    const divParity = verifyVortexAneParity(divFn, [regs, mirrors], 64);
    expect(divParity.withinFp16Tolerance).toBe(true);
    expect(divParity.sampleOutputs.aneFirst as number).toBeGreaterThanOrEqual(0);
    expect(divParity.sampleOutputs.aneFirst as number).toBeLessThanOrEqual(1);
  });
});
