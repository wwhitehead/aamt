// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { verifyReceipt } from '@aamt/receipts';
import {
  CognitiveMyelinationEngine,
  detectOduRoutingVoid,
  runLayerSkipSelfSpecMoeCascade,
  synthesizeAutopoieticNeuroSymbolicOrgan,
} from '../src';

describe('Batch 2 Yare Unlocks (#7 Zero-VRAM Self-Spec MoE, #9 Autopoietic Odu Organ, #11 Cognitive Myelination)', () => {
  it('#7 runs lossless Zero-VRAM Layer-Skip Self-Speculative MoE burst with bonus token & >2× speedup', () => {
    const probs = Float32Array.from([0.05, 0.85, 0.05, 0.05]);
    const res = runLayerSkipSelfSpecMoeCascade([10, 11], {
      draftK: 5,
      draftLayers: 12,
      totalLayers: 32,
      draftStep: () => ({ tokenId: 1, probs }),
      verifyBatchFullMoe: () => [probs, probs, probs, probs, probs, probs],
      batchedVerifyCostRatio: 1.15,
      aneOverlapFactor: 1.2,
    });

    expect(res.extraVramBytes).toBe(0);
    expect(res.extraKvCacheBytes).toBe(0);
    expect(res.acceptedDraftCount).toBe(5);
    expect(res.emittedBonusToken).toBe(true);
    expect(res.committedTokens).toHaveLength(6);
    expect(res.effectiveSpeedup).toBeGreaterThan(2.0);
  });

  it('#9 detects an uncovered Odu routing void and synthesizes an 8-gate verified tri-compiled YARB+WASM+ANE organ', async () => {
    const voidReport = detectOduRoutingVoid(
      { harmonicEnergyRatio: 0.22, curlEnergyRatio: 0.15 },
      [[0.92, 0.14, 0.84, 0.21]],
      new Set<number>([0, 1, 2]),
    );
    expect(voidReport.voidDetected).toBe(true);
    expect(voidReport.primaryVoidCell).not.toBeNull();

    const organ = await synthesizeAutopoieticNeuroSymbolicOrgan({
      seedKnownTeras: [[0.5, 0.5, 0.5, 0.5]],
      voidObservations: [[0.92, 0.14, 0.84, 0.21]],
    });

    expect(organ.evolution.evolved).toBe(true);
    expect(organ.triCompiledTargets.yarbInstructionCount).toBeGreaterThan(0);
    expect(organ.triCompiledTargets.wasmByteLength).toBeGreaterThan(0);
    expect(organ.triCompiledTargets.aneMilCharLength).toBeGreaterThan(0);
    expect(organ.evolution.driftReduction.contractiveRatio).toBeLessThan(0.75);
    const verified = await verifyReceipt(
      organ.evolution.evolutionReceipt,
      organ.evolution.receiptPublicKey,
    );
    expect(verified.ok).toBe(true);
    expect(verified.signatureValid).toBe(true);
  });

  it('#11 (THE INSANE UNLOCK) crystallizes a recurring neural loop into a 0-ULP Phase-0 reflex burning 0 LLM tokens while falling back safely on OOD inputs', async () => {
    const engine = new CognitiveMyelinationEngine();
    const loopId = 'library_audit_routing';

    // Observe 5 low-variance, curl-free neural executions (~8,000 ms each on 27B MoE)
    const trainingInputs: readonly [number, number, number, number][] = [
      [0.72, 0.62, 0.58, 0.64],
      [0.74, 0.60, 0.60, 0.65],
      [0.70, 0.63, 0.57, 0.63],
      [0.73, 0.61, 0.59, 0.66],
      [0.71, 0.62, 0.58, 0.64],
    ];
    for (const inp of trainingInputs) {
      engine.observeNeuralTrajectory(loopId, {
        inputTera: inp,
        outputTera: [0.84, 0.74, 0.72, 0.76],
        mirrorOutputTera: [0.83, 0.74, 0.71, 0.76],
        hodgeGradientPurity: 0.96,
        neuralLatencyMs: 8000,
      });
    }

    const crystal = await engine.attemptCrystallization(loopId);
    expect(crystal.crystallized).toBe(true);
    expect(crystal.circuit).not.toBeNull();
    expect(crystal.circuit!.yarbBytes.byteLength).toBeGreaterThan(0);
    expect(crystal.circuit!.wasmBytes.byteLength).toBeGreaterThan(0);
    expect(crystal.circuit!.aneProgram.aneProgram.mil.length).toBeGreaterThan(0);

    // 1. Inside trust region -> Phase-0 0-ULP reflex fires, 0 LLM tokens burned, massive speedup!
    let fallbackCalled = false;
    const inDist = engine.dispatchWithMyelination(loopId, [0.72, 0.61, 0.59, 0.64], () => {
      fallbackCalled = true;
      return { outputTera: [0.5, 0.5, 0.5, 0.5], tokensBurned: 450 };
    });
    expect(fallbackCalled).toBe(false);
    expect(inDist.mode).toBe('myelinated-0ulp-circuit');
    expect(inDist.llmTokensBurned).toBe(0);
    expect(inDist.estimatedSpeedupVsNeural).toBeGreaterThan(100);
    expect(inDist.proofReceipt).not.toBeNull();

    // 2. Outside trust region (novel edge case) -> instantaneously wakes full neural MoE!
    const ood = engine.dispatchWithMyelination(loopId, [0.12, 0.15, 0.91, 0.18], () => {
      fallbackCalled = true;
      return { outputTera: [0.22, 0.25, 0.85, 0.24], tokensBurned: 512 };
    });
    expect(fallbackCalled).toBe(true);
    expect(ood.mode).toBe('neural-moe-fallback');
    expect(ood.llmTokensBurned).toBe(512);
  });
});
