// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { f16BitsToF32 } from '../src/ace';
import type { AceCheckpointIdentity, AceModelBinding } from '../src/ace-model';
import {
  assertPass2LoopCompatibility,
  calibratePass2LoopAdapterAlchemist,
  createZeroInitPass2LoopAdapter,
  evaluatePass2LoopDeltaCpu,
  exportPass2LoopToNvfmShards,
  isPass2LoopZeroGated,
  lowerPass2LoopLayerMil,
  parsePass2LoopAdapterArtifact,
} from '../src/pass2-loop-adapter';
import { runPass1DraftPass2LoopVerifyCascade } from '../src/layer-skip-self-spec-moe';

const MOCK_CHECKPOINT: AceCheckpointIdentity = {
  model: 'Sovereign-Flow-Test-32L',
  architecture: 'qwen3_hybrid',
  hiddenDim: 16,
  vocabSize: 64,
  tensorManifestSha256: 'a'.repeat(64),
};

const MOCK_BINDING: AceModelBinding = {
  model: 'Sovereign-Flow-Test-32L',
  architecture: 'qwen3_hybrid',
  hiddenDim: 16,
  vocabSize: 64,
  tensorManifestSha256: 'a'.repeat(64),
};

describe('Pass-2 Loop Adapter (@aamt/yare)', () => {
  it('constructs zero-initialized Prelude + 2x-Core + Coda adapters for 32L and 78L topologies', () => {
    const adapter32 = createZeroInitPass2LoopAdapter({
      modelBinding: MOCK_BINDING,
      totalLayers: 32,
      coreRange: [8, 23],
      rank: 8,
    });

    expect(adapter32.preludeRange).toEqual([0, 7]);
    expect(adapter32.coreRange).toEqual([8, 23]);
    expect(adapter32.codaRange).toEqual([24, 31]);
    expect(adapter32.effectiveLayerPasses).toBe(48);
    expect(adapter32.layers).toHaveLength(16);
    expect(isPass2LoopZeroGated(adapter32)).toBe(true);
    expect(() => assertPass2LoopCompatibility(adapter32, MOCK_CHECKPOINT)).not.toThrow();

    // Verify JSON round-trip via strict parser
    const parsed = parsePass2LoopAdapterArtifact(JSON.parse(JSON.stringify(adapter32)));
    expect(parsed.effectiveLayerPasses).toBe(48);
    expect(parsed.kvMode).toBe('read-only-pass1');

    // GLM-5.4 style 78-layer (26 Prelude + 28x2 Core + 24 Coda = 106 passes)
    const adapter78 = createZeroInitPass2LoopAdapter({
      modelBinding: MOCK_BINDING,
      totalLayers: 78,
      coreRange: [26, 53],
      rank: 16,
    });
    expect(adapter78.preludeRange).toEqual([0, 25]);
    expect(adapter78.coreRange).toEqual([26, 53]);
    expect(adapter78.codaRange).toEqual([54, 77]);
    expect(adapter78.effectiveLayerPasses).toBe(106);
    expect(adapter78.layers).toHaveLength(28);
  });

  it('guarantees exact zero delta at step 0 and lowers Core layers to <ios16> ANE MIL', () => {
    const base = createZeroInitPass2LoopAdapter({
      modelBinding: MOCK_BINDING,
      totalLayers: 8,
      coreRange: [2, 5],
      rank: 8,
      loraScale: 1.5,
    });

    const seq = 4;
    const C = MOCK_BINDING.hiddenDim;
    const x = new Float32Array(C * seq);
    for (let i = 0; i < x.length; i++) x[i] = Math.sin((i + 1) * 0.31);

    // Step 0 (alphaGate = 0.0, up = 0.0) => exact 0.0 across all channels and spatial positions
    const zeroDelta = evaluatePass2LoopDeltaCpu(base, 2, x, seq);
    for (let i = 0; i < zeroDelta.length; i++) {
      expect(Object.is(zeroDelta[i], 0)).toBe(true);
    }

    const milZero = lowerPass2LoopLayerMil(base, 2, { bucket: 64 });
    expect(milZero.mil).toContain('program(1.0)');
    expect(milZero.mil).toContain('func main<ios16>');
    expect(milZero.mil).toContain('conv(');
    expect(milZero.weights.byteLength).toBeGreaterThan(128);
    expect(new DataView(milZero.weights.buffer, milZero.weights.byteOffset, 128).getUint32(64, true)).toBe(0xdeadbeef);

    // Open gate + non-trivial RMS scale + up weights and verify CPU evaluator and ANE MIL lowering
    const activeLayer = {
      ...base.layers[0]!,
      alphaGate: 0.5,
      preAttnRmsScale: Array.from({ length: C }, (_, c) => 0.8 + 0.03 * c),
      up: Array.from({ length: C * 8 }, (_, idx) => Math.cos((idx + 1) * 0.19) * 0.2),
    };
    const activeAdapter = {
      ...base,
      layers: [activeLayer, ...base.layers.slice(1)],
    };
    expect(isPass2LoopZeroGated(activeAdapter)).toBe(false);

    const activeDelta = evaluatePass2LoopDeltaCpu(activeAdapter, 2, x, seq);
    const maxAbs = activeDelta.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    expect(maxAbs).toBeGreaterThan(1e-3);

    const milActive = lowerPass2LoopLayerMil(activeAdapter, 2, { bucket: 64 });
    expect(milActive.inputChannels).toBe(C);
    expect(milActive.outputChannels).toBe(C);
    expect(milActive.bucket).toBe(64);

    // Verify serialized fp16 weight.bin chunks (W0 at 64+64=128, W1 at 384+64=448) reproduce evaluatePass2LoopDeltaCpu
    const wView = new DataView(milActive.weights.buffer, milActive.weights.byteOffset, milActive.weights.byteLength);
    const w0Off = wView.getUint32(64 + 16, true);
    const chunk1At = 64 + 64 + 8 * C * 2;
    const w1Off = wView.getUint32(chunk1At + 16, true);
    for (let s = 0; s < seq; s++) {
      const mid = new Float32Array(8);
      for (let r = 0; r < 8; r++) {
        let acc = 0;
        for (let c = 0; c < C; c++) {
          const w0 = f16BitsToF32(wView.getUint16(w0Off + (r * C + c) * 2, true));
          acc += w0 * x[c * seq + s]!;
        }
        mid[r] = acc;
      }
      for (let outC = 0; outC < C; outC++) {
        let acc = 0;
        for (let r = 0; r < 8; r++) {
          const w1 = f16BitsToF32(wView.getUint16(w1Off + (outC * 8 + r) * 2, true));
          acc += w1 * mid[r]!;
        }
        expect(Math.abs(acc - activeDelta[outC * seq + s]!)).toBeLessThan(2e-3);
      }
    }

    const shards = exportPass2LoopToNvfmShards(activeAdapter);
    expect(shards).toHaveLength(4);
    expect(shards[0]?.shardId).toBe('pass2_loop_L2');
    expect(shards[0]?.alphaGate).toBe(0.5);
  });

  it('calibrates RMS shift + SVD LoRA + non-negative alphaGate with provably monotonic error reduction', () => {
    const C = 16;
    const base = createZeroInitPass2LoopAdapter({
      modelBinding: MOCK_BINDING,
      totalLayers: 8,
      coreRange: [2, 3],
      rank: 8,
      loraScale: 1.0,
    });

    // Construct synthetic Pass-1 vs Pass-2 distribution shift (2x channel stretch on even channels,
    // 0.5x on odd channels) and a structured rank-3 target residual correction for layer 2.
    const N = 24;
    const pass1Norm: number[][] = [];
    const pass2Norm: number[][] = [];
    const targetDeltas: number[][] = [];

    const basisU = Array.from({ length: 3 }, (_, k) =>
      Array.from({ length: C }, (__, r) => Math.sin((k + 1) * (r + 0.5) * 0.4) * 0.4),
    );
    const basisV = Array.from({ length: 3 }, (_, k) =>
      Array.from({ length: C }, (__, c) => Math.cos((k + 1) * (c + 0.5) * 0.35) * 0.4),
    );

    for (let i = 0; i < N; i++) {
      const p1 = Array.from({ length: C }, (_, c) => Math.sin((i + 1) * (c + 1) * 0.23));
      // Pass-2 entry from coreEnd has distorted per-channel variance relative to Pass 1
      const p2 = p1.map((v, c) => (c % 2 === 0 ? v * 2.0 : v * 0.5));
      pass1Norm.push(p1);
      pass2Norm.push(p2);

      // True target delta is generated from the RMS-aligned representation (= p1)
      const dy = new Array<number>(C).fill(0);
      for (let k = 0; k < 3; k++) {
        let proj = 0;
        for (let c = 0; c < C; c++) proj += basisV[k]![c]! * p1[c]!;
        for (let r = 0; r < C; r++) dy[r]! += basisU[k]![r]! * proj;
      }
      targetDeltas.push(dy);
    }

    // Layer 3 receives pure zero target deltas => alphaGate must stay 0.0 (no harm)
    const zeroTargets = Array.from({ length: N }, () => new Array<number>(C).fill(0));

    const calibrated = calibratePass2LoopAdapterAlchemist(base, [
      {
        layer: 2,
        pass1NormActivations: pass1Norm,
        pass2NormActivations: pass2Norm,
        targetResidualDeltas: targetDeltas,
      },
      {
        layer: 3,
        pass1NormActivations: pass1Norm,
        pass2NormActivations: pass2Norm,
        targetResidualDeltas: zeroTargets,
      },
    ]);

    const m2 = calibrated.perLayerMetrics.find((m) => m.layer === 2)!;
    const m3 = calibrated.perLayerMetrics.find((m) => m.layer === 3)!;

    expect(m2.monotonicImprovement).toBe(true);
    expect(m2.calibratedAlphaGate).toBeGreaterThan(0.8);
    expect(m2.errorAfterSq).toBeLessThan(m2.errorBeforeSq * 0.02);

    // Check recovered preAttnRmsScale compensates the 2.0x / 0.5x shift (-> ~0.5 on even, ~2.0 on odd)
    const l2Spec = calibrated.artifact.layers.find((l) => l.layer === 2)!;
    expect(l2Spec.preAttnRmsScale[0]).toBeCloseTo(0.5, 2);
    expect(l2Spec.preAttnRmsScale[1]).toBeCloseTo(2.0, 2);

    // Zero-signal layer stays closed at alphaGate = 0.0
    expect(m3.monotonicImprovement).toBe(true);
    expect(m3.calibratedAlphaGate).toBe(0);
    expect(m3.errorAfterSq).toBeLessThanOrEqual(m3.errorBeforeSq);
  });

  it('executes lossless self-speculative Pass-1 Draft -> Pass-2 Loop Verify cascade with real wall-clock timing', () => {
    const pDraft = new Float32Array([0.05, 0.8, 0.1, 0.05]);
    const pVerifyMatch = new Float32Array([0.05, 0.82, 0.08, 0.05]);
    const pVerifyDiverge = new Float32Array([0.05, 0.05, 0.85, 0.05]);

    // Case 1: High alignment -> all 3 draft tokens accepted + 1 bonus token = 4 committed tokens
    const resAll = runPass1DraftPass2LoopVerifyCascade([1, 2], {
      draftK: 3,
      baseLayers: 32,
      coreRange: [8, 23],
      draftPass1Step: () => ({ tokenId: 1, probs: pDraft }),
      verifyBatchPass2Loop: () => [pVerifyMatch, pVerifyMatch, pVerifyMatch, pVerifyDiverge],
      random: () => 0.4,
    });

    expect(resAll.acceptedDraftCount).toBe(3);
    expect(resAll.emittedBonusToken).toBe(true);
    expect(resAll.committedTokens).toEqual([1, 1, 1, 2]);
    expect(resAll.effectiveVerifierLayerPasses).toBe(48);
    expect(resAll.extraBaseVramBytes).toBe(0);
    expect(resAll.extraKvCacheBytes).toBe(0);
    expect(resAll.measuredWallClockMs).toBeGreaterThanOrEqual(0);

    // Case 2: Rejection at index 1 -> resamples from exact residual max(0, p_pass2 - q_pass1) -> token 2
    const resReject = runPass1DraftPass2LoopVerifyCascade([1, 2], {
      draftK: 3,
      baseLayers: 32,
      coreRange: [8, 23],
      draftPass1Step: () => ({ tokenId: 1, probs: pDraft }),
      verifyBatchPass2Loop: () => [pVerifyMatch, pVerifyDiverge, pVerifyMatch, pVerifyMatch],
      random: () => 0.5,
    });

    expect(resReject.acceptedDraftCount).toBe(1);
    expect(resReject.rejectedAtIndex).toBe(1);
    expect(resReject.emittedBonusToken).toBe(false);
    expect(resReject.committedTokens).toEqual([1, 2]);
  });
});
