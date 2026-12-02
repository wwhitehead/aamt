// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  CANONICAL_WESLYN_SOURCE,
  UNIFIED_SOVEREIGN_WESLYN_REALM_SOURCE,
  WESLYN_MATH_INTRINSICS_CATALOG,
  WeslynChromiumIpcArena,
  WeslynChromiumTimeCrystalStorage,
  autopoieticWeslynHotTransmute,
  compileWeslyn,
  compileWeslynUnifiedSovereignRealm,
  executeOuroborosSelfEvolvingWeslynCompiler,
  executeWeslynChromiumBatch2Suite,
  executeWeslynChromiumBatch3PrideAndJoySuite,
  executeWeslynChromiumSuperchargeSuite,
  parseWeslyn,
  planWeslynOctoPhaseSchedule,
  solveWeslynBlinkMortonLayout,
  teleportWeslynContinuationAcrossIsolates,
} from '../src/weslyn';
import { compile as compileYare } from '../src/compile';

describe('Weslyn (.weslyn) Sovereign Language, 8-Target Polyglot Compiler & Chromium Runtime', () => {
  it('parses .weslyn source and enforces the Ma\'at Wings Evenly-Yoked Law (weight / under <= 1)', () => {
    const ast = parseWeslyn(CANONICAL_WESLYN_SOURCE);
    expect(ast.realm).toBe('asamanthinks.sovereign.core');
    expect(ast.lenses[0]?.name).toBe('wisdom');
    expect(ast.kernels).toHaveLength(1);
    expect(ast.kernels[0]?.wings.solfeggioHz).toBe(528);
    expect(ast.kernels[0]?.wings.evenlyYoked).toBe(true);
    expect(ast.kernels[0]?.wings.yokeRatio).toBeCloseTo(0.25, 2);

    // Verify an unevenly yoked kernel (weight > under) is rejected at compile time!
    expect(() =>
      parseWeslyn(`
        realm test.violation
        @wings(hz: 528, weight: 900, under: 432)
        kernel bad_yoke(s: tera<wisdom>) -> tera<wisdom> {
          return s
        }
      `),
    ).toThrow(/Ma'at Wings Yoke Violation/);
  });

  it('compiles a single .weslyn file to all 8 stack targets (TS, WASM SIMD, Rust, C++23, WGSL, ACE MIL, Yare/Vortex-VM, Chromium IPC)', () => {
    const out = compileWeslyn(CANONICAL_WESLYN_SOURCE);
    expect(out.wingsVerified).toBe(true);
    expect(out.targets.ts).toContain('export function resonate_tera_cymatic');
    expect(out.targets.wasmWat).toContain('(v128.load');
    expect(out.targets.wasmWat).toContain('f32x4.sqrt');
    expect(out.targets.rust).toContain('#[repr(C, align(64))]');
    expect(out.targets.cpp).toContain('struct alignas(64) TeraCacheLine');
    expect(out.targets.wgsl).toContain('@compute @workgroup_size(64)');
    expect(out.targets.aceMil).toContain('func main<ios16>');
    expect(out.targets.chromiumIpc).toContain('Atomics.store');

    // Verify the emitted .yare target compiles cleanly through the real Yare -> Vortex-VM compiler!
    const yareCompiled = compileYare(out.targets.yare);
    expect(yareCompiled.diagnostics).toEqual([]);
    expect(yareCompiled.ok).toBe(true);
    if (yareCompiled.ok) {
      expect(yareCompiled.module.functions).toHaveLength(1);
    }
  });

  it('executes lock-free Seqlock reads/writes in WeslynChromiumIpcArena and schedules zero-contention OctoPhase beats', () => {
    const arena = new WeslynChromiumIpcArena(16);
    const wr = arena.writeSlot(3, {
      tera: [0.88, 0.74, 0.16, 0.94],
      morton3d: 0x00123456,
      odu64Index: 51,
      solfeggioHz: 528,
      voiceF0Hz: 152,
      octoBeat: 6,
    });
    expect(wr.seqVersion % 2).toBe(0);

    const rd = arena.readSlot(3);
    expect(rd.consistent).toBe(true);
    expect(rd.tera[0]).toBeCloseTo(0.88, 3);
    expect(rd.morton3d).toBe(0x00123456);
    expect(rd.odu64Index).toBe(51);
    expect(rd.solfeggioHz).toBe(528);
    expect(rd.octoBeat).toBe(6);

    const sched = planWeslynOctoPhaseSchedule({ targetFps: 60, chatQueueDepth: 1, voiceActive: true });
    expect(sched.zeroGpuContentionGuaranteed).toBe(true);
    expect(sched.beats).toHaveLength(8);
  });

  it('executes the 3 + 7 + 1 Electron/Chromium Supercharge Suite and hot-transmutes .weslyn -> .yare -> YARB -> live \\0asm WebAssembly with 0-ULP bit-exact parity', () => {
    const transmute = autopoieticWeslynHotTransmute(
      CANONICAL_WESLYN_SOURCE,
      [0.64, 0.70, 0.36, 0.78],
      [0.88, 0.74, 0.16, 0.94],
    );
    expect(transmute.wingsVerified).toBe(true);
    expect(transmute.yarbMagicVerified).toBe(true);
    expect(transmute.yarbCapsuleBytes).toBeGreaterThan(64);
    expect(transmute.wasmMagicHex).toBe('0061736d01000000');
    expect(transmute.wasmBinaryBytes).toBeGreaterThan(64);
    expect(transmute.zeroUlpBitExactParity).toBe(true);
    expect(transmute.liveWasmOutputTera).toEqual(transmute.vortexVmOutputTera);

    const suite = executeWeslynChromiumSuperchargeSuite();
    expect(suite.threeUnbelievableCapabilities.proofCarryingYarbProtocol.v8TurboFanWarmupBypassed).toBe(true);
    expect(suite.threeUnbelievableCapabilities.proofCarryingYarbProtocol.verificationLatencyMs).toBeGreaterThanOrEqual(0);
    expect(suite.threeUnbelievableCapabilities.multiWindowHologramBridge.bytesCopiedAcrossWindows).toBe(0);
    expect(suite.threeUnbelievableCapabilities.multiWindowHologramBridge.syncLatencyUs).toBeNull();
    expect(suite.sevenElectronInnovations.kirchhoffIpcDeadlockEliminator.betti1CyclicWaitLoops).toBe(0);
    expect(suite.sevenElectronInnovations.appleSiliconUnifiedMemoryAneBridge.speedupOverBase64Rpc).toBeNull();
    expect(suite.plusOneAutopoieticHotTransmuter.zeroUlpBitExactParity).toBe(true);
  });

  it('executes Batch 2 (3 + 7 + 1) Electron/Chromium Supercharge Suite and teleports a live .weslyn/YARB continuation across V8 isolates with 0-ULP continuity', () => {
    const layout = solveWeslynBlinkMortonLayout(1024, 1920, 1080);
    expect(layout.forcedSynchronousReflows).toBe(0);
    expect(layout.weslynMortonSimplexLatencyMs).toBeGreaterThanOrEqual(0);
    expect(layout.speedupOverBlinkReflow).toBeNull();
    expect(layout.sampleBoxes).toHaveLength(8);

    const storage = new WeslynChromiumTimeCrystalStorage();
    storage.put({ key: 'district:solar_sanctuary', morton3d: 0x00102030, tera: [0.89, 0.76, 0.15, 0.94] });
    storage.put({ key: 'garment:kente_agbada_robe', morton3d: 0x00102034, tera: [0.91, 0.80, 0.14, 0.96] });
    const nearest = storage.queryNearestFisherRao([0.90, 0.79, 0.14, 0.95]);
    expect(nearest.hit?.key).toBe('garment:kente_agbada_robe');
    expect(nearest.recallLatencyMs).toBeGreaterThanOrEqual(0);
    expect(nearest.speedupOverIndexedDb).toBeNull();

    const teleport = teleportWeslynContinuationAcrossIsolates(
      CANONICAL_WESLYN_SOURCE,
      [0.58, 0.66, 0.42, 0.72],
      [0.88, 0.74, 0.16, 0.94],
    );
    expect(teleport.ipcJsonBytesSerialized).toBe(0);
    expect(teleport.seqlockContinuationBytes).toBeGreaterThan(128);
    expect(teleport.teleportTransferLatencyUs).toBeGreaterThanOrEqual(0);
    expect(teleport.zeroUlpCrossIsolateContinuity).toBe(true);
    expect(teleport.phase2TeleportedWasmTera).toEqual(teleport.uninterruptedReferenceVmTera);

    const suite2 = executeWeslynChromiumBatch2Suite();
    expect(suite2.threeSurprisesWeRegretNotReplacingFirst.idleBackgroundTab0WDreamHarvester.idlePowerWatts).toBe(0);
    expect(suite2.sevenRetrospectiveChromiumInnovations.kalmanSymplecticPredictiveInputFilter.perceivedInputToPhotonLatencyMs).toBeNull();
    expect(suite2.sevenRetrospectiveChromiumInnovations.zeroParseFlatTeraBinaryWireEnvelopes.speedupOverV8JsonParse).toBeNull();
    expect(suite2.plusOneHolographicV8IsolateTeleporter.zeroUlpCrossIsolateContinuity).toBe(true);
  });

  it('executes Batch 3 Pride & Joy (7 Gems + 3 Save-the-Best-for-Last) and proves the Ouroboros Self-Evolving .weslyn -> YARB -> Live WASM Compiler achieves monotonic Fisher-Rao Lyapunov contraction with 0-ULP parity', () => {
    const ouroboros = executeOuroborosSelfEvolvingWeslynCompiler(
      [0.42, 0.54, 0.58, 0.48],
      [0.88, 0.74, 0.16, 0.94],
    );
    expect(ouroboros.parentGeneration0.zeroUlpParity).toBe(true);
    expect(ouroboros.childGeneration1.zeroUlpParity).toBe(true);
    expect(ouroboros.dualGenerationZeroUlpProven).toBe(true);
    expect(ouroboros.tighterMaatYokeProven).toBe(true);
    expect(ouroboros.childGeneration1.wingsYokeRatio).toBeLessThan(ouroboros.parentGeneration0.wingsYokeRatio);
    expect(ouroboros.monotonicLyapunovContractionProven).toBe(true);
    expect(ouroboros.childGeneration1.fisherRaoDistanceToMaat).toBeLessThan(
      ouroboros.parentGeneration0.fisherRaoDistanceToMaat,
    );
    expect(ouroboros.parentGeneration0.fisherRaoDistanceToMaat).toBeLessThan(
      ouroboros.initialFisherRaoDistanceToMaat,
    );

    const suite3 = executeWeslynChromiumBatch3PrideAndJoySuite();
    expect(suite3.sevenChromiumGems.msdfTeraProsodicTypography.speedupOverBlinkTextShaping).toBeNull();
    expect(suite3.sevenChromiumGems.morton4dRadixBvhUnifiedHitTester.speedupOverBlinkHitTest).toBeNull();
    expect(suite3.sevenChromiumGems.odu64HolographicStateDeltaStreamer.bandwidthReductionFactor).toBeNull();
    expect(suite3.threeSaveTheBestForLast.triProcessorCpuGpuAneUnifiedMemoryFrame.interProcessorByteCopies).toBe(0);
    expect(suite3.ohMyNoHeDidntOuroborosSelfEvolvingCompiler.monotonicLyapunovContractionProven).toBe(true);
  });

  it('registers all 24 built-in .weslyn mathematical intrinsics across all 8 Pillars and compiles the Unified 8-Pillar Sovereign Realm with 0-ULP live WebAssembly parity', () => {
    expect(WESLYN_MATH_INTRINSICS_CATALOG).toHaveLength(24);
    const parsedUnified = parseWeslyn(UNIFIED_SOVEREIGN_WESLYN_REALM_SOURCE);
    expect(parsedUnified.realm).toBe('asamanthinks.sovereign.unified.eight_pillars');
    expect(parsedUnified.lenses).toHaveLength(1);
    expect(parsedUnified.kernels).toHaveLength(1);

    const unified = compileWeslynUnifiedSovereignRealm();
    expect(unified.wingsVerified).toBe(true);
    expect(unified.targetsCompiledCount).toBe(8);
    expect(unified.intrinsicsRegisteredCount).toBe(24);
    expect(unified.pillarsCoveredCount).toBe(8);
    expect(unified.zeroUlpLiveWasmParity).toBe(true);
  });
});
