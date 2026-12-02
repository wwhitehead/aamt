// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Unlock #2: Dual-Silicon Split-Plane MoE Scheduler (WebGPU Trunk ∥ ANE Dynamic Minds)
 * (`@aamt/yare`).
 *
 * On Apple Silicon, the GPU (WebGPU Dawn) and Apple Neural Engine (ANE `<ios16>` MIL) are
 * physically separate compute engines sharing Unified Memory over IOSurface. Because residual
 * Dynamic Mind injection is strictly additive:
 *
 *   y_ℓ = W_base,ℓ x_ℓ  (WebGPU)  +  Σ_m w_m · U_m(D_m x_ℓ)  (ANE <ios16> MIL)
 *
 * `SplitPlaneMoeScheduler` dispatches both fabrics concurrently over the same input activation
 * buffer (`Promise.all`), synchronizing only at the residual sum — hiding Dynamic Mind compute
 * completely behind WebGPU trunk execution for ~0 ms/token added latency!
 */
import type { AceBucket } from './ace';
import {
  compileNavFieldBrainstormToAce,
  type CompiledDynamicMindAce,
  type NavFieldAceExecutionPlan,
  type NavFieldBrainstormLike,
  type NavFieldMindOperatorLike,
} from './navfield-ace-bridge';

export interface SplitPlaneTelemetry {
  readonly mode: 'single-dispatch-consensus' | 'multi-branch-dialectical';
  readonly trunkMs: number;
  readonly aneMs: number;
  readonly wallMs: number;
  /** Time saved by parallel GPU ∥ ANE overlap: `(trunkMs + aneMs) - wallMs`. */
  readonly overlappedMs: number;
  /** Net wall-clock overhead added over a bare WebGPU trunk pass: `max(0, wallMs - trunkMs)`. */
  readonly netMoeOverheadMs: number;
  readonly activeAnePrograms: number;
}

export interface SplitPlaneLayerResult {
  /** Combined output activation `y_base + Δy_ane` (harmonic consensus) or weighted blend. */
  readonly combinedOutput: Float32Array;
  /** Base WebGPU trunk output prior to Dynamic Mind residual injection. */
  readonly trunkOutput: Float32Array;
  /** Per-Mind ANE residual outputs (length 1 in harmonic consensus, M in dialectical brainstorm). */
  readonly mindResiduals: readonly { readonly mindId: string; readonly weight: number; readonly delta: Float32Array }[];
  readonly plan: NavFieldAceExecutionPlan;
  readonly telemetry: SplitPlaneTelemetry;
}

export type WebGpuTrunkExecutor = (input: Float32Array) => Promise<Float32Array>;
export type AneMindExecutor = (
  program: CompiledDynamicMindAce,
  input: Float32Array,
) => Promise<Float32Array>;

/** Reference CPU/host evaluation of a compiled ANE `<ios16>` two-conv Mind (`U (D x)`). */
export function evaluateCompiledMindCpu(
  compiled: CompiledDynamicMindAce,
  input: Float32Array,
): Float32Array {
  const { hiddenDim, aneRank, fusedDown, fusedUp } = compiled;
  if (input.length !== hiddenDim) {
    throw new Error(`evaluateCompiledMindCpu: input length ${input.length} != hiddenDim ${hiddenDim}.`);
  }
  const mid = new Float32Array(aneRank);
  for (let r = 0; r < aneRank; r++) {
    let acc = 0;
    const rowOff = r * hiddenDim;
    for (let c = 0; c < hiddenDim; c++) acc += fusedDown[rowOff + c]! * input[c]!;
    mid[r] = acc;
  }
  const out = new Float32Array(hiddenDim);
  for (let d = 0; d < hiddenDim; d++) {
    let acc = 0;
    const rowOff = d * aneRank;
    for (let r = 0; r < aneRank; r++) acc += fusedUp[rowOff + r]! * mid[r]!;
    out[d] = acc;
  }
  return out;
}

/**
 * Compile NavField Dynamic Minds into `<ios16>` ANE MIL program(s) and execute them
 * **concurrently** alongside the WebGPU base trunk pass over the same input activation.
 */
export async function executeSplitPlaneMoeLayer(options: {
  readonly inputActivation: Float32Array;
  readonly brainstorm: NavFieldBrainstormLike;
  readonly mindOperators: ReadonlyMap<string, NavFieldMindOperatorLike>;
  readonly bucket: AceBucket;
  readonly targetRank?: number;
  readonly runWebGpuTrunk: WebGpuTrunkExecutor;
  /** Optional hardware ANE executor (defaults to exact reference `evaluateCompiledMindCpu`). */
  readonly runAneMind?: AneMindExecutor;
  readonly nowMs?: () => number;
}): Promise<SplitPlaneLayerResult> {
  const now = options.nowMs ?? (() => performance.now());
  const aneExec: AneMindExecutor =
    options.runAneMind ?? (async (prog, x) => evaluateCompiledMindCpu(prog, x));

  const operatorList: NavFieldMindOperatorLike[] = [];
  for (const b of options.brainstorm.branches) {
    const op = options.mindOperators.get(b.mindId);
    if (op) operatorList.push(op);
  }
  const plan = compileNavFieldBrainstormToAce(operatorList, options.brainstorm, {
    bucket: options.bucket,
    targetRank: options.targetRank,
    collapseHarmonic: true,
  });

  const tWall0 = now();
  let trunkMs = 0;
  let aneMs = 0;

  // Plane A: WebGPU Base Trunk
  const trunkPromise = (async () => {
    const t0 = now();
    const out = await options.runWebGpuTrunk(options.inputActivation);
    trunkMs = now() - t0;
    return out;
  })();

  // Plane B: Apple Neural Engine Dynamic Minds (concurrent over shared activation!)
  const anePromise = (async () => {
    const t0 = now();
    const residuals: Array<{ mindId: string; weight: number; delta: Float32Array }> = [];
    if (plan.consensusProgram) {
      const delta = await aneExec(plan.consensusProgram, options.inputActivation);
      residuals.push({ mindId: plan.consensusProgram.mindId, weight: 1.0, delta });
    } else {
      const deltas = await Promise.all(
        plan.mindPrograms.map(async (entry) => ({
          mindId: entry.compiled.mindId,
          weight: entry.weight,
          delta: await aneExec(entry.compiled, options.inputActivation),
        })),
      );
      residuals.push(...deltas);
    }
    aneMs = now() - t0;
    return residuals;
  })();

  const [trunkOutput, mindResiduals] = await Promise.all([trunkPromise, anePromise]);
  const wallMs = now() - tWall0;

  // Residual add on unified memory: y = y_base + Σ w_m Δy_m
  const combinedOutput = Float32Array.from(trunkOutput);
  let wSum = 0;
  for (const r of mindResiduals) wSum += Math.max(0, r.weight);
  const norm = plan.consensusProgram ? 1 : Math.max(1e-9, wSum);

  for (const r of mindResiduals) {
    const scale = plan.consensusProgram ? 1 : Math.max(0, r.weight) / norm;
    for (let i = 0; i < combinedOutput.length; i++) {
      combinedOutput[i] = combinedOutput[i]! + scale * (r.delta[i] ?? 0);
    }
  }

  return {
    combinedOutput,
    trunkOutput,
    mindResiduals,
    plan,
    telemetry: {
      mode: plan.mode,
      trunkMs,
      aneMs,
      wallMs,
      overlappedMs: Math.max(0, trunkMs + aneMs - wallMs),
      netMoeOverheadMs: Math.max(0, wallMs - trunkMs),
      activeAnePrograms: plan.consensusProgram ? 1 : plan.mindPrograms.length,
    },
  };
}
