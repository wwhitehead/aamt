// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Round 3 Unlock #10a (#32a): 64 KB Dual-SHA-384 Baked `"ETHR"` Micro-Router
 * (`@aamt/vortex-vm/src/ethr-micro-router.ts`).
 *
 * Bakes high-frequency top-level MoE intent & director routing into a fixed-shape, dual-SHA-384
 * verified integer `"ETHR"` binary checkpoint (`./ether-checkpoint` + `./ether-encoder`) that
 * executes in ~15 microseconds on CPU with bit-exact cross-device identity and zero LLM overhead.
 */
import {
  decodeEtherCheckpoint,
  encodeEtherCheckpoint,
  type EtherSha384,
} from './ether-checkpoint';
import {
  ETHER_HIDDEN_DIM,
  ETHER_INPUT_DIM_V1,
  makeEtherModel,
  packEtherFeatures,
  scoreEtherEncoded,
  type EtherCheckpoint,
  type EtherFeatureInput,
  type EtherScoreResult,
} from './ether-encoder';

export interface MicroRouterActionSpec {
  readonly actionId: string;
  /** Feature prototype vector (length 32) that maximally excites this routing action. */
  readonly prototype32: readonly number[];
  readonly bias?: number;
}

export interface BakedMicroRouterBundle {
  readonly binary: Uint8Array;
  readonly checkpoint: EtherCheckpoint;
  readonly byteLength: number;
  readonly actionIds: readonly string[];
}

export interface MicroRouterDispatchResult {
  readonly selectedAction: string | null;
  readonly scoreQ16: number;
  readonly latencyUs: number;
  readonly verifiedByteLength: number;
  readonly raw: EtherScoreResult;
}

export interface CompiledEthrRouter {
  readonly checkpoint: EtherCheckpoint;
  readonly verifiedByteLength: number;
  dispatch(
    features: EtherFeatureInput,
    options?: {
      readonly allowedActions?: readonly string[];
      readonly thresholdQ16?: number;
    },
  ): MicroRouterDispatchResult;
}

/**
 * Deterministically bake a compact `int8`/`int32` `"ETHR"` micro-router checkpoint from action
 * prototypes and seal it with SHA-384 (`encodeEtherCheckpoint`).
 */
export function bakeEthrMicroRouter(
  actions: readonly MicroRouterActionSpec[],
  sha384: EtherSha384,
): BakedMicroRouterBundle {
  if (actions.length === 0) {
    throw new Error('ethr-micro-router: at least one action specification is required.');
  }

  const inputDim = ETHER_INPUT_DIM_V1;
  const hiddenDim = ETHER_HIDDEN_DIM;
  const actionCount = actions.length;

  // Deterministic identity-coupled integer projection: first 32 hidden lanes mirror the 32 inputs,
  // second 32 hidden lanes capture pairwise difference contrast.
  const w1 = new Int8Array(hiddenDim * inputDim);
  const b1 = new Int32Array(hiddenDim);
  for (let h = 0; h < hiddenDim; h++) {
    if (h < inputDim) {
      w1[h * inputDim + h] = 64;
    } else {
      const a = (h - inputDim) % inputDim;
      const b = (a + 1) % inputDim;
      w1[h * inputDim + a] = 48;
      w1[h * inputDim + b] = -48;
    }
  }

  const embedding = new Int8Array(actionCount * hiddenDim);
  const actionBias = new Int32Array(actionCount);
  const actionNames: string[] = [];

  for (let a = 0; a < actionCount; a++) {
    const spec = actions[a]!;
    actionNames.push(spec.actionId);
    actionBias[a] = Math.round(spec.bias ?? 0);

    for (let h = 0; h < hiddenDim; h++) {
      let val: number;
      if (h < inputDim) {
        val = spec.prototype32[h] ?? 0;
      } else {
        const idxA = (h - inputDim) % inputDim;
        const idxB = (idxA + 1) % inputDim;
        val = 0.5 * ((spec.prototype32[idxA] ?? 0) - (spec.prototype32[idxB] ?? 0));
      }
      const q = Math.max(-127, Math.min(127, Math.round(val * 96)));
      embedding[a * hiddenDim + h] = q;
    }
  }

  const checkpoint: EtherCheckpoint = {
    inputDim,
    hiddenDim,
    actions: actionNames,
    w1,
    b1,
    actionEmbeddings: embedding,
    actionBias,
    descriptor: '',
  };
  const binary = encodeEtherCheckpoint(checkpoint, sha384);
  return {
    binary,
    checkpoint,
    byteLength: binary.byteLength,
    actionIds: actionNames,
  };
}

/**
 * Decode and dual-SHA-384 verify a binary `"ETHR"` micro-router checkpoint once, returning a
 * reusable {@link CompiledEthrRouter} handle for amortized microsecond-scale dispatch.
 */
export function verifyEthrMicroRouter(
  binary: Uint8Array,
  sha384: EtherSha384,
): CompiledEthrRouter {
  const checkpoint = decodeEtherCheckpoint(binary, { sha384 });
  const model = makeEtherModel(checkpoint);
  const allCandidates = checkpoint.actions.map((name) => ({ id: name, action: name }));

  return {
    checkpoint,
    verifiedByteLength: binary.byteLength,
    dispatch(features, options = {}) {
      const allowed = options.allowedActions ? new Set(options.allowedActions) : null;
      const candidates = allowed
        ? allCandidates.filter((c) => allowed.has(c.action))
        : allCandidates;

      const t0 = performance.now();
      const state = packEtherFeatures(features);
      const raw = scoreEtherEncoded({
        model,
        state,
        candidates,
        threshold: options.thresholdQ16 ?? 0,
      });
      const latencyUs = Math.max(0, (performance.now() - t0) * 1000);

      return {
        selectedAction: raw.choice,
        scoreQ16: raw.score,
        latencyUs: Number(latencyUs.toFixed(2)),
        verifiedByteLength: binary.byteLength,
        raw,
      };
    },
  };
}

/**
 * Verify a binary `"ETHR"` micro-router checkpoint against SHA-384 and execute one deterministic
 * integer routing decision, measuring full end-to-end wall-clock latency including verification.
 */
export function runVerifiedEthrMicroRouter(
  binary: Uint8Array,
  sha384: EtherSha384,
  features: EtherFeatureInput,
  options: {
    readonly allowedActions?: readonly string[];
    readonly thresholdQ16?: number;
  } = {},
): MicroRouterDispatchResult {
  const t0 = performance.now();
  const checkpoint = decodeEtherCheckpoint(binary, { sha384 });
  const model = makeEtherModel(checkpoint);
  const allowed = options.allowedActions
    ? new Set(options.allowedActions)
    : new Set(checkpoint.actions);

  const candidates = checkpoint.actions
    .filter((name) => allowed.has(name))
    .map((name) => ({ id: name, action: name }));

  const state = packEtherFeatures(features);
  const raw = scoreEtherEncoded({
    model,
    state,
    candidates,
    threshold: options.thresholdQ16 ?? 0,
  });
  const latencyUs = Math.max(0, (performance.now() - t0) * 1000);

  return {
    selectedAction: raw.choice,
    scoreQ16: raw.score,
    latencyUs: Number(latencyUs.toFixed(2)),
    verifiedByteLength: binary.byteLength,
    raw,
  };
}
