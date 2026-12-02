// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  applyLowRankMindPlaintext,
  composeSovereignHiveMind,
  createBlindedMindRequest,
  evaluateBlindedMindOperator,
  unblindAndVerifyMindResponse,
  type PrivateMindOperator,
} from '../src/blinded-sovereign-moe';

function makeOp(mindId: string, hiddenDim: number, outDim: number, rank: number, seed: number, sign = 1): PrivateMindOperator {
  let s = seed | 0 || 12345;
  const rand = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) / 0x100000000) * 2 - 1;
  };
  const down = new Float32Array(rank * hiddenDim);
  const up = new Float32Array(outDim * rank);
  for (let i = 0; i < down.length; i++) down[i] = rand() * 0.25;
  for (let i = 0; i < up.length; i++) up[i] = sign * rand() * 0.25;
  return { mindId, hiddenDim, outDim, rank, scale: 1 / Math.sqrt(rank), down, up };
}

describe('Unlock #11: Zero-FHE Two-Way Blind Sovereign Hive Mind', () => {
  it('recovers exact low-rank Dynamic Mind delta (<1e-10 error) with ~0 plaintext wire leakage', () => {
    const D = 128;
    const O = 128;
    const op = makeOp('cardiology-mind', D, O, 8, 101);
    const x = Float64Array.from({ length: D }, (_, i) => Math.sin(i * 0.37) * 0.8);
    const challenge = Float64Array.from({ length: D }, (_, i) => Math.cos(i * 0.19) * 0.5);
    const expectedChallenge = applyLowRankMindPlaintext(op, challenge);
    const plaintextExpected = applyLowRankMindPlaintext(op, x);

    const { request, secret } = createBlindedMindRequest(x, {
      seed: 0xdeadbeef,
      challengeVector: challenge,
      expectedChallengeOutput: expectedChallenge,
    });

    expect(Math.abs(secret.wirePlaintextCosine)).toBeLessThan(0.25);
    expect(request.estimatedWireBytesFp16).toBe(5 * D * 2);

    const response = evaluateBlindedMindOperator('peer-cardio', op, request);
    const unblinded = unblindAndVerifyMindResponse(response, secret);

    expect(unblinded.verified).toBe(true);
    expect(unblinded.canaryMaxResidual).toBeLessThan(1e-9);
    expect(unblinded.challengeMaxResidual).toBeLessThan(1e-9);

    let maxErr = 0;
    for (let i = 0; i < O; i++) {
      const err = Math.abs(unblinded.recoveredDelta[i]! - plaintextExpected[i]!);
      if (err > maxErr) maxErr = err;
    }
    expect(maxErr).toBeLessThan(1e-10);
  });

  it('catches tampered peer outputs via Freivalds canary AND catches lazy zero-returning peers via challenge', () => {
    const D = 64;
    const O = 64;
    const op = makeOp('architecture-mind', D, O, 4, 202);
    const x = Float64Array.from({ length: D }, (_, i) => (i % 7) * 0.15 - 0.4);
    const challenge = Float64Array.from({ length: D }, (_, i) => ((i * 3) % 11) * 0.1 - 0.5);
    const expectedChallenge = applyLowRankMindPlaintext(op, challenge);

    const { request, secret } = createBlindedMindRequest(x, {
      seed: 777,
      challengeVector: challenge,
      expectedChallengeOutput: expectedChallenge,
    });

    // 1. Single-lane tamper
    const honest = evaluateBlindedMindOperator('peer-bad', op, request);
    const tamperedSlots = honest.slotOutputs.map((v) => Float64Array.from(v)) as [
      Float64Array,
      Float64Array,
      Float64Array,
      Float64Array,
    ];
    tamperedSlots[0][7] = tamperedSlots[0][7]! + 0.05;
    const tamperedResult = unblindAndVerifyMindResponse(
      { ...honest, slotOutputs: tamperedSlots },
      secret,
    );
    expect(tamperedResult.verified).toBe(false);
    expect(tamperedResult.rejectReason).toBe('canary_tamper');

    // 2. Lazy zero-returning worker (passes homogeneous canary z_D = β z_A + γ z_B - δ z_C, caught by challenge!)
    const zeroResult = unblindAndVerifyMindResponse(
      {
        peerId: 'peer-lazy',
        mindId: op.mindId,
        outDim: O,
        slotOutputs: [new Float64Array(O), new Float64Array(O), new Float64Array(O), new Float64Array(O)],
        challengeOutput: new Float64Array(O),
      },
      secret,
    );
    expect(zeroResult.verified).toBe(false);
    expect(zeroResult.rejectReason).toBe('challenge_failed');
  });

  it('drops tampered & Ma-at-vetoed peers and arbitrates opposing honest remote Minds via Pareto-Ether', () => {
    const D = 64;
    const opA = makeOp('mind-thesis', D, D, 4, 303, 1);
    const opB: PrivateMindOperator = {
      ...opA,
      mindId: 'mind-antithesis',
      up: Float32Array.from(opA.up, (v) => -v), // exact opposite delta!
    };
    const x = Float64Array.from({ length: D }, (_, i) => Math.sin(i + 1));

    const reqA = createBlindedMindRequest(x, { seed: 11 });
    const reqB = createBlindedMindRequest(x, { seed: 22 });
    const resA = unblindAndVerifyMindResponse(evaluateBlindedMindOperator('peer-a', opA, reqA.request), reqA.secret);
    const resB = unblindAndVerifyMindResponse(evaluateBlindedMindOperator('peer-b', opB, reqB.request), reqB.secret);

    const hive = composeSovereignHiveMind([
      { peerId: 'peer-a', mindId: 'mind-thesis', weight: 0.9, unblinded: resA, maatAlignment: 0.92, coordinates: [0.9, 0.9, 0.9, 0.9] },
      { peerId: 'peer-b', mindId: 'mind-antithesis', weight: 0.6, unblinded: resB, maatAlignment: 0.72, coordinates: [0.6, 0.6, 0.6, 0.6] },
      { peerId: 'peer-evil', mindId: 'mind-evil', weight: 1.0, unblinded: resA, maatAlignment: 0.1 },
    ]);

    expect(hive.rejectedPeers).toEqual([{ peerId: 'peer-evil', reason: 'maat_veto' }]);
    expect(hive.mode).toBe('dialectical-arbitrated');
    expect(hive.maxPairwiseOpposition).toBeGreaterThan(0.95);
    expect(hive.arbitratedWinnerPeerId).toBe('peer-a');
    expect(hive.acceptedPeers).toEqual(['peer-a', 'peer-b']);
  });
});
