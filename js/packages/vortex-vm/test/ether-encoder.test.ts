// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The learned Ether encoder, held to the properties the tier is allowed to have.
 *
 * The assertions are about determinism and admission, not about one expected distribution: a test
 * pinned to a fixture's exact probabilities would break the moment the fixture is retuned and would
 * say nothing about whether the arithmetic is still exact.
 */
import { createHash } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import { PROB_ONE } from '../src/decision';
import {
  ETHER_INPUT_DIM,
  ETHER_INPUT_DIM_V2,
  encodeEtherHidden,
  encodeEtherHiddenSimd,
  fnv1a64,
  makeEtherModel,
  packEtherFeatures,
  packEtherFeaturesV2,
  scoreEtherEncoded,
  type EtherCheckpoint,
} from '../src/ether-encoder';
import {
  decodeEtherCheckpoint,
  encodeEtherCheckpoint,
  EtherCheckpointError,
  type EtherSha384,
} from '../src/ether-checkpoint';

const sha384: EtherSha384 = (parts) => {
  const h = createHash('sha384');
  for (const p of parts) h.update(p);
  return new Uint8Array(h.digest());
};

const ACTIONS = ['idle', 'flee', 'trade', 'tend', 'patrol'] as const;
/** The hidden row each action prefers. Chosen to hit five distinct inputs in the 32-slot vector. */
const TARGETS = [0, 7, 14, 21, 28] as const;
const Q16_ONE = 65536;

/**
 * A synthetic, deliberately legible encoder. It is a fixture, not a trained checkpoint:
 *
 *   W1 row r  = one at input r (each hidden unit copies one input),
 *   b1        = 20000 (keeps h positive and inside int16),
 *   E[a]      = 127 at the action's target hidden row, 0 elsewhere.
 *
 * So action `a` wins exactly when its target input is non-zero. That makes a test able to state
 * *why* a winner won, which a random fixture cannot.
 */
function fixture(actions: readonly string[] = ACTIONS): EtherCheckpoint {
  const w1 = new Int8Array(64 * ETHER_INPUT_DIM);
  for (let r = 0; r < 64; r++) w1[r * ETHER_INPUT_DIM + (r % ETHER_INPUT_DIM)] = 1;
  const b1 = new Int32Array(64).fill(20000);
  const actionEmbeddings = new Int8Array(actions.length * 64);
  for (let a = 0; a < actions.length; a++) actionEmbeddings[a * 64 + (TARGETS[a] ?? 0)] = 127;
  return {
    inputDim: ETHER_INPUT_DIM,
    hiddenDim: 64,
    actions,
    w1,
    b1,
    actionEmbeddings,
    actionBias: new Int32Array(actions.length),
    descriptor: '',
  };
}

const stateWith = (index: number, value = Q16_ONE): Int32Array => {
  const x = new Int32Array(ETHER_INPUT_DIM);
  x[index] = value;
  return x;
};

/** The v2 fixture copies the appended block's first slots, so a v2 state is legible too. */
function fixtureV2(actions: readonly string[] = ACTIONS): EtherCheckpoint {
  const w1 = new Int8Array(64 * ETHER_INPUT_DIM_V2);
  for (let r = 0; r < 64; r++) w1[r * ETHER_INPUT_DIM_V2 + (r % ETHER_INPUT_DIM_V2)] = 1;
  const b1 = new Int32Array(64).fill(20000);
  const actionEmbeddings = new Int8Array(actions.length * 64);
  const targets = [32, 40, 44, 46, 48];
  for (let a = 0; a < actions.length; a++) actionEmbeddings[a * 64 + (targets[a] ?? 0)] = 127;
  return {
    inputDim: ETHER_INPUT_DIM_V2,
    hiddenDim: 64,
    actions,
    w1,
    b1,
    actionEmbeddings,
    actionBias: new Int32Array(actions.length),
    descriptor: '',
  };
}

const stateWithV2 = (index: number, value = Q16_ONE): Int32Array => {
  const x = new Int32Array(ETHER_INPUT_DIM_V2);
  x[index] = value;
  return x;
};

function score(state: Int32Array, overrides: Partial<Parameters<typeof scoreEtherEncoded>[0]> = {}) {
  return scoreEtherEncoded({
    model: makeEtherModel(fixture()),
    state,
    candidates: ACTIONS.map((id) => ({ id })),
    ...overrides,
  });
}

describe('ether encoder arithmetic', () => {
  it('packs 32 Q16.16 inputs, with the Octo-Phase as three bits', () => {
    const x = packEtherFeatures({
      tera: [1, 0.5, 0, 2],
      roles: { merchant: 1 },
      health: 0.25,
      navReached: true,
      octoPhase: 7,
    });
    expect(x).toHaveLength(32);
    expect(x[0]).toBe(Q16_ONE);
    expect(x[1]).toBe(32768);
    expect(x[3]).toBe(Q16_ONE); // clamped, not wrapped
    expect(x[8 + 1]).toBe(Q16_ONE);
    expect(x[17]).toBe(16384);
    expect(x[20]).toBe(Q16_ONE);
    expect([x[24], x[25], x[26]]).toEqual([Q16_ONE, Q16_ONE, Q16_ONE]);
  });

  it('packs 49 Q16.16 inputs, preserving the v1 prefix and appending Odu bits', () => {
    const input = {
      tera: [0.5, 0.5, 0.5, 0.5] as const,
      roles: { guard: 1 },
      oduCell: 0b10101010,
      meji: 0b1010,
      tauShell: 0b10,
      resonanceIndex: 0.75,
      breathCoherence: 0.5,
      tauPermanence: 0.25,
    };
    const v1 = packEtherFeatures(input);
    const v2 = packEtherFeaturesV2(input);
    expect(v2).toHaveLength(49);
    expect(Array.from(v2.slice(0, 32))).toEqual(Array.from(v1));
    expect(Array.from(v2.slice(32, 40))).toEqual([Q16_ONE, 0, Q16_ONE, 0, Q16_ONE, 0, Q16_ONE, 0]);
    expect(Array.from(v2.slice(40, 44))).toEqual([Q16_ONE, 0, Q16_ONE, 0]);
    expect(Array.from(v2.slice(44, 46))).toEqual([Q16_ONE, 0]);
    expect(v2[46]).toBe(49152);
    expect(v2[47]).toBe(32768);
    expect(v2[48]).toBe(16384);
  });

  it('scores a v2 checkpoint from its appended block and refuses the wrong width', () => {
    const model = makeEtherModel(fixtureV2());
    const r = scoreEtherEncoded({
      model,
      state: stateWithV2(32),
      candidates: ACTIONS.map((id) => ({ id })),
    });
    expect(r.choice).toBe('idle');
    expect(() =>
      scoreEtherEncoded({ model, state: stateWith(0), candidates: ACTIONS.map((id) => ({ id })) }),
    ).toThrow(/expected 49 inputs/);
    expect(() =>
      scoreEtherEncoded({
        model: makeEtherModel(fixture()),
        state: stateWithV2(0),
        candidates: ACTIONS.map((id) => ({ id })),
      }),
    ).toThrow(/expected 32 inputs/);
  });

  it('is a pure function: the same state scores the same integers', () => {
    const x = stateWith(14);
    expect(score(x)).toEqual(score(x));
    expect(encodeEtherHidden(x, fixture())).toEqual(encodeEtherHidden(x, fixture()));
  });

  it('produces the same integers on the lane-grouped (SIMD-shaped) path', () => {
    for (let trial = 0; trial < 200; trial++) {
      const x = new Int32Array(ETHER_INPUT_DIM);
      for (let i = 0; i < x.length; i++) x[i] = (trial * 7919 + i * 104729) % 65537;
      expect(encodeEtherHiddenSimd(x, fixture())).toEqual(encodeEtherHidden(x, fixture()));
    }
  });

  it('apportions to exactly PROB_ONE, never 0.999…', () => {
    for (const index of TARGETS) {
      const r = score(stateWith(index));
      expect(Object.values(r.probs).reduce((a, b) => a + b, 0)).toBe(PROB_ONE);
    }
  });

  it('lets the state choose the winner, and names the input that did it', () => {
    expect(score(stateWith(0)).choice).toBe('idle');
    expect(score(stateWith(14)).choice).toBe('trade');
    expect(score(stateWith(28)).choice).toBe('patrol');
  });

  it('refuses a candidate the gate rejects, before it is scored', () => {
    const r = score(stateWith(14), { gate: (id) => id !== 'trade' });
    expect(r.choice).not.toBe('trade');
    expect(Object.keys(r.probs)).not.toContain('trade');
    expect(r.scored).not.toContain('trade');
    expect(r.rejected).toContainEqual({ id: 'trade', reason: 'gate' });
  });

  it('refuses an action the checkpoint never learned, rather than inventing a logit', () => {
    const r = scoreEtherEncoded({
      model: makeEtherModel(fixture()),
      state: stateWith(0),
      candidates: [{ id: 'idle' }, { id: 'somersault' }],
    });
    expect(r.rejected).toContainEqual({ id: 'somersault', reason: 'unknown_action' });
    expect(r.logits).not.toHaveProperty('somersault');
  });

  it('abstains on a tie without a seed, and draws deterministically with one', () => {
    const tied = score(new Int32Array(ETHER_INPUT_DIM));
    expect(tied.choice).toBeNull();
    expect(Object.values(tied.probs).reduce((a, b) => a + b, 0)).toBe(PROB_ONE);

    const a = score(new Int32Array(ETHER_INPUT_DIM), { seed: 'world-7/tick-300/citizen-42' });
    const b = score(new Int32Array(ETHER_INPUT_DIM), { seed: 'world-7/tick-300/citizen-42' });
    expect(a.choice).not.toBeNull();
    expect(a.choice).toBe(b.choice);
    expect(ACTIONS).toContain(a.choice);
  });

  it('FNV-1a-64 matches the published offset basis and is stable across input kinds', () => {
    expect(fnv1a64('')).toBe(0xcbf29ce484222325n);
    expect(fnv1a64('a')).toBe(0xaf63dc4c8601ec8cn);
    expect(fnv1a64('seed')).toBe(fnv1a64(new TextEncoder().encode('seed')));
  });

  it('stays inside the per-citizen tick budget', () => {
    const model = makeEtherModel(fixture());
    const x = stateWith(14);
    const candidates = ACTIONS.map((id) => ({ id }));
    const t0 = performance.now();
    const calls = 20_000;
    for (let i = 0; i < calls; i++) scoreEtherEncoded({ model, state: x, candidates });
    const perCall = (performance.now() - t0) / calls;
    // The design budget is < 0.05 ms per citizen at 20 Hz. Leave headroom for a cold CI machine;
    // a regression that starts allocating per candidate will still cross this line.
    expect(perCall).toBeLessThan(0.25);
  });

  it('replays 300 ticks of 400 citizens to the same FNV-1a hash', () => {
    const model = makeEtherModel(fixture());
    const candidates = ACTIONS.map((id) => ({ id }));
    const run = (): string => {
      let hash = 0xcbf29ce484222325n;
      let seed = 0x9e3779b97f4a7c15n;
      for (let tick = 0; tick < 300; tick++) {
        for (let citizen = 0; citizen < 400; citizen++) {
          const state = new Int32Array(ETHER_INPUT_DIM);
          for (let i = 0; i < state.length; i++) {
            seed = (seed * 6364136223846793005n + 1442695040888963407n) & 0xffffffffffffffffn;
            state[i] = Number(seed % 65537n);
          }
          // Every 37th state also proves the lane-grouped path agrees on this tick.
          if (citizen % 37 === 0) expect(encodeEtherHiddenSimd(state, fixture())).toEqual(encodeEtherHidden(state, fixture()));
          const r = scoreEtherEncoded({ model, state, candidates, seed: `${tick}/${citizen}` });
          hash = (hash ^ fnv1a64(`${tick}:${citizen}:${r.choice}`)) & 0xffffffffffffffffn;
          hash = (hash * 0x100000001b3n) & 0xffffffffffffffffn;
        }
      }
      return hash.toString(16);
    };
    expect(run()).toBe(run());
  });
});


describe('ether checkpoint', () => {
  it('round-trips the five sections and records a SHA-384 descriptor', () => {
    const original = fixture();
    const bytes = encodeEtherCheckpoint(original, sha384);
    const decoded = decodeEtherCheckpoint(bytes, { sha384 });
    expect(decoded.actions).toEqual([...ACTIONS]);
    expect(decoded.w1).toEqual(original.w1);
    expect(decoded.b1).toEqual(original.b1);
    expect(decoded.actionEmbeddings).toEqual(original.actionEmbeddings);
    expect(decoded.actionBias).toEqual(original.actionBias);
    expect(decoded.descriptor).toMatch(/^[0-9a-f]{96}$/);
  });

  it('is deterministic: re-packing the same weights gives the same bytes', () => {
    expect(encodeEtherCheckpoint(fixture(), sha384)).toEqual(encodeEtherCheckpoint(fixture(), sha384));
  });

  it('refuses a single flipped payload byte', () => {
    const bytes = encodeEtherCheckpoint(fixture(), sha384);
    const tampered = bytes.slice();
    tampered[128 + 5] = (tampered[128 + 5] ?? 0) ^ 0x01;
    expect(() => decodeEtherCheckpoint(tampered, { sha384 })).toThrow(/descriptor does not match/);
  });

  it('refuses a non-Ether magic, a bad version and a truncated file', () => {
    const bytes = encodeEtherCheckpoint(fixture(), sha384);
    const wrongMagic = bytes.slice();
    wrongMagic[0] = 0x41;
    expect(() => decodeEtherCheckpoint(wrongMagic, { sha384 })).toThrow(EtherCheckpointError);
    const wrongVersion = bytes.slice();
    new DataView(wrongVersion.buffer).setUint16(4, 9, true);
    expect(() => decodeEtherCheckpoint(wrongVersion, { sha384 })).toThrow(/version 9/);
    expect(() => decodeEtherCheckpoint(bytes.subarray(0, 100), { sha384 })).toThrow(/header alone/);
  });

  it('refuses to verify without the SHA-384 port', () => {
    const bytes = encodeEtherCheckpoint(fixture(), sha384);
    expect(() => decodeEtherCheckpoint(bytes)).toThrow(/no SHA-384 port/);
  });
});

