// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Ether scoring — the properties the tier is allowed to have.
 *
 * These are the assertions that matter, and they are deliberately about *properties* rather than
 * example outputs: a test pinned to one expected distribution breaks the moment a weight is
 * retuned, and tells you nothing about whether the scorer is still sound.
 */
import { describe, expect, it } from 'vitest';
import { etherScore, type EtherCandidate } from '../src/ether';
import { PROB_ONE } from '../src/decision';

const CANDIDATES: EtherCandidate[] = [
  { id: 'trade', features: ['market', 'goods'] },
  { id: 'flee', features: ['danger', 'threat'] },
  { id: 'idle', features: ['rest'] },
];

describe('etherScore', () => {
  it('ranks the candidate whose terms are actually present', () => {
    const r = etherScore({ prompt: 'the market is busy today', candidates: CANDIDATES });
    expect(r.choice).toBe('trade');
    expect(r.score).toBeGreaterThan(0);
    // The rejected set is reported, never silently dropped.
    expect(r.rejected).toEqual([]);
  });

  it('produces a probability vector that sums to exactly one', () => {
    // Not "close to". Apportionment is integer, so this is exact, and exactness is what lets a
    // replay agree with itself.
    for (const prompt of ['', 'trade', 'danger everywhere', 'market trade goods']) {
      const r = etherScore({ prompt, candidates: CANDIDATES });
      const total = Object.values(r.probs).reduce((a, b) => a + b, 0);
      expect(total).toBe(PROB_ONE);
    }
  });

  it('is deterministic: identical input, identical output', () => {
    const a = etherScore({ prompt: 'flee the danger', candidates: CANDIDATES });
    const b = etherScore({ prompt: 'flee the danger', candidates: CANDIDATES });
    expect(a).toEqual(b);
  });

  it('uses no clock and no randomness, so a world hash survives it', async () => {
    // A scorer that reached for Date.now would make every replay disagree, so this is asserted
    // directly rather than inferred from the equality test above.
    const first = etherScore({ prompt: 'rest a while', candidates: CANDIDATES });
    // Let time pass: a scorer that read the clock would differ here.
    await new Promise((r) => setTimeout(r, 5));
    expect(etherScore({ prompt: 'rest a while', candidates: CANDIDATES })).toEqual(first);
  });

  it('refuses a candidate the gate rejects, and does not score it at all', () => {
    // The point of the gate: a forbidden action is not a *losing* option, it is not an option.
    // Scoring it and ranking it last would still have leaked it into `probs`.
    const r = etherScore({
      prompt: 'the market is busy',
      candidates: CANDIDATES,
      gate: (c) => c.id !== 'trade',
    });
    expect(r.choice).not.toBe('trade');
    expect(Object.keys(r.probs)).not.toContain('trade');
    expect(r.rejected).toContainEqual({ id: 'trade', reason: 'gate' });
    expect(r.scored).toEqual(['flee', 'idle']);
  });

  it('abstains rather than guessing when the evidence is thin', () => {
    // A prompt matching nothing, with a hard policy, must yield no action. An autonomous agent
    // that acts on a tie is worse than one that waits a tick.
    const r = etherScore({ prompt: 'zzzz qqqq', candidates: CANDIDATES, threshold: PROB_ONE - 1 });
    expect(r.decision.verdict).toBe('reject');
    expect(r.choice).toBeNull();
    expect(r.score).toBe(0);
  });

  it('answers with nothing, rather than everything, when nothing is admissible', () => {
    const r = etherScore({ prompt: 'anything', candidates: CANDIDATES, gate: () => false });
    expect(r.choice).toBeNull();
    expect(r.scored).toEqual([]);
    expect(r.rejected).toHaveLength(3);
  });

  it('scores a single admissible candidate without dividing by zero', () => {
    const r = etherScore({ prompt: 'market', candidates: [{ id: 'trade' }, { id: 'flee' }], gate: (c) => c.id === 'trade' });
    expect(r.choice).toBe('trade');
    expect(r.probs.trade).toBe(PROB_ONE);
  });

  it('lets an explicit prior override a prompt that supports nothing', () => {
    const plain = etherScore({ prompt: 'nothing relevant here', candidates: CANDIDATES });
    const boosted = etherScore({
      prompt: 'nothing relevant here',
      candidates: CANDIDATES.map((c) => ({ ...c, prior: c.id === 'idle' ? PROB_ONE << 1 : PROB_ONE })),
    });
    // The prior is a lever the caller owns. If it cannot change the answer it is decoration.
    expect(plain.choice).toBeNull();
    expect(boosted.choice).toBe('idle');
  });

  it('quantises a prior too small to survive a replay into a no-op', () => {
    // Deliberate: float drift in a nudge nobody can perceive must not change a saved world.
    const nudged = etherScore({
      prompt: 'nothing relevant here',
      candidates: CANDIDATES.map((c) => ({ ...c, prior: c.id === 'idle' ? PROB_ONE - 1 : PROB_ONE })),
    });
    expect(nudged).toEqual(etherScore({ prompt: 'nothing relevant here', candidates: CANDIDATES }));
  });

  it('stays inside its latency budget with a wide candidate set', () => {
    // The tier exists because a tick cannot afford 500ms. 200 citizens × a wide action catalog is
    // the shape that has to hold, so the budget is asserted rather than assumed.
    const wide: EtherCandidate[] = Array.from({ length: 64 }, (_, i) => ({ id: `action_${i}`, features: [`tag${i % 8}`] }));
    const t0 = performance.now();
    for (let i = 0; i < 50; i++) etherScore({ prompt: 'tag3 tag5 action_7', candidates: wide });
    const perCall = (performance.now() - t0) / 50;
    expect(perCall).toBeLessThan(5);
  });

  it('M2 semantic Ether: resolves candidates by meaning in encoded coordinates without lexical overlap', () => {
    // Situation: "the baker is out of flour and a queue is forming"
    // Scored purely by meaning in 4-D TERA coordinates: [T, E, R, A]
    const promptCoords: [number, number, number, number] = [0.85, 0.40, 0.50, 0.75];

    // Candidates have NO words in common with the prompt:
    const semanticCandidates: EtherCandidate[] = [
      { id: 'trade', coordinates: [0.80, 0.35, 0.55, 0.80] },
      { id: 'flee', coordinates: [0.10, 0.95, 0.10, 0.20] },
      { id: 'idle', coordinates: [0.30, 0.10, 0.80, 0.10] },
    ];

    // Lexical-only score produces null (no token overlap)
    const lexicalOnly = etherScore({
      prompt: 'the baker is out of flour and a queue is forming',
      candidates: semanticCandidates.map(({ id }) => ({ id })),
    });
    expect(lexicalOnly.choice).toBeNull();

    // Semantic Ether scores and chooses 'trade'
    const semanticScore = etherScore({
      prompt: 'the baker is out of flour and a queue is forming',
      coordinates: promptCoords,
      candidates: semanticCandidates,
    });
    expect(semanticScore.choice).toBe('trade');
    expect(semanticScore.probs.trade).toBeGreaterThan(semanticScore.probs.flee!);
    expect(semanticScore.probs.trade).toBeGreaterThan(semanticScore.probs.idle!);
    const total = Object.values(semanticScore.probs).reduce((a, b) => a + b, 0);
    expect(total).toBe(PROB_ONE);
  });
});