// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { etherParetoSelect, multiplicativeScoreQ16, PROB_ONE } from '../src';

describe('Feature 2: Multi-Objective Pareto Ether & Schulze Condorcet Social Choice (Q16.16)', () => {
  it('screens forbidden actions via Ma’at before scoring, eliminates Pareto-dominated options, and selects the Condorcet winner', () => {
    const res = etherParetoSelect({
      candidates: [
        { id: 'forage_berries', features: ['food', 'hunger', 'safe', 'quiet'] },
        { id: 'raid_granary', features: ['food', 'hunger', 'trade', 'wealth', 'danger'] },
        { id: 'repair_market_stall', features: ['civic', 'market', 'trade', 'safe', 'craft'] },
        { id: 'nap_in_allotments', features: ['quiet'] },
      ],
      lenses: [
        { id: 'sustenance', prompt: 'food hunger safe', weight: 1 },
        { id: 'civic_commerce', prompt: 'civic market trade craft safe', weight: 2 },
        { id: 'safety', prompt: 'safe quiet', weight: 1 },
      ],
      // Ma'at gate refuses `raid_granary` before scoring.
      gate: (c) => c.id !== 'raid_granary',
    });

    // `raid_granary` rejected by `gate`, `nap_in_allotments` Pareto-dominated by `forage_berries`!
    expect(res.rejected).toEqual(
      expect.arrayContaining([
        { id: 'raid_granary', reason: 'gate' },
        { id: 'nap_in_allotments', reason: 'pareto_dominated' },
      ]),
    );
    expect(res.dominatedBy.nap_in_allotments).toBe('forage_berries');
    expect(res.paretoFrontier).toEqual(['forage_berries', 'repair_market_stall']);
    expect(res.choice).toBe('repair_market_stall');

    // Sum of apportioned Q16.16 probabilities across admissible candidates equals PROB_ONE exactly.
    const sum = Object.values(res.probs).reduce((a, b) => a + b, 0);
    expect(sum).toBe(PROB_ONE);
  });

  it('enforces Patent 64/040,504 non-compensatory multiplicative veto when a candidate collapses a critical lens', () => {
    // `reckless_sprint` dominates on 2 lenses (speed & excitement) but collapses on `safety` (criticalFloor).
    // `steady_march` balances all 3 lenses above the critical floor.
    const res = etherParetoSelect({
      candidates: [
        { id: 'reckless_sprint', features: ['fast', 'urgent', 'velocity', 'thrill', 'bold'] },
        { id: 'steady_march', features: ['fast', 'urgent', 'bold', 'safe', 'guarded', 'shielded'] },
      ],
      lenses: [
        { id: 'speed', prompt: 'fast urgent velocity' },
        { id: 'morale', prompt: 'thrill bold urgent' },
        { id: 'safety', prompt: 'safe guarded shielded', criticalFloor: 20000 },
      ],
    });

    expect(res.rejected).toContainEqual({
      id: 'reckless_sprint',
      reason: 'multiplicative_veto',
      vetoLens: 'safety',
    });
    expect(res.choice).toBe('steady_march');
    expect(res.multiplicativeScores.steady_march!).toBeGreaterThan(
      res.multiplicativeScores.reckless_sprint!,
    );
  });

  it('computes deterministic integer multiplicativeScoreQ16 with zero float ULP drift', () => {
    expect(multiplicativeScoreQ16([PROB_ONE, PROB_ONE, PROB_ONE])).toBe(PROB_ONE);
    expect(multiplicativeScoreQ16([PROB_ONE, 0, PROB_ONE])).toBe(0);
    // Powers of two are exact: geometric mean of 1/2 (32768) and 1/8 (8192) is 1/4 (16384).
    expect(multiplicativeScoreQ16([32768, 8192])).toBe(16384);
  });
});
