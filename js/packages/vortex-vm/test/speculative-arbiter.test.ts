// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { arbitrateSpeculativeBranches } from '../src/speculative-arbiter';

describe('arbitrateSpeculativeBranches', () => {
  it('vetoes format-violating branches regardless of confidence and picks Condorcet winner', () => {
    const result = arbitrateSpeculativeBranches([
      {
        id: 'fast-broken-format',
        text: 'Paris',
        confidence: 0.99,
        formatCompliance: 0.1, // violates <<FINAL:...>> floor
        entropyStability: 0.95,
        tokenEfficiency: 0.99,
      },
      {
        id: 'dominated-compliant',
        text: '<<FINAL: Paris>>',
        confidence: 0.70,
        formatCompliance: 0.90,
        entropyStability: 0.75,
        tokenEfficiency: 0.70,
      },
      {
        id: 'condorcet-winner',
        text: '<<FINAL: Paris>>',
        confidence: 0.92,
        formatCompliance: 1.0,
        entropyStability: 0.88,
        tokenEfficiency: 0.85,
      },
    ]);

    expect(result.vetoedIds).toEqual(['fast-broken-format']);
    expect(result.dominatedIds).toEqual(['dominated-compliant']);
    expect(result.winner?.id).toBe('condorcet-winner');
  });
});
