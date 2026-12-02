// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { REFERENCE_TRANSCENDENTALS, frDist, makeReg, type Tera } from '@aamt/vortex-vm';
import {
  buildGeodesicDraftTree,
  runDialecticalTreeSpeculation,
  steinRepelDraftSiblings,
  type DraftTreeProposalBranch,
} from '../src';

describe('Deterministic Stein Repulsion in θ-Space for Speculative Draft Trees', () => {
  it('repels identical sibling TeraReg proposals across distinct Odu basins while conserving κ', () => {
    const tr = REFERENCE_TRANSCENDENTALS;
    const base: Tera = [0.52, 0.48, 0.51, 0.49];
    const baseReg = makeReg(base, tr);
    const siblings = Array.from({ length: 6 }, () => makeReg(base, tr));

    const repelledA = steinRepelDraftSiblings(siblings, { steps: 6, stepSize: 0.28 }, baseReg.kappa);
    const repelledB = steinRepelDraftSiblings(siblings, { steps: 6, stepSize: 0.28 }, baseReg.kappa);

    // Bit-identical across runs (0 RNG)
    expect(repelledA.map((r) => r.v)).toEqual(repelledB.map((r) => r.v));

    // Strictly positive pairwise Fisher–Rao separation and exact Σ_κ conservation
    for (let i = 0; i < repelledA.length; i++) {
      const prod = repelledA[i]!.v[0] * repelledA[i]!.v[1] * repelledA[i]!.v[2] * repelledA[i]!.v[3];
      expect(prod).toBeCloseTo(baseReg.kappa, 5);
      for (let j = i + 1; j < repelledA.length; j++) {
        expect(frDist(repelledA[i]!, repelledA[j]!)).toBeGreaterThan(0.05);
      }
    }
  });

  it('increases distinct Odu basin coverage in buildGeodesicDraftTree without breaking baseline path', () => {
    const rootTera: Tera = [0.5, 0.5, 0.5, 0.5];
    const proposals: DraftTreeProposalBranch[] = Array.from({ length: 6 }, (_, i) => ({
      parentSlot: 0,
      tokenId: 100 + i,
      draftLogit: 4 - i * 0.1,
      tokenTera: [0.51, 0.49, 0.51, 0.49] as Tera,
    }));

    const unrepelled = buildGeodesicDraftTree({
      bucket: 64,
      rootTokenId: 1,
      rootTera,
      proposals,
      targetKappa: 0.0625,
    });

    const repelled = buildGeodesicDraftTree({
      bucket: 64,
      rootTokenId: 1,
      rootTera,
      proposals,
      targetKappa: 0.0625,
      steinRepulsion: { enabled: true, steps: 8, stepSize: 0.35, anchorStiffness: 0.1 },
    });

    expect(unrepelled.distinctBranchOduCount).toBe(1);
    expect(repelled.distinctBranchOduCount).toBeGreaterThan(1);
    expect(repelled.nodes.length).toBe(7);
  });

  it('threads steinRepulsion cleanly through runDialecticalTreeSpeculation', () => {
    const vocabSize = 16;
    const bucket = 64;
    const logits = new Float32Array(vocabSize * bucket);
    // Make token 3 win at slot 0, token 4 at slot 1
    logits[3 * bucket + 0] = 8.0;
    logits[4 * bucket + 1] = 8.0;

    const out = runDialecticalTreeSpeculation({
      bucket,
      rootTokenId: 1,
      rootTera: [0.5, 0.5, 0.5, 0.5],
      vocabSize,
      targetLogits: logits,
      steinRepulsion: { enabled: true, steps: 5, stepSize: 0.25 },
      hypotheses: [
        {
          mindId: 'thesis',
          tokenIds: [3, 4],
          draftLogits: [5, 5],
          stepTeras: [
            [0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5, 0.5],
          ],
          maatAlignment: 0.9,
          mindWeight: 1,
        },
        {
          mindId: 'antithesis',
          tokenIds: [5, 6],
          draftLogits: [4, 4],
          stepTeras: [
            [0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5, 0.5],
          ],
          maatAlignment: 0.85,
          mindWeight: 1,
        },
      ],
    });

    expect(out.winningMindId).toBe('thesis');
    expect(out.winningTokens).toEqual([3, 4]);
    expect(out.tree.nodes.length).toBe(5);
  });
});
