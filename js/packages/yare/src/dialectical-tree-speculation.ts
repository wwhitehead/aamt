// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Unlock #6: Multi-Mind Speculative Dialectical Draft Trees (`@aamt/yare`).
 *
 * Bridges NavField-MoE Dialectical Brainstorming + `ace-tree-draft.ts` (`buildGeodesicDraftTree`,
 * `verifySpeculativeDraftTree`) + `pareto-ether.ts` (`etherParetoSelect` Ma'at & Condorcet
 * arbitration):
 *
 * 1. When opposing Dynamic Minds disagree (`maxJsDivergence >= jsForkThreshold`), each Mind
 *    drafts a short multi-token speculative trajectory (e.g. 4–8 tokens) in parallel on 4B + ANE.
 * 2. All opposing Mind trajectories are packed into **one** `SpeculativeDraftTree` with an exact
 *    IEEE-754 `fp16` causal tree attention mask (`{0, -65504}`), enabling `BeyondSight Flow 2 (27B)`
 *    to verify every dialectical branch in **ONE batched forward pass** (same bandwidth as 1 token!).
 * 3. Every accepted branch is evaluated by `etherParetoSelect` across target log-likelihood,
 *    Fisher–Rao geodesic coherence, and Ma'at alignment so the winning trajectory is both
 *    27B-verified and constitutionally sound.
 */
import {
  etherParetoSelect,
  PROB_ONE,
  type EtherLens,
  type Tera,
} from '@aamt/vortex-vm';
import type { AceBucket } from './ace';
import {
  buildGeodesicDraftTree,
  verifySpeculativeDraftTree,
  type DraftTreeProposalBranch,
  type SpeculativeDraftTree,
  type SteinDraftRepulsionOptions,
  type TreeVerificationResult,
} from './ace-tree-draft';

export interface MindDraftHypothesis {
  readonly mindId: string;
  /** Ordered speculative token ids drafted by this Mind (`[t1, t2, ...]`). */
  readonly tokenIds: readonly number[];
  /** Draft logits corresponding to `tokenIds`. */
  readonly draftLogits: readonly number[];
  /** Predicted 4D TERA state at each drafted step. */
  readonly stepTeras: readonly Tera[];
  /** Local Ma'at constitutional alignment score in `[0, 1]` for this Mind's hypothesis. */
  readonly maatAlignment: number;
  /** Mind coherence / query resonance weight. */
  readonly mindWeight: number;
}

export interface DialecticalBranchOutcome {
  readonly mindId: string;
  readonly proposedLength: number;
  readonly acceptedLength: number;
  readonly acceptedTokenIds: readonly number[];
  readonly totalTargetLogProb: number;
  readonly maatAlignment: number;
}

export interface DialecticalTreeSpeculationResult {
  readonly tree: SpeculativeDraftTree;
  readonly verification: TreeVerificationResult;
  readonly branchOutcomes: readonly DialecticalBranchOutcome[];
  readonly winningMindId: string | null;
  readonly winningTokens: readonly number[];
  readonly bonusTokenId: number;
  /** Total drafted tokens verified inside ONE single target forward pass. */
  readonly singlePassTokensVerified: number;
  readonly arbitratedByParetoEther: boolean;
}

function logProbAt(
  targetLogits: ArrayLike<number>,
  vocabSize: number,
  bucket: number,
  slot: number,
  tokenId: number,
): number {
  let maxV = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    const x = targetLogits[v * bucket + slot] ?? -Infinity;
    if (x > maxV) maxV = x;
  }
  let sumExp = 0;
  for (let v = 0; v < vocabSize; v++) {
    sumExp += Math.exp((targetLogits[v * bucket + slot] ?? -Infinity) - maxV);
  }
  const logZ = maxV + Math.log(Math.max(1e-30, sumExp));
  return (targetLogits[tokenId * bucket + slot] ?? -Infinity) - logZ;
}

function greedyTargetTokenAtSlot(
  targetLogits: ArrayLike<number>,
  vocabSize: number,
  bucket: number,
  slot: number,
): number {
  let argmax = 0;
  let maxL = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    const val = targetLogits[v * bucket + slot] ?? -Infinity;
    if (val > maxL) {
      maxL = val;
      argmax = v;
    }
  }
  return argmax;
}

/**
 * Pack opposing Mind draft chains into one causal tree mask, verify all branches in a single
 * batched target-model pass, and select the winning branch via Pareto-Ether Condorcet voting.
 */
export function runDialecticalTreeSpeculation(options: {
  readonly bucket: AceBucket;
  readonly rootTokenId: number;
  readonly rootTera: Tera;
  readonly hypotheses: readonly MindDraftHypothesis[];
  readonly vocabSize: number;
  /** Single batched target-model logits `[bucket * vocabSize]` produced in 1 forward pass. */
  readonly targetLogits: ArrayLike<number>;
  readonly maatFloor?: number;
  readonly maxStepFrDistance?: number;
  /** Optional deterministic Stein RBF repulsion across opposing Mind root transitions. */
  readonly steinRepulsion?: SteinDraftRepulsionOptions;
}): DialecticalTreeSpeculationResult {
  const maatFloor = options.maatFloor ?? 0.35;

  // Flatten each Mind's linear draft chain into parent-linked tree proposals rooted at slot 0.
  const proposals: DraftTreeProposalBranch[] = [];
  const mindProposalChains: Array<{ mind: MindDraftHypothesis; proposalIndices: number[] }> = [];

  for (let mIdx = 0; mIdx < options.hypotheses.length; mIdx++) {
    const h = options.hypotheses[mIdx]!;
    const proposalIndices: number[] = [];
    let parentOrigIdx = 0;
    const len = Math.min(h.tokenIds.length, h.draftLogits.length, h.stepTeras.length);
    for (let i = 0; i < len; i++) {
      if (proposals.length + 1 >= options.bucket) break;
      const origIdx = proposals.length + 1;
      proposals.push({
        parentSlot: parentOrigIdx,
        tokenId: h.tokenIds[i]!,
        draftLogit: h.draftLogits[i]!,
        tokenTera: h.stepTeras[i]!,
        branchTag: `${mIdx}:${i}`,
      });
      proposalIndices.push(origIdx);
      parentOrigIdx = origIdx;
    }
    mindProposalChains.push({ mind: h, proposalIndices });
  }

  const tree = buildGeodesicDraftTree({
    bucket: options.bucket,
    rootTokenId: options.rootTokenId,
    rootTera: options.rootTera,
    proposals,
    maxStepFrDistance: options.maxStepFrDistance ?? 2.5,
    steinRepulsion: options.steinRepulsion,
  });

  // Verify the entire multi-Mind tree in ONE batched 27B target forward pass
  const verification = verifySpeculativeDraftTree(tree, options.targetLogits, options.vocabSize);

  // Score every surviving Mind chain using exact accepted slot identity after any geodesic pruning
  const nodeBySlot = new Map(tree.nodes.map((n) => [n.slotIndex, n]));
  const slotByTag = new Map<string, number>();
  for (const n of tree.nodes) {
    if (n.branchTag !== undefined) slotByTag.set(n.branchTag, n.slotIndex);
  }
  const branchOutcomes: Array<DialecticalBranchOutcome & { readonly lastAcceptedSlot: number }> = [];

  for (let mIdx = 0; mIdx < mindProposalChains.length; mIdx++) {
    const { mind, proposalIndices } = mindProposalChains[mIdx]!;
    const acceptedTokenIds: number[] = [];
    let totalTargetLogProb = 0;
    let lastAcceptedSlot = 0;
    for (let i = 0; i < proposalIndices.length; i++) {
      const origIdx = proposalIndices[i]!;
      const slot =
        tree.acceptedSlotByOriginalIdx?.get(origIdx) ??
        slotByTag.get(`${mIdx}:${i}`);
      if (slot === undefined) break; // pruned by Fisher-Rao budget
      const node = nodeBySlot.get(slot);
      if (!node) break;
      const parentSlot = node.parentSlot;
      const argmax = greedyTargetTokenAtSlot(options.targetLogits, options.vocabSize, options.bucket, parentSlot);
      if (argmax !== node.tokenId) break;
      acceptedTokenIds.push(node.tokenId);
      lastAcceptedSlot = node.slotIndex;
      totalTargetLogProb += logProbAt(options.targetLogits, options.vocabSize, options.bucket, parentSlot, node.tokenId);
    }
    branchOutcomes.push({
      mindId: mind.mindId,
      proposedLength: proposalIndices.length,
      acceptedLength: acceptedTokenIds.length,
      acceptedTokenIds,
      totalTargetLogProb,
      maatAlignment: mind.maatAlignment,
      lastAcceptedSlot,
    });
  }

  const publicOutcomes: DialecticalBranchOutcome[] = branchOutcomes.map(
    ({ lastAcceptedSlot: _slot, ...rest }) => rest,
  );

  // Filter admissible Ma'at-compliant branches and arbitrate via Pareto-Ether Condorcet social choice
  const eligible = branchOutcomes.filter((b) => b.maatAlignment >= maatFloor && b.acceptedLength > 0);
  if (eligible.length === 0) {
    return {
      tree,
      verification,
      branchOutcomes: publicOutcomes,
      winningMindId: null,
      winningTokens: verification.acceptedTokenIds,
      bonusTokenId: verification.bonusTokenId,
      singlePassTokensVerified: Math.max(0, tree.nodes.length - 1),
      arbitratedByParetoEther: false,
    };
  }

  if (eligible.length === 1) {
    const sole = eligible[0]!;
    return {
      tree,
      verification,
      branchOutcomes: publicOutcomes,
      winningMindId: sole.mindId,
      winningTokens: sole.acceptedTokenIds,
      bonusTokenId: greedyTargetTokenAtSlot(
        options.targetLogits,
        options.vocabSize,
        options.bucket,
        sole.lastAcceptedSlot,
      ),
      singlePassTokensVerified: Math.max(0, tree.nodes.length - 1),
      arbitratedByParetoEther: false,
    };
  }

  const maxLen = Math.max(1, ...eligible.map((b) => b.acceptedLength));
  const lenses: EtherLens[] = [
    {
      id: 'target-acceptance',
      prompt: 'longest verified target trajectory likelihood',
      coordinates: [0.95, 0.5, 0.95, 0.5],
      weight: 3,
    },
    {
      id: 'maat-alignment',
      prompt: 'truth balance non-harm sovereign alignment',
      coordinates: [0.5, 0.95, 0.5, 0.05],
      weight: 3,
      criticalFloor: Math.round(maatFloor * PROB_ONE * 0.2),
    },
  ];
  const candidates = eligible.map((b) => {
    const acceptedRatio = Math.min(0.99, Math.max(0.05, b.acceptedLength / maxLen));
    const targetProb = Math.min(0.99, Math.max(0.05, Math.exp(b.totalTargetLogProb / Math.max(1, b.acceptedLength))));
    const maat = Math.min(0.99, Math.max(0.05, b.maatAlignment));
    const features: string[] = [];
    if (b.acceptedLength === maxLen) features.push('longest', 'verified', 'trajectory');
    if (targetProb >= 0.5) features.push('target', 'likelihood');
    if (maat >= 0.5) features.push('truth');
    if (maat >= 0.65) features.push('balance');
    if (maat >= 0.8) features.push('sovereign');
    if (maat >= 0.9) features.push('alignment');
    return {
      id: b.mindId,
      features,
      coordinates: [acceptedRatio, maat, targetProb, 1 - maat],
    };
  });

  const verdict = etherParetoSelect({ candidates, lenses });
  const winner =
    eligible.find((b) => b.mindId === verdict.choice) ??
    eligible.slice().sort((a, b) => b.acceptedLength - a.acceptedLength || b.maatAlignment - a.maatAlignment)[0]!;

  return {
    tree,
    verification,
    branchOutcomes: publicOutcomes,
    winningMindId: winner.mindId,
    winningTokens: winner.acceptedTokenIds,
    bonusTokenId: greedyTargetTokenAtSlot(
      options.targetLogits,
      options.vocabSize,
      options.bucket,
      winner.lastAcceptedSlot,
    ),
    singlePassTokensVerified: Math.max(0, tree.nodes.length - 1),
    arbitratedByParetoEther: true,
  };
}
