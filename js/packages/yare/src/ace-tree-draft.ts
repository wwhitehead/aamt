// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Speculative Tree-Attention ANE `<ios16>` MIL Compiler & Geodesic Tree Verifier (`@aamt/yare`).
 *
 * ## The Missing Gap in `ace-attention.ts` & `ace-draft.ts`
 *
 * 1. **`ace-attention.ts` (`buildSdpaProgram`) had no attention mask:**
 *    It emitted `sc = matmul(qh, kh) -> scs = mul(sc, scale) -> pr = softmax(scs)` with full
 *    bidirectional $S \times S$ attention — meaning it could neither enforce causal auto-regressive
 *    masking nor evaluate a speculative draft tree in a single ANE pass!
 * 2. **`ace-draft.ts` (`topDraftCandidates`) was flat 1-step only:**
 *    It selected top-$k$ candidates at a single position `tokenIndex`, with no tree parent pointers,
 *    no packed `[1, S, S]` causal tree mask for ANE `BLOBFILE` embedding, and no Fisher–Rao / TCM
 *    geodesic trajectory pruning across multi-token branches.
 *
 * ## What This Module Implements
 *
 * 1. **Speculative Draft Tree Topology & TCM Geodesic Branch Pruning (`buildGeodesicDraftTree`):**
 *    Constructs a rooted tree of candidate draft tokens fitting within static ANE bucket $S \in \{64, 256\}$,
 *    scores every branch along the Fisher–Rao $\theta$-geodesic with conservation invariant $\kappa$,
 *    and prunes incoherent subtrees before they consume ANE spatial lanes.
 * 2. **Packed IEEE-754 `fp16` Causal Tree Mask (`buildCausalTreeMask`):**
 *    Encodes the ancestor reachability relation $j \preceq_{\text{tree}} i$ into a tensor
 *    $M \in \{0, -65504\}^{1 \times S \times S}$ (where $-65504$ is the exact finite minimum of
 *    IEEE-754 binary16 so `softmax` drives non-ancestor weights to $0.0$ without `NaN`).
 * 3. **Masked Tree-SDPA `<ios16>` ANE MIL Compiler (`lowerAceTreeAttention`):**
 *    Embeds the tree mask `M` directly into the CoreML `weight.bin` chunk table (`0xDEADBEEF` chunk
 *    header + offset) and emits `sc_masked = add(x = scs, y = M)` immediately prior to `softmax`.
 * 4. **Single-Pass Longest-Accepted-Branch Verifier (`verifySpeculativeDraftTree`):**
 *    Verifies all draft branches in parallel against target logits from one masked ANE evaluation
 *    and extracts the longest accepted token trajectory plus the bonus continuation token.
 */

import {
  REFERENCE_TRANSCENDENTALS,
  dexp,
  frDist,
  geodesic,
  kappaProj,
  makeReg,
  oduIndex,
  type Tera,
  type TeraReg,
} from '@aamt/vortex-vm';
import { buildAceWeightBlob, lowerAceDense, type AceBucket, type AceDenseProgram } from './ace';

/** Exact finite negative minimum of IEEE-754 binary16 (`0xFBFF` = `-65504.0`). */
export const FP16_MASK_NEG_INF = -65504;

export interface SpeculativeTreeNode {
  /** Index of this node in the flattened sequence bucket $s \in [0, S)$. */
  readonly slotIndex: number;
  /** Parent slot index in $[0, s)$, or `-1` for root/prefix anchor nodes. */
  readonly parentSlot: number;
  /** Depth in the draft tree (`0` for the prefix root). */
  readonly depth: number;
  /** Candidate vocabulary token ID at this node. */
  readonly tokenId: number;
  /** Draft model log-probability or logit for this transition. */
  readonly draftLogit: number;
  /** Predicted `TeraReg` manifold state at this node along the $\theta$-geodesic. */
  readonly teraState: TeraReg;
  /** Discrete 256-Odu cell index at this node. */
  readonly oduCell: number;
  /** Cumulative Fisher–Rao path action $\sum d_{\text{FR}}$ from the prefix root. */
  readonly cumulativeFrAction: number;
  /** Optional caller-supplied branch tag preserved across geodesic pruning. */
  readonly branchTag?: string;
}

export interface DraftTreeProposalBranch {
  readonly parentSlot: number;
  readonly tokenId: number;
  readonly draftLogit: number;
  readonly tokenTera: Tera;
  /** Optional identity tag propagated onto the resulting `SpeculativeTreeNode`. */
  readonly branchTag?: string;
}

export interface SteinDraftRepulsionOptions {
  /** Enable deterministic Stein RBF repulsion across sibling branches sharing a `parentSlot` (default `true` when object passed). */
  readonly enabled?: boolean;
  /** Number of deterministic SVGD tangent steps per sibling group (default `4`). */
  readonly steps?: number;
  /** Step size `ε` in Fisher–Rao radians (default `0.20`). */
  readonly stepSize?: number;
  /** RBF kernel bandwidth `h > 0` in `exp(-||θ^j - θ^i||₂² / h)`; defaults to deterministic pairwise median heuristic. */
  readonly bandwidth?: number;
  /** Repulsive weight `T >= 0` scaling `∇_{θ^j} k(θ^j, θ^i)` (default `1.0`). */
  readonly temperature?: number;
  /** Harmonic anchor pull toward each sibling's raw geodesic proposal (default `0.30`). */
  readonly anchorStiffness?: number;
  /** Optional trace-4 diagonal mobility `[m_T, m_E, m_R, m_A]` (`m_d > 0`, default `[1, 1, 1, 1]`). */
  readonly mobility?: readonly [number, number, number, number];
}

export interface SpeculativeDraftTree {
  readonly bucket: AceBucket;
  /** Active nodes placed in slots `0 .. nodes.length - 1`. */
  readonly nodes: readonly SpeculativeTreeNode[];
  /** Number of branches pruned by the Fisher–Rao / $\Sigma_\kappa$ geodesic budget. */
  readonly prunedCount: number;
  /** Row-major `[bucket * bucket]` mask in `{0, -65504}`. */
  readonly maskMatrix: Float32Array;
  /** Number of distinct 256-Odu cells covered by active non-root draft branches. */
  readonly distinctBranchOduCount?: number;
  /** Maps original 1-based proposal index (`0` for root) to accepted `slotIndex` after pruning. */
  readonly acceptedSlotByOriginalIdx?: ReadonlyMap<number, number>;
}

const DRAFT_THETA_MIN = 0.02;
const DRAFT_THETA_MAX = Math.PI - 0.02;
const DRAFT_GOLDEN_ANGLE = 2.399963229728653;

/**
 * Deterministic Stein RBF repulsion across sibling `TeraReg` states in Fisher–Rao `θ`-space,
 * projected onto `TΣ_κ` via the exact Riemannian normal `n_d = cot(θ_d / 2)` and retracted onto
 * `Σ_κ` using `@aamt/vortex-vm`'s bit-reproducible `REFERENCE_TRANSCENDENTALS` (`dexp` + `fromTheta`).
 */
export function steinRepelDraftSiblings(
  siblings: readonly TeraReg[],
  options: SteinDraftRepulsionOptions = {},
  targetKappa?: number,
): TeraReg[] {
  const tr = REFERENCE_TRANSCENDENTALS;
  const N = siblings.length;
  if (N <= 1 || options.enabled === false) return [...siblings];

  const steps = Math.max(1, Math.floor(options.steps ?? 4));
  const eps = Math.max(1e-4, options.stepSize ?? 0.2);
  const temp = Math.max(0, options.temperature ?? 1.0);
  const stiffness = Math.max(0, options.anchorStiffness ?? 0.3);
  const mob: [number, number, number, number] = options.mobility
    ? [
        Math.max(1e-3, options.mobility[0]),
        Math.max(1e-3, options.mobility[1]),
        Math.max(1e-3, options.mobility[2]),
        Math.max(1e-3, options.mobility[3]),
      ]
    : [1, 1, 1, 1];

  const kappas = siblings.map((s) => targetKappa ?? s.kappa);
  const anchors = siblings.map(
    (s): [number, number, number, number] => [s.theta[0], s.theta[1], s.theta[2], s.theta[3]],
  );
  const thetas = anchors.map((a): [number, number, number, number] => [a[0], a[1], a[2], a[3]]);

  const projectTangent = (
    vel: readonly [number, number, number, number],
    th: readonly [number, number, number, number],
  ): [number, number, number, number] => {
    // v_d = fromTheta(θ_d) = sin²(θ_d/2), cos²(θ_d/2) = 1 - v_d => cot(θ_d/2) = √((1 - v_d) / v_d)
    const cot = (angle: number): number => {
      const clamped = Math.max(DRAFT_THETA_MIN, Math.min(DRAFT_THETA_MAX, angle));
      const v = Math.max(1e-6, Math.min(1 - 1e-6, tr.fromTheta(clamped)));
      return Math.sqrt((1 - v) / v);
    };
    const n0 = cot(th[0]);
    const n1 = cot(th[1]);
    const n2 = cot(th[2]);
    const n3 = cot(th[3]);
    const normSq = n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3;
    if (normSq <= 1e-18) return [vel[0], vel[1], vel[2], vel[3]];
    const sc = (vel[0] * n0 + vel[1] * n1 + vel[2] * n2 + vel[3] * n3) / normSq;
    return [vel[0] - sc * n0, vel[1] - sc * n1, vel[2] - sc * n2, vel[3] - sc * n3];
  };

  // Deterministic zero-RNG symmetry breaking when sibling tokens carry identical initial TERA
  const helmert: readonly (readonly [number, number, number, number])[] = [
    [1 / Math.SQRT2, -1 / Math.SQRT2, 0, 0],
    [1 / Math.sqrt(6), 1 / Math.sqrt(6), -2 / Math.sqrt(6), 0],
    [1 / Math.sqrt(12), 1 / Math.sqrt(12), 1 / Math.sqrt(12), -3 / Math.sqrt(12)],
  ];
  for (let i = 0; i < N; i++) {
    let dup = false;
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const ti = thetas[i]!;
      const tj = thetas[j]!;
      const d2 =
        (ti[0] - tj[0]) ** 2 +
        (ti[1] - tj[1]) ** 2 +
        (ti[2] - tj[2]) ** 2 +
        (ti[3] - tj[3]) ** 2;
      if (d2 < 1e-12) {
        dup = true;
        break;
      }
    }
    if (dup) {
      const idx = (i % 3);
      const sign = i % 2 === 0 ? 1 : -1;
      const scale = 1.5e-3 * sign * (1 + 0.25 * ((i * DRAFT_GOLDEN_ANGLE) % 1));
      const b = helmert[idx]!;
      const tang = projectTangent(
        [scale * mob[0] * b[0], scale * mob[1] * b[1], scale * mob[2] * b[2], scale * mob[3] * b[3]],
        thetas[i]!,
      );
      for (let d = 0; d < 4; d++) {
        thetas[i]![d] = Math.max(DRAFT_THETA_MIN, Math.min(DRAFT_THETA_MAX, thetas[i]![d]! + tang[d]!));
      }
    }
  }

  for (let step = 0; step < steps; step++) {
    let h = options.bandwidth;
    if (h === undefined || h <= 0) {
      const sqs: number[] = [];
      for (let i = 0; i < N; i++) {
        for (let j = i + 1; j < N; j++) {
          const ti = thetas[i]!;
          const tj = thetas[j]!;
          sqs.push(
            (ti[0] - tj[0]) ** 2 +
              (ti[1] - tj[1]) ** 2 +
              (ti[2] - tj[2]) ** 2 +
              (ti[3] - tj[3]) ** 2,
          );
        }
      }
      sqs.sort((a, b) => a - b);
      const med = sqs[Math.floor(sqs.length / 2)] ?? 0.25;
      h = Math.max(0.05, Math.min(4.0, med / Math.log(N + 1)));
    }

    const vels: [number, number, number, number][] = Array.from({ length: N }, () => [0, 0, 0, 0]);
    for (let i = 0; i < N; i++) {
      const ti = thetas[i]!;
      const acc: [number, number, number, number] = [0, 0, 0, 0];
      for (let j = 0; j < N; j++) {
        const tj = thetas[j]!;
        const aj = anchors[j]!;
        const d0 = ti[0] - tj[0];
        const d1 = ti[1] - tj[1];
        const d2 = ti[2] - tj[2];
        const d3 = ti[3] - tj[3];
        const distSq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        const kij = dexp(-Math.min(20, distSq / h));
        const rep = temp * (2 / h) * kij;
        acc[0] += kij * (-stiffness * (tj[0] - aj[0])) + rep * d0;
        acc[1] += kij * (-stiffness * (tj[1] - aj[1])) + rep * d1;
        acc[2] += kij * (-stiffness * (tj[2] - aj[2])) + rep * d2;
        acc[3] += kij * (-stiffness * (tj[3] - aj[3])) + rep * d3;
      }
      vels[i] = projectTangent(
        [(mob[0] * acc[0]) / N, (mob[1] * acc[1]) / N, (mob[2] * acc[2]) / N, (mob[3] * acc[3]) / N],
        ti,
      );
    }

    for (let i = 0; i < N; i++) {
      const ti = thetas[i]!;
      const vi = vels[i]!;
      const rawV: Tera = [
        tr.fromTheta(Math.max(DRAFT_THETA_MIN, Math.min(DRAFT_THETA_MAX, ti[0] + eps * vi[0]))),
        tr.fromTheta(Math.max(DRAFT_THETA_MIN, Math.min(DRAFT_THETA_MAX, ti[1] + eps * vi[1]))),
        tr.fromTheta(Math.max(DRAFT_THETA_MIN, Math.min(DRAFT_THETA_MAX, ti[2] + eps * vi[2]))),
        tr.fromTheta(Math.max(DRAFT_THETA_MIN, Math.min(DRAFT_THETA_MAX, ti[3] + eps * vi[3]))),
      ];
      const retracted = kappaProj(rawV, kappas[i]!, tr);
      const reg = makeReg(retracted, tr);
      thetas[i] = [reg.theta[0], reg.theta[1], reg.theta[2], reg.theta[3]];
    }
  }

  return thetas.map((ti, i) => {
    const rawV: Tera = [
      tr.fromTheta(ti[0]),
      tr.fromTheta(ti[1]),
      tr.fromTheta(ti[2]),
      tr.fromTheta(ti[3]),
    ];
    return makeReg(kappaProj(rawV, kappas[i]!, tr), tr);
  });
}

/**
 * Build a causal tree mask $M \in \{0, -65504\}^{S \times S}$ from a list of parent pointers:
 * - Slot $i$ attends to slot $j$ ($M[i, j] = 0$) iff $j = i$ or $j$ is an ancestor of $i$ in the tree.
 * - Unused padding slots $i \ge \text{activeCount}$ attend only to themselves ($M[i, i] = 0$) so
 *   `softmax` over every row is strictly well-defined and free of `0/0` `NaN`s on the ANE.
 */
export function buildCausalTreeMask(
  parentSlots: readonly number[],
  bucket: AceBucket,
): Float32Array {
  if (parentSlots.length > bucket) {
    throw new Error(
      `ace-tree-draft: active node count (${parentSlots.length}) exceeds bucket (${bucket}).`,
    );
  }
  const mask = new Float32Array(bucket * bucket);
  mask.fill(FP16_MASK_NEG_INF);

  for (let i = 0; i < bucket; i++) {
    // Every position attends to itself
    mask[i * bucket + i] = 0;
    if (i < parentSlots.length) {
      let curr = parentSlots[i]!;
      let guard = 0;
      while (curr >= 0 && curr < bucket && guard < bucket) {
        mask[i * bucket + curr] = 0;
        curr = curr < parentSlots.length ? parentSlots[curr]! : -1;
        guard++;
      }
    }
  }
  return mask;
}

/**
 * Construct a geodesic-pruned speculative draft tree from layered candidate proposals.
 * Each candidate's manifold state is stepped along the exact $\theta$-geodesic from its parent
 * and projected onto $\Sigma_\kappa$ (`targetKappa`); candidates exceeding `maxStepFrDistance`
 * are pruned along with their descendants.
 */
export function buildGeodesicDraftTree(options: {
  readonly bucket: AceBucket;
  readonly rootTokenId: number;
  readonly rootTera: Tera;
  readonly proposals: readonly DraftTreeProposalBranch[];
  readonly targetKappa?: number;
  readonly blendT?: number;
  readonly maxStepFrDistance?: number;
  /** Optional deterministic Stein RBF repulsion across sibling branches sharing a `parentSlot`. */
  readonly steinRepulsion?: SteinDraftRepulsionOptions;
}): SpeculativeDraftTree {
  const tr = REFERENCE_TRANSCENDENTALS;
  const blendT = options.blendT ?? 0.25;
  const maxStepFr = options.maxStepFrDistance ?? 1.85;
  const rootReg = makeReg(
    options.targetKappa !== undefined
      ? kappaProj(options.rootTera, options.targetKappa, tr)
      : options.rootTera,
    tr,
  );

  const nodes: SpeculativeTreeNode[] = [
    {
      slotIndex: 0,
      parentSlot: -1,
      depth: 0,
      tokenId: options.rootTokenId,
      draftLogit: 0,
      teraState: rootReg,
      oduCell: oduIndex(rootReg),
      cumulativeFrAction: 0,
    },
  ];

  // Map from original proposal index (1-based, with 0 = root) to accepted slotIndex
  const acceptedSlotByOriginalIdx = new Map<number, number>([[0, 0]]);
  let prunedCount = 0;

  if (!options.steinRepulsion || options.steinRepulsion.enabled === false) {
    for (let idx = 0; idx < options.proposals.length; idx++) {
      if (nodes.length >= options.bucket) {
        prunedCount += options.proposals.length - idx;
        break;
      }
      const prop = options.proposals[idx]!;
      const mappedParent = acceptedSlotByOriginalIdx.get(prop.parentSlot);
      if (mappedParent === undefined) {
        // Parent was pruned, so entire subtree is pruned
        prunedCount++;
        continue;
      }
      const parentNode = nodes[mappedParent]!;
      const tokReg = makeReg(prop.tokenTera, tr);
      const geoStepped = geodesic(parentNode.teraState, tokReg, blendT, tr);
      const steppedV =
        options.targetKappa !== undefined
          ? kappaProj(geoStepped.v, options.targetKappa, tr)
          : geoStepped.v;
      const nextReg = makeReg(steppedV, tr);
      const stepFr = frDist(parentNode.teraState, nextReg);

      if (stepFr > maxStepFr) {
        prunedCount++;
        continue;
      }

      const slotIndex = nodes.length;
      acceptedSlotByOriginalIdx.set(idx + 1, slotIndex);
      nodes.push({
        slotIndex,
        parentSlot: mappedParent,
        depth: parentNode.depth + 1,
        tokenId: prop.tokenId,
        draftLogit: prop.draftLogit,
        teraState: nextReg,
        oduCell: oduIndex(nextReg),
        cumulativeFrAction: parentNode.cumulativeFrAction + stepFr,
        ...(prop.branchTag !== undefined ? { branchTag: prop.branchTag } : {}),
      });
    }
  } else {
    // Group proposals by original parentSlot so sibling hypotheses repel in θ-space before descending
    const childrenByOrigParent = new Map<number, Array<{ idx: number; prop: DraftTreeProposalBranch }>>();
    for (let idx = 0; idx < options.proposals.length; idx++) {
      const prop = options.proposals[idx]!;
      const list = childrenByOrigParent.get(prop.parentSlot) ?? [];
      list.push({ idx, prop });
      childrenByOrigParent.set(prop.parentSlot, list);
    }

    // Traverse breadth-first from root (origIdx = 0) while preserving proposal order for slot indices
    const resolvedRegByIdx = new Map<number, TeraReg>();
    const parentQueue: number[] = [0];
    for (let qi = 0; qi < parentQueue.length; qi++) {
      const origParent = parentQueue[qi]!;
      const kids = childrenByOrigParent.get(origParent);
      if (!kids || kids.length === 0) continue;
      const parentReg = origParent === 0 ? rootReg : resolvedRegByIdx.get(origParent);
      if (!parentReg) continue;

      const rawSiblings = kids.map(({ prop }) => {
        const tokReg = makeReg(prop.tokenTera, tr);
        const geoStepped = geodesic(parentReg, tokReg, blendT, tr);
        const steppedV =
          options.targetKappa !== undefined
            ? kappaProj(geoStepped.v, options.targetKappa, tr)
            : geoStepped.v;
        return makeReg(steppedV, tr);
      });

      const repelledSiblings = steinRepelDraftSiblings(
        rawSiblings,
        options.steinRepulsion,
        options.targetKappa ?? parentReg.kappa,
      );

      for (let k = 0; k < kids.length; k++) {
        const { idx } = kids[k]!;
        const candidateReg = repelledSiblings[k]!;
        if (frDist(parentReg, candidateReg) <= maxStepFr) {
          resolvedRegByIdx.set(idx + 1, candidateReg);
          parentQueue.push(idx + 1);
        }
      }
    }

    for (let idx = 0; idx < options.proposals.length; idx++) {
      if (nodes.length >= options.bucket) {
        prunedCount += options.proposals.length - idx;
        break;
      }
      const prop = options.proposals[idx]!;
      const mappedParent = acceptedSlotByOriginalIdx.get(prop.parentSlot);
      const nextReg = resolvedRegByIdx.get(idx + 1);
      if (mappedParent === undefined || !nextReg) {
        prunedCount++;
        continue;
      }
      const parentNode = nodes[mappedParent]!;
      const stepFr = frDist(parentNode.teraState, nextReg);
      const slotIndex = nodes.length;
      acceptedSlotByOriginalIdx.set(idx + 1, slotIndex);
      nodes.push({
        slotIndex,
        parentSlot: mappedParent,
        depth: parentNode.depth + 1,
        tokenId: prop.tokenId,
        draftLogit: prop.draftLogit,
        teraState: nextReg,
        oduCell: oduIndex(nextReg),
        cumulativeFrAction: parentNode.cumulativeFrAction + stepFr,
        ...(prop.branchTag !== undefined ? { branchTag: prop.branchTag } : {}),
      });
    }
  }

  const maskMatrix = buildCausalTreeMask(
    nodes.map((n) => n.parentSlot),
    options.bucket,
  );
  const distinctBranchOduCount = new Set(nodes.slice(1).map((n) => n.oduCell)).size;

  return {
    bucket: options.bucket,
    nodes,
    prunedCount,
    maskMatrix,
    distinctBranchOduCount,
    acceptedSlotByOriginalIdx,
  };
}

export interface AceTreeAttentionSpec {
  readonly name: string;
  readonly bucket: AceBucket;
  readonly channels: number;
  readonly heads: number;
  /** Row-major `[3 * channels][channels]`: Q, K, V projections. */
  readonly qkvWeight: ArrayLike<number>;
  /** Optional row-major `[channels][channels]` output projection. */
  readonly outWeight?: ArrayLike<number>;
  /** Row-major `[bucket * bucket]` causal or tree mask in `{0, -65504}`. */
  readonly treeMask: ArrayLike<number>;
}

export interface AceTreeAttentionProgram {
  readonly name: string;
  readonly bucket: AceBucket;
  readonly channels: number;
  readonly heads: number;
  readonly headDim: number;
  /** Masked `<ios16>` SDPA MIL program with `M` baked into `weight.bin` and applied via `add(x = scs, y = M)`. */
  readonly sdpaMasked: AceDenseProgram;
  readonly qkv: AceDenseProgram;
  readonly out?: AceDenseProgram;
}

export function validateAceTreeAttentionSpec(spec: AceTreeAttentionSpec): void {
  const { channels, heads, bucket } = spec;
  if (!Number.isInteger(channels) || channels < 8 || channels % 8 !== 0) {
    throw new Error('ace-tree-draft: channels must be a multiple of 8, at least 8.');
  }
  if (!Number.isInteger(heads) || heads < 1 || channels % heads !== 0) {
    throw new Error('ace-tree-draft: heads must be a positive integer dividing channels.');
  }
  if (spec.qkvWeight.length !== 3 * channels * channels) {
    throw new Error(
      `ace-tree-draft: qkvWeight has ${spec.qkvWeight.length} values; expected ${3 * channels * channels}.`,
    );
  }
  if (spec.outWeight && spec.outWeight.length !== channels * channels) {
    throw new Error(
      `ace-tree-draft: outWeight has ${spec.outWeight.length} values; expected ${channels * channels}.`,
    );
  }
  if (spec.treeMask.length !== bucket * bucket) {
    throw new Error(
      `ace-tree-draft: treeMask has ${spec.treeMask.length} values; expected ${bucket * bucket}.`,
    );
  }
}

/**
 * Lower a Tree-Masked Attention block into a single Apple Neural Engine `<ios16>` MIL program
 * with the `[1, S, S]` causal/tree attention mask packed directly as an `fp16` `BLOBFILE` constant.
 */
export function lowerAceTreeAttention(spec: AceTreeAttentionSpec): AceTreeAttentionProgram {
  validateAceTreeAttentionSpec(spec);
  const { channels, heads, bucket } = spec;

  const headDim = channels / heads;
  const rows = (offset: number): Float32Array => {
    const out = new Float32Array(channels * channels);
    for (let i = 0; i < out.length; i++) out[i] = spec.qkvWeight[offset * channels * channels + i] ?? 0;
    return out;
  };

  // Pack Wq, Wk, Wv, treeMask M [1, bucket, bucket], and optional Wo into weight.bin
  const tensors = [
    { weight: rows(0), inChannels: channels, outChannels: channels },
    { weight: rows(1), inChannels: channels, outChannels: channels },
    { weight: rows(2), inChannels: channels, outChannels: channels },
    { weight: spec.treeMask, inChannels: bucket, outChannels: bucket },
    ...(spec.outWeight ? [{ weight: spec.outWeight, inChannels: channels, outChannels: channels }] : []),
  ];
  const { blob, offsets } = buildAceWeightBlob(tensors);

  const wMat = (name: string, index: number): string =>
    `        tensor<fp16, [${channels}, ${channels}]> ${name} = const()[name = tensor<string, []>("${name}"), ` +
    `val = tensor<fp16, [${channels}, ${channels}]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), ` +
    `offset = tensor<uint64, []>(${offsets[index]})))];`;

  const wMask =
    `        tensor<fp16, [1, ${bucket}, ${bucket}]> M = const()[name = tensor<string, []>("M"), ` +
    `val = tensor<fp16, [1, ${bucket}, ${bucket}]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), ` +
    `offset = tensor<uint64, []>(${offsets[3]})))];`;

  const lines = [
    `program(1.0)`,
    `[buildInfo = dict<tensor<string, []>, tensor<string, []>>({{"coremlc-version", "3505.4.1"}})]`,
    `{`,
    `    func main<ios16>(tensor<fp16, [1, ${channels}, 1, ${bucket}]> x) {`,
    `        tensor<int32,[3]> sh = const()[name = tensor<string, []>("sh"), val = tensor<int32,[3]>([1, ${channels}, ${bucket}])];`,
    `        tensor<int32,[3]> hs = const()[name = tensor<string, []>("hs"), val = tensor<int32,[3]>([${heads}, ${headDim}, ${bucket}])];`,
    `        tensor<int32,[3]> hp = const()[name = tensor<string, []>("hp"), val = tensor<int32,[3]>([0, 2, 1])];`,
    `        tensor<int32,[4]> sh4 = const()[name = tensor<string, []>("sh4"), val = tensor<int32,[4]>([1, ${channels}, 1, ${bucket}])];`,
    `        tensor<int32, []> ax = const()[name = tensor<string, []>("ax"), val = tensor<int32, []>(-1)];`,
    `        tensor<bool, []> f = const()[name = tensor<string, []>("f"), val = tensor<bool, []>(false)];`,
    `        tensor<bool, []> t = const()[name = tensor<string, []>("t"), val = tensor<bool, []>(true)];`,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> x3 = reshape(shape = sh, x = x)[name = tensor<string, []>("x3")];`,
    wMat('Wq', 0),
    wMat('Wk', 1),
    wMat('Wv', 2),
    wMask,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> q = matmul(transpose_x = f, transpose_y = f, x = Wq, y = x3)[name = tensor<string, []>("q")];`,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> k = matmul(transpose_x = f, transpose_y = f, x = Wk, y = x3)[name = tensor<string, []>("k")];`,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> v = matmul(transpose_x = f, transpose_y = f, x = Wv, y = x3)[name = tensor<string, []>("v")];`,
    `        tensor<fp16, [${heads}, ${headDim}, ${bucket}]> qh = reshape(shape = hs, x = q)[name = tensor<string, []>("qh")];`,
    `        tensor<fp16, [${heads}, ${headDim}, ${bucket}]> kh = reshape(shape = hs, x = k)[name = tensor<string, []>("kh")];`,
    `        tensor<fp16, [${heads}, ${headDim}, ${bucket}]> vh = reshape(shape = hs, x = v)[name = tensor<string, []>("vh")];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${bucket}]> sc = matmul(transpose_x = t, transpose_y = f, x = qh, y = kh)[name = tensor<string, []>("sc")];`,
    `        tensor<fp16, []> scale = const()[name = tensor<string, []>("scale"), val = tensor<fp16, []>(${1 / Math.sqrt(headDim)})];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${bucket}]> scs = mul(x = sc, y = scale)[name = tensor<string, []>("scs")];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${bucket}]> scm = add(x = scs, y = M)[name = tensor<string, []>("scm")];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${bucket}]> pr = softmax(axis = ax, x = scm)[name = tensor<string, []>("pr")];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${headDim}]> ct = matmul(transpose_x = f, transpose_y = f, x = pr, y = vh)[name = tensor<string, []>("ct")];`,
    `        tensor<fp16, [${heads}, ${headDim}, ${bucket}]> ctt = transpose(perm = hp, x = ct)[name = tensor<string, []>("ctt")];`,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> c3 = reshape(shape = sh, x = ctt)[name = tensor<string, []>("c3")];`,
  ];

  let previous = 'c3';
  if (spec.outWeight) {
    lines.push(wMat('Wo', 4));
    lines.push(
      `        tensor<fp16, [1, ${channels}, ${bucket}]> o = matmul(transpose_x = f, transpose_y = f, x = Wo, y = c3)[name = tensor<string, []>("o")];`,
    );
    previous = 'o';
  }
  lines.push(
    `        tensor<fp16, [1, ${channels}, 1, ${bucket}]> y = reshape(shape = sh4, x = ${previous})[name = tensor<string, []>("y")];`,
  );
  lines.push(`    } -> (y);`);
  lines.push('}');

  const qkv = lowerAceDense({
    name: `${spec.name}_qkv`,
    bucket,
    inputChannels: channels,
    layers: [{ weight: spec.qkvWeight, inChannels: channels, outChannels: 3 * channels }],
  });
  const out = spec.outWeight
    ? lowerAceDense({
        name: `${spec.name}_out`,
        bucket,
        inputChannels: channels,
        layers: [{ weight: spec.outWeight, inChannels: channels, outChannels: channels }],
      })
    : undefined;

  return {
    name: spec.name,
    bucket,
    channels,
    heads,
    headDim,
    sdpaMasked: {
      name: `${spec.name}_tree_sdpa`,
      bucket,
      inputChannels: channels,
      outputChannels: channels,
      layerCount: spec.outWeight ? 5 : 4,
      mil: `${lines.join('\n')}\n`,
      weights: blob,
      inputBytes: channels * bucket * 2,
      outputBytes: channels * bucket * 2,
    },
    qkv,
    ...(out ? { out } : {}),
  };
}

/**
 * Host reference for Tree-Masked Attention: strictly enforces `treeMask[s * bucket + t]` so
 * changing any descendant/sibling token $t \not\preceq_{\text{tree}} s$ has **zero** effect on
 * position $s$'s attention output.
 */
export function runAceTreeAttentionCpu(
  spec: AceTreeAttentionSpec,
  hidden: ArrayLike<number>,
): Float32Array {
  validateAceTreeAttentionSpec(spec);
  const { channels, heads, bucket, qkvWeight, outWeight, treeMask } = spec;
  if (hidden.length !== channels * bucket) {
    throw new Error(
      `ace-tree-draft: hidden has ${hidden.length} values; expected ${channels * bucket}.`,
    );
  }

  const qkv = new Float32Array(3 * channels * bucket);
  for (let o = 0; o < 3 * channels; o++) {
    for (let s = 0; s < bucket; s++) {
      let sum = 0;
      for (let i = 0; i < channels; i++) {
        sum += (qkvWeight[o * channels + i] ?? 0) * (hidden[i * bucket + s] ?? 0);
      }
      qkv[o * bucket + s] = sum;
    }
  }

  const headDim = channels / heads;
  const scale = 1 / Math.sqrt(headDim);
  const context = new Float32Array(channels * bucket);

  for (let h = 0; h < heads; h++) {
    const base = h * headDim;
    for (let s = 0; s < bucket; s++) {
      const scores = new Float64Array(bucket);
      let max = -Infinity;
      for (let t = 0; t < bucket; t++) {
        let dot = 0;
        for (let d = 0; d < headDim; d++) {
          const q = qkv[(base + d) * bucket + s] ?? 0;
          const k = qkv[(channels + base + d) * bucket + t] ?? 0;
          dot += q * k;
        }
        const maskedScore = dot * scale + (treeMask[s * bucket + t] ?? 0);
        scores[t] = maskedScore;
        if (maskedScore > max) max = maskedScore;
      }
      let sum = 0;
      for (let t = 0; t < bucket; t++) {
        const maskVal = treeMask[s * bucket + t] ?? 0;
        if (maskVal <= FP16_MASK_NEG_INF * 0.5) {
          scores[t] = 0;
        } else {
          scores[t] = Math.exp(scores[t]! - max);
          sum += scores[t]!;
        }
      }
      const inv = sum > 0 ? 1 / sum : 0;
      for (let d = 0; d < headDim; d++) {
        let value = 0;
        for (let t = 0; t < bucket; t++) {
          value += scores[t]! * inv * (qkv[(2 * channels + base + d) * bucket + t] ?? 0);
        }
        context[(base + d) * bucket + s] = value;
      }
    }
  }

  if (!outWeight) return context;
  const out = new Float32Array(channels * bucket);
  for (let o = 0; o < channels; o++) {
    for (let s = 0; s < bucket; s++) {
      let sum = 0;
      for (let i = 0; i < channels; i++) {
        sum += (outWeight[o * channels + i] ?? 0) * (context[i * bucket + s] ?? 0);
      }
      out[o * bucket + s] = sum;
    }
  }
  return out;
}

export interface TreeVerificationResult {
  /** Accepted slot sequence starting from `0` (root) down the longest verified branch. */
  readonly acceptedSlots: readonly number[];
  /** Accepted draft token IDs (excluding the root prefix token, plus the bonus target token). */
  readonly acceptedTokenIds: readonly number[];
  /** Number of draft tokens accepted in this single ANE verification step. */
  readonly acceptedDraftCount: number;
  /** The bonus token sampled/greedy-selected from the target logits at the deepest accepted node. */
  readonly bonusTokenId: number;
  /** Final `TeraReg` state at the tip of the accepted trajectory. */
  readonly terminalTeraState: TeraReg;
}

/**
 * Verify a speculative draft tree in a single pass against target model logits
 * (`targetLogits` in channel-major `[vocabSize][bucket]` layout).
 * At any parent slot $u$, the target model predicts `argmax_v targetLogits[v, u]`.
 * If a child $c$ of $u$ in the draft tree has `c.tokenId === targetArgmax(u)` (or if multiple
 * children match, the one with minimum cumulative Fisher–Rao action), verification advances to $c$.
 */
export function verifySpeculativeDraftTree(
  tree: SpeculativeDraftTree,
  targetLogits: ArrayLike<number>,
  vocabSize: number,
): TreeVerificationResult {
  const { bucket, nodes } = tree;
  if (targetLogits.length < vocabSize * bucket) {
    throw new Error(
      `ace-tree-draft: targetLogits has ${targetLogits.length} values; expected at least ${vocabSize * bucket}.`,
    );
  }

  const greedyTargetTokenAtSlot = (slot: number): number => {
    let bestId = 0;
    let bestLogit = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      const l = targetLogits[v * bucket + slot] ?? -Infinity;
      if (l > bestLogit) {
        bestLogit = l;
        bestId = v;
      }
    }
    return bestId;
  };

  // Build adjacency list of children per slot
  const childrenBySlot = new Map<number, SpeculativeTreeNode[]>();
  for (const node of nodes) {
    if (node.parentSlot >= 0) {
      const list = childrenBySlot.get(node.parentSlot) ?? [];
      list.push(node);
      childrenBySlot.set(node.parentSlot, list);
    }
  }

  const acceptedSlots: number[] = [0];
  const acceptedTokenIds: number[] = [];
  let currentSlot = 0;

  while (true) {
    const targetTok = greedyTargetTokenAtSlot(currentSlot);
    const children = childrenBySlot.get(currentSlot) ?? [];
    const matching = children
      .filter((c) => c.tokenId === targetTok)
      .sort((a, b) => a.cumulativeFrAction - b.cumulativeFrAction);

    if (matching.length === 0) {
      // No draft child matched the target token at currentSlot; emit targetTok as the bonus token
      acceptedTokenIds.push(targetTok);
      return {
        acceptedSlots,
        acceptedTokenIds,
        acceptedDraftCount: acceptedSlots.length - 1,
        bonusTokenId: targetTok,
        terminalTeraState: nodes[currentSlot]!.teraState,
      };
    }

    const bestChild = matching[0]!;
    acceptedSlots.push(bestChild.slotIndex);
    acceptedTokenIds.push(bestChild.tokenId);
    currentSlot = bestChild.slotIndex;
  }
}
