// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Two-stage code search: a coarse route on the TERA signature, then fine ranking by
 * embedding (Yare design §9, ADR-020).
 *
 * ```
 *   query { v, lens, text }
 *     │ coarse: near() — Fisher–Rao radius, lens-respecting, tier-reported;
 *     │         widened up the WP-34 zoom ladder until it holds k candidates
 *     ▼
 *   candidates ──▶ verify each one's YAEM binding ──▶ cosine against the query vector
 *     ▼
 *   hits: embedded candidates by similarity, then unembedded ones by distance
 * ```
 *
 * ## What WP-20 and WP-21 fix, and what they leave open
 *
 * WP-20 measured TERA-only recall@10 at 0.017, and WP-21 §5.1 draws the conclusion:
 * "The Meji/Odu levels *route*; the L3 whitened-residual … index is what retrieves."
 * So the coarse stage is a **gate**, not a score. The fine order is cosine similarity
 * alone. Coarse distance only breaks ties, and there is no weighted fusion of the two:
 * WP-20/21 specify none, and inventing a weight would claim a measurement nobody has
 * made. k defaults to 10, the k WP-20 reports.
 *
 * WP-21's one threshold, cosine > 0.95, governs consolidation (greedy meshing), not
 * retrieval. No retrieval threshold is specified, so none is applied. Whitening, which
 * WP-20 measured as a +11–27% recall@10 lever, is the port's job: it is fitted per
 * model, and Yare has no model.
 *
 * WP-20 §4.4 also measured the failure this design inherits: a coarse cell can drop
 * the target before the fine stage ever sees it (flat IVF retained only 0.55 at 1M).
 * That is why the coarse stage widens up the zoom ladder until it holds k candidates,
 * and why every result reports the radius it finally used.
 *
 * ## Invariants
 *
 * - **Lenses are respected.** Candidates come only from `near`, which matches the query's lens.
 * - **Tiers pass through untouched.** A reconstructed coordinate is never reported as declared.
 * - **Every vector is bound before use.** The embedding must name a bytecode record
 *   whose payload still hashes to that id, and its text must lead with that record's
 *   own signature line. Optionally it is also re-embedded and compared (`verify: 'reembed'`).
 *   A record that fails any check is refused: the search throws rather than ranking
 *   on a forged vector.
 * - **Vectors from different models are never compared.** Only embeddings under the
 *   query's model id are used. An embedding of the right model but the wrong dim is refused.
 * - **Without embeddings it is the coarse stage**, and the result says so.
 */

import {
  CONTEXT,
  RECORD_KIND_YARE_BYTECODE,
  RECORD_KIND_YARE_EMBEDDING,
  compareIds,
  idHex,
  identify,
  u32le,
  type Container,
  type LayerView,
  type Sha384,
} from '@aamt/container';
import { ZOOM, near, radius, type NearHit, type NearQuery, type Zoom } from './near';
import { readMeta } from './substrate';
import {
  EmbeddingError,
  checkVector,
  decodeEmbedding,
  signatureLine,
  type EmbeddingPort,
  type EmbeddingRecord,
} from './embedding';

/** WP-20 reports recall@10; it is the default depth. */
export const DEFAULT_K = 10;
/** The zoom ladder, narrowest first: the order the coarse stage widens in. */
const LADDER: readonly Zoom[] = (Object.keys(ZOOM) as Zoom[]).sort((a, b) => ZOOM[a] - ZOOM[b]);
/** How close a re-embedded vector must come to the stored one (cosine). */
const REEMBED_TOLERANCE = 1e-6;

export interface SearchQuery extends NearQuery {
  /** Text to embed through `options.port`. */
  readonly text?: string;
  /** A query vector computed elsewhere, under the named model. Takes precedence over `text`. */
  readonly embedding?: { readonly modelId: string; readonly vector: ArrayLike<number> };
}

export interface SearchOptions {
  /** Hash port: binds each embedding to its function's record id. */
  readonly sha384: Sha384;
  /** Embeds the query text, and re-embeds stored texts under `verify: 'reembed'`. */
  readonly port?: EmbeddingPort;
  /** How many hits to return. Default {@link DEFAULT_K}. */
  readonly k?: number;
  /** The first coarse radius. Default `'shell'`. */
  readonly zoom?: Zoom | number;
  /** Widen up the zoom ladder until the coarse stage holds `k` candidates. Default true. */
  readonly widen?: boolean;
  /** `'binding'` (default) checks id and signature; `'reembed'` also recomputes each candidate's vector. */
  readonly verify?: 'binding' | 'reembed';
  /**
   * How the candidates the coarse gate passed are ordered. `'similarity'` (default): by embedding
   * similarity alone, so the TERA distance that got them this far is discarded. `'fused'`: by TERA rank
   * and similarity rank together ({@link FUSION_K}), which keeps what a good TERA route knows and lets a
   * poor one be outvoted. Fusion happens inside the gate and over the embedded candidates only (ADR-025).
   */
  readonly rank?: 'similarity' | 'fused';
  /**
   * Under `rank: 'fused'`, how much the TERA rank counts against the similarity rank: the score is
   * `teraWeight/(FUSION_K + TERA rank) + 1/(FUSION_K + similarity rank)`. Default {@link DEFAULT_TERA_WEIGHT}. `0` is
   * similarity alone, 1 is equal weight, larger trusts the route more. Lower it when the route is known to be
   * poor: with equal weights a noisy route can drag down a good embedding (ADR-025).
   */
  readonly teraWeight?: number;
}

/**
 * Reciprocal-rank-fusion constant: a candidate scores `1/(FUSION_K + rank)` in each list. 60 is the value
 * the technique's authors recommend; it was not tuned here (ADR-024 §5, ADR-025).
 */
export const FUSION_K = 60;

/**
 * The default weight of the TERA rank under `rank: 'fused'`. A hedge between two measured regimes, not an
 * optimum: with a poor route equal weight (1) lowered recall@1 by up to 0.13 and 0.5 by up to 0.06; with an
 * informative route 1 gained most and 0.5 gained about three quarters of that (ADR-025).
 */
export const DEFAULT_TERA_WEIGHT = 0.5;

export interface SearchHit extends NearHit {
  /** Cosine similarity to the query vector; `null` when this function has no embedding under the query's model. */
  readonly similarity: number | null;
  /** The fused score `Σ 1/(FUSION_K + rank)`, present only under `rank: 'fused'` and only on embedded hits. */
  readonly score?: number;
}

export interface SearchResult {
  readonly hits: readonly SearchHit[];
  /** `'fine'` when at least one candidate was ranked by embedding. */
  readonly stage: 'fine' | 'coarse';
  /** Why the search stayed coarse, when it did. */
  readonly why?: string;
  /** The radius the coarse stage finally used, and its ladder name when it has one. */
  readonly zoom: Zoom | number;
  readonly radius: number;
  /** How many functions the coarse stage passed to the fine stage. */
  readonly candidates: number;
  /** Candidates with no embedding under the query's model. */
  readonly unembedded: number;
  readonly modelId?: string;
}

interface Entry {
  readonly index: number;
  readonly rec: EmbeddingRecord;
}
/** Decoded embedding records per opened code layer: target id (hex) → model id → entry. */
const tables = new WeakMap<LayerView, ReadonlyMap<string, ReadonlyMap<string, Entry>>>();

/**
 * Every `YAEM` record in `layer`, structurally checked. A record that does not decode,
 * that points at no bytecode record, or that repeats another's (target, model) is
 * refused: an ambiguous or dangling embedding is a forged or corrupt one.
 */
function embeddingTable(layer: LayerView): ReadonlyMap<string, ReadonlyMap<string, Entry>> {
  const cached = tables.get(layer);
  if (cached) return cached;
  const table = new Map<string, Map<string, Entry>>();
  for (const r of layer.records()) {
    if (r.kind !== RECORD_KIND_YARE_EMBEDDING) continue;
    const rec = decodeEmbedding(r.payload);
    const target = layer.get(rec.target);
    if (!target || target.kind !== RECORD_KIND_YARE_BYTECODE)
      throw new EmbeddingError(`embedding record ${r.index} names a function that is not in this layer.`);
    const key = idHex(rec.target);
    const byModel = table.get(key) ?? new Map<string, Entry>();
    if (byModel.has(rec.modelId))
      throw new EmbeddingError(
        `two embeddings under ${rec.modelId} claim the same function; refusing both rather than choosing.`,
      );
    byModel.set(rec.modelId, { index: r.index, rec });
    table.set(key, byModel);
  }
  tables.set(layer, table);
  return table;
}

/**
 * Check that `entry` describes the bytecode record `id`: the record's payload must still
 * hash to `id` (an opened container does not recheck ids on its own), and the embedded
 * text must lead with that record's own signature line.
 */
function verifyBinding(layer: LayerView, id: Uint8Array, entry: Entry, sha384: Sha384): void {
  const fn = layer.get(id)!;
  const recomputed = identify(sha384, CONTEXT.code, [u32le(RECORD_KIND_YARE_BYTECODE), fn.payload]);
  if (compareIds(recomputed, entry.rec.target) !== 0)
    throw new EmbeddingError(
      `embedding record ${entry.index} names a record whose bytecode no longer hashes to that id.`,
    );
  const line = signatureLine(readMeta(fn.payload));
  if (entry.rec.text.split('\n', 1)[0] !== line)
    throw new EmbeddingError(
      `embedding record ${entry.index} claims "${line}" but describes something else.`,
    );
}

/** Cosine similarity in f64. Both vectors are checked non-zero before this is called. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i]!;
    const y = b[i]!;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return dot / Math.sqrt(na * nb);
}

/** The coarse stage: `near` at `zoom`, widened up the ladder until it holds `k` candidates. */
function coarse(
  container: Container,
  query: NearQuery,
  zoom: Zoom | number,
  k: number,
  widen: boolean,
): { hits: NearHit[]; zoom: Zoom | number; radius: number } {
  let r = radius(zoom);
  let used = zoom;
  let hits = near(container, query, r);
  if (widen)
    for (const level of LADDER) {
      if (hits.length >= k) break;
      if (ZOOM[level] <= r) continue;
      r = ZOOM[level];
      used = level;
      hits = near(container, query, r);
    }
  return { hits, zoom: used, radius: r };
}

const byName = (a: NearHit, b: NearHit): number => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0);

/**
 * Find functions by meaning: coarse candidates from the TERA route, ranked by embedding
 * similarity when the query and the container both have embeddings under one model.
 */
export async function search(
  container: Container,
  query: SearchQuery,
  options: SearchOptions,
): Promise<SearchResult> {
  const k = options.k ?? DEFAULT_K;
  if (!Number.isInteger(k) || k < 1) throw new RangeError(`yare: k must be a positive integer, got ${k}.`);
  const teraWeight = options.teraWeight ?? DEFAULT_TERA_WEIGHT;
  if (!(Number.isFinite(teraWeight) && teraWeight >= 0))
    throw new RangeError(`yare: teraWeight must be a finite number >= 0, got ${String(teraWeight)}.`);
  const rank = options.rank ?? 'similarity';
  if (rank !== 'similarity' && rank !== 'fused')
    throw new RangeError(`yare: unknown rank '${String(rank)}'; use 'similarity' or 'fused'.`);
  const route = coarse(container, query, options.zoom ?? 'shell', k, options.widen ?? true);
  const base = { zoom: route.zoom, radius: route.radius, candidates: route.hits.length };
  const coarseOnly = (why: string, modelId?: string): SearchResult => ({
    ...base,
    hits: route.hits.slice(0, k).map((h) => ({ ...h, similarity: null })),
    stage: 'coarse',
    why,
    unembedded: route.hits.length,
    ...(modelId !== undefined ? { modelId } : {}),
  });

  let q: { modelId: string; vector: ArrayLike<number> } | undefined = query.embedding;
  if (!q && query.text !== undefined) {
    if (!options.port) throw new EmbeddingError('a text query needs an embedding port.');
    const [v] = await options.port.embed([query.text]);
    if (!v) throw new EmbeddingError('the port returned no vector for the query.');
    checkVector(v, options.port.dim, 'the query embedding');
    q = { modelId: options.port.modelId, vector: v };
  }
  if (!q) return coarseOnly('no query embedding');
  checkVector(q.vector, q.vector.length, 'the query embedding');

  const layer = container.layer('code');
  if (!layer) return coarseOnly('no code layer', q.modelId);
  const table = embeddingTable(layer);

  const embedded: { hit: NearHit; entry: Entry }[] = [];
  const unembedded: NearHit[] = [];
  for (const hit of route.hits) {
    const entry = table.get(idHex(hit.id))?.get(q.modelId);
    if (!entry) {
      unembedded.push(hit);
      continue;
    }
    verifyBinding(layer, hit.id, entry, options.sha384);
    if (entry.rec.vector.length !== q.vector.length)
      throw new EmbeddingError(
        `embedding record ${entry.index} under ${q.modelId} has dim ${entry.rec.vector.length}; the query has ${q.vector.length}.`,
      );
    embedded.push({ hit, entry });
  }
  if (embedded.length === 0)
    return coarseOnly(
      route.hits.length === 0 ? 'no candidates in range' : `no candidate has an embedding under ${q.modelId}`,
      q.modelId,
    );

  if (options.verify === 'reembed') {
    const port = options.port;
    if (!port || port.modelId !== q.modelId)
      throw new EmbeddingError(`re-embedding needs the port for ${q.modelId}.`);
    const again = await port.embed(embedded.map((e) => e.entry.rec.text));
    embedded.forEach((e, i) => {
      const v = again[i];
      if (
        !v ||
        v.length !== e.entry.rec.vector.length ||
        !(cosine(v, e.entry.rec.vector) >= 1 - REEMBED_TOLERANCE)
      )
        throw new EmbeddingError(
          `embedding record ${e.entry.index} does not match what ${q.modelId} gives for its own text.`,
        );
    });
  }

  const scored = embedded.map(({ hit, entry }) => ({ ...hit, similarity: cosine(q.vector, entry.rec.vector) }));
  const bySimilarity = (a: (typeof scored)[number], b: (typeof scored)[number]): number =>
    b.similarity - a.similarity || a.distance - b.distance || byName(a, b);
  let ranked: SearchHit[];
  if (rank === 'similarity') ranked = scored.sort(bySimilarity);
  else {
    // Both ranks are over the embedded candidates, so each runs 1..m. `scored` is in `near`'s order
    // (distance, then name), which is the TERA rank; sorting a copy gives the similarity rank.
    const simRank = new Map(scored.slice().sort(bySimilarity).map((h, i) => [idHex(h.id), i + 1]));
    ranked = scored
      .map((h, i): SearchHit => ({ ...h, score: teraWeight / (FUSION_K + i + 1) + 1 / (FUSION_K + simRank.get(idHex(h.id))!) }))
      .sort((a, b) => b.score! - a.score! || bySimilarity(a as never, b as never));
  }
  const rest: SearchHit[] = unembedded.map((h) => ({ ...h, similarity: null }));
  return {
    ...base,
    hits: [...ranked, ...rest].slice(0, k),
    stage: 'fine',
    unembedded: unembedded.length,
    modelId: q.modelId,
  };
}
