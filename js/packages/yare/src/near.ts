// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Finding code by meaning (Yare design §9, "The Geometry of Thought").
 *
 * Every function in a code layer may carry an `@tera` point. `near` returns the
 * functions within a radius of a query point, under the same metric and the same
 * named zoom ladder WP-34 defines for coordinate-addressed provenance:
 *
 *     wide (π) > region (0.9) > shell (0.3) > local (0.1) > exact (0.03)
 *
 * measured as the Fisher–Rao distance `‖θ(u) − θ(v)‖₂`, the VM's `frDist`.
 *
 * ## What this is, honestly
 *
 * This is the **coarse** stage of the design's two-stage retrieval. TERA alone is a
 * weak retriever: WP-20 measured recall@10 = 0.017 for memories by TERA
 * coordinate. The design pairs a coarse geometric route with fine ranking by
 * embedding (WP-21). This module is the coarse stage; `search.ts` adds the fine
 * stage over embeddings from an injected port (ADR-020), and with a v1.2 container
 * the coarse stage routes through the Odu index section (ADR-018). An `@tera` here is declared by the author, and each
 * hit reports its WP-34 tier, so a reconstructed coordinate is never presented as
 * a declared one.
 *
 * Lenses are respected: a query in one lens matches functions declared in that
 * lens, because two readings are never silently compared outside a duplex (§4).
 *
 * ## The tree route (ADR-023)
 *
 * A code layer packed with `treeIndex` also carries WP-23's adaptive Meji tree (container v1.3).
 * It answers the same question as the Odu index with a cell size that follows the data, so a
 * layer whose functions cluster reads far fewer records. `near` prefers it when it is there,
 * then the Odu index, then scans; `index: 'odu'` or `'tree'` names a route and raises if the
 * layer has no such section. Whichever route is used, the hits are the scan's, in the scan's order.
 *
 * ## The Odu route (ADR-018)
 *
 * When the code layer carries an Odu index (container v1.2), `near` reads only the
 * records in the Odu cells the query's ball can touch, instead of every record.
 * The index narrows; it does not decide: every candidate is still measured with
 * `frDist` and kept only if it is within the radius, exactly as in the scan. The
 * cell set is exact for the radius (`oduCellsWithin`), so the indexed search
 * returns the same hits, in the same order, as the scan — tested over random
 * queries and radii. A container without an index, or `{ index: false }`, scans.
 */

import { frDist, makeReg } from '@aamt/vortex-vm';
import {
  RECORD_KIND_YARE_BYTECODE,
  idHex,
  type Container,
  type LayerKind,
  type Lens as ContainerLens,
  type Tier,
} from '@aamt/container';
import { readMeta } from './substrate';

/** WP-34 §3's named zoom ladder, in Fisher–Rao units. */
export const ZOOM = { wide: Math.PI, region: 0.9, shell: 0.3, local: 0.1, exact: 0.03 } as const;
export type Zoom = keyof typeof ZOOM;

export interface NearQuery {
  /** Probability coordinates in `[0,1]⁴`. */
  readonly v: readonly [number, number, number, number];
  readonly lens: ContainerLens;
}

export interface NearHit {
  readonly id: Uint8Array;
  readonly module: string;
  readonly name: string;
  readonly distance: number;
  readonly tier: Tier;
  /** The `.aamt` layer the hit came from. */
  readonly layer?: LayerKind;
}

/** Resolve a zoom level or a raw radius. An unknown name raises rather than falling back (WP-34 §3). */
export function radius(zoom: Zoom | number): number {
  if (typeof zoom === 'number') {
    if (!(zoom >= 0) || !Number.isFinite(zoom))
      throw new RangeError(`yare: a radius must be a finite non-negative number, got ${zoom}.`);
    return zoom;
  }
  if (!Object.hasOwn(ZOOM, zoom))
    throw new RangeError(
      `yare: unknown zoom level '${String(zoom)}'; use ${Object.keys(ZOOM).join(', ')} or a number.`,
    );
  return ZOOM[zoom];
}

export interface NearOptions {
  /**
   * How to find candidates. `true` (default): the layer's tree if it has one, else its Odu index,
   * else a scan. `false`: always scan. `'odu'` / `'tree'`: that section, or an error if the layer
   * has none. The route changes how many records are read, never which are returned.
   */
  readonly index?: boolean | 'odu' | 'tree';
}

/** Functions in `container`'s code layer within `zoom` of `query`, nearest first. */
export function near(
  container: Container,
  query: NearQuery,
  zoom: Zoom | number = 'shell',
  options: NearOptions = {},
): NearHit[] {
  return nearLayer(container, 'code', query, zoom, options);
}

/**
 * Records in any manifold layer within `zoom` of `query`, nearest first.
 *
 * `code` keeps its YARB identity (module/function names); `experience` has no Yare metadata, so a
 * hit names the layer and the record id. The same metric and lens rule apply to both, which is what
 * lets one TERA coordinate search across the container's semantic layers.
 */
export function nearLayer(
  container: Container,
  layerName: LayerKind,
  query: NearQuery,
  zoom: Zoom | number = 'shell',
  options: NearOptions = {},
): NearHit[] {
  if (layerName !== 'code' && layerName !== 'experience') return [];
  const r = radius(zoom);
  if (query.v.length !== 4 || query.v.some((x) => !(x >= 0 && x <= 1)))
    throw new RangeError('yare: a query point is four probability coordinates in [0,1].');
  const q = makeReg(query.v);
  const layer = container.layer(layerName);
  if (!layer) return [];
  const hits: NearHit[] = [];
  const want = options.index ?? true;
  if (want !== true && want !== false && want !== 'odu' && want !== 'tree')
    throw new RangeError(`yare: unknown index route '${String(want)}'; use true, false, 'odu' or 'tree'.`);
  if (want === 'odu' && !layer.odu) throw new RangeError(`yare: this ${layerName} layer has no Odu index.`);
  if (want === 'tree' && !layer.tree) throw new RangeError(`yare: this ${layerName} layer has no tree index.`);
  const route =
    want === false ? null : want === 'odu' ? layer.odu : want === 'tree' ? layer.tree : (layer.tree ?? layer.odu);
  const records = route ? Array.from(route.candidates(query.v, r), (i) => layer.record(i)) : layer.records();
  for (const rec of records) {
    if (layerName === 'code' && rec.kind !== RECORD_KIND_YARE_BYTECODE) continue;
    if (rec.locator?.class !== 'manifold' || !rec.locator.tera) continue;
    if (rec.locator.lens !== query.lens) continue;
    const distance = frDist(q, makeReg(rec.locator.tera));
    if (distance > r) continue;
    const meta = layerName === 'code' ? readMeta(rec.payload) : { module: layerName, name: idHex(rec.id) };
    hits.push({ id: rec.id, module: meta.module, name: meta.name, distance, tier: rec.locator.tier, layer: layerName });
  }
  return hits.sort((a, b) => a.distance - b.distance || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
}

/** Search several manifold layers with one coordinate; code and experience by default. */
export function nearLayers(
  container: Container,
  query: NearQuery,
  layers: readonly LayerKind[] = ['code', 'experience'],
  zoom: Zoom | number = 'shell',
  options: NearOptions = {},
): NearHit[] {
  return layers
    .flatMap((layer) => nearLayer(container, layer, query, zoom, options))
    .sort((a, b) => a.distance - b.distance || (a.layer ?? '').localeCompare(b.layer ?? '') || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
}
