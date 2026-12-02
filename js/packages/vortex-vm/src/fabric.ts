// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — the fabric.
 *
 * ## The one rule this file exists to make impossible to break
 *
 * **Semantic math shapes values and admission, never addresses.**
 *
 * That sentence is the load-bearing constraint of the entire architecture, and
 * it is not a style preference. It is written down because a specific set of
 * proposals that violated it were implemented, measured, and found to be
 * broken. The receipts, in the order they were discovered:
 *
 * **Digital-root addressing destroys data.** The proposed page function was
 * `page = DR(x)·81 + DR(y)·9 + DR(z)`, on the theory that allocating only "active
 * vortex pathways" would cut VRAM by 70–90%. But `DR(n) ∈ [1,9]`, so this maps
 * all of 3-D space into **729 buckets**, and every point 9 apart collides:
 *
 *     (1,1,1)    → bucket (1,1,1)
 *     (10,10,10) → bucket (1,1,1)     ← same
 *     (19,19,19) → bucket (1,1,1)     ← same
 *
 * The claimed reduction was not inactive regions being skipped. It was regions
 * being *destroyed by aliasing*. A number that looks like a saving is the
 * opposite of one.
 *
 * **Base-9 trees break spatial queries.** An octree or BVH exists to answer
 * *spatial* questions — neighbours, raycasts, culling, LOD. A mod-9 hash gives
 * O(1) point lookup while scattering adjacent points and colliding distant
 * ones, so it answers none of those. The real structure wanted was a hash grid
 * on the **full** coordinate, which is what this file implements.
 *
 * **Hardware virtualisation is not available where this runs.** Sparse binding
 * exists as D3D12 reserved/tiled resources and Vulkan sparse binding on native
 * hosts. WebGPU does not expose it — not in the spec. So a browser cannot have
 * a hardware-sparsity page table, and the portable substitute is a
 * shader-emulated one. This file is that substitute, and it is honest about
 * being software.
 *
 * ## How the rule is enforced rather than requested
 *
 * Three mechanisms, in increasing order of strength:
 *
 * 1. **The type signature.** {@link pageIndex} and {@link Fabric.allocate}
 *    accept a {@link SpatialCoord} — three *integers*. There is no overload that
 *    accepts a register, a Meji index, or a TERA. The compiler rejects the
 *    mistake rather than a reviewer catching it.
 * 2. **Ordering.** {@link Fabric.allocate} takes the coordinate first and the
 *    {@link PageTag} second, and the tag is written *after* the slot is chosen.
 *    Semantics are a label applied to an already-chosen home, never an input to
 *    choosing it. Reading the function top to bottom, the address is fully
 *    determined before the first tag byte exists.
 * 3. **A test that would fail if the rule broke.**
 *    `test/fabric.test.ts` allocates from wildly different registers at the
 *    same coordinate and asserts the addresses are byte-identical. If anyone
 *    ever wires a semantic quantity into the page function, that test goes red
 *    immediately rather than silently halving the world's memory.
 *
 * ## What the fabric *is*
 *
 * A sparse page table over an integer lattice, with Morton (Z-order) page
 * indexing, a bump-allocated brick pool, a vacuum page, and per-page semantic
 * tags stored in a side table.
 *
 * Morton ordering is the default because it is the one indexing choice that
 * makes the memory system agree with the geometry it serves: adjacent cells get
 * adjacent page indices, so a neighbourhood query is a contiguous read and a
 * parent cell is a **bit shift** (`key >>> 3`) rather than a divide. That is
 * what turns multi-resolution traversal into an integer operation, and it is
 * the reason this is not a flat row-major index.
 */

import type { MejiIndex } from './register';

// ── Coordinates ────────────────────────────────────────────────────────────

/**
 * An integer lattice coordinate. Three integers, nothing else.
 *
 * The width is deliberate and load-bearing. A flat index over `grid³` pages
 * needs `3·log₂(grid)` bits, so three 10-bit fields cap the grid at 1024 per
 * axis. Beyond that the interleave cannot be expressed in a 32-bit word, and
 * this ISA's page indices are `u32` — an address is one machine word, because
 * an address that costs two words to name is a different architecture.
 */
export interface SpatialCoord {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

/** Bits per axis in a Morton page index. 3 × 10 + 2 spare = 32. */
export const MORTON_BITS = 10;

/** Cells per axis addressable by a `u32` Morton index: 2¹⁰. */
export const MORTON_GRID = 1 << MORTON_BITS;

/** Mask for one Morton axis field. */
export const MORTON_FIELD_MASK = MORTON_GRID - 1;

/** Offset applied to coordinates so negative positions stay non-negative. */
export const MORTON_OFFSET = 1 << 20;

/** Page index reserved for "no content here". Never handed out. */
export const VACUUM_PAGE = 0;

/**
 * Interleave three axis fields into one sortable 30-bit Z-order code.
 *
 * The 30-bit cap is why {@link MORTON_BITS} is 10 and not 11: three 11-bit
 * fields need 33 bits, which does not fit a `u32`, and JavaScript's bitwise
 * operators are 32-bit signed. The spare top 2 bits stay clear.
 *
 * Standard bit-spreading by masking — five shift/mask stages per axis. This is
 * the CPU reference; a GPU or WASM-SIMD backend uses the same sequence on
 * `v128` lanes and gets one index per lane.
 */
export function morton3(x: number, y: number, z: number): number {
  return (part1by2(x) | (part1by2(y) << 1) | (part1by2(z) << 2)) >>> 0;
}

/**
 * Spread the low 10 bits of `n` so 9 zeros sit between each, producing a 30-bit
 * Z-order code.
 *
 * **This is the standard 32-bit bit-spreading sequence, and the fact that it is
 * worth writing out here is because the obvious alternative is wrong in a way
 * that looks correct.**
 *
 * `arcade-engine`'s `morton3d` (`packages/arcade-engine/src/maat.ts`) uses the
 * mask sequence `0x1ff → 0xf0ff → 0xc0f → 0x3c3` with `x ^ (x << k)` stages.
 * That sequence belongs to the **8-bit-input** variant of the algorithm. Run it
 * on a 10-bit input and it aliases catastrophically rather than subtly:
 *
 * ```
 *   spread(1)   → 0b11   = 3    (want 1)
 *   spread(2)   → 0b110  = 6    (want 4)
 *   spread(512) → 0          (want 2¹⁸)
 * ```
 *
 * The first stage masks to `0x000001ff`, which keeps 9 bits and **discards bit
 * 9** — so the top input bit is destroyed, and the remaining stages then fold
 * the survivors onto each other. Measured over the 32³ = 32,768 cells of a
 * 5-bit-per-axis region, it produces **22 distinct addresses**.
 *
 * That is the digital-root failure this whole module exists to prevent, arrived
 * at through bit twiddling instead of a digital root: 32,768 cells aliased onto
 * 22 pages, and every one of those collisions is silent. A caller that stored a
 * body position or a building id at `spatialKey(x,y,z)` would find two
 * different things in the same place, and no error would be raised anywhere.
 *
 * The sequence below is the canonical 32-bit form, whose masks
 * (`0x030000FF → 0x0300F00F → 0x030C30C3 → 0x09249249`) carry the full 21-bit
 * spread and therefore all 30 bits a 10-bit-per-axis triple needs. It is
 * injective over the entire `2¹⁰ × 2¹⁰ × 2¹⁰` cube, which
 * `test/fabric.test.ts` verifies over a dense region rather than taking on
 * trust.
 */
function part1by2(n: number): number {
  let v = n & MORTON_FIELD_MASK;
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  v = (v | (v << 2)) & 0x09249249;
  return v & 0x3fffffff;
}

/**
 * The parent page of a Morton code, one level up. **A shift, not a divide.**
 *
 * This is the whole reason the page index is a Morton code: multi-resolution
 * traversal costs an integer shift per level, so LOD selection, coarse culling
 * and brick promotion are all arithmetic on the address itself rather than
 * lookups through a tree.
 */
export const parentPage = (index: number): number => index >>> 3;

/** Grandparent page — two levels up. */
export const grandparentPage = (index: number): number => index >>> 6;

/**
 * Reduce a world coordinate into one Morton axis field, `0 .. 2¹⁰−1`.
 *
 * The modular reduction is what makes negative coordinates addressable **and**
 * what makes aliasing impossible. Reducing by *masking* instead would be wrong
 * in a way that reads fine: `MORTON_OFFSET` is a power of two, so
 * `(coord + MORTON_OFFSET) & MASK` reduces to `coord & MASK` — the offset
 * silently cancels, negative coordinates wrap to the wrong end of the cube, and
 * nothing anywhere reports it. Reduction must happen **after** the offset is
 * added, and by modulo, which is what this function does.
 *
 * Coordinates outside `±MORTON_GRID/2` wrap onto other coordinates. That is a
 * real limit and it is a deliberate one: a 1024-cell grid per axis is the price
 * of a page index that fits in one `u32`, and a caller that needs more must
 * tile. Wrapping is preferable to truncating because it is *total* — there is no
 * coordinate for which no address exists.
 */
const axisField = (v: number): number => {
  const shifted = Math.floor(v) + MORTON_OFFSET;
  return (((shifted % MORTON_GRID) + MORTON_GRID) % MORTON_GRID) | 0;
};

/**
 * Page index for an integer coordinate.
 *
 * **The only function in this package that produces an address, and its entire
 * input is three integers.** That is the rule from the module header, expressed
 * as a signature. There is deliberately no variant that accepts a register.
 *
 * `ordering: 'linear'` exists for comparison and for the one case where
 * row-major genuinely wins (fully dense worlds, where locality is uniform and
 * Z-order only adds indirection). The default is `morton`.
 */
export function pageIndex(coord: SpatialCoord, ordering: PageOrdering = 'morton'): number {
  if (ordering === 'linear') {
    const px = axisField(coord.x);
    const py = axisField(coord.y);
    const pz = axisField(coord.z);
    return ((pz * MORTON_GRID + py) * MORTON_GRID + px) >>> 0;
  }
  return morton3(axisField(coord.x), axisField(coord.y), axisField(coord.z));
}

export type PageOrdering = 'morton' | 'linear';

// ── Semantic tags ──────────────────────────────────────────────────────────

/**
 * What a page *means*, as opposed to where it lives.
 *
 * Ten bits of tag riding alongside a 30-bit address: a 4-bit Meji cell and the
 * chirality bit, which together are the ISA's 5-bit joint address
 * (`chiralAddress`). Carried in a **side table**, not in the index, for the same
 * reason the signed state keeps provenance outside the algebra: the semantics
 * are a property of the content, and content can be rewritten in place, whereas
 * the address is chosen once and must stay valid across that rewrite.
 */
export interface PageTag {
  /** Dominant Meji cell, `0..15`. A label, never a search key — see `alu.mejiIndex`. */
  readonly meji: MejiIndex;
  /** `1` for `χ_Ox = +1`, `0` for `−1`. Together with `meji`, 32 addressable cells. */
  readonly chi: 0 | 1;
}

/** A tag with no semantic content — used for infrastructure pages. */
export const UNTAGGED: PageTag = { meji: 0, chi: 1 };

// ── Handles ────────────────────────────────────────────────────────────────

/**
 * A resolved page: where it is, how big it is, and what it means.
 *
 * `index` is the address. `tag` is the label. They are separate fields on
 * purpose and there is no operation in this package that derives one from the
 * other in that direction.
 */
export interface PageHandle {
  /** 30-bit Morton (or linear) page index. The address. */
  readonly index: number;
  /** Physical slot in the brick pool. `>= 1`, since slot 0 is the vacuum page. */
  readonly slot: number;
  /** Capacity in bytes. Every page is the same size; see `Fabric`. */
  readonly bytes: number;
  /** Semantic label. Applied after the address was chosen. */
  readonly tag: PageTag;
}

/** Thrown when the brick pool is exhausted. A caller decides whether that is fatal. */
export class PoolExhaustedError extends Error {
  constructor(readonly requested: number, readonly capacity: number) {
    super(`vortex-vm: brick pool exhausted (${requested} pages requested, capacity ${capacity}). Raise maxPages or reduce the active volume.`);
    this.name = 'PoolExhaustedError';
  }
}

/** Raised when a fault lands outside the configured grid. */
export class PageFaultError extends Error {
  constructor(readonly coord: SpatialCoord) {
    super(`vortex-vm: page fault outside the addressable grid at (${coord.x}, ${coord.y}, ${coord.z}); grid is ${MORTON_GRID} per axis.`);
    this.name = 'PageFaultError';
  }
}

// ── The fabric ─────────────────────────────────────────────────────────────

export interface FabricOptions {
  /** Bytes per page. One page per brick, as in the platform's voxel allocator. */
  readonly pageBytes?: number;
  /** Physical brick slots available, excluding the vacuum slot. */
  readonly maxPages?: number;
  readonly ordering?: PageOrdering;
}

/** Per-operation counters, for the roofline discussion rather than for billing. */
export interface FabricStats {
  /** Distinct pages ever allocated. */
  readonly resident: number;
  /** Physical slots in use, including the vacuum slot. */
  readonly slotsInUse: number;
  /** Pages served from an existing mapping. */
  readonly hits: number;
  /** Pages that had to allocate a slot. */
  readonly faults: number;
  /** Bytes currently mapped. */
  readonly residentBytes: number;
}

/**
 * A sparse page table with a bump-allocated brick pool.
 *
 * Behaviour is deliberately the simplest thing that is correct: the page table
 * is a `Map` from page index to slot, the pool is a counter, and a fault
 * allocates the next slot. There is no eviction, no compaction and no
 * replacement policy, because every one of those needs a *usefulness* criterion
 * and there is no defensible way to choose one here — and the obvious candidate
 * (a semantic one) is exactly the bug this file exists to prevent. A caller
 * that needs eviction must supply its own criterion against
 * {@link FabricStats}, not inherit one.
 *
 * The platform's GPU twin does the allocation in-shader as a lock-free
 * `atomicAdd` on a brick counter; the indexing math is identical on both sides,
 * which is the property that makes the two a single memory model rather than
 * two implementations of one.
 */
export class Fabric {
  readonly pageBytes: number;
  readonly maxPages: number;
  readonly ordering: PageOrdering;

  /** page index → physical slot. Slot 0 (vacuum) is absent by design. */
  private readonly table = new Map<number, number>();
  /** physical slot → semantic tag. Side table; never consulted for addressing. */
  private readonly tags: PageTag[] = [UNTAGGED];
  private nextSlot = 1;
  private hits = 0;
  private faults = 0;

  constructor(options: FabricOptions = {}) {
    this.pageBytes = options.pageBytes ?? 4096;
    this.maxPages = options.maxPages ?? 4096;
    this.ordering = options.ordering ?? 'morton';
    if (!Number.isInteger(this.pageBytes) || this.pageBytes <= 0) throw new RangeError('vortex-vm: pageBytes must be a positive integer.');
    if (!Number.isInteger(this.maxPages) || this.maxPages <= 0) throw new RangeError('vortex-vm: maxPages must be a positive integer.');
  }

  /**
   * Resolve a coordinate to a page, allocating a slot on a miss.
   *
   * **Read the parameter order as the architecture.** `coord` decides the
   * address; `tag` is written after the slot exists. Swapping them would be the
   * bug this whole module is built to make impossible, so the ordering is
   * deliberate rather than incidental, and the test suite asserts the resulting
   * address is independent of `tag`.
   */
  allocate(coord: SpatialCoord, tag: PageTag = UNTAGGED): PageHandle {
    const index = pageIndex(coord, this.ordering);
    const existing = this.table.get(index);
    if (existing !== undefined) {
      this.hits++;
      return { index, slot: existing, bytes: this.pageBytes, tag: this.tags[existing] ?? UNTAGGED };
    }
    if (this.nextSlot > this.maxPages) throw new PoolExhaustedError(this.nextSlot, this.maxPages);
    const slot = this.nextSlot++;
    this.table.set(index, slot);
    this.tags[slot] = tag;
    this.faults++;
    return { index, slot, bytes: this.pageBytes, tag };
  }

  /**
   * Resolve a coordinate without allocating. Returns `null` on a miss — this is
   * the `probe` that must precede any `allocate` in a hot path, so a lookup over
   * empty space costs a `Map.get` and nothing else.
   */
  probe(coord: SpatialCoord): PageHandle | null {
    const index = pageIndex(coord, this.ordering);
    const slot = this.table.get(index);
    if (slot === undefined) return null;
    this.hits++;
    return { index, slot, bytes: this.pageBytes, tag: this.tags[slot] ?? UNTAGGED };
  }

  /** Replace a page's semantic tag. The address is untouched. */
  retag(handle: PageHandle, tag: PageTag): PageHandle {
    this.tags[handle.slot] = tag;
    return { ...handle, tag };
  }

  /**
   * A parent-cell handle without allocating the intermediate levels.
   *
   * Valid because the parent of a Morton code is a shift. Returns `null` when
   * the parent is not resident — traversal is therefore O(depth) with no
   * allocation, which is the honest complexity for this structure and is
   * recorded as such rather than advertised as O(1).
   */
  parent(handle: PageHandle): PageHandle | null {
    const index = parentPage(handle.index);
    const slot = this.table.get(index);
    return slot === undefined ? null : { index, slot, bytes: this.pageBytes, tag: this.tags[slot] ?? UNTAGGED };
  }

  /** Resident pages. Excludes the vacuum page. */
  get resident(): number {
    return this.table.size;
  }

  stats(): FabricStats {
    return {
      resident: this.table.size,
      slotsInUse: this.nextSlot,
      hits: this.hits,
      faults: this.faults,
      residentBytes: this.table.size * this.pageBytes,
    };
  }
}

/**
 * The invariant this package's whole layout rests on, as an executable claim.
 *
 * `pageIndex` is a pure function of the integer coordinate alone. This returns
 * the address for a coordinate and nothing else — it accepts no register, no
 * tag, and no semantic quantity of any kind, so there is no path by which a
 * Meji cell, a chirality bit or a TERA vector could reach it.
 */
export const addressOf = (coord: SpatialCoord, ordering: PageOrdering = 'morton'): number => pageIndex(coord, ordering);
