// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * `@aamt/vortex-vm` — the Vortex virtual hardware stack.
 *
 * ## What this package is
 *
 * A specification and a verifying reference implementation of a virtual
 * hardware architecture for the Vortex engine: a **typed register file**, a
 * **closed-form ALU**, an **instruction encoding**, and a **fabric** that keeps
 * semantics out of addresses.
 *
 * It is the load-bearing artifact that every other binding needs — the WGSL
 * kernels, the WASM-SIMD edge datapath, the shared-weight session pool, the
 * game simulation — because all four must agree on what the machine *means*
 * before any of them can be fast. A kernel proved against nothing is a kernel
 * that is merely plausible.
 *
 * ## The three layers, and the line between them
 *
 * ```
 *   SEMANTIC ── TERA as a typed REGISTER, in angle coordinates
 *               Meji / Odu / 6-bit state as u8 cells
 *               signed ternary z=(p,a,c) as a packed u32
 *               gates as ALU ops: proj_κ, RI, entropy, chirality, argmax
 *                    │
 *                    │  the boundary — see below
 *                    ▼
 *   FABRIC ──── contiguous, coalesced, Morton-ordered pages
 *               integer lattice coordinates in, an address out
 *               TERA is a TAG on a page, never a computed offset
 * ```
 *
 * **The line: semantic math shapes values and admission, never addresses.** If a
 * proposal uses TERA, a Meji cell, a digital root or a chirality bit to compute a
 * buffer offset, it is in the wrong layer. That sentence exists because a
 * specific set of proposals that violated it were implemented and measured, and
 * every one of them was broken — one of them by an amount that looked like a
 * large saving. `ARCHITECTURE.md` carries all seven receipts; the short version
 * is that the most plausible-sounding one mapped all of 3-D space into 729
 * buckets and called the resulting data loss a memory reduction.
 *
 * This package does not merely document the rule. It makes the violation hard to
 * write: {@link pageIndex} and {@link Fabric.allocate} accept
 * {@link SpatialCoord} — three integers — and no overload takes a register, so
 * the compiler rejects the mistake instead of a reviewer catching it. The
 * instruction encoding has no addressing modes for the same reason.
 *
 * ## Why a TERA register is stored in angle coordinates
 *
 * `θ_d = 2·arcsin√v_d ∈ [0,π]`, not `v_d ∈ [0,1]`.
 *
 * The Fisher information metric is **flat in `θ`**. So the geodesic between two
 * registers is a straight line and the distance is a Euclidean norm:
 *
 * ```
 *   d_FR(u,v) = ‖θ(u) − θ(v)‖₂
 *   geodesic   = θ(u) + t·(θ(v) − θ(u))
 * ```
 *
 * Two `v128` instructions each, with **no transcendental in the loop**. In `v`
 * the metric is curved, both of those need four `arcsin` and four `sqrt`, and
 * the "geodesic" stops being one. Everything else in the machine works in `v`
 * (per-axis readouts, `RI`, entropy, Meji) or in `u = log v` (the `Σ_κ`
 * projection, where the conservation constraint becomes a hyperplane) — three
 * coordinate systems, each used where it is flat, never mixed. The corpus is
 * explicit that the metrics differ by up to 0.22 Fisher–Rao units off the
 * midpoint and that conflating them is a measured error.
 *
 * ## What is closed form here, and what is not
 *
 * Every ALU operation is closed form and parameterless. That is what makes this
 * a datapath: a tick advances every register by a fixed sequence of IEEE-754
 * basic ops plus at most a few port calls, so a world hash stays stable and a
 * model may **propose** an impulse without ever being able to write the result.
 *
 * Where the corpus has a fitted constant, it arrives as a *named parameter* —
 * `floor` on `vetoed`, not a `0.15` masquerading as a law. Where it has an
 * unmeasured proposal, the operation is absent and the absence is recorded in
 * `ABSENT_BY_DESIGN` with the reason. A weight read-out is allowed only from frozen,
 * content-addressed tensors at static offsets (class `0x9`, ADR-015), plus one typed
 * gather whose row is a host-supplied integer (`W_ROW4`, ADR-021). MoE dispatch is absent because the corpus
 * says its router "picks a name, not different weights"; simplex routing is
 * absent because its paper states "no result in §4, §9, or §12 has been
 * measured."
 *
 * ## Determinism
 *
 * No clocks, no `Math.random`, no `Date`, no `Math.sin`/`cos`/`asin`, no
 * allocation-order dependence. The transcendentals are a declared, swappable
 * port, and the reference port is **tabled** — including `asin`, whose
 * platform-function use is a gap the source repo's own comments call out. The
 * measured worst-case round-trip error through the register format is 1.47e-7,
 * below `f32` resolution and identical on every engine, and the conservation
 * constant `κ` is cached on the register precisely so the machine's core
 * invariant never depends on that lossy conversion.
 *
 * ## Boundaries
 *
 * No dependencies. No `three`, no React, no DOM, no `node:*` — the same code
 * runs unchanged in a Kernel worker, in the renderer, in the GPU host, and under
 * vitest. ESLint enforces this the way it does for `arcade-engine`.
 *
 * `packages/arcade-engine/src/nature.ts` implements the same algebra
 * independently, and `test/parity.test.ts` proves the two agree to ≤1e-6 against
 * 200 fixtures generated by running the reference implementation directly. That
 * reimplementation-plus-generated-fixtures pattern is deliberate: it is the only
 * way a second implementation can be known to be the same function rather than a
 * lookalike that drifts by a few ulps and corrupts a world hash in a way no test
 * on its own output would catch.
 */

export * from './register';
export * from './deterministic';
export * from './alu';
export * from './fabric';
export * from './isa';
export * from './trit';
export * from './decision';
export * from './ether';
export * from './pareto-ether';
export * from './pareto-condorcet-moe';
export * from './ether-encoder';
export * from './tcm-subspace';
export * from './blinded-vortex-eval';
export * from './blinded-sovereign-moe';
export * from './ether-checkpoint';
export * from './ethr-micro-router';
export * from './machine';
export * from './simd';
export * from './wgsl';
export * from './wgsl-kernels';
export * from './duplex';
export * from './duplex-mirror-moe';
export * from './temporal';
export * from './weights';
export * from './independent-vm';
export * from './speculative-arbiter';
export * from './steno-hypercube';
