# Vortex VM — architecture

The virtual hardware stack for the Vortex engine: a typed register file, a
closed-form ALU, an instruction encoding, and a fabric that keeps semantics out
of addresses.

This document is the spec. `src/` is the reference implementation and
`test/` is the proof that it is the same machine the corpus describes.

---

## 1. Why this exists

The Vortex mathematics is real, closed-form and largely measured. What it has
never had is a **machine**: a specified register file, an operation set, and a
memory model with a stated boundary between meaning and address. Everything that
touches the mathematics today does so ad hoc — a WGSL kernel here, a Python
sidecar there, a TypeScript module in a third place — and the three have drifted
measurably.

The consequence is visible in the engineering record rather than in a design
document. Three independent GPU implementations of the same transformer decode
existed and diverged; the same activation-bound GEMV bug was found, fixed, and
then found again in a different language months later. Two engineers paid for
one lesson twice. That is the cost of having no correctness spine, and it is not
a kernel problem — it is a missing-specification problem.

This package is the spine. Every backend — the WGSL kernels, the WASM-SIMD edge
datapath, the shared-weight session pool, the game simulation — is proved
against it. A kernel proved against nothing is a kernel that is merely
plausible.

---

## 2. The one rule

> **Semantic math shapes values and admission, never addresses.**

If a proposal uses TERA, a Meji cell, a chirality bit, a digital root or a
vortex phase to compute a buffer offset, it is in the wrong layer.

This is not a style preference. It is written down because a specific set of
proposals violating it were implemented, measured, and found to be broken.
Section 3 carries all seven receipts.

The rule is enforced here in three ways, in increasing order of strength:

1. **Types.** `pageIndex` and `Fabric.allocate` accept a `SpatialCoord` — three
   *integers*. No overload takes a register, so the compiler rejects the mistake
   rather than a reviewer catching it.
2. **Ordering.** `allocate(coord, tag)` chooses the address before the tag
   exists. Read the function top to bottom and the slot is fully determined
   before the first semantic byte is written.
3. **A test.** `test/fabric.test.ts` allocates from seven maximally-different
   registers at one coordinate and asserts one address. It also asserts the
   sample genuinely spans distinct semantic content, so the test cannot pass by
   being vacuous.

And at the encoding level: **the ISA has no addressing modes.** Four register
fields, 32 bits, nothing else. There is no base/index/scale field in which an
arbitrary integer could reach a load.

One instruction reads data picked by a register, and it is deliberately narrow.
`W_ROW4` (ADR-021, an embedding lookup by token id) reads four columns of one
row of a bound, frozen tensor. The row comes from a `u32` register, and Yare
types it `token`, which only the host or a literal can fill. The tensor is named
by binding slot, the column block is static, and the row is bounds-checked
against the tensor's shape before anything is read. A value computed from
meaning cannot reach it (§5.3).

---

## 3. The seven receipts

All from `docs/AAMT-GPU-ARCHITECTURE.md` (platform repo), the audit written in
response to a "virtualize WebGPU + Vortex" proposal. Every number below is
measured, and every one of them is a mechanism that *looked* correct.

### 3.1 Digital-root virtual addressing — BROKEN

```
page = DR(x)·81 + DR(y)·9 + DR(z)
```

`DR(n) ∈ [1,9]`, so this maps all of 3-D space into **729 buckets**:

```
(1,1,1)    → bucket (1,1,1)
(10,10,10) → bucket (1,1,1)     ← same
(19,19,19) → bucket (1,1,1)     ← same
```

The claimed 70–90% VRAM reduction was not inactive regions being skipped. It was
regions being **destroyed by aliasing**. A number that looks like a saving is the
opposite of one.

### 3.2 Virtualized single-pass dispatch — FALSE

Claimed: dispatch removal buys 30–50×. Measured, 36-layer stack:

```
submit 5.00 ms   total 194.47 ms   → dispatch is 2.6%
```

WebGPU audit independently measured `submit + queue + map` at **~1.2%**. Decode
is **~97% GPU-execution-bound**. Making dispatch free buys about 2%.

### 3.3 Base-9 tree replacing octrees — BREAKS SPATIAL QUERIES

Octrees and BVHs exist for *neighbours, raycasts, culling, LOD*. A mod-9 hash
gives O(1) point lookup while scattering adjacent points and colliding distant
ones, so it answers none of those. The real structure wanted was a hash grid on
the full coordinate.

### 3.4 KV-cache folding along the vortex circuit — NOT ATTENTION

KV entries are per-token learned vectors; content comes from the weights, not a
geometric cycle. "Folding" by digital root is dropping context. Real KV
compression exists — quantisation, attention-score eviction, sliding window —
and its criterion is **attention importance**, not base-9.

### 3.5 Wave intrinsics with "32 mod 6 lane sync" — NUMEROLOGY

`32 mod 6 = 2`. There is no alignment between a 6-cycle and a 32-lane wave. The
wave reductions themselves are real and used; the numerology around them is not.

### 3.6 GPU virtualisation via sparse binding — ABSENT IN WEBGPU

D3D12 reserved/tiled resources and Vulkan sparse binding exist on native hosts.
**WebGPU does not expose sparse binding** — not in the spec. A browser cannot
have a hardware-sparsity page table. The portable substitute is a
shader-emulated one, and this package's fabric is honest about being software.

### 3.7 TERA-native tokenization — NO SIGNAL

796 real decode tokens from 20 real generations, permutation-test nulls:

| Claim | Result |
|---|---|
| DR-expansion tokens are shorter | 4.24 vs 4.37 chars, **p = 0.526** |
| DR-expansion tokens have higher log-prob | −0.218 vs −0.221, **p = 0.875** |
| Meji-orthant crossing marks a word boundary | 72.4% agreement, **p = 0.910** |

---

## 4. The register file

### 4.1 TERA — four axes, two coordinate systems

A TERA vector is four axes in `[0,1]⁴`. The **names are decoration**: the source
corpus never expands `T,E,R,A`, four incompatible expansions exist across the
papers, and revision 2 downgraded the claim to "each dimension name is
mnemonic… the algebra is purely geometric." The algebra treats four exchangeable
axes. This package treats them that way — the axis *index* is the interface.

A register carries **both** coordinate systems:

```
TeraReg {
  theta : [f64; 4]   // θ_d = 2·arcsin√v_d  ∈ [0,π]   — geometry
  v     : [f64; 4]   // v_d ∈ [0,1]                    — readouts
  kappa : f64        // Π v_d, cached
}
```

**Why `θ` is the register format.** The Fisher information metric is *flat* in
`θ`. So a geodesic is a straight line and a distance is a Euclidean norm:

```
d_FR(u,v) = ‖θ(u) − θ(v)‖₂
geodesic  = θ(u) + t·(θ(v) − θ(u))
```

Two `v128` instructions each, with **no transcendental in the loop**. In `v` the
metric is curved, both operations need four `arcsin` and four `sqrt`, and the
geodesic stops being one.

**Why both are stored rather than one derived from the other.** This was not the
original design and the parity fixture changed it. Storing `θ` alone and deriving
`v` through `sin²(θ/2)` costs **1.47e-7 per traversal** and the loss does not
stay in the lanes it happened in: `axisEntropy` has gradient
`dH/dv = log₂((1−v)/v) ≈ 20` at `v = 1e-6`, so a boundary axis turns that into
**5.8e-6** of entropy error — six times this machine's own 1e-6 tolerance, from an
operation that is nominally only a coordinate change. The general form: any
function with a steep gradient near the box boundary amplifies the format's
round-trip error by its own derivative, and this ISA has several such functions
by construction.

Measured accumulation, 200k samples spanning `[0,1]`:

| traversals | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| worst \|v − roundtrip(v)\| | 1.47e-7 | 2.94e-7 | 4.41e-7 | 5.88e-7 | 7.35e-7 |

Linear, no convergence. A `θ`-only register would walk a lane off its box over
enough save/load cycles. The cost is 8 floats instead of 4; on a `v128` datapath
that is two lanes' worth for a class of operation that is otherwise two
instructions and no port call. Good trade.

### 4.2 The three coordinate systems, and never mixing them

| system | metric | flat? | used for |
|---|---|---|---|
| `v` | product Fisher–Rao | no | per-axis readouts, `RI`, entropy, Meji |
| `θ` | Euclidean | **yes** | distance, geodesic |
| `u = log v` | Euclidean | **yes** | Σ_κ projection |

Per-axis the first two are `g_FR(v) = 1/(v(1−v))` and `g_log(v) = 1/v²`, which
coincide only at `v = ½`. Measured divergence between them reaches **0.22
Fisher–Rao units** at `v=(0.2,0.9,0.7,0.3)`, `κ=0.02`. Distances stay
Fisher–Rao; the projection is log-Euclidean. Two systems, deliberately, never
one.

The ISA encodes this in the opcode's top nibble: `opcodeClass()` returns
`geometry` / `conservation` / `readout` / `address` / `trit` / `fabric`, and each
class lives in exactly one coordinate system. A backend selects a pipeline per
class from the instruction word alone, with no lookup table.

### 4.3 The discrete cells

| register | width | meaning |
|---|---|---|
| Meji | `u8` | 16 cells, one bit per axis, `k = 8b₀ + 4b₁ + 2b₂ + b₃` |
| Odu | `u8` | 256 cells, **two** bits per axis |
| 64-state | `u8` | `Hyp(4) × Hyp(2)`, one bit per axis on six — distance is `popcount(x ⊕ y)` |
| signed trit | `u32` | WP-36 `z = (p,a,c)`, packed |
| joint address | `u8` | Meji ‖ χ — 32 non-empty cells |

**The 16-cell distribution is lossless.** `recover(mejiDist(v)) === v`, because
the family is rank-1 and a Bernoulli mean recovers its parameter. So 16 slots
are a *sufficient record* of a register, and a 4-bit address is a lossless
encoding rather than a lossy summary. It is also, per the corpus's own
measurement, **useless as a search index** (`recall@10 = 0.017`) — the address
function, not the geometry, is the ceiling. It is a router.

**Chirality is the stable half of the address.** `χ(v) = Π_{i<j} sign(v_i − v_j)`
thresholds at `v_i = v_j`, where the address thresholds at `½`. The arrangements
are transverse, and the difference is a stability property: a uniform rescale
onto `Σ_κ` walks coordinates across `½` and destroys the address, but cannot
reorder the axes and so leaves `χ` untouched. Measured over 2×10⁵ random draws
projected to `Σ₀.₀₅`, the dominant Meji changed on **48.8%** and `χ` on **none**.

The full statement is precise, and `test/alu.test.ts` asserts both halves:

```
|S| ≤ 1  →  χ preserved exactly
|S| ≥ 2  →  χ collapses to 0, never flips to the opposite sign
```

`S` is the saturated axis set. "Never flips" is the strong part and is what makes
`χ` usable as an address bit at all.

**The signed trit is a control-plane type, not a numeral.** `p = 0` means
*unresolved, neutral, or absent* — never "false". A single `f32` cannot carry
that: `0.0` as "no observation" and `0.0` as "two opposing observations
cancelled" are the same value and mean opposite things. The packing is
documented on `TritReg`, and the arithmetic always runs on the widened `f64`
projection so the `Q0.15` quantisation never reaches a computed scalar.

---

## 5. The ALU

Every operation is **closed form and parameterless**. That is what makes this a
datapath rather than a library: a tick advances every register by a fixed
sequence of IEEE-754 basic ops plus at most a few port calls, so a world hash
stays stable, and a model may *propose* an impulse without ever being able to
write the result.

Where the corpus has a fitted constant it arrives as a **named parameter** —
`floor` on `vetoed`, not a `0.15` masquerading as a law. Where it has an
unmeasured proposal, the operation is absent and the absence is recorded in
`ABSENT_BY_DESIGN` with its reason.

### 5.1 Operations

| opcode | operation | coordinate | cost |
|---|---|---|---|
| `FR_DIST` | `‖θ_a − θ_b‖₂` | θ | **no port call** |
| `GEODESIC` | `θ_a + t(θ_b − θ_a)` | θ | **no port call** |
| `AXIS_FR` | per-axis `\|Δθ_d\|` | θ | no port call |
| `NU` | `log(Πv) − log κ` | — | 1 log |
| `KAPPA_PROJ` | active-set projection | u | ≤4 passes |
| `MAKE_REG` | build register | v→θ | 4 maps |
| `RI` | `Π max(v_d, 1−v_d)` | v | 4 max + 3 mul |
| `COHERENCE` | `RI` from its `1/16` floor | v | O(1) |
| `ENTROPY` | `Σ H_b(v_d)` | v | O(d) |
| `MEJI_DIST` | 16-cell distribution | v | **15** mults, not 64 |
| `RECOVER` | first moments | — | O(d) |
| `VETO` | `min(v) < floor` | v | O(4) |
| `ARGMIN_AXIS` | lowest axis | v | O(4) |
| `MEJI_IDX` / `ODU_IDX` | cell address | v | compares |
| `CHIRALITY` | `Π sign(v_i − v_j)` | v | 6 compares |
| `CHIRAL_MARGIN` | `min log(v_r/v_{r+1})/√2` | v | sort + 3 logs |
| `ADDRESS` | 5-bit joint address | v | O(1) |
| `STATE64` / `STATE_DIST` | 64-state + popcount | v | XOR + popcount |
| `TRIT_*` | WP-36 operators | — | O(1) |
| `PAGE_ALLOC` / `PARENT_PAGE` | fabric | — | integer only |

Two entries carry the hardware argument:

- **`MEJI_DIST` at 15 multiplies, not 64.** Written as a nested product over 16
  cells × 4 axes it is 64 multiplications. Written as the outer product it
  actually *is* — successive doubling, `Σ(2^d − 1) = 15` — and a backend gets it
  for free by writing the intermediate into lane registers. The saving is the
  same rank-1 fact that makes the encoding lossless.
- **`FR_DIST` and `GEODESIC` with no port call at all.** This is what the θ
  register format buys. On a `v128` datapath they are a subtract plus a
  horizontal add, and an `fma` respectively.

### 5.2 The instruction encoding

```
 31    24 23    16 15     8 7      0
┌────────┬────────┬─────────┬────────┐
│ opcode │   rd   │   rs1   │   rs2   │
└────────┴────────┴─────────┴────────┘
```

Four register fields and nothing else. **No addressing modes** — see §2.

Constants live in a side pool indexed by a parallel `u32` array, not inline. An
inline `f32` immediate would truncate `κ` and a gate time-step to 24 bits of
mantissa; a pool index costs one load and keeps full `f64`. The pool is keyed on
bit pattern, not `===`: a threshold differing by one ulp is a different
threshold.

The register file is **statically typed**. A hardware register file knows that
`rd` of an `FR_DIST` is an `f32` and of a `MEJI_IDX` is a `u8`, so a program that
writes a `u8` into a geometry register is rejected at assembly. The reference
implementation reproduces that with a tagged union and a per-instruction check,
which makes it a *validating model* rather than a loose interpreter that happens
to be right for well-formed programs.

### 5.3 Deliberately absent

`ABSENT_BY_DESIGN` records seven absences with reasons, because "not here on
purpose" and "never considered" are different things:

- **MoE dispatch** — the corpus's own note: the router "picks a name, not
  different weights," with no adapters loaded anywhere.
- **Neural training, and unbound read-outs** — the original entry was "neural
  read-out: a learned read-out is a model; a model proposes, it does not write a
  register." ADR-015 amends it. Class `0x9` reads **frozen, content-addressed**
  tensors at **static** offsets into registers (`src/weights.ts`). Still absent:
  training or any in-run weight update, and read-outs from tensors that were not
  bound and identified before the run.
- **A weight index computed from anything but the host** — ADR-021 admits one
  runtime index and no other. `W_ROW4` reads `W[row, col..col+3]`, where `row`
  is a `u32` register and `col` a static column in the constant pool. In Yare the
  row has the type `token`: only a function parameter (the host's token id) or a
  literal can hold one. No builtin produces a token, it has no arithmetic, and no
  conversion reaches it. The row is bounds-checked against the bound shape on
  every path: the Machine traps, and the lowered code throws the same message.
  Still absent: a row computed from a TERA value, a cell, a phase, an `f32` or any
  arithmetic; a runtime column; a second index; and scaled or offset indexing.
- **Simplex routing** — WP-38 states "no result in §4, §9, or §12 has been
  measured." Adopting an unmeasured router as a hardware primitive puts the ISA's
  correctness behind a paper that disclaims its own evidence.
- **Digital-root anything** — §3.1. The ISA's explicit anti-feature.
- **Reverse-time trajectory correction** — mechanism built, regime detector
  classifies all three synthetic regimes correctly, but EXP-02's own later
  sections found real text statistically indistinguishable from a random shuffle
  after a null-model bug was fixed.
- **Fitted constants** — anything whose justification is "we found this number."

---

## 6. The fabric

A sparse page table over an integer lattice: Morton page indexing, a
bump-allocated brick pool, a reserved vacuum page, per-page semantic tags in a
**side table**.

```
pageIndex({x,y,z}) → u32      three integers in, one word out
parentPage(code)   = code >>> 3      a shift, not a divide
```

Morton is the default because it is the one indexing choice that makes the
memory system agree with the geometry it serves: adjacent cells get adjacent
indices, so a neighbourhood query is a bounded read and a parent cell is an
integer shift. Multi-resolution traversal is arithmetic on the address itself.

### 6.1 A bug this package found, and did not inherit

`arcade-engine`'s `morton3d` (`packages/arcade-engine/src/maat.ts:146`) uses the
bit-spreading mask sequence `0x1ff → 0xf0ff → 0xc0f → 0x3c3` with `x ^ (x << k)`.
That sequence belongs to the **8-bit-input** variant of the algorithm. On a 10-bit
input it aliases catastrophically rather than subtly:

```
spread(1)   → 0b11   = 3    (want 1)
spread(2)   → 0b110  = 6    (want 4)
spread(512) → 0          (want 2¹⁸)
```

The first stage masks to `0x000001ff`, keeping 9 bits and **discarding bit 9**;
the remaining stages then fold the survivors onto each other. Measured over the
32³ = 32,768 cells of a 5-bit-per-axis region, it produces **22 distinct
addresses**.

That is §3.1's digital-root failure arrived at through bit twiddling: 32,768
cells aliased onto 22 pages, silently. A caller storing a body position or a
building id at `spatialKey(x,y,z)` would find two different things in the same
place with no error raised anywhere.

This package implements the canonical 32-bit sequence
(`0x030000FF → 0x0300F00F → 0x030C30C3 → 0x09249249`), which carries the full
21-bit spread and is injective over the entire `2¹⁰ ³` cube.
`test/fabric.test.ts` verifies that densely rather than trusting it.

> **This is a live finding in existing code, not a hypothetical.** See §8.

### 6.2 Exhaustion is loud

The fabric throws `PoolExhaustedError` when the pool is full. That is the one
behaviour it deliberately shares with the proposal it replaced, stated as its
opposite: running out is an error, not a silent alias.

---

## 7. Determinism

No clocks, no `Math.random`, no `Date`, no `Math.sin`/`cos`/`asin`, no
allocation-order dependence. Enforced by ESLint, not by convention.

The transcendentals are a **declared, swappable port**. This is not over-
engineering: `Math.sin` is not specified to be identical across engines, the
repository has already been bitten by it, and a port is how a backend supplies an
`f16` intrinsic path and proves it against `TRANSCENDENTAL_FIXTURES` rather than
discovering the difference in production.

| port member | implementation | note |
|---|---|---|
| `toTheta` | `2·dasin(√v)` | **tabled**, closing the upstream gap |
| `fromTheta` | `dsin(θ/2)²` | tabled |
| `log`, `log2`, `exp` | platform | colder paths; the seam exists to close them later |

**The inverse-trig gap.** `arcade-engine`'s `fromAngle` uses a deterministic
`dsin` table while the matching forward `toAngle` calls `Math.asin` directly, and
its own comment says the rule should be widened to cover inverse trig "before
`nature.ts` state is hashed into a save." This package tables `asin` too, with
the standard reflection trick so the table never resolves the derivative
singularity at ±1: for `|x| > 0.9` it evaluates `π/2 − asin(√(1−x²))`, mapping the
ill-conditioned neighbourhood back into the tabled interior. That buys ~1e-9 near
the edge where a uniform table of the same size would manage ~8e-5.

---

## 8. Binding roadmap

The ISA exists so backends can be proved against it. In leverage order:

| # | backend | what it needs | why it is next |
|---|---|---|---|
| 1 | **WGSL** | `shaders/*.wgsl` per opcode class, validated on greedy-token parity (never bitwise logits) | The one kernel set three engines should share. Class nibble selects the pipeline. |
| 2 | **Activation residency** | a register file whose job is keeping `x` resident across N output rows | Attacks the **measured** ceiling: 15.6–30.3% of peak streaming bandwidth. At low bit-width an f32 activation is 16–32× larger per element than the weight it multiplies, so decode is activation-bound. |
| 3 | **WASM-SIMD + SAB** | `COOP`/`COEP` on the `maiiam://` handler, then `v128` lanes + a worker pool | The only unbuilt layer in either repo. `SharedArrayBuffer` measured absent, `crossOriginIsolated` false, both flipped in the same harness by adding two headers. |
| 4 | **Shared-weight session pool** | `VortexSessionPool` equivalent on the OS runtime | Unity shares 3.01 GB of weights across sessions at ~600 MB each; the OS has an LRU with a hard one-generation-per-engine lock. Named dependency in `GAMEWORLD.md`. |
| 5 | **Zero-copy into world buffers** | inference output mutating geometry in VRAM with no readback | Named in the platform's own architecture doc as "real and high value… the first build task". |

**What is deliberately not a binding:** a server tier that batches continuously.
`host/server.ts` serialises all requests behind a mutex and no batch dimension
exists. That is worth building only if multi-tenant serving is an actual
deployment target, and the documented local/sovereign-first cascade may not need
it.

---

## 9. The finding that needs a decision

`packages/arcade-engine/src/maat.ts:146` — `morton3d` aliases (§6.1). This is
production code in this repository, used by `spatialKey` and therefore by
`addressOf`, and it is exported through `arcade-engine`'s public index.

It is **not fixed here**. Two reasons: this package's job is to be the spec, and
silently changing another package's addressing function from under it is exactly
the kind of unmeasured edit that produces a world-hash mismatch nobody can
reproduce. The fix is four mask constants and a dense injectivity test; the
decision about whether to ship it belongs to whoever owns the game simulation,
with a replay fixture captured before and after.

`test/fabric.test.ts` contains the corrected implementation and the test that
demonstrates the difference.

---

## 10. Verification

| file | what it proves |
|---|---|
| `test/parity.test.ts` | three-way agreement chain to ≤1e-6 over 400 generated cases |
| `test/alu.test.ts` | the ISA's own claims as claims: losslessness, ranges, chirality stability, metric axioms, projection idempotence |
| `test/fabric.test.ts` | the semantic/address rule, Morton injectivity, locality, shift-parent, loud exhaustion |
| `test/isa.test.ts` | encoding round-trip, constant-pool behaviour, every assigned opcode executable |
| `test/trit.test.ts` | WP-36: involution, irreversibility, evidence-permutation invariance, policy sensitivity |
| `test/determinism.test.ts` | cross-run identity, save/load round trip, order independence, measured table drift |

### The parity chain

```
platform reference ──▶ arcade-engine ──▶ @aamt/vortex-vm
      (200 cases)        (400 cases, generated by RUNNING nature.ts)
```

`test/fixtures/isa-parity.json` is produced by executing
`arcade-engine/src/nature.ts` directly — not transcribed from the papers, not
hand-picked. `nature.ts` is itself an independent reimplementation (the platform
packages are `UNLICENSED`), proved against the platform reference by its own
200-case fixture. So this is the third link in a chain, and each link is only as
strong as the one before it.

The sampler is deliberately **boundary-heavy and tie-heavy** (127 boundary, 178
near-tied, 30 exactly tied of 400), because those are the only two places the
implementations can disagree: `kappaProj`'s active-set water-filling diverges
from a naive projection by up to **0.081** on saturating inputs, and `chirality`
returns 0 only on the tie set. A uniform sample would miss both.

### What the harness caught

Five real bugs, all found by generated parity rather than by unit tests:

| bug | symptom | class |
|---|---|---|
| `regFromTheta` clamped θ to `π/2` not `π` | every register with `v > 0.5` squashed to 0.5; 0.5 error in a geodesic | silent |
| `mejiDist` doubled in the wrong axis order | all 16 cells permuted | loud |
| `TritReg` field masks were 16 bits for 15-bit fields | `+1` states decoded with activation and confidence slightly above 1 — wrong by ~2e-5, no throw | silent |
| `geodesic` rebuilt a register with `kappa = 0` | failed its own `isWellFormed` check | loud |
| single-`θ` register format | 5.8e-6 entropy error from a 1.47e-7 round trip | silent |

The three silent ones are the argument for the whole approach: each was wrong by
less than a plausible tolerance, in a direction no single-register assertion would
reveal.
