// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Vortex VM — time and oscillation (class `0x8`).
 *
 * ## A phase is an integer
 *
 * One turn is `2³²` units, so a phase is a `u32` and advancing it is integer
 * addition modulo `2³²`. Wraparound is exact: there is no `mod 2π`, no float
 * accumulator, and nothing to drift over a long run. A **rate** is the phase
 * advanced per tick, so the phase at tick `t` is `rate · t mod 2³²` — one
 * `Math.imul`, exact for every `u32` input. A **tick** is an integer step, never
 * a clock (Yare design §5, "Time").
 *
 * Integer phase exists for a measured reason: the target GPU has no `f64`
 * (`wgsl.ts`), and `u32` arithmetic is the one representation that is
 * bit-identical on CPU, WASM and an `f32`-only GPU alike.
 *
 * ## Periods
 *
 * `phaseAt(r, t + P) = phaseAt(r, t)` exactly for `P = 2³² / 2^ν(r)`, where `ν(r)`
 * is the number of trailing zero bits of `r`. Every period divides `2³²`, and an
 * odd rate visits every phase once per `2³²` ticks. `test/temporal.test.ts`
 * checks this against a floating-point accumulator, which drifts.
 *
 * ## Breath
 *
 * {@link sector} divides the turn into `n` equal parts. `n = 4` is the breath
 * measure the voxel-runtime scheduler uses (INHALE, HOLD, EXHALE, EMPTY, each
 * exactly a quarter). The scheduler additionally applies a golden-ratio twist on
 * a float clock; that twist is not ported here.
 */

import { dsinTurn } from './deterministic';

/** One full turn in phase units. */
export const TURN = 2 ** 32;

/** `p + q mod 2³²`: rotate a phase by another. */
export function phaseAdd(p: number, q: number): number {
  return (p + q) >>> 0;
}

/** `rate · tick mod 2³²`: the phase reached after `tick` ticks at `rate`. */
export function phaseAt(rate: number, tick: number): number {
  return Math.imul(rate, tick) >>> 0;
}

/** The amplitude at a phase, in `[−1, 1]`, from the VM's tabled sine. */
export function oscillate(phase: number): number {
  return dsinTurn(phase);
}

/**
 * Which of `n` equal sectors of the turn a phase lies in, `0..n−1`. Exact:
 * `p · n < 2⁴⁸` is representable, and the division by `2³²` is a power of two.
 */
export function sector(phase: number, n: number): number {
  if (!(Number.isInteger(n) && n >= 1 && n <= 65536))
    throw new RangeError(`vortex-vm: sector count must be an integer in [1, 65536], got ${n}.`);
  return Math.floor(((phase >>> 0) * n) / TURN);
}
