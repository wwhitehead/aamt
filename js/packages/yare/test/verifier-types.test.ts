// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { OPCODE, encodeProgram, insn, type Insn } from '@aamt/vortex-vm';
import { compile, encodeFn, liftFn, type CompiledFn, type CompiledModule, type YType } from '../src/index';

/**
 * The bytecode verifier traces Yare types, not only VM slots. A `cell`, a `page`, a
 * `phase` and a `token` all live in a `u32` slot; tracing slots alone let a forged
 * record turn a Meji cell into a fabric page — meaning into an address — which the
 * checker refuses in source (found while building the typed gather, ADR-021).
 */

const r = compile(`module v
lens technical = (thought, energy, resonance, action)
fn honest(c: coord) -> page { return parent_page(page(c)) }`);
if (!r.ok) throw new Error('compile');
const m: CompiledModule = r.module;
const honest = m.functions[0]!;

function forge(
  params: { name: string; type: YType; reg: number }[],
  code: Insn[],
  result: { type: YType; reg: number },
): Uint8Array {
  const fn: CompiledFn = { ...honest, params, result, program: encodeProgram([...code, insn(OPCODE.HALT)]) };
  return encodeFn(m, fn);
}
const tera = { name: 'a', type: { t: 'tera', lens: 'technical' } as YType, reg: 0 };
const page = { type: { t: 'page' } as YType, reg: 2 };

describe('the verifier refuses meaning becoming an address in bytecode', () => {
  it('lifts the honest fabric path', () => {
    expect(liftFn(encodeFn(m, honest)).name).toBe('honest');
  });

  it('refuses a Meji cell fed to PARENT_PAGE', () => {
    expect(() =>
      liftFn(forge([tera], [insn(OPCODE.MEJI_IDX, 1, 0), insn(OPCODE.PARENT_PAGE, 2, 1)], page)),
    ).toThrow(/needs a page in r1, which holds a cell/);
  });

  it('refuses the same laundering through MOVE, and through SELECT', () => {
    expect(() =>
      liftFn(
        forge(
          [tera],
          [insn(OPCODE.MEJI_IDX, 1, 0), insn(OPCODE.MOVE, 3, 1), insn(OPCODE.PARENT_PAGE, 2, 3)],
          page,
        ),
      ),
    ).toThrow(/needs a page in r3, which holds a cell/);
    const withPage = [
      tera,
      { name: 'p', type: { t: 'page' } as YType, reg: 4 },
      { name: 'c', type: { t: 'u32' } as YType, reg: 5 },
    ];
    expect(() =>
      liftFn(
        forge(
          withPage,
          [insn(OPCODE.MEJI_IDX, 1, 0), insn(OPCODE.MOVE, 2, 4), insn(OPCODE.SELECT, 2, 5, 1)],
          page,
        ),
      ),
    ).toThrow(/needs a page in r1, which holds a cell/);
  });

  it('refuses a literal standing for a page or a cell, but not for a phase', () => {
    expect(() =>
      liftFn(forge([], [insn(OPCODE.CONST_U, 1, 0, 0, 7), insn(OPCODE.PARENT_PAGE, 2, 1)], page)),
    ).toThrow(/needs a page in r1, which holds a lit/);
    expect(() =>
      liftFn(
        forge([], [insn(OPCODE.CONST_U, 1, 0, 0, 7), insn(OPCODE.STATE_DIST, 2, 1, 1)], {
          type: { t: 'u32' },
          reg: 2,
        }),
      ),
    ).toThrow(/needs a cell in r1, which holds a lit/);
    const ok = forge([], [insn(OPCODE.CONST_U, 1, 0, 0, 7), insn(OPCODE.SECTOR, 2, 1, 0, 4)], {
      type: { t: 'u32' },
      reg: 2,
    });
    expect(liftFn(ok).code).toHaveLength(2);
  });

  it('refuses a declared result type the code does not produce', () => {
    expect(() =>
      liftFn(forge([tera], [insn(OPCODE.MEJI_IDX, 1, 0)], { type: { t: 'page' }, reg: 1 })),
    ).toThrow(/needs a page in r1, which holds a cell/);
  });
});

/**
 * `LT_U` widens its operands. This is the test for what that widening did **not** do.
 *
 * `lt_u` will read a `cell`, a `page` or a `token` — otherwise `meji(a) == meji(b)` has no expression and
 * the corpus could not have a `same_cell`. The safety property is that the *result* stays a `u32`: a
 * comparison can read an address and can never manufacture one. These are the forged-bytecode attempts to
 * make it manufacture one, and each names the attempt rather than the opcode.
 */
describe('the ordering widens its operands and nothing else', () => {
  const tok = { name: 't', type: { t: 'token' } as YType, reg: 0 };

  it('accepts two cells, which is the whole point', () => {
    // The result register has to be the one the last instruction writes: `LT_U` writes r3, and a payload
    // whose declared result register is unwritten is refused for a different reason than the one this
    // test is about.
    const fn = forge(
      [tera],
      [insn(OPCODE.MEJI_IDX, 1, 0), insn(OPCODE.MEJI_IDX, 2, 0), insn(OPCODE.LT_U, 3, 1, 2)],
      { type: { t: 'u32' } as YType, reg: 3 },
    );
    expect(() => liftFn(fn)).not.toThrow();
  });

  it('still records the result as a u32, so a cell cannot be laundered through it', () => {
    // The one this guards: `LT_U` reads a cell and writes a u32. If the verifier recorded the result as
    // the *operand's* type, a forged payload could read a Meji cell, compare it, and have the comparison's
    // output be typed as a cell — which PARENT_PAGE would then accept.
    expect(() =>
      liftFn(
        forge(
          [tera],
          [insn(OPCODE.MEJI_IDX, 1, 0), insn(OPCODE.MEJI_IDX, 2, 0), insn(OPCODE.LT_U, 3, 1, 2)],
          { type: { t: 'cell' } as YType, reg: 3 },
        ),
      ),
    ).toThrow(/needs a cell in r3, which holds a u32/);
  });

  it('refuses the comparison result fed to PARENT_PAGE', () => {
    expect(() =>
      liftFn(
        forge(
          [tera],
          [
            insn(OPCODE.MEJI_IDX, 1, 0),
            insn(OPCODE.MEJI_IDX, 2, 0),
            insn(OPCODE.LT_U, 3, 1, 2),
            insn(OPCODE.PARENT_PAGE, 4, 3),
          ],
          page,
        ),
      ),
    ).toThrow(/needs a page in r3, which holds a u32/);
  });

  it('refuses the comparison result selected into a page register', () => {
    // MOVE, then SELECT — the laundering route the existing tests already cover for other types, re-run for
    // the one type that is newly allowed *into* the comparison.
    expect(() =>
      liftFn(
        forge(
          [tera],
          [
            insn(OPCODE.MEJI_IDX, 1, 0),
            insn(OPCODE.MEJI_IDX, 2, 0),
            insn(OPCODE.LT_U, 3, 1, 2),
            insn(OPCODE.MOVE, 4, 3),
            insn(OPCODE.SELECT, 4, 3, 4),
          ],
          page,
        ),
      ),
    ).toThrow();
  });

  it('refuses a token as an operand, because a token is a parameter and never a value', () => {
    // `lt_u` accepts every unsigned-word type, `token` among them, and that is the widest the widening goes.
    // A token in a body is the host's own index, so a *parameter* may be compared — but a token still may
    // not be copied, selected or returned, and those refusals are unaffected by the widening.
    expect(() =>
      liftFn(forge([tok], [insn(OPCODE.LT_U, 1, 0, 0)], { type: { t: 'token' } as YType, reg: 1 })),
    ).toThrow();
    expect(() => liftFn(forge([tok], [insn(OPCODE.LT_U, 1, 0, 0)], { type: { t: 'u32' } as YType, reg: 1 }))).not.toThrow();
  });

  it('refuses a lane index that is not a whole number in [0, 3]', () => {
    // The immediate is checked by the verifier, not only by the compiler: a forged container supplies its
    // own constant pool, and a `LANE` with an out-of-range index must not read off the end of a register.
    for (const k of [4, -1, 1.5, 300]) {
      expect(() =>
        liftFn(
          forge(
            [tera],
            [insn(OPCODE.REG_V, 1, 0), insn(OPCODE.LANE, 2, 1, 0, k)],
            { type: { t: 'f32' } as YType, reg: 2 },
          ),
        ),
      ).toThrow();
    }
  });
});
