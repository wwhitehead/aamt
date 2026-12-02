// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  REFERENCE_TRANSCENDENTALS,
  STENO_HYPERCUBE_CELLS,
  STENO_Q16_ONE,
  makeReg,
  stenoChordResonanceQ16,
  stenoChordResonanceReg,
  stenoHammingDistance8,
  stenoOduNeighborhood9,
  stenoOduXorNeighbor,
  stenoPackStrokeU32,
  stenoUnpackStrokeU32,
} from '../src/index';

describe('@aamt/vortex-vm TERA Stenographic Chording & (Z_2)^8 Dyadic Hypercube ALU', () => {
  it('enforces exact involution and Hamming-1 closed ball on the 256-cell (Z_2)^8 hypercube', () => {
    expect(STENO_HYPERCUBE_CELLS).toBe(256);
    for (let c = 0; c < 256; c += 17) {
      const ball = stenoOduNeighborhood9(c);
      expect(ball.length).toBe(9);
      expect(ball[0]).toBe(c);
      const unique = new Set<number>(ball);
      expect(unique.size).toBe(9);
      for (let b = 0; b < 8; b++) {
        const n = stenoOduXorNeighbor(c, b);
        expect(ball[b + 1]).toBe(n);
        expect(stenoOduXorNeighbor(n, b)).toBe(c);
        expect(stenoHammingDistance8(c, n)).toBe(1);
      }
    }
  });

  it('packs and unpacks 4-bank 26-bit stenographic chord strokes losslessly', () => {
    const stroke = stenoPackStrokeU32(0x5a, 0x15, 0x35c, 7);
    const fields = stenoUnpackStrokeU32(stroke);
    expect(fields).toEqual({
      onset7: 0x5a,
      nucleus5: 0x15,
      coda10: 0x35c,
      stride4: 7,
    });
  });

  it('monotonically scores chord resonance across Q16.16 integer ALU and TeraReg Fisher-Rao distance', () => {
    const identicalCellHighStride = stenoChordResonanceQ16(0, 0, 31, 6);
    const farCellLowStride = stenoChordResonanceQ16(STENO_Q16_ONE * 2, 6, 1, 2);
    expect(identicalCellHighStride).toBeGreaterThan(STENO_Q16_ONE);
    expect(identicalCellHighStride).toBeGreaterThan(farCellLowStride * 4);

    const cur = makeReg([0.85, 0.2, 0.9, 0.8], REFERENCE_TRANSCENDENTALS);
    const nearAnchor = makeReg([0.84, 0.21, 0.89, 0.81], REFERENCE_TRANSCENDENTALS);
    const farAnchor = makeReg([0.1, 0.9, 0.15, 0.12], REFERENCE_TRANSCENDENTALS);
    const nearScore = stenoChordResonanceReg(cur, nearAnchor, 2.0, 4);
    const farScore = stenoChordResonanceReg(cur, farAnchor, 2.0, 4);
    expect(nearScore).toBeGreaterThan(farScore * 2);
  });
});
