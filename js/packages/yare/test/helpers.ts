// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { makeReg, mejiDist, packTrit, type Polarity, type TeraReg } from '@aamt/vortex-vm';
import type { ScalarTypeName } from '../src/builtins';

/** A deterministic LCG, so every randomized case is reproducible. */
export function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

/**
 * Probability coordinates, biased toward the places the ALU branches: the box
 * edges (0, 1), the Meji split (0.5), and exact ties between axes (chirality 0).
 */
export function teraV(rnd: () => number): [number, number, number, number] {
  const pick = (): number => {
    const r = rnd();
    if (r < 0.06) return 0;
    if (r < 0.12) return 1;
    if (r < 0.2) return 0.5;
    return rnd();
  };
  const v: [number, number, number, number] = [pick(), pick(), pick(), pick()];
  if (rnd() < 0.15) v[1] = v[0];
  return v;
}

export const teraReg = (rnd: () => number): TeraReg => makeReg(teraV(rnd));

export function hostValue(
  t: ScalarTypeName | 'tera' | 'duplex' | 'array' | 'record',
  rnd: () => number,
  purpose = '',
): TeraReg | { forward: TeraReg; mirror: TeraReg } | number | Float64Array {
  switch (t) {
    case 'array':
    case 'record':
      // Neither is a parameter or a result, so no host value stands for one.
      throw new Error(`a ${t} is a block of registers; nothing hosts one.`);
    case 'tera':
      return teraReg(rnd);
    case 'duplex':
      return { forward: teraReg(rnd), mirror: teraReg(rnd) };
    case 'vec4':
      if (purpose === 'trit') {
        const p = [-1, 0, 1][Math.floor(rnd() * 3)]!;
        return Float64Array.of(p, rnd(), rnd(), 0);
      }
      return Float64Array.from(teraV(rnd));
    case 'dist16':
      return mejiDist(teraReg(rnd));
    case 'trit':
      return packTrit({
        polarity: ([-1, 0, 1][Math.floor(rnd() * 3)] ?? 0) as Polarity,
        activation: rnd(),
        confidence: rnd(),
      }).packed;
    case 'cell':
      return Math.floor(rnd() * 64);
    case 'coord':
      return Float64Array.of(
        Math.floor(rnd() * 2000) - 1000,
        Math.floor(rnd() * 2000) - 1000,
        Math.floor(rnd() * 2000) - 1000,
        0,
      );
    case 'page':
      return Math.floor(rnd() * 2 ** 30);
    case 'phase':
    case 'rate':
    case 'tick':
      return Math.floor(rnd() * 2 ** 32);
    case 'f32':
      return rnd();
    case 'u32':
    case 'action':
      return Math.floor(rnd() * 2 ** 32);
    case 'token':
      return Math.floor(rnd() * 16);
    case 'fr4':
      return Float64Array.from(teraV(rnd));
  }
}

/** Bit-identical comparison of two host values: `Object.is` on every lane. Returns a reason, or null. */
export function differ(a: unknown, b: unknown, path = 'result'): string | null {
  if (typeof a === 'number' || typeof b === 'number')
    return Object.is(a, b) ? null : `${path}: ${String(a)} vs ${String(b)}`;
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    if ('forward' in a && 'forward' in b) {
      const x = a as { forward: unknown; mirror: unknown };
      const y = b as { forward: unknown; mirror: unknown };
      return differ(x.forward, y.forward, `${path}.forward`) ?? differ(x.mirror, y.mirror, `${path}.mirror`);
    }
    if ('theta' in a && 'theta' in b) {
      const x = a as TeraReg;
      const y = b as TeraReg;
      return (
        differ(Array.from(x.theta), Array.from(y.theta), `${path}.theta`) ??
        differ(Array.from(x.v), Array.from(y.v), `${path}.v`) ??
        differ(x.kappa, y.kappa, `${path}.kappa`)
      );
    }
    const x = a as ArrayLike<number>;
    const y = b as ArrayLike<number>;
    if (x.length !== y.length) return `${path}: length ${x.length} vs ${y.length}`;
    for (let i = 0; i < x.length; i++) {
      const d = differ(x[i], y[i], `${path}[${i}]`);
      if (d) return d;
    }
    return null;
  }
  return `${path}: ${String(a)} vs ${String(b)}`;
}
