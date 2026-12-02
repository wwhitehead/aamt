// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { lowerLoraDelta, lowerNpcPopulation, lowerVortexGate, readVortexGate } from '../src/ace-primitives';

describe('Ace AAMT primitives', () => {
  it('pads VortexGate to eight channels and reads the four coordinates plus the gate', () => {
    const C = 8;
    const weight = new Array<number>(5 * C).fill(0);
    for (let c = 0; c < 4; c++) weight[c * C] = 0;
    const program = lowerVortexGate({ bucket: 64, inputChannels: C, weight });
    expect(program.outputChannels).toBe(8);
    const output = new Float32Array(8 * 64);
    output[0] = 0;
    output[64] = 0;
    output[128] = 0;
    output[192] = 0;
    output[256] = 0;
    const gate = readVortexGate(output, 64, 0);
    expect(gate.coords.every((value) => value === 0.5)).toBe(true);
    expect(gate.gate).toBe(0.5);
  });

  it('pads NPC actions to a multiple of eight', () => {
    const program = lowerNpcPopulation({
      inputChannels: 8,
      actionChannels: 5,
      weight: new Array<number>(5 * 8).fill(0),
    });
    expect(program.bucket).toBe(64);
    expect(program.outputChannels).toBe(8);
  });

  it('lowers a LoRA delta as down then up in one multi-conv program', () => {
    const C = 8;
    const rank = 8;
    const down = new Array<number>(rank * C).fill(0);
    const up = new Array<number>(C * rank).fill(0);
    for (let i = 0; i < C; i++) {
      down[i * C + i] = 0.5;
      up[i * rank + i] = 0.5;
    }
    const program = lowerLoraDelta({ bucket: 64, inputChannels: C, rank, down, up });
    expect(program.layerCount).toBe(2);
    expect(program.outputChannels).toBe(C);
  });

  it('refuses malformed primitive weights', () => {
    expect(() => lowerVortexGate({ bucket: 64, inputChannels: 8, weight: [1] })).toThrow(/expected 5 \* 8/);
    expect(() => lowerNpcPopulation({ inputChannels: 8, actionChannels: 3, weight: [1, 2, 3] })).toThrow(
      /expected 3 \* 8/,
    );
    expect(() => lowerLoraDelta({ bucket: 64, inputChannels: 8, rank: 4, down: [], up: [] })).toThrow(/rank/);
  });
});
