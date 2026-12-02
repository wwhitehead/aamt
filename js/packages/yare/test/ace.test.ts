// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { f16BitsToF32, f32ToF16Bits, lowerAceDense, runAceDenseCpu } from '../src/ace';

const identity = (channels: number): number[] => {
  const w = new Array<number>(channels * channels).fill(0);
  for (let i = 0; i < channels; i++) w[i * channels + i] = 1;
  return w;
};

const spec = (overrides: Partial<Parameters<typeof lowerAceDense>[0]> = {}) => ({
  name: 'aamt_test',
  bucket: 64 as const,
  inputChannels: 8,
  layers: [{ weight: identity(8), inChannels: 8, outChannels: 8 }],
  ...overrides,
});

describe('Ace dense lowering', () => {
  it('emits canonical MIL with fp16 live-ins and one BLOBFILE per layer', () => {
    const program = lowerAceDense(spec());
    expect(program.mil).toContain('program(1.0)');
    expect(program.mil).toContain('func main<ios16>(tensor<fp16, [1, 8, 1, 64]> x)');
    expect(program.mil).toContain(
      'BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64))',
    );
    expect(program.mil).toContain('tensor<fp16, [8, 8, 1, 1]> W0');
    expect(program.mil).not.toContain('cast(');
    expect(program.inputBytes).toBe(8 * 64 * 2);
    expect(program.outputBytes).toBe(8 * 64 * 2);
  });

  it('writes the global header, chunk size, and absolute data offset', () => {
    const program = lowerAceDense(spec());
    const view = new DataView(program.weights.buffer, program.weights.byteOffset, program.weights.byteLength);
    expect([...program.weights.slice(0, 8)]).toEqual([1, 0, 0, 0, 2, 0, 0, 0]);
    expect([...program.weights.slice(64, 68)]).toEqual([0xef, 0xbe, 0xad, 0xde]);
    expect(view.getUint32(64 + 8, true)).toBe(8 * 8 * 2);
    expect(view.getUint32(64 + 16, true)).toBe(128);
    expect(program.weights.length).toBe(64 + 64 + 8 * 8 * 2);
  });

  it('places later weights at the next chunk and points each chunk at its own data', () => {
    const program = lowerAceDense(
      spec({
        layers: [
          { weight: new Array(8 * 8).fill(0.5), inChannels: 8, outChannels: 8 },
          { weight: new Array(8 * 8).fill(0.25), inChannels: 8, outChannels: 8 },
        ],
      }),
    );
    const view = new DataView(program.weights.buffer, program.weights.byteOffset, program.weights.byteLength);
    const chunk0 = 64;
    const chunk1 = 64 + 64 + 8 * 8 * 2;
    expect(view.getUint32(chunk1 + 8, true)).toBe(8 * 8 * 2);
    expect(view.getUint32(chunk1 + 16, true)).toBe(chunk1 + 64);
    expect(program.mil).toContain(`offset = tensor<uint64, []>(${chunk0})`);
    expect(program.mil).toContain(`offset = tensor<uint64, []>(${chunk1})`);
  });

  it('matches the CPU reference for a two-layer identity stack', () => {
    const s = spec({
      layers: [
        { weight: identity(8), inChannels: 8, outChannels: 8, activation: 'relu' as const },
        { weight: identity(8), inChannels: 8, outChannels: 8 },
      ],
    });
    const input = Float32Array.from({ length: 8 * 64 }, (_, i) => (i % 5) - 2);
    const output = runAceDenseCpu(s, input);
    expect(output.length).toBe(8 * 64);
    for (let i = 0; i < output.length; i++) expect(output[i]).toBeCloseTo(Math.max(0, input[i]!), 6);
  });

  it('refuses a non-static shape, a bad weight count, and a disconnected layer', () => {
    expect(() =>
      lowerAceDense(
        spec({
          inputChannels: 12,
          layers: [{ weight: identity(12), inChannels: 12, outChannels: 8 }],
        }),
      ),
    ).toThrow(/multiple of 8/);
    expect(() => lowerAceDense(spec({ bucket: 32 as 16 }))).toThrow(/bucket/);
    expect(() => lowerAceDense(spec({ bucket: 16 }))).toThrow(/Program Inference error/);
    expect(() =>
      lowerAceDense(spec({ layers: [{ weight: [1, 2], inChannels: 8, outChannels: 8 }] })),
    ).toThrow(/expected 8x8=64/);
    expect(() =>
      lowerAceDense(
        spec({
          layers: [
            { weight: identity(8), inChannels: 8, outChannels: 8 },
            { weight: identity(8), inChannels: 16, outChannels: 8 },
          ],
        }),
      ),
    ).toThrow(/expects 16 input channels/);
  });

  it('round-trips finite fp16 values and preserves normal fp16 rounding', () => {
    for (const value of [0, 1, -1, 0.5, 1.5, 65504, -65504, 2 ** -14, 3.14159]) {
      const bits = f32ToF16Bits(value);
      expect(f16BitsToF32(bits)).toBeCloseTo(value, 2);
    }
    expect(f32ToF16Bits(Number.NaN)).toBe(0x7e00);
    expect(f32ToF16Bits(Infinity)).toBe(0x7c00);
    expect(f32ToF16Bits(-Infinity)).toBe(0xfc00);
    expect(f16BitsToF32(0x3c00)).toBe(1);
    expect(f16BitsToF32(0xbc00)).toBe(-1);
  });
});
