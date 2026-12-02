// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * VAE Decoder 2D Conv -> Apple Neural Engine (`<ios16>` MIL) Lowering (`@aamt/yare`).
 *
 * `docs/aamt/DIFFUSION-ENGINE.md` §0.2 measured the WebGPU direct `conv2d` VAE decoder at
 * **68.5 s** for a 1024² image — because Apple Silicon's Neural Engine (ANE) is a dedicated
 * hardware 2D convolution accelerator while direct WebGPU `conv2d` is unvectorized.
 *
 * This module lowers any VAE ResNet 2D convolution (`3×3` or `1×1`, `[1, C_in, H, W] -> [1, C_out, H, W]`)
 * with optional bias and SiLU activation directly into a verified `<ios16>` ANE MIL program +
 * packed fp16 BLOBFILE weight buffer (matching `ace.ts`'s exact BLOBFILE v2 header format!).
 */

import { f32ToF16Bits } from './ace';

export interface VaeConv2dAneSpec {
  readonly name: string;
  readonly inChannels: number;
  readonly outChannels: number;
  readonly height: number;
  readonly width: number;
  /** Spatial kernel size (`1` or `3`, default `3`). */
  readonly kernelSize?: 1 | 3;
  /** Row-major `[outChannels, inChannels, kernelSize, kernelSize]`. */
  readonly weight: ArrayLike<number>;
  /** Optional bias `[outChannels]`. */
  readonly bias?: ArrayLike<number>;
  /** Optional fused SiLU activation after conv+bias (`none` | `silu`). */
  readonly activation?: 'none' | 'silu';
}

export interface CompiledVaeConv2dAne {
  readonly name: string;
  readonly inChannels: number;
  readonly outChannels: number;
  readonly height: number;
  readonly width: number;
  readonly kernelSize: 1 | 3;
  readonly mil: string;
  /** Packed BLOBFILE v2 fp16 weight (+ optional bias) binary ready for `@maiiam/ane`. */
  readonly weights: Uint8Array;
  readonly inputBytes: number;
  readonly outputBytes: number;
}

const HEADER_BYTES = 64;
const CHUNK_BYTES = 64;

function packBlobfileFp16Chunks(chunks: readonly ArrayLike<number>[]): { blob: Uint8Array; offsets: number[] } {
  const offsets: number[] = [];
  let total = HEADER_BYTES;
  for (const ch of chunks) {
    offsets.push(total);
    total += CHUNK_BYTES + ch.length * 2;
  }
  const blob = new Uint8Array(total);
  const dv = new DataView(blob.buffer);
  // BLOBFILE v2 header (matching ace.ts)
  dv.setUint32(0, 1, true);
  dv.setUint32(4, 2, true);

  let cursor = HEADER_BYTES;
  for (const ch of chunks) {
    const dataBytes = ch.length * 2;
    const dataOffset = cursor + CHUNK_BYTES;
    dv.setUint32(cursor + 0, 0xdeadbeef, true);
    dv.setUint32(cursor + 4, 1, true);
    dv.setUint32(cursor + 8, dataBytes, true);
    dv.setUint32(cursor + 16, dataOffset, true);
    for (let i = 0; i < ch.length; i++) {
      dv.setUint16(dataOffset + i * 2, f32ToF16Bits(ch[i] ?? 0), true);
    }
    cursor = dataOffset + dataBytes;
  }
  return { blob, offsets };
}

/**
 * Lower a VAE 2D convolution (`1×1` or `3×3`, `same` padding) to an Apple Neural Engine
 * `<ios16>` MIL program + fp16 BLOBFILE weight container.
 */
export function lowerVaeConv2dToAne(spec: VaeConv2dAneSpec): CompiledVaeConv2dAne {
  const k = spec.kernelSize ?? 3;
  const { inChannels, outChannels, height, width } = spec;
  if (inChannels < 1 || outChannels < 1 || height < 1 || width < 1) {
    throw new Error('vae-ane-bridge: channels and spatial dimensions must be positive integers.');
  }
  const expectedWeights = outChannels * inChannels * k * k;
  if (spec.weight.length !== expectedWeights) {
    throw new Error(`vae-ane-bridge: weight has ${spec.weight.length} values; expected ${expectedWeights}.`);
  }
  if (spec.bias && spec.bias.length !== outChannels) {
    throw new Error(`vae-ane-bridge: bias has ${spec.bias.length} values; expected ${outChannels}.`);
  }

  const chunks: ArrayLike<number>[] = [spec.weight];
  if (spec.bias) chunks.push(spec.bias);
  const { blob, offsets } = packBlobfileFp16Chunks(chunks);

  const pad = k === 3 ? 1 : 0;
  const lines: string[] = [
    'program(1.3)',
    '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}})]',
    '{',
    `  func main<ios16>(tensor<fp16, [1, ${inChannels}, ${height}, ${width}]> x) {`,
    '    string pt = const()[name=string("pt"), val=string("custom")];',
    `    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([${pad}, ${pad}, ${pad}, ${pad}])];`,
    '    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1, 1])];',
    '    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1, 1])];',
    '    int32 gr = const()[name=string("gr"), val=int32(1)];',
    `    tensor<fp16, [${outChannels}, ${inChannels}, ${k}, ${k}]> W = const()[name=string("W"), val=tensor<fp16, [${outChannels}, ${inChannels}, ${k}, ${k}]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64(${offsets[0]})))];`,
  ];

  let outVar = 'conv_out';
  if (spec.bias) {
    lines.push(
      `    tensor<fp16, [${outChannels}]> B = const()[name=string("B"), val=tensor<fp16, [${outChannels}]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64(${offsets[1]})))];`,
      `    tensor<fp16, [1, ${outChannels}, ${height}, ${width}]> conv_out = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, bias=B, x=x)[name=string("${spec.name}_conv")];`,
    );
  } else {
    lines.push(
      `    tensor<fp16, [1, ${outChannels}, ${height}, ${width}]> conv_out = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x)[name=string("${spec.name}_conv")];`,
    );
  }

  if (spec.activation === 'silu') {
    lines.push(
      `    tensor<fp16, [1, ${outChannels}, ${height}, ${width}]> sig = sigmoid(x=conv_out)[name=string("${spec.name}_sig")];`,
      `    tensor<fp16, [1, ${outChannels}, ${height}, ${width}]> y = mul(x=conv_out, y=sig)[name=string("${spec.name}_silu")];`,
    );
    outVar = 'y';
  }

  lines.push(`  } -> (${outVar});`, '}');

  return {
    name: spec.name,
    inChannels,
    outChannels,
    height,
    width,
    kernelSize: k,
    mil: lines.join('\n'),
    weights: blob,
    inputBytes: inChannels * height * width * 2,
    outputBytes: outChannels * height * width * 2,
  };
}

/** CPU reference evaluator for `VaeConv2dAneSpec` (used to verify numerical parity). */
export function runVaeConv2dCpu(spec: VaeConv2dAneSpec, x: Float32Array): Float32Array {
  const k = spec.kernelSize ?? 3;
  const pad = k === 3 ? 1 : 0;
  const { inChannels, outChannels, height, width, weight, bias, activation } = spec;
  const out = new Float32Array(outChannels * height * width);
  for (let oc = 0; oc < outChannels; oc++) {
    const bVal = bias ? (bias[oc] ?? 0) : 0;
    for (let y = 0; y < height; y++) {
      for (let xPos = 0; xPos < width; xPos++) {
        let sum = bVal;
        for (let ic = 0; ic < inChannels; ic++) {
          const wBase = (oc * inChannels + ic) * k * k;
          const xBase = ic * height * width;
          for (let ky = 0; ky < k; ky++) {
            const iy = y + ky - pad;
            if (iy < 0 || iy >= height) continue;
            for (let kx = 0; kx < k; kx++) {
              const ix = xPos + kx - pad;
              if (ix < 0 || ix >= width) continue;
              sum += (weight[wBase + ky * k + kx] ?? 0) * x[xBase + iy * width + ix]!;
            }
          }
        }
        if (activation === 'silu') sum = sum / (1 + Math.exp(-sum));
        out[(oc * height + y) * width + xPos] = sum;
      }
    }
  }
  return out;
}
