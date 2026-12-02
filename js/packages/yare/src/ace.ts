// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Ace: the static Apple Neural Engine lowering tier.
 *
 * Yare functions are total, straight-line DAGs, which is exactly the shape the ANE accepts. This
 * module lowers the dense, 1x1-convolution-shaped subset of that DAG into Apple MIL text plus the
 * weight blob `_ANEInMemoryModelDescriptor` expects.
 *
 * Two details are easy to get wrong and were verified against a real M1 Max:
 *
 * - **fp16 I/O.** M1/M2 ANE rejects fp32 live-ins with `Invalid tensor format!`. The generated
 *   function therefore takes and returns `fp16`; the host converts. M4 can cast, but there is no
 *   reason to pay for a second representation here.
 * - **Weight blob data_offset.** The blob has a 64-byte global header, then one 64-byte chunk header
 *   per tensor. A chunk must carry both its data size (byte 8) and the absolute file offset of its
 *   data (byte 16). Omitting the offset compiles and loads, then returns a sentinel instead of a
 *   computation — the failure mode the sample bridge in `docs/Ace ANE Work` exhibited.
 *
 * The emitted MIL is deliberately the canonical CoreML form (`program(1.0)`, `<ios16>`, verbose
 * `tensor<string, []>` constants), not the shorter M4-only spelling. See
 * `docs/ace/ACE-ANE.md` for the measured constraints.
 */

export type AceBucket = 16 | 64 | 256;
export type AceActivation = 'none' | 'relu' | 'sigmoid' | 'silu';

/** One `y = activation(W x)` layer. `weight` is row-major `[outChannels][inChannels]`. */
export interface AceDenseLayer {
  readonly weight: ArrayLike<number>;
  readonly inChannels: number;
  readonly outChannels: number;
  /** Defaults to `none`. */
  readonly activation?: AceActivation;
}

export interface AceDenseSpec {
  readonly name: string;
  /** Static sequence bucket. This becomes the `S` dimension. */
  readonly bucket: AceBucket;
  readonly inputChannels: number;
  readonly layers: readonly AceDenseLayer[];
}

export interface AceDenseProgram {
  readonly name: string;
  readonly bucket: AceBucket;
  readonly inputChannels: number;
  readonly outputChannels: number;
  /** Number of conv layers in this MIL; multi-conv evaluates at bucket 64. */
  readonly layerCount: number;
  readonly mil: string;
  /** Global header + every chunk header + fp16 weights, ready for `@maiiam/ane`. */
  readonly weights: Uint8Array;
  /** Bytes per fp16 input tensor. */
  readonly inputBytes: number;
  /** Bytes per fp16 output tensor. */
  readonly outputBytes: number;
}

const BUCKETS = new Set<number>([16, 64, 256]);
const ACTIVATIONS = new Set<string>(['none', 'relu', 'sigmoid', 'silu']);
const HEADER_BYTES = 64;
const CHUNK_BYTES = 64;
const MAX_CHANNELS = 16_384;

const assertChannel = (value: unknown, what: string): number => {
  if (!Number.isInteger(value) || (value as number) < 8 || (value as number) > MAX_CHANNELS) {
    throw new Error(`ace: ${what} must be an integer in [8, ${MAX_CHANNELS}], got ${String(value)}.`);
  }
  if ((value as number) % 8 !== 0) {
    throw new Error(`ace: ${what} must be a multiple of 8 for the ANE spatial lanes, got ${value}.`);
  }
  return value as number;
};

const activation = (value: AceActivation | undefined): AceActivation => {
  const a = value ?? 'none';
  if (!ACTIVATIONS.has(a)) throw new Error(`ace: unknown activation '${String(a)}'.`);
  return a;
};
/**
 * Convert one f32 to an IEEE-754 binary16 bit pattern, round-to-nearest-even. Kept explicit because
 * Node's `Float16Array` is not available on every supported Node/Electron pair.
 */
const f16Scratch = new Float32Array(1);
const f16ScratchBits = new Uint32Array(f16Scratch.buffer);

export function f32ToF16Bits(value: number): number {
  if (Number.isNaN(value)) return 0x7e00;
  if (value === Infinity) return 0x7c00;
  if (value === -Infinity) return 0xfc00;

  f16Scratch[0] = value;
  const x = f16ScratchBits[0]!;
  const sign = (x >>> 16) & 0x8000;
  let exponent = ((x >>> 23) & 0xff) - 127 + 15;
  let mantissa = x & 0x7fffff;

  if (exponent <= 0) {
    if (exponent < -10) return sign;
    mantissa = (mantissa | 0x800000) >>> (1 - exponent);
    const rounded = mantissa + ((mantissa >>> 13) & 1);
    return sign | (rounded >>> 13);
  }
  if (exponent >= 31) return sign | 0x7c00;

  const rounded = mantissa + 0x1000 + ((mantissa >>> 13) & 1);
  if (rounded & 0x800000) {
    exponent += 1;
    if (exponent >= 31) return sign | 0x7c00;
    return sign | (exponent << 10);
  }
  return sign | (exponent << 10) | (rounded >>> 13);
}

/** Inverse of {@link f32ToF16Bits}; exact for every finite binary16 value. */
export function f16BitsToF32(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
}

const writeF16 = (view: DataView, offset: number, value: number): void => {
  view.setUint16(offset, f32ToF16Bits(value), true);
};

/**
 * Build the weight blob. Each chunk starts at `64 + sum(previous chunk sizes)`; its data starts 64
 * bytes later. `BLOBFILE(offset)` points at the chunk, not at the data.
 */
export interface AceWeightTensor {
  readonly weight: ArrayLike<number>;
  readonly inChannels: number;
  readonly outChannels: number;
}

export function buildAceWeightBlob(tensors: readonly AceWeightTensor[]): {
  blob: Uint8Array;
  offsets: number[];
} {
  const sizes = tensors.map((l) => l.outChannels * l.inChannels * 2);
  const total = HEADER_BYTES + tensors.reduce((sum, _l, i) => sum + CHUNK_BYTES + sizes[i]!, 0);
  const blob = new Uint8Array(total);
  const view = new DataView(blob.buffer);
  // Global blob header, matching CoreML's emitted weight.bin.
  blob[0] = 0x01;
  blob[4] = 0x02;

  const offsets: number[] = [];
  let at = HEADER_BYTES;
  for (let i = 0; i < tensors.length; i++) {
    const layer = tensors[i]!;
    const size = sizes[i]!;
    offsets.push(at);
    blob[at] = 0xef;
    blob[at + 1] = 0xbe;
    blob[at + 2] = 0xad;
    blob[at + 3] = 0xde;
    blob[at + 4] = 0x01; // chunk version
    view.setUint32(at + 8, size, true); // data size
    view.setUint32(at + 16, at + CHUNK_BYTES, true); // absolute data offset

    const dataAt = at + CHUNK_BYTES;
    const expected = layer.outChannels * layer.inChannels;
    if (layer.weight.length !== expected) {
      throw new Error(
        `ace: layer '${i}' has ${layer.weight.length} weights; expected ${layer.outChannels}x${layer.inChannels}=${expected}.`,
      );
    }
    for (let w = 0; w < expected; w++) {
      const value = layer.weight[w];
      if (value === undefined || !Number.isFinite(value)) {
        throw new Error(`ace: layer '${i}' weight ${w} is not finite.`);
      }
      writeF16(view, dataAt + w * 2, value);
    }
    at = dataAt + size;
  }
  return { blob, offsets };
}

const indent = '        ';

/**
 * Lower a stack of dense layers. A single layer is a 1x1 convolution; later layers consume the
 * previous output. A two-conv MIL with two weight chunks was verified on the M1 Max here at bucket
 * 64. Bucket 16 is the one shape that does not evaluate, so it is refused above.
 */
export function lowerAceDense(spec: AceDenseSpec): AceDenseProgram {
  if (!spec.name || !/^[A-Za-z_][A-Za-z0-9_-]*$/.test(spec.name)) {
    throw new Error(`ace: program name must be a simple identifier, got '${spec.name}'.`);
  }
  if (!BUCKETS.has(spec.bucket)) {
    throw new Error(`ace: bucket must be one of 16, 64, 256; got ${String(spec.bucket)}.`);
  }
  if (spec.bucket === 16) {
    throw new Error(
      'ace: a 16-wide conv compiles and loads on M1/M2 but fails at evaluate with Program Inference error; use bucket 64 and mask the unused positions.',
    );
  }
  const inputChannels = assertChannel(spec.inputChannels, 'inputChannels');
  if (!spec.layers.length) throw new Error('ace: a program needs at least one dense layer.');
  if (spec.layers.length > 32) throw new Error('ace: at most 32 dense layers per program.');

  const layers: (AceDenseLayer & { outChannels: number; inChannels: number; activation: AceActivation })[] =
    [];
  let channels = inputChannels;
  for (let i = 0; i < spec.layers.length; i++) {
    const layer = spec.layers[i]!;
    if (layer.inChannels !== channels) {
      throw new Error(
        `ace: layer ${i} expects ${layer.inChannels} input channels but the previous output is ${channels}.`,
      );
    }
    const outChannels = assertChannel(layer.outChannels, `layer ${i} outChannels`);
    layers.push({ ...layer, inChannels: channels, outChannels, activation: activation(layer.activation) });
    channels = outChannels;
  }

  const { blob, offsets } = buildAceWeightBlob(layers);
  const lines: string[] = [];
  lines.push(`program(1.0)`);
  lines.push('[buildInfo = dict<tensor<string, []>, tensor<string, []>>({{"coremlc-version", "3505.4.1"}})]');
  lines.push('{');
  lines.push(`    func main<ios16>(tensor<fp16, [1, ${inputChannels}, 1, ${spec.bucket}]> x) {`);
  const constString = (name: string, value: string): string =>
    `${indent}tensor<string, []> ${name} = const()[name = tensor<string, []>("${name}"), val = tensor<string, []>("${value}")];`;
  lines.push(constString('c_pad_type', 'valid'));
  lines.push(
    `${indent}tensor<int32, [2]> c_strides = const()[name = tensor<string, []>("c_strides"), val = tensor<int32, [2]>([1, 1])];`,
  );
  lines.push(
    `${indent}tensor<int32, [4]> c_pad = const()[name = tensor<string, []>("c_pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];`,
  );
  lines.push(
    `${indent}tensor<int32, [2]> c_dilations = const()[name = tensor<string, []>("c_dilations"), val = tensor<int32, [2]>([1, 1])];`,
  );
  lines.push(
    `${indent}tensor<int32, []> c_groups = const()[name = tensor<string, []>("c_groups"), val = tensor<int32, []>(1)];`,
  );

  let previous = 'x';
  for (let i = 0; i < layers.length; i++) {
    const layer = layers[i]!;
    const weightName = `W${i}`;
    lines.push(
      `${indent}tensor<fp16, [${layer.outChannels}, ${layer.inChannels}, 1, 1]> ${weightName} = const()[name = tensor<string, []>("${weightName}"), ` +
        `val = tensor<fp16, [${layer.outChannels}, ${layer.inChannels}, 1, 1]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), ` +
        `offset = tensor<uint64, []>(${offsets[i]})))];`,
    );
    const convName = `conv${i}`;
    lines.push(
      `${indent}tensor<fp16, [1, ${layer.outChannels}, 1, ${spec.bucket}]> ${convName} = conv(dilations = c_dilations, groups = c_groups, ` +
        `pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = ${weightName}, x = ${previous})[name = tensor<string, []>("${convName}")];`,
    );
    previous = convName;
    if (layer.activation !== 'none') {
      const outName = `act${i}`;
      if (layer.activation === 'silu') {
        const sigName = `sig${i}`;
        lines.push(
          `${indent}tensor<fp16, [1, ${layer.outChannels}, 1, ${spec.bucket}]> ${sigName} = sigmoid(x = ${previous})[name = tensor<string, []>("${sigName}")];`,
        );
        lines.push(
          `${indent}tensor<fp16, [1, ${layer.outChannels}, 1, ${spec.bucket}]> ${outName} = mul(x = ${previous}, y = ${sigName})[name = tensor<string, []>("${outName}")];`,
        );
      } else {
        lines.push(
          `${indent}tensor<fp16, [1, ${layer.outChannels}, 1, ${spec.bucket}]> ${outName} = ${layer.activation}(x = ${previous})[name = tensor<string, []>("${outName}")];`,
        );
      }
      previous = outName;
    }
  }
  lines.push(`    } -> (${previous});`);
  lines.push('}');

  const outputChannels = layers[layers.length - 1]!.outChannels;
  return {
    name: spec.name,
    bucket: spec.bucket,
    inputChannels,
    outputChannels,
    layerCount: layers.length,
    mil: `${lines.join('\n')}\n`,
    weights: blob,
    inputBytes: inputChannels * spec.bucket * 2,
    outputBytes: outputChannels * spec.bucket * 2,
  };
}

/**
 * Lower a stack into **one program per layer**.
 *
 * This is an isolation option, not a hardware workaround: multi-conv MIL works at bucket 64 on the
 * tested M1 Max. Splitting is useful when a caller wants to reuse or replace a layer, keep each
 * compiled program smaller, or chain across processes; the host carries the fp16 output forward.
 */
export function lowerAceDenseStack(spec: AceDenseSpec): AceDenseProgram[] {
  const inputChannels = assertChannel(spec.inputChannels, 'inputChannels');
  if (!BUCKETS.has(spec.bucket)) {
    throw new Error(`ace: bucket must be one of 16, 64, 256; got ${String(spec.bucket)}.`);
  }
  if (!spec.layers.length) throw new Error('ace: a stack needs at least one dense layer.');
  let channels = inputChannels;
  return spec.layers.map((layer, index) => {
    if (layer.inChannels !== channels) {
      throw new Error(
        `ace: layer ${index} expects ${layer.inChannels} input channels but the previous output is ${channels}.`,
      );
    }
    const program = lowerAceDense({
      name: `${spec.name}_l${index}`,
      bucket: spec.bucket,
      inputChannels: channels,
      layers: [{ ...layer, inChannels: channels }],
    });
    channels = program.outputChannels;
    return program;
  });
}

/**
 * Reference implementation with the same layout as the ANE tensor: channel-major
 * `[1, C, 1, S]`, so `input[c * bucket + s]`.
 *
 * It runs in f32 and is for tests and for the honest CPU fallback; it is not bit-identical to fp16
 * ANE output, and callers must compare with a tolerance.
 */
export function runAceDenseCpu(spec: AceDenseSpec, input: ArrayLike<number>): Float32Array {
  const program = lowerAceDense(spec);
  if (input.length !== program.inputChannels * program.bucket) {
    throw new Error(
      `ace: input has ${input.length} values; expected ${program.inputChannels * program.bucket} ` +
        `(${program.inputChannels} channels x ${program.bucket} bucket).`,
    );
  }
  let current = Float32Array.from(input);
  for (const layer of spec.layers) {
    const { inChannels, outChannels, weight } = layer;
    const next = new Float32Array(outChannels * program.bucket);
    for (let o = 0; o < outChannels; o++) {
      for (let s = 0; s < program.bucket; s++) {
        let sum = 0;
        for (let i = 0; i < inChannels; i++) {
          sum += (weight[o * inChannels + i] ?? 0) * (current[i * program.bucket + s] ?? 0);
        }
        const a = activation(layer.activation);
        next[o * program.bucket + s] =
          a === 'relu'
            ? Math.max(0, sum)
            : a === 'sigmoid'
              ? 1 / (1 + Math.exp(-sum))
              : a === 'silu'
                ? sum / (1 + Math.exp(-sum))
                : sum;
      }
    }
    current = next;
  }
  return current;
}
