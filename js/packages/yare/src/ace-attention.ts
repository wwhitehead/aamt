// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Attention graphs for Ace.
 *
 * The M1 Max executes a full QKV → QKᵀ → softmax → PV → output-projection graph when the graph uses
 * the canonical MIL shapes: rank-3 matmuls, an explicit `transpose` perm, and
 * `softmax(axis = -1)`. This module emits that graph. {@link attentionFromQkv} remains the CPU
 * reference and the fallback for silicon where the full graph does not compile.
 */
import { buildAceWeightBlob, lowerAceDense, type AceBucket, type AceDenseProgram } from './ace';

export interface AceAttentionSpec {
  readonly name: string;
  readonly bucket: AceBucket;
  readonly channels: number;
  readonly heads: number;
  /** Row-major `[3 * channels][channels]`: Q rows, then K, then V. */
  readonly qkvWeight: ArrayLike<number>;
  /** Optional row-major `[channels][channels]` output projection. */
  readonly outWeight?: ArrayLike<number>;
}

export interface AceAttentionPrograms {
  readonly name: string;
  readonly bucket: AceBucket;
  readonly channels: number;
  readonly heads: number;
  readonly headDim: number;
  /** Full graph: QKV matmuls, QKᵀ, softmax, PV, and an optional output matmul. */
  readonly sdpa: AceDenseProgram;
  /** QKV convolution used by the host fallback. */
  readonly qkv: AceDenseProgram;
  readonly out?: AceDenseProgram;
}

const check = (value: number, what: string): number => {
  if (!Number.isInteger(value) || value < 1)
    throw new Error(`ace attention: ${what} must be a positive integer.`);
  return value;
};

function buildSdpaProgram(
  spec: AceAttentionSpec,
  channels: number,
  heads: number,
  headDim: number,
  qkvWeight: ArrayLike<number>,
  outWeight?: ArrayLike<number>,
): AceDenseProgram {
  const rows = (offset: number): Float32Array => {
    const out = new Float32Array(channels * channels);
    for (let i = 0; i < out.length; i++) out[i] = qkvWeight[offset * channels * channels + i] ?? 0;
    return out;
  };
  const tensors = [
    { weight: rows(0), inChannels: channels, outChannels: channels },
    { weight: rows(1), inChannels: channels, outChannels: channels },
    { weight: rows(2), inChannels: channels, outChannels: channels },
    ...(outWeight ? [{ weight: outWeight, inChannels: channels, outChannels: channels }] : []),
  ];
  const { blob, offsets } = buildAceWeightBlob(tensors);
  const bucket = spec.bucket;
  const w = (name: string, index: number): string =>
    `        tensor<fp16, [${channels}, ${channels}]> ${name} = const()[name = tensor<string, []>("${name}"), ` +
    `val = tensor<fp16, [${channels}, ${channels}]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), ` +
    `offset = tensor<uint64, []>(${offsets[index]})))];`;
  const lines = [
    `program(1.0)`,
    `[buildInfo = dict<tensor<string, []>, tensor<string, []>>({{"coremlc-version", "3505.4.1"}})]`,
    `{`,
    `    func main<ios16>(tensor<fp16, [1, ${channels}, 1, ${bucket}]> x) {`,
    `        tensor<int32,[3]> sh = const()[name = tensor<string, []>("sh"), val = tensor<int32,[3]>([1, ${channels}, ${bucket}])];`,
    `        tensor<int32,[3]> hs = const()[name = tensor<string, []>("hs"), val = tensor<int32,[3]>([${heads}, ${headDim}, ${bucket}])];`,
    `        tensor<int32,[3]> hp = const()[name = tensor<string, []>("hp"), val = tensor<int32,[3]>([0, 2, 1])];`,
    `        tensor<int32,[4]> sh4 = const()[name = tensor<string, []>("sh4"), val = tensor<int32,[4]>([1, ${channels}, 1, ${bucket}])];`,
    `        tensor<int32, []> ax = const()[name = tensor<string, []>("ax"), val = tensor<int32, []>(-1)];`,
    `        tensor<bool, []> f = const()[name = tensor<string, []>("f"), val = tensor<bool, []>(false)];`,
    `        tensor<bool, []> t = const()[name = tensor<string, []>("t"), val = tensor<bool, []>(true)];`,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> x3 = reshape(shape = sh, x = x)[name = tensor<string, []>("x3")];`,
    w('Wq', 0),
    w('Wk', 1),
    w('Wv', 2),
    `        tensor<fp16, [1, ${channels}, ${bucket}]> q = matmul(transpose_x = f, transpose_y = f, x = Wq, y = x3)[name = tensor<string, []>("q")];`,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> k = matmul(transpose_x = f, transpose_y = f, x = Wk, y = x3)[name = tensor<string, []>("k")];`,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> v = matmul(transpose_x = f, transpose_y = f, x = Wv, y = x3)[name = tensor<string, []>("v")];`,
    `        tensor<fp16, [${heads}, ${headDim}, ${bucket}]> qh = reshape(shape = hs, x = q)[name = tensor<string, []>("qh")];`,
    `        tensor<fp16, [${heads}, ${headDim}, ${bucket}]> kh = reshape(shape = hs, x = k)[name = tensor<string, []>("kh")];`,
    `        tensor<fp16, [${heads}, ${headDim}, ${bucket}]> vh = reshape(shape = hs, x = v)[name = tensor<string, []>("vh")];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${bucket}]> sc = matmul(transpose_x = t, transpose_y = f, x = qh, y = kh)[name = tensor<string, []>("sc")];`,
    `        tensor<fp16, []> scale = const()[name = tensor<string, []>("scale"), val = tensor<fp16, []>(${1 / Math.sqrt(headDim)})];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${bucket}]> scs = mul(x = sc, y = scale)[name = tensor<string, []>("scs")];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${bucket}]> pr = softmax(axis = ax, x = scs)[name = tensor<string, []>("pr")];`,
    `        tensor<fp16, [${heads}, ${bucket}, ${headDim}]> ct = matmul(transpose_x = f, transpose_y = f, x = pr, y = vh)[name = tensor<string, []>("ct")];`,
    `        tensor<fp16, [${heads}, ${headDim}, ${bucket}]> ctt = transpose(perm = hp, x = ct)[name = tensor<string, []>("ctt")];`,
    `        tensor<fp16, [1, ${channels}, ${bucket}]> c3 = reshape(shape = sh, x = ctt)[name = tensor<string, []>("c3")];`,
  ];
  let previous = 'c3';
  if (outWeight) {
    lines.push(w('Wo', 3));
    lines.push(
      `        tensor<fp16, [1, ${channels}, ${bucket}]> o = matmul(transpose_x = f, transpose_y = f, x = Wo, y = c3)[name = tensor<string, []>("o")];`,
    );
    previous = 'o';
  }
  lines.push(
    `        tensor<fp16, [1, ${channels}, 1, ${bucket}]> y = reshape(shape = sh4, x = ${previous})[name = tensor<string, []>("y")];`,
  );
  lines.push(`    } -> (y);`);
  lines.push('}');
  return {
    name: `${spec.name}_sdpa`,
    bucket: spec.bucket,
    inputChannels: channels,
    outputChannels: channels,
    layerCount: outWeight ? 4 : 3,
    mil: `${lines.join('\n')}\n`,
    weights: blob,
    inputBytes: channels * spec.bucket * 2,
    outputBytes: channels * spec.bucket * 2,
  };
}

export function lowerAceAttention(spec: AceAttentionSpec): AceAttentionPrograms {
  const channels = check(spec.channels, 'channels');
  const heads = check(spec.heads, 'heads');
  if (channels % 8 !== 0) throw new Error('ace attention: channels must be a multiple of 8.');
  if (channels % heads !== 0) throw new Error('ace attention: heads must divide channels.');
  if (spec.qkvWeight.length !== 3 * channels * channels) {
    throw new Error(
      `ace attention: qkvWeight has ${spec.qkvWeight.length} values; expected 3 * ${channels} * ${channels}.`,
    );
  }
  if (spec.outWeight && spec.outWeight.length !== channels * channels) {
    throw new Error(
      `ace attention: outWeight has ${spec.outWeight.length} values; expected ${channels} * ${channels}.`,
    );
  }

  const qkv = lowerAceDense({
    name: `${spec.name}_qkv`,
    bucket: spec.bucket,
    inputChannels: channels,
    layers: [{ weight: spec.qkvWeight, inChannels: channels, outChannels: 3 * channels }],
  });
  const out = spec.outWeight
    ? lowerAceDense({
        name: `${spec.name}_out`,
        bucket: spec.bucket,
        inputChannels: channels,
        layers: [{ weight: spec.outWeight, inChannels: channels, outChannels: channels }],
      })
    : undefined;
  const sdpa = buildSdpaProgram(spec, channels, heads, channels / heads, spec.qkvWeight, spec.outWeight);
  return {
    name: spec.name,
    bucket: spec.bucket,
    channels,
    heads,
    headDim: channels / heads,
    sdpa,
    qkv,
    ...(out ? { out } : {}),
  };
}

/**
 * Host attention from a channel-major `[3C][S]` QKV tensor. The score matrix for each head is
 * `S x S`, so the cost is `heads * S^2 * headDim`; at the 64-bucket this is small and does not
 * pretend to be an ANE matmul.
 */
export function attentionFromQkv(
  qkv: ArrayLike<number>,
  channels: number,
  heads: number,
  bucket: number,
): Float32Array {
  if (qkv.length !== 3 * channels * bucket) {
    throw new Error(`ace attention: qkv has ${qkv.length} values; expected ${3 * channels * bucket}.`);
  }
  if (channels % heads !== 0) throw new Error('ace attention: heads must divide channels.');
  const headDim = channels / heads;
  const scale = 1 / Math.sqrt(headDim);
  const context = new Float32Array(channels * bucket);
  for (let h = 0; h < heads; h++) {
    const base = h * headDim;
    for (let s = 0; s < bucket; s++) {
      const scores = new Float64Array(bucket);
      let max = -Infinity;
      for (let t = 0; t < bucket; t++) {
        let dot = 0;
        for (let d = 0; d < headDim; d++) {
          const q = qkv[(base + d) * bucket + s] ?? 0;
          const k = qkv[(channels + base + d) * bucket + t] ?? 0;
          dot += q * k;
        }
        scores[t] = dot * scale;
        if (scores[t]! > max) max = scores[t]!;
      }
      let sum = 0;
      for (let t = 0; t < bucket; t++) {
        scores[t] = Math.exp(scores[t]! - max);
        sum += scores[t]!;
      }
      const inv = sum > 0 ? 1 / sum : 0;
      for (let d = 0; d < headDim; d++) {
        let value = 0;
        for (let t = 0; t < bucket; t++) {
          value += scores[t]! * inv * (qkv[(2 * channels + base + d) * bucket + t] ?? 0);
        }
        context[(base + d) * bucket + s] = value;
      }
    }
  }
  return context;
}

/** CPU reference through both projections, used by the compiler tests. */
export function runAceAttentionCpu(spec: AceAttentionSpec, hidden: ArrayLike<number>): Float32Array {
  lowerAceAttention(spec);
  if (hidden.length !== spec.channels * spec.bucket) {
    throw new Error(
      `ace attention: hidden has ${hidden.length} values; expected ${spec.channels * spec.bucket}.`,
    );
  }
  const qkv = new Float32Array(3 * spec.channels * spec.bucket);
  for (let o = 0; o < 3 * spec.channels; o++) {
    for (let s = 0; s < spec.bucket; s++) {
      let sum = 0;
      for (let i = 0; i < spec.channels; i++) {
        sum += (spec.qkvWeight[o * spec.channels + i] ?? 0) * (hidden[i * spec.bucket + s] ?? 0);
      }
      qkv[o * spec.bucket + s] = sum;
    }
  }
  const context = attentionFromQkv(qkv, spec.channels, spec.heads, spec.bucket);
  if (!spec.outWeight) return context;
  const out = new Float32Array(spec.channels * spec.bucket);
  for (let o = 0; o < spec.channels; o++) {
    for (let s = 0; s < spec.bucket; s++) {
      let sum = 0;
      for (let i = 0; i < spec.channels; i++) {
        sum += (spec.outWeight[o * spec.channels + i] ?? 0) * (context[i * spec.bucket + s] ?? 0);
      }
      out[o * spec.bucket + s] = sum;
    }
  }
  return out;
}
