// Shared bit-exact Pure-JS neural kernels for TinyVoca and FrenchG2P.
// Preserves exact IEEE-754 f64 accumulation order (bias first, inputs 0..inputs-1)
// and single f32 rounding on destination store.

let fourScratch = new Float64Array(4 * 512);
let attnShareScratch = new Float32Array(4 * 512);
let attnMixScratch = new Float32Array(4 * 64);
const ropeCache = new Map();

/**
 * 4x4 blocked GEMM: y[t, o] = (bias ? bias[o] : 0) + sum_{i=0..inputs-1} weight[o, i] * x[t, i].
 * Caller owns output Float32Array `y` (length >= count * outputs). Bit-exact to 4x2 reference.
 */
export function multiplyInto(x, count, weight, bias, outputs, inputs, y) {
  if (count <= 0 || outputs <= 0) return y;
  const n4 = 4 * inputs;
  if (n4 > fourScratch.length) fourScratch = new Float64Array(n4);
  const four = fourScratch;
  const oEnd4 = outputs & ~3;

  for (let t = 0; t < count; t += 4) {
    const t1 = t + 1 < count ? t + 1 : count - 1;
    const t2 = t + 2 < count ? t + 2 : count - 1;
    const t3 = t + 3 < count ? t + 3 : count - 1;
    const x0Off = t * inputs, x1Off = t1 * inputs, x2Off = t2 * inputs, x3Off = t3 * inputs;
    for (let i = 0, p = 0; i < inputs; i++, p += 4) {
      four[p] = x[x0Off + i];
      four[p + 1] = x[x1Off + i];
      four[p + 2] = x[x2Off + i];
      four[p + 3] = x[x3Off + i];
    }

    const y0Off = t * outputs, y1Off = t1 * outputs, y2Off = t2 * outputs, y3Off = t3 * outputs;
    let o = 0;
    for (; o < oEnd4; o += 4) {
      let a0, b0, c0, d0;
      if (bias) {
        a0 = bias[o]; b0 = bias[o + 1]; c0 = bias[o + 2]; d0 = bias[o + 3];
      } else {
        a0 = 0; b0 = 0; c0 = 0; d0 = 0;
      }
      let a1 = a0, a2 = a0, a3 = a0;
      let b1 = b0, b2 = b0, b3 = b0;
      let c1 = c0, c2 = c0, c3 = c0;
      let d1 = d0, d2 = d0, d3 = d0;
      const w0 = o * inputs, w1 = w0 + inputs, w2 = w1 + inputs, w3 = w2 + inputs;
      for (let i = 0, k = 0; i < n4; i += 4, k++) {
        const x0 = four[i], x1 = four[i + 1], x2 = four[i + 2], x3 = four[i + 3];
        const v0 = weight[w0 + k], v1 = weight[w1 + k], v2 = weight[w2 + k], v3 = weight[w3 + k];
        a0 += v0 * x0; a1 += v0 * x1; a2 += v0 * x2; a3 += v0 * x3;
        b0 += v1 * x0; b1 += v1 * x1; b2 += v1 * x2; b3 += v1 * x3;
        c0 += v2 * x0; c1 += v2 * x1; c2 += v2 * x2; c3 += v2 * x3;
        d0 += v3 * x0; d1 += v3 * x1; d2 += v3 * x2; d3 += v3 * x3;
      }
      y[y0Off + o] = a0; y[y1Off + o] = a1; y[y2Off + o] = a2; y[y3Off + o] = a3;
      y[y0Off + o + 1] = b0; y[y1Off + o + 1] = b1; y[y2Off + o + 1] = b2; y[y3Off + o + 1] = b3;
      y[y0Off + o + 2] = c0; y[y1Off + o + 2] = c1; y[y2Off + o + 2] = c2; y[y3Off + o + 2] = c3;
      y[y0Off + o + 3] = d0; y[y1Off + o + 3] = d1; y[y2Off + o + 3] = d2; y[y3Off + o + 3] = d3;
    }
    for (; o < outputs; o++) {
      let a0 = bias ? bias[o] : 0, a1 = a0, a2 = a0, a3 = a0;
      const w0 = o * inputs;
      for (let i = 0, k = 0; i < n4; i += 4, k++) {
        const v0 = weight[w0 + k];
        a0 += v0 * four[i]; a1 += v0 * four[i + 1]; a2 += v0 * four[i + 2]; a3 += v0 * four[i + 3];
      }
      y[y0Off + o] = a0; y[y1Off + o] = a1; y[y2Off + o] = a2; y[y3Off + o] = a3;
    }
  }
  return y;
}

/**
 * 4x2 reference-tile GEMM kept for cross-engine / x86 benchmarking comparisons.
 */
export function multiplyInto4x2(x, count, weight, bias, outputs, inputs, y) {
  if (count <= 0 || outputs <= 0) return y;
  const n4 = 4 * inputs;
  if (n4 > fourScratch.length) fourScratch = new Float64Array(n4);
  const four = fourScratch;
  const oEnd2 = outputs & ~1;

  for (let t = 0; t < count; t += 4) {
    const t1 = t + 1 < count ? t + 1 : count - 1;
    const t2 = t + 2 < count ? t + 2 : count - 1;
    const t3 = t + 3 < count ? t + 3 : count - 1;
    const x0Off = t * inputs, x1Off = t1 * inputs, x2Off = t2 * inputs, x3Off = t3 * inputs;
    for (let i = 0, p = 0; i < inputs; i++, p += 4) {
      four[p] = x[x0Off + i];
      four[p + 1] = x[x1Off + i];
      four[p + 2] = x[x2Off + i];
      four[p + 3] = x[x3Off + i];
    }

    const y0Off = t * outputs, y1Off = t1 * outputs, y2Off = t2 * outputs, y3Off = t3 * outputs;
    let o = 0;
    for (; o < oEnd2; o += 2) {
      let a0 = bias ? bias[o] : 0, a1 = a0, a2 = a0, a3 = a0;
      let b0 = bias ? bias[o + 1] : 0, b1 = b0, b2 = b0, b3 = b0;
      let w0 = o * inputs, w1 = w0 + inputs;
      for (let i = 0; i < n4; i += 4, w0++, w1++) {
        const x0 = four[i], x1 = four[i + 1], x2 = four[i + 2], x3 = four[i + 3];
        const v0 = weight[w0], v1 = weight[w1];
        a0 += v0 * x0; a1 += v0 * x1; a2 += v0 * x2; a3 += v0 * x3;
        b0 += v1 * x0; b1 += v1 * x1; b2 += v1 * x2; b3 += v1 * x3;
      }
      y[y0Off + o] = a0; y[y1Off + o] = a1; y[y2Off + o] = a2; y[y3Off + o] = a3;
      y[y0Off + o + 1] = b0; y[y1Off + o + 1] = b1; y[y2Off + o + 1] = b2; y[y3Off + o + 1] = b3;
    }
    if (o < outputs) {
      let a0 = bias ? bias[o] : 0, a1 = a0, a2 = a0, a3 = a0;
      for (let i = 0, w0 = o * inputs; i < n4; i += 4, w0++) {
        const v0 = weight[w0];
        a0 += v0 * four[i]; a1 += v0 * four[i + 1]; a2 += v0 * four[i + 2]; a3 += v0 * four[i + 3];
      }
      y[y0Off + o] = a0; y[y1Off + o] = a1; y[y2Off + o] = a2; y[y3Off + o] = a3;
    }
  }
  return y;
}

function depthwiseGenericRange(x, count, weight, bias, channels, taps, dilation, reach, y, tFrom, tTo) {
  for (let t = tFrom; t < tTo; t++) {
    const outRow = t * channels;
    for (let c = 0; c < channels; c++) {
      let sum = bias ? bias[c] : 0;
      const wBase = c * taps;
      for (let k = 0; k < taps; k++) {
        const pos = t + (k - reach) * dilation;
        if (pos >= 0 && pos < count) sum += weight[wBase + k] * x[pos * channels + c];
      }
      y[outRow + c] = sum;
    }
  }
}

/**
 * Depthwise 1D convolution with unrolled 7-tap (ConvNeXt/attn) and 5-tap (duration) interiors
 * and exact bias-first generic edges skipping out-of-bounds taps.
 */
export function depthwiseInto(x, count, weight, bias, channels, taps, dilation, y) {
  if (count <= 0 || channels <= 0) return y;
  const reach = taps >> 1;

  if (taps === 7) {
    const edge = 3 * dilation;
    const leftEnd = Math.min(count, edge);
    const rightStart = Math.max(leftEnd, count - edge);
    if (leftEnd > 0) depthwiseGenericRange(x, count, weight, bias, channels, 7, dilation, 3, y, 0, leftEnd);
    const d1 = dilation * channels, d2 = 2 * d1, d3 = 3 * d1;
    if (bias) {
      for (let t = leftEnd; t < rightStart; t++) {
        const b3 = t * channels;
        const b0 = b3 - d3, b1 = b3 - d2, b2 = b3 - d1, b4 = b3 + d1, b5 = b3 + d2, b6 = b3 + d3;
        for (let c = 0, w = 0; c < channels; c++, w += 7) {
          let sum = bias[c];
          sum += weight[w] * x[b0 + c];
          sum += weight[w + 1] * x[b1 + c];
          sum += weight[w + 2] * x[b2 + c];
          sum += weight[w + 3] * x[b3 + c];
          sum += weight[w + 4] * x[b4 + c];
          sum += weight[w + 5] * x[b5 + c];
          sum += weight[w + 6] * x[b6 + c];
          y[b3 + c] = sum;
        }
      }
    } else {
      for (let t = leftEnd; t < rightStart; t++) {
        const b3 = t * channels;
        const b0 = b3 - d3, b1 = b3 - d2, b2 = b3 - d1, b4 = b3 + d1, b5 = b3 + d2, b6 = b3 + d3;
        for (let c = 0, w = 0; c < channels; c++, w += 7) {
          let sum = 0;
          sum += weight[w] * x[b0 + c];
          sum += weight[w + 1] * x[b1 + c];
          sum += weight[w + 2] * x[b2 + c];
          sum += weight[w + 3] * x[b3 + c];
          sum += weight[w + 4] * x[b4 + c];
          sum += weight[w + 5] * x[b5 + c];
          sum += weight[w + 6] * x[b6 + c];
          y[b3 + c] = sum;
        }
      }
    }
    if (rightStart < count) depthwiseGenericRange(x, count, weight, bias, channels, 7, dilation, 3, y, rightStart, count);
    return y;
  }

  if (taps === 5) {
    const edge = 2 * dilation;
    const leftEnd = Math.min(count, edge);
    const rightStart = Math.max(leftEnd, count - edge);
    if (leftEnd > 0) depthwiseGenericRange(x, count, weight, bias, channels, 5, dilation, 2, y, 0, leftEnd);
    const d1 = dilation * channels, d2 = 2 * d1;
    if (bias) {
      for (let t = leftEnd; t < rightStart; t++) {
        const b2 = t * channels;
        const b0 = b2 - d2, b1 = b2 - d1, b3 = b2 + d1, b4 = b2 + d2;
        for (let c = 0, w = 0; c < channels; c++, w += 5) {
          let sum = bias[c];
          sum += weight[w] * x[b0 + c];
          sum += weight[w + 1] * x[b1 + c];
          sum += weight[w + 2] * x[b2 + c];
          sum += weight[w + 3] * x[b3 + c];
          sum += weight[w + 4] * x[b4 + c];
          y[b2 + c] = sum;
        }
      }
    } else {
      for (let t = leftEnd; t < rightStart; t++) {
        const b2 = t * channels;
        const b0 = b2 - d2, b1 = b2 - d1, b3 = b2 + d1, b4 = b2 + d2;
        for (let c = 0, w = 0; c < channels; c++, w += 5) {
          let sum = 0;
          sum += weight[w] * x[b0 + c];
          sum += weight[w + 1] * x[b1 + c];
          sum += weight[w + 2] * x[b2 + c];
          sum += weight[w + 3] * x[b3 + c];
          sum += weight[w + 4] * x[b4 + c];
          y[b2 + c] = sum;
        }
      }
    }
    if (rightStart < count) depthwiseGenericRange(x, count, weight, bias, channels, 5, dilation, 2, y, rightStart, count);
    return y;
  }

  depthwiseGenericRange(x, count, weight, bias, channels, taps, dilation, reach, y, 0, count);
  return y;
}

/**
 * Cached f64 RoPE cos/sin table keyed by head `width`.
 * Uses precomputed `denom[j] = 10000 ** ((2 * j) / width)` so `t / denom[j]` is bit-identical.
 */
export function ropeTable(count, width) {
  let entry = ropeCache.get(width);
  if (!entry) {
    const half = width >> 1;
    const denom = new Float64Array(half);
    for (let j = 0; j < half; j++) denom[j] = 10000 ** ((2 * j) / width);
    entry = { cap: 0, table: new Float64Array(0), denom };
    ropeCache.set(width, entry);
  }
  if (count > entry.cap) {
    const oldCap = entry.cap;
    const cap = Math.max(count, oldCap ? oldCap * 2 : 256);
    const table = new Float64Array(cap * width);
    if (oldCap > 0) table.set(entry.table);
    const { denom } = entry;
    for (let t = oldCap; t < cap; t++) {
      const row = t * width;
      for (let i = 0, j = 0; i < width; i += 2, j++) {
        const angle = t / denom[j];
        table[row + i] = Math.cos(angle);
        table[row + i + 1] = Math.sin(angle);
      }
    }
    entry.cap = cap;
    entry.table = table;
  }
  return entry.table;
}

/**
 * 4-query tiled self-attention head (Q * K^T -> softmax -> * V), eliminating the O(count^2) score matrix.
 * Preserves exact f32 score rounding, unrounded f64 `Math.exp` sum in `total`, and f32-rounded numerator.
 */
export function attentionHeadTiled(queries, keys, values, count, width, scale, mixed, channels, headOffset) {
  if (4 * count > attnShareScratch.length) attnShareScratch = new Float32Array(4 * count);
  if (4 * width > attnMixScratch.length) attnMixScratch = new Float32Array(4 * width);
  const share = attnShareScratch;
  const mix = attnMixScratch;

  for (let t = 0; t < count; t += 4) {
    const rows = t + 4 <= count ? 4 : count - t;
    const qSlice = queries.subarray(t * width, (t + rows) * width);
    multiplyInto(qSlice, rows, keys, null, count, width, share);

    for (let r = 0; r < rows; r++) {
      const row = r * count;
      let top = -Infinity, total = 0;
      for (let j = 0; j < count; j++) top = Math.max(top, share[row + j]);
      for (let j = 0; j < count; j++) {
        const e = Math.exp((share[row + j] - top) * scale);
        share[row + j] = e;
        total += e;
      }
      for (let j = 0; j < count; j++) share[row + j] /= total;
    }

    multiplyInto(share, rows, values, null, width, count, mix);
    for (let r = 0; r < rows; r++) {
      mixed.set(mix.subarray(r * width, (r + 1) * width), (t + r) * channels + headOffset);
    }
  }
}
