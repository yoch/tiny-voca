import { multiplyInto, depthwiseInto, ropeTable, attentionHeadTiled } from "./kernels.js";
import { createSimdBackend, disableSimd, isSimdReady, SimdTrapError } from "./simd.js";

export function readGGUF(buffer) {
  const view = new DataView(buffer), bytes = new Uint8Array(buffer), decoder = new TextDecoder();
  let at = 0;
  const u32 = () => (at += 4, view.getUint32(at - 4, true));
  const u64 = () => (at += 8, Number(view.getBigUint64(at - 8, true)));
  const string = () => { const size = u64(); at += size; return decoder.decode(bytes.subarray(at - size, at)); };
  const numbers = { 0: [1, "getUint8"], 1: [1, "getInt8"], 2: [2, "getUint16"], 3: [2, "getInt16"], 4: [4, "getUint32"],
                    5: [4, "getInt32"], 6: [4, "getFloat32"], 7: [1, "getUint8"], 10: [8, "getBigUint64"],
                    11: [8, "getBigInt64"], 12: [8, "getFloat64"] };
  const value = (type) => {
    if (type === 8) return string();
    if (type === 9) {
      const inner = u32(), count = u64();
      if (inner < 2) { at += count; return bytes.subarray(at - count, at); }
      return Array.from({ length: count }, () => value(inner));
    }
    const [size, read] = numbers[type];
    at += size;
    return Number(view[read](at - size, true));
  };

  if (u32() !== 0x46554747) throw new Error("not a GGUF file");
  u32();
  const tensorCount = u64(), keyCount = u64(), meta = {}, list = [], keysStart = at;
  const keys = {};
  for (let i = 0; i < keyCount; i++) {
    const from = at, key = string();
    meta[key] = value(u32());
    keys[key] = bytes.subarray(from, at);
  }
  for (let i = 0; i < tensorCount; i++) {
    const name = string(), shape = Array.from({ length: u32() }, u64).reverse();
    list.push({ name, shape, type: u32(), offset: u64() });
  }
  const align = meta["general.alignment"] || 32, start = Math.ceil(at / align) * align;
  const tensors = {};
  for (const { name, shape, type, offset } of list) {
    tensors[name] = { shape, type, data: unpack(buffer, start + offset, type, shape.reduce((a, b) => a * b, 1)) };
  }
  const files = {}, names = meta["audiocpp.embedded_files.names"] || [], offsets = meta["audiocpp.embedded_files.offsets"];
  names.forEach((name, i) => { files[name] = meta["audiocpp.embedded_files.data"].subarray(offsets[i], offsets[i + 1]); });
  return { meta, tensors, files, keys };
}

function unpack(buffer, start, type, count) {
  if (type === 0) return new Float32Array(buffer, start, count);
  const view = new DataView(buffer, start), out = new Float32Array(count);
  if (type === 1) {
    for (let i = 0; i < count; i++) out[i] = half(view.getUint16(2 * i, true));
  } else if (type === 8) {
    for (let i = 0, block = 0; i < count; i += 32, block += 34) {
      const scale = half(view.getUint16(block, true));
      const end = i + 32 < count ? i + 32 : count;
      for (let j = 0, k = i; k < end; j++, k++) {
        out[k] = scale * view.getInt8(block + 2 + j);
      }
    }
  } else if (type === 2) {
    for (let i = 0, block = 0; i < count; i += 32, block += 18) {
      const scale = half(view.getUint16(block, true));
      const end = i + 32 < count ? i + 32 : count;
      const mid = i + 16 < end ? i + 16 : end;
      for (let j = 0, k = i; k < mid; j++, k++) {
        out[k] = scale * ((view.getUint8(block + 2 + j) & 15) - 8);
      }
      for (let j = 0, k = mid; k < end; j++, k++) {
        out[k] = scale * ((view.getUint8(block + 2 + j) >> 4) - 8);
      }
    }
  } else {
    throw new Error(`tensor type ${type} is not supported`);
  }
  return out;
}

function half(bits) {
  const exponent = (bits >> 10) & 31, fraction = bits & 1023, sign = bits >> 15 ? -1 : 1;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export const spent = {};
const now = () => performance.now();
const tick = (name, since) => { spent[name] = (spent[name] || 0) + now() - since; };

let lent = [], spare = new Map(), activeSimd = null;
function floats(count) {
  const array = spare.get(count)?.pop() || new Float32Array(count);
  lent.push(array);
  return array;
}

function giveBack(mark) {
  for (const array of lent.splice(mark)) {
    if (!spare.has(array.length)) spare.set(array.length, []);
    spare.get(array.length).push(array);
  }
}

function multiply(x, count, weight, bias, outputs, inputs) {
  return multiplyInto(x, count, weight, bias, outputs, inputs, floats(count * outputs));
}

function linear(x, count, layer) {
  const since = now();
  const [outputs, inputs] = layer.shape;
  let y;
  if (activeSimd && activeSimd.has(layer)) {
    y = floats(count * outputs);
    if (!activeSimd.linearInto(layer, x, count, y)) {
      throw new SimdTrapError(new Error("SIMD linearInto returned null after has() check"));
    }
  } else {
    y = multiply(x, count, layer.weight, layer.bias, outputs, inputs);
  }
  tick("linear", since);
  return y;
}

function normalize(x, count, { weight, bias, rms = false }) {
  const since = now(), width = weight.length, y = floats(x.length);
  if (rms) {
    for (let t = 0; t < count; t++) {
      const row = t * width;
      let spread = 0;
      for (let i = 0; i < width; i++) spread += x[row + i] ** 2;
      const scale = 1 / Math.sqrt(spread / width + 1e-6);
      for (let i = 0; i < width; i++) y[row + i] = x[row + i] * scale * weight[i];
    }
    tick("norm", since);
    return y;
  }
  for (let t = 0; t < count; t++) {
    const row = t * width;
    let mean = 0, spread = 0;
    for (let i = 0; i < width; i++) mean += x[row + i];
    mean /= width;
    for (let i = 0; i < width; i++) spread += (x[row + i] - mean) ** 2;
    const scale = 1 / Math.sqrt(spread / width + 1e-5);
    for (let i = 0; i < width; i++) y[row + i] = (x[row + i] - mean) * scale * weight[i] + bias[i];
  }
  tick("norm", since);
  return y;
}

function erf(x) {
  if (Math.abs(x) > 6) return Math.sign(x);
  let term = x, sum = x;
  for (let n = 1; Math.abs(term) > 1e-17 * Math.abs(sum); n++) sum += term *= 2 * x * x / (2 * n + 1);
  return 2 / Math.sqrt(Math.PI) * Math.exp(-x * x) * sum;
}

const GELU = Float64Array.from({ length: 16 * 4096 + 1 }, (_, n) => 0.5 * (n / 4096 - 8) * (1 + erf((n / 4096 - 8) / Math.SQRT2)));
function gelu(x) {
  const since = now();
  for (let i = 0; i < x.length; i++) {
    if (x[i] >= 8) continue;
    const at = (Math.max(x[i], -8) + 8) * 4096, low = Math.floor(at);
    x[i] = GELU[low] + (at - low) * (GELU[low + 1] - GELU[low]);
  }
  tick("gelu", since);
  return x;
}

function convolve(x, count, { weight, bias, shape: [outputs, inputs, taps] }) {
  const since = now();
  let y;
  if (taps === 1) {
    y = multiplyInto(x, count, weight, bias, outputs, inputs, floats(count * outputs));
  } else {
    y = floats(count * outputs);
    const reach = taps >> 1;
    for (let t = 0; t < count; t++) {
      const first = Math.max(0, reach - t), end = Math.min(taps, count + reach - t);
      for (let o = 0; o < outputs; o++) {
        let sum = bias[o];
        for (let k = first; k < end; k++) {
          const row = (t + k - reach) * inputs;
          for (let i = 0; i < inputs; i++) sum += weight[(o * inputs + i) * taps + k] * x[row + i];
        }
        y[t * outputs + o] = sum;
      }
    }
  }
  tick("convolution", since);
  return y;
}

function depthwise(x, count, { weight, bias, shape: [channels, , taps] }, dilation = 1) {
  const since = now();
  const y = depthwiseInto(x, count, weight, bias, channels, taps, dilation, floats(count * channels));
  tick("convolution", since);
  return y;
}

function attention(x, count, block, heads, turn, ropeHalf = false, allowSimdAttn = false) {
  const channels = block.out.shape[0], width = channels / heads, half = width >> 1;
  const qkv = linear(x, count, block.qkv);
  const since = now(), mixed = floats(count * channels), scale = 1 / Math.sqrt(width);
  const queries = floats(count * width), keys = floats(count * width), values = floats(width * count);
  const useSimd = Boolean(allowSimdAttn && activeSimd && activeSimd.canAttn(count, width));
  for (let h = 0; h < heads; h++) {
    for (let t = 0; t < count; t++) {
      const q = t * 3 * channels + h * width, k = q + channels, v = k + channels, row = t * width;
      if (ropeHalf) {
        for (let j = 0; j < half; j++) {
          const cos = turn[row + 2 * j], sin = turn[row + 2 * j + 1];
          const qa = qkv[q + j], qb = qkv[q + j + half];
          queries[row + j] = qa * cos - qb * sin;
          queries[row + j + half] = qa * sin + qb * cos;
          const ka = qkv[k + j], kb = qkv[k + j + half];
          keys[row + j] = ka * cos - kb * sin;
          keys[row + j + half] = ka * sin + kb * cos;
        }
      } else {
        for (let i = 0; i < width; i += 2) {
          const cos = turn[row + i], sin = turn[row + i + 1];
          queries[row + i] = qkv[q + i] * cos - qkv[q + i + 1] * sin;
          queries[row + i + 1] = qkv[q + i] * sin + qkv[q + i + 1] * cos;
          keys[row + i] = qkv[k + i] * cos - qkv[k + i + 1] * sin;
          keys[row + i + 1] = qkv[k + i] * sin + qkv[k + i + 1] * cos;
        }
      }
      if (useSimd) {
        for (let i = 0; i < width; i++) values[row + i] = qkv[v + i];
      } else {
        for (let i = 0; i < width; i++) values[i * count + t] = qkv[v + i];
      }
    }
    if (useSimd) {
      if (!activeSimd.attnHeadInto(queries, keys, values, count, width, scale, mixed, channels, h * width)) {
        throw new SimdTrapError(new Error("SIMD attnHeadInto returned false after canAttn() check"));
      }
    } else {
      attentionHeadTiled(queries, keys, values, count, width, scale, mixed, channels, h * width);
    }
  }
  tick("attention", since);
  return linear(mixed, count, block.out);
}

function add(x, y) {
  for (let i = 0; i < x.length; i++) x[i] += y[i];
  return x;
}

function transformer(x, count, stack, heads, ropeHalf = false, allowSimdAttn = false) {
  let turn = null;
  if (stack.blocks.some((b) => b.kind !== "convnext")) {
    turn = ropeTable(count, stack.norm.weight.length / heads);
  }
  for (const block of stack.blocks) {
    const mark = lent.length;
    if (block.kind === "convnext") {
      const near = depthwise(x, count, block.depthwise, block.dilation);
      add(x, linear(gelu(linear(normalize(near, count, block.norm), count, block.expand)), count, block.project));
    } else {
      add(x, attention(normalize(x, count, block.norm1), count, block, heads, turn, ropeHalf, allowSimdAttn));
      const near = depthwise(normalize(x, count, block.norm2), count, block.depthwise);
      add(x, linear(gelu(linear(near, count, block.expand)), count, block.project));
    }
    giveBack(mark);
  }
  return normalize(x, count, stack.norm);
}

const TURNS = {};
function turns(size) {
  let t = TURNS[size];
  if (t) return t;
  const half = size >> 1;
  const cos = new Float64Array(size), sin = new Float64Array(size), rev = new Int32Array(size);
  for (let k = 0; k < size; k++) {
    const a = -2 * Math.PI * k / size;
    cos[k] = Math.cos(a);
    sin[k] = Math.sin(a);
  }
  for (let i = 1, j = 0; i < size; i++) {
    let bit = half;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    rev[i] = j;
  }
  let oddLog2 = 0;
  for (let m = size; m > 1; m >>= 1) oddLog2 ^= 1;
  return (TURNS[size] = { cos, sin, rev, oddLog2 });
}

function fft(re, im) {
  const size = re.length;
  if (size < 2 || (size & (size - 1)) !== 0) throw new Error(`FFT size must be a power of two >= 2, got ${size}`);
  const { cos: cosT, sin: sinT, rev, oddLog2 } = turns(size);
  for (let i = 1; i < size; i++) {
    const j = rev[i];
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  let span;
  if (oddLog2) {
    for (let a = 0; a < size; a += 2) {
      const b = a + 1;
      const r0 = re[a], i0 = im[a], r1 = re[b], i1 = im[b];
      re[a] = r0 + r1; im[a] = i0 + i1;
      re[b] = r0 - r1; im[b] = i0 - i1;
    }
    span = 8;
  } else {
    for (let a = 0; a < size; a += 4) {
      const r0 = re[a], i0 = im[a], r1 = re[a + 1], i1 = im[a + 1];
      const r2 = re[a + 2], i2 = im[a + 2], r3 = re[a + 3], i3 = im[a + 3];
      const t0r = r0 + r1, t0i = i0 + i1;
      const t1r = r0 - r1, t1i = i0 - i1;
      const t2r = r2 + r3, t2i = i2 + i3;
      const t3r = r2 - r3, t3i = i2 - i3;
      re[a] = t0r + t2r;     im[a] = t0i + t2i;
      re[a + 2] = t0r - t2r; im[a + 2] = t0i - t2i;
      re[a + 1] = t1r + t3i; im[a + 1] = t1i - t3r;
      re[a + 3] = t1r - t3i; im[a + 3] = t1i + t3r;
    }
    span = 16;
  }
  for (; span <= size; span <<= 2) {
    const q = span >> 2, q2 = q << 1, q3 = q + q2, step = size / span;
    for (let k = 0; k < q; k++) {
      const k1 = k * step, k2 = k1 << 1, k3 = k1 + k2;
      const c1 = cosT[k1], s1 = sinT[k1];
      const c2 = cosT[k2], s2 = sinT[k2];
      const c3 = cosT[k3], s3 = sinT[k3];
      for (let a = k; a < size; a += span) {
        const i1 = a + q, i2 = a + q2, i3 = a + q3;
        const r0 = re[a], i0 = im[a];
        const r1 = re[i1], im1 = im[i1];
        const r2 = re[i2], im2 = im[i2];
        const r3 = re[i3], im3 = im[i3];
        const z1r = r1 * c2 - im1 * s2, z1i = r1 * s2 + im1 * c2;
        const z2r = r2 * c1 - im2 * s1, z2i = r2 * s1 + im2 * c1;
        const z3r = r3 * c3 - im3 * s3, z3i = r3 * s3 + im3 * c3;
        const t0r = r0 + z1r, t0i = i0 + z1i;
        const t1r = r0 - z1r, t1i = i0 - z1i;
        const t2r = z2r + z3r, t2i = z2i + z3i;
        const t3r = z2r - z3r, t3i = z2i - z3i;
        re[a] = t0r + t2r;  im[a] = t0i + t2i;
        re[i2] = t0r - t2r; im[i2] = t0i - t2i;
        re[i1] = t1r + t3i; im[i1] = t1i - t3r;
        re[i3] = t1r - t3i; im[i3] = t1i + t3r;
      }
    }
  }
}

const FILTER_WINDOWS = new Map();
function filterWindowTable(length, pad) {
  const key = `${length}:${pad}`;
  let entry = FILTER_WINDOWS.get(key);
  if (entry) return entry;
  const size = length * pad, margin = (size - length) / 2;
  const window = new Float64Array(size), winSq = new Float64Array(size), winNorm = new Float64Array(size);
  for (let n = margin; n < margin + length; n++) {
    const w = 0.5 - 0.5 * Math.cos(2 * Math.PI * (n - margin) / length);
    window[n] = w;
    winSq[n] = w * w;
    winNorm[n] = w / size;
  }
  entry = { size, half: size / 2, margin, marginEnd: margin + length, window, winSq, winNorm };
  FILTER_WINDOWS.set(key, entry);
  return entry;
}

const FIR_WINDOWS = new Map();
function firWindowTable(subHop) {
  let w = FIR_WINDOWS.get(subHop);
  if (w) return w;
  const win = 2 * subHop;
  w = Float64Array.from({ length: win }, (_, n) => 0.5 - 0.5 * Math.cos(2 * Math.PI * n / win));
  FIR_WINDOWS.set(subHop, w);
  return w;
}

const FIR_TAPERS = new Map();
function firTaperTable(L) {
  let taper = FIR_TAPERS.get(L);
  if (taper) return taper;
  const edge = Math.min(16, Math.floor(L / 8));
  taper = Float64Array.from({ length: L }, (_, i) => {
    if (i < edge) return 0.5 * (1 - Math.cos(Math.PI * (i + 0.5) / edge));
    if (i >= L - edge) return 0.5 * (1 - Math.cos(Math.PI * (L - 1 - i + 0.5) / edge));
    return 1;
  });
  FIR_TAPERS.set(L, taper);
  return taper;
}

const SPECTRAL_TABLES = new Map();
function spectralTable(D) {
  let entry = SPECTRAL_TABLES.get(D);
  if (entry) return entry;
  const bins = D / 2 + 1, anti = (3 * D) / 4, qtr = D / 4, half = D / 2, L = 2 * anti + 1;
  const taperNorm = new Float64Array(L), wrapIdx = new Int32Array(L);
  for (let i = 0; i < L; i++) {
    const n = i - anti, an = Math.abs(n);
    const tp = an <= qtr ? 1 : 0.5 + 0.5 * Math.cos(Math.PI * (an - qtr) / half);
    taperNorm[i] = tp / D;
    wrapIdx[i] = ((n % D) + D) % D;
  }
  const hermW = new Float64Array(bins);
  for (let k = 0; k < bins; k++) hermW[k] = (k === 0 || k === bins - 1) ? 1 / D : 2 / D;
  entry = { bins, anti, L, taperNorm, wrapIdx, hermW };
  SPECTRAL_TABLES.set(D, entry);
  return entry;
}

const VOCOS_MASKS = new Map();
function vocosMaskTable(bandK) {
  let mask = VOCOS_MASKS.get(bandK);
  if (mask) return mask;
  mask = new Float64Array(bandK).fill(1);
  mask[0] = 0.25; mask[1] = 0.75; mask[bandK - 2] = 0.75; mask[bandK - 1] = 0.25;
  VOCOS_MASKS.set(bandK, mask);
  return mask;
}

const CEP_BASES = new Map();
function cepBasisTable(D, order) {
  const key = `${D}:${order}`;
  let entry = CEP_BASES.get(key);
  if (entry) return entry;
  const bins = D / 2 + 1;
  const cosB = new Float64Array(order * bins), sinMinB = new Float64Array(order * bins), sinFreeB = new Float64Array(order * bins);
  for (let qi = 0; qi < order; qi++) {
    const q = qi + 1, lq = 1 / (1 + q / 4), rq = 1 / (1 + q / 16);
    for (let k = 0; k < bins; k++) {
      const ang = (2 * Math.PI * q * k) / D;
      cosB[qi * bins + k] = lq * Math.cos(ang);
      sinMinB[qi * bins + k] = (k === 0 || k === bins - 1) ? 0 : -lq * Math.sin(ang);
      sinFreeB[qi * bins + k] = (k === 0 || k === bins - 1) ? 0 : rq * Math.sin(ang);
    }
  }
  entry = { cosB, sinMinB, sinFreeB };
  CEP_BASES.set(key, entry);
  return entry;
}

// Each window of `length` samples is zero-padded to `length * pad` points (config.filter_pad: linear instead of
// circular convolution inside the window, as torch.stft with n_fft > win_length). With `mix` = { aperiodic, pulse,
// noise }, the source and the aperiodic stream are mixed bin by bin (gains over the padded bins) before the response.
function filtered(source, length, hop, frames, cepstrum, pad = 1, mix = null) {
  const since = now();
  const { size, half, margin, marginEnd, window, winSq, winNorm } = filterWindowTable(length, pad);
  const re = new Float64Array(size), im = new Float64Array(size);
  const sum = new Float64Array(frames * hop + size), weight = new Float64Array(sum.length);
  if (!mix) {
    const zRe = new Float64Array(size), zIm = new Float64Array(size);
    let f = 0;
    for (; f + 1 < frames; f += 2) {
      // Frame f: pack windowed source (re) and cepstrum (im) into one forward FFT.
      re.fill(0); im.fill(0);
      const first1 = f * hop - half;
      for (let n = margin; n < marginEnd; n++) {
        const at = first1 + n;
        if (at >= 0 && at < source.length) re[n] = source[at] * window[n];
      }
      cepstrum(f, im);
      fft(re, im);
      zRe[0] = re[0] * Math.exp(Math.min(Math.max(im[0], -14), 6));
      zRe[half] = re[half] * Math.exp(Math.min(Math.max(im[half], -14), 6));
      for (let k = 1; k < half; k++) {
        const nk = size - k;
        const rk = re[k], ik = im[k], rnk = re[nk], ink = im[nk];
        const a = 0.5 * (rk + rnk), b = 0.5 * (ik - ink);
        const cRe = 0.5 * (ik + ink), cIm = 0.5 * (rnk - rk);
        const gain = Math.exp(Math.min(Math.max(cRe, -14), 6));
        const cos = gain * Math.cos(cIm), sin = gain * Math.sin(cIm);
        const pr = a * cos - b * sin, pi = -(a * sin + b * cos);
        zRe[k] = pr; zIm[k] = pi;
        zRe[nk] = pr; zIm[nk] = -pi;
      }

      // Frame f + 1: combine Y2 as Z = Y1 + i * Y2 for a single paired complex IFFT.
      re.fill(0); im.fill(0);
      const first2 = (f + 1) * hop - half;
      for (let n = margin; n < marginEnd; n++) {
        const at = first2 + n;
        if (at >= 0 && at < source.length) re[n] = source[at] * window[n];
      }
      cepstrum(f + 1, im);
      fft(re, im);
      zIm[0] = re[0] * Math.exp(Math.min(Math.max(im[0], -14), 6));
      zIm[half] = re[half] * Math.exp(Math.min(Math.max(im[half], -14), 6));
      for (let k = 1; k < half; k++) {
        const nk = size - k;
        const rk = re[k], ik = im[k], rnk = re[nk], ink = im[nk];
        const a = 0.5 * (rk + rnk), b = 0.5 * (ik - ink);
        const cRe = 0.5 * (ik + ink), cIm = 0.5 * (rnk - rk);
        const gain = Math.exp(Math.min(Math.max(cRe, -14), 6));
        const cos = gain * Math.cos(cIm), sin = gain * Math.sin(cIm);
        const pr = a * cos - b * sin, pi = -(a * sin + b * cos);
        zRe[k] -= pi; zIm[k] += pr;
        zRe[nk] += pi; zIm[nk] += pr;
      }

      fft(zRe, zIm);
      const o1 = f * hop, o2 = o1 + hop;
      for (let n = margin; n < marginEnd; n++) {
        sum[o1 + n] += zRe[n] * winNorm[n];
        weight[o1 + n] += winSq[n];
      }
      for (let n = margin; n < marginEnd; n++) {
        sum[o2 + n] += zIm[n] * winNorm[n];
        weight[o2 + n] += winSq[n];
      }
    }
    if (f < frames) {
      re.fill(0); im.fill(0);
      const first = f * hop - half;
      for (let n = margin; n < marginEnd; n++) {
        const at = first + n;
        if (at >= 0 && at < source.length) re[n] = source[at] * window[n];
      }
      cepstrum(f, im);
      fft(re, im);
      re[0] = re[0] * Math.exp(Math.min(Math.max(im[0], -14), 6)); im[0] = 0;
      re[half] = re[half] * Math.exp(Math.min(Math.max(im[half], -14), 6)); im[half] = 0;
      for (let k = 1; k < half; k++) {
        const nk = size - k;
        const rk = re[k], ik = im[k], rnk = re[nk], ink = im[nk];
        const a = 0.5 * (rk + rnk), b = 0.5 * (ik - ink);
        const cRe = 0.5 * (ik + ink), cIm = 0.5 * (rnk - rk);
        const gain = Math.exp(Math.min(Math.max(cRe, -14), 6));
        const cos = gain * Math.cos(cIm), sin = gain * Math.sin(cIm);
        const pr = a * cos - b * sin, pi = -(a * sin + b * cos);
        re[k] = pr; im[k] = pi;
        re[nk] = pr; im[nk] = -pi;
      }
      fft(re, im);
      const o = f * hop;
      for (let n = margin; n < marginEnd; n++) {
        sum[o + n] += re[n] * winNorm[n];
        weight[o + n] += winSq[n];
      }
    }
  } else {
    const cr = new Float64Array(size), ci = new Float64Array(size);
    const ar = new Float64Array(size), ai = new Float64Array(size);
    for (let f = 0; f < frames; f++) {
      const first = f * hop - half;
      re.fill(0); im.fill(0); ar.fill(0); ai.fill(0);
      for (let n = margin; n < marginEnd; n++) {
        const at = first + n;
        if (at >= 0 && at < source.length) re[n] = source[at] * window[n];
        if (at >= 0 && at < mix.aperiodic.length) ar[n] = mix.aperiodic[at] * window[n];
      }
      fft(re, im);
      fft(ar, ai);
      for (let k = 0; k <= half; k++) {
        re[k] = re[k] * mix.pulse[k] + ar[k] * mix.noise[k];
        im[k] = im[k] * mix.pulse[k] + ai[k] * mix.noise[k];
      }
      cr.fill(0); ci.fill(0);
      cepstrum(f, cr);
      fft(cr, ci);
      for (let k = 0; k <= half; k++) {
        const gain = Math.exp(Math.min(Math.max(cr[k], -14), 6));
        const cos = gain * Math.cos(ci[k]), sin = gain * Math.sin(ci[k]), a = re[k], b = im[k];
        re[k] = a * cos - b * sin;
        im[k] = -(a * sin + b * cos);
        if (k > 0 && k < half) { re[size - k] = re[k]; im[size - k] = -im[k]; }
      }
      fft(re, im);
      const o = f * hop;
      for (let n = margin; n < marginEnd; n++) {
        sum[o + n] += re[n] * winNorm[n];
        weight[o + n] += winSq[n];
      }
    }
  }
  const out = new Float32Array(source.length);
  for (let n = 0; n < out.length; n++) out[n] = sum[n + half] / weight[n + half];
  tick("filters", since);
  return out;
}

function pulseTrain(f0, hop, sampleRate, limit) {
  const since = now(), frames = f0.length, out = new Float32Array(frames * hop);
  const knots = Float64Array.from({ length: frames + 1 }, (_, i) => Math.log(Math.max(f0[Math.min(i, frames - 1)], 1)));
  let turns = 0;
  for (let n = 0; n < out.length; n++) {
    const low = Math.floor(n / hop), weight = n / hop - low;
    const frequency = Math.exp(knots[low] * (1 - weight) + knots[low + 1] * weight);
    turns += frequency / sampleRate;
    const theta = (2 * Math.PI * turns) % (2 * Math.PI);
    const harmonics = Math.max(limit * sampleRate / frequency, 1), whole = Math.floor(harmonics);
    const below = 2 * Math.sin(theta / 2);
    const core = Math.abs(below) < 1e-7 ? whole : Math.sin((whole + 0.5) * theta) / below - 0.5;
    out[n] = (core + (harmonics - whole) * Math.cos((whole + 1) * theta)) * Math.sqrt(2 / harmonics);
  }
  tick("pulses", since);
  return out;
}

export function gaussianNoise(count, seed = 0) {
  let state = (seed + 0x9E3779B9) >>> 0;
  const uniform = () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let z = Math.imul(state ^ (state >>> 15), state | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(1 - uniform())), angle = 2 * Math.PI * uniform();
    out[i] = radius * Math.cos(angle);
    if (i + 1 < count) out[i + 1] = radius * Math.sin(angle);
  }
  return out;
}

function roundEven(x) {
  const down = Math.floor(x), rest = x - down;
  return rest > 0.5 || (rest === 0.5 && down % 2) ? down + 1 : down;
}

const clamp = (x, low, high) => Math.min(Math.max(x, low), high);
const lifter = (n) => (n === 0 ? 2 : 1 / (1 + n / 4));

const VOWELS = ["ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː", "eɪ", "aɪ", "ɔɪ", "oʊ",
                "aʊ", "iə", "oː", "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩",
                "y", "u", "e", "ø", "o", "œ", "a", "ɛ̃", "œ̃", "ɔ̃", "ɑ̃"];
const PAUSES = ["<pad>", "<bos>", "<eos>", "<sp>", ",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"];

function parseBlockSpec(spec) {
  if (!spec || spec === "attn") return { kind: "attn", dilation: 1 };
  if (spec === "convnext") return { kind: "convnext", dilation: 1 };
  if (typeof spec === "string" && spec.startsWith("convnext:")) {
    const dilation = Number(spec.slice("convnext:".length));
    if (Number.isInteger(dilation) && dilation >= 1) return { kind: "convnext", dilation };
  }
  throw new Error(`invalid block spec: ${spec}`);
}

export class TinyVoca {
  constructor(file) {
    const settings = JSON.parse(new TextDecoder().decode(file.files["config.json"]));
    const c = this.config = settings.model;
    if (c.norm_type && c.norm_type !== "layernorm" && c.norm_type !== "rmsnorm") {
      throw new Error(`unsupported norm_type: ${c.norm_type}`);
    }
    if (c.rope_layout && c.rope_layout !== "interleaved" && c.rope_layout !== "half") {
      throw new Error(`unsupported rope_layout: ${c.rope_layout}`);
    }
    if (c.harmonic_mode && c.harmonic_mode !== "cepstral" && c.harmonic_mode !== "cepstral_phase"
        && c.harmonic_mode !== "pulse_vocos" && c.harmonic_mode !== "cepstral_phase_subband") {
      throw new Error(`unsupported harmonic_mode: ${c.harmonic_mode}`);
    }
    if (c.harmonic_fir_taps > 0 && c.harmonic_mode && c.harmonic_mode !== "cepstral") {
      throw new Error("harmonic_fir_taps cannot be combined with spectral-FIR harmonic modes");
    }
    this.voices = c.speakers;
    this.voiceSpeeds = Array.isArray(c.voice_speeds) && c.voice_speeds.length === this.voices.length
      ? c.voice_speeds.map((s) => Number(s))
      : this.voices.map(() => 1.0);
    this.symbols = Object.entries(settings.vocab).sort((a, b) => a[1] - b[1]).map(([symbol]) => symbol);
    this.isVowel = this.symbols.map((symbol) => VOWELS.includes(symbol));
    this.isPause = this.symbols.map((symbol) => PAUSES.includes(symbol));
    this.spId = this.symbols.indexOf("<sp>");

    const rms = (c.norm_type || "layernorm") === "rmsnorm";
    const tensor = (name) => {
      const found = file.tensors["model/" + name];
      if (!found) throw new Error(`missing tensor: model/${name}`);
      return found;
    };
    const layer = (name) => {
      const w = tensor(name + ".weight"), b = tensor(name + ".bias");
      return { weight: w.data, bias: b.data, shape: w.shape };
    };
    const normLayer = (name) => {
      const w = tensor(name + ".weight");
      if (rms) return { weight: w.data, bias: null, shape: w.shape, rms: true };
      const b = tensor(name + ".bias");
      return { weight: w.data, bias: b.data, shape: w.shape, rms: false };
    };
    const stack = (name, layers, specs) => {
      const list = specs && specs.length ? specs : Array(layers).fill("attn");
      return {
        norm: normLayer(name + ".norm"),
        blocks: list.map((spec, i) => {
          const at = `${name}.blocks.${i}.`, { kind, dilation } = parseBlockSpec(spec);
          if (kind === "convnext") {
            return { kind, dilation, depthwise: layer(at + "depthwise"), norm: normLayer(at + "norm"),
                     expand: layer(at + "expand"), project: layer(at + "project") };
          }
          return { kind: "attn", dilation: 1, norm1: normLayer(at + "norm1"), qkv: layer(at + "attention.qkv"),
                   out: layer(at + "attention.out"), norm2: normLayer(at + "norm2"),
                   depthwise: layer(at + "depthwise"), expand: layer(at + "expand"), project: layer(at + "project") };
        }),
      };
    };
    this.tokens = tensor("tokens.weight").data;
    this.stress = tensor("stress.weight").data;
    this.voiceRows = tensor("voices.weight").data;
    this.frameVoices = tensor("frame_voices.weight").data;
    this.encoder = stack("encoder", c.encoder_layers, c.encoder_blocks);
    this.duration = c.duration_separable
      ? { separable: true, dw1: layer("duration.dw1"), conv1: layer("duration.conv1"), norm1: normLayer("duration.norm1"),
          dw2: layer("duration.dw2"), conv2: layer("duration.conv2"), norm2: normLayer("duration.norm2"), out: layer("duration.out") }
      : { separable: false, conv1: layer("duration.conv1"), norm1: normLayer("duration.norm1"),
          conv2: layer("duration.conv2"), norm2: normLayer("duration.norm2"), out: layer("duration.out") };
    const fc = c.frame_channels || c.channels;
    this.bridge = fc !== c.channels ? layer("bridge") : null;
    this.framePosition = layer("frame_position");
    this.prosodyStack = stack("prosody_stack", c.prosody_layers, c.prosody_blocks);
    this.prosodyHead = layer("prosody_head");
    this.prosodyProjection = layer("prosody_projection");
    this.acousticStack = stack("acoustic_stack", c.acoustic_layers, c.acoustic_blocks);
    this.harmonic = layer("vocoder.harmonic");
    this.noise = layer("vocoder.noise");

    // B1: accelerate downstream frame-level GEMMs in fixed-arena WASM SIMD128 (if initSimd() succeeded).
    // Encoder, duration predictor, bridge, and prosody_head run in JS f64 (keeping duration decisions
    // 100% anchored to JS f64; prosody_head consumes SIMD prosody_stack activations).
    const simdLayers = [this.framePosition, this.prosodyProjection, this.harmonic, this.noise];
    let hasDownstreamAttn = false;
    for (const st of [this.prosodyStack, this.acousticStack]) {
      for (const blk of st.blocks) {
        if (blk.kind === "attn") {
          simdLayers.push(blk.qkv, blk.out);
          hasDownstreamAttn = true;
        }
        simdLayers.push(blk.expand, blk.project);
      }
    }
    const fHeads = c.frame_heads || c.heads;
    this._simd = createSimdBackend(simdLayers, {
      maxAttnCount: 1536,
      maxAttnWidth: hasDownstreamAttn ? fc / fHeads : 0,
      vocoderConfig: c,
    });
  }

  get simdActive() {
    return Boolean(this._simd && isSimdReady());
  }

  synthesize(ids, stress, { voice = 0, speed = 1, pitchShift = 0, pitchRange = 1, spPauseThreshold = 0.5, seed = 0, noise = null } = {}) {
    // Reject booleans and null explicitly BEFORE numeric coercion (Number(false) === 0, Number(true) === 1, Number(null) === 0).
    const toNumericParam = (val, name) => {
      if (typeof val === "boolean" || val === null || typeof val === "symbol" || (typeof val === "string" && val.trim() === "")) {
        throw new TypeError(`${name} must be a finite number, got ${val === null ? "null" : typeof val}`);
      }
      return Number(val);
    };
    let voiceIdx;
    if (typeof voice === "string") {
      voiceIdx = this.voices.indexOf(voice);
    } else if (typeof voice === "boolean" || voice === null || typeof voice === "symbol") {
      throw new TypeError(`voice must be a voice name or integer index, got ${voice === null ? "null" : typeof voice}`);
    } else {
      voiceIdx = Number(voice);
    }
    // Capture & coerce caller options ONCE before invoking WASM so caller getter errors propagate untouched
    // and trap replay reuses identical numeric parameters + seed + noise.
    const captured = {
      voice: voiceIdx,
      speed: toNumericParam(speed, "speed"),
      pitchShift: toNumericParam(pitchShift, "pitchShift"),
      pitchRange: toNumericParam(pitchRange, "pitchRange"),
      spPauseThreshold: toNumericParam(spPauseThreshold, "spPauseThreshold"),
      seed: toNumericParam(seed, "seed"),
      noise,
    };
    const backend = this.simdActive ? this._simd : null;
    if (backend) {
      try {
        const res = this._synthesizeImpl(ids, stress, captured, backend);
        // Guard against a miscompiling WASM engine producing non-finite samples.
        for (let i = 0; i < res.audio.length; i++) {
          if (!Number.isFinite(res.audio[i])) throw new SimdTrapError(new RangeError("non-finite SIMD output"));
        }
        return res;
      } catch (err) {
        if (err instanceof SimdTrapError) {
          const replay = this._synthesizeImpl(ids, stress, captured, null);
          // Only disable SIMD globally if pure JS produces finite output (i.e. fault was SIMD, not NaN caller input).
          const callerNanFault = err.cause instanceof RangeError && !replay.audio.every(Number.isFinite);
          if (!callerNanFault) {
            this._simd = null;
            disableSimd();
          }
          return replay;
        }
        throw err;
      }
    }
    return this._synthesizeImpl(ids, stress, captured, null);
  }

  _synthesizeImpl(ids, stress, { voice, speed, pitchShift, pitchRange, spPauseThreshold, seed, noise }, simdBackend) {
    const c = this.config, width = c.channels, fc = c.frame_channels || width, fHeads = c.frame_heads || c.heads;
    const ropeHalf = c.rope_layout === "half", count = ids.length;
    if (count < 1 || count > c.max_tokens || stress.length !== count || !Number.isInteger(voice) || !(voice >= 0 && voice < this.voices.length)) {
      throw new Error("expected 1 to max_tokens phoneme ids, as many stress values, and a known voice");
    }
    if (!Number.isFinite(speed) || speed < 0.25 || speed > 4) {
      throw new RangeError(`speed must be finite and in [0.25, 4], got ${speed}`);
    }
    if (!Number.isFinite(pitchShift) || !Number.isFinite(pitchRange) || pitchRange < 0 || pitchRange > 3) {
      throw new RangeError(`pitchShift must be finite and pitchRange in [0, 3], got pitchShift=${pitchShift}, pitchRange=${pitchRange}`);
    }
    if (!Number.isFinite(spPauseThreshold) || spPauseThreshold < 0 || spPauseThreshold > 1) {
      throw new RangeError(`spPauseThreshold must be finite and in [0, 1], got ${spPauseThreshold}`);
    }
    for (let n = 0; n < count; n++) {
      if (!Number.isInteger(ids[n]) || ids[n] < 0 || ids[n] >= c.vocab_size) {
        throw new Error(`phoneme id out of range at ${n}: ${ids[n]} (vocab_size=${c.vocab_size})`);
      }
      if (!Number.isInteger(stress[n]) || stress[n] < 0 || stress[n] > 2) {
        throw new Error(`stress value out of range at ${n}: ${stress[n]}`);
      }
    }

    lent = [];
    spare = new Map();
    activeSimd = simdBackend;
    try {
      let x = new Float32Array(count * width);
      for (let n = 0; n < count; n++) {
        for (let i = 0; i < width; i++) {
          x[n * width + i] = this.tokens[ids[n] * width + i] + this.stress[stress[n] * width + i] + this.voiceRows[voice * width + i];
        }
      }
      const hidden = transformer(x, count, this.encoder, c.heads, ropeHalf);

      const d = this.duration;
      if (d.separable) {
        x = normalize(gelu(convolve(depthwise(hidden, count, d.dw1), count, d.conv1)), count, d.norm1);
        x = linear(normalize(gelu(convolve(depthwise(x, count, d.dw2), count, d.conv2)), count, d.norm2), count, d.out);
      } else {
        x = normalize(gelu(convolve(hidden, count, d.conv1)), count, d.norm1);
        x = linear(normalize(gelu(convolve(x, count, d.conv2)), count, d.norm2), count, d.out);
      }
      const spLogit = spPauseThreshold === 0.5 ? 0
        : spPauseThreshold >= 1 ? 1e9 : spPauseThreshold <= 0 ? -1e9
        : Math.fround(Math.log(spPauseThreshold / (1 - spPauseThreshold)));
      const durations = new Int32Array(count);
      let frames = 0;
      const effSpeed = clamp(speed * (this.voiceSpeeds[voice] || 1.0), 0.25, 4.0);
      for (let n = 0; n < count; n++) {
        const length = Math.fround(Math.expm1(clamp(x[2 * n], 0, Math.fround(Math.log1p(400)))));
        const threshold = ids[n] === this.spId ? spLogit : 0;
        const present = !this.isPause[ids[n]] || x[2 * n + 1] > threshold;
        frames += durations[n] = present ? Math.max(roundEven(Math.fround(length / Math.fround(effSpeed))), 1) : 0;
      }
      if (!(frames >= 1 && frames <= c.max_frames)) throw new Error("the utterance is too long or empty: split the text");

      const source = this.bridge ? linear(hidden, count, this.bridge) : hidden;
      const owner = new Int32Array(frames), place = new Float32Array(frames * 3);
      for (let n = 0, t = 0; n < count; n++) {
        for (let k = 0; k < durations[n]; k++, t++) {
          owner[t] = n;
          place.set([(k + 0.5) / durations[n], 1 - (k + 0.5) / durations[n], Math.log1p(durations[n]) / 4], 3 * t);
        }
      }
      x = linear(place, frames, this.framePosition);
      for (let t = 0; t < frames; t++) {
        for (let i = 0; i < fc; i++) x[t * fc + i] += source[owner[t] * fc + i] + this.frameVoices[voice * fc + i];
      }

      const melody = transformer(x, frames, this.prosodyStack, fHeads, ropeHalf, true);
      const prosody = linear(melody, frames, this.prosodyHead);
      let voicedSum = 0, voicedCount = 0;
      for (let t = 0; t < frames; t++) {
        if (this.isVowel[ids[owner[t]]]) prosody[3 * t + 1] = Math.max(prosody[3 * t + 1], 2);
        if (prosody[3 * t + 1] > 0) { voicedSum += prosody[3 * t]; voicedCount++; }
      }
      const mean = voicedSum / Math.max(voicedCount, 1), f0 = new Float32Array(frames), told = new Float32Array(frames * 3);
      for (let t = 0; t < frames; t++) {
        const pitch = pitchRange === 1 ? prosody[3 * t] : mean + (prosody[3 * t] - mean) * pitchRange;
        told.set([clamp(pitch, -2, 1.5), prosody[3 * t + 1] > 0 ? 1 : 0, clamp(prosody[3 * t + 2], -4.5, 3)], 3 * t);
        f0[t] = clamp(c.pitch_reference_hz * Math.exp(pitch + pitchShift), c.f0_min, c.f0_max);
      }

      const acoustic = transformer(add(linear(told, frames, this.prosodyProjection), melody), frames, this.acousticStack, fHeads, ropeHalf, true);

      const h = linear(acoustic, frames, this.harmonic), g = linear(acoustic, frames, this.noise);
      const samples = frames * c.hop;
      if (noise && noise.length < samples) {
        throw new RangeError(`noise length too short: got ${noise.length}, expected >= ${samples}`);
      }
      const audio = vocode(c, h, g, f0, frames, noise || gaussianNoise(samples, seed), voice);
      return { audio, durations, f0 };
    } finally {
      activeSimd = null;
      lent = [];
      spare = new Map();
    }
  }
}

function filteredFir(source, subHop, nFft, subFrames, anti, fillFir, mix = null, pairFillFir = null) {
  const since = now(), win = 2 * subHop, half = nFft / 2, invN = 1 / nFft;
  const window = firWindowTable(subHop);
  const re = new Float64Array(nFft), im = new Float64Array(nFft);
  const sum = new Float64Array((subFrames - 1) * subHop + nFft);
  if (!mix) {
    const zRe = new Float64Array(nFft), zIm = new Float64Array(nFft);
    const fir2 = pairFillFir ? new Float64Array(nFft) : null;
    let f = 0;
    for (; f + 1 < subFrames; f += 2) {
      // Frame f: pack windowed source (re) and FIR impulse (im) into one forward FFT.
      re.fill(0); im.fill(0);
      const first1 = f * subHop - subHop;
      for (let n = 0; n < win; n++) {
        const at = first1 + n;
        if (at >= 0 && at < source.length) re[n] = source[at] * window[n];
      }
      if (pairFillFir) {
        fir2.fill(0);
        pairFillFir(f, im, fir2);
      } else {
        fillFir(f, im);
      }
      fft(re, im);
      zRe[0] = re[0] * im[0];
      zRe[half] = re[half] * im[half];
      for (let k = 1; k < half; k++) {
        const nk = nFft - k;
        const rk = re[k], ik = im[k], rnk = re[nk], ink = im[nk];
        const a = 0.5 * (rk + rnk), b = 0.5 * (ik - ink);
        const c = 0.5 * (ik + ink), d = 0.5 * (rnk - rk);
        const pr = a * c - b * d, pi = -(a * d + b * c);
        zRe[k] = pr; zIm[k] = pi;
        zRe[nk] = pr; zIm[nk] = -pi;
      }

      // Frame f + 1: pack windowed source (re) and FIR2 (im2), then combine Z = Y1 + i * Y2.
      re.fill(0);
      const first2 = (f + 1) * subHop - subHop;
      for (let n = 0; n < win; n++) {
        const at = first2 + n;
        if (at >= 0 && at < source.length) re[n] = source[at] * window[n];
      }
      const im2 = pairFillFir ? fir2 : im;
      if (!pairFillFir) {
        im.fill(0);
        fillFir(f + 1, im);
      }
      fft(re, im2);
      zIm[0] = re[0] * im2[0];
      zIm[half] = re[half] * im2[half];
      for (let k = 1; k < half; k++) {
        const nk = nFft - k;
        const rk = re[k], ik = im2[k], rnk = re[nk], ink = im2[nk];
        const a = 0.5 * (rk + rnk), b = 0.5 * (ik - ink);
        const c = 0.5 * (ik + ink), d = 0.5 * (rnk - rk);
        const pr = a * c - b * d, pi = -(a * d + b * c);
        zRe[k] -= pi; zIm[k] += pr;
        zRe[nk] += pi; zIm[nk] += pr;
      }

      fft(zRe, zIm);
      const o1 = f * subHop, o2 = o1 + subHop;
      for (let n = 0; n < nFft; n++) sum[o1 + n] += zRe[n] * invN;
      for (let n = 0; n < nFft; n++) sum[o2 + n] += zIm[n] * invN;
    }
    if (f < subFrames) {
      re.fill(0); im.fill(0);
      const first = f * subHop - subHop;
      for (let n = 0; n < win; n++) {
        const at = first + n;
        if (at >= 0 && at < source.length) re[n] = source[at] * window[n];
      }
      fillFir(f, im);
      fft(re, im);
      re[0] = re[0] * im[0]; im[0] = 0;
      re[half] = re[half] * im[half]; im[half] = 0;
      for (let k = 1; k < half; k++) {
        const nk = nFft - k;
        const rk = re[k], ik = im[k], rnk = re[nk], ink = im[nk];
        const a = 0.5 * (rk + rnk), b = 0.5 * (ik - ink);
        const c = 0.5 * (ik + ink), d = 0.5 * (rnk - rk);
        const pr = a * c - b * d, pi = -(a * d + b * c);
        re[k] = pr; im[k] = pi;
        re[nk] = pr; im[nk] = -pi;
      }
      fft(re, im);
      const o = f * subHop;
      for (let n = 0; n < nFft; n++) sum[o + n] += re[n] * invN;
    }
  } else {
    const hr = new Float64Array(nFft), hi = new Float64Array(nFft);
    const ar = new Float64Array(nFft), ai = new Float64Array(nFft);
    for (let f = 0; f < subFrames; f++) {
      const first = f * subHop - subHop;
      re.fill(0); im.fill(0);
      for (let n = 0; n < win; n++) {
        const at = first + n;
        if (at >= 0 && at < source.length) re[n] = source[at] * window[n];
      }
      fft(re, im);
      ar.fill(0); ai.fill(0);
      for (let n = 0; n < win; n++) {
        const at = first + n;
        if (at >= 0 && at < mix.aperiodic.length) ar[n] = mix.aperiodic[at] * window[n];
      }
      fft(ar, ai);
      for (let k = 0; k <= half; k++) {
        re[k] = re[k] * mix.pulse[k] + ar[k] * mix.noise[k];
        im[k] = im[k] * mix.pulse[k] + ai[k] * mix.noise[k];
      }
      hr.fill(0); hi.fill(0);
      fillFir(f, hr);
      fft(hr, hi);
      for (let k = 0; k <= half; k++) {
        const a = re[k], b = im[k], c = hr[k], d = hi[k];
        re[k] = a * c - b * d;
        im[k] = -(a * d + b * c);
        if (k > 0 && k < half) { re[nFft - k] = re[k]; im[nFft - k] = -im[k]; }
      }
      fft(re, im);
      const o = f * subHop;
      for (let n = 0; n < nFft; n++) sum[o + n] += re[n] * invN;
    }
  }
  const out = new Float32Array(source.length), crop = subHop + anti;
  for (let n = 0; n < out.length; n++) out[n] = sum[n + crop];
  tick("filters", since);
  return out;
}

// Source-filter synthesis from the two head outputs: h [frames, cep_causal + cep_anti + hop / synth_hop] (or
// [frames, harmonic_fir_taps] when harmonic_fir_taps > 0) and g [frames, noise_cep + hop / noise_hop],
// f0 [frames] in Hz, noise [frames * hop]. Honours config.filter_pad and the fixed per-speaker config.aperiodicity table.
export function vocode(c, h, g, f0, frames, noise, voice = 0) {
  if (c.aperiodicity_bands && c.aperiodicity_bands.length) throw new Error("learned aperiodicity bands are not supported");
  if ((c.harmonic_mask_order ?? -1) >= 0) throw new Error("the glottal-phase harmonic mask is not supported");
  const samples = frames * c.hop, pad = c.filter_pad || 1;
  const hSteps = c.hop / c.synth_hop, hSize = c.synth_fft * pad;
  let mix = null;
  if (c.aperiodicity && c.aperiodicity.length) {
    const [cutoff, share] = c.aperiodicity[voice], bins = hSize / 2 + 1;
    const pulse = new Float64Array(bins), aperiodic = new Float64Array(bins);
    for (let k = 0; k < bins; k++) {
      const frequency = Math.fround(k * (c.sample_rate / 2) / (bins - 1));
      const part = Math.fround(share * clamp((frequency - (cutoff - 500)) / 500, 0, 1));
      pulse[k] = Math.fround(Math.sqrt(Math.fround(1 - part)));
      aperiodic[k] = Math.fround(Math.sqrt(part));
    }
    const reversed = new Float32Array(samples);
    for (let n = 0; n < samples; n++) reversed[n] = noise[samples - 1 - n];
    mix = { aperiodic: reversed, pulse, noise: aperiodic };
  }
  const pulses = pulseTrain(f0, c.hop, c.sample_rate, c.harmonic_limit);
  const hasSpectralMode = c.harmonic_mode === "cepstral_phase" || c.harmonic_mode === "pulse_vocos" || c.harmonic_mode === "cepstral_phase_subband";
  if (c.harmonic_fir_taps > 0 && hasSpectralMode) {
    throw new Error("harmonic_fir_taps cannot be combined with spectral-FIR harmonic modes");
  }
  if (activeSimd && activeSimd.canVocode(c)) {
    const since = now();
    const out = activeSimd.vocodeFilters(c, h, g, pulses, noise.subarray(0, samples), frames);
    tick("filters", since);
    return out;
  }
  let voicedPart;
  if (c.harmonic_fir_taps > 0) {
    if (mix) throw new Error("aperiodicity cannot be combined with harmonic_fir_taps");
    const L = c.harmonic_fir_taps, anti = c.harmonic_fir_anti ?? 96;
    const taper = firTaperTable(L);
    voicedPart = filteredFir(pulses, c.synth_hop, hSize, hSteps * frames + 1, anti, (f, fir) => {
      const sub = Math.min(f, hSteps * frames - 1), here = Math.floor(sub / hSteps), next = Math.min(Math.floor((sub + 1) / hSteps), frames - 1);
      for (let i = 0; i < L; i++) fir[i] = 0.5 * (h[here * L + i] + h[next * L + i]) * taper[i];
    });
  } else if (hasSpectralMode) {
    if (mix) throw new Error("aperiodicity cannot be combined with spectral-FIR harmonic modes");
    const D = c.synth_fft, convFft = c.harmonic_conv_fft || 2 * D;
    if (D < 64 || (D & (D - 1)) !== 0 || D % 4 !== 0) throw new Error(`invalid synth_fft for spectral-FIR: ${D}`);
    const { bins, anti, L, taperNorm, wrapIdx, hermW } = spectralTable(D);
    if (convFft < 2 * D || (convFft & (convFft - 1)) !== 0 || 2 * c.synth_hop + L - 1 > convFft) {
      throw new Error(`invalid harmonic_conv_fft for spectral-FIR: ${convFft}`);
    }
    const mBuf = new Float64Array(bins), phiBuf = new Float64Array(bins), rawMag = new Float64Array(bins);
    const qRe = new Float64Array(D), qIm = new Float64Array(D);

    let modeSetup;
    if (c.harmonic_mode === "cepstral_phase" || c.harmonic_mode === "cepstral_phase_subband") {
      if (c.cep_causal < 2) throw new Error(`cepstral_phase requires cep_causal >= 2: ${c.cep_causal}`);
      const order = c.cep_causal - 1, bEnd = 2 * order + 1 + hSteps;
      const hasSub = c.harmonic_mode === "cepstral_phase_subband";
      let lo = 0, hi = -1, bandK = 0, mask = null, uEnd = bEnd, hw = bEnd;
      if (hasSub) {
        const band = c.vocos_band || [8, 42];
        if (!Array.isArray(band) || band.length !== 2) throw new Error(`invalid vocos_band: ${band}`);
        [lo, hi] = band;
        if (!Number.isInteger(lo) || !Number.isInteger(hi) || lo < 1 || hi > bins - 2 || hi - lo + 1 < 5) {
          throw new Error(`vocos_band out of range: [${lo}, ${hi}]`);
        }
        bandK = hi - lo + 1;
        mask = vocosMaskTable(bandK);
        uEnd = bEnd + hSteps * bandK;
        hw = uEnd + hSteps * bandK;
      }
      if (h.length !== frames * hw) throw new Error(`${c.harmonic_mode} head width mismatch: got ${h.length}, expected ${frames * hw}`);
      const { cosB, sinMinB, sinFreeB } = cepBasisTable(D, order);
      const phiFree = new Float64Array(bins);
      modeSetup = (sub, here, next, alpha) => {
        const offH = here * hw, offN = next * hw, j = sub % hSteps;
        mBuf.fill(0); phiBuf.fill(0); phiFree.fill(0);
        for (let qi = 0; qi < order; qi++) {
          const cv = (1 - alpha) * h[offH + qi] + alpha * h[offN + qi];
          const dv = (1 - alpha) * h[offH + order + qi] + alpha * h[offN + order + qi];
          const row = qi * bins;
          for (let k = 0; k < bins; k++) {
            mBuf[k] += cv * cosB[row + k];
            phiBuf[k] += cv * sinMinB[row + k];
            phiFree[k] += dv * sinFreeB[row + k];
          }
        }
        if (hasSub) {
          const uOff = offH + bEnd + j * bandK, vOff = offH + uEnd + j * bandK;
          for (let bi = 0; bi < bandK; bi++) mBuf[lo + bi] += Math.LN2 * mask[bi] * Math.tanh(h[uOff + bi]);
          for (let k = 1; k < bins - 1; k++) {
            let arg = phiFree[k] / Math.PI;
            if (k >= lo && k <= hi) arg += 0.5 * mask[k - lo] * Math.tanh(h[vOff + (k - lo)]);
            phiBuf[k] += Math.PI * Math.tanh(arg);
          }
        } else {
          for (let k = 1; k < bins - 1; k++) phiBuf[k] += Math.PI * Math.tanh(phiFree[k] / Math.PI);
        }
        phiBuf[0] = 0; phiBuf[bins - 1] = 0;
        const aVal = (1 - alpha) * h[offH + 2 * order] + alpha * h[offN + 2 * order];
        const bVal = h[offH + 2 * order + 1 + j];
        return clamp(-3 + 2 * aVal + bVal, -16, 2);
      };
    } else {
      const band = c.vocos_band || [8, 42];
      if (!Array.isArray(band) || band.length !== 2) throw new Error(`invalid vocos_band: ${band}`);
      const [lo, hi] = band;
      if (!Number.isInteger(lo) || !Number.isInteger(hi) || lo < 1 || hi > bins - 2 || hi - lo + 1 < 5) {
        throw new Error(`vocos_band out of range: [${lo}, ${hi}]`);
      }
      const bandK = hi - lo + 1;
      const pEnd = bins + (bins - 2), bEnd = pEnd + 1 + hSteps, uEnd = bEnd + hSteps * bandK, hw = uEnd + hSteps * bandK;
      if (h.length !== frames * hw) throw new Error(`pulse_vocos head width mismatch: got ${h.length}, expected ${frames * hw}`);
      const mask = vocosMaskTable(bandK);
      modeSetup = (sub, here, next, alpha) => {
        const offH = here * hw, offN = next * hw, j = sub % hSteps;
        for (let k = 0; k < bins; k++) mBuf[k] = (1 - alpha) * h[offH + k] + alpha * h[offN + k];
        const uOff = offH + bEnd + j * bandK, vOff = offH + uEnd + j * bandK;
        for (let bi = 0; bi < bandK; bi++) mBuf[lo + bi] += Math.LN2 * mask[bi] * Math.tanh(h[uOff + bi]);
        phiBuf[0] = 0; phiBuf[bins - 1] = 0;
        for (let k = 1; k < bins - 1; k++) {
          let pv = (1 - alpha) * h[offH + bins + k - 1] + alpha * h[offN + bins + k - 1];
          if (k >= lo && k <= hi) pv += 0.5 * mask[k - lo] * Math.tanh(h[vOff + (k - lo)]);
          phiBuf[k] = Math.PI * Math.tanh(pv);
        }
        const aVal = (1 - alpha) * h[offH + pEnd] + alpha * h[offN + pEnd];
        const bVal = h[offH + pEnd + 1 + j];
        return clamp(-3 + 2 * aVal + bVal, -16, 2);
      };
    }

    const totalSub = hSteps * frames;
    const fillSpectrum = (f, intoImag) => {
      const sub = f < totalSub ? f : totalSub - 1, here = Math.floor(sub / hSteps);
      const next = here + 1 < frames ? here + 1 : frames - 1, alpha = (sub % hSteps) / hSteps;
      const gS = modeSetup(sub, here, next, alpha);
      let rmsSq = 0;
      for (let k = 0; k < bins; k++) {
        const r = Math.exp(clamp(mBuf[k], -10, 6));
        rawMag[k] = r;
        rmsSq += r * r * hermW[k];
      }
      const scale = Math.exp(gS) / Math.sqrt(Math.max(rmsSq, 1e-12));
      if (!intoImag) {
        qRe[0] = scale * rawMag[0]; qIm[0] = 0;
        qRe[bins - 1] = scale * rawMag[bins - 1]; qIm[bins - 1] = 0;
        for (let k = 1; k < bins - 1; k++) {
          const mag = scale * rawMag[k];
          const hr = mag * Math.cos(phiBuf[k]), hi = mag * Math.sin(phiBuf[k]);
          qRe[k] = hr; qIm[k] = -hi;
          qRe[D - k] = hr; qIm[D - k] = hi;
        }
      } else {
        qIm[0] = scale * rawMag[0];
        qIm[bins - 1] = scale * rawMag[bins - 1];
        for (let k = 1; k < bins - 1; k++) {
          const mag = scale * rawMag[k];
          const hr = mag * Math.cos(phiBuf[k]), hi = mag * Math.sin(phiBuf[k]);
          qRe[k] += hi; qIm[k] += hr;
          qRe[D - k] -= hi; qIm[D - k] += hr;
        }
      }
    };

    const fillSingleFir = (f, fir) => {
      fillSpectrum(f, false);
      fft(qRe, qIm);
      for (let i = 0; i < L; i++) fir[i] = qRe[wrapIdx[i]] * taperNorm[i];
    };
    const fillPairFir = (f, fir1, fir2) => {
      fillSpectrum(f, false);
      fillSpectrum(f + 1, true);
      fft(qRe, qIm);
      for (let i = 0; i < L; i++) {
        const idx = wrapIdx[i], tn = taperNorm[i];
        fir1[i] = qRe[idx] * tn;
        fir2[i] = qIm[idx] * tn;
      }
    };

    voicedPart = filteredFir(pulses, c.synth_hop, convFft, totalSub + 1, anti, fillSingleFir, null, fillPairFir);
  } else {
    const hw = c.cep_causal + c.cep_anti + hSteps;
    voicedPart = filtered(pulses, c.synth_fft, c.synth_hop, hSteps * frames + 3, (f, cepstrum) => {
      const sub = Math.min(f, hSteps * frames - 1), here = Math.floor(sub / hSteps), next = Math.min(Math.floor((sub + 1) / hSteps), frames - 1);
      for (let i = 0; i < c.cep_causal; i++) cepstrum[i] = 0.5 * (h[here * hw + i] + h[next * hw + i]) * lifter(i);
      for (let i = 0; i < c.cep_anti; i++) {
        const at = c.cep_causal + i;
        cepstrum[hSize - 1 - i] = 0.5 * (h[here * hw + at] + h[next * hw + at]) * lifter(i + 1);
      }
      cepstrum[0] += h[here * hw + c.cep_causal + c.cep_anti + sub % hSteps];
    }, pad, mix);
  }
  const gw = c.noise_cep + c.hop / c.noise_hop, gSteps = c.hop / c.noise_hop;
  const noisePart = filtered(noise.subarray(0, samples), c.noise_fft, c.noise_hop, gSteps * frames + 3, (f, cepstrum) => {
    const sub = Math.min(f, gSteps * frames - 1), here = Math.floor(sub / gSteps);
    for (let i = 0; i < c.noise_cep; i++) cepstrum[i] = g[here * gw + i] * lifter(i);
    cepstrum[0] += g[here * gw + c.noise_cep + sub % gSteps];
  }, pad);
  return add(voicedPart, noisePart);
}
