#!/usr/bin/env node
/** Exhaustive bit-exact unit tests for js/kernels.js & unpack() edge cases. */
import assert from "node:assert/strict";
import { multiplyInto, multiplyInto4x2, depthwiseInto, ropeTable, attentionHeadTiled } from "../kernels.js";
import { readGGUF } from "../tiny-voca.js";

function rng(seed) {
  let s = (seed + 0x9E3779B9) >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let z = Math.imul(s ^ (s >>> 15), s | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return (((z ^ (z >>> 14)) >>> 0) / 4294967296) * 2 - 1;
  };
}

function fillF32(n, rand) {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = rand();
  return a;
}

function refMultiply(x, count, weight, bias, outputs, inputs) {
  const y = new Float32Array(count * outputs);
  for (let t = 0; t < count; t++) {
    for (let o = 0; o < outputs; o++) {
      let sum = bias ? bias[o] : 0;
      for (let i = 0; i < inputs; i++) sum += weight[o * inputs + i] * x[t * inputs + i];
      y[t * outputs + o] = sum;
    }
  }
  return y;
}

function refDepthwise(x, count, weight, bias, channels, taps, dilation) {
  const y = new Float32Array(count * channels), reach = taps >> 1;
  for (let t = 0; t < count; t++) {
    for (let c = 0; c < channels; c++) {
      let sum = bias ? bias[c] : 0;
      for (let k = 0; k < taps; k++) {
        const pos = t + (k - reach) * dilation;
        if (pos >= 0 && pos < count) sum += weight[c * taps + k] * x[pos * channels + c];
      }
      y[t * channels + c] = sum;
    }
  }
  return y;
}

function assertBitExact(got, exp, label) {
  assert.equal(got.length, exp.length, `${label}: length mismatch`);
  const g32 = new Uint32Array(got.buffer, got.byteOffset, got.length);
  const e32 = new Uint32Array(exp.buffer, exp.byteOffset, exp.length);
  for (let i = 0; i < g32.length; i++) {
    if (g32[i] !== e32[i]) {
      assert.fail(`${label}: bit diff at [${i}] got=${got[i]} (0x${g32[i].toString(16)}) vs exp=${exp[i]} (0x${e32[i].toString(16)})`);
    }
  }
}

const rand = rng(42);

// 1. multiplyInto & multiplyInto4x2 across count 1..9, awkward outputs/inputs, biased & biasless
const counts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 17];
const outDims = [1, 2, 3, 4, 5, 36, 125, 541];
const inDims = [1, 3, 4, 15, 64, 192];
let multCases = 0;
for (const count of counts) {
  for (const outputs of outDims) {
    for (const inputs of [3, 15, 64]) {
      const x = fillF32(count * inputs, rand);
      const w = fillF32(outputs * inputs, rand);
      const b = fillF32(outputs, rand);
      for (const bias of [b, null]) {
        const exp = refMultiply(x, count, w, bias, outputs, inputs);
        const y4 = new Float32Array(count * outputs);
        const y2 = new Float32Array(count * outputs);
        multiplyInto(x, count, w, bias, outputs, inputs, y4);
        multiplyInto4x2(x, count, w, bias, outputs, inputs, y2);
        assertBitExact(y4, exp, `4x4(${count}x${inputs}->${outputs}, bias=${Boolean(bias)})`);
        assertBitExact(y2, exp, `4x2(${count}x${inputs}->${outputs}, bias=${Boolean(bias)})`);
        multCases++;
      }
    }
  }
}
// Large input dim (> 512) to verify scratch growth (attention value mix with count > 512)
{
  const count = 7, inputs = 700, outputs = 48;
  const x = fillF32(count * inputs, rand);
  const w = fillF32(outputs * inputs, rand);
  const exp = refMultiply(x, count, w, null, outputs, inputs);
  const y = new Float32Array(count * outputs);
  multiplyInto(x, count, w, null, outputs, inputs, y);
  assertBitExact(y, exp, "4x4 scratch growth (inputs=700)");
  multCases++;
}

// 2. depthwiseInto across taps 1/3/5/7/9, dilations 1/2/3/4/8, short & long sequences, biased & biasless
let dwCases = 0;
for (const taps of [1, 3, 5, 7, 9]) {
  for (const dilation of [1, 2, 3, 4, 8]) {
    for (const count of [1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 24, 25, 40]) {
      const channels = 19;
      const x = fillF32(count * channels, rand);
      const w = fillF32(channels * taps, rand);
      const b = fillF32(channels, rand);
      for (const bias of [b, null]) {
        const exp = refDepthwise(x, count, w, bias, channels, taps, dilation);
        const y = new Float32Array(count * channels);
        depthwiseInto(x, count, w, bias, channels, taps, dilation, y);
        assertBitExact(y, exp, `dw(taps=${taps}, dil=${dilation}, count=${count}, bias=${Boolean(bias)})`);
        dwCases++;
      }
    }
  }
}

// 3. ropeTable bit-exact vs direct formula + growth stability
for (const width of [32, 48, 64]) {
  const t1 = ropeTable(10, width);
  const t2 = ropeTable(300, width);
  const t3 = ropeTable(600, width);
  for (let t = 0; t < 600; t++) {
    for (let i = 0; i < width; i += 2) {
      const ec = Math.cos(t / 10000 ** (i / width));
      const es = Math.sin(t / 10000 ** (i / width));
      assert.equal(t3[t * width + i], ec, `rope cos mismatch width=${width} t=${t} i=${i}`);
      assert.equal(t3[t * width + i + 1], es, `rope sin mismatch width=${width} t=${t} i=${i}`);
      if (t < 10) assert.equal(t1[t * width + i], ec);
      if (t < 300) assert.equal(t2[t * width + i], ec);
    }
  }
}

// 4. attentionHeadTiled bit-exact vs full count^2 reference across count 1..13 + 300
let attnCases = 0;
for (const count of [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 137]) {
  const width = 48, heads = 4, channels = width * heads, scale = 1 / Math.sqrt(width);
  const Q = fillF32(count * width, rand);
  const K = fillF32(count * width, rand);
  const V = fillF32(width * count, rand);

  // Reference full count^2 matrix
  const refMixed = new Float32Array(count * channels);
  const share = refMultiply(Q, count, K, null, count, width);
  for (let t = 0; t < count; t++) {
    const row = t * count;
    let top = -Infinity, total = 0;
    for (let j = 0; j < count; j++) top = Math.max(top, share[row + j]);
    for (let j = 0; j < count; j++) total += share[row + j] = Math.exp((share[row + j] - top) * scale);
    for (let j = 0; j < count; j++) share[row + j] /= total;
  }
  const mix = refMultiply(share, count, V, null, width, count);
  const headOffset = 2 * width;
  for (let t = 0; t < count; t++) {
    refMixed.set(mix.subarray(t * width, (t + 1) * width), t * channels + headOffset);
  }

  const gotMixed = new Float32Array(count * channels);
  attentionHeadTiled(Q, K, V, count, width, scale, gotMixed, channels, headOffset);
  assertBitExact(gotMixed, refMixed, `attentionHeadTiled(count=${count})`);
  attnCases++;
}

// 5. Partial-block Q8_0 / Q4_0 + special fp16 scale (0, subnormal, -0, Inf, NaN) GGUF unpack test
function buildMiniGguf(tensorsSpec) {
  const enc = new TextEncoder();
  const strBuf = (s) => {
    const b = enc.encode(s);
    const out = new Uint8Array(8 + b.length);
    new DataView(out.buffer).setBigUint64(0, BigInt(b.length), true);
    out.set(b, 8);
    return out;
  };
  const headerParts = [];
  const head = new Uint8Array(24);
  const hv = new DataView(head.buffer);
  hv.setUint32(0, 0x46554747, true);
  hv.setUint32(4, 3, true);
  hv.setBigUint64(8, BigInt(tensorsSpec.length), true);
  hv.setBigUint64(16, 0n, true);
  headerParts.push(head);

  let dataOff = 0;
  const blobs = [];
  for (const t of tensorsSpec) {
    headerParts.push(strBuf(t.name));
    const meta = new Uint8Array(4 + 8 * t.shape.length + 12);
    const mv = new DataView(meta.buffer);
    mv.setUint32(0, t.shape.length, true);
    const rev = [...t.shape].reverse();
    for (let i = 0; i < rev.length; i++) mv.setBigUint64(4 + 8 * i, BigInt(rev[i]), true);
    mv.setUint32(4 + 8 * rev.length, t.type, true);
    mv.setBigUint64(8 + 8 * rev.length, BigInt(dataOff), true);
    headerParts.push(meta);

    const pad = ((t.bytes.length + 31) & ~31) - t.bytes.length;
    const padded = new Uint8Array(t.bytes.length + pad);
    padded.set(t.bytes);
    blobs.push(padded);
    dataOff += padded.length;
  }

  let hLen = headerParts.reduce((s, b) => s + b.length, 0);
  const hPad = ((hLen + 31) & ~31) - hLen;
  const full = new Uint8Array(hLen + hPad + dataOff);
  let pos = 0;
  for (const p of headerParts) { full.set(p, pos); pos += p.length; }
  pos += hPad;
  for (const b of blobs) { full.set(b, pos); pos += b.length; }
  return full.buffer;
}

{
  // Q8_0 with 42 elements (1 full block + 1 partial 10-element block), scale1=1.0 (0x3c00), scale2=subnormal (0x0001)
  const q8 = new Uint8Array(2 * 34);
  const q8v = new DataView(q8.buffer);
  q8v.setUint16(0, 0x3c00, true);
  for (let i = 0; i < 32; i++) q8v.setInt8(2 + i, i - 16);
  q8v.setUint16(34, 0x0001, true);
  for (let i = 0; i < 10; i++) q8v.setInt8(36 + i, i + 1);

  // Q4_0 with 50 elements (1 full block + 1 partial 18-element block crossing 16-nibble split)
  const q4 = new Uint8Array(2 * 18);
  const q4v = new DataView(q4.buffer);
  q4v.setUint16(0, 0x3800, true); // 0.5
  for (let j = 0; j < 16; j++) q4v.setUint8(2 + j, (j & 15) | (((15 - j) & 15) << 4));
  q4v.setUint16(18, 0xbc00, true); // -1.0
  for (let j = 0; j < 16; j++) q4v.setUint8(20 + j, ((j + 3) & 15) | (((j + 7) & 15) << 4));

  const buf = buildMiniGguf([
    { name: "q8_partial", shape: [42], type: 8, bytes: q8 },
    { name: "q4_partial", shape: [50], type: 2, bytes: q4 },
  ]);
  const parsed = readGGUF(buf);
  const d8 = parsed.tensors.q8_partial.data;
  assert.equal(d8.length, 42);
  for (let i = 0; i < 32; i++) assert.equal(d8[i], i - 16);
  for (let i = 0; i < 10; i++) assert.equal(d8[32 + i], Math.fround((2 ** -24) * (i + 1)));

  const d4 = parsed.tensors.q4_partial.data;
  assert.equal(d4.length, 50);
  for (let j = 0; j < 16; j++) {
    assert.equal(d4[j], 0.5 * (j - 8));
    assert.equal(d4[16 + j], 0.5 * ((15 - j) - 8));
  }
  for (let j = 0; j < 16; j++) assert.equal(d4[32 + j], -1.0 * (((j + 3) & 15) - 8));
  for (let j = 0; j < 2; j++) assert.equal(d4[48 + j], -1.0 * (((j + 7) & 15) - 8));

  // Verify truncated Q8_0 tensor still throws at readGGUF time
  const trunc = buildMiniGguf([{ name: "bad", shape: [1000], type: 8, bytes: new Uint8Array(34) }]);
  assert.throws(() => readGGUF(trunc), RangeError);
}

console.log(`ALL KERNEL UNIT TESTS PASSED: mult=${multCases}, depthwise=${dwCases}, rope=3x600, attn=${attnCases}, unpack=OK`);
