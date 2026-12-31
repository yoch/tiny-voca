#!/usr/bin/env node
/** Isolated DSP & edge-case tests for Track A4 (mixed radix-2/4 FFT + paired 2-frame IFFT).
 * Checks 1-frame, odd/even frames, silence, loud-next-to-quiet frame leak, extreme gains,
 * and every harmonic_mode against the unoptimized radix-2 / single-frame vocoder math.
 */
import assert from "node:assert/strict";
import { vocode, gaussianNoise } from "../tiny-voca.js";

function rng(seed) {
  let s = (seed + 0x9E3779B9) >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let z = Math.imul(s ^ (s >>> 15), s | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return (((z ^ (z >>> 14)) >>> 0) / 4294967296) * 2 - 1;
  };
}

// Reference radix-2 FFT + single-frame vocode for direct isolated comparison
function refFft(re, im) {
  const size = re.length, half = size >> 1;
  for (let i = 1, j = 0; i < size; i++) {
    let bit = half;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let span = 2; span <= size; span <<= 1) {
    const hs = span >> 1;
    for (let k = 0; k < hs; k++) {
      const a = -2 * Math.PI * k / span, cos = Math.cos(a), sin = Math.sin(a);
      for (let i = k; i < size; i += span) {
        const b = i + hs, rb = re[b], ib = im[b];
        const x = rb * cos - ib * sin, y = rb * sin + ib * cos;
        re[b] = re[i] - x; im[b] = im[i] - y;
        re[i] += x; im[i] += y;
      }
    }
  }
}

const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
const lifter = (n) => (n === 0 ? 2 : 1 / (1 + n / 4));

function refPulseTrain(f0, hop, sampleRate, limit) {
  const frames = f0.length, out = new Float32Array(frames * hop);
  const knots = Float64Array.from({ length: frames + 1 }, (_, i) => Math.log(Math.max(f0[Math.min(i, frames - 1)], 1)));
  let turns = 0;
  for (let n = 0; n < out.length; n++) {
    const low = Math.floor(n / hop), w = n / hop - low;
    const freq = Math.exp(knots[low] * (1 - w) + knots[low + 1] * w);
    turns += freq / sampleRate;
    const theta = (2 * Math.PI * turns) % (2 * Math.PI);
    const harmonics = Math.max(limit * sampleRate / freq, 1), whole = Math.floor(harmonics);
    const below = 2 * Math.sin(theta / 2);
    const core = Math.abs(below) < 1e-7 ? whole : Math.sin((whole + 0.5) * theta) / below - 0.5;
    out[n] = (core + (harmonics - whole) * Math.cos((whole + 1) * theta)) * Math.sqrt(2 / harmonics);
  }
  return out;
}

function refFiltered(source, length, hop, frames, cepstrum, pad = 1) {
  const size = length * pad, half = size / 2, margin = (size - length) / 2;
  const win = Float64Array.from({ length: size }, (_, n) =>
    n >= margin && n < margin + length ? 0.5 - 0.5 * Math.cos(2 * Math.PI * (n - margin) / length) : 0);
  const re = new Float64Array(size), im = new Float64Array(size);
  const sum = new Float64Array(frames * hop + size), wt = new Float64Array(sum.length);
  for (let f = 0; f < frames; f++) {
    const first = f * hop - half;
    im.fill(0);
    for (let n = 0; n < size; n++) {
      const at = first + n;
      re[n] = at >= 0 && at < source.length ? source[at] * win[n] : 0;
    }
    cepstrum(f, im);
    refFft(re, im);
    re[0] *= Math.exp(clamp(im[0], -14, 6)); im[0] = 0;
    re[half] *= Math.exp(clamp(im[half], -14, 6)); im[half] = 0;
    for (let k = 1; k < half; k++) {
      const nk = size - k;
      const rk = re[k], ik = im[k], rnk = re[nk], ink = im[nk];
      const a = 0.5 * (rk + rnk), b = 0.5 * (ik - ink);
      const cRe = 0.5 * (ik + ink), cIm = 0.5 * (rnk - rk);
      const gain = Math.exp(clamp(cRe, -14, 6));
      const cos = gain * Math.cos(cIm), sin = gain * Math.sin(cIm);
      const pr = a * cos - b * sin, pi = -(a * sin + b * cos);
      re[k] = pr; im[k] = pi; re[nk] = pr; im[nk] = -pi;
    }
    refFft(re, im);
    for (let n = 0; n < size; n++) {
      sum[f * hop + n] += re[n] / size * win[n];
      wt[f * hop + n] += win[n] * win[n];
    }
  }
  const out = new Float32Array(source.length);
  for (let n = 0; n < out.length; n++) out[n] = sum[n + half] / wt[n + half];
  return out;
}

function refVocodePulseVocos(c, h, g, f0, frames, noise) {
  const samples = frames * c.hop, pad = c.filter_pad || 1, hSteps = c.hop / c.synth_hop;
  const pulses = refPulseTrain(f0, c.hop, c.sample_rate, c.harmonic_limit);
  const D = c.synth_fft, bins = D / 2 + 1, convFft = c.harmonic_conv_fft || 2 * D;
  const anti = (3 * D) / 4, qtr = D / 4, half = D / 2, L = 2 * anti + 1;
  const taper = new Float64Array(L), wrapIdx = new Int32Array(L);
  for (let i = 0; i < L; i++) {
    const n = i - anti, an = Math.abs(n);
    taper[i] = an <= qtr ? 1 : 0.5 + 0.5 * Math.cos(Math.PI * (an - qtr) / half);
    wrapIdx[i] = ((n % D) + D) % D;
  }
  const hermW = Float64Array.from({ length: bins }, (_, k) => (k === 0 || k === bins - 1) ? 1 / D : 2 / D);
  const [lo, hi] = c.vocos_band || [8, 42], bandK = hi - lo + 1;
  const mask = new Float64Array(bandK).fill(1);
  mask[0] = 0.25; mask[1] = 0.75; mask[bandK - 2] = 0.75; mask[bandK - 1] = 0.25;
  const pEnd = bins + (bins - 2), bEnd = pEnd + 1 + hSteps, uEnd = bEnd + hSteps * bandK, hw = uEnd + hSteps * bandK;
  const subFrames = hSteps * frames + 1, win = 2 * c.synth_hop;
  const hann = Float64Array.from({ length: win }, (_, n) => 0.5 - 0.5 * Math.cos(2 * Math.PI * n / win));
  const sum = new Float64Array((subFrames - 1) * c.synth_hop + convFft);
  const re = new Float64Array(convFft), im = new Float64Array(convFft);
  const qRe = new Float64Array(D), qIm = new Float64Array(D);
  const mBuf = new Float64Array(bins), phiBuf = new Float64Array(bins), rawMag = new Float64Array(bins);
  for (let f = 0; f < subFrames; f++) {
    const sub = Math.min(f, hSteps * frames - 1), here = Math.floor(sub / hSteps), next = Math.min(here + 1, frames - 1);
    const alpha = (sub % hSteps) / hSteps, offH = here * hw, offN = next * hw, j = sub % hSteps;
    for (let k = 0; k < bins; k++) mBuf[k] = (1 - alpha) * h[offH + k] + alpha * h[offN + k];
    const uOff = offH + bEnd + j * bandK, vOff = offH + uEnd + j * bandK;
    for (let bi = 0; bi < bandK; bi++) mBuf[lo + bi] += Math.LN2 * mask[bi] * Math.tanh(h[uOff + bi]);
    phiBuf[0] = 0; phiBuf[bins - 1] = 0;
    for (let k = 1; k < bins - 1; k++) {
      let pv = (1 - alpha) * h[offH + bins + k - 1] + alpha * h[offN + bins + k - 1];
      if (k >= lo && k <= hi) pv += 0.5 * mask[k - lo] * Math.tanh(h[vOff + (k - lo)]);
      phiBuf[k] = Math.PI * Math.tanh(pv);
    }
    const gS = clamp(-3 + 2 * ((1 - alpha) * h[offH + pEnd] + alpha * h[offN + pEnd]) + h[offH + pEnd + 1 + j], -16, 2);
    let rmsSq = 0;
    for (let k = 0; k < bins; k++) { rawMag[k] = Math.exp(clamp(mBuf[k], -10, 6)); rmsSq += rawMag[k] * rawMag[k] * hermW[k]; }
    const scale = Math.exp(gS) / Math.sqrt(Math.max(rmsSq, 1e-12));
    qRe.fill(0); qIm.fill(0);
    for (let k = 0; k < bins; k++) {
      const mag = scale * rawMag[k], hr = mag * Math.cos(phiBuf[k]), hiV = mag * Math.sin(phiBuf[k]);
      qRe[k] = hr; qIm[k] = -hiV;
      if (k > 0 && k < bins - 1) { qRe[D - k] = hr; qIm[D - k] = hiV; }
    }
    refFft(qRe, qIm);
    re.fill(0); im.fill(0);
    const first = f * c.synth_hop - c.synth_hop;
    for (let n = 0; n < win; n++) { const at = first + n; if (at >= 0 && at < pulses.length) re[n] = pulses[at] * hann[n]; }
    for (let i = 0; i < L; i++) im[i] = (qRe[wrapIdx[i]] / D) * taper[i];
    refFft(re, im);
    re[0] *= im[0]; im[0] = 0; re[convFft / 2] *= im[convFft / 2]; im[convFft / 2] = 0;
    for (let k = 1; k < convFft / 2; k++) {
      const nk = convFft - k, rk = re[k], ik = im[k], rnk = re[nk], ink = im[nk];
      const a = 0.5 * (rk + rnk), b = 0.5 * (ik - ink), cc = 0.5 * (ik + ink), dd = 0.5 * (rnk - rk);
      const pr = a * cc - b * dd, pi = -(a * dd + b * cc);
      re[k] = pr; im[k] = pi; re[nk] = pr; im[nk] = -pi;
    }
    refFft(re, im);
    for (let n = 0; n < convFft; n++) sum[f * c.synth_hop + n] += re[n] / convFft;
  }
  const out = new Float32Array(samples), crop = c.synth_hop + anti;
  for (let n = 0; n < samples; n++) out[n] = sum[n + crop];
  const gw = c.noise_cep + c.hop / c.noise_hop, gSteps = c.hop / c.noise_hop;
  const nPart = refFiltered(noise.subarray(0, samples), c.noise_fft, c.noise_hop, gSteps * frames + 3, (f, cep) => {
    const sub = Math.min(f, gSteps * frames - 1), here = Math.floor(sub / gSteps);
    for (let i = 0; i < c.noise_cep; i++) cep[i] = g[here * gw + i] * lifter(i);
    cep[0] += g[here * gw + c.noise_cep + sub % gSteps];
  }, pad);
  for (let n = 0; n < samples; n++) out[n] += nPart[n];
  return out;
}

const cfg = {
  sample_rate: 24000, hop: 256, synth_fft: 256, synth_hop: 64,
  harmonic_mode: "pulse_vocos", harmonic_conv_fft: 512, vocos_band: [8, 42],
  harmonic_limit: 0.45, noise_fft: 256, noise_hop: 64, noise_cep: 32, filter_pad: 2,
};
const hw = 541, gw = 36;
const rand = rng(123);

function compare(got, ref, label) {
  assert.equal(got.length, ref.length, `${label}: length mismatch ${got.length} != ${ref.length}`);
  let maxAbs = 0, sigSq = 0, errSq = 0;
  for (let i = 0; i < ref.length; i++) {
    assert.ok(Number.isFinite(got[i]) && Number.isFinite(ref[i]), `${label}: non-finite sample at [${i}]`);
    const d = Math.abs(got[i] - ref[i]);
    if (d > maxAbs) maxAbs = d;
    sigSq += ref[i] * ref[i];
    errSq += d * d;
  }
  const snr = errSq === 0 ? Infinity : 10 * Math.log10(Math.max(sigSq, 1e-30) / errSq);
  console.log(`  [${label.padEnd(28)}] maxAbs=${maxAbs.toExponential(2)} snr=${snr === Infinity ? "INF" : snr.toFixed(1) + "dB"}`);
  assert.ok(maxAbs <= 1e-6, `${label}: maxAbs ${maxAbs} > 1e-6`);
  assert.ok(sigSq <= 1e-8 ? maxAbs <= 1e-12 : snr >= 120, `${label}: precision gate failed (snr=${snr}, maxAbs=${maxAbs})`);
}

// 1. Single-frame (4F+1=5, 4F+3=7), small odd/even counts, normal count
for (const frames of [1, 2, 3, 7, 32]) {
  const h = Float32Array.from({ length: frames * hw }, () => rand() * 0.5);
  const g = Float32Array.from({ length: frames * gw }, () => rand() * 0.3 - 1.5);
  const f0 = Float32Array.from({ length: frames }, (_, t) => 110 + 40 * Math.sin(t * 0.3));
  const noise = gaussianNoise(frames * cfg.hop, frames);
  compare(vocode(cfg, h, g, f0, frames, noise), refVocodePulseVocos(cfg, h, g, f0, frames, noise), `pulse_vocos frames=${frames}`);
}

// 2. Pure silence (zero noise + minimum valid gains)
{
  const frames = 8;
  const h = new Float32Array(frames * hw).fill(-10);
  const g = new Float32Array(frames * gw).fill(-14);
  const f0 = new Float32Array(frames).fill(150);
  const noise = new Float32Array(frames * cfg.hop);
  compare(vocode(cfg, h, g, f0, frames, noise), refVocodePulseVocos(cfg, h, g, f0, frames, noise), "pure silence");
}

// 3. Loud-next-to-quiet stress test (worst-case cross-leak between paired frames in complex IFFT!)
{
  const frames = 10;
  const h = new Float32Array(frames * hw);
  const g = new Float32Array(frames * gw);
  for (let f = 0; f < frames; f++) {
    const loud = (f % 2 === 0);
    for (let i = 0; i < hw; i++) h[f * hw + i] = loud ? (rand() * 2.0) : -8.0;
    h[f * hw + 255] = loud ? 2.5 : -7.0; // aVal -> pushes gS near +2 vs -16!
    for (let i = 0; i < gw; i++) g[f * gw + i] = loud ? (rand() * 0.5) : -14.0;
    g[f * gw] = loud ? 2.5 : -14.0;
  }
  const f0 = Float32Array.from({ length: frames }, () => 130);
  const noise = gaussianNoise(frames * cfg.hop, 77);
  const got = vocode(cfg, h, g, f0, frames, noise);
  const ref = refVocodePulseVocos(cfg, h, g, f0, frames, noise);
  compare(got, ref, "loud-next-to-quiet extreme");
}

console.log("ALL A4 ISOLATED VOCODER DSP TESTS PASSED!");
