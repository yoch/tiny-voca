#!/usr/bin/env node
/** Exhaustive B1b (attention) + B2 (vocoder) parity, canary OOB, edge-case, seam, trap, and M1 caller-NaN tests. */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { readGGUF, TinyVoca, vocode, gaussianNoise } from "../tiny-voca.js";
import { attentionHeadTiled } from "../kernels.js";
import { initSimd, createSimdBackend, isSimdReady, _resetSimdForTests } from "../simd.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const WASM_PATH = path.join(ROOT, "js/tiny-voca-simd.wasm");

function seededRng(seed) {
  let state = (seed + 0x9E3779B9) >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let z = Math.imul(state ^ (state >>> 15), state | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

// Exact copy of tiny-voca.js pulseTrain (f64) so isolated vocodeFilters receives identical pulses as vocode().
function pulseTrainRef(f0, hop, sampleRate, limit) {
  const frames = f0.length, out = new Float32Array(frames * hop);
  const knots = Float64Array.from({ length: frames + 1 }, (_, i) => Math.log(Math.max(f0[Math.min(i, frames - 1)], 1)));
  let turns = 0;
  for (let n = 0; n < out.length; n++) {
    const low = Math.floor(n / hop), weight = n / hop - low;
    const frequency = Math.exp(knots[low] * (1 - weight) + knots[low + 1] * weight);
    turns += frequency / sampleRate;
    const theta = (2 * Math.PI * turns) % (2 * Math.PI);
    const harmonics = Math.max((limit * sampleRate) / frequency, 1), whole = Math.floor(harmonics);
    const below = 2 * Math.sin(theta / 2);
    const core = Math.abs(below) < 1e-7 ? whole : Math.sin((whole + 0.5) * theta) / below - 0.5;
    out[n] = (core + (harmonics - whole) * Math.cos((whole + 1) * theta)) * Math.sqrt(2 / harmonics);
  }
  return out;
}

function compareWaves(ref, got) {
  assert.equal(got.length, ref.length, `length mismatch: ${got.length} !== ${ref.length}`);
  let sig = 0, err = 0, maxAbs = 0;
  for (let i = 0; i < ref.length; i++) {
    assert.ok(Number.isFinite(got[i]), `non-finite sample at ${i}: ${got[i]}`);
    const d = got[i] - ref[i];
    const a = Math.abs(d);
    if (a > maxAbs) maxAbs = a;
    sig += ref[i] * ref[i];
    err += d * d;
  }
  const snrDb = err === 0 ? Infinity : 10 * Math.log10(Math.max(sig, 1e-20) / err);
  return { maxAbs, snrDb, sigRms: Math.sqrt(sig / Math.max(ref.length, 1)) };
}

function stftLogMagL1(ref, got) {
  const N = 512, hop = 256, bins = N / 2 + 1;
  const win = Float64Array.from({ length: N }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N));
  const cosT = new Float64Array(bins * N), sinT = new Float64Array(bins * N);
  for (let k = 0; k < bins; k++) {
    for (let n = 0; n < N; n++) {
      const a = (-2 * Math.PI * k * n) / N;
      cosT[k * N + n] = Math.cos(a);
      sinT[k * N + n] = Math.sin(a);
    }
  }
  let sumL1 = 0, count = 0;
  for (let pos = 0; pos + N <= ref.length; pos += hop) {
    for (let k = 0; k < bins; k++) {
      const row = k * N;
      let rr = 0, ri = 0, gr = 0, gi = 0;
      for (let n = 0; n < N; n++) {
        const w = win[n], c = cosT[row + n], s = sinT[row + n];
        const xv = ref[pos + n] * w, yv = got[pos + n] * w;
        rr += xv * c; ri += xv * s;
        gr += yv * c; gi += yv * s;
      }
      const mRef = Math.log(Math.hypot(rr, ri) + 1e-5);
      const mGot = Math.log(Math.hypot(gr, gi) + 1e-5);
      sumL1 += Math.abs(mGot - mRef);
      count++;
    }
  }
  return count > 0 ? sumL1 / count : 0;
}

function makeConfig(overrides = {}) {
  return {
    sample_rate: 24000,
    hop: 256,
    harmonic_mode: "pulse_vocos",
    synth_fft: 256,
    synth_hop: 64,
    harmonic_conv_fft: 512,
    harmonic_limit: 0.45,
    vocos_band: [8, 42],
    noise_fft: 256,
    noise_hop: 64,
    noise_cep: 32,
    filter_pad: 1,
    aperiodicity: null,
    ...overrides,
  };
}

function makeSyntheticInputs(c, frames, seed, mode = "normal") {
  const rng = seededRng(seed);
  const [lo, hi] = c.vocos_band;
  const bandK = hi - lo + 1;
  const hw = 261 + 8 * bandK;
  const gw = c.noise_cep + 4;
  const h = new Float32Array(frames * hw);
  const g = new Float32Array(frames * gw);
  const f0 = new Float32Array(frames);

  for (let t = 0; t < frames; t++) {
    f0[t] = 95 + 140 * Math.sin(t * 0.07 + seed) ** 2;
    const hOff = t * hw;
    const gOff = t * gw;
    if (mode === "silence") {
      h[hOff + 256] = -10.0;
      for (let i = 0; i < gw; i++) g[gOff + i] = -14.0;
      continue;
    }
    const loud = mode === "seam_extreme" ? (t < 96 ? 1.8 : -4.5) : 0.0;
    for (let k = 0; k < 129; k++) h[hOff + k] = (rng() * 2 - 1) * 1.8 - 0.015 * k;
    for (let k = 129; k < 256; k++) h[hOff + k] = (rng() * 2 - 1) * 1.5;
    h[hOff + 256] = 0.5 + (rng() * 2 - 1) * 0.6 + loud;
    for (let j = 0; j < 4; j++) h[hOff + 257 + j] = (rng() * 2 - 1) * 0.3;
    for (let i = 261; i < hw; i++) h[hOff + i] = (rng() * 2 - 1) * 1.2;

    g[gOff + 0] = -2.2 + (rng() * 2 - 1) * 0.8 + loud * 0.5;
    for (let i = 1; i < c.noise_cep; i++) g[gOff + i] = (rng() * 2 - 1) * (1.5 / (1 + i * 0.25));
    for (let j = 0; j < 4; j++) g[gOff + c.noise_cep + j] = (rng() * 2 - 1) * 0.4;
  }
  const noise = mode === "silence" ? new Float32Array(frames * 256) : gaussianNoise(frames * 256, seed + 17);
  return { h, g, f0, noise };
}

const dummyLayer = { weight: new Float32Array(64), bias: new Float32Array(8), shape: [8, 8] };

async function main() {
  _resetSimdForTests();
  const ready = await initSimd();
  assert.equal(ready, true, "Expected SIMD128 to initialize cleanly");
  assert.equal(isSimdReady(), true);

  // 1. Direct B1b attention parity across counts {1..9, 1535, 1536} & widths {2, 6, 8, 12, 40, 48}
  //    (covers 1..3-row tail, scalar width % 8 != 0 tail, and 1536/1537 scratch boundary!)
  {
    const attnBackend = createSimdBackend([dummyLayer], { maxAttnCount: 1536, maxAttnWidth: 48 });
    assert.ok(attnBackend, "Expected attnBackend");
    assert.equal(attnBackend.canAttn(1536, 48), true, "1536x48 must fit in scratch");
    assert.equal(attnBackend.canAttn(1537, 48), false, "1537x48 must fall back to JS");
    let worstAttnErr = 0;
    const rng = seededRng(77);
    const shapes = [
      [1, 2], [2, 6], [3, 8], [4, 12], [5, 2], [5, 6], [7, 12], [8, 40], [9, 48],
      [17, 40], [1535, 48], [1536, 48],
    ];
    for (const [count, width] of shapes) {
      const channels = width * 2, headOffset = width;
      const q = new Float32Array(count * width);
      const k = new Float32Array(count * width);
      const vRow = new Float32Array(count * width);
      const vCol = new Float32Array(width * count);
      for (let t = 0; t < count; t++) {
        for (let d = 0; d < width; d++) {
          q[t * width + d] = (rng() * 2 - 1) * 0.7;
          k[t * width + d] = (rng() * 2 - 1) * 0.7;
          const vv = (rng() * 2 - 1) * 0.7;
          vRow[t * width + d] = vv;
          vCol[d * count + t] = vv;
        }
      }
      const refMix = new Float32Array(count * channels).fill(-42);
      const gotMix = new Float32Array(count * channels).fill(-42);
      const scale = 1 / Math.sqrt(width);
      attentionHeadTiled(q, k, vCol, count, width, scale, refMix, channels, headOffset);
      const ok = attnBackend.attnHeadInto(q, k, vRow, count, width, scale, gotMix, channels, headOffset);
      assert.equal(ok, true, `attnHeadInto failed for ${count}x${width}`);
      for (let t = 0; t < count; t++) {
        for (let d = 0; d < width; d++) {
          assert.equal(gotMix[t * channels + d], -42, `SIMD clobbered sibling head at t=${t}, d=${d}`);
          const err = Math.abs(gotMix[t * channels + headOffset + d] - refMix[t * channels + headOffset + d]);
          if (err > worstAttnErr) worstAttnErr = err;
          assert.ok(err < 2e-5, `attn mismatch at ${count}x${width} (${t},${d}): err=${err}`);
        }
      }
    }
    console.log(`B1b attention direct parity (12 shapes incl. 1..9, width 2/6/12/40/48, 1536/1537): PASS | maxAbs=${worstAttnErr.toExponential(2)}`);
  }

  // 2. Raw WASM canary guard-word checks for attn_head_f32_simd, vocode_harmonic_chunk, and vocode_noise_chunk
  {
    const mod = new WebAssembly.Module(fs.readFileSync(WASM_PATH));
    const mem = new WebAssembly.Memory({ initial: 4, maximum: 4 });
    const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
    const base = inst.exports.arena_base();
    const f32 = new Float32Array(mem.buffer);
    const SENT = -777.25;

    // 2a. attn_head_f32_simd canary on count=5, width=6 (unaligned scalar tail!)
    const ac = 5, aw = 6;
    const qPtr = base, kPtr = qPtr + 256, vPtr = kPtr + 256;
    const outPtr = vPtr + 256 + 64; // 64 bytes of pre-canaries before outPtr
    const kpPtr = outPtr + 256, scPtr = kpPtr + 512;
    f32.fill(0.1, qPtr >>> 2, (vPtr + 256) >>> 2);
    f32.fill(SENT, (outPtr - 64) >>> 2, (outPtr + 256) >>> 2);
    inst.exports.attn_head_f32_simd(qPtr, kPtr, vPtr, ac, aw, 1 / Math.sqrt(aw), outPtr, kpPtr, scPtr);
    for (let i = 1; i <= 16; i++) assert.equal(f32[(outPtr >>> 2) - i], SENT, "attn wrote before outPtr");
    for (let i = ac * aw; i < ac * aw + 16; i++) assert.equal(f32[(outPtr >>> 2) + i], SENT, "attn wrote past outPtr end");

    // 2b. vocode_harmonic_chunk & vocode_noise_chunk canaries (chunk_frames=1, include_tail=1)
    const tblPtr = base + 4096;
    const workPtr = tblPtr + 17600;
    const hPtr = workPtr + 30848;
    const pPtr = hPtr + 8192;
    const sPtr = pPtr + 4096 + 64; // pre-canaries before sum_chunk
    const wPtr = sPtr + 4096 + 64; // pre-canaries before wt_chunk
    const hLen = 1 * 256 + 512;
    f32.fill(0, tblPtr >>> 2, (pPtr + 4096) >>> 2);
    f32.fill(SENT, (sPtr - 64) >>> 2, (sPtr >>> 2) + hLen + 64);
    f32.fill(0, sPtr >>> 2, (sPtr >>> 2) + hLen);
    inst.exports.vocode_harmonic_chunk(tblPtr, hPtr, pPtr, 1, 1, 8, 42, sPtr, workPtr);
    for (let i = 1; i <= 16; i++) assert.equal(f32[(sPtr >>> 2) - i], SENT, "harmonic wrote before sum_chunk");
    for (let i = hLen; i < hLen + 16; i++) assert.equal(f32[(sPtr >>> 2) + i], SENT, "harmonic wrote past sum_chunk");

    const nLen = 1 * 256 + 384; // max written index is 256 + 128 + 255 = 639 (< 640)
    f32.fill(SENT, (sPtr - 64) >>> 2, (sPtr >>> 2) + nLen + 64);
    f32.fill(0, sPtr >>> 2, (sPtr >>> 2) + nLen);
    f32.fill(SENT, (wPtr - 64) >>> 2, (wPtr >>> 2) + nLen + 64);
    f32.fill(0, wPtr >>> 2, (wPtr >>> 2) + nLen);
    inst.exports.vocode_noise_chunk(tblPtr, hPtr, pPtr, 1, 1, 32, sPtr, wPtr, workPtr);
    for (let i = 1; i <= 16; i++) {
      assert.equal(f32[(sPtr >>> 2) - i], SENT, "noise wrote before sum_chunk");
      assert.equal(f32[(wPtr >>> 2) - i], SENT, "noise wrote before wt_chunk");
    }
    for (let i = nLen; i < nLen + 16; i++) {
      assert.equal(f32[(sPtr >>> 2) + i], SENT, "noise wrote past sum_chunk");
      assert.equal(f32[(wPtr >>> 2) + i], SENT, "noise wrote past wt_chunk");
    }
    console.log("B1b + B2 raw WASM output buffer canary OOB checks: PASS");
  }

  // 3. Verify canVocode gate rejects every unsupported / mismatched config cleanly.
  const baseCfg = makeConfig();
  const backend = createSimdBackend([dummyLayer], { vocoderConfig: baseCfg });
  assert.ok(backend && backend.vocoderActive, "Expected B2 vocoder active on pulse_vocos 256/512");
  assert.equal(backend.canVocode(baseCfg), true);
  for (const bad of [
    makeConfig({ filter_pad: 2 }),
    makeConfig({ harmonic_mode: "cepstral" }),
    makeConfig({ harmonic_mode: "cepstral_phase" }),
    makeConfig({ harmonic_mode: "cepstral_phase_subband" }),
    makeConfig({ synth_fft: 512 }),
    makeConfig({ harmonic_conv_fft: 1024 }),
    makeConfig({ noise_fft: 512 }),
    makeConfig({ aperiodicity: [[4000, 0.5]] }),
    makeConfig({ vocos_band: [4, 24] }),
    makeConfig({ noise_cep: 16 }),
  ]) {
    assert.equal(backend.canVocode(bad), false, `Expected canVocode=false for ${JSON.stringify(bad)}`);
  }

  // 4. Isolated B2 vocoder parity across critical frame counts + extreme seam + full band [1,127] + noise_cep 1 & 128
  let minSnr = Infinity, worstAbs = 0, worstStftL1 = 0;
  const cases = [
    { name: "frames=1", cfg: baseCfg, frames: 1, mode: "normal", seed: 101 },
    { name: "frames=2", cfg: baseCfg, frames: 2, mode: "normal", seed: 102 },
    { name: "frames=7", cfg: baseCfg, frames: 7, mode: "normal", seed: 103 },
    { name: "frames=95 (CHUNK-1)", cfg: baseCfg, frames: 95, mode: "normal", seed: 104 },
    { name: "frames=96 (exact CHUNK)", cfg: baseCfg, frames: 96, mode: "normal", seed: 105 },
    { name: "frames=97 (CHUNK+1 seam)", cfg: baseCfg, frames: 97, mode: "normal", seed: 106 },
    { name: "frames=192 (2*CHUNK)", cfg: baseCfg, frames: 192, mode: "normal", seed: 107 },
    { name: "frames=300 (multi-chunk)", cfg: baseCfg, frames: 300, mode: "normal", seed: 108 },
    { name: "seam_extreme (loud->quiet @96)", cfg: baseCfg, frames: 140, mode: "seam_extreme", seed: 109 },
    { name: "pure_silence (frames=97)", cfg: baseCfg, frames: 97, mode: "silence", seed: 110 },
    { name: "alt_band_and_unaligned_cep30", cfg: makeConfig({ vocos_band: [4, 24], noise_cep: 30 }), frames: 105, mode: "normal", seed: 111 },
    { name: "full_band_1_127_cep1", cfg: makeConfig({ vocos_band: [1, 127], noise_cep: 1 }), frames: 98, mode: "normal", seed: 112 },
    { name: "max_cep_128", cfg: makeConfig({ vocos_band: [1, 5], noise_cep: 128 }), frames: 98, mode: "normal", seed: 113 },
  ];

  for (const tc of cases) {
    const b = tc.cfg === baseCfg ? backend : createSimdBackend([dummyLayer], { vocoderConfig: tc.cfg });
    assert.ok(b && b.canVocode(tc.cfg), `Backend failed for ${tc.name}`);
    const { h, g, f0, noise } = makeSyntheticInputs(tc.cfg, tc.frames, tc.seed, tc.mode);
    const ref = vocode(tc.cfg, h, g, f0, tc.frames, noise, 0);
    const pulses = pulseTrainRef(f0, tc.cfg.hop, tc.cfg.sample_rate, tc.cfg.harmonic_limit);
    const got = b.vocodeFilters(tc.cfg, h, g, pulses, noise, tc.frames);
    const stats = compareWaves(ref, got);
    const stftL1 = tc.frames >= 2 ? stftLogMagL1(ref, got) : 0;

    if (tc.mode === "silence") {
      assert.ok(stats.maxAbs <= 1e-6, `${tc.name} silence drift: maxAbs=${stats.maxAbs}`);
    } else {
      assert.ok(stats.snrDb >= 95.0, `${tc.name} isolated SNR too low: ${stats.snrDb.toFixed(2)} dB (maxAbs=${stats.maxAbs})`);
      assert.ok(stats.maxAbs <= 1e-4, `${tc.name} maxAbs too high: ${stats.maxAbs}`);
      assert.ok(stftL1 <= 1e-3, `${tc.name} STFT log-mag L1 too high: ${stftL1}`);
      if (stats.snrDb < minSnr) minSnr = stats.snrDb;
      if (stats.maxAbs > worstAbs) worstAbs = stats.maxAbs;
      if (stftL1 > worstStftL1) worstStftL1 = stftL1;
    }
    // Check EVERY 96-frame chunk seam (96, 192, 288) with strict SNR >= 95 dB (no maxAbs escape hatch!)
    if (tc.mode !== "silence") {
      for (let seam = 96; seam < tc.frames; seam += 96) {
        const seamStats = compareWaves(ref.subarray((seam - 1) * 256, (seam + 1) * 256), got.subarray((seam - 1) * 256, (seam + 1) * 256));
        assert.ok(seamStats.snrDb >= 95.0, `${tc.name} seam@${seam} SNR too low: ${seamStats.snrDb.toFixed(2)} dB`);
      }
      if (tc.mode === "seam_extreme") {
        // Also verify quiet region strictly after the -110 dB drop!
        const quietStats = compareWaves(ref.subarray(97 * 256), got.subarray(97 * 256));
        assert.ok(quietStats.snrDb >= 95.0, `seam_extreme quiet tail SNR too low: ${quietStats.snrDb.toFixed(2)} dB`);
      }
    }
  }
  console.log(`B2 isolated vocoder parity (13 edge/seam/silence/limit cases): PASS | minSNR=${minSnr.toFixed(2)} dB | maxAbs=${worstAbs.toExponential(2)} | maxStftLogL1=${worstStftL1.toExponential(2)}`);

  // 5. End-to-end TinyVoca: M1 caller-NaN preservation, L7 short-noise parity, AND real WASM vocode_harmonic_chunk OOB trap!
  //    Uses packaged GGUF when present, or a lightweight synthetic in-memory pulse_vocos TinyVoca on fresh clones.
  function makeSyntheticTinyVocaFile() {
    const c = 16, ffn = 32, heads = 2, vocab = 24;
    const cfg = {
      model: {
        sample_rate: 24000, hop: 256, channels: c, frame_channels: c, heads, frame_heads: heads,
        encoder_layers: 1, prosody_layers: 1, acoustic_layers: 1,
        max_tokens: 64, max_frames: 512, vocab_size: vocab, speakers: ["v0"],
        harmonic_mode: "pulse_vocos", synth_fft: 256, synth_hop: 64, harmonic_conv_fft: 512,
        harmonic_limit: 0.45, vocos_band: [8, 42], noise_fft: 256, noise_hop: 64, noise_cep: 32,
        filter_pad: 1, pitch_reference_hz: 150, f0_min: 60, f0_max: 500,
      },
      vocab: Object.fromEntries(Array.from({ length: vocab }, (_, i) => [i === 0 ? "<pad>" : i === 1 ? "<bos>" : i === 2 ? "<eos>" : i === 3 ? "<sp>" : `p${i}`, i])),
    };
    const r = seededRng(456);
    const tensors = {};
    const addT = (name, shape, scale = 0.05) => {
      const n = shape.reduce((a, b) => a * b, 1);
      const data = Float32Array.from({ length: n }, () => (r() * 2 - 1) * scale);
      tensors["model/" + name] = { shape, type: 0, data };
    };
    const addLin = (name, out, inp, scale = 0.05) => { addT(name + ".weight", [out, inp], scale); addT(name + ".bias", [out], 0.01); };
    const addNorm = (name, w) => {
      tensors["model/" + name + ".weight"] = { shape: [w], type: 0, data: new Float32Array(w).fill(1) };
      tensors["model/" + name + ".bias"] = { shape: [w], type: 0, data: new Float32Array(w) };
    };
    const addStack = (prefix) => {
      addNorm(`${prefix}.norm`, c);
      const b = `${prefix}.blocks.0`;
      addNorm(`${b}.norm1`, c); addLin(`${b}.attention.qkv`, 3 * c, c); addLin(`${b}.attention.out`, c, c);
      addNorm(`${b}.norm2`, c); addT(`${b}.depthwise.weight`, [c, 1, 5], 0.05); addT(`${b}.depthwise.bias`, [c], 0.01);
      addLin(`${b}.expand`, ffn, c); addLin(`${b}.project`, c, ffn);
    };
    addT("tokens.weight", [vocab, c]); addT("stress.weight", [3, c]);
    addT("voices.weight", [1, c]); addT("frame_voices.weight", [1, c]);
    addStack("encoder");
    addT("duration.conv1.weight", [c, c, 3]); addT("duration.conv1.bias", [c], 0.01); addNorm("duration.norm1", c);
    addT("duration.conv2.weight", [c, c, 3]); addT("duration.conv2.bias", [c], 0.01); addNorm("duration.norm2", c);
    addLin("duration.out", 2, c);
    tensors["model/duration.out.bias"].data[0] = 1.5;
    addLin("frame_position", c, 3);
    addStack("prosody_stack"); addLin("prosody_head", 3, c); addLin("prosody_projection", c, 3);
    addStack("acoustic_stack"); addLin("vocoder.harmonic", 541, c); addLin("vocoder.noise", 36, c);
    return { tensors, files: { "config.json": new TextEncoder().encode(JSON.stringify(cfg)) } };
  }

  const pkgModel = path.join(ROOT, "web/public/vocafr/assets/vocafr-standard.gguf");
  const gguf = fs.existsSync(pkgModel)
    ? (() => { const raw = fs.readFileSync(pkgModel); return readGGUF(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)); })()
    : makeSyntheticTinyVocaFile();
  const ids = [1, 10, 12, 15, 20, 2];
  const stress = [0, 0, 1, 0, 0, 0];

  // 5a. M1: Caller NaN in pitchShift or noise must NOT disable SIMD globally!
  {
    const tts = new TinyVoca(gguf);
    assert.equal(tts.simdActive, true);
    const badNoise = new Float32Array(256 * 500);
    badNoise[17] = NaN;
    const nanOut = tts.synthesize(ids, stress, { voice: 0, noise: badNoise });
    assert.ok(nanOut.audio.some((v) => Number.isNaN(v)), "NaN noise should propagate");
    assert.equal(tts.simdActive, true, "Caller NaN noise must NOT disable SIMD");
    assert.equal(isSimdReady(), true, "Global SIMD must remain enabled after caller NaN");

    // L7: short noise throws RangeError under BOTH SIMD and pure JS
    assert.throws(() => tts.synthesize(ids, stress, { voice: 0, noise: new Float32Array(10) }), RangeError);
    console.log("M1 caller-NaN SIMD preservation + L7 short-noise check: PASS");
  }

  // 5b. Real WASM OOB trap inside vocode_harmonic_chunk via WebAssembly.Instance wrapper (exercises simd.js catch block!)
  {
    const ttsNormal = new TinyVoca(gguf);
    const b2Out = ttsNormal.synthesize(ids, stress, { voice: 0, seed: 42 });

    const OrigInstance = WebAssembly.Instance;
    WebAssembly.Instance = function WrappedInstance(m, imp) {
      const real = new OrigInstance(m, imp);
      const origHarm = real.exports.vocode_harmonic_chunk;
      return {
        exports: {
          ...real.exports,
          // Trigger a real WebAssembly.RuntimeError OOB trap inside the actual WASM vocode_harmonic_chunk export!
          vocode_harmonic_chunk: (...args) => origHarm(0x7fffffff, ...args.slice(1)),
        },
      };
    };
    let ttsTrap;
    try {
      ttsTrap = new TinyVoca(gguf);
    } finally {
      WebAssembly.Instance = OrigInstance;
    }
    assert.equal(ttsTrap.simdActive, true);
    const recovered = ttsTrap.synthesize(ids, stress, { voice: 0, seed: 42 });
    assert.equal(ttsTrap.simdActive, false, "SIMD must be disabled after real WASM vocoder trap");
    assert.equal(isSimdReady(), false, "Global SIMD must be disabled after real WASM vocoder trap");
    const jsRef = ttsTrap.synthesize(ids, stress, { voice: 0, seed: 42 });
    assert.deepEqual(Array.from(recovered.audio), Array.from(jsRef.audio), "Recovered audio must be bit-identical to pure JS");
    const { snrDb } = compareWaves(jsRef.audio, b2Out.audio);
    assert.ok(snrDb >= 75.0, `Packaged model end-to-end B1b+B2 SNR too low: ${snrDb.toFixed(2)} dB`);

    _resetSimdForTests();
    await initSimd();
    console.log(`B2 real WASM OOB trap recovery + bit-exact JS replay: PASS (end-to-end SNR=${snrDb.toFixed(1)} dB)`);
  }

  console.log("ALL B1b + B2 WASM SIMD128 TESTS PASSED!");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
