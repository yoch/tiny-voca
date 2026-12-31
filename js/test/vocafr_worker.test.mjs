#!/usr/bin/env node
/**
 * Unit tests (simulated/mock weights) for:
 *  - Point 1 (JS): TinyVoca.synthesize preserves per-voice voice_speeds (Bruno 1.16)
 *                  identically whether spPauseThreshold is omitted or 0.5.
 *  - Point 2 (Worker): fitSentenceFr splits 501-symbol indivisible words cleanly without loss,
 *                      and workers emit an explicit `{ type: "error" }` on truly unsplitable tokens.
 *  - Point 3 (Worker): worker_vocafr.js and js/worker_fr.js unify peak limiting before WAV
 *                      conversion so playback (`sentence`) and export (`done`) match bit-for-bit
 *                      (peaks 0.50 & 1.20 -> 0.50 & 0.99 in BOTH outputs, never 0.4125).
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { TinyVoca } from "../tiny-voca.js";
import {
  appendSilence,
  finishedFr,
  fitSentenceFr,
  interSentencePauseSamples,
  NothingToPronounce,
  prepareFrenchStructure,
  sentencesFr,
  synthesizeSplitFr,
} from "../g2p_fr.js";
import { wav } from "../text.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

const peakOf = (samples) => {
  let m = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > m) m = a;
  }
  return m;
};

// Decode 16-bit signed PCM samples from an encoded WAV ArrayBuffer
function decodeWavPcm16(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  assert.equal(String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3)), "RIFF");
  assert.equal(String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11)), "WAVE");
  const dataBytes = view.getUint32(40, true);
  const out = new Float32Array(dataBytes / 2);
  for (let i = 0; i < out.length; i++) out[i] = view.getInt16(44 + 2 * i, true) / 32767;
  return out;
}

// Extract and run `speak` from either web/public/vocafr/worker_vocafr.js or js/worker_fr.js
function buildWorkerSpeak(relPath, { voca, phonemizer }) {
  const src = fs.readFileSync(path.join(ROOT, relPath), "utf8");
  const isVocafr = relPath.includes("worker_vocafr.js");
  const take = (re) => {
    const m = src.match(re);
    if (!m) throw new Error(`Missing pattern ${re} in ${relPath}`);
    return m[0];
  };
  const parts = [
    take(/const PEAK = .*;/),
    take(/function limitPeak\(samples\) \{[\s\S]*?\n\}/),
  ];
  if (isVocafr) {
    parts.push("let activeRequestId = 0;");
    parts.push("const yieldTick = () => Promise.resolve();");
    parts.push(take(/function padF0\([\s\S]*?\n\}/));
  } else {
    parts.push(take(/const FRENCH_ONLY = .*;/));
    parts.push("let loadPromise = null;");
  }
  parts.push(take(/async function speak\(\{[\s\S]*?\n\}/));
  parts.push(`return async (data) => {
    try {
      await speak(data);
    } catch (error) {
      postMessage({ type: "error", id: data.id, message: String((error && error.message) || error) });
    }
  };`);

  const messages = [];
  const postMessage = (msg, transfer = []) => {
    messages.push(structuredClone(msg, { transfer }));
  };

  const fn = new Function(
    "voca",
    "phonemizer",
    "postMessage",
    "appendSilence",
    "finishedFr",
    "fitSentenceFr",
    "interSentencePauseSamples",
    "NothingToPronounce",
    "prepareFrenchStructure",
    "sentencesFr",
    "synthesizeSplitFr",
    parts.join("\n"),
  );
  const runSpeak = fn(
    voca,
    phonemizer,
    postMessage,
    appendSilence,
    finishedFr,
    fitSentenceFr,
    interSentencePauseSamples,
    NothingToPronounce,
    prepareFrenchStructure,
    sentencesFr,
    synthesizeSplitFr,
  );
  return { runSpeak, messages };
}

// =========================================================================
// TEST 1 (Point 3): Unified gain across playback (`sentence`) and export (`done` + WAV)
// =========================================================================
for (const workerPath of ["web/public/vocafr/worker_vocafr.js", "js/worker_fr.js"]) {
  let callIdx = 0;
  const peaks = [0.5, 1.2];
  const segLen = 480;
  const mockVoca = {
    config: { max_tokens: 512, sample_rate: 24000, hop: 256 },
    voices: ["claire", "bruno"],
    simdActive: false,
    synthesize(_ids, _stress, _opts) {
      const amp = peaks[callIdx++ % peaks.length];
      const audio = new Float32Array(segLen);
      for (let i = 0; i < segLen; i++) audio[i] = amp * Math.sin((i + 1) * 0.2);
      // Guarantee exact target peak at sample 0
      audio[0] = amp;
      return { audio, durations: new Int32Array([2]), f0: new Float32Array([150, 150]) };
    },
  };
  const mockG2p = {
    config: { max_chars: 512 },
    phonemizeNormalized(norm) {
      return { symbols: ["<bos>", "a", "<eos>"], ids: [1, 10, 2], stress: [0, 1, 0], unknown: [], text: norm };
    },
  };

  const { runSpeak, messages } = buildWorkerSpeak(workerPath, { voca: mockVoca, phonemizer: mockG2p });
  await runSpeak({ id: 42, text: "Première phrase. Deuxième phrase.", voice: "bruno", speed: 1.0 });

  const sentences = messages.filter((m) => m.type === "sentence");
  const done = messages.find((m) => m.type === "done");
  assert.equal(sentences.length, 2, `${workerPath}: expected 2 sentence messages`);
  assert.ok(done, `${workerPath}: expected done message`);

  const p0Heard = peakOf(sentences[0].audio);
  const p1Heard = peakOf(sentences[1].audio);
  assert.ok(Math.abs(p0Heard - 0.5) < 1e-6, `${workerPath}: heard seg0 peak must be 0.50, got ${p0Heard}`);
  assert.ok(Math.abs(p1Heard - 0.99) < 1e-6, `${workerPath}: heard seg1 peak must be 0.99, got ${p1Heard}`);

  // Concat of heard segments must be bit-exact with done.audio (zero 0.4125 ducking!)
  const n0 = sentences[0].audio.length;
  const n1 = sentences[1].audio.length;
  assert.equal(done.audio.length, n0 + n1, `${workerPath}: done length must equal sum of sentence lengths`);
  const p0Export = peakOf(done.audio.subarray(0, n0));
  const p1Export = peakOf(done.audio.subarray(n0));
  assert.ok(Math.abs(p0Export - 0.5) < 1e-6, `${workerPath}: export seg0 peak must stay 0.50 (not 0.4125), got ${p0Export}`);
  assert.ok(Math.abs(p1Export - 0.99) < 1e-6, `${workerPath}: export seg1 peak must be 0.99, got ${p1Export}`);

  let maxDiff = 0;
  for (let i = 0; i < n0; i++) maxDiff = Math.max(maxDiff, Math.abs(done.audio[i] - sentences[0].audio[i]));
  for (let i = 0; i < n1; i++) maxDiff = Math.max(maxDiff, Math.abs(done.audio[n0 + i] - sentences[1].audio[i]));
  assert.equal(maxDiff, 0, `${workerPath}: playback and export must be bit-identical`);

  // Round-trip through 16-bit PCM WAV encoder (js/text.js wav() matches vocafr.js encodeWav())
  const pcm = decodeWavPcm16(wav(done.audio, 24000));
  assert.ok(Math.abs(peakOf(pcm.subarray(0, n0)) - 0.5) < 1e-4, `${workerPath}: WAV seg0 peak must be ~0.50`);
  assert.ok(Math.abs(peakOf(pcm.subarray(n0)) - 0.99) < 1e-4, `${workerPath}: WAV seg1 peak must be ~0.99`);
}

// =========================================================================
// TEST 2 (Point 2 in Workers): 501-symbol word splits without loss; unsplitable 1-char errors explicitly
// =========================================================================
for (const workerPath of ["web/public/vocafr/worker_vocafr.js", "js/worker_fr.js"]) {
  const synthCalls = [];
  const mockVoca = {
    config: { max_tokens: 512, sample_rate: 24000, hop: 256 },
    voices: ["camille"],
    simdActive: false,
    synthesize(ids) {
      synthCalls.push(ids.length);
      return { audio: new Float32Array(128).fill(0.25), durations: new Int32Array(ids.length).fill(1), f0: new Float32Array([180]) };
    },
  };
  const mock501 = {
    config: { max_chars: 512 },
    phonemizeNormalized(norm) {
      const n = norm.length >= 200 ? 499 : Math.max(1, norm.length * 2);
      return {
        symbols: ["<bos>", ...Array(n).fill("a"), "<eos>"],
        ids: [1, ...Array(n).fill(10), 2],
        stress: [0, ...Array(n).fill(0), 0],
        unknown: [],
      };
    },
  };
  const { runSpeak, messages } = buildWorkerSpeak(workerPath, { voca: mockVoca, phonemizer: mock501 });
  await runSpeak({ id: 7, text: "a".repeat(250), voice: "camille", speed: 1.0 });
  assert.equal(synthCalls.length, 2, `${workerPath}: 501-symbol indivisible word must split into 2 synthesized chunks`);
  assert.ok(messages.some((m) => m.type === "done"), `${workerPath}: expected done after splitting 501-symbol word`);

  // Truly unsplitable 1-char token still returning 501 symbols -> must post explicit error (not drop silently!)
  const mockAlways501 = {
    config: { max_chars: 512 },
    phonemizeNormalized() {
      return {
        symbols: ["<bos>", ...Array(499).fill("a"), "<eos>"],
        ids: [1, ...Array(499).fill(10), 2],
        stress: [0, ...Array(499).fill(0), 0],
        unknown: [],
      };
    },
  };
  const { runSpeak: runErr, messages: errMsgs } = buildWorkerSpeak(workerPath, { voca: mockVoca, phonemizer: mockAlways501 });
  await runErr({ id: 8, text: "a", voice: "camille", speed: 1.0 });
  const err = errMsgs.find((m) => m.type === "error");
  assert.ok(err, `${workerPath}: unsplitable over-budget token must post error`);
  assert.match(err.message, /501 > 500/, `${workerPath}: error message must report exact budget overrun, got '${err.message}'`);

  // A1 multi-sentence root silent drop: "Bonjour. Salut. Merci." failing on "Salut." MUST post error!
  const mockDropSalut = {
    config: { max_chars: 512 },
    phonemizeNormalized(norm) {
      if (norm === "Salut.") throw new Error("the text has nothing to pronounce");
      if (!/[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]/.test(norm)) throw new Error("the text has nothing to pronounce");
      return { symbols: ["<bos>", "a", "<eos>"], ids: [1, 10, 2], stress: [0, 1, 0], unknown: [] };
    },
  };
  const { runSpeak: runDrop, messages: dropMsgs } = buildWorkerSpeak(workerPath, { voca: mockVoca, phonemizer: mockDropSalut });
  await runDrop({ id: 9, text: "Bonjour. Salut. Merci.", voice: "camille", speed: 1.0 });
  const dropErr = dropMsgs.find((m) => m.type === "error");
  assert.ok(dropErr, `${workerPath}: pronounceable sentence failing at root must post error`);
  assert.match(dropErr.message, /Salut\./, `${workerPath}: error must name failed sentence, got '${dropErr.message}'`);
  assert.ok(!dropMsgs.some((m) => m.type === "done"), `${workerPath}: must NOT emit done after silent sentence drop`);

  // Legitimate non-pronounceable sentences (CJK before French) still succeed cleanly
  const { runSpeak: runLegit, messages: legitMsgs } = buildWorkerSpeak(workerPath, { voca: mockVoca, phonemizer: mockDropSalut });
  await runLegit({ id: 10, text: "こんにちは. Bonjour. Merci.", voice: "camille", speed: 1.0 });
  assert.equal(legitMsgs.filter((m) => m.type === "sentence").length, 2, `${workerPath}: only the 2 French sentences should be spoken`);
  assert.ok(legitMsgs.some((m) => m.type === "done"), `${workerPath}: multi-sentence with emoji/CJK must complete`);
}

// =========================================================================
// TEST 3 (Point 1 in JS): TinyVoca.synthesize preserves Bruno voice_speeds=1.16
//                         identically for omitted vs 0.5 spPauseThreshold
// =========================================================================
{
  const C = 16, F = 32, V = 60, S = 6;
  const vocab = { "<pad>": 0, "<bos>": 1, "<eos>": 2, "<sp>": 3, ",": 4, ".": 5, "a": 6, "b": 7 };
  for (let i = 8; i < V; i++) vocab[`p${i}`] = i;
  const cfg = {
    model: {
      vocab_size: V,
      channels: C,
      heads: 2,
      feedforward: F,
      kernel: 3,
      encoder_layers: 1,
      prosody_layers: 1,
      acoustic_layers: 1,
      speakers: ["claire", "camille", "sophie", "thomas", "david", "bruno"],
      voice_speeds: [1.0, 1.0, 1.0, 1.0, 1.0, 1.16],
      max_tokens: 64,
      max_frames: 512,
      sample_rate: 24000,
      hop: 256,
      synth_fft: 256,
      synth_hop: 128,
      noise_fft: 256,
      noise_hop: 64,
      filter_pad: 1,
      cep_causal: 8,
      cep_anti: 4,
      noise_cep: 8,
      harmonic_limit: 0.45,
      pitch_reference_hz: 150,
      f0_min: 50,
      f0_max: 600,
      norm_type: "layernorm",
      rope_layout: "half",
    },
    vocab,
  };
  let seed = 12345;
  const rand = (n, scale = 0.05) => {
    const arr = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      arr[i] = ((seed / 4294967296) * 2 - 1) * scale;
    }
    return arr;
  };
  const tensors = {};
  const addT = (name, shape, data = null) => {
    const total = shape.reduce((a, b) => a * b, 1);
    tensors["model/" + name] = { shape, type: 0, data: data || rand(total) };
  };
  const addNorm = (p, dim) => { addT(p + ".weight", [dim], new Float32Array(dim).fill(1)); addT(p + ".bias", [dim], new Float32Array(dim)); };
  const addLin = (p, o, i) => { addT(p + ".weight", [o, i]); addT(p + ".bias", [o], new Float32Array(o)); };
  const addConv = (p, o, i, k) => { addT(p + ".weight", [o, i, k]); addT(p + ".bias", [o], new Float32Array(o)); };
  const addStack = (name, layers) => {
    addNorm(name + ".norm", C);
    for (let i = 0; i < layers; i++) {
      const p = `${name}.blocks.${i}.`;
      addNorm(p + "norm1", C);
      addLin(p + "attention.qkv", 3 * C, C);
      addLin(p + "attention.out", C, C);
      addNorm(p + "norm2", C);
      addConv(p + "depthwise", C, 1, 3);
      addLin(p + "expand", F, C);
      addLin(p + "project", C, F);
    }
  };
  addT("tokens.weight", [V, C]);
  addT("stress.weight", [3, C]);
  addT("voices.weight", [S, C]);
  addT("frame_voices.weight", [S, C]);
  addStack("encoder", 1);
  addConv("duration.conv1", C, C, 3); addNorm("duration.norm1", C);
  addConv("duration.conv2", C, C, 3); addNorm("duration.norm2", C);
  addLin("duration.out", 2, C);
  tensors["model/duration.out.bias"].data[0] = 2.5; // realistic ~11 frames/token
  addLin("frame_position", C, 3);
  addStack("prosody_stack", 1);
  addLin("prosody_head", 3, C);
  addLin("prosody_projection", C, 3);
  addStack("acoustic_stack", 1);
  addLin("vocoder.harmonic", 8 + 4 + 2, C);
  addLin("vocoder.noise", 8 + 4, C);

  const file = { meta: {}, tensors, files: { "config.json": new TextEncoder().encode(JSON.stringify(cfg)) } };
  const voca = new TinyVoca(file);
  const cfgFlat = JSON.parse(JSON.stringify(cfg));
  delete cfgFlat.model.voice_speeds;
  const vocaFlat = new TinyVoca({ meta: {}, tensors, files: { "config.json": new TextEncoder().encode(JSON.stringify(cfgFlat)) } });

  const ids = [1, 6, 7, 3, 6, 7, 5, 2];
  const stress = [0, 1, 0, 0, 1, 0, 0, 0];

  // Bruno's 1.16 speed genuinely shortens durations in JS
  const brunoScaled = voca.synthesize(ids, stress, { voice: "bruno", speed: 1.0, seed: 5 });
  const brunoFlat = vocaFlat.synthesize(ids, stress, { voice: "bruno", speed: 1.0, seed: 5 });
  const sum = (arr) => arr.reduce((a, b) => a + b, 0);
  assert.ok(sum(brunoScaled.durations) < sum(brunoFlat.durations), "JS Bruno voice_speeds=1.16 must shorten durations");

  // Omitted vs explicit spPauseThreshold=0.5 must be bit-exact for every voice (including Bruno)
  for (const voice of cfg.model.speakers) {
    for (const spd of [0.25, 1.0, 4.0]) {
      const rOmit = voca.synthesize(ids, stress, { voice, speed: spd, seed: 5 });
      const r05 = voca.synthesize(ids, stress, { voice, speed: spd, spPauseThreshold: 0.5, seed: 5 });
      assert.deepEqual(Array.from(rOmit.durations), Array.from(r05.durations), `JS durations mismatch for ${voice} speed=${spd}`);
      assert.equal(rOmit.audio.length, r05.audio.length);
      for (let i = 0; i < rOmit.audio.length; i++) {
        assert.equal(rOmit.audio[i], r05.audio[i], `JS audio mismatch at ${i} for ${voice} speed=${spd}`);
      }
    }
  }
  // Boundary thresholds 0.0 and 1.0 succeed cleanly
  const r0 = voca.synthesize(ids, stress, { voice: "bruno", spPauseThreshold: 0, seed: 5 });
  const r1 = voca.synthesize(ids, stress, { voice: "bruno", spPauseThreshold: 1, seed: 5 });
  assert.equal(r1.durations[3], 0, "spPauseThreshold=1 must suppress <sp>");
  assert.ok(r0.durations[3] >= 1, "spPauseThreshold=0 must keep <sp>");

  // Invalid thresholds (NaN, +/-Inf, <0, >1) and out-of-range speeds must throw RangeError
  for (const badThr of [NaN, Infinity, -Infinity, -0.01, 1.01]) {
    assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", spPauseThreshold: badThr }), RangeError);
  }
  for (const badSpd of [NaN, Infinity, -Infinity, 0.24, 4.01, 0, -1]) {
    assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", speed: badSpd }), RangeError);
  }
  for (const badPr of [NaN, Infinity, -0.1, 3.1]) {
    assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", pitchRange: badPr }), RangeError);
  }
  assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", pitchShift: NaN }), RangeError);

  // A2: Booleans, null, and empty strings MUST be rejected BEFORE Number() coercion!
  for (const badType of [false, true, null, "", "   "]) {
    assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", spPauseThreshold: badType }), TypeError);
    assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", speed: badType }), TypeError);
    assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", pitchRange: badType }), TypeError);
    assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", pitchShift: badType }), TypeError);
    assert.throws(() => voca.synthesize(ids, stress, { voice: "bruno", seed: badType }), TypeError);
  }
  for (const badVoice of [false, true, null]) {
    assert.throws(() => voca.synthesize(ids, stress, { voice: badVoice }), TypeError);
  }
  // Intentional numeric string compatibility (e.g. HTML range input value "1.0") still works
  const rStr = voca.synthesize(ids, stress, { voice: "bruno", speed: "1.0", spPauseThreshold: "0.5", seed: 5 });
  assert.ok(rStr.audio.length > 0);
}

console.log("ALL VOCAFR WORKER GAIN, OVER-BUDGET SPLIT & JS VOICE_SPEEDS TESTS PASSED!");
