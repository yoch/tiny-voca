#!/usr/bin/env node
/** Phase 0 — Bit-exact & DSP Parity Harness for VocaFR JS/WASM Runtimes.
 *
 * Usage:
 *   node js/test/parity.mjs --save-ref /path/to/ref.json
 *   node js/test/parity.mjs --check-ref /path/to/ref.json --mode exact
 *   node js/test/parity.mjs --check-ref /path/to/ref.json --mode dsp
 */
import fs from "fs";
import path from "path";
import crypto from "crypto";
import { fileURLToPath } from "url";
import * as tv from "../tiny-voca.js";
import { fromGGUF, normalizeFrenchForG2P } from "../g2p_fr.js";
import { initSimd, isSimdReady } from "../simd.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const MODELS = {
  standard: process.env.VOCAFR_STD_GGUF || path.join(ROOT, "web/public/vocafr/assets/vocafr-standard.gguf"),
  lite: process.env.VOCAFR_LITE_GGUF || path.join(ROOT, "web/public/vocafr/assets/vocafr-lite.gguf"),
  packaged: path.join(ROOT, "web/public/vocafr/assets/vocafr-standard.gguf"),
};

const TTS_CASES = [
  { id: "short_oui", edition: "standard", voice: "camille", speed: 1.0, seed: 0, text: "Oui." },
  { id: "std_camille", edition: "standard", voice: "camille", speed: 1.0, seed: 0, text: "Bonjour, je m'appelle Camille et je présente la nouvelle synthèse vocale française." },
  { id: "std_bruno_boundary", edition: "standard", voice: "bruno", speed: 1.942707204270637, seed: 0, text: "Bonjour, comment allez-vous ?" },
  { id: "pkg_bruno_boundary", edition: "packaged", voice: "bruno", speed: 1.942707204270637, seed: 0, text: "Bonjour, comment allez-vous ?" },
  { id: "std_bruno_116", edition: "standard", voice: "bruno", speed: 1.0, seed: 7, text: "Le train part à quatorze heures quarante-deux au vingt-cinq rue Victor Hugo, et un gentil enfant attend près du quai." },
  { id: "std_david_low", edition: "standard", voice: "david", speed: 0.9, seed: 3, text: "Quinze heures après le départ, le voilier aperçoit enfin la côte sous un ciel très clair." },
  { id: "std_thomas_q", edition: "standard", voice: "thomas", speed: 1.0, seed: 11, text: "Qui plus est, cette phrase est tout à fait naturelle et fluide à l'écoute !" },
  { id: "std_claire_date", edition: "standard", voice: "claire", speed: 1.05, seed: 2, text: "Le rendez-vous aura lieu le 21 août à 18h20 et une navette attend devant le grand hall." },
  { id: "std_sophie_long", edition: "standard", voice: "sophie", speed: 1.0, seed: 5, text: "Malgré le vent froid qui soufflait depuis le matin sur les hauteurs de la ville, les six héros et les huit hiboux observaient tranquillement la vallée silencieuse." },
  { id: "lite_camille", edition: "lite", voice: "camille", speed: 1.0, seed: 0, text: "Bonjour, je m'appelle Camille et je présente la nouvelle synthèse vocale française." },
  { id: "lite_bruno", edition: "lite", voice: "bruno", speed: 1.0, seed: 4, text: "Le rendez-vous aura lieu le 21 août à 18h20 et une navette attend devant le grand hall." },
  { id: "lite_david", edition: "lite", voice: "david", speed: 0.95, seed: 1, text: "Qui plus est, cette phrase est tout à fait naturelle et fluide à l'écoute !" },
  { id: "lite_sophie_short", edition: "lite", voice: "sophie", speed: 1.15, seed: 9, text: "Merci." },
];

function collectG2pFixtureTexts() {
  const files = [
    "tests/french_phoneme_benchmark.json",
    "tests/french_g2p_v52_probe.json",
    "tests/french_liaison_exhaustive.json",
  ];
  const seen = new Set();
  const out = [];
  for (const rel of files) {
    const p = path.join(ROOT, rel);
    if (!fs.existsSync(p)) continue;
    const d = JSON.parse(fs.readFileSync(p, "utf8"));
    const arr = Array.isArray(d) ? d : (d.cases || []);
    for (const item of arr) {
      const t = typeof item === "string" ? item : item.text;
      if (t && !seen.has(t)) { seen.add(t); out.push(t); }
    }
  }
  return out;
}

const shaBuf = (ab) => crypto.createHash("sha256").update(Buffer.from(ab.buffer, ab.byteOffset, ab.byteLength)).digest("hex");

function computeSnapshot(requireSimd = false) {
  const g2pTexts = collectG2pFixtureTexts();
  const snap = { models: {}, g2pCount: g2pTexts.length, g2p: {}, tts: {} };
  const loaded = {};

  for (const [ed, p] of Object.entries(MODELS)) {
    const buf = fs.readFileSync(p);
    snap.models[ed] = { path: path.basename(p), bytes: buf.length, sha256: crypto.createHash("sha256").update(buf).digest("hex") };
    const file = tv.readGGUF(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
    const g2p = fromGGUF(file);
    const tts = new tv.TinyVoca(file);
    if (requireSimd && !tts.simdActive) throw new Error(`Expected simdActive=true after loading ${ed}`);
    loaded[ed] = { g2p, tts };

    const g2pHashes = [];
    const logitHashes = [];
    for (let i = 0; i < g2pTexts.length; i++) {
      const r = g2p.phonemize(g2pTexts[i]);
      g2pHashes.push(r.ids.join(",") + "|" + Array.from(r.stress).join(","));
      if (i < 16 && typeof g2p.forwardLogits === "function") {
        const ids = g2p.encodeChars(normalizeFrenchForG2P(g2pTexts[i]));
        const lg = g2p.forwardLogits(ids);
        if (lg && lg.byteLength) logitHashes.push(shaBuf(lg));
      }
    }
    snap.g2p[ed] = {
      allDecodedSha: crypto.createHash("sha256").update(g2pHashes.join("\n")).digest("hex"),
      sampleLogitsSha: logitHashes,
      decoded: g2pHashes,
    };
  }

  for (const tc of TTS_CASES) {
    const { g2p, tts } = loaded[tc.edition];
    const ph = g2p.phonemize(tc.text);
    const res = tts.synthesize(ph.ids, ph.stress, { voice: tc.voice, speed: tc.speed, seed: tc.seed });
    if (requireSimd && !tts.simdActive) throw new Error(`SIMD dropped/trapped during TTS case ${tc.id}`);
    snap.tts[tc.id] = {
      nSamples: res.audio.length,
      durations: Array.from(res.durations),
      f0Sha: shaBuf(res.f0),
      audioSha: shaBuf(res.audio),
      // Store compact Float32 binary base64 only when saving ref? Actually 12 cases ~550k samples = 2.2 MB binary!
      // Store in sidecar .bin for fast exact/SNR comparison!
      _audio: res.audio,
      _f0: res.f0,
    };
  }
  return snap;
}

function saveRef(refPath) {
  const snap = computeSnapshot();
  const binPath = refPath + ".bin";
  const chunks = [];
  let byteOff = 0;
  for (const [id, rec] of Object.entries(snap.tts)) {
    const aBuf = Buffer.from(rec._audio.buffer, rec._audio.byteOffset, rec._audio.byteLength);
    const fBuf = Buffer.from(rec._f0.buffer, rec._f0.byteOffset, rec._f0.byteLength);
    rec.audioOff = byteOff; rec.audioBytes = aBuf.length; byteOff += aBuf.length;
    rec.f0Off = byteOff; rec.f0Bytes = fBuf.length; byteOff += fBuf.length;
    chunks.push(aBuf, fBuf);
    delete rec._audio; delete rec._f0;
  }
  fs.mkdirSync(path.dirname(refPath), { recursive: true });
  fs.writeFileSync(binPath, Buffer.concat(chunks));
  fs.writeFileSync(refPath, JSON.stringify(snap, null, 2));
  console.log(`SAVED REFERENCE: ${refPath} + ${binPath} (${(byteOff / 1e6).toFixed(2)} MB audio/f0, ${snap.g2pCount} G2P sents, ${TTS_CASES.length} TTS cases)`);
}

function compareFloatArrays(ref, got) {
  let maxAbs = 0, sigSq = 0, errSq = 0, worstWin = 0, nonFinite = 0;
  for (let i = 0; i < ref.length; i++) {
    const r = ref[i], g = got[i];
    if (!Number.isFinite(r) || !Number.isFinite(g)) {
      nonFinite++;
      maxAbs = Infinity;
      errSq = Infinity;
      continue;
    }
    const d = Math.abs(r - g);
    if (d > maxAbs) maxAbs = d;
    sigSq += r * r;
    errSq += d * d;
  }
  for (let s = 0; s + 256 <= ref.length; s += 128) {
    let wMax = 0;
    for (let j = 0; j < 256; j++) {
      const r = ref[s + j], g = got[s + j];
      if (!Number.isFinite(r) || !Number.isFinite(g)) { wMax = Infinity; break; }
      const d = Math.abs(r - g);
      if (d > wMax) wMax = d;
    }
    if (wMax > worstWin) worstWin = wMax;
  }
  const snr = nonFinite > 0 ? -Infinity : (errSq === 0 ? Infinity : 10 * Math.log10(Math.max(sigSq, 1e-18) / errSq));
  return { maxAbs, snr, worstWin, nonFinite };
}

function checkRef(refPath, mode, useSimd) {
  const ref = JSON.parse(fs.readFileSync(refPath, "utf8"));
  const bin = fs.readFileSync(refPath + ".bin");
  const cur = computeSnapshot(useSimd);
  let fails = 0;

  console.log(`BACKEND: simd=${useSimd ? isSimdReady() : false} | mode=${mode}`);
  for (const ed of Object.keys(MODELS)) {
    if (ref.models[ed].sha256 !== cur.models[ed].sha256) {
      console.error(`MODEL HASH MISMATCH for ${ed}!`);
      fails++;
    }
    let g2pDiffs = 0;
    for (let i = 0; i < ref.g2p[ed].decoded.length; i++) {
      if (ref.g2p[ed].decoded[i] !== cur.g2p[ed].decoded[i]) g2pDiffs++;
    }
    const logitExact = ref.g2p[ed].sampleLogitsSha.length === 16 && JSON.stringify(ref.g2p[ed].sampleLogitsSha) === JSON.stringify(cur.g2p[ed].sampleLogitsSha);
    console.log(`[G2P ${ed.padEnd(8)}] decoded_diffs=${g2pDiffs}/${ref.g2pCount} | sample_logits_bitexact=${logitExact} (${cur.g2p[ed].sampleLogitsSha.length}/16)`);
    if (g2pDiffs > 0 || !logitExact) fails++;
  }

  let minSnr = Infinity, globalMaxAbs = 0, maxF0Hz = 0, worstWindow = 0;
  for (const tc of TTS_CASES) {
    const r = ref.tts[tc.id], c = cur.tts[tc.id];
    const durOk = JSON.stringify(r.durations) === JSON.stringify(c.durations);
    const f0Exact = r.f0Sha === c.f0Sha;
    const audExact = r.audioSha === c.audioSha;
    const refA = new Float32Array(bin.buffer, bin.byteOffset + r.audioOff, r.audioBytes / 4);
    const refF = new Float32Array(bin.buffer, bin.byteOffset + r.f0Off, r.f0Bytes / 4);
    const aStats = r.nSamples === c.nSamples ? compareFloatArrays(refA, c._audio) : { maxAbs: Infinity, snr: -Infinity, worstWin: Infinity, nonFinite: 1 };
    const fStats = refF.length === c._f0.length ? compareFloatArrays(refF, c._f0) : { maxAbs: Infinity, snr: -Infinity, worstWin: Infinity, nonFinite: 1 };
    minSnr = Math.min(minSnr, aStats.snr);
    globalMaxAbs = Math.max(globalMaxAbs, aStats.maxAbs);
    maxF0Hz = Math.max(maxF0Hz, fStats.maxAbs);
    worstWindow = Math.max(worstWindow, aStats.worstWin);
    const finiteOk = aStats.nonFinite === 0 && fStats.nonFinite === 0;
    const ok = mode === "exact"
      ? (durOk && f0Exact && audExact && finiteOk)
      : mode === "simd"
        ? (durOk && finiteOk && fStats.maxAbs <= 0.05 && aStats.snr >= 60)
        : (durOk && f0Exact && finiteOk && aStats.maxAbs <= 1e-6 && aStats.snr >= 120);
    if (!ok) fails++;
    console.log(
      `[TTS ${tc.id.padEnd(20)}] dur=${durOk ? "OK" : "FAIL"} f0=${f0Exact ? "BIT" : fStats.maxAbs.toExponential(1) + "Hz"} ` +
      `audio=${audExact ? "BIT-EXACT" : `max=${aStats.maxAbs.toExponential(2)} win=${aStats.worstWin.toExponential(2)} snr=${aStats.snr.toFixed(1)}dB`} -> ${ok ? "PASS" : "FAIL"}`
    );
  }
  console.log(`\nPARITY MODE=${mode}: ${fails === 0 ? "PASS" : `FAIL (${fails})`} | minSNR=${minSnr === Infinity ? "INF (bit-exact)" : minSnr.toFixed(1) + " dB"} | maxAbs=${globalMaxAbs.toExponential(2)} | maxF0=${maxF0Hz.toExponential(2)}Hz | worstWin=${worstWindow.toExponential(2)}`);
  if (fails > 0) process.exit(1);
}

const args = process.argv.slice(2);
const saveIdx = args.indexOf("--save-ref");
const checkIdx = args.indexOf("--check-ref");
const modeIdx = args.indexOf("--mode");
const useSimd = args.includes("--simd");
const mode = modeIdx >= 0 ? args[modeIdx + 1] : "exact";
if (useSimd) {
  const ok = await initSimd();
  if (!ok) { console.error("initSimd() returned false under --simd!"); process.exit(1); }
}
if (saveIdx >= 0) saveRef(args[saveIdx + 1]);
else if (checkIdx >= 0) checkRef(args[checkIdx + 1], mode, useSimd);
else { console.error("Usage: parity.mjs --save-ref <file> | --check-ref <file> [--mode exact|dsp|simd] [--simd]"); process.exit(2); }
