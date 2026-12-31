#!/usr/bin/env node
/** Phase 0 — Reproducible Cold-Load + Warm-Throughput + First-Sentence Latency Benchmark. */
import fs from "fs";
import path from "path";
import { performance } from "perf_hooks";
import { fileURLToPath } from "url";
import * as tv from "../tiny-voca.js";
import { fromGGUF } from "../g2p_fr.js";
import { initSimd, isSimdReady } from "../simd.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const modelArgIdx = process.argv.indexOf("--model");
const MODELS = modelArgIdx !== -1 && process.argv[modelArgIdx + 1]
  ? [["Custom", path.resolve(process.argv[modelArgIdx + 1])]]
  : [
      ["Standard 6v", process.env.VOCAFR_STD_GGUF || path.join(ROOT, "web/public/vocafr/assets/vocafr-standard.gguf")],
      ["Lite 4v", process.env.VOCAFR_LITE_GGUF || path.join(ROOT, "web/public/vocafr/assets/vocafr-lite.gguf")],
    ].filter(([, p]) => fs.existsSync(p));
if (!MODELS.length) {
  console.error("No GGUF models found. Pass --model <path> or set VOCAFR_STD_GGUF / VOCAFR_LITE_GGUF.");
  process.exit(1);
}
const SENTS = [
  "Bonjour, je m'appelle Camille et je présente la nouvelle synthèse vocale française.",
  "Le train part à quatorze heures quarante-deux au vingt-cinq rue Victor Hugo, et un gentil enfant attend près du quai.",
  "Quinze heures après le départ, le voilier aperçoit enfin la côte sous un ciel très clair.",
  "Qui plus est, cette phrase est tout à fait naturelle et fluide à l'écoute !",
  "Le rendez-vous aura lieu le 21 août à 18h20 et une navette attend devant le grand hall.",
];

const pct = (arr, q) => {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))];
};

const useSimd = process.argv.includes("--simd");
if (useSimd) {
  const ok = await initSimd();
  if (!ok) { console.error("initSimd() failed under --simd"); process.exit(1); }
}

console.log(`Node ${process.version} | arch=${process.arch} | platform=${process.platform} | simd=${useSimd && isSimdReady()}`);
for (const [label, p] of MODELS) {
  const buf = fs.readFileSync(p);
  const tLoad0 = performance.now();
  const file = tv.readGGUF(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const g2p = fromGGUF(file);
  const tts = new tv.TinyVoca(file);
  if (useSimd && !tts.simdActive) throw new Error(`Expected simdActive=true for ${label}`);
  const tLoad = performance.now() - tLoad0;

  // Measure true cold first-sentence latency right after load, then warm up JIT
  const tFirst0 = performance.now();
  const ph0 = g2p.phonemize(SENTS[0]);
  tts.synthesize(ph0.ids, ph0.stress, { voice: 0, seed: 0 });
  const firstSentMs = performance.now() - tFirst0;

  for (let i = 0; i < 2; i++) {
    const ph = g2p.phonemize(SENTS[0]);
    tts.synthesize(ph.ids, ph.stress, { voice: 0, seed: 0 });
  }

  const before = Object.fromEntries(Object.entries(tv.spent || {}));
  let totAudio = 0, totG2p = 0, totSyn = 0;
  const sentMs = [];
  for (let r = 0; r < 3; r++) {
    for (const s of SENTS) {
      const t0 = performance.now();
      const ph = g2p.phonemize(s);
      const t1 = performance.now();
      const out = tts.synthesize(ph.ids, ph.stress, { voice: 0, seed: 0 });
      if (useSimd && !tts.simdActive) throw new Error(`SIMD disabled mid-benchmark for ${label}`);
      const t2 = performance.now();
      totG2p += t1 - t0;
      totSyn += t2 - t1;
      sentMs.push(t2 - t0);
      totAudio += out.audio.length / 24000;
    }
  }
  const totMs = totG2p + totSyn;
  const delta = Object.fromEntries(Object.entries(tv.spent || {}).map(([k, v]) => [k, Number((v - (before[k] || 0)).toFixed(1))]));
  const mem = process.memoryUsage();
  const arenaMB = tts._simd ? (tts._simd.arenaBytes / 1e6).toFixed(2) : "0.00";
  console.log(`\n=== ${label} (${(buf.length / 1e6).toFixed(2)} MB | simd=${tts.simdActive} arena=${arenaMB}MB | rss=${(mem.rss / 1e6).toFixed(1)}MB ab=${(mem.arrayBuffers / 1e6).toFixed(1)}MB) ===`);
  console.log(`  coldLoad=${tLoad.toFixed(1)}ms | coldFirstSent=${firstSentMs.toFixed(1)}ms | audio=${totAudio.toFixed(2)}s | G2P=${totG2p.toFixed(1)}ms | Synth=${totSyn.toFixed(1)}ms | Total=${totMs.toFixed(1)}ms | xRT=${(totAudio * 1000 / totMs).toFixed(2)}x | warm p50=${pct(sentMs, 0.5).toFixed(1)}ms p95=${pct(sentMs, 0.95).toFixed(1)}ms`);
  console.log("  spent(ms):", delta);
}
