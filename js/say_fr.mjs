// Zero-dependency Node.js CLI for model-only French TinyVoca (single merged GGUF).
// Usage: node js/say_fr.mjs "Bonjour ! Rendez-vous le 14/07/2026 à 18h30." --file tiny-voca-fr-q8_0.gguf [--voice F1] [--speed 1.0] [--output out.wav]

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { readGGUF, TinyVoca } from "./tiny-voca.js";
import { initSimd } from "./simd.js";
import { fromGGUF, interSentencePauseSamples, synthesizeSplitFr, utterancesOfFr } from "./g2p_fr.js";
import { limited, wav } from "./text.js";

const options = { voice: "", output: "tiny-voca-fr.wav", file: "", speed: "1.0", pause: "auto" };
const words = [];
for (let args = process.argv.slice(2); args.length; ) {
  const arg = args.shift();
  if (arg.startsWith("--") && arg.slice(2) in options) options[arg.slice(2)] = args.shift();
  else words.push(arg);
}
const text = words.join(" ");
if (!text) {
  console.log('node js/say_fr.mjs "Bonjour ! Ceci est tiny voca." [--voice F1] [--speed 1.0] [--output tiny-voca-fr.wav] [--file tiny-voca-fr.gguf]');
  process.exit(1);
}

const local = fileURLToPath(new URL("tiny-voca-fr.gguf", import.meta.url));
const source = options.file || (existsSync(local) ? local : "");
if (!source) {
  console.error("Missing --file <merged-v2f+g2p.gguf>");
  process.exit(1);
}

const speed = Number(options.speed);
if (!Number.isFinite(speed) || speed <= 0) {
  console.error(`Invalid --speed: ${options.speed}`);
  process.exit(1);
}

const started = performance.now();
await initSimd();
const buffer = /^https?:/.test(source)
  ? await (await fetch(source)).arrayBuffer()
  : new Uint8Array(readFileSync(source)).buffer;
const fetched = performance.now();

const file = readGGUF(buffer);
const voca = new TinyVoca(file);
const phonemizer = fromGGUF(file);
const ready = performance.now();

const limit = voca.config.max_tokens - 12;
const voice = options.voice || voca.voices[0];
const utterances = utterancesOfFr(text, phonemizer, limit);
if (!utterances.length) {
  console.error("tiny-voca only reads French for now (nothing to pronounce).");
  process.exit(1);
}

const seedRef = { n: 0 };
const chunks = [];
for (let i = 0; i < utterances.length; i++) {
  const utt = utterances[i];
  for (const { audio } of synthesizeSplitFr(voca, phonemizer, utt, { voice, speed, seedRef, limit })) {
    chunks.push(audio);
  }
  if (i < utterances.length - 1 && options.pause !== "0" && options.pause !== "off") {
    const pad = interSentencePauseSamples(utt.text, voca.config.sample_rate, speed);
    if (pad > 0) chunks.push(new Float32Array(pad));
  }
}
const whole = new Float32Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
chunks.reduce((at, chunk) => (whole.set(chunk, at), at + chunk.length), 0);
const done = performance.now();

writeFileSync(options.output, new Uint8Array(wav(limited(whole), voca.config.sample_rate)));
const seconds = whole.length / voca.config.sample_rate;
const work = (done - ready) / 1000;
console.log(`${options.output}: ${seconds.toFixed(2)} s of audio in ${work.toFixed(2)} s (${(seconds / Math.max(work, 1e-6)).toFixed(1)}x RT)`);
console.log(`file read in ${(fetched - started).toFixed(0)} ms, model+g2p ready in ${(ready - fetched).toFixed(0)} ms`);
