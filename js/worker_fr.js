// Pure-JS ES-module Web Worker for French TinyVoca (zero Pyodide, zero ONNX WASM).
// Instantiate with:
//   const worker = new Worker(new URL("./worker_fr.js", import.meta.url), { type: "module" });
//   worker.postMessage({ type: "load", url: new URL("assets/tiny-voca-fr-q8_0.gguf", document.baseURI).href });
// Same postMessage protocol as web/public/worker.js:
//   In:  { type: "load", url?: "assets/tiny-voca-fr-q8_0.gguf" }
//        { type: "speak", id, text, voice, speed }
//   Out: status, ready, sentence, done, error.

import { readGGUF, TinyVoca } from "./tiny-voca.js";
import { initSimd } from "./simd.js";
import { appendSilence, fromGGUF, interSentencePauseSamples, NothingToPronounce, prepareFrenchStructure, sentencesFr, finishedFr, fitSentenceFr, synthesizeSplitFr } from "./g2p_fr.js";

const VERSION = "4";
const DEFAULT_URL = "assets/tiny-voca-fr-q8_0.gguf";
const FRENCH_ONLY = "tiny-voca only reads French for now.";
const PEAK = 0.99;

let voca = null;
let phonemizer = null;
let loadPromise = null;
const simdBootPromise = initSimd({ timeoutMs: 1500 });

const status = (text, progress) => postMessage({ type: "status", text, progress });

async function fetchBytes(url, label) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    status(label, received / total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

async function download(url, label) {
  const sep = url.includes("?") ? "&" : "?";
  const key = `${url}${sep}v=${VERSION}`;
  let store = null;
  try {
    store = await caches.open("tiny-voca-fr-" + VERSION);
    const hit = await store.match(key);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch { store = null; }
  const bytes = await fetchBytes(key, label);
  if (store) store.put(key, new Response(bytes)).catch(() => {});
  return bytes;
}

function limitPeak(samples) {
  let loudest = 0;
  for (let i = 0; i < samples.length; i++) loudest = Math.max(loudest, Math.abs(samples[i]));
  if (loudest > PEAK) for (let i = 0; i < samples.length; i++) samples[i] *= PEAK / loudest;
}

async function load(url = DEFAULT_URL) {
  if (loadPromise) return loadPromise;
  loadPromise = (async () => {
    status("Loading the model", 0);
    const bytes = await download(url, "Loading the model");
    status("Starting the model");
    await simdBootPromise;
    const file = readGGUF(bytes.buffer);
    voca = new TinyVoca(file);
    phonemizer = fromGGUF(file);
    // Warm up RoPE table & scratch buffer pool.
    try { phonemizer.phonemize("Bonjour."); } catch (err) { if (!(err instanceof NothingToPronounce)) throw err; }
    postMessage({ type: "ready", voices: voca.voices, sampleRate: voca.config.sample_rate, simd: voca.simdActive });
  })();
  try {
    await loadPromise;
  } catch (error) {
    loadPromise = null;
    throw error;
  }
}

async function speak({ id, text, voice, speed }) {
  if (!voca || !phonemizer) {
    if (loadPromise) await loadPromise;
    else throw new Error("model not loaded yet");
  }
  const started = performance.now();
  const structured = prepareFrenchStructure(text);
  const list = sentencesFr(finishedFr(structured));
  const limit = voca.config.max_tokens - 12;
  const chunks = [];
  let phonemeTime = 0;
  let modelTime = 0;
  const seedRef = { n: 0 };

  for (let index = 0; index < list.length; index++) {
    let mark = performance.now();
    const utterances = fitSentenceFr(list[index], phonemizer, limit);
    phonemeTime += performance.now() - mark;

    for (let u = 0; u < utterances.length; u++) {
      const utt = utterances[u];
      mark = performance.now();
      const rendered = synthesizeSplitFr(voca, phonemizer, utt, { voice, speed, seedRef, limit });
      modelTime += performance.now() - mark;
      const isLastOfSentence = u === utterances.length - 1;
      const isLastOverall = index === list.length - 1 && isLastOfSentence;
      for (let r = 0; r < rendered.length; r++) {
        const { phonemes, audio } = rendered[r];
        const isFinalPiece = r === rendered.length - 1;
        const pad = isFinalPiece && !isLastOverall
          ? interSentencePauseSamples(isLastOfSentence ? list[index] : utt.text, voca.config.sample_rate, speed)
          : 0;
        const outAudio = pad > 0 ? appendSilence(audio, pad) : audio.slice();
        limitPeak(outAudio);
        chunks.push(outAudio);
        const heard = outAudio.slice();
        postMessage(
          {
            type: "sentence", id, index, total: list.length,
            phonemes, audio: heard, sampleRate: voca.config.sample_rate,
          },
          [heard.buffer],
        );
      }
    }
  }

  if (!chunks.length) {
    postMessage({ type: "error", id, message: FRENCH_ONLY, plain: true });
    return;
  }

  const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const audio = new Float32Array(length);
  let offset = 0;
  for (const chunk of chunks) { audio.set(chunk, offset); offset += chunk.length; }
  // Every segment is already peak-limited to <= PEAK so playback and export share identical gain.
  postMessage(
    {
      type: "done", id, audio, sampleRate: voca.config.sample_rate,
      phonemeTime, modelTime, totalTime: performance.now() - started,
    },
    [audio.buffer],
  );
}

globalThis.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      await load(data.url);
    } else if (data.type === "speak") {
      await speak(data);
    }
  } catch (error) {
    postMessage({ type: "error", id: data.id, message: String(error && error.message || error) });
  }
};
