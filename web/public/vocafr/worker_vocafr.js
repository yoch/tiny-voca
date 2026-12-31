// ES-module Web Worker for VocaFR & VocaFR Lite (pure JS with optional fixed-width WASM SIMD128 acceleration).
import { readGGUF, TinyVoca } from "./lib/tiny-voca.js";
import { initSimd } from "./lib/simd.js";
import {
  appendSilence,
  finishedFr,
  fitSentenceFr,
  fromGGUF,
  interSentencePauseSamples,
  NothingToPronounce,
  prepareFrenchStructure,
  sentencesFr,
  synthesizeSplitFr,
} from "./lib/g2p_fr.js";

const CACHE_VERSION = "vocafr-v3";
const PEAK = 0.99;

let currentUrl = null;
let voca = null;
let phonemizer = null;
let activeLoadToken = 0;
let activeRequestId = 0;

// Start optional WASM SIMD128 fetch/compile immediately in parallel with model download.
const simdBootPromise = initSimd({ timeoutMs: 1500 });

const yieldTick = () => new Promise((resolve) => setTimeout(resolve, 0));

const postStatus = (text, progress = null, loadToken = activeLoadToken, edition = null) =>
  postMessage({ type: "status", text, progress, loadToken, edition });

async function fetchBytes(url, loadToken, edition) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} sur ${url}`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) {
    const arr = new Uint8Array(await response.arrayBuffer());
    if (loadToken === activeLoadToken) postStatus("Téléchargement terminé", 1, loadToken, edition);
    return arr;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  let lastReport = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loadToken !== activeLoadToken) {
      reader.cancel().catch(() => {});
      return null;
    }
    chunks.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastReport > 90 || received >= total) {
      lastReport = now;
      postStatus("Téléchargement du modèle", received / total, loadToken, edition);
    }
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

async function loadModel({ url, edition, loadToken }) {
  activeLoadToken = loadToken;
  activeRequestId = -1;

  if (currentUrl === url && voca && phonemizer) {
    postMessage({
      type: "ready",
      edition,
      loadToken,
      voices: voca.voices,
      voiceSpeeds: voca.voiceSpeeds,
      sampleRate: voca.config.sample_rate,
      hop: voca.config.hop,
      loadMs: 0,
      cached: true,
      simd: voca.simdActive,
    });
    return;
  }

  const sep = url.includes("?") ? "&" : "?";
  const cacheKey = `${url}${sep}v=${CACHE_VERSION}`;
  let store = null;
  let bytes = null;
  let fromCache = false;

  try {
    store = await caches.open(CACHE_VERSION);
    const hit = await store.match(cacheKey);
    if (hit) {
      bytes = new Uint8Array(await hit.arrayBuffer());
      fromCache = true;
      postStatus("Chargement depuis le cache local", 1, loadToken, edition);
    }
  } catch {
    store = null;
  }

  if (!bytes) {
    postStatus("Téléchargement du modèle", 0, loadToken, edition);
    bytes = await fetchBytes(cacheKey, loadToken, edition);
    if (!bytes || loadToken !== activeLoadToken) return;
  }

  postStatus("Initialisation en mémoire", 1, loadToken, edition);
  const parseStart = performance.now();
  // Await bounded startup SIMD init (already running in parallel since worker boot; never throws or stalls).
  await simdBootPromise;
  if (loadToken !== activeLoadToken) return;
  const file = readGGUF(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  const nextVoca = new TinyVoca(file);
  const nextG2p = fromGGUF(file);

  if (loadToken !== activeLoadToken) return;

  // Cache ONLY after GGUF parsing and model validation succeed (prevents poisoning with HTML 200 pages).
  if (store && !fromCache) {
    store.put(cacheKey, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } })).catch(() => {});
  }

  // Warm up both G2P and TTS kernels so the first click hits warm JIT.
  try {
    const utts = fitSentenceFr("Bonjour.", nextG2p, nextVoca.config.max_tokens - 12);
    if (utts.length) {
      synthesizeSplitFr(nextVoca, nextG2p, utts[0], {
        voice: nextVoca.voices[0],
        speed: 1.0,
        seedRef: { n: 0 },
        limit: nextVoca.config.max_tokens - 12,
      });
    }
  } catch (err) {
    if (!(err instanceof NothingToPronounce)) throw err;
  }

  if (loadToken !== activeLoadToken) return;

  voca = nextVoca;
  phonemizer = nextG2p;
  currentUrl = url;
  const loadMs = Math.round(performance.now() - parseStart);

  postMessage({
    type: "ready",
    edition,
    loadToken,
    voices: voca.voices,
    voiceSpeeds: voca.voiceSpeeds,
    sampleRate: voca.config.sample_rate,
    hop: voca.config.hop,
    bytes: bytes.byteLength,
    loadMs,
    cached: fromCache,
    simd: voca.simdActive,
  });
}

function limitPeak(samples) {
  let loudest = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > loudest) loudest = a;
  }
  if (loudest > PEAK) {
    const scale = PEAK / loudest;
    for (let i = 0; i < samples.length; i++) samples[i] *= scale;
  }
}

function padF0(f0, padSamples, hop) {
  const padFrames = padSamples > 0 ? Math.round(padSamples / hop) : 0;
  if (!padFrames) return f0 ? new Float32Array(f0) : new Float32Array(0);
  const srcLen = f0 ? f0.length : 0;
  const out = new Float32Array(srcLen + padFrames);
  if (f0) out.set(f0, 0);
  return out;
}

async function speak({ id, text, voice, speed }) {
  const localVoca = voca;
  const localG2p = phonemizer;
  if (!localVoca || !localG2p) throw new Error("Le modèle n'est pas encore chargé.");
  activeRequestId = id;

  const started = performance.now();
  const structured = prepareFrenchStructure(text);
  const list = sentencesFr(finishedFr(structured));
  const limit = localVoca.config.max_tokens - 12;
  const sr = localVoca.config.sample_rate;
  const hop = localVoca.config.hop;

  const audioChunks = [];
  const f0Chunks = [];
  const allPhonemes = [];
  let phonemeTime = 0;
  let modelTime = 0;
  const seedRef = { n: 0 };

  for (let index = 0; index < list.length; index++) {
    if (activeRequestId !== id) return;
    let mark = performance.now();
    const utterances = fitSentenceFr(list[index], localG2p, limit);
    phonemeTime += performance.now() - mark;

    for (let u = 0; u < utterances.length; u++) {
      if (activeRequestId !== id) return;
      const utt = utterances[u];
      mark = performance.now();
      const rendered = synthesizeSplitFr(localVoca, localG2p, utt, { voice, speed, seedRef, limit });
      modelTime += performance.now() - mark;

      const isLastOfSentence = u === utterances.length - 1;
      const isLastOverall = index === list.length - 1 && isLastOfSentence;

      for (let r = 0; r < rendered.length; r++) {
        if (activeRequestId !== id) return;
        const { phonemes, audio, f0 } = rendered[r];
        allPhonemes.push(phonemes);
        const isFinalPiece = r === rendered.length - 1;
        const pad = isFinalPiece && !isLastOverall
          ? interSentencePauseSamples(isLastOfSentence ? list[index] : utt.text, sr, speed)
          : 0;
        const outAudio = pad > 0 ? appendSilence(audio, pad) : audio.slice();
        limitPeak(outAudio);
        const outF0 = padF0(f0, pad, hop);

        audioChunks.push(outAudio);
        f0Chunks.push(outF0);

        const heard = outAudio.slice();
        const heardF0 = outF0.slice();
        postMessage(
          {
            type: "sentence",
            id,
            voice,
            index,
            total: list.length,
            phonemes,
            audio: heard,
            f0: heardF0,
            sampleRate: sr,
            hop,
          },
          [heard.buffer, heardF0.buffer],
        );
      }
      // Yield cooperatively so cancel/load messages interrupt long texts immediately.
      await yieldTick();
    }
  }

  if (activeRequestId !== id) return;
  if (!audioChunks.length) {
    postMessage({ type: "error", id, message: "Saisissez au moins un mot en français à prononcer." });
    return;
  }

  const totalAudio = audioChunks.reduce((sum, c) => sum + c.length, 0);
  const fullAudio = new Float32Array(totalAudio);
  let offA = 0;
  for (const c of audioChunks) {
    fullAudio.set(c, offA);
    offA += c.length;
  }
  // Every segment is already peak-limited to <= PEAK before streaming and concatenation,
  // so live playback (`sentence.audio`) and WAV export (`done.audio`) share identical gain.

  const totalF0 = f0Chunks.reduce((sum, c) => sum + c.length, 0);
  const fullF0 = new Float32Array(totalF0);
  let offF = 0;
  for (const c of f0Chunks) {
    fullF0.set(c, offF);
    offF += c.length;
  }

  postMessage(
    {
      type: "done",
      id,
      voice,
      audio: fullAudio,
      f0: fullF0,
      sampleRate: sr,
      hop,
      phonemes: allPhonemes.join("  |  "),
      phonemeTime,
      modelTime,
      totalTime: performance.now() - started,
      simd: localVoca.simdActive,
    },
    [fullAudio.buffer, fullF0.buffer],
  );
}

globalThis.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      await loadModel(data);
    } else if (data.type === "speak") {
      await speak(data);
    } else if (data.type === "cancel") {
      activeRequestId = -1;
    }
  } catch (error) {
    postMessage({
      type: "error",
      id: data.id,
      loadToken: data.loadToken,
      edition: data.edition,
      message: String((error && error.message) || error),
    });
  }
};
