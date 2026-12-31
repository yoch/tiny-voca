const EDITIONS = {
  standard: {
    id: "standard",
    label: "VocaFR",
    url: new URL("./assets/vocafr-standard.gguf", document.baseURI).href,
    voices: ["claire", "camille", "sophie", "thomas", "david", "bruno"],
  },
  flash: {
    id: "flash",
    label: "VocaFR Lite",
    url: new URL("./assets/vocafr-lite.gguf", document.baseURI).href,
    voices: ["camille", "sophie", "david", "bruno"],
  },
};

const VOICE_CATALOG = {
  claire: {
    name: "Claire",
    trait: "Chaleureuse",
    role: "Féminine · ~235 Hz",
    desc: "Timbre lumineux et expressif, adapté aux dialogues, assistants vocaux et présentations.",
  },
  camille: {
    name: "Camille",
    trait: "Précise",
    role: "Féminine · ~170 Hz",
    desc: "Diction ciselée et posée, idéale pour l'actualité, la lecture d'articles et les contenus techniques.",
  },
  sophie: {
    name: "Sophie",
    trait: "Posée",
    role: "Féminine · ~217 Hz",
    desc: "Voix douce et équilibrée, confortable sur l'écoute longue, les récits et les documentaires.",
  },
  thomas: {
    name: "Thomas",
    trait: "Direct",
    role: "Masculine · ~109 Hz",
    desc: "Registre médium articulé et franc, pensé pour les tutoriels, annonces et interfaces produit.",
  },
  david: {
    name: "David",
    trait: "Naturel",
    role: "Masculine · ~100 Hz",
    desc: "Voix masculine polyvalente et rythmée, à l'aise sur la conversation comme la narration.",
  },
  bruno: {
    name: "Bruno",
    trait: "Grave",
    role: "Masculine · ~96 Hz",
    desc: "Timbre grave et velouté, au débit vif et posé pour les podcasts et récits longs.",
  },
};

const PRESETS = {
  showcase: "Le rendez-vous est fixé à 14h42 au 25 rue Victor Hugo. Ce modèle GGUF tourne localement dans votre navigateur, sans envoyer une seule donnée sur un serveur.",
  dialogue: "Vous venez ? Demain matin, nous préparerons des haricots verts frais avec elle, et vous en profiterez bien !",
  presse: "Les membres du conseil président la séance depuis une heure à Lyon. Le rapport sur le format ONNX devrait être publié avant 19h30.",
  narration: "Lorsque l'hiver s'installe sur les vallées profondes, le vent du nord murmure doucement entre les grands arbres silencieux, tandis que la lumière décline lentement à l'horizon.",
};

const headerEl = document.getElementById("siteHeader");
const edStandard = document.getElementById("edStandard");
const edFlash = document.getElementById("edFlash");
const flashMeta = document.getElementById("flashMeta");
const flashColNote = document.getElementById("flashColNote");
const flashNotice = document.getElementById("flashNotice");
const presetSelect = document.getElementById("presetSelect");
const voiceStrip = document.getElementById("voiceStrip");
const rosterList = document.getElementById("rosterList");
const textInput = document.getElementById("textInput");
const speakBtn = document.getElementById("speakBtn");
const speakLabel = document.getElementById("speakLabel");
const retryBtn = document.getElementById("retryBtn");
const downloadLink = document.getElementById("downloadLink");
const speedRange = document.getElementById("speedRange");
const speedOut = document.getElementById("speedOut");
const canvasFrame = document.getElementById("canvasFrame");
const waveCanvas = document.getElementById("waveCanvas");
const pitchRangeText = document.getElementById("pitchRangeText");
const statusText = document.getElementById("statusText");
const metricsText = document.getElementById("metricsText");
const phonemeOutput = document.getElementById("phonemeOutput");

const PLAYER_LEAD_S = 0.05;

let audioContext = null;
let player = null;
let ready = false;
let currentEdition = "standard";
let activeLoadToken = 0;
let selectedVoice = "camille";
let generatedVoice = "camille";
let flashAvailable = null;
let flashCheckPromise = null;
let requestId = 0;
let activeId = 0;
let pendingSpeak = null;

// Streaming & visual stage state (O(1)-memory halving peak envelope + doubling F0 buffer + O(1) pitch histogram)
const STREAM_MAX_BUCKETS = 240;
let streamBuckets = null;
let streamBucketLen = 0;
let streamBucketStride = 1; // hops per bucket
let streamPartialPeak = 0;
let streamPartialHops = 0;
let streamF0Buf = null;
let streamF0Len = 0;
let streamF0Hist = null;
let streamF0Voiced = 0;
let totalStreamSamples = 0;
let cachedPeaks = null;
let cachedF0 = null;
let f0Lo = 75;
let f0Hi = 300;
let lastBlobUrl = null;
let playbackStartedAt = 0;
let playbackTotalSec = 0;
let animFrame = 0;
let currentRate = 24000;
let currentHop = 256;

const worker = new Worker(new URL("./worker_vocafr.js", import.meta.url), { type: "module" });

// Sticky header surface separation
function syncHeader() {
  headerEl.classList.toggle("scrolled", window.scrollY > 8);
}
window.addEventListener("scroll", syncHeader, { passive: true });
syncHeader();

// High-DPI responsive canvas sizing
function syncCanvasSize() {
  const rect = canvasFrame.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(240, Math.round(rect.width));
  const h = Math.max(64, Math.round(rect.height));
  if (waveCanvas.width !== Math.round(w * dpr) || waveCanvas.height !== Math.round(h * dpr)) {
    waveCanvas.width = Math.round(w * dpr);
    waveCanvas.height = Math.round(h * dpr);
  }
  drawStage(currentProgress());
}

if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(syncCanvasSize).observe(canvasFrame);
} else {
  window.addEventListener("resize", syncCanvasSize);
}

function ensurePlayer() {
  if (!audioContext) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioContext = new AudioCtx();
    player = window.livePlayer(audioContext, updatePlayState);
  }
  if (audioContext.state === "suspended") {
    audioContext.resume().catch(() => {});
  }
  return player;
}

function currentProgress() {
  if (!player || !player.playing || !audioContext || !playbackStartedAt || !playbackTotalSec) return 0;
  return Math.max(0, Math.min(1, (audioContext.currentTime - playbackStartedAt) / playbackTotalSec));
}

function updatePlayState() {
  const isPlaying = Boolean(player && player.playing);
  speakBtn.classList.toggle("playing", isPlaying);
  if (ready) {
    speakBtn.disabled = false;
    speakLabel.textContent = isPlaying ? "Arrêter" : "Écouter";
  }
  if (!isPlaying) {
    if (animFrame) {
      cancelAnimationFrame(animFrame);
      animFrame = 0;
    }
    drawStage(0);
  } else if (!animFrame && cachedPeaks) {
    tickVisual();
  }
}

function renderVoiceStrip(voices) {
  if (!voices.includes(selectedVoice)) selectedVoice = voices[0];
  voiceStrip.style.setProperty("--voice-cols", String(voices.length));
  voiceStrip.innerHTML = "";

  for (const id of voices) {
    const info = VOICE_CATALOG[id] || { name: id, trait: "" };
    const wrap = document.createElement("div");
    wrap.className = "voice-option";
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "voice";
    input.id = `v_${id}`;
    input.value = id;
    input.checked = id === selectedVoice;
    input.addEventListener("change", () => {
      selectedVoice = id;
      if (ready && player && player.playing) {
        startSynthesis(textInput.value, selectedVoice, Number(speedRange.value));
      }
    });

    const label = document.createElement("label");
    label.htmlFor = input.id;
    label.innerHTML = `<span class="voice-name">${info.name}</span><span class="voice-trait">${info.trait}</span>`;
    wrap.append(input, label);
    voiceStrip.appendChild(wrap);
  }
}

function renderRoster() {
  rosterList.innerHTML = "";
  for (const [, info] of Object.entries(VOICE_CATALOG)) {
    const row = document.createElement("div");
    row.className = "roster-row";
    row.innerHTML = `
      <div class="roster-name">${info.name}</div>
      <div class="roster-role">${info.role} · ${info.trait}</div>
      <p class="roster-desc">${info.desc}</p>
    `;
    rosterList.appendChild(row);
  }
}

function stopPlayback(userInitiated = false) {
  const wasActive = Boolean(activeId || (player && player.playing));
  activeId = 0;
  pendingSpeak = null;
  worker.postMessage({ type: "cancel" });
  if (player) player.stop();
  if (userInitiated && wasActive) {
    statusText.textContent = "Lecture arrêtée.";
  }
  updatePlayState();
}

function resetStageBuffers() {
  streamBuckets = new Float32Array(STREAM_MAX_BUCKETS);
  streamBucketLen = 0;
  streamBucketStride = 1;
  streamPartialPeak = 0;
  streamPartialHops = 0;
  streamF0Buf = new Float32Array(256);
  streamF0Len = 0;
  streamF0Hist = new Uint32Array(426); // 55..480 Hz inclusive integer bins
  streamF0Voiced = 0;
  totalStreamSamples = 0;
  cachedPeaks = null;
  cachedF0 = null;
  f0Lo = 75;
  f0Hi = 300;
  playbackStartedAt = 0;
  playbackTotalSec = 0;
  pitchRangeText.textContent = "";
}

function pushEnvelopeHop(hopPeak) {
  if (hopPeak > streamPartialPeak) streamPartialPeak = hopPeak;
  streamPartialHops++;
  if (streamPartialHops >= streamBucketStride) {
    if (streamBucketLen >= STREAM_MAX_BUCKETS) {
      const half = STREAM_MAX_BUCKETS >> 1;
      for (let i = 0; i < half; i++) {
        const a = streamBuckets[2 * i], b = streamBuckets[2 * i + 1];
        streamBuckets[i] = a > b ? a : b;
      }
      streamBucketLen = half;
      streamBucketStride *= 2;
    }
    streamBuckets[streamBucketLen++] = streamPartialPeak;
    streamPartialPeak = 0;
    streamPartialHops = 0;
  }
}

function appendStreamChunkToVisualCache(audio, f0) {
  const hop = Math.max(1, currentHop || 256);
  const newHops = Math.ceil(audio.length / hop);
  for (let i = 0, s = 0; i < newHops; i++, s += hop) {
    let peak = 0;
    const end = s + hop < audio.length ? s + hop : audio.length;
    for (let j = s; j < end; j++) {
      const a = Math.abs(audio[j]);
      if (a > peak) peak = a;
    }
    pushEnvelopeHop(peak);
  }

  // Keep F0 timeline aligned with audio even if a chunk carries empty/missing F0.
  const f0Add = f0 && f0.length ? f0.length : newHops;
  if (f0Add > 0) {
    if (streamF0Len + f0Add > streamF0Buf.length) {
      let nextCap = streamF0Buf.length || 256;
      while (nextCap < streamF0Len + f0Add) nextCap *= 2;
      const next = new Float32Array(nextCap);
      next.set(streamF0Buf.subarray(0, streamF0Len));
      streamF0Buf = next;
    }
    if (f0 && f0.length) {
      streamF0Buf.set(f0, streamF0Len);
      for (let i = 0; i < f0.length; i++) {
        const hz = f0[i];
        if (hz > 55 && hz < 480) {
          const bin = Math.min(425, Math.max(0, Math.round(hz) - 55));
          streamF0Hist[bin]++;
          streamF0Voiced++;
        }
      }
    } else {
      streamF0Buf.fill(0, streamF0Len, streamF0Len + f0Add);
    }
    streamF0Len += f0Add;
  }

  // O(1) reduction from <= 241 buckets to 120 visual bars (no O(N^2) rescan).
  const bars = 120;
  const peaks = new Float32Array(bars);
  const totalBuckets = streamBucketLen + (streamPartialHops > 0 ? 1 : 0);
  if (totalBuckets > 0) {
    if (totalBuckets <= bars) {
      for (let i = 0; i < streamBucketLen; i++) peaks[i] = streamBuckets[i];
      if (streamPartialHops > 0 && streamBucketLen < bars) peaks[streamBucketLen] = streamPartialPeak;
    } else {
      for (let i = 0; i < bars; i++) {
        const start = Math.floor((i * totalBuckets) / bars);
        const end = Math.min(totalBuckets, Math.max(start + 1, Math.floor(((i + 1) * totalBuckets) / bars)));
        let peak = 0;
        for (let j = start; j < end; j++) {
          const v = j < streamBucketLen ? streamBuckets[j] : streamPartialPeak;
          if (v > peak) peak = v;
        }
        peaks[i] = peak;
      }
    }
  }
  cachedPeaks = peaks;
  cachedF0 = streamF0Len > 0 ? streamF0Buf.subarray(0, streamF0Len) : null;

  if (streamF0Voiced >= 4) {
    const t10 = Math.floor(streamF0Voiced * 0.1);
    const t90 = Math.floor(streamF0Voiced * 0.9);
    let acc = 0, p10 = 75, p90 = 300, got10 = false;
    for (let b = 0; b <= 425; b++) {
      acc += streamF0Hist[b];
      if (!got10 && acc > t10) { p10 = b + 55; got10 = true; }
      if (acc > t90) { p90 = b + 55; break; }
    }
    f0Lo = Math.max(55, p10 - 25);
    f0Hi = Math.min(480, p90 + 25);
    pitchRangeText.textContent = `F0 ${p10} à ${p90} Hz`;
  }
}

function startSynthesis(text, voice, speed) {
  const clean = text.trim();
  if (!clean || !ready) return;
  const p = ensurePlayer();
  p.begin();
  activeId = ++requestId;
  generatedVoice = voice;
  resetStageBuffers();
  downloadLink.hidden = true;
  statusText.textContent = `Synthèse en cours (${VOICE_CATALOG[voice]?.name || voice})…`;
  metricsText.textContent = "";
  drawStage(0);
  worker.postMessage({ type: "speak", id: activeId, text: clean, voice, speed });
}

function buildVisualCache(samples, f0) {
  const bars = 120;
  const peaks = new Float32Array(bars);
  const step = Math.max(1, Math.floor(samples.length / bars));
  for (let i = 0; i < bars; i++) {
    let peak = 0;
    const start = i * step;
    const end = Math.min(samples.length, start + step);
    for (let j = start; j < end; j++) {
      const a = Math.abs(samples[j]);
      if (a > peak) peak = a;
    }
    peaks[i] = peak;
  }
  cachedPeaks = peaks;
  cachedF0 = f0 && f0.length ? f0 : null;

  if (cachedF0) {
    const voiced = [];
    for (let i = 0; i < cachedF0.length; i++) {
      if (cachedF0[i] > 55 && cachedF0[i] < 480) voiced.push(cachedF0[i]);
    }
    if (voiced.length >= 4) {
      voiced.sort((a, b) => a - b);
      const p10 = Math.round(voiced[Math.floor(voiced.length * 0.1)]);
      const p90 = Math.round(voiced[Math.floor(voiced.length * 0.9)]);
      f0Lo = Math.max(55, p10 - 25);
      f0Hi = Math.min(480, p90 + 25);
      pitchRangeText.textContent = `F0 ${p10} à ${p90} Hz`;
    }
  }
}

function drawRoundedBar(ctx, x, y, w, h, r) {
  if (typeof ctx.roundRect === "function") {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    ctx.fill();
  } else {
    ctx.fillRect(x, y, w, h);
  }
}

function drawStage(progress = 0) {
  const ctx = waveCanvas.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = waveCanvas.width / dpr;
  const h = waveCanvas.height / dpr;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padX = 14;
  const mid = h / 2;

  // Baseline grid rule
  ctx.strokeStyle = "#dde3ee";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, mid);
  ctx.lineTo(w - padX, mid);
  ctx.stroke();

  if (!cachedPeaks) {
    ctx.restore();
    return;
  }

  const bars = cachedPeaks.length;
  const usableW = w - padX * 2;
  const gap = usableW / bars;
  const barW = Math.max(2, gap * 0.52);

  for (let i = 0; i < bars; i++) {
    const barH = Math.max(3, Math.min(h - 18, cachedPeaks[i] * (h - 16) * 1.05));
    const x = padX + i * gap;
    const isPlayed = progress > 0 && i / bars <= progress;
    ctx.fillStyle = isPlayed ? "rgba(22, 66, 240, 0.42)" : "#cbd4e4";
    drawRoundedBar(ctx, x, mid - barH / 2, barW, barH, 2);
  }

  // Smooth F0 melodic pitch contour overlaid on top of waveform
  if (cachedF0 && cachedF0.length > 2) {
    const nF0 = cachedF0.length;
    const span = Math.max(20, f0Hi - f0Lo);
    const topPad = 10;
    const usableH = h - topPad * 2;

    const strokeCurve = (maxIdx, color, lineWidth) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      let penDown = false;
      for (let i = 0; i < maxIdx; i++) {
        const hz = cachedF0[i];
        const voiced = hz > 55 && hz < 480;
        if (!voiced) {
          penDown = false;
          continue;
        }
        const x = padX + (i / (nF0 - 1)) * usableW;
        const norm = Math.max(0, Math.min(1, (hz - f0Lo) / span));
        const y = topPad + (1 - norm) * usableH;
        if (!penDown) {
          ctx.moveTo(x, y);
          penDown = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    };

    strokeCurve(nF0, "rgba(12, 148, 136, 0.42)", 1.75);
    if (progress > 0) {
      const cut = Math.max(1, Math.round(nF0 * progress));
      strokeCurve(cut, "#1642f0", 2.25);
      // Crisp playback cursor
      const cx = padX + progress * usableW;
      ctx.strokeStyle = "rgba(22, 66, 240, 0.55)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, 6);
      ctx.lineTo(cx, h - 6);
      ctx.stroke();
    }
  }

  ctx.restore();
}

function tickVisual() {
  if (!player || !player.playing || !audioContext || !playbackTotalSec) {
    animFrame = 0;
    return;
  }
  drawStage(currentProgress());
  animFrame = requestAnimationFrame(tickVisual);
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  str(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  str(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(s * 32767), true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function checkFlashAvailable() {
  try {
    const res = await fetch(EDITIONS.flash.url, { method: "HEAD" });
    flashAvailable = res.ok;
  } catch {
    flashAvailable = false;
  }
  if (flashAvailable) {
    flashMeta.textContent = "3,14 Mo · 4 voix";
    if (flashColNote) flashColNote.hidden = true;
  } else {
    flashMeta.textContent = "3,14 Mo · indisponible";
  }
  return flashAvailable;
}

async function selectEdition(ed) {
  if (ed === "flash") {
    const avail = flashAvailable === null && flashCheckPromise ? await flashCheckPromise : Boolean(flashAvailable);
    if (!avail) {
      flashNotice.hidden = false;
      edStandard.checked = true;
      currentEdition = "standard";
      return;
    }
    if (!edFlash.checked) return; // User switched back while HEAD probe was in flight
  }
  flashNotice.hidden = true;
  if (player && player.playing) stopPlayback(false);
  currentEdition = ed;
  const conf = EDITIONS[ed];
  renderVoiceStrip(conf.voices);
  ready = false;
  retryBtn.hidden = true;
  speakBtn.disabled = true;
  speakLabel.textContent = "Chargement…";
  statusText.textContent = `Chargement de ${conf.label}…`;
  const token = ++activeLoadToken;
  worker.postMessage({ type: "load", url: conf.url, edition: ed, loadToken: token });
}

worker.onerror = (event) => {
  ready = false;
  speakBtn.disabled = true;
  speakLabel.textContent = "Indisponible";
  retryBtn.hidden = false;
  statusText.textContent = `Erreur moteur : ${event.message || "échec du Web Worker."}`;
};

worker.onmessage = ({ data }) => {
  if (data.type === "status") {
    if (data.loadToken !== activeLoadToken) return;
    if (typeof data.progress === "number" && data.progress < 1) {
      statusText.textContent = `${data.text} (${Math.round(data.progress * 100)} %)`;
    } else {
      statusText.textContent = data.text;
    }
    return;
  }

  if (data.type === "ready") {
    if (data.loadToken !== activeLoadToken || data.edition !== currentEdition) return;
    ready = true;
    retryBtn.hidden = true;
    currentRate = data.sampleRate || 24000;
    currentHop = data.hop || 256;
    renderVoiceStrip(data.voices);
    const mb = data.bytes ? `${(data.bytes / 1e6).toFixed(2).replace(".", ",")} Mo` : "";
    const engineTag = data.simd ? " · WASM SIMD" : " · JS";
    const initTag = typeof data.loadMs === "number" ? ` · initialisé en ${data.loadMs} ms` : "";
    statusText.textContent = `Prêt en local${mb ? ` (${mb})` : ""}${initTag}${engineTag}`;
    updatePlayState();

    if (pendingSpeak) {
      const req = pendingSpeak;
      pendingSpeak = null;
      if (data.voices.includes(req.voice)) {
        selectedVoice = req.voice;
        const radio = document.getElementById(`v_${req.voice}`);
        if (radio) radio.checked = true;
        startSynthesis(req.text, req.voice, req.speed);
      }
    }
    return;
  }

  if (data.type === "sentence") {
    if (data.id !== activeId) return;
    if (!playbackStartedAt && audioContext) {
      playbackStartedAt = audioContext.currentTime + PLAYER_LEAD_S;
    }
    if (player) player.add(data.audio, data.sampleRate);

    // O(chunk) incremental visual update (no O(N^2) audio/F0 re-merge or full re-scan).
    totalStreamSamples += data.audio.length;
    playbackTotalSec = totalStreamSamples / data.sampleRate;
    appendStreamChunkToVisualCache(data.audio, data.f0);
    drawStage(currentProgress());
    if (!animFrame) tickVisual();
    return;
  }

  if (data.type === "done") {
    if (data.id !== activeId) return;
    currentRate = data.sampleRate;
    playbackTotalSec = data.audio.length / data.sampleRate;
    streamBuckets = null;
    streamF0Buf = null;
    streamF0Hist = null;
    buildVisualCache(data.audio, data.f0);
    const rtf = playbackTotalSec / Math.max(0.001, data.totalTime / 1000);
    statusText.textContent = `${playbackTotalSec.toFixed(2).replace(".", ",")} s générées en ${Math.round(data.totalTime)} ms`;
    const backendTag = typeof data.simd === "boolean" ? (data.simd ? " · WASM SIMD" : " · JS") : "";
    metricsText.textContent = `${rtf.toFixed(1).replace(".", ",")}× temps réel · 24 kHz local${backendTag}`;
    phonemeOutput.textContent = data.phonemes || "";
    if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
    lastBlobUrl = URL.createObjectURL(encodeWav(data.audio, data.sampleRate));
    downloadLink.href = lastBlobUrl;
    const prefix = currentEdition === "flash" ? "vocafr-lite" : "vocafr";
    downloadLink.download = `${prefix}-${generatedVoice}.wav`;
    downloadLink.hidden = false;
    drawStage(currentProgress());
    if (player) player.end();
    updatePlayState();
    return;
  }

  if (data.type === "error") {
    if (data.loadToken !== undefined && data.loadToken !== activeLoadToken) return;
    if (data.id !== undefined && data.id !== activeId) return;
    statusText.textContent = `Erreur : ${data.message}`;
    if (!ready) {
      speakBtn.disabled = true;
      speakLabel.textContent = "Erreur";
      retryBtn.hidden = false;
    } else {
      stopPlayback(false);
    }
  }
};

speakBtn.addEventListener("click", () => {
  if (player && player.playing) {
    stopPlayback(true);
    return;
  }
  startSynthesis(textInput.value, selectedVoice, Number(speedRange.value));
});

retryBtn.addEventListener("click", () => {
  selectEdition(currentEdition);
});

textInput.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    speakBtn.click();
  }
});

presetSelect.addEventListener("change", () => {
  const txt = PRESETS[presetSelect.value];
  if (txt) {
    textInput.value = txt;
    if (ready && player && player.playing) {
      startSynthesis(txt, selectedVoice, Number(speedRange.value));
    }
  }
});

speedRange.addEventListener("input", () => {
  speedOut.textContent = `${Number(speedRange.value).toFixed(2).replace(".", ",")}×`;
});

edStandard.addEventListener("change", () => (edStandard.checked ? selectEdition("standard") : undefined));
edFlash.addEventListener("change", () => (edFlash.checked ? selectEdition("flash") : undefined));

renderVoiceStrip(EDITIONS.standard.voices);
renderRoster();
syncCanvasSize();
// Start Standard load immediately in parallel with Lite availability HEAD probe!
flashCheckPromise = checkFlashAvailable();
selectEdition("standard");
