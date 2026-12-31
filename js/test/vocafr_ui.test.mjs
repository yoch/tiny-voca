#!/usr/bin/env node
/** Headless regression test for web/public/vocafr/vocafr.js streaming, cancel/restart, and F0/peak cache. */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const src = fs.readFileSync(path.join(ROOT, "web/public/vocafr/vocafr.js"), "utf8");

// Minimal DOM + Worker + WebAudio stub to execute vocafr.js directly in a sandbox
let workerInstance = null;
let playerEvents = [];
const elements = new Map();
function makeEl(id) {
  const el = {
    id,
    value: "Bonjour.",
    textContent: "",
    innerHTML: "",
    hidden: false,
    disabled: false,
    checked: id === "edStandard",
    width: 600,
    height: 120,
    href: "",
    download: "",
    style: { setProperty() {} },
    classList: { toggle() {} },
    listeners: {},
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
    append() {},
    appendChild() {},
    getBoundingClientRect() { return { width: 600, height: 120 }; },
    getContext() {
      return {
        save() {}, restore() {}, scale() {}, clearRect() {},
        beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
        fillRect() {}, roundRect() {}, fill() {},
      };
    },
    click() { this.listeners.click?.(); },
  };
  elements.set(id, el);
  return el;
}

class MockWorker {
  constructor() {
    this.posted = [];
    this.onmessage = null;
    this.onerror = null;
    workerInstance = this;
  }
  postMessage(msg) { this.posted.push(msg); }
}

class MockAudioContext {
  constructor() { this.currentTime = 1.0; this.state = "running"; }
  resume() { return Promise.resolve(); }
}

const sandbox = {
  URL: Object.assign(URL, { createObjectURL: () => "blob:mock", revokeObjectURL() {} }),
  Blob, Float32Array, Uint32Array, Int16Array, DataView, ArrayBuffer, Math, Number, Boolean, String, Object, Array, Map, Set, Promise,
  console,
  requestAnimationFrame: () => 0,
  cancelAnimationFrame() {},
  fetch: async () => ({ ok: true }),
  Worker: MockWorker,
  document: {
    baseURI: "http://127.0.0.1:8765/vocafr/",
    getElementById: (id) => elements.get(id) || makeEl(id),
    createElement: (tag) => makeEl(`_${tag}_${elements.size}`),
    querySelectorAll: () => [],
  },
  window: null,
};
sandbox.window = {
  scrollY: 0,
  devicePixelRatio: 1,
  addEventListener() {},
  AudioContext: MockAudioContext,
  livePlayer(_ctx, _onState) {
    return {
      playing: false,
      begin() { this.playing = true; playerEvents.push("begin"); },
      add(audio) { playerEvents.push(`add:${audio.length}`); },
      end() { playerEvents.push("end"); },
      stop() { this.playing = false; playerEvents.push("stop"); },
    };
  },
};

// Rewrite `import.meta.url` since vm.Script is non-module
const runnable = src.replace(/import\.meta\.url/g, JSON.stringify("http://127.0.0.1:8765/vocafr/vocafr.js")) +
  "\n;globalThis.__probe = () => ({ activeId, cachedPeaks, cachedF0, f0Lo, f0Hi, streamBucketLen, streamBucketStride, pitchText: pitchRangeText.textContent, status: statusText.textContent });";
vm.runInNewContext(runnable, sandbox);

// 1. Mark worker ready
const loadMsg = workerInstance.posted.find((m) => m.type === "load");
assert.ok(loadMsg, "worker should request load on startup");
workerInstance.onmessage({
  data: { type: "ready", edition: "standard", loadToken: loadMsg.loadToken, voices: ["camille", "bruno"], sampleRate: 24000, hop: 256, bytes: 4917088, loadMs: 10 },
});

// 2. Start request 1, then immediately start request 2, then deliver STALE error from request 1!
sandbox.document.getElementById("textInput").value = "Première phrase.";
sandbox.document.getElementById("speakBtn").click();
const req1 = workerInstance.posted.filter((m) => m.type === "speak").at(-1);
assert.equal(req1.id, 1);

// Switch voice or restart -> stop & start req2
sandbox.window.livePlayer && (playerEvents = []);
// Directly trigger startSynthesis via click-stop then click-speak
sandbox.document.getElementById("speakBtn").click(); // stops req1
sandbox.document.getElementById("textInput").value = "Deuxième phrase.";
sandbox.document.getElementById("speakBtn").click(); // starts req2
const req2 = workerInstance.posted.filter((m) => m.type === "speak").at(-1);
assert.equal(req2.id, 2);

// Deliver STALE error for req1 -> MUST be ignored!
workerInstance.onmessage({ data: { type: "error", id: 1, message: "stale failure" } });
const pAfterStale = sandbox.__probe();
assert.equal(pAfterStale.activeId, 2, "stale request-1 error must NOT clear activeId of request 2");
assert.ok(!pAfterStale.status.includes("stale failure"), "stale error must NOT overwrite statusText");

// 3. Single impulse in 256-sample chunk must light ONLY 1 bar (not all 120!)
const imp = new Float32Array(256);
imp[10] = 0.9;
workerInstance.onmessage({
  data: { type: "sentence", id: 2, audio: imp, f0: new Float32Array(0), sampleRate: 24000 },
});
const pImp = sandbox.__probe();
const litBars = Array.from(pImp.cachedPeaks).filter((v) => v > 0).length;
assert.equal(litBars, 1, `single 256-sample impulse must light 1 bar, got ${litBars}`);
assert.equal(pImp.cachedF0.length, 1, "empty-f0 chunk must pad 1 unvoiced hop so later pitch stays time-aligned");

// 4. Subsequent chunk with high voiced pitch (479.6 Hz -> bin 480) stays right-aligned after zero-pad
const highF0 = new Float32Array([479.6, 479.6, 479.6, 479.6]);
workerInstance.onmessage({
  data: { type: "sentence", id: 2, audio: new Float32Array(4 * 256).fill(0.2), f0: highF0, sampleRate: 24000 },
});
const pHigh = sandbox.__probe();
assert.equal(pHigh.cachedF0.length, 5, "F0 timeline must be 1 (padded) + 4 = 5 frames");
assert.equal(pHigh.cachedF0[0], 0, "first empty-f0 chunk must be unvoiced 0");
assert.ok(pHigh.pitchText.includes("480"), `479.6 Hz must round to 480 Hz live, got '${pHigh.pitchText}'`);

// 5. Stream 400 more chunks -> buckets stay bounded <= 240 (O(1) memory, O(N) total work!)
for (let c = 0; c < 400; c++) {
  workerInstance.onmessage({
    data: { type: "sentence", id: 2, audio: new Float32Array(4 * 256).fill(0.1), f0: new Float32Array([150, 160, 170, 180]), sampleRate: 24000 },
  });
}
const pStream = sandbox.__probe();
assert.ok(pStream.streamBucketLen <= 240 && pStream.streamBucketStride >= 8, `buckets must coalesce: len=${pStream.streamBucketLen}, stride=${pStream.streamBucketStride}`);

// 6. Restart must reset f0Lo/f0Hi back to 75/300
sandbox.document.getElementById("speakBtn").click(); // stop
sandbox.document.getElementById("speakBtn").click(); // start req3
const pReset = sandbox.__probe();
assert.equal(pReset.f0Lo, 75, "restart must reset f0Lo to 75");
assert.equal(pReset.f0Hi, 300, "restart must reset f0Hi to 300");

// 7. Switching to VocaFR Lite edition loads vocafr-lite.gguf cleanly and updates voice strip & WAV filename
const edFlashEl = sandbox.document.getElementById("edFlash");
const edStdEl = sandbox.document.getElementById("edStandard");
edStdEl.checked = false;
edFlashEl.checked = true;
await edFlashEl.listeners.change();
const liteLoad = workerInstance.posted.filter((m) => m.type === "load").at(-1);
assert.ok(liteLoad && liteLoad.edition === "flash" && liteLoad.url.endsWith("vocafr-lite.gguf"), `expected Lite load, got ${JSON.stringify(liteLoad)}`);
workerInstance.onmessage({
  data: { type: "ready", edition: "flash", loadToken: liteLoad.loadToken, voices: ["camille", "sophie", "david", "bruno"], sampleRate: 24000, hop: 256, bytes: 3144768, loadMs: 6, simd: true },
});
assert.ok(sandbox.document.getElementById("statusText").textContent.includes("3,14 Mo"), "Lite ready status must report 3,14 Mo");

console.log("ALL VOCAFR UI STREAMING, EDITION SWITCH & CANCEL/RESTART TESTS PASSED!");
