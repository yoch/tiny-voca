#!/usr/bin/env node
/** B0 + B1 verification: capability gate, all fallback paths, forced trap recovery, and SIMD GEMM edge shapes. */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  supportsWasmSimd128,
  initSimd,
  isSimdReady,
  disableSimd,
  createSimdBackend,
  SimdTrapError,
  _resetSimdForTests,
} from "../simd.js";
import { readGGUF, TinyVoca } from "../tiny-voca.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const WASM_PATH = path.join(ROOT, "js/tiny-voca-simd.wasm");
const WASM_BYTES = fs.readFileSync(WASM_PATH);

function rng(seed) {
  let s = (seed + 0x9E3779B9) >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let z = Math.imul(s ^ (s >>> 15), s | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return (((z ^ (z >>> 14)) >>> 0) / 4294967296) * 2 - 1;
  };
}

// 1. Capability probe works on Node v26
assert.equal(supportsWasmSimd128(), true, "Node host should support fixed-width SIMD128");

// 2. Fallback: missing .wasm URL -> returns false, never throws
_resetSimdForTests();
assert.equal(await initSimd({ url: new URL("./does-not-exist.wasm", import.meta.url).href }), false);
assert.equal(isSimdReady(), false);

// 3. Fallback: corrupt .wasm bytes -> returns false, never throws
_resetSimdForTests();
assert.equal(await initSimd({ bytes: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7]) }), false);
assert.equal(isSimdReady(), false);

// 4. Fallback: HTTP 404 -> returns false, never throws
_resetSimdForTests();
assert.equal(
  await initSimd({
    url: "https://example.invalid/tiny-voca-simd.wasm",
    fetchImpl: async () => ({ ok: false, status: 404, headers: new Headers() }),
  }),
  false,
);
assert.equal(isSimdReady(), false);

// 5. Wrong MIME (application/octet-stream) -> skips compileStreaming, uses arrayBuffer() cleanly on SAME response!
_resetSimdForTests();
let abReads = 0;
const okWrongMime = await initSimd({
  url: "https://example.invalid/tiny-voca-simd.wasm",
  fetchImpl: async () => ({
    ok: true,
    status: 200,
    headers: new Headers({ "content-type": "application/octet-stream" }),
    async arrayBuffer() {
      abReads++;
      return WASM_BYTES.buffer.slice(WASM_BYTES.byteOffset, WASM_BYTES.byteOffset + WASM_BYTES.byteLength);
    },
  }),
});
assert.equal(okWrongMime, true, "wrong MIME must still load via arrayBuffer()");
assert.equal(abReads, 1, "response body must be read once");

// 6. compileStreaming throws on application/wasm -> falls back via clone().arrayBuffer() cleanly
_resetSimdForTests();
{
  const origStream = WebAssembly.compileStreaming;
  WebAssembly.compileStreaming = async () => { throw new TypeError("simulated streaming error"); };
  try {
    const res = new Response(WASM_BYTES, { status: 200, headers: { "content-type": "application/wasm" } });
    const ok = await initSimd({
      url: "https://example.invalid/tiny-voca-simd.wasm",
      fetchImpl: async () => res,
    });
    assert.equal(ok, true, "streaming failure with cloneable response must fall back cleanly");
  } finally {
    WebAssembly.compileStreaming = origStream;
  }
}

// 7. CSP denial (WebAssembly.compile throws CompileError) -> returns false, never throws
_resetSimdForTests();
{
  const origCompile = WebAssembly.compile;
  WebAssembly.compile = async () => { throw new WebAssembly.CompileError("CSP blocked wasm-unsafe-eval"); };
  try {
    assert.equal(await initSimd({ bytes: WASM_BYTES }), false);
    assert.equal(isSimdReady(), false);
  } finally {
    WebAssembly.compile = origCompile;
  }
}

// 8. Engine without SIMD128 (WebAssembly.validate returns false) -> MUST NOT compile or activate!
_resetSimdForTests();
{
  const origVal = WebAssembly.validate;
  let compileCalled = false;
  const origCompile = WebAssembly.compile;
  WebAssembly.validate = () => false;
  WebAssembly.compile = async () => { compileCalled = true; return origCompile(WASM_BYTES); };
  try {
    assert.equal(supportsWasmSimd128(), false);
    assert.equal(await initSimd({ bytes: WASM_BYTES }), false);
    assert.equal(compileCalled, false, "unsupported engine must bail out before compiling WASM");
    assert.equal(isSimdReady(), false);
  } finally {
    WebAssembly.validate = origVal;
    WebAssembly.compile = origCompile;
  }
}

// 9. Default init deduplication + denied WebAssembly.Memory fallback
_resetSimdForTests();
const [r1, r2] = await Promise.all([initSimd(), initSimd()]);
assert.equal(r1, true);
assert.equal(r2, true);
assert.equal(isSimdReady(), true);

{
  const OrigMem = WebAssembly.Memory;
  WebAssembly.Memory = function () { throw new RangeError("simulated OOM"); };
  try {
    const dummyLayer = { weight: new Float32Array(16), bias: new Float32Array(4), shape: [4, 4] };
    assert.equal(createSimdBackend([dummyLayer]), null, "denied WASM memory must return null (JS fallback)");
  } finally {
    WebAssembly.Memory = OrigMem;
  }
}

// 10. Exhaustive B1 SIMD GEMM shape, stride, biasless, and multi-tile (count > tileRows) tests
{
  const rand = rng(99);
  const shapes = [
    [1, 3, 1], [2, 3, 2], [3, 3, 3], [4, 15, 7], [5, 17, 8], [6, 32, 9],
    [7, 64, 36], [9, 128, 125], [13, 192, 541], [255, 64, 36], [256, 64, 36], [257, 64, 36], [520, 48, 541],
  ];
  const layers = [];
  for (const [, inputs, outputs] of shapes) {
    const w = Float32Array.from({ length: outputs * inputs }, () => rand() * 0.25);
    const b = Float32Array.from({ length: outputs }, () => rand() * 0.1);
    layers.push({ weight: w, bias: b, shape: [outputs, inputs] });
    layers.push({ weight: w, bias: null, shape: [outputs, inputs] });
  }
  const backend = createSimdBackend(layers, { maxTileRows: 256 });
  assert.ok(backend, "createSimdBackend should succeed");

  let cases = 0;
  for (let s = 0; s < shapes.length; s++) {
    const [count, inputs, outputs] = shapes[s];
    const x = Float32Array.from({ length: count * inputs }, () => rand() * 0.5);
    for (let bi = 0; bi < 2; bi++) {
      const layer = layers[2 * s + bi];
      const y = new Float32Array(count * outputs);
      backend.linearInto(layer, x, count, y);
      let maxAbs = 0;
      for (let t = 0; t < count; t++) {
        for (let o = 0; o < outputs; o++) {
          let ref = layer.bias ? layer.bias[o] : 0;
          for (let k = 0; k < inputs; k++) ref += x[t * inputs + k] * layer.weight[o * inputs + k];
          const got = y[t * outputs + o];
          assert.ok(Number.isFinite(got), `non-finite output at shape ${shapes[s]}`);
          const d = Math.abs(got - ref);
          if (d > maxAbs) maxAbs = d;
        }
      }
      assert.ok(maxAbs < 5e-5, `GEMM diff ${maxAbs} too large for shape=${shapes[s]} bias=${Boolean(layer.bias)}`);
      cases++;
    }
  }
  console.log(`B1 SIMD GEMM edge-case parity passed (${cases} cases incl. 541-stride & count=520 multi-tile, arena=${(backend.arenaBytes / 1e6).toFixed(2)} MB)`);
}

// 11. Stalled WASM load aborts fetch at timeoutMs, disables SIMD permanently (so subsequent loads return immediately without waiting again!),
//     and disableSimd() cancels in-flight init.
{
  _resetSimdForTests();
  let aborted = false;
  const t0 = performance.now();
  const pending = initSimd({
    url: "https://example.invalid/stalled.wasm",
    timeoutMs: 30,
    fetchImpl: (_url, opts) => new Promise((_res, rej) => {
      opts?.signal?.addEventListener("abort", () => { aborted = true; rej(new Error("aborted")); });
    }),
  });
  assert.equal(await pending, false, "stalled WASM load must resolve false at timeoutMs");
  assert.equal(aborted, true, "timeoutMs must abort in-flight fetch via AbortSignal");
  assert.equal(isSimdReady(), false);

  // Subsequent load after timeout must return false immediately (0ms wait, NOT another 30ms!).
  const t1 = performance.now();
  assert.equal(await initSimd({ timeoutMs: 200 }), false);
  assert.ok(performance.now() - t1 < 25, "subsequent initSimd after timeout must return immediately");

  // Also test disableSimd() during an in-flight compile: must stay disabled even after fetch resolves!
  _resetSimdForTests();
  let releaseLate = null;
  const lateTask = initSimd({
    url: "https://example.invalid/late.wasm",
    fetchImpl: () => new Promise((res) => { releaseLate = res; }),
  });
  disableSimd();
  releaseLate({
    ok: true,
    status: 200,
    headers: new Headers({ "content-type": "application/octet-stream" }),
    async arrayBuffer() { return WASM_BYTES.buffer.slice(WASM_BYTES.byteOffset, WASM_BYTES.byteOffset + WASM_BYTES.byteLength); },
  });
  assert.equal(await lateTask, false, "in-flight init finishing after disableSimd() must return false");
  assert.equal(isSimdReady(), false);
}

// 12. Invalid layer dimensions/lengths rejected cleanly & overlapping x/yOut multi-tile views remain exact
{
  _resetSimdForTests();
  assert.equal(await initSimd(), true);
  assert.equal(createSimdBackend([{ weight: new Float32Array(2), bias: null, shape: [4, 4] }]), null, "short weight must be rejected");
  assert.equal(createSimdBackend([{ weight: new Float32Array(16), bias: new Float32Array(2), shape: [4, 4] }]), null, "short bias must be rejected");
  assert.equal(createSimdBackend([{ weight: new Float32Array(16), bias: null, shape: [4.5, 4] }]), null, "non-integer shape must be rejected");

  // Multi-tile overlapping buffer test (tileRows = 4, count = 6, inputs = 2, outputs = 2)
  const w = new Float32Array([2, 0, 0, 2]);
  const layer = { weight: w, bias: null, shape: [2, 2] };
  const backend = createSimdBackend([layer], { maxTileRows: 4 });
  assert.ok(backend && backend.tileRows === 4);
  const shared = new Float32Array(20);
  for (let i = 0; i < 12; i++) shared[i] = i + 1;
  const xView = shared.subarray(0, 12);
  const yView = shared.subarray(2, 14); // Overlaps future tile input rows!
  const expected = Float32Array.from(xView, (v) => v * 2);
  backend.linearInto(layer, xView, 6, yView);
  assert.deepEqual(Array.from(yView), Array.from(expected), "overlapping x/yOut across multi-tile call must not clobber future inputs");
}

// 13. Real WASM out-of-bounds trap through simd.js catch path + non-finite NaN replay + caller error propagation
{
  // First verify the REAL gemm_f32_4x8 catch path in simd.js using a real WASM module trap (out-of-bounds load)!
  _resetSimdForTests();
  assert.equal(await initSimd(), true);
  const w = new Float32Array(16).fill(1);
  const layer = { weight: w, bias: null, shape: [4, 4] };
  const origInst = WebAssembly.Instance;
  let trapArmed = false;
  WebAssembly.Instance = function (mod, imp) {
    const inst = new origInst(mod, imp);
    if (!trapArmed) return inst;
    const realGemm = inst.exports.gemm_f32_4x8;
    return {
      exports: {
        ...inst.exports,
        // Trigger a REAL WASM memory out-of-bounds trap inside gemm_f32_4x8!
        gemm_f32_4x8: (xPtr, count, wPtr, bPtr, outputs, inputs, yPtr) =>
          realGemm(0x3ffffff0, count, wPtr, bPtr, outputs, inputs, yPtr),
      },
    };
  };
  let realTrapBackend;
  try {
    trapArmed = true;
    realTrapBackend = createSimdBackend([layer]);
  } finally {
    WebAssembly.Instance = origInst;
  }
  assert.ok(realTrapBackend);
  assert.throws(
    () => realTrapBackend.linearInto(layer, new Float32Array(16), 4, new Float32Array(16)),
    (err) => err instanceof SimdTrapError && err.cause instanceof WebAssembly.RuntimeError,
    "real WASM OOB trap inside gemm_f32_4x8 must be wrapped in SimdTrapError",
  );

  // Full end-to-end TinyVoca trap replay + sibling disable + NaN replay (uses packaged GGUF if present, else synthetic in-memory TinyVoca)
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
    const r = rng(123);
    const tensors = {};
    const addT = (name, shape, scale = 0.05) => {
      const n = shape.reduce((a, b) => a * b, 1);
      const data = Float32Array.from({ length: n }, () => r() * scale);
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
    tensors["model/duration.out.bias"].data[0] = 1.5; // positive duration frames
    addLin("frame_position", c, 3);
    addStack("prosody_stack"); addLin("prosody_head", 3, c); addLin("prosody_projection", c, 3);
    addStack("acoustic_stack"); addLin("vocoder.harmonic", 541, c); addLin("vocoder.noise", 36, c);
    return { tensors, files: { "config.json": new TextEncoder().encode(JSON.stringify(cfg)) } };
  }

  const pkgPath = path.join(ROOT, "web/public/vocafr/assets/vocafr-standard.gguf");
  const file = fs.existsSync(pkgPath)
    ? (() => { const raw = fs.readFileSync(pkgPath); return readGGUF(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)); })()
    : makeSyntheticTinyVocaFile();
  _resetSimdForTests();
  const ttsJs = new TinyVoca(file);
  assert.equal(ttsJs.simdActive, false);

  assert.equal(await initSimd(), true);
  const ttsTrap = new TinyVoca(file);
  const ttsSibling = new TinyVoca(file);
  assert.equal(ttsTrap.simdActive, true);
  assert.equal(ttsSibling.simdActive, true);

  const ids = [1, 10, 12, 15, 2];
  const stress = [0, 1, 0, 2, 0];

  // Caller speed.valueOf() throwing WebAssembly.RuntimeError must propagate WITHOUT disabling SIMD!
  const badSpeed = { valueOf() { throw new WebAssembly.RuntimeError("caller-thrown error"); } };
  assert.throws(() => ttsTrap.synthesize(ids, stress, { voice: 0, speed: badSpeed }), WebAssembly.RuntimeError);
  assert.equal(ttsTrap.simdActive, true, "caller error must NOT disable SIMD");
  assert.equal(isSimdReady(), true);

  // Non-finite SIMD output (simulated miscompile) must disable SIMD and replay bit-identically in JS!
  const refOut = ttsJs.synthesize(ids, stress, { voice: 0, seed: 42 });
  {
    const realLinear = ttsTrap._simd.linearInto;
    let calls = 0;
    ttsTrap._simd.linearInto = (l, x, c, y) => {
      calls++;
      const r = realLinear(l, x, c, y);
      if (calls === 2) r[0] = NaN;
      return r;
    };
    const recNan = ttsTrap.synthesize(ids, stress, { voice: 0, seed: 42 });
    assert.equal(ttsTrap.simdActive, false, "NaN output must disable SIMD");
    assert.equal(ttsSibling.simdActive, false, "NaN replay must disable sibling instances");
    assert.deepEqual(recNan.audio, refOut.audio, "NaN replay must produce bit-identical JS audio");
  }

  // Real OOB trap mid-synthesis replays bit-identically in JS with preserved seed!
  _resetSimdForTests();
  assert.equal(await initSimd(), true);
  const origInst2 = WebAssembly.Instance;
  let calls2 = 0;
  WebAssembly.Instance = function (mod, imp) {
    const inst = new origInst2(mod, imp);
    const realGemm = inst.exports.gemm_f32_4x8;
    return {
      exports: {
        ...inst.exports,
        gemm_f32_4x8: (xPtr, count, wPtr, bPtr, outputs, inputs, yPtr) => {
          calls2++;
          if (calls2 === 3) return realGemm(0x3ffffff0, count, wPtr, bPtr, outputs, inputs, yPtr);
          return realGemm(xPtr, count, wPtr, bPtr, outputs, inputs, yPtr);
        },
      },
    };
  };
  let ttsRealTrap;
  try {
    ttsRealTrap = new TinyVoca(file);
  } finally {
    WebAssembly.Instance = origInst2;
  }
  const recTrap = ttsRealTrap.synthesize(ids, stress, { voice: 0, seed: 42 });
  assert.equal(ttsRealTrap.simdActive, false, "real WASM trap must disable SIMD");
  assert.equal(isSimdReady(), false, "real WASM trap must globally disable SIMD");
  assert.deepEqual(Array.from(recTrap.durations), Array.from(refOut.durations), "replayed durations must match JS");
  assert.deepEqual(recTrap.audio, refOut.audio, "replayed audio must be bit-identical to pure JS");
  console.log("B0/B1 real OOB trap + NaN replay + sibling disable + caller error propagation: PASS");
}

console.log("ALL B0 + B1 SIMD CAPABILITY, FALLBACK, AND KERNEL TESTS PASSED!");
