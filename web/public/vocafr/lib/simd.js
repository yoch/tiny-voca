// WebAssembly fixed-width SIMD128 capability gate, loader, and fixed-arena GEMM backend.
// Guarantees zero exceptions on unsupported engines, missing/corrupt WASM, bad MIME, CSP denial,
// or memory pressure — always falling back cleanly to pure-JS kernels.

const EXPECTED_ABI_VERSION = 3;

// Fixed layout offsets (in f32/u32 words) matching wasm/src/vocoder.rs VOC_TBL_*.
const VOC_TBL_TW256_COS = 0;
const VOC_TBL_TW256_SIN = 256;
const VOC_TBL_REV256 = 512;
const VOC_TBL_TW512_COS = 768;
const VOC_TBL_TW512_SIN = 1280;
const VOC_TBL_REV512 = 1792;
const VOC_TBL_HANN128 = 2304;
const VOC_TBL_HANN256 = 2432;
const VOC_TBL_HANN256_SQ = 2688;
const VOC_TBL_HANN256_NORM = 2944;
const VOC_TBL_TAPER_NORM = 3200;
const VOC_TBL_WRAP_IDX = 3592;
const VOC_TBL_HERM_W = 3984;
const VOC_TBL_LIFTER = 4120;
const VOC_TBL_VOCOS_MASK = 4248;
const VOC_TBL_TOTAL_WORDS = 4384; // 17,536 bytes (32-byte aligned)
const VOC_TBL_BYTES = VOC_TBL_TOTAL_WORDS * 4;
const VOC_CHUNK_FRAMES = 96;
const VOC_HARM_WORK_BYTES = 1924 * 16; // 30,784 bytes (16-byte aligned)
const VOC_NOISE_WORK_BYTES = 512 * 16; // 8,192 bytes

function isSupportedPulseVocosConfig(c) {
  if (!c || c.harmonic_mode !== "pulse_vocos") return false;
  if (c.synth_fft !== 256 || c.synth_hop !== 64 || c.hop !== 256) return false;
  if ((c.harmonic_conv_fft || 512) !== 512) return false;
  if (c.noise_fft !== 256 || c.noise_hop !== 64) return false;
  if ((c.filter_pad || 1) !== 1) return false;
  if (c.harmonic_fir_taps > 0) return false;
  if ((c.harmonic_mask_order ?? -1) >= 0) return false;
  if (c.aperiodicity && c.aperiodicity.length) return false;
  if (c.aperiodicity_bands && c.aperiodicity_bands.length) return false;
  if (!Number.isInteger(c.noise_cep) || c.noise_cep < 1 || c.noise_cep > 128) return false;
  const band = c.vocos_band || [8, 42];
  if (!Array.isArray(band) || band.length !== 2) return false;
  const [lo, hi] = band;
  return Number.isInteger(lo) && Number.isInteger(hi) && lo >= 1 && hi <= 127 && (hi - lo + 1) >= 5;
}

function fillVocoderTables(f32, u32, wordBase, lo, hi) {
  const fillTwiddles = (size, cosOff, sinOff, revOff) => {
    const half = size >> 1;
    for (let k = 0; k < size; k++) {
      const a = (-2 * Math.PI * k) / size;
      f32[wordBase + cosOff + k] = Math.cos(a);
      f32[wordBase + sinOff + k] = Math.sin(a);
    }
    u32[wordBase + revOff] = 0;
    for (let i = 1, j = 0; i < size; i++) {
      let bit = half;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      u32[wordBase + revOff + i] = j;
    }
  };
  fillTwiddles(256, VOC_TBL_TW256_COS, VOC_TBL_TW256_SIN, VOC_TBL_REV256);
  fillTwiddles(512, VOC_TBL_TW512_COS, VOC_TBL_TW512_SIN, VOC_TBL_REV512);

  for (let n = 0; n < 128; n++) {
    f32[wordBase + VOC_TBL_HANN128 + n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / 128);
  }
  for (let n = 0; n < 256; n++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / 256);
    f32[wordBase + VOC_TBL_HANN256 + n] = w;
    f32[wordBase + VOC_TBL_HANN256_SQ + n] = w * w;
    f32[wordBase + VOC_TBL_HANN256_NORM + n] = w / 256;
  }
  const D = 256, anti = 192, qtr = 64, half = 128, L = 385;
  for (let i = 0; i < L; i++) {
    const n = i - anti, an = Math.abs(n);
    const tp = an <= qtr ? 1 : 0.5 + 0.5 * Math.cos((Math.PI * (an - qtr)) / half);
    f32[wordBase + VOC_TBL_TAPER_NORM + i] = tp / D;
    u32[wordBase + VOC_TBL_WRAP_IDX + i] = ((n % D) + D) % D;
  }
  for (let k = 0; k < 129; k++) {
    f32[wordBase + VOC_TBL_HERM_W + k] = (k === 0 || k === 128) ? 1 / D : 2 / D;
  }
  for (let i = 0; i < 128; i++) {
    f32[wordBase + VOC_TBL_LIFTER + i] = i === 0 ? 2 : 1 / (1 + i / 4);
  }
  const bandK = hi - lo + 1;
  f32.fill(0, wordBase + VOC_TBL_VOCOS_MASK, wordBase + VOC_TBL_VOCOS_MASK + 128);
  for (let i = 0; i < bandK; i++) f32[wordBase + VOC_TBL_VOCOS_MASK + i] = 1;
  f32[wordBase + VOC_TBL_VOCOS_MASK + 0] = 0.25;
  f32[wordBase + VOC_TBL_VOCOS_MASK + 1] = 0.75;
  f32[wordBase + VOC_TBL_VOCOS_MASK + bandK - 2] = 0.75;
  f32[wordBase + VOC_TBL_VOCOS_MASK + bandK - 1] = 0.25;
}

export class SimdTrapError extends Error {
  constructor(cause) {
    super("WASM SIMD128 execution trap");
    this.name = "SimdTrapError";
    this.cause = cause;
  }
}

// Minimal valid WASM module exercising fixed-width SIMD128 (`v128.const` + `f32x4.add`), no relaxed-simd.
const SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version 1
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,       // type: () -> v128
  0x03, 0x02, 0x01, 0x00,                         // func 0: type 0
  0x0a, 0x2b, 0x01, 0x29, 0x00,                   // code section (1 body, 41 bytes, 0 locals)
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // v128.const 0
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // v128.const 0
  0xfd, 0xe4, 0x01,                               // f32x4.add
  0x0b,                                           // end
]);

let compiledModule = null;
let cachedArenaBase = 0;
let defaultInitPromise = null;
let simdDisabled = false;

export function supportsWasmSimd128() {
  if (typeof WebAssembly !== "object" || typeof WebAssembly.validate !== "function") return false;
  try {
    return WebAssembly.validate(SIMD_PROBE_BYTES);
  } catch {
    return false;
  }
}

export function isSimdReady() {
  return Boolean(!simdDisabled && compiledModule);
}

export function disableSimd() {
  simdDisabled = true;
  compiledModule = null;
  cachedArenaBase = 0;
  defaultInitPromise = null;
}

export function _resetSimdForTests() {
  simdDisabled = false;
  compiledModule = null;
  cachedArenaBase = 0;
  defaultInitPromise = null;
}

function align32(n) {
  return Math.ceil(n / 32) * 32;
}

function packWeightsPanel8(weight, outputs, inputs, dstF32, dstFloatOff) {
  const panels = (outputs + 7) >> 3;
  const panelStride = inputs << 3;
  for (let p = 0; p < panels; p++) {
    const o0 = p << 3;
    const pBase = dstFloatOff + p * panelStride;
    for (let k = 0; k < inputs; k++) {
      const base = pBase + (k << 3);
      for (let lane = 0; lane < 8; lane++) {
        const o = o0 + lane;
        dstF32[base + lane] = o < outputs ? weight[o * inputs + k] : 0;
      }
    }
  }
}

/**
 * Self-test a freshly compiled module on a 2-page fixed memory across:
 * - ABI version == 3
 * - 4-row tile + 1-row tail GEMM (count = 5, outputs = 9, inputs = 3), biased & biasless
 * - Fused SIMD self-attention (count = 5, width = 8)
 * - 4-lane pulse_vocos harmonic + cepstral noise vocoders (non-zero phase/u/v, all 4 lanes + tail)
 */
function selfTestModule(mod) {
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 1 || imports[0].module !== "env" || imports[0].name !== "memory" || imports[0].kind !== "memory") {
    return 0;
  }
  const mem = new WebAssembly.Memory({ initial: 2, maximum: 2 });
  const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
  const {
    abi_version,
    arena_base,
    gemm_f32_4x8,
    attn_head_f32_simd,
    vocode_harmonic_chunk,
    vocode_noise_chunk,
  } = inst.exports;
  if (
    typeof abi_version !== "function" ||
    typeof arena_base !== "function" ||
    typeof gemm_f32_4x8 !== "function" ||
    typeof attn_head_f32_simd !== "function" ||
    typeof vocode_harmonic_chunk !== "function" ||
    typeof vocode_noise_chunk !== "function"
  ) {
    return 0;
  }
  if (abi_version() !== EXPECTED_ABI_VERSION) return 0;
  const base = arena_base();
  if (!(base >= 64 && base < 32768 && (base & 31) === 0)) return 0;

  const f32 = new Float32Array(mem.buffer);
  const u32 = new Uint32Array(mem.buffer);
  const count = 5, inputs = 3, outputs = 9, outPad = 16;
  const xPtr = base, wPtr = base + 256, bPtr = base + 512, yPtr = base + 768;
  const x = new Float32Array(count * inputs);
  const w = new Float32Array(outputs * inputs);
  const b = new Float32Array(outputs);
  for (let i = 0; i < x.length; i++) x[i] = (i % 7) - 3;
  for (let i = 0; i < w.length; i++) w[i] = ((i * 3) % 5) - 2;
  for (let i = 0; i < b.length; i++) b[i] = i * 0.5;

  f32.set(x, xPtr >>> 2);
  packWeightsPanel8(w, outputs, inputs, f32, wPtr >>> 2);
  f32.fill(0, bPtr >>> 2, (bPtr >>> 2) + outPad);
  f32.set(b, bPtr >>> 2);

  for (const useBias of [true, false]) {
    f32.fill(-999, yPtr >>> 2, (yPtr >>> 2) + count * outputs + 8);
    gemm_f32_4x8(xPtr, count, wPtr, useBias ? bPtr : 0, outputs, inputs, yPtr);
    for (let t = 0; t < count; t++) {
      for (let o = 0; o < outputs; o++) {
        let exp = useBias ? b[o] : 0;
        for (let k = 0; k < inputs; k++) exp = Math.fround(exp + Math.fround(x[t * inputs + k] * w[o * inputs + k]));
        const got = f32[(yPtr >>> 2) + t * outputs + o];
        if (!Number.isFinite(got) || Math.abs(got - exp) > 1e-5) return 0;
      }
    }
    // Verify kernel never wrote past logical output end (no 544-over-541 style overflow).
    if (f32[(yPtr >>> 2) + count * outputs] !== -999) return 0;
  }

  // Self-test attn_head_f32_simd on count=5, width=8 (tests 4-row tile + 1-row tail + SIMD softmax + P*V).
  {
    const ac = 5, aw = 8, aScale = 1 / Math.sqrt(aw);
    const qPtr = base + 2048, kPtr = qPtr + 256, vPtr = kPtr + 256, outPtr = vPtr + 256;
    const kpPtr = outPtr + 256, scPtr = kpPtr + 512;
    const qArr = new Float32Array(ac * aw), kArr = new Float32Array(ac * aw), vArr = new Float32Array(ac * aw);
    for (let i = 0; i < ac * aw; i++) {
      qArr[i] = ((i * 7) % 13 - 6) * 0.1;
      kArr[i] = ((i * 11) % 17 - 8) * 0.1;
      vArr[i] = ((i * 5) % 19 - 9) * 0.1;
    }
    f32.set(qArr, qPtr >>> 2);
    f32.set(kArr, kPtr >>> 2);
    f32.set(vArr, vPtr >>> 2);
    attn_head_f32_simd(qPtr, kPtr, vPtr, ac, aw, aScale, outPtr, kpPtr, scPtr);
    for (let t = 0; t < ac; t++) {
      const sc = new Float64Array(ac);
      let top = -Infinity, tot = 0;
      for (let j = 0; j < ac; j++) {
        let dot = 0;
        for (let d = 0; d < aw; d++) dot += qArr[t * aw + d] * kArr[j * aw + d];
        sc[j] = dot;
        if (dot > top) top = dot;
      }
      for (let j = 0; j < ac; j++) { sc[j] = Math.exp((sc[j] - top) * aScale); tot += sc[j]; }
      for (let d = 0; d < aw; d++) {
        let exp = 0;
        for (let j = 0; j < ac; j++) exp += (sc[j] / tot) * vArr[j * aw + d];
        const got = f32[(outPtr >>> 2) + t * aw + d];
        if (!Number.isFinite(got) || Math.abs(got - exp) > 1e-5) return 0;
      }
    }
  }

  // Self-test vocode_harmonic_chunk and vocode_noise_chunk on a 1-frame smoke input
  // honoring full buffer contracts (noise_chunk=640 floats) and exercising non-zero phase/u/v, all 4 lanes, and tails.
  {
    const tblPtr = base;
    const lo = 8, hi = 42, bandK = hi - lo + 1, hw = 261 + 8 * bandK;
    fillVocoderTables(f32, u32, tblPtr >>> 2, lo, hi);
    const workPtr = align32(tblPtr + VOC_TBL_BYTES);
    const hPtr = align32(workPtr + VOC_HARM_WORK_BYTES);
    const pPtr = align32(hPtr + 2 * hw * 4);
    const sPtr = align32(pPtr + (256 + 384) * 4); // >= max(384, 640) floats so both harmonic & noise contracts hold
    const wPtr = align32(sPtr + (256 + 512) * 4);
    f32.fill(0, hPtr >>> 2, (wPtr >>> 2) + 768);
    // Non-zero phase, u/v subband deltas, and impulses across all 4 subframe lanes + tail
    const hIdx = hPtr >>> 2;
    f32[hIdx + 256] = 1.5;
    f32[hIdx + hw + 256] = 1.5;
    f32[hIdx + 129 + 10] = 0.7; // non-zero phase -> exercises tanh + sincos
    f32[hIdx + 261 + 5] = 0.4;  // non-zero u delta -> exercises subband tanh
    f32[hIdx + 261 + 4 * bandK + 5] = -0.3; // non-zero v delta -> exercises subband phase tanh
    for (const pos of [16, 80, 144, 208, 240]) f32[(pPtr >>> 2) + 64 + pos] = 0.5;
    vocode_harmonic_chunk(tblPtr, hPtr, pPtr, 1, 1, lo, hi, sPtr, workPtr);
    let maxH = 0, energyH = 0;
    for (let i = 0; i < 256; i++) {
      const v = f32[(sPtr >>> 2) + 256 + i];
      if (!Number.isFinite(v)) return 0;
      const a = Math.abs(v);
      if (a > maxH) maxH = a;
      energyH += v * v;
    }
    if (!(maxH > 0.1 && maxH < 4.0 && energyH > 0.05)) return 0;

    // Noise branch: flat gain (g = 0 => exp(0) = 1), impulses at 4 distinct sample offsets (all lanes + tail)
    f32.fill(0, hPtr >>> 2, (wPtr >>> 2) + 768);
    const probes = [16, 80, 144, 240];
    for (const pos of probes) f32[(pPtr >>> 2) + 128 + pos] = 1.0;
    vocode_noise_chunk(tblPtr, hPtr, pPtr, 1, 1, 32, sPtr, wPtr, workPtr);
    for (const pos of probes) {
      const gotImp = f32[(sPtr >>> 2) + 128 + pos] / f32[(wPtr >>> 2) + 128 + pos];
      if (!Number.isFinite(gotImp) || Math.abs(gotImp - 1.0) > 1e-4) return 0;
    }
  }
  return base;
}

async function compileFromSource({ url, bytes, fetchImpl, signal } = {}) {
  if (bytes) {
    const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    return await WebAssembly.compile(view);
  }
  const resolved = url ? new URL(url, import.meta.url) : new URL("./tiny-voca-simd.wasm", import.meta.url);
  if (resolved.protocol === "file:") {
    const { readFile } = await import("node:fs/promises");
    const raw = await readFile(resolved);
    return await WebAssembly.compile(raw);
  }
  const doFetch = fetchImpl || globalThis.fetch;
  if (typeof doFetch !== "function") return null;
  const res = await (signal ? doFetch(resolved.href, { signal }) : doFetch(resolved.href));
  if (!res || !res.ok) return null;
  const ct = ((res.headers && typeof res.headers.get === "function" && res.headers.get("content-type")) || "")
    .split(";")[0]
    .trim()
    .toLowerCase();
  if (ct === "application/wasm" && typeof WebAssembly.compileStreaming === "function") {
    const fallbackRes = typeof res.clone === "function" ? res.clone() : null;
    try {
      return await WebAssembly.compileStreaming(res);
    } catch {
      if (fallbackRes) return await WebAssembly.compile(await fallbackRes.arrayBuffer());
      throw new Error("compileStreaming failed without cloneable response");
    }
  }
  return await WebAssembly.compile(await res.arrayBuffer());
}

/**
 * Initialize fixed-width WASM SIMD128 once. Safe in browser, Web Worker, and Node.
 * Never throws; returns true iff SIMD128 is supported, compiled, and self-tested.
 * On timeoutMs expiry, aborts any in-flight fetch and permanently disables SIMD so
 * later loads never stall on a wedged fetch or mix backends across reloads.
 */
export async function initSimd(options = {}) {
  if (simdDisabled) return false;
  const timeoutMs = typeof options?.timeoutMs === "number" && options.timeoutMs > 0 ? options.timeoutMs : 0;
  const isDefault = !options || (!options.url && !options.bytes && !options.fetchImpl);
  if (isDefault && compiledModule) return true;

  const controller = timeoutMs > 0 && typeof AbortController === "function" ? new AbortController() : null;
  let task;
  if (isDefault && defaultInitPromise) {
    task = defaultInitPromise;
  } else {
    task = (async () => {
      try {
        if (simdDisabled || !supportsWasmSimd128()) return false;
        const mod = await compileFromSource(controller ? { ...options, signal: controller.signal } : options);
        if (simdDisabled || !mod) return false;
        const base = selfTestModule(mod);
        if (simdDisabled || !base) return false;
        compiledModule = mod;
        cachedArenaBase = base;
        return true;
      } catch {
        return false;
      } finally {
        if (isDefault && defaultInitPromise === task) defaultInitPromise = null;
      }
    })();
    if (isDefault) defaultInitPromise = task;
  }

  if (timeoutMs > 0) {
    let timerId = null;
    let timedOut = false;
    const timed = new Promise((resolve) => {
      timerId = setTimeout(() => {
        timedOut = true;
        if (controller) controller.abort();
        disableSimd();
        resolve(false);
      }, timeoutMs);
    });
    try {
      const ok = await Promise.race([task, timed]);
      return timedOut ? false : ok;
    } finally {
      if (timerId !== null) clearTimeout(timerId);
    }
  }
  return task;
}

/**
 * Create a per-model fixed-capacity WASM arena (initial == maximum pages, zero memory.grow()).
 * Packs all requested linear layers once into 8-output SIMD panels.
 * Returns null if SIMD is inactive, memory is denied, or any check fails (caller uses pure-JS).
 */
export function createSimdBackend(
  layers,
  { maxTileRows = 256, maxScratchBytes = 2 * 1024 * 1024, maxAttnCount = 1536, maxAttnWidth = 0, vocoderConfig = null } = {},
) {
  if (simdDisabled || !compiledModule || !layers || !layers.length) return null;
  try {
    let maxIn = 0, maxOut = 0;
    for (let i = 0; i < layers.length; i++) {
      const l = layers[i];
      if (!l || !l.weight || !l.shape || l.shape.length < 2) return null;
      const outputs = l.shape[0], inputs = l.shape[1];
      if (!Number.isInteger(outputs) || !Number.isInteger(inputs) || outputs <= 0 || inputs <= 0) return null;
      if (l.weight.length < outputs * inputs) return null;
      if (l.bias && l.bias.length < outputs) return null;
      if (inputs > maxIn) maxIn = inputs;
      if (outputs > maxOut) maxOut = outputs;
    }

    const rowBytes = (maxIn + maxOut) * 4;
    let tileRows = Math.min(maxTileRows, Math.max(4, Math.floor(maxScratchBytes / Math.max(rowBytes, 1)) & ~3));
    if (tileRows < 4) tileRows = 4;

    const base = cachedArenaBase;
    if (!(base >= 64 && (base & 31) === 0)) return null;

    const hasVocoder = isSupportedPulseVocosConfig(vocoderConfig);
    const vocLo = hasVocoder ? (vocoderConfig.vocos_band || [8, 42])[0] : 0;
    const vocHi = hasVocoder ? (vocoderConfig.vocos_band || [8, 42])[1] : 0;
    const vocBandK = hasVocoder ? (vocHi - vocLo + 1) : 0;
    const vocHw = hasVocoder ? (261 + 8 * vocBandK) : 0;
    const vocNoiseCep = hasVocoder ? vocoderConfig.noise_cep : 0;
    const vocGw = hasVocoder ? (vocNoiseCep + 4) : 0;

    // Unified shared scratch region (reused sequentially across GEMM, downstream Attention, and B2 Vocoder):
    // sized to max(gemm, attn, vocoder) so B2 reuses B1b's existing scratch (~440 KB <= ~1.0 MB) at +0 extra scratch!
    const xBytes = align32(tileRows * maxIn * 4);
    const yBytes = align32(tileRows * maxOut * 4);
    const gemmScratchBytes = xBytes + yBytes;
    const attnMaxPad = Math.ceil(maxAttnCount / 8) * 8;
    const attnScratchBytes = maxAttnWidth > 0
      ? align32(maxAttnCount * maxAttnWidth * 4) * 4 + align32(attnMaxPad * maxAttnWidth * 4) + align32(4 * maxAttnCount * 4)
      : 0;
    let vocScratchBytes = 0;
    if (hasVocoder) {
      const harmNeed = align32(VOC_HARM_WORK_BYTES)
        + align32((VOC_CHUNK_FRAMES + 1) * vocHw * 4)
        + align32((VOC_CHUNK_FRAMES * 256 + 128) * 4)
        + align32((VOC_CHUNK_FRAMES * 256 + 512) * 4);
      const noiseNeed = align32(VOC_NOISE_WORK_BYTES)
        + align32(VOC_CHUNK_FRAMES * vocGw * 4)
        + align32((VOC_CHUNK_FRAMES * 256 + 384) * 4)
        + align32((VOC_CHUNK_FRAMES * 256 + 512) * 4) * 2;
      vocScratchBytes = Math.max(harmNeed, noiseNeed);
    }
    const scratchBytes = Math.max(gemmScratchBytes, attnScratchBytes, vocScratchBytes);

    let offset = base; // Strictly above Rust's stack/static data; biasPtr=0 unambiguously means null bias.
    const scratchBase = offset;
    const xPtr = scratchBase;
    const yPtr = scratchBase + xBytes;
    offset += scratchBytes;

    let vocTblPtr = 0;
    if (hasVocoder) {
      vocTblPtr = offset;
      offset += align32(VOC_TBL_BYTES);
    }

    const meta = new Map();
    for (let i = 0; i < layers.length; i++) {
      const l = layers[i];
      const outputs = l.shape[0], inputs = l.shape[1];
      const outPad = Math.ceil(outputs / 8) * 8;
      const wPtr = offset;
      offset += align32(outPad * inputs * 4);
      let bPtr = 0;
      if (l.bias) {
        bPtr = offset;
        offset += align32(outPad * 4);
      }
      if (offset > 0x40000000) return null; // Guard 32-bit WASM linear address space (max 1 GiB)
      meta.set(l, { wPtr, bPtr, outputs, inputs, outPad });
    }

    const pages = Math.ceil(offset / 65536);
    const memory = new WebAssembly.Memory({ initial: pages, maximum: pages });
    const instance = new WebAssembly.Instance(compiledModule, { env: { memory } });
    const gemm = instance.exports.gemm_f32_4x8;
    const attnHead = instance.exports.attn_head_f32_simd;
    const vocodeHarmonic = instance.exports.vocode_harmonic_chunk;
    const vocodeNoise = instance.exports.vocode_noise_chunk;
    if (
      typeof gemm !== "function" ||
      typeof attnHead !== "function" ||
      typeof vocodeHarmonic !== "function" ||
      typeof vocodeNoise !== "function"
    ) {
      return null;
    }

    // Fixed-size memory (initial === maximum): f32/u32 views can never be detached by memory.grow().
    const f32 = new Float32Array(memory.buffer);
    const u32 = new Uint32Array(memory.buffer);
    if (hasVocoder) {
      fillVocoderTables(f32, u32, vocTblPtr >>> 2, vocLo, vocHi);
    }
    for (const [layer, entry] of meta) {
      packWeightsPanel8(layer.weight, entry.outputs, entry.inputs, f32, entry.wPtr >>> 2);
      if (layer.bias && entry.bPtr) {
        const bIdx = entry.bPtr >>> 2;
        f32.fill(0, bIdx, bIdx + entry.outPad);
        f32.set(layer.bias, bIdx);
      }
    }

    const xIdx = xPtr >>> 2;
    const yIdx = yPtr >>> 2;

    return {
      arenaBytes: pages * 65536,
      scratchBytes,
      tileRows,
      vocoderActive: hasVocoder,
      has(layer) {
        return !simdDisabled && meta.has(layer);
      },
      canVocode(c) {
        if (simdDisabled || !hasVocoder || !isSupportedPulseVocosConfig(c)) return false;
        const band = c.vocos_band || [8, 42];
        return band[0] === vocLo && band[1] === vocHi && c.noise_cep === vocNoiseCep;
      },
      vocodeFilters(c, h, g, pulses, noise, frames) {
        if (!Number.isInteger(frames) || frames <= 0) throw new RangeError(`invalid vocode frames: ${frames}`);
        const samples = frames * 256;
        if (h.length !== frames * vocHw) {
          throw new Error(`pulse_vocos head width mismatch: got ${h.length}, expected ${frames * vocHw}`);
        }
        if (g.length < frames * vocGw || pulses.length < samples || noise.length < samples) {
          throw new RangeError("SIMD vocode buffer bounds mismatch");
        }
        const out = new Float32Array(samples);

        // --- Pass 1: Harmonic branch (pulse_vocos 256/512, 4-lane SoA, chunked in shared scratch) ---
        const hWorkPtr = scratchBase;
        const hChunkPtr = align32(hWorkPtr + VOC_HARM_WORK_BYTES);
        const pChunkPtr = align32(hChunkPtr + (VOC_CHUNK_FRAMES + 1) * vocHw * 4);
        const hSumPtr = align32(pChunkPtr + (VOC_CHUNK_FRAMES * 256 + 128) * 4);
        const hChunkIdx = hChunkPtr >>> 2;
        const pChunkIdx = pChunkPtr >>> 2;
        const hSumIdx = hSumPtr >>> 2;

        for (let f0 = 0; f0 < frames; f0 += VOC_CHUNK_FRAMES) {
          const f1 = Math.min(frames, f0 + VOC_CHUNK_FRAMES);
          const df = f1 - f0;
          const isFinal = f1 === frames ? 1 : 0;

          // Copy h[f0..f1] plus the lookahead row min(f1, frames-1)
          f32.set(h.subarray(f0 * vocHw, f1 * vocHw), hChunkIdx);
          const nextRow = f1 < frames ? f1 : frames - 1;
          f32.set(h.subarray(nextRow * vocHw, (nextRow + 1) * vocHw), hChunkIdx + df * vocHw);

          // Copy pulses centered so pulses_chunk[64 + s] == pulses[f0*256 + s], zero-padded outside [0, samples)
          const pLen = df * 256 + 128;
          const pStart = f0 * 256 - 64;
          const pEnd = pStart + pLen;
          if (pStart >= 0 && pEnd <= samples) {
            f32.set(pulses.subarray(pStart, pEnd), pChunkIdx);
          } else {
            f32.fill(0, pChunkIdx, pChunkIdx + pLen);
            const srcLo = Math.max(0, pStart);
            const srcHi = Math.min(samples, pEnd);
            if (srcHi > srcLo) {
              f32.set(pulses.subarray(srcLo, srcHi), pChunkIdx + (srcLo - pStart));
            }
          }

          // Seed overlap-add carry from previous chunk (if f0 > 0) and zero remaining sum_chunk
          const sumLen = df * 256 + 512;
          if (f0 === 0) {
            f32.fill(0, hSumIdx, hSumIdx + sumLen);
          } else {
            f32.fill(0, hSumIdx + 512, hSumIdx + sumLen);
          }

          try {
            vocodeHarmonic(vocTblPtr, hChunkPtr, pChunkPtr, df, isFinal, vocLo, vocHi, hSumPtr, hWorkPtr);
          } catch (err) {
            throw new SimdTrapError(err);
          }

          const startIdx = f0 === 0 ? 256 : 0;
          const endIdx = isFinal ? df * 256 + 256 : df * 256;
          const outStart = f0 === 0 ? 0 : (f0 - 1) * 256;
          if (endIdx > startIdx) {
            out.set(f32.subarray(hSumIdx + startIdx, hSumIdx + endIdx), outStart);
          }
          if (!isFinal) {
            f32.copyWithin(hSumIdx, hSumIdx + df * 256, hSumIdx + df * 256 + 512);
          }
        }

        // --- Pass 2: Noise cepstral branch (256-pt, pad=1, 4-lane SoA, chunked in shared scratch) ---
        const nWorkPtr = scratchBase;
        const gChunkPtr = align32(nWorkPtr + VOC_NOISE_WORK_BYTES);
        const nChunkPtr = align32(gChunkPtr + VOC_CHUNK_FRAMES * vocGw * 4);
        const nSumPtr = align32(nChunkPtr + (VOC_CHUNK_FRAMES * 256 + 384) * 4);
        const nWtPtr = align32(nSumPtr + (VOC_CHUNK_FRAMES * 256 + 512) * 4);
        const gChunkIdx = gChunkPtr >>> 2;
        const nChunkIdx = nChunkPtr >>> 2;
        const nSumIdx = nSumPtr >>> 2;
        const nWtIdx = nWtPtr >>> 2;

        for (let f0 = 0; f0 < frames; f0 += VOC_CHUNK_FRAMES) {
          const f1 = Math.min(frames, f0 + VOC_CHUNK_FRAMES);
          const df = f1 - f0;
          const isFinal = f1 === frames ? 1 : 0;

          f32.set(g.subarray(f0 * vocGw, f1 * vocGw), gChunkIdx);

          // Copy noise centered so noise_chunk[128 + s] == noise[f0*256 + s], zero-padded outside [0, samples)
          const nLen = df * 256 + 384;
          const nStart = f0 * 256 - 128;
          const nEnd = nStart + nLen;
          if (nStart >= 0 && nEnd <= samples) {
            f32.set(noise.subarray(nStart, nEnd), nChunkIdx);
          } else {
            f32.fill(0, nChunkIdx, nChunkIdx + nLen);
            const srcLo = Math.max(0, nStart);
            const srcHi = Math.min(samples, nEnd);
            if (srcHi > srcLo) {
              f32.set(noise.subarray(srcLo, srcHi), nChunkIdx + (srcLo - nStart));
            }
          }

          const sumLen = df * 256 + 512;
          if (f0 === 0) {
            f32.fill(0, nSumIdx, nSumIdx + sumLen);
            f32.fill(0, nWtIdx, nWtIdx + sumLen);
          } else {
            f32.fill(0, nSumIdx + 256, nSumIdx + sumLen);
            f32.fill(0, nWtIdx + 256, nWtIdx + sumLen);
          }

          try {
            vocodeNoise(vocTblPtr, gChunkPtr, nChunkPtr, df, isFinal, vocNoiseCep, nSumPtr, nWtPtr, nWorkPtr);
          } catch (err) {
            throw new SimdTrapError(err);
          }

          const startIdx = f0 === 0 ? 128 : 0;
          const endIdx = isFinal ? df * 256 + 128 : df * 256;
          const outStart = f0 === 0 ? 0 : f0 * 256 - 128;
          for (let idx = startIdx, o = outStart; idx < endIdx; idx++, o++) {
            out[o] += f32[nSumIdx + idx] / f32[nWtIdx + idx];
          }
          if (!isFinal) {
            f32.copyWithin(nSumIdx, nSumIdx + df * 256, nSumIdx + df * 256 + 256);
            f32.copyWithin(nWtIdx, nWtIdx + df * 256, nWtIdx + df * 256 + 256);
          }
        }

        return out;
      },
      canAttn(count, width) {
        if (simdDisabled || count <= 0 || width <= 0) return false;
        const pad = Math.ceil(count / 8) * 8;
        const need = align32(count * width * 4) * 4 + align32(pad * width * 4) + align32(4 * count * 4);
        return need <= scratchBytes;
      },
      attnHeadInto(queries, keys, valuesRowMajor, count, width, scale, mixed, channels, headOffset) {
        if (simdDisabled) return false;
        if (!Number.isInteger(count) || !Number.isInteger(width) || count <= 0 || width <= 0) {
          throw new RangeError(`invalid attn shape: count=${count} width=${width}`);
        }
        const qwBytes = align32(count * width * 4);
        const kpBytes = align32((Math.ceil(count / 8) * 8) * width * 4);
        const scBytes = align32(4 * count * 4);
        if (qwBytes * 4 + kpBytes + scBytes > scratchBytes) return false;
        const elems = count * width;
        if (queries.length < elems || keys.length < elems || valuesRowMajor.length < elems || mixed.length < count * channels) {
          throw new RangeError("SIMD attn bounds mismatch");
        }
        const qPtr = scratchBase;
        const kPtr = qPtr + qwBytes;
        const vPtr = kPtr + qwBytes;
        const outPtr = vPtr + qwBytes;
        const kpPtr = outPtr + qwBytes;
        const scPtr = kpPtr + kpBytes;

        f32.set(queries.subarray(0, elems), qPtr >>> 2);
        f32.set(keys.subarray(0, elems), kPtr >>> 2);
        f32.set(valuesRowMajor.subarray(0, elems), vPtr >>> 2);
        try {
          attnHead(qPtr, kPtr, vPtr, count, width, scale, outPtr, kpPtr, scPtr);
        } catch (err) {
          throw new SimdTrapError(err);
        }
        const oIdx = outPtr >>> 2;
        for (let t = 0; t < count; t++) {
          mixed.set(f32.subarray(oIdx + t * width, oIdx + (t + 1) * width), t * channels + headOffset);
        }
        return true;
      },
      linearInto(layer, x, count, yOut) {
        if (simdDisabled) return null;
        const entry = meta.get(layer);
        if (!entry) return null;
        if (!Number.isInteger(count) || count < 0) throw new RangeError(`invalid count: ${count}`);
        if (count === 0) return yOut;
        const { wPtr, bPtr, outputs, inputs } = entry;
        const totalIn = count * inputs, totalOut = count * outputs;
        if (x.length < totalIn || yOut.length < totalOut) {
          throw new RangeError(`SIMD linear bounds mismatch: count=${count} in=${inputs} out=${outputs}`);
        }
        // Prevent multi-tile writes to yOut from clobbering future input rows if views alias the same buffer.
        let src = x;
        if (x.buffer === yOut.buffer) {
          const xStart = x.byteOffset, xEnd = xStart + totalIn * 4;
          const yStart = yOut.byteOffset, yEnd = yStart + totalOut * 4;
          if (xStart < yEnd && yStart < xEnd) src = x.slice(0, totalIn);
        }
        for (let t = 0; t < count; t += tileRows) {
          const rows = t + tileRows <= count ? tileRows : count - t;
          const inCount = rows * inputs;
          const outCount = rows * outputs;
          f32.set(src.subarray(t * inputs, t * inputs + inCount), xIdx);
          try {
            gemm(xPtr, rows, wPtr, bPtr, outputs, inputs, yPtr);
          } catch (err) {
            throw new SimdTrapError(err);
          }
          yOut.set(f32.subarray(yIdx, yIdx + outCount), t * outputs);
        }
        return yOut;
      },
    };
  } catch {
    // Gracefully fall back to pure JS on denied WASM memory or instantiation failure.
    return null;
  }
}
