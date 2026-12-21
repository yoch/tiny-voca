// End-to-end parity check of TinyVoca.synthesize (js/tiny-voca.js) against PyTorch (written by tests/test_js_tier2.py):
//   node js/test/synth.mjs case.json
import { readFileSync } from "node:fs";
import { readGGUF, TinyVoca, vocode } from "../tiny-voca.js";

const data = JSON.parse(readFileSync(process.argv[2], "utf8"));
const voca = new TinyVoca(readGGUF(new Uint8Array(readFileSync(data.gguf)).buffer));
const noise = data.noise ? Float32Array.from(data.noise) : null;
const started = performance.now();
const result = voca.synthesize(data.ids, data.stress, { ...data.options, noise });
const ms = performance.now() - started;

let maxAbs = 0, peak = 0, maxF0Cents = 0, nnMaxAbs = null, rmsOut = 0, rmsRef = 0;
if (result.audio.length === data.reference.length) {
  for (let n = 0; n < result.audio.length; n++) {
    maxAbs = Math.max(maxAbs, Math.abs(result.audio[n] - data.reference[n]));
    peak = Math.max(peak, Math.abs(data.reference[n]));
    rmsOut += result.audio[n] * result.audio[n];
    rmsRef += data.reference[n] * data.reference[n];
  }
  rmsOut = Math.sqrt(rmsOut / result.audio.length);
  rmsRef = Math.sqrt(rmsRef / data.reference.length);
  for (let t = 0; t < result.f0.length; t++) {
    maxF0Cents = Math.max(maxF0Cents, Math.abs(1200 * Math.log2(result.f0[t] / data.f0[t])));
  }
  if (data.h && data.g) {
    const voice = typeof data.options.voice === "string" ? voca.voices.indexOf(data.options.voice) : (data.options.voice || 0);
    const pyHeadWithJsF0 = vocode(voca.config, Float32Array.from(data.h), Float32Array.from(data.g),
                                  result.f0, result.f0.length, noise, voice);
    nnMaxAbs = 0;
    for (let n = 0; n < result.audio.length; n++) {
      nnMaxAbs = Math.max(nnMaxAbs, Math.abs(result.audio[n] - pyHeadWithJsF0[n]));
    }
  }
}
console.log(JSON.stringify({
  durations: Array.from(result.durations),
  expected_durations: data.durations,
  length: result.audio.length,
  expected_length: data.reference.length,
  max_abs: maxAbs,
  nn_max_abs: nnMaxAbs,
  peak,
  rms_ratio: rmsRef > 0 ? rmsOut / rmsRef : 0,
  max_f0_cents: maxF0Cents,
  ms,
}));
