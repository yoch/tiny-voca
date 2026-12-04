// Parity check of the JS source-filter synthesis against PyTorch (written by tests/test_js_vocoder.py):
//   node js/test/vocode.mjs case.json   ->  prints {"max_abs": ..., "peak": ..., "length": ...}
import { readFileSync } from "node:fs";
import { vocode } from "../tiny-voca.js";

const data = JSON.parse(readFileSync(process.argv[2], "utf8"));
const audio = vocode(data.config, Float32Array.from(data.h), Float32Array.from(data.g), Float32Array.from(data.f0),
                     data.frames, Float32Array.from(data.noise), data.voice);
let maxAbs = 0, peak = 0;
for (let n = 0; n < audio.length; n++) {
  maxAbs = Math.max(maxAbs, Math.abs(audio[n] - data.reference[n]));
  peak = Math.max(peak, Math.abs(data.reference[n]));
}
console.log(JSON.stringify({ max_abs: maxAbs, peak, length: audio.length, expected: data.reference.length }));
