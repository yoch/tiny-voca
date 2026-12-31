---
license: apache-2.0
language:
- fr
pipeline_tag: text-to-speech
tags:
- text-to-speech
- tts
- french
- gguf
- tiny-voca
- g2p
- javascript
- webassembly
- on-device
---

# VocaFR

**Six French voices in one 4.92 MB file.** VocaFR is a 24 kHz neural text-to-speech model designed to run 100% locally in the browser or on CPU. Its French phonemizer (`FrenchG2P`), acoustic model, and harmonic vocoder ship together inside a single GGUF file. **VocaFR Lite** packs four voices into **3.14 MB**.

### [▶ Try VocaFR live in your browser](https://huggingface.co/spaces/ymelka/vocafr)

No account, no API key, and no inference server: all text stays on the user's device.

---

## Listen

All samples synthesize the exact same sentence locally at 24 kHz:

> *Le rendez-vous est fixé à 14h42 au 25 rue Victor Hugo.*

| Voice | Register | Edition | Sample |
|---|---|---|---|
| **Claire** | Female · warm (~235 Hz) | Standard | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/standard/claire.wav"></audio> |
| **Camille** | Female · precise (~170 Hz) | Standard | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/standard/camille.wav"></audio> |
| | | Lite | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/lite/camille.wav"></audio> |
| **Sophie** | Female · composed (~217 Hz) | Standard | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/standard/sophie.wav"></audio> |
| | | Lite | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/lite/sophie.wav"></audio> |
| **Thomas** | Male · direct (~109 Hz) | Standard | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/standard/thomas.wav"></audio> |
| **David** | Male · natural (~100 Hz) | Standard | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/standard/david.wav"></audio> |
| | | Lite | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/lite/david.wav"></audio> |
| **Bruno** | Male · deep (~96 Hz) | Standard | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/standard/bruno.wav"></audio> |
| | | Lite | <audio controls preload="none" src="https://huggingface.co/ymelka/vocafr/resolve/main/samples/lite/bruno.wav"></audio> |

---

## Editions

| | **VocaFR** (`vocafr-standard.gguf`) | **VocaFR Lite** (`vocafr-lite.gguf`) |
|---|---:|---:|
| Single-file size (`Q8_0` + `F16`) | **4.92 MB** | **3.14 MB** |
| Voices (24 kHz mono) | 6 (`claire`, `camille`, `sophie`, `thomas`, `david`, `bruno`) | 4 (`camille`, `sophie`, `david`, `bruno`) |
| Speed, WASM SIMD128¹ | **~53× real time** | **~79× real time** |
| Speed, pure JavaScript¹ | ~23× real time | ~34× real time |
| Cold load (in-memory GGUF)¹ | ~15 ms | ~6 ms |
| G2P PER (5,000 val sentences)² | **0.095%** (`270/272` E01) | **0.094%** (`270/272` E01) |
| Real-sentence liaison compliance (4,000 sents)² | **99.75%** (`38/38` E01 liaisons) | **99.8%** (`38/38` E01 liaisons) |
| Acoustic test mel / IPA PER | `0.512` / **`6.50%`** (`0.56%` cons. del.) | `0.539` / **`6.52%`** (**`0.46%`** cons. del.) |
| Runtime dependencies | None (pure JS + optional 16 KB WASM SIMD128) | None (pure JS + optional 16 KB WASM SIMD128) |
| License (code, weights, voices) | Apache-2.0 | Apache-2.0 |

¹ Measured single-threaded on desktop CPU (Apple M5 Pro, Node.js v26, end-to-end G2P + acoustic + vocoder). Speed varies by hardware, browser, and sentence length.<br>
² Measured against the project's audited French phonemization teacher on held-out Common Voice FR sentences rather than human phonetic transcription; measures text-to-phoneme fidelity, not audio naturalness.

---

## Quickstart: Browser / Node.js

Download an all-in-one GGUF and the zero-dependency JS/WASM runtime:

```bash
hf download ymelka/vocafr vocafr-standard.gguf --local-dir vocafr
hf download ymelka/vocafr --include "js/*" --local-dir vocafr
```

Serve `vocafr/` over HTTP and synthesize in a few lines of ES module JavaScript:

```js
import { initSimd } from "./js/simd.js";
import { readGGUF, TinyVoca } from "./js/tiny-voca.js";
import { fromGGUF, synthesizeSplitFr, utterancesOfFr } from "./js/g2p_fr.js";

await initSimd(); // optional 16 KB WASM SIMD128; silently falls back to pure JS
const file = readGGUF(await (await fetch("./vocafr-standard.gguf")).arrayBuffer());
const tts = new TinyVoca(file), g2p = fromGGUF(file);

export function speak(text, voice = "camille", speed = 1.0) {
  return utterancesOfFr(text, g2p, tts.config.max_tokens - 12)
    .flatMap((u) => synthesizeSplitFr(tts, g2p, u, { voice, speed }))
    .map(({ audio }) => audio); // Float32Array chunks, 24 kHz mono
}
```

For production UIs, run synthesis inside a Web Worker with streaming playback — see the complete worker and streaming player in the [live Space source](https://huggingface.co/spaces/ymelka/vocafr/tree/main).

Or directly from Node.js:

```bash
node vocafr/js/say_fr.mjs "Bonjour, la synthèse vocale tourne entièrement en local." \
  --file vocafr/vocafr-standard.gguf --voice camille --output bonjour.wav
```

---

## Quickstart: Python

Python inference uses the PyTorch checkpoints in `pytorch/` (not the GGUF bundles):

```bash
pip install "tiny-voca @ git+https://github.com/yoch/tiny-voca@v1.0.0"
hf download ymelka/vocafr --include "pytorch/*" --local-dir vocafr
python -m tiny_voca.infer \
  --checkpoint vocafr/pytorch/vocafr-standard.pt \
  --g2p vocafr/pytorch/g2p-fr.pt \
  --voice camille \
  --text "Bonjour, ravie de vous rencontrer." \
  --output bonjour.wav
```

---

## Repository Contents

- `vocafr-standard.gguf` — All-in-one 6-voice Standard model + embedded `FrenchG2P` (`4.92 MB`)
- `vocafr-lite.gguf` — All-in-one 4-voice Lite model + embedded `G2P-Flash` (`3.14 MB`)
- `js/` — Zero-dependency ES-module runtime (`tiny-voca.js`, `g2p_fr.js`, `kernels.js`, `simd.js`, `tiny-voca-simd.wasm`, `text.js`, `worker_fr.js`, `say_fr.mjs`)
- `pytorch/` — Inference-only PyTorch checkpoints for Python CLI usage
- `samples/` — Unedited 24 kHz mono WAV samples generated directly by the released GGUFs
- `checksums.sha256` — Full SHA-256 verification manifest for all release artifacts
- `LICENSE`, `LICENSES.md` — Apache-2.0 license text and file-level third-party attribution

---

## Architecture & Data Hygiene

1. **Deterministic Micro-TN + Neural Rhythmic FrenchG2P**: Numbers, times (`14h42`), dates, currencies, URLs, and acronyms are expanded deterministically before a lightweight ConvNeXt+RoPE CTC model predicts French phonemes, 3-level rhythmic phrase stress (`0/1/2`), and context-aware liaisons. Zero `eSpeak NG` at runtime.
2. **Source-Filter `pulse_vocos` Acoustic Model**: A compact transformer predicts phone durations, F0 pitch, energy, and spectral filter parameters driving a pitch-synchronous pulse train + cepstral noise synthesizer at 24 kHz.
3. **Optional Fixed-Width WASM SIMD128 (`16.3 KB` / `6.65 KB` gzip)**: A `#![no_std]` Rust micro-kernel accelerates downstream GEMMs, fused self-attention, and 4-lane SoA vocoder FFTs inside a fixed-size memory arena (zero `memory.grow()`, automatic pure-JS fallback on any unsupported browser or engine).
4. **Data Hygiene**:
   - All six voices are synthetic (no real human voice recordings).
   - Pitch targets extracted offline (`pYIN` for Standard v1.0, neural `TorchFCPE` [MIT] for Lite) and aligned via CTC with silence-aware pause boundaries and acoustic optional-liaison verification.
   - All evaluation suites are strictly separated from G2P training corpora via exact, normalized, and 4-gram deduplication.

---

## Limitations

- French only; fixed roster of six voices (no zero-shot voice cloning).
- Rare proper nouns, foreign loanwords, and ambiguous abbreviations may occasionally be mispronounced.
- Automatic phonemic and spectral metrics do not replace human listening evaluation.

Please disclose when audio is synthetically generated and do not use these voices to deceive or impersonate.

---

## Attribution & Licenses

VocaFR's weights and first-party code are released under **Apache-2.0** (see [`LICENSES.md`](./LICENSES.md) for the complete file-level inventory).

| Component | Role | License |
|---|---|---|
| [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Muhammed Nazeem) | Upstream architecture and base runtime VocaFR is built on | Apache-2.0 |
| [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) & [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Offline synthetic voice design and training audio | Apache-2.0 |
| [TorchFCPE](https://github.com/CNChTu/FCPE) | Offline neural pitch extraction | MIT |
| Mozilla Common Voice FR text | G2P training & held-out validation sentences | CC0-1.0 |
| eSpeak NG 1.51, spaCy, Wiktionary, Lexique383 | Offline G2P teacher and lexical auditing (zero runtime code/tables shipped) | See [`LICENSES.md`](./LICENSES.md) |

## Citation

```bibtex
@software{melka_vocafr_2027,
  author = {Melka, Yoch},
  title  = {VocaFR: Compact On-Device French Text-to-Speech},
  year   = {2027},
  url    = {https://huggingface.co/ymelka/vocafr}
}
```
