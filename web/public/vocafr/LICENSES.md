# Licenses & Attribution

This distribution contains VocaFR's weights and runtime alongside third-party open-source components and web fonts.

## Runtime & Weights (shipped)

| File(s) | Role | License | Attribution / Notice |
|---|---|---|---|
| `assets/vocafr-standard.gguf`, `assets/vocafr-lite.gguf` | VocaFR acoustic models (`pulse_vocos`) + embedded neural `FrenchG2P` weights (`Q8_0`/`F16`) | Apache-2.0 | Yoch Melka; built on [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca) |
| `lib/tiny-voca.js`, `lib/player.js` | GGUF reader, neural acoustic runtime, streaming WebAudio player (modified from upstream) | Apache-2.0 | Upstream: Muhammed Nazeem ([n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)); modifications by Yoch Melka |
| `lib/g2p_fr.js`, `lib/kernels.js`, `lib/simd.js`, `lib/tiny-voca-simd.wasm` | Neural FrenchG2P JS runtime, pure-JS DSP kernels, optional Rust `no_std` WASM SIMD128 accelerator (`16 KB`) | Apache-2.0 | Yoch Melka ([yoch/tiny-voca](https://github.com/yoch/tiny-voca)) |
| `index.html`, `vocafr.css`, `vocafr.js`, `worker_vocafr.js`, `fonts.css`, `og.png` | VocaFR interactive web demo & Web Worker | Apache-2.0 | Yoch Melka |
| `fonts/bricolage-grotesque-*.woff2` | Bricolage Grotesque variable display font (subset from Google Fonts) | SIL OFL 1.1 | Copyright 2022 The Bricolage Grotesque Project Authors — see [`fonts/OFL-Bricolage-Grotesque.txt`](./fonts/OFL-Bricolage-Grotesque.txt) |
| `fonts/inter-*.woff2` | Inter variable UI/body font (subset from Google Fonts) | SIL OFL 1.1 | Copyright 2020 The Inter Project Authors — see [`fonts/OFL-Inter.txt`](./fonts/OFL-Inter.txt) |

## Offline Training & Data Preparation Provenance (not shipped at runtime)

No eSpeak NG binaries, data tables, Pyodide, or ONNX Runtime Web are shipped or required at runtime.

| Component | Offline Role | License |
|---|---|---|
| [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) & [VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign), [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Synthetic training audio generation for all 6 synthetic voices (`Claire`, `Camille`, `Sophie`, `Thomas`, `David`, `Bruno` — no real human recordings) | Apache-2.0 |
| [TorchFCPE](https://github.com/CNChTu/FCPE) | Neural fundamental frequency (F0) extraction during dataset preparation | MIT |
| [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | CTC forced alignment & acoustic quality auditing | Apache-2.0 |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | Automated ASR verification of synthetic training clips | MIT |
| Mozilla Common Voice FR sentence text | Natural French text corpus (train & held-out G2P validation) | CC0-1.0 |
| [eSpeak NG 1.51](https://github.com/espeak-ng/espeak-ng), [spaCy `fr_core_news_lg`](https://spacy.io/models/fr), Wiktionary `ipa-dict`, [Lexique383](http://www.lexique.org/) | Offline G2P teacher pipeline, syntactic liaison annotation, and independent lexical verification | GPL-3.0-or-later / MIT / CC BY-SA 4.0 (offline only; zero code or tables shipped) |
