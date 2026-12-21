---
license: apache-2.0
language:
- fr
pipeline_tag: text-to-speech
tags:
- text-to-speech
- french
- onnx
- gguf
- tiny-voca
---
# tiny-voca-french (v2 — `pulse_vocos`, 2.53M)

A compact 5-voice French text-to-speech model built on
[tiny-voca](https://github.com/n4ze3m/tiny-voca). Compared to `french-v1` (4.53M
parameters, cepstral vocoder), **v2** uses an asymmetric Tier 2 backbone with a
`pulse_vocos` spectral-FIR harmonic vocoder (**2.53M parameters**, `-44%`),
eliminating the low-voice (`70–105 Hz`) buzz on `M1`/`NM` while running at
**~265× real time on 1 CPU thread** (`~450×` on 4 threads) in ONNX and
**~21× real time** in pure JavaScript (`GGUF Q8_0`, `6.1 MB`, zero dependencies).

- Architecture report: `docs/experiments/V2F-pulse-vocos-5v.md`
- Config: `configs/v2f_fr5v.json`

| | |
|---|---|
| Parameters | 2,530,726 |
| Vocoder | `pulse_vocos` (`synth_fft=512`, `synth_hop=128`, `vocos_band=[8, 42]`) |
| Voices | `F1`, `M1`, `GF2`, `NM` (female, male, female, male), `SW` (female) |
| Output | 24 kHz mono |
| Input | Text, converted to phonemes with eSpeak NG (`fr`, v1.51) + French rules v3 |
| Training | 115,000 steps from scratch on 55.6 h French speech (1 × L4 `bf16`) |
| Pretrained weights in the model | None |
| License | Apache-2.0 |

## Voices

| Voice | Gender | Source of the training audio |
|---|---|---|
| `F1` | female | Qwen3-TTS, designed from text description |
| `M1` | male | Qwen3-TTS, designed from text description |
| `GF2` | female | Gemini TTS, designed voice |
| `NM` | male | Gemini TTS, designed voice |
| `SW` | female | SIWIS French Speech Synthesis Database (CC BY 4.0, real studio speaker) |

## Files

| File | Size | Contents | SHA-256 |
|---|---:|---|---|
| `v2f_fr5v_115k.pt` | 10.18 MB | PyTorch weights, float32 (step 115,000) | `83cdc5e809baf72720ce0f4a7432395bbd7328b1046c7e5872fd22849e8a737c` |
| `onnx/v2f_fr5v_115k_opt_fp32.onnx` | 12.72 MB | Optimized ONNX graph, FP32, opset 17 | `c809d6ce787ad0606f07cc0da3be91ce004df12910a074b8684e94c83b83f2c6` |
| `onnx/v2f_fr5v_115k_opt_int8.onnx` | 5.83 MB | Dynamic INT8 (per-channel trunk; heads & DSP kept FP32) | `b334101574cc19adbc5e29a3dfb99379cd06a520451bd3e081a44dc2ac8ca26e` |
| `gguf/v2f_fr5v_115k_f32.gguf` | 10.14 MB | Pure JS GGUF v3, float32 | `2235ebb942f41b48196d8052611d27b71a6acc2620e8ba27ddc26e22bd8582ca` |
| `gguf/v2f_fr5v_115k_q8.gguf` | 6.09 MB | Pure JS GGUF v3, GGML Q8_0 | `e490407164bfb3fa4c59b9b8080b632ced921dbd56bbb0ce6c35db62a5dbcc3d` |
| `config.json` | 1.1 KB | Model configuration (`configs/v2f_fr5v.json`) | |

## Benchmarks & Parity

Measured on Apple Silicon CPU across all 5 voices (`v2f_fr5v_115k` vs `french-v1` `4.53M`):

- **Deep M1 (20 low-pitch utterances, 70–105 Hz):** mel `0.455` vs `0.467`, STFT `1.191` vs `1.272`, phrase-final
  250 ms noise-to-harmonic `-19.2 dB` vs `-9.2 dB` (`10 dB` cleaner).
- **Held-out 200-utterance reserve:** `0 / 200` clipping (`peak > 1.0`) vs `5 / 200` for v1; mean relative duration
  error `6.19 %` vs `7.39 %`.
- **Exact pitch control:** `+3 st` error `+0.02 st`, `-3 st` error `+0.11 st`.
- **Runtime parity (5-voice mean DTW-mel L1; same-model noise floor = `0.112`):**
  - ONNX FP32 vs PyTorch: `0.00016` (`262–265× RT` 1t, `431–475× RT` 4t)
  - ONNX INT8 vs FP32: `0.1592` (`266–271× RT` 1t, `405–456× RT` 4t)
  - JS GGUF f32 vs PyTorch: `0.00010`
  - JS GGUF Q8_0 vs PyTorch: `0.1287` (`20.5–21.5× RT` pure Node JS)

## Usage

### PyTorch

```bash
python -m tiny_voca.infer \
  --checkpoint v2f_fr5v_115k.pt \
  --voice M1 \
  --text "Bonjour ! Ceci est tiny voca, version 2." \
  --output bonjour.wav
```

### ONNX Runtime (FP32 or INT8)

```python
import numpy as np
import onnxruntime as ort
import soundfile as sf
from tiny_voca.text import encode, phonemize

# Inputs: tokens [1, N], stress [1, N], voice [1] (0=F1, 1=M1, 2=GF2, 3=NM, 4=SW),
# speed [1], pitch_shift [1], pitch_range [1]
sess = ort.InferenceSession("onnx/v2f_fr5v_115k_opt_int8.onnx")
one = lambda v: np.array([v], dtype=np.float32)
ids, stress = encode(phonemize("Bonjour ! Ceci est tiny voca."))
audio, durations = sess.run(None, {
    "tokens": np.array([ids], dtype=np.int64),
    "stress": np.array([stress], dtype=np.int64),
    "voice": np.array([1], dtype=np.int64),
    "speed": one(1.0),
    "pitch_shift": one(0.0),
    "pitch_range": one(1.0),
})
audio = audio[0]
audio = audio * min(1.0, 0.99 / max(float(np.abs(audio).max()), 1e-6))
sf.write("bonjour.wav", audio, 24000)
```

### Pure JavaScript (`js/tiny-voca.js`)

```js
import { readFileSync } from "node:fs";
import { readGGUF, TinyVoca } from "./js/tiny-voca.js";

const voca = new TinyVoca(readGGUF(new Uint8Array(readFileSync("gguf/v2f_fr5v_115k_q8.gguf")).buffer));
const { audio } = voca.synthesize(ids, stress, { voice: "M1" }); // 24 kHz Float32Array
```

## License and Attribution

Apache-2.0 for code and weights. The `SW` voice is trained on the SIWIS French
Speech Synthesis Database (CC BY 4.0):

> Pierre-Edouard Honnet, Alexandros Lazaridis, Philip N. Garner and Junichi
> Yamagishi. The SIWIS French Speech Synthesis Database – Design and recording
> of a high quality French database for speech synthesis. Idiap-Internal-RR-06-2017.
> Data: https://doi.org/10.7488/ds/1705

## Citation

```bibtex
@software{nazeem2026tinyvoca,
  author = {Nazeem, Muhammed},
  title  = {tiny-voca: a 4.5M-parameter two-voice English text-to-speech model},
  year   = {2026},
  url    = {https://huggingface.co/n4ze3m/tiny-voca}
}
```
