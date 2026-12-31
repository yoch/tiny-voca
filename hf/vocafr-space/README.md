---
title: VocaFR
emoji: 🔊
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
header: mini
pinned: true
license: apache-2.0
models:
- ymelka/vocafr
thumbnail: https://huggingface.co/spaces/ymelka/vocafr/resolve/main/og.png
short_description: Voix françaises neuronales en local, dès 3,14 Mo
tags:
- text-to-speech
- french
- gguf
- webassembly
---

# VocaFR — Démo locale dans le navigateur

Synthèse vocale neuronale française **24 kHz** exécutée 100 % sur votre appareil :

- **VocaFR** (`4,92 Mo`, 6 voix : Claire, Camille, Sophie, Thomas, David, Bruno)
- **VocaFR Lite** (`3,14 Mo`, 4 voix : Camille, Sophie, David, Bruno)

Zéro serveur d'inférence, zéro `eSpeak NG` au runtime, accélération WebAssembly SIMD128 optionnelle (`16 Ko`) avec repli automatique en JavaScript pur.

- Modèle, extraits audio et documentation : **[ymelka/vocafr](https://huggingface.co/ymelka/vocafr)**
- Code source : **[yoch/tiny-voca](https://github.com/yoch/tiny-voca)**
- Licences et attributions : **[LICENSES.md](./LICENSES.md)**
