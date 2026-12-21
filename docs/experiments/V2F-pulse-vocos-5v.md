# V2-F — Vocodeur `pulse_vocos` 5 voix (`fr5v`, 2,53 M paramètres)

État au 21 décembre 2026. Branche `exp/tier2-asymmetric`, sur base `006abcb`.

## 1. Résumé

Le modèle français publié (`ymelka/tiny-voca-french`, Tier 1, `4,53 M` params, `90k` pas) présente un grésillement
marqué sur les voix graves (`M1`, `NM`, 70–105 Hz). L'architecture compacte Tier 2 (`2,47 M`, vocodeur cepstral)
accélère nettement l'inférence mais conserve ce grésillement ; la montée de `gan_ratio` à `6,0` en Session 3 (`125k`)
provoque en outre un étouffement/souffle prononcé en fin de phrase (`tail N/H = -5,8 dB`, `HF>3k = +7,6 dB`).

L'architecture **`V2-F` (`harmonic_mode = "pulse_vocos"`)** remplace la tête cepstrale par une tête spectrale directe
amplitude + phase avec résidus sous-trame sur bande basse/médium (`vocos_band = [8, 42]`), filtrée par convolution
linéaire à fenêtre complémentaire (`synth_fft = 512`, `synth_hop = 128`, `harmonic_conv_fft = 1024`).

- **Budget :** `2 530 726` paramètres (`-44 %` vs Tier 1 `4,53 M`), config [`configs/v2f_fr5v.json`](../../configs/v2f_fr5v.json).
- **Entraînement 5 voix (`F1, M1, GF2, NM, SW`, 55,6 h) :** 3 sessions sur 1 × NVIDIA L4 (`bf16`), `0 → 55k → 100k → 125k`,
  rampe `gan_ratio 0,7 → 2,4` sur `90k..115k` puis `10k` de consolidation, coût total `40,20` unités Colab.
- **Checkpoint retenu : `step 115 000`** (`r = 2,40`).
  - Bat `Publié T1 90k` en écoute aveugle sur les phrases graves `M1` (`2V–1É–1D`, unique défaite liée à une virgule
    ambiguë sur `F1`) et bat/égale `125k` (`1V–3É–0D`).
  - **Zéro souffle/étouffement en fin de phrase** (`tail N/H = -19,2 dB`, `13,4 dB` plus propre que `T2 5v 125k` et
    `10,0 dB` plus propre que `Publié T1 90k`).
  - **Zéro écrêtage** sur la réserve de test de 200 phrases (`0/200` vs `5/200` sur `T1` et `15/200` sur `V2-F 125k`) et
    meilleure erreur de durée (`6,19 %` vs `7,39 %`).
  - **Contrôle F0 exact** (`+3 st` : `+0,02 st`, `-3 st` : `+0,11 st`) ; sidebands `93,75 Hz = -93,2 dBc` / `187,5 Hz = -82,9 dBc`.
- **Runtimes :**
  - ONNX FP32 (`12,72 MB`) : parité bit-exacte (`DTW-mel = 0,00016`), **`262–265× RT` (1t) / `431–475× RT` (4t)**.
  - ONNX INT8 per-channel (`5,83 MB`, 33 `MatMul` du tronc uniquement, têtes et DSP en FP32) : `DTW-mel = 0,159`
    (bruit de fond `0,112`), **`266–271× RT` (1t) / `405–456× RT` (4t)**.
  - JS pur GGUF Q8_0 (`6,09 MB`) : `DTW-mel = 0,129` (5 voix), **`20,5–21,5× RT`** sur Node CPU (sans WASM ni dépendance).

## 2. Architecture et correctifs code

- `src/tiny_voca/config.py`, `src/tiny_voca/model.py` : support des modes harmoniques `cepstral_phase`,
  `cepstral_phase_subband` (`V2-G`), `pulse_vocos` (`V2-F`) et `harmonic_fir_taps` (`V2-D`).
- `src/tiny_voca/train.py` : garde `torch.autocast(..., enabled=False)` autour de `self.spectral(wave.float(), ...)`
  pour conserver le produit matriciel du banc mel strictement en FP32 sous `--amp bf16`.
- `src/tiny_voca/export.py` : export ONNX standard et `--optimized` pour `pulse_vocos` et modes FIR/spectraux.
- `js/tiny-voca.js`, `js/pack.mjs`, `js/test/synth.mjs` : port complet Tier 2 + `pulse_vocos` + packing GGML Q8_0
  vérifié en parité bout-en-bout (`tests/test_js_tier2.py`, `tests/test_v2_vocoders.py`, `tests/test_fir_vocoder.py`).
- Revue Codex sur le diff complet : 0 P0/P1, 3 P2 corrigés (compensation `fir_taper` à l'init FIR, rejet avant dispatch
  des modes harmoniques contradictoires en JS, garde `DataView.prototype.setFloat16` pour Node < 24). Suite de 61 tests
  Python/ONNX/JS au vert (`60 ok, 1 skipped`).

## 3. Recette d'entraînement 5 voix

| Élément | Valeur |
|---|---|
| Config | `configs/v2f_fr5v.json` (`2 530 726` params, `pulse_vocos`, `vocos_band=[8, 42]`) |
| Données | `fr5v` (règles phonétiques v3), 58 557 phrases train (~55,6 h), 914 val |
| Précision & lot | `--amp bf16`, `batch_frames=9000`, `max_batch=32`, `--gan-scale-every 8` |
| Protection prosodie | `--separate-prosody-clip --prosody-grad-scale 0.5 --distill-from t2_5v_s3_125k --distill-mode prosody --distill-weight 0.5` |
| Rampe GAN | `--gan-start 8000 --gan-ratio 0.7 --gan-ratio-schedule 90000:0.7,115000:2.4` |
| Sessions Colab L4 | S1 `0 → 55k` (`15,47 u.`), S2 `55k → 100k` (`14,25 u.`), S3 `100k → 125k` (`10,48 u.` incl. relance) — total `40,20 u.` |

## 4. Courbe de validation & évaluation acoustique

### 4.1 Validation 5 voix (50 phrases)

| Pas | `gan_ratio` | `tf_mel` | `pred_mel` | `pred_stft` | `dur_err` | `pshape` | `spr` | `disc` | `gnp` | `gna` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 55k | 0,70 | 0,5282 | 0,5487 | 1,2591 | 0,0770 | 0,0504 | 1,034 | 0,357 | 3,44 | 7,67 |
| 90k | 0,70 | 0,5193 | 0,5359 | 1,2370 | 0,0723 | 0,0479 | 1,023 | 0,298 | 2,58 | 8,01 |
| 100k | 1,38 | 0,5326 | 0,5498 | 1,2528 | 0,0728 | 0,0491 | 1,048 | 0,351 | 2,81 | 8,10 |
| 105k | 1,72 | 0,5316 | 0,5501 | 1,2553 | 0,0753 | 0,0466 | 1,027 | 0,376 | 3,89 | 9,14 |
| **115k** | **2,40** | **0,5433** | **0,5627** | **1,2659** | **0,0751** | **0,0470** | **1,059** | **0,376** | **2,44** | **12,50** |
| 125k | 2,40 | 0,5315 | 0,5503 | 1,2542 | 0,0767 | 0,0484 | 1,055 | 0,390 | 2,83 | 8,33 |

### 4.2 Deep M1 (20 phrases graves 70–105 Hz) & F1 (10 phrases) + sonde de souffle

Prétraitement teacher-forced identique à `data.py` (`continuous_pitch` + `voiced_vowels=True`). Sonde de souffle :
rapport bruit/harmonique sur les 250 ms voisés finaux (`tail N/H`, `HF>3k`).

| Modèle | M1 `mel` | M1 `stft` | M1 `int N/H` | M1 `tail N/H` | M1 `HF>3k` | F1 `mel` | F1 `stft` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Publié T1 90k` (`4,5M`) | 0,4667 | 1,2721 | -16,4 dB | -9,2 dB | +3,4 dB | 0,4794 | 1,0873 |
| `T2 5v 125k` (`2,5M`) | 0,5094 | 1,3070 | -15,2 dB | -5,8 dB | +7,6 dB | 0,4948 | 1,0873 |
| `V2-F 90k` (`r=0,7`) | 0,4283 | 1,1895 | -27,4 dB | -25,4 dB | -5,9 dB | 0,4507 | 1,0565 |
| `V2-F 100k` (`r=1,4`) | 0,4425 | 1,1927 | -24,8 dB | -21,6 dB | -3,2 dB | 0,4646 | 1,0698 |
| **`V2-F 115k`** (`r=2,4`) | **0,4552** | **1,1911** | **-24,3 dB** | **-19,2 dB** | **-1,8 dB** | **0,4746** | **1,0794** |
| `V2-F 125k` (`r=2,4`) | 0,4436 | 1,1934 | -24,1 dB | -17,9 dB | -0,9 dB | 0,4599 | 1,0595 |

### 4.3 Réserve de test (200 phrases, `v1_fr5v_test_reserve.json`)

| Modèle | Non-finis | Clips `>1,0` | `peak p95` | `dur_err` moy. | `dur_ratio` | `RMS` méd. |
|---|---:|---:|---:|---:|---:|---:|
| `Publié T1 90k` | 0 | 5 | 0,972 | 7,39 % | 0,943 | -17,13 dB |
| `T2 5v 125k` | 0 | 5 | 0,964 | 6,76 % | 0,953 | -18,06 dB |
| **`V2-F 115k`** | **0** | **0** | **0,928** | **6,19 %** | **0,966** | **-17,34 dB** |
| `V2-F 125k` | 0 | 15 | 1,028 | 6,45 % | 0,969 | -17,36 dB |

Balayage du seuil de pause sur les virgules (506 virgules en val, 167 en réserve) : baisser le seuil (`0,50 → 0,20`)
laisse l'exactitude en réserve inchangée (`81,4 %`) tout en montant les fausses pauses (`51,4 % → 67,6 %`). Le seuil
standard `0,50` est conservé.

## 5. Livrables `v2f_fr5v_115k` & parité multi-runtimes

Quantification ONNX INT8 retenue : **`int8_trunk33_pc`** (33 `MatMul` linéaires du tronc en QInt8 per-channel,
`reduce_range=True` ; 12 `MatMul` dynamiques/DSP + 4 têtes scalaires/durée/prosodie + 2 têtes vocodeur conservés en
FP32). En comparaison, la quantification per-tensor dégradait `F1` à `0,448` DTW-mel contre `0,156` en per-channel.

| Fichier | Taille | DTW-mel moy. (5 voix) | Vitesse CPU | SHA-256 (16 car.) |
|---|---:|---:|---|---|
| `v2f_fr5v_115k.pt` | 10,18 MB | réf. (bruit de fond `0,112`) | `71× RT` (PyTorch) | `83cdc5e809baf727` |
| `v2f_fr5v_115k_opt_fp32.onnx` | 12,72 MB | `0,00016` | `262–265×` (1t) / `431–475×` (4t) | `c809d6ce787ad060` |
| `v2f_fr5v_115k_opt_int8.onnx` | 5,83 MB | `0,1592` (`0,149–0,175`) | `266–271×` (1t) / `405–456×` (4t) | `b334101574cc19ad` |
| `v2f_fr5v_115k_f32.gguf` | 10,14 MB | `0,00010` | JS pur f32 | `2235ebb942f41b48` |
| `v2f_fr5v_115k_q8.gguf` | 6,09 MB | `0,1287` (`0,067–0,161`) | `20,5–21,5× RT` (Node JS pur) | `e490407164bfb3fa` |

Écoute de contrôle finale (`FP32` vs `INT8` vs `JS Q8_0`, 6 phrases sur les 5 voix) validée par l'auditeur.
