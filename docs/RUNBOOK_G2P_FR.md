# Runbook d'intégration — TinyVoca French « Model-Only » (`FrenchG2P` CTC + Micro-TN)

Ce runbook documente l'architecture, la distillation, l'entraînement (Kaggle 2× T4 `fp16` en priorité, ou Colab L4 `bf16`), l'export et l'intégration du frontend neuronal français `FrenchG2P` dans `yoch/tiny-voca` (`V2-F` / `pulse_vocos`), sans `espeak-ng`, sans `dizione`, sans Pyodide et sans ONNX Runtime Web à l'exécution.

---

## 1. Fichiers intégrés dans le dépôt

| Fichier | Rôle |
| --- | --- |
| `src/tiny_voca/g2p_fr.py` | Modèle PyTorch `FrenchG2P` (`125` classes CTC, `upsample=3`), Micro-TN déterministe (`prepare_french_structure_for_g2p`, `normalize_french_for_g2p`, `MICRO_TN_VERSION = 4`), `load_g2p_checkpoint`, `OnnxFrenchG2P`, `load_g2p`, `export_g2p_onnx` (FP32 + INT8 per-channel) |
| `scripts/build_g2p_corpus_fr.py` | Constructeur de corpus CC0 (~600k phrases : Common Voice FR + 90k Lexique383 contextualisées + 65k templates combinatoires sans chevauchement 4-gramme avec les suites de test) + split `val` 100 % naturel |
| `scripts/train_g2p_fr.py` | Pipeline complet : `check-teacher` (audité Lexique383+ipa-dict, `272/272 = 100 %` E01) → `build-data` (anti-fuite canonique + `<unk>` filtrés + `fr_core_news_lg` + pool `spawn`) → `train` (`--amp auto/fp16/bf16`, SM≥8, augmentation majuscules non accentuées, sélection sur dev) → `eval` |
| `scripts/eval_g2p_fr_oracles.py` | Validateur multi-oracles indépendant d'eSpeak (`Lexique383` CNRS + `ipa-dict` Wiktionnaire + parité Node.js GGUF `Q8_0` + synthèse audio `.wav`) |
| `scripts/export_g2p_gguf.py` | Export GGUF v3 standalone (`F32` ou `Q8_0` sur toutes matrices 2D) et fusion en un seul fichier avec `TinyVoca` (`--merge-gguf`, vérifie la correspondance exacte des 54 symboles + écrit `g2p.frontend_version` / `g2p.micro_tn_version`) |
| `js/g2p_fr.js` | Runtime JS pur (zéro dépendance) : Micro-TN JS Unicode (parité `0` diff vs Python sur 434 cas repo + suite fuzz accentuée), GEMM bloqué 4×2, pool borné, cache RoPE, `fromGGUF()`, `prepareFrenchStructure`/`sentencesFr`/`finishedFr`/`fitSentenceFr`/`utterancesOfFr` |
| `js/say_fr.mjs` | CLI Node.js tout-en-un chargeant un unique GGUF fusionné (`TinyVoca` + `FrenchG2P`) → fichier WAV 16 bits |
| `js/worker_fr.js` | Web Worker ES-module drop-in remplaçant `web/public/worker.js` (même protocole `postMessage`, zéro Pyodide / zéro ORT WASM, file `loadPromise`, retry sur énoncé trop long) |
| `tests/test_g2p_fr.py` | Suite de validation Python + ONNX + Node.js (Micro-TN 434 cas + 36 cas fuzz Python↔JS, bijection CTC 125 classes, ONNX FP32/INT8 dynamique, teacher POS/post-fixes, anti-fuite, GGUF fusionné + `worker_fr.js`) |

Vérification locale (sans `espeak-ng` ni GPU) :

```bash
PYTHONPATH=src:tests .venv/bin/python -m unittest -v tests/test_g2p_fr.py
```

---

## 2. Synthèse d'architecture & budgets

- **Compatibilité stricte** : cible l'inventaire gelé `v2f_fr5v_115k` (`54` symboles, `FRONTEND_VERSION = 4`), zéro ré-entraînement acoustique requis pour la phase 1.
- **Sonde de ponctuation validée sur `v2f_fr5v_115k`** : `,` (17–31 trames), `;` (18–40), `:` (21–38), `—` (16–24), `…` (17–24) produisent tous de vraies pauses sur les 5 voix (`F1`, `M1`, `GF2`, `NM`, `SW`). Le teacher conserve donc la vraie ponctuation.
- **Modèles `FrenchG2P` validés (v2, 4 blocs, `dropout=0,05`, `Q8_0` complet sur toutes matrices 2D)** :
  - **`g2p_4blk_v2`** (`C=160, FF=448`, `903 357` params) : **`1,00 Mo`** seul / **`7,09 Mo`** fusionné avec `v2f_fr5v_115k` (`val PER = 0,054 %`, `E01 = 266/272 = 97,79 %`, `0/272` diff ONNX FP32 & INT8).
  - **`g2p_4blk_wide_v2` (recommandé)** (`C=192, FF=512`, `1 249 789` params) : **`1,37 Mo`** seul / **`7,47 Mo`** fusionné (`val PER = 0,049 %`, `stress = 99,98 %`, `<sp> F1 = 99,72 %`, ponctuation `100,00 %`, `exact_full = 98,42 %`, **`E01 = 270/272 = 99,26 % (PER = 0,10 %)`** — supérieur à `espeak-ng v4` `267/272`, **`98,89 %`** sur les 3 868 mots de consensus CNRS `Lexique383` + Wiktionnaire `ipa-dict`, **`0/272` diff ONNX FP32/INT8 et JS GGUF `Q8_0`**, `11,9 ms`/phrase et `20–24×` temps réel bout-en-bout en JS pur, démarrage à froid `21 ms`).
  - Tête CTC conjointe : `125` classes = `blank` + `13` non-phonèmes (`<sp>`, 12 ponctuations) + `37 PHONES × 3 stress` (`0, 1, 2`).

---

## 3. Distillation & entraînement (Kaggle 2× T4 en priorité, ou Colab L4)

### Étape 3.1 — Mesurer le plafond du teacher (sur machine avec `espeak-ng` + spaCy)

```bash
PYTHONPATH=src python3 scripts/train_g2p_fr.py check-teacher \
  --use-spacy-pos \
  --spacy-model fr_core_news_md
```

(Le script retombe automatiquement sur `fr_core_news_sm` si `fr_core_news_md` n'est pas installé.)

### Étape 3.2 — Construire le corpus et distiller train + dev naturel (anti-fuite automatique)

Construire d'abord les fichiers texte bruts (avec un fichier `val` 100 % naturel, disjoint du train et des templates) :

```bash
PYTHONPATH=src python3 scripts/build_g2p_corpus_fr.py \
  --output data/texts_fr.txt \
  --val-output data/val_texts_fr.txt \
  --val-count 5500
```

`build-data` exclut ensuite automatiquement (correspondance exacte, normalisée, canonique sans ponctuation et empreintes SHA-256) toutes les phrases de :
- `tests/french_phoneme_benchmark.json` (272 cas E01),
- `tests/french_golden_cases.json`, `tests/french_simple_cases.json`, `tests/french_e02_prosody_sentences.json`,
- `docs/experiments/v1_fr5v_test_reserve.json` (184 empreintes SHA-256 de la réserve test).

```bash
PYTHONPATH=src python3 scripts/train_g2p_fr.py build-data \
  --texts data/texts_fr.txt \
  --val-texts data/val_texts_fr.txt \
  --output data/g2p_fr_train.jsonl \
  --val-output data/g2p_fr_val.jsonl \
  --val-count 5000 \
  --upsample 3 \
  --use-spacy-pos
```

Vérifier `dropped_len_pct` dans le résumé JSON imprimé en fin de commande (`< 0.1 %` attendu).

### Étape 3.3 — Entraîner `FrenchG2P`

Sur **Kaggle 2× T4** (deux expériences en **parallèle** via `&` + `wait`, une par GPU — ex. 4 blocs sur `cuda:0` et 6 blocs sur `cuda:1` en `fp16` + `GradScaler` ; ou lancer directement `python3 scripts/kaggle_g2p_fr_train.py`) :

```bash
# GPU 0 : 4 blocs (903k params, 1.33 MB Q8_0)
PYTHONPATH=src python3 scripts/train_g2p_fr.py train \
  --train data/g2p_fr_train.jsonl \
  --val data/g2p_fr_val.jsonl \
  --benchmark tests/french_phoneme_benchmark.json \
  --output runs/g2p_fr_4blk \
  --device cuda:0 --amp fp16 \
  --steps 60000 --batch-size 256 --lr 1.2e-3 \
  --blocks convnext:1,attn,convnext:2,attn \
  --log-every 500 --eval-every 4000 > train_4blk.log 2>&1 &

# GPU 1 : 6 blocs (~1.30M params, ~1.76 MB Q8_0)
PYTHONPATH=src python3 scripts/train_g2p_fr.py train \
  --train data/g2p_fr_train.jsonl \
  --val data/g2p_fr_val.jsonl \
  --benchmark tests/french_phoneme_benchmark.json \
  --output runs/g2p_fr_6blk \
  --device cuda:1 --amp fp16 \
  --steps 60000 --batch-size 256 --lr 1.0e-3 \
  --blocks convnext:1,attn,convnext:2,attn,convnext:4,attn \
  --log-every 500 --eval-every 4000 > train_6blk.log 2>&1 &

wait
```

Sur **Colab L4** : `--amp auto` sélectionne automatiquement `bf16`. En cas d'interruption, reprendre avec `--resume runs/g2p_fr_4blk/g2p_last.pt`.

Note : la sélection de `g2p_best.pt` s'effectue strictement sur `--val` (PER + exact-match complet `(ids, stress)`), jamais sur E01.

### Étape 3.4 — Évaluer le checkpoint retenu

```bash
PYTHONPATH=src python3 scripts/train_g2p_fr.py eval \
  --checkpoint runs/g2p_fr_4blk/g2p_best.pt \
  --val data/g2p_fr_val.jsonl \
  --benchmark tests/french_phoneme_benchmark.json
```

---

## 4. Export & packaging GGUF `Q8_0` (fusionné) et ONNX (FP32 / INT8)

### Fusion avec `v2f_fr5v_115k` en un unique GGUF `Q8_0`

```bash
PYTHONPATH=src python3 scripts/export_g2p_gguf.py \
  --checkpoint runs/g2p_fr_4blk/g2p_best.pt \
  --merge-gguf path/to/tiny-voca-french-q8_0.gguf \
  --output dist/tiny-voca-fr-v2f-g2p-q8_0.gguf
```

L'exporteur refuse la fusion si le vocabulaire `vocab` de `config.json` dans le GGUF acoustique ne correspond pas bit à bit aux 54 symboles de `FrenchG2P`.

### Export ONNX (FP32 + INT8 per-channel, tête CTC conservée en FP32)

```python
from tiny_voca.g2p_fr import load_g2p_checkpoint, export_g2p_onnx

g2p = load_g2p_checkpoint("runs/g2p_fr_4blk/g2p_best.pt")
export_g2p_onnx(g2p, "dist/g2p_fr_fp32.onnx", quantize_int8_path="dist/g2p_fr_int8.onnx")
```

---

## 5. Intégration applicative (Node.js, Navigateur, Python)

### Node.js

```bash
node js/say_fr.mjs "Bonjour ! M. Dupont a rendez-vous le 14/07/2026 à 18h30." \
  --file dist/tiny-voca-fr-v2f-g2p-q8_0.gguf \
  --voice F1 \
  --output test_fr.wav
```

### Navigateur (Web Worker ES module, zéro Pyodide / zéro ORT WASM)

Servir `tiny-voca.js`, `g2p_fr.js` et `worker_fr.js` côte à côte (ex. dans `web/public/`) et passer l'URL absolue du GGUF résolue par rapport à `document.baseURI` :

```js
const worker = new Worker(new URL("./worker_fr.js", document.baseURI), { type: "module" });
worker.postMessage({
  type: "load",
  url: new URL("assets/tiny-voca-fr-q8_0.gguf", document.baseURI).href,
});
```

### Python (zéro `espeak-ng` via `tiny_voca.infer --g2p` ou `set_neural_g2p`)

```bash
# CLI Python sans espeak-ng (accepte .pt ou .onnx FP32/INT8)
PYTHONPATH=src python3 -m tiny_voca.infer \
  --checkpoint path/to/v2f_fr5v_115k.pt \
  --g2p dist/g2p_4blk_wide_v2_int8.onnx \
  --text "Bonjour ! Rendez-vous le 14/07/2026 à 18h30." \
  --voice F1 --output out.wav
```

```python
from tiny_voca.text import phonemize, set_neural_g2p

set_neural_g2p("dist/g2p_4blk_wide_v2_int8.onnx")  # ou g2p_4blk_wide_v2_best.pt
ph = phonemize("Bonjour ! Rendez-vous à 18h30.")
# ph.symbols, ph.ids, ph.stress, ph.unknown (zéro appel espeak-ng)
```

---

## 6. Invariants & garde-fous

1. **Ordre Micro-TN avant `NFKC`** : apostrophes typographiques (`´`, `` ` ``…), `nº`/`n°`, fractions mixtes (`1½`) et vulgaires (`½`), exposants (`m²`, `cm³`, `10²`) et `µ` sont traités *avant* `NFKC`.
2. **Frontières Unicode en JS** : aucun `\b` ou `\w` nu dans `js/g2p_fr.js` (toutes les frontières utilisent `(?<![\p{L}\p{N}_])` / `(?![\p{L}\p{N}_])` avec `/u`).
3. **Parité stricte Python ↔ JS** : toute modification de `prepare_french_structure_for_g2p` / `normalize_french_for_g2p` doit être reportée à l'identique dans `js/g2p_fr.js` et re-validée par `tests/test_g2p_fr.py` (434 cas repo + 36 cas fuzz).
4. **Topologie `tokenize()`** : `<sp>` uniquement entre phonèmes, jamais avant/après ponctuation, pas de ponctuation dupliquée, `<bos>`/`<eos>` encadrants, `NothingToPronounce` levé si aucun phonème prononçable.
