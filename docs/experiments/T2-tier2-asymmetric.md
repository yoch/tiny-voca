# T2 — Architecture « Tier 2 asymétrique » : revue du patch et premier essai (F1 + M1)

État au 2 décembre 2026. Branche `exp/tier2-asymmetric`, créée depuis `fr-rules-1123` (`3c36976`).
Ce document s'adresse à l'auteur du patch `tier2_asymmetric_fr1123.patch` et de son runbook : ce qui a été
appliqué, corrigé, mesuré et entendu, et ce qui reste ouvert.

## 1. Résumé

- Le patch s'applique sans conflit sur `3c36976`. Les tests existants et les 5 tests de `tests/test_tier2.py`
  passent (51 tests, plus 1 test ajouté ici).
- **Un bug a été trouvé et corrigé dans la distillation** : le professeur recevait les index de voix de l'élève.
  Avec l'ordre de voix du `tier2_config_fr5v.json` fourni (F1, GF2, M1, NM, SW) face à celui de fr5v (F1, M1, GF2,
  NM, SW), le professeur aurait parlé avec la voix GF2 pendant que l'élève apprenait M1, et inversement (section 3).
- **La distillation n'a pas été utilisée** : le professeur proposé, le modèle publié fr5v 90k, grésille sur les voix
  graves (M1, NM), et distiller ses cepstres risquerait de transmettre le défaut. Décision du propriétaire du projet.
- **Premier essai** : Tier 2 sur 2 voix (F1, M1), sans distillation, 35k pas sur une seule L4 en bf16, 3 h 05.
  À l'aveugle, à 35k, il sonne comme le modèle publié à 90k sur 2 paires sur 3, et un peu moins bien que fr5v au
  même nombre de pas sur M1. Verdict libre : « pas mal mais ça manque encore de finesse ».
- Une reprise de 35k à 90k est en cours (même recette, résultat à venir).

## 2. Ce qui a été appliqué

- Le patch tel quel (`config.py`, `model.py`, `export.py`, `train.py`, `tests/test_tier2.py`).
- La correction de la distillation (section 3) et un test qui échoue sans elle.
- `configs/tier2_fr5v.json` : la config fournie, avec **l'ordre de voix de fr5v** (F1, M1, GF2, NM, SW).
  2 466 491 paramètres ; l'empreinte acoustique est celle des données fr5v, donc les features existantes servent
  sans être recalculées.

Vérifications : `test_tier2`, `test_aperiodicity`, `test_filter_pad`, `test_model`, `test_export`,
`test_export_optimized`, `test_p6`, `test_p4` et `test_infer` passent (`PYTHONPATH=src:tests python -m unittest ...`).
Un essai miniature sur CPU (2 processus `torchrun`, professeur aux voix rangées autrement, GAN, reprise) est passé :
la distillation est calculée et journalisée, la reprise fonctionne, et une reprise sans `--distill-from` est refusée.

## 3. Le bug de la distillation

Dans `TrainingSystem.objective`, `batch["speakers"]` contient l'index de chaque voix **dans la config de l'élève**
(`data.py` : `c.speakers.index(row["speaker"])`). Le patch passait ces index tels quels à
`teacher_model.encode` / `teacher_model.expand`. Dès que les deux configs ne rangent pas les voix dans le même ordre,
le professeur produit les cepstres et la prosodie d'une autre voix.

Correction (`src/tiny_voca/train.py`) :

- `objective` traduit les index par nom : `teacher_model.config.speakers.index(v)` pour chaque voix de l'élève ;
- `main()` refuse un professeur à qui il manque une voix de l'élève, ou dont `vocab_size`, `hop`, `cep_causal`,
  `cep_anti`, `noise_cep`, `synth_hop` ou `noise_hop` diffèrent ;
- la recette enregistre l'empreinte de la config du professeur (`distill_teacher`), donc `--resume` refuse un autre
  professeur.

Test : `test_distillation_maps_teacher_voices_by_name` construit deux professeurs identiques aux voix rangées
différemment et vérifie que la perte de distillation est la même. Sans la correction : écart de 0,04 ; avec : égalité.

## 4. Remarques sur le runbook

- **`--max-seconds` vaut 3 600 par défaut** : la commande du runbook ne le précise pas, et l'entraînement se serait
  arrêté au bout d'une heure. Ici : `--max-seconds 36000`.
- `--gan-start 8000 --gan-ratio 0.7 --teacher-final 0` sont déjà les valeurs par défaut : la recette Tier 2 revient
  à fr5v plus `--gan-scale-every 8` (plus la distillation, non utilisée).
- **Lot global** : avec `--distributed`, chaque rang prend 1/N de `--batch-frames` et de `--max-batch`. Le lot
  global de fr5v est donc 9 000 trames / 32 phrases. Sur un seul GPU, les valeurs par défaut donnent le même lot.
- `filter_pad 2` : sur le vocodeur seul (PyTorch CPU, 4,3 s d'audio), 30 ms → 42 ms (× 1,4), et 49 ms avec
  l'apériodicité. Pas « ~2× ».
- bf16 sur T4 : exact, le T4 n'a pas de bf16 matériel. Cet essai a tourné sur une L4.
- Le grésillement de M1/NM ne vient pas de l'auto-attention de la pile acoustique : il est déjà audible dans
  d'autres configurations (voir `V1-vocoder-diagnostics.md`). Tier 2 vise la taille et la vitesse.

## 5. Premier essai : protocole

| Élément | Valeur |
|---|---|
| Code | `3c36976` + patch + correction (section 3) |
| Config | `configs/tier2_fr5v.json` restreint à `speakers: ["F1", "M1"]` |
| Données | annotations fr5v (règles phonétiques v3), lignes F1 et M1 : 22 917 en entraînement (~20 h), 373 en validation |
| Recette | défauts fr5v (lot 9 000 trames / 32, GAN à 8k, warmup 1 000, demi-vie du LR 100k) + `--amp bf16 --gan-scale-every 8 --compact-cache` |
| Distillation | aucune |
| Matériel | 1 × NVIDIA L4 (Colab), torch 2.14 |
| Étapes | 0 → 35k (`--steps 35000 --max-seconds 36000`), puis reprise `--resume` 35k → 90k (en cours) |

Les features F1/M1 ont été reconstruites sur la VM à partir des sources Qwen (4 minutes, aucun fichier manquant).

## 6. Résultats mesurés

**Vitesse** (L4, bf16) : 10 it/s avant le GAN, puis 2,6 à 2,85 it/s pendant le GAN. 35k pas en 3 h 05. Repères :
fr5v 4,5 M sur 2 × T4 en fp32 tournait à ~0,97 it/s pendant le GAN. Un banc antérieur sur L4 donnait 1,29 it/s
au modèle 4,5 M en bf16 avec `--gan-scale-every 4`, mais avec un lot deux fois plus gros : la comparaison n'est
qu'indicative.

**Validation au pas 35k** (validation F1 + M1, sous-ensemble de 32 phrases) :

| Métrique | Tier 2, 35k | fr5v, 34,9k (validation 5 voix) |
|---|---:|---:|
| Distance mel, prosodie prédite | 0,506 | 0,593 |
| Distance mel, prosodie réelle | 0,484 | 0,578 |
| Erreur de pitch (demi-tons) | 1,37 | 2,03 |
| Précision des pauses | 0,984 | 0,977 |
| Précision du voisement | 0,965 | 0,964 |

**Ces deux colonnes ne se comparent pas** : les jeux de validation diffèrent (2 voix Qwen contre 5 voix, dont les
voix Gemini et SIWIS). Les courbes complètes (fr5v, réentraînement fr5v, Tier 2, ancien run fr20h F1+M1) sont dans
`t2_validation_curves.csv`.

**Écoute à l'aveugle au pas 35k** (un auditeur, téléphone ; paires de même niveau RMS, ordre tiré au hasard,
décodées par script) :

| Paire | Comparaison | Verdict |
|---|---|---|
| 1 | M1, phrase 1 : Tier 2 35k contre fr5v 35k | fr5v 35k plus propre |
| 2 | M1, phrase 3 : Tier 2 35k contre modèle publié (fr5v 90k) | pareil |
| 3 | repère (voix d'origine contre ajustement grésillant) | repère reconnu : page valide |
| 4 | F1, phrase 1 : Tier 2 35k contre modèle publié (fr5v 90k) | pareil |

Écoute libre (M1 phrase 2, F1 phrases 2 et 3) : « pas mal mais ça manque encore de finesse ».
Rien n'indique que le grésillement de M1 ait disparu : en paire 1, fr5v à 35k, qui grésille déjà, est jugé plus propre.

**Coût** : 8,1 unités Colab pour 0 → 35k.

## 7. Contexte : le grésillement des voix graves

En parallèle, fr5v a été réentraîné avec la table d'apériodicité fixe (1 kHz, part 0,5) sur M1 et NM,
`filter_pad 2` et le découplage de la prosodie dès le GAN (bras P de P6). À 35k, l'écoute à l'aveugle n'a pas
départagé l'ancien et le nouveau (« égalité partout » après réécoute), avec cette remarque : celle qui grésille le
moins souffle davantage. La prosodie découplée tient (pitch 1,98 contre 2,03 demi-tons, pauses 0,976 contre 0,977).
Ce run continue jusqu'à 70k. Le diagnostic détaillé est dans `V1-vocoder-diagnostics.md`.

## 8. Questions ouvertes

1. **D'où vient le manque de finesse ?** Peu de pas (35k sur 90k), largeur de trame de 144, champ réceptif de la
   pile acoustique (61 trames, environ 650 ms), ou absence d'attention dans cette pile. La reprise jusqu'à 90k
   répond à la première hypothèse.
2. **Une distillation sans cepstres ?** P0 a montré que le premier goulot est la prédiction de F0 (1,89 demi-ton
   d'erreur contre 0,33 pour le vocodeur). Distiller seulement la prosodie, ou distiller depuis un professeur au
   vocodeur propre, éviterait de transmettre le grésillement.
3. **Passage à 5 voix** : il faut aussi amener les features Gemini et SIWIS ; environ 11 h de L4 jusqu'à 90k.
4. **Export** : la parité PyTorch ↔ ONNX `--optimized` est testée sur des poids aléatoires (`test_tier2`), pas sur
   des poids entraînés ; la quantification INT8 et le RTF CPU n'ont pas été mesurés sur ce modèle.
5. **Chemin par défaut du vocodeur modifié** : le patch calcule la FFT du cepstre harmonique à cadence trame puis
   interpole le log-spectre, au lieu d'interpoler le cepstre. Par linéarité de la FFT c'est équivalent, et les
   tests passent, mais ce changement touche tous les modèles, y compris le modèle publié.
6. La comparaison avec `E06-compact-architecture.md`, qui retirait déjà 41 % des paramètres à WER égal, reste à
   faire : WER sur le protocole figé, puis réserve `v1_fr5v_test_reserve.json` pour un candidat final seulement.
