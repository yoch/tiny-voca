# T2 — Architecture « Tier 2 asymétrique » : revue du patch et premier essai (F1 + M1)

État au 3 décembre 2026. Branche `exp/tier2-asymmetric`, créée depuis `fr-rules-1123` (`3c36976`).
Ce document s'adresse à l'auteur du patch `tier2_asymmetric_fr1123.patch` et de son runbook : ce qui a été
appliqué, corrigé, mesuré et entendu, et ce qui reste ouvert.

## 1. Résumé

- Le patch s'applique sans conflit sur `3c36976`. Les tests existants et ceux de `tests/test_tier2.py` passent
  (5 tests du patch, plus 2 ajoutés ici).
- **Un bug a été trouvé et corrigé dans la distillation** : le professeur recevait les index de voix de l'élève.
  Avec l'ordre de voix du `tier2_config_fr5v.json` fourni (F1, GF2, M1, NM, SW) face à celui de fr5v (F1, M1, GF2,
  NM, SW), le professeur aurait parlé avec la voix GF2 pendant que l'élève apprenait M1, et inversement (section 3).
- **La distillation n'a pas été utilisée** : le professeur proposé, le modèle publié fr5v 90k, grésille sur les voix
  graves (M1, NM), et distiller ses cepstres risquerait de transmettre le défaut. Décision du propriétaire du projet.
  Une option `--distill-mode prosody` a été ajoutée pour une éventuelle distillation de la prosodie seule (section 3).
- **Essai complet** : Tier 2 sur 2 voix (F1, M1), sans distillation, 90k pas sur une seule L4 en bf16
  (0 → 35k en 3 h 05, puis 35k → 90k en 5 h 58).
- **À 90k, à l'oreille** (un auditeur, à l'aveugle) : Tier 2 gagne toutes les paires non nulles contre le modèle publié
  (fr5v 90k, 4,5 M paramètres) et contre fr20h 75k (même données F1 + M1, 4,5 M) ; il progresse par rapport à 35k
  sur M1. **Le grésillement de M1 reste**, et fr20h 75k grésille aussi.
- **WER (protocole figé, wav2vec2)** : Tier 2 90k = fr20h 75k (+0,26 point sur WMT, IC [−0,56 ; +1,13]) ;
  1,36 point au-dessus de fr5v 90k (IC [+0,49 ; +2,28]), écart qui sépare déjà fr20h de fr5v (données, section 6.4).
- **Export** : parité PyTorch ↔ ONNX `--optimized` vérifiée sur les poids entraînés ; ONNX environ 2 fois plus
  rapide que le modèle publié sur CPU ; INT8 dynamique : 12,9 → 6,0 Mo, inaudible, sans gain de vitesse.
- **Proposition** : passer Tier 2 aux 5 voix fr5v (`configs/tier2_fr5v.json`), sans distillation (section 8).

## 2. Ce qui a été appliqué

- Le patch tel quel (`config.py`, `model.py`, `export.py`, `train.py`, `tests/test_tier2.py`).
- La correction de la distillation (section 3) et un test qui échoue sans elle.
- `--distill-mode {all,prosody}` (section 3) et son test.
- `configs/tier2_fr5v.json` : la config fournie, avec **l'ordre de voix de fr5v** (F1, M1, GF2, NM, SW).
  2 466 491 paramètres ; l'empreinte acoustique est celle des données fr5v, donc les features existantes servent
  sans être recalculées.
- `scripts/onnx_int8_bench.py` : parité ONNX, INT8 dynamique et vitesse CPU d'un checkpoint entraîné (section 6.3).

Vérifications : `test_tier2`, `test_aperiodicity`, `test_filter_pad`, `test_model`, `test_export`,
`test_export_optimized`, `test_p6`, `test_p4` et `test_infer` passent (`PYTHONPATH=src:tests python -m unittest ...`).
Un essai miniature sur CPU (2 processus `torchrun`, professeur aux voix rangées autrement, GAN, reprise) est passé :
la distillation est calculée et journalisée, la reprise fonctionne, et une reprise sans `--distill-from` est refusée.

## 3. La distillation : bug corrigé et mode « prosodie seule »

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

**`--distill-mode prosody`** : distille seulement la prosodie (F0, voisement, énergie) ; les têtes harmonique et de
bruit du vocodeur ne reçoivent aucun gradient du professeur, et seules les clés de config utiles à la prosodie sont
comparées (les tailles de cepstre peuvent différer). Le mode est enregistré dans la recette (absent = `all`), donc une
reprise garde le même mode. Test : `test_prosody_only_distillation_leaves_the_vocoder_heads_alone`.
`--distill-mode` sans `--distill-from` est refusé. Non utilisé dans les essais ci-dessous.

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
  d'autres configurations (voir `V1-vocoder-diagnostics.md`), et il reste audible avec Tier 2 (section 6.5).
- **Juge du WER** : le protocole figé du projet utilise wav2vec2 (`jonatasgrosman/wav2vec2-large-xlsr-53-french`)
  comme seul juge, pas Whisper. Les chiffres de la section 6.4 sont sur ce juge.

## 5. Protocole

| Élément | Valeur |
|---|---|
| Code | `3c36976` + patch + correction (section 3) |
| Config | `configs/tier2_fr5v.json` restreint à `speakers: ["F1", "M1"]` |
| Données | annotations fr5v (règles phonétiques v3), lignes F1 et M1 : 22 917 en entraînement (~20 h), 373 en validation |
| Recette | défauts fr5v (lot 9 000 trames / 32, GAN à 8k, warmup 1 000, demi-vie du LR 100k) + `--amp bf16 --gan-scale-every 8 --compact-cache` |
| Distillation | aucune |
| Matériel | 1 × NVIDIA L4 (Colab), torch 2.14 |
| Étapes | 0 → 35k (`--steps 35000 --max-seconds 36000`), puis reprise `--resume` 35k → 90k (`--steps 90000`), même recette |

Les features F1/M1 ont été reconstruites sur la VM à partir des sources Qwen (4 minutes, aucun fichier manquant),
à chaque session.

## 6. Résultats mesurés

### 6.1 Vitesse et coût d'entraînement

L4, bf16 : 10 it/s avant le GAN, puis 2,55 à 2,85 it/s pendant le GAN. 0 → 35k en 3 h 05, 35k → 90k en 5 h 58
(2,56 it/s en moyenne). Repères : fr5v 4,5 M sur 2 × T4 en fp32 tournait à ~0,97 it/s pendant le GAN. Un banc
antérieur sur L4 donnait 1,29 it/s au modèle 4,5 M en bf16 avec `--gan-scale-every 4`, mais avec un lot deux fois
plus gros : la comparaison n'est qu'indicative.

Coût : 8,1 unités Colab pour 0 → 35k, 17,0 pour 35k → 90k (dont environ 15 minutes de VM inactive avant libération).

### 6.2 Validation

**Tier 2 contre fr20h** (même architecture de départ que fr5v, 4,5 M, entraîné sur F1 + M1). Les deux sont validés
sur **les mêmes 373 phrases** (même audio, même texte), mais avec des annotations phonétiques différentes : règles v3
pour Tier 2, ancien frontend pour fr20h (tokens et durées ne coïncident sur aucune phrase). La comparaison est
proche, pas stricte. Valeurs au pas indiqué (sous-ensemble de validation de 32 phrases) :

| Pas | Run | Mel, prosodie prédite | Mel, prosodie réelle | Pitch (demi-tons) | Pauses | Voisement |
|---:|---|---:|---:|---:|---:|---:|
| 35k | Tier 2 | 0,506 | 0,484 | 1,37 | 0,984 | 0,965 |
| 35k | fr20h | 0,514 | 0,489 | 1,40 | 0,984 | 0,965 |
| 50k | Tier 2 | 0,504 | 0,483 | 1,35 | 0,984 | 0,965 |
| 50k | fr20h | 0,498 | 0,480 | 1,38 | 0,984 | 0,964 |
| 75k | Tier 2 | 0,488 | 0,470 | 1,36 | 0,982 | 0,966 |
| 75k | fr20h | 0,468 | 0,452 | 1,38 | 0,982 | 0,966 |
| 90k | Tier 2 | 0,481 | 0,463 | 1,39 | 0,984 | 0,965 |

fr20h s'arrête à 75k. Lecture : la prosodie (pitch, pauses, voisement) est au même niveau ; la distance mel de
Tier 2 est un peu plus haute à partir de 50k (+0,02 à 75k), et Tier 2 à 90k n'atteint pas fr20h à 75k. Les colonnes
fr5v (5 voix) ne se comparent pas à celles-ci : autre jeu de validation. Courbes complètes (fr5v, réentraînement
fr5v, Tier 2, fr20h) : `t2_validation_curves.csv`.

### 6.3 Export ONNX, INT8 et vitesse CPU

`scripts/onnx_int8_bench.py`, export `--optimized`, onnxruntime CPU. Parité et INT8 sur 5 phrases × 2 voix (F1, M1),
même bruit externe des deux côtés. INT8 : quantification dynamique des poids MatMul ; les nœuds des têtes
harmonique et de bruit, de la tête de prosodie et des projections cepstre → spectre restent en FP32.

| | Tier 2 90k | Modèle publié (fr5v 90k) |
|---|---:|---:|
| Paramètres | 2 466 491 | 4 534 219 |
| Taille ONNX FP32 → INT8 | 12,91 → 5,96 Mo | 21,35 → 8,57 Mo |
| Parité PyTorch ↔ ONNX : RMS max / log-mel L1 max / écart max | 3,7e-4 / 2,8e-4 / 0,021 | 1,3e-4 / 2,5e-4 / 0,007 |
| FP32 ↔ INT8 : durées de phonèmes changées | 34 / 440 | 19 / 440 |
| FP32 ↔ INT8 : log-mel aligné (DTW), F1 / M1 | 0,191 / 0,149 | 0,215 / 0,192 |
| Plancher (FP32, autre tirage de bruit), F1 / M1 | 0,218 / 0,119 | 0,244 / 0,178 |

L'INT8 décale quelques durées d'une trame, donc l'audio change de longueur : l'écart est mesuré par une distance
log-mel alignée par DTW et comparé à celui que produit un simple changement de tirage de bruit. Sur F1 il est sous ce
plancher ; sur M1 il le dépasse un peu, pour les deux modèles. À l'écoute à l'aveugle, FP32 et INT8 sont jugés égaux
sur M1 et sur F1 (section 6.5).

Vitesse (graphe de production, audio produit par seconde de calcul, médiane de 7 passes ; phrases de 2,4 s,
4,1 s et 8,3 s) :

| Threads | Phrase | Tier 2 FP32 | Tier 2 INT8 | Publié FP32 | Publié INT8 |
|---:|---|---:|---:|---:|---:|
| 1 | courte | 48,5× | 46,7× | 24,7× | 21,6× |
| 1 | moyenne | 47,0× | 45,4× | 25,1× | 24,5× |
| 1 | longue | 41,4× | 41,8× | 17,7× | 17,2× |
| 4 | courte | 82,2× | 84,9× | 50,3× | 41,4× |
| 4 | moyenne | 78,1× | 74,1× | 39,5× | 42,2× |
| 4 | longue | 57,1× | 61,7× | 34,1× | 36,7× |

Tier 2 est environ 2 fois plus rapide que le modèle publié sur 1 thread, 1,6 à 2 fois sur 4 threads. L'INT8 ne fait
gagner que de la taille : le temps est dominé par le vocodeur, qui reste en FP32. Mesures sur un PC de bureau
partagé ; les rapports entre modèles sont plus fiables que les valeurs absolues.

### 6.4 WER sur le protocole figé

Protocole figé du projet (`fr_compare/protocol.json`, configuration `t2_90k` et son plan d'analyse ajoutés avant
toute synthèse) : 200 textes × 2 voix (F1, M1), synthèse telle que livrée, juge wav2vec2, différences appariées avec
IC à 95 % par bootstrap sur les textes. Les transcriptions de fr5v 90k et fr20h 75k sont celles des évaluations
précédentes (même juge, mêmes textes).

| Groupe | n | Tier 2 90k | fr5v 90k | fr20h 75k |
|---|---:|---:|---:|---:|
| their8 | 8 | 8,82 | 8,82 | 8,24 |
| our8 | 8 | 13,96 | 16,67 | 13,06 |
| e02_64 | 64 | 7,32 | 6,73 | 6,99 |
| WMT ≤ 20 mots | 82 | 13,95 | 13,13 | 13,95 |
| WMT > 20 mots | 38 | 14,84 | 12,82 | 14,27 |
| WMT, tout | 120 | 14,35 | 12,99 | 14,09 |

Différences appariées (points de WER, IC à 95 %) :

| Groupe | Tier 2 − fr5v 90k | Tier 2 − fr20h 75k |
|---|---|---|
| e02_64 | +0,59 [−0,34 ; +1,56] | +0,33 [−0,98 ; +1,72] |
| WMT > 20 mots | **+2,02 [+0,77 ; +3,41]** | +0,58 [−0,79 ; +2,00] |
| WMT, tout | **+1,36 [+0,49 ; +2,28]** | +0,26 [−0,56 ; +1,13] |
| WMT, tout, M1 | **+1,51 [+0,69 ; +2,46]** | +0,22 [−0,87 ; +1,31] |
| WMT, tout, F1 | +1,20 [+0,00 ; +2,38] | +0,30 [−0,75 ; +1,34] |

Lecture : **à données égales (F1 + M1), Tier 2 ne perd rien en intelligibilité face au modèle 4,5 M** (fr20h 75k).
L'écart avec fr5v 90k est du même ordre que celui de fr20h 75k avec fr5v 90k (+1,10 point sur WMT) : il suit les
données (5 voix, plus d'heures, frontend v3), pas l'architecture. Ce point ne sera établi que par un Tier 2 entraîné
sur les 5 voix.

**E06** (`E06-compact-architecture.md`, 2,66 M paramètres, 160/384) : ses WER ont été mesurés avec
`tiny_voca.evaluate` et faster-whisper sur 16 + 8 phrases, à 20k pas, et ne se comparent pas à ceux-ci. Aucun
checkpoint E06 n'était disponible pour le repasser sur le protocole figé. Les deux essais vont dans le même sens :
environ 45 % de paramètres en moins sans perte d'intelligibilité mesurable.

La réserve `v1_fr5v_test_reserve.json` n'a pas été touchée.

### 6.5 Écoute à l'aveugle

Un auditeur, au téléphone ; paires de même niveau RMS, ordre tiré au hasard, verdicts décodés par script.

**Au pas 35k** :

| Paire | Comparaison | Verdict |
|---|---|---|
| 1 | M1, phrase 1 : Tier 2 35k contre fr5v 35k | fr5v 35k plus propre |
| 2 | M1, phrase 3 : Tier 2 35k contre modèle publié (fr5v 90k) | pareil |
| 3 | repère (voix d'origine contre ajustement grésillant) | repère reconnu : page valide |
| 4 | F1, phrase 1 : Tier 2 35k contre modèle publié (fr5v 90k) | pareil |

Écoute libre : « pas mal mais ça manque encore de finesse ».

**Au pas 90k** :

| Paire | Comparaison | Verdict |
|---|---|---|
| 1 | M1, phrase 1 : Tier 2 90k contre Tier 2 35k | 90k plus naturel ; les deux grésillent |
| 2 | F1, phrase 1 : Tier 2 90k contre Tier 2 35k | égaux |
| 3 | M1, phrase 3 : Tier 2 90k contre fr20h 75k | Tier 2 meilleur ; les deux grésillent |
| 4 | repère | reconnu : page valide |
| 5 | M1, phrase 1 : Tier 2 90k contre modèle publié | Tier 2 plus naturel ; les deux grésillent légèrement |
| 6 | F1, phrase 3 : Tier 2 90k contre modèle publié | Tier 2 (intonation de « bonjour » plus naturelle) |
| 7 | M1 : ONNX FP32 contre INT8 | égaux |
| 8 | F1 : ONNX FP32 contre INT8 | égaux |

Écoute libre : M1 « intonation correcte, mais grésille » ; F1, phrases 2 et 3 : « bien ».

Le manque de finesse entendu à 35k venait surtout du nombre de pas : à 90k, Tier 2 gagne toutes les paires non
nulles. Le grésillement de M1 n'a pas disparu, et fr20h 75k, jusque-là la référence jugée propre, grésille aussi
dans cette écoute. Un seul auditeur et une phrase par paire : ces verdicts orientent, ils ne prouvent pas.

## 7. Contexte : le grésillement des voix graves

En parallèle, fr5v a été réentraîné avec la table d'apériodicité fixe (1 kHz, part 0,5) sur M1 et NM,
`filter_pad 2` et le découplage de la prosodie dès le GAN (bras P de P6). À 35k, l'écoute à l'aveugle n'a pas
départagé l'ancien et le nouveau. À 70k, le réentraînement est jugé plus propre sur les 3 paires (M1, NM, et M1 contre
le modèle publié 90k), avec « globalement correct mais pas génial » en écoute libre, alors que son erreur de pitch en
validation est un peu plus haute (2,21 contre 2,11 demi-tons). Ce run est poursuivi jusqu'à 90k. Le diagnostic
détaillé est dans `V1-vocoder-diagnostics.md`.

## 8. Décision proposée et questions ouvertes

**Proposition : Tier 2 sur les 5 voix fr5v** (`configs/tier2_fr5v.json`), même recette, sans distillation.

- Pourquoi : à données égales, Tier 2 tient le WER et la prosodie du modèle 4,5 M, gagne à l'écoute et coûte deux fois
  moins cher à l'inférence. La seule question qui reste pour un remplacement est de savoir s'il tient sur 5 voix,
  dont les voix Gemini et SIWIS.
- Coût estimé : environ 11 h de L4 jusqu'à 90k (le lot étant le même, la vitesse par pas devrait être proche), plus
  la préparation des features Gemini et SIWIS sur la VM.
- Critère : WER sur le protocole figé contre fr5v 90k (IC appariés), puis écoute à l'aveugle ; la réserve
  `v1_fr5v_test_reserve.json` seulement pour confirmer un candidat final.

**C_frame = 160 ou GEGLU ne semblent pas prioritaires** : la finesse est venue avec les pas, et l'écart de distance mel
avec fr20h (+0,02 à 75k) ne se traduit ni en WER ni à l'écoute. À rouvrir si l'essai 5 voix perd en WER face à fr5v.

Questions ouvertes :

1. **Le grésillement** reste le premier défaut audible, avec ou sans Tier 2. Il relève du vocodeur ou de la recette,
   pas de la taille du modèle.
2. **Distillation** : `--distill-mode prosody` est prête, mais aucun professeur ne la justifie aujourd'hui (P0 : le
   premier goulot mesuré est la F0 ; Tier 2 a déjà une erreur de pitch au niveau de fr20h).
3. **INT8 sur M1** : légèrement au-dessus du plancher de bruit en distance log-mel, inaudible à l'écoute. Il apporte
   la taille (6,0 Mo) mais pas la vitesse.
4. **Chemin par défaut du vocodeur modifié** : le patch calcule la FFT du cepstre harmonique à cadence trame puis
   interpole le log-spectre, au lieu d'interpoler le cepstre. Par linéarité de la FFT c'est équivalent, et les
   tests passent, mais ce changement touche tous les modèles, y compris le modèle publié.
5. Les exports C (`scripts/e04`) et JavaScript (`js/`) n'ont pas été vérifiés avec Tier 2.
