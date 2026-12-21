# V1 — Diagnostic du vocodeur : grain calé sur la trame et grésillement des voix graves

**Date** : 2026-11-24 → 2026-11-26 · **Branche** : `fr-rules-1123` · **Statut** : en cours ; cause de (b) localisée côté représentation / perte.
**Carnet détaillé** : `.local-runs/fr5v/m1diag/NOTES.md` (non versionné, chiffres bruts et provenance).
**Réserve** : [`v1_fr5v_test_reserve.json`](v1_fr5v_test_reserve.json), figée le 2026-11-26, intacte.

Les pages d'écoute citées ici contiennent la voix du professeur (Qwen3-TTS, Gemini) : elles restent privées tant que
la question de licence Gemini n'est pas tranchée.

## 1. Deux défauts distincts

| | (a) Grain haute fréquence | (b) Grésillement M1 / NM |
|---|---|---|
| Voix | toutes | voix graves de fr5v (M1, NM), audible dès 35k |
| Audible | non démontré (« je n'arrive pas à faire la différence ») | oui, net |
| Signature | modulation 187,5 Hz (période 128 éch.) dans 8–11,5 kHz | ouverte |
| Cause | les 4 gains de bruit par trame alternent d'environ ±0,6 (≈ 10 dB) ; cepstre de bruit tenu sur la trame (`model.py:238-239`) | ouverte |
| Correctif | lissage 1-2-1 des gains de bruit à l'inférence : l'indice tombe au niveau du fond hors-grille dans toutes les voix | — |

Le motif des gains de bruit croît après le démarrage du GAN (fr20h : 0,22 à 8k, 0,62 à 20k, 0,34 à 75k pour la
première sous-trame), mais il est aussi fort sur les voix propres (F1, GF2) que sur M1 : ce n'est pas (b).

## 2. Ce qui est écarté pour (b)

- Entraînement distribué (DDP), lot effectif global : identiques à fr20h.
- Données M1 : son, mel et prosodie identiques au bit près entre fr20h et fr5v.
- Annotations : 11 396 identifiants M1 communs ; symboles identiques sur 10 318, le reste étant des liaisons des
  règles v3 ; durées identiques quand les symboles le sont.
- Pic cepstral q79 en sortie : présent aussi dans fr20h75k, propre.
- Mélange à 5 voix : 6 000 pas d'affinage sur Qwen seul (`ft_qwen`) sans amélioration perçue. Preuve faible, car le
  défaut date de 35k.

## 3. Ajustement direct des paramètres du vocodeur (plan 1.1)

`fitvoc.py` remplace les deux têtes du `SourceFilter` par des paramètres libres par trame (98 + 36), F0 et durées
oracle, perte `2·stft + 10·mel`, 1 500 itérations, phase aléatoire à chaque itération. Départ « chaud » depuis les
sorties du réseau, ou « froid » depuis zéro. 11 clips, 2 par voix plus le clip de Marseille (Kaggle T4).

| Voix | réseau 90k, guidé (stft / mel) | ajustement chaud | ajustement froid |
|---|---|---|---|
| M1 (×3) | 1,12–1,17 / 0,42–0,44 | 0,80–0,82 / 0,15–0,16 | 0,72–0,74 / 0,11–0,12 |
| NM (×2) | 1,30–1,33 / 0,53–0,55 | 0,82–0,87 / 0,155 | 0,76–0,80 / 0,13 |
| F1 (×2) | 1,03–1,05 / 0,46 | 0,70 / 0,14–0,16 | 0,67–0,68 / 0,12–0,15 |
| GF2 (×2) | 1,16–1,21 / 0,54–0,56 | 0,68–0,75 / 0,13–0,15 | 0,62–0,68 / 0,11 |
| SW (×2) | 1,22 / 0,52–0,59 | 0,69–0,77 / 0,13–0,15 | 0,64–0,71 / 0,11 |

- La représentation reproduit M1 aussi bien que les voix propres : mel 0,11–0,12 contre 0,42 pour le réseau.
- Les ajustements froids n'ont pas d'alternance des gains de bruit : le motif (a) n'est pas exigé par la perte.
- **Les pertes de reconstruction ne voient pas le grésillement** : M1 a le mel réseau le plus bas des cinq voix,
  et c'est elle qui grésille. Toute « perte ciblée » (plan 2.4) devra d'abord passer la porte zéro sur la table des
  verdicts d'écoute.
- Lecture préenregistrée : si l'ajustement froid de M1 ne grésille pas à l'oreille, le défaut vient du réseau ou du
  GAN ; s'il grésille, de la représentation ou de la perte. **Verdict (2026-11-26) : l'ajustement froid de M1 et de NM
  grésille encore plus que le réseau** → représentation ou perte. Guidé ou libre, le réseau grésille autant.

## 4. Affinage sans GAN depuis 90k (Kaggle T4×2, ~68 min)

| Bras | Recette | Pas | mel guidé | mel prédit | erreur F0 (demi-tons) |
|---|---|---|---|---|---|
| A, sans GAN | `--gan-start 1e9` | 91k → 94k | 0,546 → 0,542 | 0,557 → 0,551 | 2,10 → 2,11 |
| B, demi-GAN | `--gan-ratio 0,35` | 91k → 92k | 0,556 → 0,553 | 0,565 → 0,561 | 2,15 → 2,24 |

- Motif des gains de bruit (M1, phrase A) : 90k [0,48 −0,48 0,37 −0,36] → bras A 94k [0,33 −0,37 0,36 −0,32].
  Il baisse de 20 à 30 % en 4 000 pas, lentement.
- L'indice de modulation P128 baisse de 3× sur GF2, mais l'énergie de la bande 8–11,5 kHz ne baisse que de
  0,5 à 1,7 dB et le fond hors-grille de M1/NM double : l'indice n'est pas lisible ici, on ne retient que le motif.
- Lecture préenregistrée : seul « le grésillement disparaît » est informatif. **Verdict : sans GAN, c'est nettement
  pire (deux états sur deux, à l'aveugle) ; demi-GAN, pareil.** Le GAN atténue le grésillement, il ne le crée pas.
- Facteur de crête (pic / RMS, trames fortes) : il suit l'oreille. Ajustement froid M1 2,93–3,09 contre 2,65–2,75
  pour l'original ; inchangé sur F1, GF2, SW. Rendus libres : fr20h75k 2,40 < 90k 2,44 < demi-GAN 2,52 < sans GAN 2,75.
  Hypothèse : impulsions trop « pointues » aux F0 graves, défaut de phase invisible pour des pertes d'amplitude
  (stft, mel) ; seul le discriminateur, qui voit la forme d'onde, le corrige en partie.

## 5. Nouvelle réserve (plan 0.2)

Split test fr5v (909 enregistrements), moins tous les textes déjà consultés (P0, P4, P5, et les 121 consommés par
P7) : 184 textes, absents du train, de la validation, de `fr_compare/protocol.json` et des pages d'écoute.
Les textes M1/F1 du split test sont ceux de l'ancien test fr4k, déjà consultés : il reste 1 enregistrement M1.
Le WER se calcule à partir du texte seul : la réserve s'emploie donc en **184 textes × 5 voix** synthétisés.
Les 200 enregistrements restants ne servent qu'aux métriques avec référence. Usage unique, pour confirmer un
candidat au remplacement.

## 5b. Deux correctifs de conception testés par entraînement (2026-11-26)

Entraînements depuis zéro sur M1 et NM seules, 4 h par voix (sous-ensemble tiré par empreinte, identique dans les deux
runs), même graine, recette fr5v. Écoute : un seul auditeur, au casque.

**Filtrage circulaire (`Config.filter_pad`).** `filtered()` multipliait une STFT de 512 points non complétée par la
réponse du filtre : convolution circulaire dans chaque fenêtre, dont la résonance se replie sur l'horloge de trame.
Écart au filtrage linéaire, mêmes poids : M1 20 dB, NM 28 dB, SW 32 dB, GF2 33 dB, F1 38 dB. `filter_pad=2` donne une
convolution linéaire (2 suffit ; 4 et 8 donnent le même écart). Run `tvfr-train2v-fpad-1126`, 30 000 pas, 6 h 57.
Verdict : « difficile de trancher », grésillement net, le pire de loin à 5k (avant le GAN), atténué ensuite mais pas
totalement. **Ce n'est pas la cause principale.** Option gardée, désactivée par défaut, non portée vers l'export.

**Banc numérique** (sans écoute) : une trame tenue à F0 constante n'est périodique que si la période divise 128 ;
les 2 gains harmoniques par trame modulent les impulsions à 187,5 Hz. Mais les voix de femme propres les utilisent
davantage (écart rms des 2 gains : F1 0,71, GF2 0,91, SW 0,74 contre M1 0,28, NM 0,26) : écarté.

**Apériodicité apprise (`Config.aperiodicity`)**, comme le portage DanielSuncost/tiny-voca-fr : au-dessus de 1 kHz
(rampe de 500 Hz), la moitié de la puissance des impulsions est remplacée par du bruit sous la même enveloppe
harmonique. Une perte spectrale d'amplitude préfère des impulsions déterministes au bruit, d'où des aigus strictement
périodiques là où les voix de référence sont soufflées. Run apparié `tvfr-trainap-1126` (seul changement), 15 000 pas.

| Mesure | Sans | Avec |
|---|---|---|
| Crête des aigus 2–8 kHz à 5k (M1 p1/p3, NM p1/p3 ; référence ≈ 5–6) | 15 / 25 / 15 / 25 | 6 / 9 / 7 / 9 |
| Même mesure à 15k | 3,7–4,5 | 3,8–4,3 |
| mel prédit en validation à 15k | 0,645 | 0,648 |

Écoute à l'aveugle (8 paires) : à 5k, **« avec » gagne 4 sur 4** ; à 15k, 2 égalités, 1 « à peu près pareil »,
1 préférence pour « sans ». Les niveaux des paires diffèrent de −0,5 à +1,5 dB (non égalisés).

**Lecture.** Deux défauts distincts : (b1) avant le GAN, des aigus trop périodiques, que l'apériodicité corrige et que
le GAN corrige aussi à lui seul ; (b2) le grésillement résiduel après le GAN, que ni l'un ni l'autre ne change à 15k.
Le défaut se plaint surtout tard (35k, moins à 50k, fort à 75k–90k) : 15k a peu de pouvoir de décision. L'autre
portage annonce un gain sur son modèle final ; le test qui départage est un affinage depuis 90k avec l'apériodicité
pour M1 seule, apparié à `ft_qwen` (mêmes lignes, mêmes pas), après avoir permis à `--init-from` d'accepter un
changement de config sans nouveaux paramètres (`train.py:527`).

## 6. Coût

Kaggle GPU : environ 1 h 10 (`tvfr-nogan-1126`), 6 h 57 (`tvfr-train2v-fpad-1126`), 2 h 40 (`tvfr-trainap-1126`), plus les essais précédents de la semaine. Aucun calcul lourd local.

## 7. Prochaines décisions

1. Verdicts d'écoute de la page du 2026-11-26 (ajustement direct ; bras sans GAN ; chronologie fr20h).
2. Selon 3. : réseau/GAN → plan 2.2 à 2.4 (classe C) ; représentation → plan 3, après le correctif de chargement 2.1.
3. Le lissage des gains de bruit (a) n'est proposable en amont qu'après vérification sur le modèle anglais, qui
   reste à faire.
