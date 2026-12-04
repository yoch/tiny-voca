# P6 — Cadrage : une branche harmonique capable de suivre la période

**Date** : 4 décembre 2026 · **Branche** `exp/tier2-asymmetric` · **Statut** : cadrage, rien d'implémenté.
**Entrée** : [`V2-crackling-fixes.md`](V2-crackling-fixes.md) (sections 6 à 9). En parallèle, l'apériodicité fixe et
`filter_pad` sont portés vers l'ONNX, le C et le JS (piste « compromis »).

## 1. Ce que V2 a établi

- Le grésillement des voix graves (M1 ~100 Hz, NM ~87 Hz) est, à l'oreille, **entre 1 et 2,5 kHz** et porté par
  l'**amplitude à court terme (≤ 5 ms)** : avec l'amplitude du réseau à 43, 21 ou 11 ms et la phase de l'enregistrement,
  c'est propre ; à 5 ms, le grésillement revient ; l'amplitude de l'enregistrement à 5 ms avec la structure fine du réseau
  ne grésille pas.
- Ne le retirent pas : F0 (pyin ou FCPE), jitter ajouté, phase des impulsions (dispersion faible ou forte, dans la bande ou
  partout, phase glottique LF), critiques spectraux courts (5 et 11 ms, adversarial seul), forme **moyenne** de l'enveloppe
  dans la période imposée à l'inférence.
- Le masque à bruit (apériodicité fixe au-dessus de 1 kHz) le cache au prix du souffle.
- F1 (~240 Hz) est propre avec le même vocodeur.

Lecture : il manque au réseau un contrôle du contenu 1–2,5 kHz **à l'échelle de quelques millisecondes, qui varie d'une
période à l'autre**. La forme moyenne ne suffit pas.

## 2. Pourquoi l'architecture actuelle ne peut pas le faire

`SourceFilter` (branche harmonique) :

- un train d'impulsions à bande limitée (phase nulle, une impulsion par période) ;
- filtré par une réponse calculée **par trame** (256 échantillons, 10,7 ms) à partir d'un cepstre complexe (80 causal +
  16 anticausal), interpolée entre deux trames sur 2 sous-trames de 128 échantillons, avec 2 gains par trame ;
- le filtrage est un produit dans une STFT 512 / 128 (fenêtre de 21 ms, recouvrement 75 %) : chaque échantillon de sortie
  mélange 4 fenêtres, la résolution temporelle effective du contrôle est donc de l'ordre de 10 à 20 ms ;
- rien n'y est synchronisé sur la phase glottique, hormis 16 coefficients anticausaux (0,67 ms).

Pour une période de 4 ms (F1), cette résolution couvre plusieurs périodes et l'oreille fond les écarts dans le timbre ;
pour une période de 10 ms (M1), le contenu à l'intérieur de chaque période est fixé par la grille des trames, pas par la
voix. La cadence des trames (93,75 Hz) est en outre proche de la F0 de M1 et NM.

## 3. Cahier des charges d'une nouvelle branche

| Exigence | Valeur |
|---|---|
| Contrôle temporel du contenu 0,8–4 kHz | ≤ 5 ms, au moins 2 à 4 points par période de M1 |
| Contrôle de la F0 | conservé (oscillateur explicite : `pitch_shift`, `pitch_range`, F0 oracle à l'entraînement) |
| Pas de bruit masquant | le gain ne doit pas venir d'un mélange de bruit (souffle) |
| Paramètres ajoutés | ≤ 0,3 M (Tier 2 = 2,47 M ; budget d'inférence 5 M) |
| CPU | RTF ONNX au moins 80 % de celui de Tier 2 (41–49× sur 1 thread) |
| Export | ONNX (plain et `--optimized`), C et JS : uniquement des opérations déjà utilisées (matmul, conv 1D, STFT/iSTFT en matrices) |
| Compatibilité | derrière une option de `Config`, modèles existants inchangés |

## 4. Options, de la plus légère à la plus lourde

**O1 — Contrôle harmonique plus fin.** `synth_hop` 64 (4 sous-trames par trame) ou 32, avec interpolation des réponses
et des gains entre sous-trames, et une fenêtre de filtrage plus courte (256). Peu de paramètres, mais coût FFT × 2 à 4
dans la branche harmonique, et toujours pas synchronisé sur la période. Test le moins cher, faible chance d'aller assez
loin.

**O2 — Modulation synchronisée sur la période, apprise.** La tête prédit par trame, pour 3 à 6 bandes, quelques
coefficients d'une enveloppe en fonction de la phase de l'oscillateur θ (série de Fourier en θ, ordre 2 ou 3), appliquée à
la sortie harmonique par bande. Coût très faible, export simple (θ est déjà calculé). Réserve : V2 section 8 montre qu'une
forme moyenne imposée ne suffit pas ; il faut que la forme varie d'une trame à l'autre et par bande.

**O3 — Résiduel neuronal à masque complexe sur la source** (recommandé). Calculer la STFT du train d'impulsions (n_fft
256–512, hop 64, soit 2,7 ms), et faire prédire à un petit réseau 1D (2 blocs ConvNeXt, ~150–250 k paramètres, entrée :
sortie de `acoustic_stack` sur-échantillonnée à la cadence de 64 + θ en sin/cos) un **masque complexe borné**, limité à
0,8–4 kHz, appliqué au spectre de la sortie harmonique actuelle avant iSTFT (identité à l'initialisation). Le contrôle
devient de 2,7 ms et peut suivre chaque période ; la F0 reste celle de l'oscillateur ; le reste du vocodeur est inchangé.
Export : STFT/iSTFT par matrices, déjà présentes ; une iSTFT de plus.

**O4 — Tête de type Vocos (amplitude + phase prédites).** Écartée : perte du contrôle explicite de la F0, phase difficile
aux F0 graves (le hop dépasse la moitié de la période), et refonte des quatre implémentations.

## 5. Le point dur : quelle perte voit l'échelle de 5 ms ?

Les pertes spectrales actuelles (fenêtres de 21 à 85 ms) ne voient pas l'enveloppe dans la période, et des critiques
spectraux courts n'ont rien changé (V2 section 7). Une perte trame à trame à 5 ms serait biaisée tant que les impulsions
de l'oscillateur ne sont pas calées sur celles de l'enregistrement : face à une cible dont la phase est aléatoire, son
minimum est une enveloppe plate, c'est-à-dire du souffle.

Proposition : **caler l'oscillateur sur l'enregistrement pendant l'entraînement**. Extraire les instants de fermeture
glottique (GCI) des enregistrements une fois (CPU, avec les features), et construire la phase θ de l'oscillateur à partir
de ces instants (θ = 0 à chaque GCI, interpolation linéaire entre deux) au lieu d'intégrer la F0 avec une phase aléatoire.
Les impulsions tombent alors au bon endroit, et une perte spectrale à 5 ms (STFT 128 / 32, restreinte à 0,8–4 kHz) devient
valable. À l'inférence, rien ne change : θ vient de la F0 prédite. Ce calage est utile quelle que soit l'option retenue, et
il se teste d'abord sur l'ajustement direct (V1) : un ajustement calé, avec la perte à 5 ms, grésille-t-il encore ?

## 6. Premier essai proposé

- D'abord, sur CPU : extraction des GCI et ajustement direct calé avec perte à 5 ms (section 5), écouté contre
  l'ajustement non calé. S'il est propre, la combinaison O3 + calage devient le candidat ; sinon, revoir.
- O3, derrière une option de `Config` (par exemple `harmonic_residual: {"fft": 512, "hop": 64, "band": [800, 4000]}`).
- Avant tout GPU : tests unitaires (identité à l'initialisation, parité PyTorch ↔ ONNX sur poids aléatoires), budget de
  paramètres et RTF ONNX.
- Entraînement : Tier 2 F1 + M1 depuis zéro jusqu'à 35k (Colab L4, environ 3 à 4 h, 9 à 11 unités), apparié au premier essai
  Tier 2 (mêmes données, graine, recette) ; rapatrier chaque état en cours de route.
- Jugement : écoute à l'aveugle M1 phrases 1 à 3 et F1 en contrôle contre Tier 2 35k, avec repère ; deux questions,
  « lequel grésille » et « lequel souffle ». Puis WER sur le protocole figé avant toute suite.

## 7. Questions pour la conception

1. Le masque doit-il porter sur la seule sortie harmonique, ou sur la somme harmonique + bruit ?
2. Le calage GCI (section 5) est-il un prérequis de O3, ou O3 peut-il apprendre avec le seul GAN ? Les critiques courts
   suggèrent que non.
3. Le masque doit-il être borné (par exemple gain dans [0,5 ; 2], rotation de phase limitée) pour éviter qu'il
   remplace le filtre au lieu de le corriger ?
