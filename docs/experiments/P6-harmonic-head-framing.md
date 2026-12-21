# P6 — Cadrage : une branche harmonique capable de suivre la période

**Date** : 4 décembre 2026 · **Branche** `exp/tier2-asymmetric` · **Statut** : porte CPU franchie par O3 (section 9) ; implémentation à faire.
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

## 6. Retour de l'agent externe et porte révisée (4 décembre)

Retenu tel quel :

- masque sur la **sortie harmonique seule** (la branche bruit pèse 10–14 % dans 1–2,5 kHz et ne porte pas le défaut), à
  l'identité à l'initialisation (projection finale à zéro), borné ;
- perte à 5 ms **masquée** sur les zones non voisées et là où l'intervalle entre deux GCI sort de [0,6 · T0 ; 1,5 · T0],
  avec retour à l'intégration de la F0 pour θ ;
- entrées du réseau O3 à la cadence 64 : sortie de `acoustic_stack` sur-échantillonnée, (cos θ, sin θ, cos 2θ, sin 2θ),
  log F0 ; 2 blocs ConvNeXt (C = 64–96), ~80–130 k paramètres.

Corrigé :

1. **La fenêtre du masque n'est pas tranchée.** Proposition reçue : `fft = 256, hop = 64` (réutilise les noyaux 256 / 64
   de la branche bruit dans `export.py`, coût STFT ÷ 4). Mais dans V2 section 6, la fenêtre de 256 (11 ms) avec la phase de
   l'enregistrement était « plutôt propre » ; le grésillement revenait à 128 (5,3 ms) et à 64. À 256 / 64, la correction doit
   donc passer en partie par la **phase** du masque, la composante qu'on propose de borner à ±π/2. La fenêtre et les bornes
   (±6 dB, ±π/2) se mesurent (porte, étape 1), elles ne se décident pas.
2. **Une porte sur l'ajustement direct serait illisible.** L'ajustement froid a son propre défaut (train de clics au-dessus
   de 2,5 kHz), sur lequel P2 et P3 ont buté. La porte se fait sur le **rendu guidé du réseau**, jugé par hybride de bande
   (le reste est l'enregistrement), avec l'enregistrement et `net[1-2.5]` sur la page.
3. **Un masque libre est nécessaire, pas suffisant.** Un masque libre peut recopier chaque période ; le réseau O3, lui, ne
   voit que des grandeurs à la cadence des trames et θ : il ne peut produire qu'une fonction de (trame, θ). V2 section 8
   montre qu'une forme moyenne en θ ne fait rien. La porte doit donc tester un masque **restreint à ce que le réseau peut
   exprimer**.
4. « Le calage GCI est un prérequis » repose sur un seul résultat nul (les critiques courts) : c'est l'hypothèse testée,
   pas un acquis.

## 7. Porte révisée (CPU, avant toute implémentation)

0. **Calage.** Extraire les GCI des enregistrements et refaire le rendu guidé du réseau avec θ tiré de ces GCI. Vérifier que
   le calage a pris : la corrélation de bande entre rendu et enregistrement doit augmenter. Sinon, tout résultat nul
   suivant est ininterprétable.
1. **Masque oracle borné.** Masque complexe `T / N` (enregistrement sur réseau) dans 0,8–4 kHz, à 256 / 64 et à 128 / 32,
   coupé aux bornes proposées ; rapporter la part d'énergie qui touche les bornes ; écoute par hybride.
2. **Masque oracle restreint.** Par trame du modèle et par bin, ajustement aux moindres carrés d'une série de Fourier
   d'ordre 2 en θ ; même écoute.
3. **Bras externe 1** (`SourceFilter` seul, calé, perte 128 / 32 dans 0,8–4 kHz), jugé aussi par hybride : un résultat
   positif voudrait dire qu'aucune nouvelle tête n'est nécessaire. Il demande de vrais ajustements (calcul plus lourd).

Lecture :

- masque borné et restreint tous deux propres → O3 à cette fenêtre est un vrai candidat ;
- borné propre, restreint grésillant → O3 tel que conçu ne peut pas marcher (≈ 10 unités L4 évitées) ;
- borné grésillant à 256 mais pas à 128 → la fenêtre ou les bornes sont mauvaises.

Ensuite seulement : O3 derrière une option de `Config`, tests (identité à l'initialisation, parité PyTorch ↔ ONNX), budget de
paramètres, RTF ONNX ; puis Tier 2 F1 + M1 depuis zéro jusqu'à 35k (Colab L4, ~3–4 h, 9–11 unités), apparié au premier essai,
états rapatriés en cours de route ; écoute à l'aveugle (grésille / souffle) contre Tier 2 35k, puis WER sur le protocole figé.

## 8. Questions pour la conception (réponses du 4 décembre)

1. Masque sur la sortie harmonique seule : **oui**.
2. Calage GCI prérequis de O3 : **à tester** (porte, étapes 0 et 3).
3. Masque borné : **oui**, avec identité à l'initialisation ; amplitude `exp(0,7 · tanh(m))` ∈ [0,5 ; 2], phase
   `(π/2) · tanh(p)` ; bornes à valider à l'étape 1.

## 9. Résultats de la porte (4 décembre)

Deux phrases M1 du corpus (`2e91…`, `0000…`), réseau publié fr5v 90k en rendu guidé ; écoute directe par hybride de bande
(seule la bande 1–2,5 kHz vient du modèle, le reste de l'enregistrement), lettres neutres, ordre tiré au hasard.

**Étape 0, calage.** GCI : dans chaque période nominale, pente négative maximale de la bande 50–900 Hz ; θ tiré des GCI sur
les intervalles fiables ([0,6 ; 1,5] × T0, trames voisées), intégration de la F0 ailleurs. Corrélation avec l'enregistrement
sous 900 Hz, non calé → calé : −0,12 → 0,46 et −0,14 → 0,57 (une troisième phrase, mal calée à 0,19, est écartée). Dans
1–2,5 kHz, la corrélation de forme d'onde bouge peu (−0,09 → 0,08) : à ces fréquences, la phase du filtre domine.

**Étapes 1 et 2, masques oracle** sur la seule sortie harmonique, 0,8–4 kHz. Part de l'énergie harmonique de la bande qui
dépasse les bornes (|M| ∈ [0,5 ; 2], phase ±π/2) : 54–57 % ; phase au-delà de ±π/2 : 36–39 %. Masque restreint : par trame
du modèle et par bin, ajustement pondéré d'une série de Fourier d'ordre 2 en θ sur les trames STFT des trames j − 1 à j + 1,
puis bornes.

| Version (bande 1–2,5 kHz) | Écart à court terme (128) | Grésille ? phrase 1 / 2 |
|---|---:|---|
| enregistrement | — | non / non |
| réseau calé, sans masque | 0,83–0,90 | **oui / oui** |
| masque libre | 0,07–0,08 | non / non |
| masque borné 256 / 64 | 0,53–0,55 | non / non |
| masque borné 128 / 32 | 0,57–0,59 | non / non |
| **masque restreint 128 / 32** | 0,77–0,82 | **non / non** |
| masque restreint 256 / 64 | 0,74–0,77 | non / « un peu ? » |

Les « non » ne sont pas tous aussi propres, mais jugés acceptables et difficiles à départager. L'écart mesuré ne prédisait
pas ce résultat.

**Étape 3, vocodeur actuel calé** (ajustement direct froid, contrôles libres par trame, θ fixé aux GCI, 1 500 itérations,
VM CPU Colab). Pertes finales, pertes habituelles / + perte à 5 ms (128 / 32, 0,8–4 kHz, trames voisées) :
mel 0,077 / 0,096–0,099 et erreur à 5 ms 0,95–1,02 / 0,48–0,51 (ajustements non calés de V1 : mel 0,11–0,12). Écoute par
hybride : **les deux grésillent**, sur les deux phrases.

**Lecture.** La branche harmonique actuelle ne peut pas produire le contenu de 1–2,5 kHz d'une voix grave, même calée,
libre par trame et poussée par une perte à 5 ms. Un masque complexe borné, fonction de la trame et de la phase glottique,
le peut à l'oreille, avec la fenêtre 128 / 32 de préférence. O3 est donc justifié, avec ces réserves :

- le masque restreint est un **oracle** ajusté sur l'enregistrement : rien ne montre encore que le petit réseau saura le
  prédire à partir de ses entrées ;
- les bornes (±6 dB, ±π/2) coupent plus de la moitié de l'énergie et restent pourtant acceptables ; on peut les garder,
  ou les élargir un peu ;
- deux phrases, un auditeur.

**Suite proposée.** O3 à 128 / 32 (masque sur la sortie harmonique, 0,8–4 kHz, borné, identité à l'initialisation ; entrées :
sortie de `acoustic_stack` sur-échantillonnée, cos/sin θ et 2θ, log F0), entraîné avec l'oscillateur calé sur les GCI et la
perte à 5 ms masquée ; implémentation, tests (identité, parité ONNX), budget et RTF sur CPU ; puis Tier 2 F1 + M1 depuis zéro
jusqu'à 35k sur L4, apparié au premier essai, et écoute « grésille / souffle ».


## 10. Proposition O3-Direct et mini-porte (5 décembre)

L'agent externe propose « O3-Direct » : une tête à la cadence des trames (éventuellement un petit MLP 144 → 128 → N) qui
prédit, par bin de la bande, les coefficients de Fourier en θ du masque, sans terme constant (DC), avec un détecteur de GCI
type SEDREAMS et un contrôle qualité (≥ 80 % d'intervalles fiables sur M1). Évaluation : la forme du masque est exactement
celle qui a passé la porte ; l'apprenabilité, elle, n'est pas montrée ; le tableau RTF / paramètres est une estimation.

Mini-porte à 128 / 32, deux phrases M1, sur la sortie du réseau calé, mêmes bornes qu'au § 9 :

| Bras | Contenu | Phrase 1 | Phrase 2 |
|---|---|---|---|
| `orig` | enregistrement | non | non |
| `net_al` | réseau calé, sans masque | oui | oui |
| `rst128_b` | ordre 2 en θ avec DC (porte du § 9) | non | non |
| `ord0` | constante par trame, sans θ | un peu | non |
| `sans_dc` | 1 + termes k ≠ 0 (proposition de l'expert) | **oui** | un peu ? |
| `reel` | amplitude seule | un peu | un peu |
| `lofo` | ordre 2 ajusté sur les trames j−1 et j+1 seulement | un peu | non |

(verdict « grésille ? », un auditeur, à l'aveugle ; décodé par script depuis la clé.)

**Lecture.**
- Le terme DC est **nécessaire** : sans lui, la phrase 1 grésille autant que le réseau. La proposition sans DC est écartée.
- La dépendance en θ apporte peu : `ord0` est presque propre. L'essentiel est une correction complexe par bin et par trame.
- La phase compte : `reel` grésille un peu sur les deux phrases.
- `lofo` presque propre : les coefficients varient lentement d'une trame à l'autre, ce qui plaide pour l'apprenabilité
  (sans la prouver : ce sont encore des coefficients ajustés sur l'enregistrement).

**Conception retenue.** Tête à la cadence des trames, coefficients complexes par bin avec DC, ordre 2 en θ (l'ordre 0 en
repli si le budget l'exige), identité à l'initialisation. Correction : le calage sur les GCI est nécessaire à l'entraînement **même à l'ordre 0** :
un décalage δ de l'oscillateur tourne la constante de chaque bin de ωδ (± π/2 à 2,5 kHz = 0,1 ms), et la perte à 5 ms
n'a de sens que sur des impulsions calées. `train.py` tire aujourd'hui une phase aléatoire : l'entraînement calé reste
à écrire (stocker les instants de GCI, pas θ par échantillon).

**Implémentation (5 décembre).** `Config.harmonic_mask_order` (−1 = absent, défaut), `mask_fft` = 128, `mask_band` =
(800, 4000) → 17 bins ; tête linéaire initialisée à zéro, log M(θ) = Σ d_k e^{ikθ}, bornes lisses (tanh) |M| ∈ (½, 2),
|∠M| < π/2, forme résiduelle h + iSTFT((M − 1)·STFT(h)). Tests `tests/test_glottal_mask.py` : identité bit à bit à
l'initialisation, action limitée à la bande, invariance au remplissage, gradient. Vitesse du vocodeur (CPU, 1 fil,
10 s) : 128 ms sans masque, 164 ms à l'ordre 0, 174 ms à l'ordre 2 ; 6,6 k / 32,8 k paramètres. ONNX, C et JS refusent
l'option (portage seulement si l'apprenabilité est montrée).

**Porte suivante (avant tout GPU).** Ajustement libre par trame de cette tête dans `step3kit/p6fit.py` (ordres 0 et 2,
même perte que `al_short`), puis écoute : s'il grésille comme l'étape 3, pas de run L4.

**Résultat de cette porte (6 décembre).** Ajustement libre par trame de la tête codée (1 500 itérations, perte
`al_short`, oscillateur calé sur les GCI), deux phrases M1, écoute en bande 1–2,5 kHz, classement à l'aveugle du
meilleur au moins bon : phrase 1 enregistrement = ordre 2 > ordre 0 > sans masque ; phrase 2 enregistrement > ordre 2 >
ordre 0 = sans masque. Erreur en fenêtre courte 128/32 : 0,51 / 0,48 sans masque, 0,37 / 0,34 à l'ordre 0, 0,20 / 0,19
à l'ordre 2 (cette fois, la mesure suit l'oreille). **Porte passée pour l'ordre 2** : la forme codée suffit. Reste à
montrer qu'un réseau peut prédire ces coefficients à partir de ses états cachés.

## 11. GAN plus fort sur Tier 2 (5–6 décembre)

Idée reprise du modèle anglais `oddadmix/tiny-voca-english` (ratio GAN 0,7 puis 6). Branches depuis l'état complet
Tier 2 à 90k (critiques et optimiseurs restaurés), une L4. Écoute à l'aveugle, un auditeur :

- ratio 6 contre témoin 0,7, 90k→115k : M1 plus propre 2 fois sur 3 et meilleur que le 90k ; le témoin sonne comme le
  90k ; léger grésillement nouveau sur une phrase F1 ;
- montée progressive (0,7→6 de 115k à 135k, depuis le témoin) contre ratio 6 prolongé, à 140k : difficile à
  départager ; le progressif grésille nettement moins que le témoin 0,7 à 115k.

Validation (mel / STFT / erreur de hauteur en demi-tons) : témoin 115k 0,430 / 1,08 / 1,17 ; ratio 6 115k 0,559 /
1,25 / 1,26 ; progressif 140k 0,506 / 1,20 / 1,22 ; ratio 6 140k 0,533 / 1,21 / 1,24. WER wav2vec2 (WMT, 120
textes) : progressif 13,62 %, ratio 6 13,83 %, témoin 14,11 %, Tier 2 90k 14,35 % ; aucun écart significatif.
Option ajoutée : `--gan-ratio-schedule STEP:RATIO,...` (linéaire par morceaux). Conclusion : un GAN plus fort réduit
nettement le grésillement de M1 sans coût d'intelligibilité, mais ne le supprime pas.

## 12. Porte d'apprenabilité du masque (6–7 décembre)

Modèle publié gelé, ses propres commandes harmoniques et de bruit, oscillateur calé sur les instants de fermeture
glottale ; seul le masque d'ordre 2 varie. Une tête linéaire (acoustique → coefficients) est entraînée sur 20 phrases
M1, puis évaluée sur 2 phrases jamais vues. Perte en fenêtre courte 128/32 (phrase 1 / phrase 2) :

| | phrase 1 | phrase 2 |
|---|---|---|
| réseau seul | 0,93 | 0,88 |
| masque libre par trame (oracle) | 0,65 | 0,61 |
| tête apprise | 0,87 | 0,82 |
| rappel : masque libre sur commandes libres (§10) | 0,20 | 0,19 |

Sur les phrases d'entraînement, la tête reste à 0,76–0,80 : elle est trop limitée. Écoute à l'aveugle, un auditeur :
original > masque libre > tête > réseau seul (phrase 1) ; original > masque libre > réseau seul > tête (phrase 2).
Le masque libre grésille nettement moins que le réseau seul, mais un léger grésillement subsiste ; seul l'original
est propre.
Conclusion : le masque oracle aide nettement à l'oreille, mais ne fait qu'environ 30 % du chemin en mesure ; une tête
linéaire gelée n'en capte qu'une petite partie. La porte gelée n'est pas passée ; une tête plus riche reste à tester.
Script : `scripts/p6_learnability_gate.py` (modes `prep`, `free`, `head` ; s'exécute dans un kit local : modèle,
lignes M1, traits ; données non publiées). Limites : un entraînement conjoint pourrait adapter
les commandes ; instants de fermeture fiables sur 40 à 63 % des intervalles seulement.

## 13. Masque appris par le GAN, sans GCI (7 décembre)

Suggestion de l'expert : laisser le GAN piloter le masque, puisque θ est la phase de l'oscillateur lui-même (0 à chaque
impulsion) et n'a pas besoin des GCI de l'enregistrement. La reprise d'un état complet accepte désormais une tête ou un
critique ajoutés (`--restore-state-from-init`, moments conservés pour le reste), et la validation enregistre
`validation_mask_excess` (RMS de |M − 1|). Recette exacte du bras progressif du § 11 (témoin 0,7 à 115k, ratio 0,7 → 6
de 115k à 135k, jusqu'à 140k), deux bras sur une L4 (6 h 25, 18 unités) : A ajoute un critique 128/32 sans
appariement de traits ; B ajoute en plus le masque d'ordre 2. Témoin : le bras progressif du § 11.

Le masque est fortement utilisé (|M − 1| 0,76 → 1,09 sur toutes les trames). Validation à 140k (mel / STFT / hauteur en
demi-tons) : témoin 0,539 / 1,227 / 1,48 ; A 0,531 / 1,211 / 1,47 ; B 0,544 / 1,234 / 1,43. Écoute à l'aveugle, un
auditeur, trois versions par phrase : M1 phrase 1, masque meilleur mais pas tout à fait propre ; M1 phrase 2, les trois
mauvaises ; M1 phrase 3, indécis ; F1 phrase 1, égal ; F1 phrase 2, masque très légèrement meilleur. Le critique court
seul n'est jamais préféré. Lecture : indice faible en faveur du masque, aucun pour le critique court ; pas de nouveau
défaut sur F1.

Confirmation sur 8 phrases M1 nouvelles, masque contre témoin, à l'aveugle par paires : 8 « pareil » (règle fixée avant
l'écoute : au moins 6 préférences sur 8 pour le masque). Contrôle du lot : le masque est bien chargé et appliqué à
l'inférence (|M − 1| RMS 1,17, bornes atteintes) ; l'annuler dans le modèle entraîné change la sortie et double la part
d'énergie 0,8–4 kHz, le reste du réseau compense donc son action ; le spectre moyen des deux modèles est presque le même.
**Conclusion : piloté par le GAN seul, le masque est utilisé mais ne change rien d'audible au grésillement de M1. Il
n'est pas porté.** Le léger avantage du § 13 sur une phrase était du bruit.

## 14. Porte d'apprenabilité, seconde version (7 décembre)

Rang 2 de l'expert, critères fixés avant le lancement : GCI par SEDREAMS (résidu LP d'ordre 20), phase continue sans
sauts, perte courte limitée aux intervalles de GCI fiables, tête Conv1d (k = 3) → 128 → GELU sur [sortie acoustique,
commandes harmoniques et de bruit, log F0, voisement], 100 phrases M1 d'entraînement, mêmes 2 phrases de test
(`scripts/p6_learnability_gate2.py`, CPU Colab, 43 min).

- (a) Part d'intervalles voisés fiables ≥ 80 % sur 202 phrases : **79,7 %, échec de peu**. Le seuil sur le pic du
  résidu a été fixé sur les 22 phrases de la première porte, exclues du lot. Surtout, l'ancien et le nouveau détecteur
  diffèrent de 39 échantillons en médiane (1,6 ms, un sixième de période de M1) : le calage de phase n'est pas fiable.
- (b) Part du gain du masque libre captée par la tête ≥ 60 % sur chaque phrase de test : **34 % et 33 %, échec**
  (tête linéaire de la première porte : ~20 %). Le gain est le même sur les phrases d'entraînement : la tête
  n'apprend pas plus à partir des états gelés.

**Conclusion : la supervision du masque par les GCI est abandonnée**, comme le prévoyait la règle de l'expert. Avec
le § 13 (masque piloté par le GAN, sans effet audible), la piste O3-Direct est close. Le gain acquis reste le GAN
relevé progressivement (§ 11).
