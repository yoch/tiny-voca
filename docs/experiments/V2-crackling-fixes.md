# V2 — Grésillement des voix graves : pistes de correction

**Démarré le** 3 décembre 2026 · **Branche** `exp/tier2-asymmetric` · **Statut** : P0 à P3 faits (P2 et P3 ne valent que pour l'ajustement direct) ; grésillement du réseau localisé entre 1 et 2,5 kHz, dans la phase (section 6) ; dispersion forte dans la bande sans effet ; le défaut passe par l'enveloppe courte (≤ 5 ms) de cette bande ; ni des critiques spectraux courts ni un remodelage de l'enveloppe n'y changent rien (sections 7–9).
**Précédent** : [`V1-vocoder-diagnostics.md`](V1-vocoder-diagnostics.md) ; Tier 2 : [`T2-tier2-asymmetric.md`](T2-tier2-asymmetric.md).
**Réserve** : `v1_fr5v_test_reserve.json` intacte, non utilisée ici.

Objectif : supprimer le grésillement de M1 et NM **sans ajouter de souffle**, avant tout entraînement Tier 2 à 5 voix.
Ordre fixé : P0 (porte de la mesure) → P1 (phase des impulsions, poids constants) → P2 (F0 de M1) → arrêt et décision
avant P3 (représentation, ajustement direct 2×2), P4 (source glottique paramétrique), P5 (apériodicité apprise),
P6 (tête iSTFT). Aucun GPU sans accord.

Les écoutes sont à l'aveugle, un seul auditeur, au téléphone : paires égalisées en RMS, ordre tiré au hasard, repère
(voix d'origine contre ajustement grésillant), clé décodée par script. Les pages contiennent la voix du professeur et
restent privées.

## 0. Ce qui était déjà établi avant V2

Repris du carnet de diagnostic (non versionné) et de V1, pour ne pas refaire ce qui est fait :

| Essai (nov. 2026) | Résultat |
|---|---|
| Ajustement direct froid (contrôles du SourceFilter libres, F0 oracle) | mel 0,11 sur M1, mais grésille **plus** que le réseau → représentation ou perte |
| Même ajustement + dispersion de phase 4 ms + pertes STFT courtes (« both ») | meilleur des variantes, 2/2, « sans être propre » ; dispersion 8 ms : pas mieux |
| Dispersion de phase à poids constants sur fr5v 90k / fr20h 75k (chirp 2/5 ms, aléatoire 4 ms) | clips produits, **verdict jamais donné** |
| `filter_pad 2` (convolution linéaire) | pas la cause principale |
| Apériodicité fixe 1 kHz / 0,5, affinage 90k → 96k sur M1 | préférée 6/6, « le grésillement a quasiment disparu », mais un léger souffle |
| Apériodicité **apprise** par bandes + bruit glottique (affinage, même protocole) | les parts apprises **s'effondrent** vers 0 entre 0,75 et 3 kHz en 1 000 pas ; moins bonne que la part fixe, 4/4 |
| Réentraînement fr5v complet avec apériodicité fixe + `filter_pad 2` + prosodie découplée, 90k | échange grésillement contre souffle (M1 : « le publié grésille plus, le réentraîné souffle plus ») ; WER inchangé |
| Mesures « rugosité 30–150 Hz », « apériodicité par bande », kurtosis 2–8 kHz | échouent à la porte : le réseau qui grésille mesure comme le professeur propre |

Conséquence pour V2 : l'apériodicité apprise sous les pertes actuelles (piste P5) a déjà échoué une fois ; la phase
des impulsions n'a jamais été jugée à poids constants sur le réseau.

## 1. P0 — Le facteur de crête passe-t-il la porte ?

Mesure : médiane du rapport pic / RMS sur les trames fortes de 20 ms (40 % les plus fortes), pleine bande, code de V1.
Porte : sur toutes les paires déjà jugées à l'aveugle, le clip au facteur le plus bas doit être celui que l'auditeur
a trouvé le plus propre. Script : `p0_gate.py` (carnet), 6 pages, 27 paires.

| | Accord |
|---|---:|
| Repères (voix d'origine contre ajustement grésillant) | 6 / 6 |
| Autres paires (affinages, réentraînement 70k/90k, Tier 2 35k/90k) | 13 / 21 |

Écarts typiques entre les deux clips d'une paire : 0,02 à 0,1, pour des valeurs de 2,3 à 3,1.

**Verdict : échec.** Le facteur de crête sépare les cas grossiers (ajustement froid contre professeur, sans GAN contre
avec GAN) mais pas les différences que l'oreille juge entre modèles entraînés (62 %, guère mieux que le hasard). Pour
P1 et P2, seule l'écoute décide ; le facteur de crête n'est rapporté qu'à titre indicatif.

## 2. P1 — Phase des impulsions à poids constants

Hypothèse : le train d'impulsions est à phase nulle (toutes les harmoniques en phase, impulsions maximalement
pointues) ; aux F0 graves, chaque impulsion devient un clic audible. Les pertes d'amplitude ne voient pas la phase.

Méthode (`v2/p1_dispersion.py`) : un passe-tout fixe est appliqué au train d'impulsions à l'inférence. Mêmes poids,
même tirage de bruit, spectre d'amplitude inchangé, aucun bruit ajouté. Bras :

| Bras | Phase |
|---|---|
| `chirp1`, `chirp3` | quadratique (retard de groupe croissant linéairement avec la fréquence, jusqu'à 1 / 3 ms à Nyquist), introduite entre 500 et 1 000 Hz (bande basse cohérente), façon « pulse dispersion filter » de MELP |
| `lf0.7`, `lf1.2`, `lf1.7` | phase de la composante à **phase maximale** d'une impulsion glottique LF (dérivée du débit, paramétrage Rd de Fant 1995), à la F0 médiane de la phrase ; \|H\| = 1 partout |

Composante à phase maximale : par cepstre complexe, l'instant de fermeture glottique t_e placé à l'origine, la phase
d'ouverture aux temps négatifs, phase linéaire entière retirée, quéfrences négatives conservées. Contrôle croisé par les
zéros du polynôme hors du cercle unité : mêmes retards de groupe. Effet mesuré : le passe-tout LF avance surtout les
premières harmoniques (−1,5 à −2,3 ms vers 150 Hz), presque rien au-dessus de 1 kHz. La phase LF est donc une phase
basse fréquence ; la dispersion MELP agit au contraire dans les aigus.

Clips : Tier 2 90k (M1 phrases 1 et 3, F1 phrase 1) et modèle publié fr5v 90k (NM phrase 1, M1 phrase 1), durées
identiques d'un bras à l'autre.

Facteur de crête (indicatif) :

| Clip | réf. | chirp1 | chirp3 | lf0.7 | lf1.2 | lf1.7 |
|---|---:|---:|---:|---:|---:|---:|
| Tier 2, M1 p1 | 2,45 | 2,44 | 2,42 | 2,60 | 2,63 | 2,54 |
| Tier 2, M1 p3 | 2,58 | 2,60 | 2,57 | 2,83 | 2,83 | 2,83 |
| Tier 2, F1 p1 | 2,30 | 2,26 | 2,18 | 2,31 | 2,30 | 2,29 |
| Publié, NM p1 | 3,13 | 3,12 | 3,23 | 2,72 | 2,65 | 2,63 |
| Publié, M1 p1 | 2,58 | 2,60 | 2,61 | 2,75 | 2,70 | 2,66 |

Écoute à l'aveugle : 12 paires (Tier 2 M1 phrase 1 × 5 bras contre la référence ; publié NM phrase 1 × 5 bras ;
repère ; contrôle F1 `chirp3`). Question : lequel grésille le moins, et l'un des deux souffle-t-il ?

**Verdict (décodé par script) : « pareil » sur les 11 paires, repère reconnu (page valide).** Aucun des cinq passe-tout,
ni la dispersion MELP dans les aigus, ni la phase glottique LF dans les graves, ne change le grésillement de M1
(Tier 2) ni de NM (modèle publié), ni le son de F1.

Lecture : aucun de ces passe-tout ne change le grésillement. Portée limitée : entre 1 et 2,5 kHz, la bande où il se
trouve (section 6), `chirp3` ne décale le retard de groupe que d'environ 0,2 ms et les bras LF de moins de 1 ms, pour une
période de 10 ms. P1 n'a donc pas testé une dispersion forte dans cette bande, et n'écarte pas l'hypothèse
« impulsions trop cohérentes en phase entre 1 et 2,5 kHz ».

## 3. P2 — La F0 de M1

### 3.1 F0 stockée contre FCPE

La F0 des features vient de `librosa.pyin` (fenêtre 1 024 échantillons à 24 kHz, F0 50–600 Hz, résolution 10 cents).
Comparaison avec FCPE (`torchfcpe` 0.0.4, 16 kHz) sur 150 phrases d'entraînement par voix, trames voisées pour les
deux (`p2_f0stats.py`) :

| Mesure | M1 (grésille) | F1 (propre) |
|---|---:|---:|
| F0 médiane | 101 Hz | 230 Hz |
| Écart médian pyin – FCPE | 17 cents | 14 cents |
| 95e centile de l'écart | 136 cents | 120 cents |
| Erreurs > 1 demi-ton | 7,5 % | 6,6 % |
| Erreurs d'octave | 0,25 % | 0,28 % |
| Sautillement trame à trame (médiane), pyin / FCPE | 30 / 30 cents | 20 / 27 cents |
| Désaccord sur le voisement | **8,2 %** | 3,7 % |

Lecture : la F0 stockée de M1 n'est pas plus bruitée que celle de F1 là où les deux extracteurs voisent. La seule
différence nette est le voisement : pyin et FCPE se contredisent deux fois plus souvent sur M1. Cela rejoint une mesure
antérieure (part des trames de voyelles voisées par pyin : F1 0,975, M1 0,884, NM 0,742). Là où pyin ne voise pas, la
F0 vue par l'oscillateur est interpolée.

### 3.2 Ajustement direct avec la F0 de FCPE

Test décisif prévu : l'ajustement direct froid de V1 (variantes `base` et `both`), F0 stockée contre F0 FCPE
(même nettoyage `continuous_pitch`), sur 3 phrases M1. Deux déjà jugées en V1 ; la troisième a le plus de désaccords
(pyin ne voise que 110 trames sur 428, FCPE 201 ; écart médian des courbes 2,1 demi-tons). Sur la première, environ
5 % des trames diffèrent d'une octave entre les deux courbes. 1 500 itérations par ajustement, CPU (`p2_fit.py`).

Pertes finales (stft / mel), F0 stockée → F0 FCPE :

| Phrase M1 | `base` | `both` |
|---|---|---|
| 1 (`2e91…`) | 0,743 / 0,120 → 0,719 / 0,106 | 0,765 / 0,120 → 0,760 / 0,119 |
| 2 (`0000…`) | 0,723 / 0,109 → 0,722 / 0,119 | 0,743 / 0,113 → 0,762 / 0,123 |
| 3 (`f409…`) | 0,858 / 0,139 → 0,837 / 0,144 | 0,902 / 0,152 → 0,855 / 0,149 |

Aucune F0 ne gagne nettement en reconstruction : FCPE est meilleure sur la phrase 1 et en stft sur la phrase 3,
moins bonne en mel sur la phrase 2.

Écoute à l'aveugle : 6 paires (FCPE contre F0 stockée, 3 phrases × 2 variantes) + repère.

**Verdict (décodé par script) :** repère reconnu (page valide) ; 3 paires « pareil », 3 préférences incertaines qui se
partagent (FCPE 1, F0 stockée 2). Commentaire : « les deux grésillent **affreusement** ». Sur la phrase 3, celle où
pyin perd le voisement, l'ajustement avec la F0 de FCPE est « beaucoup plus naturel en finale » (variante `base`).

Lecture : avec l'une ou l'autre courbe, l'ajustement direct grésille autant, et plus que le réseau (comme en V1) ;
voir la portée de ce résultat en section 5. En revanche, la F0 stockée est fausse là où pyin ne voise pas, ce qui s'entend sur
l'intonation : c'est un défaut de données distinct, qui touche la prosodie et non le grésillement.

## 4. Bilan et décision

| Piste | Résultat |
|---|---|
| P0 facteur de crête pleine bande | échoue à la porte (13/21) : l'oreille seule juge |
| P1 phase des impulsions, poids constants (MELP 1–3 ms, LF Rd 0,7–1,7) | « pareil » 11/11 ; dispersion trop faible entre 1 et 2,5 kHz pour conclure (section 6) |
| P2 F0 de M1 (pyin contre FCPE) | ne change pas le grésillement de l'ajustement direct (portée limitée, section 5) ; F0 stockée fausse là où pyin ne voise pas (défaut de prosodie, à part) |

Ce bilan a été écrit avant P3 et avant la localisation sur le réseau ; il est remplacé par les sections 5 et 6 :
P2 et P3 ne valent que pour l'ajustement direct, P1 n'a pas testé de dispersion forte entre 1 et 2,5 kHz, et le
grésillement du réseau se trouve dans la phase de cette bande. P5 (apériodicité apprise) a déjà échoué une fois par
effondrement des parts (section 0).

## 5. P3 — Perte ou représentation (ajustement direct 2×2)

Ajustement direct froid (contrôles libres par trame, F0 stockée, durées oracle), 1 500 itérations, 2 phrases M1,
VM CPU Colab. Bras : `cep_anti` 16 (comme entraîné) ou 64 (2,7 ms de phase anticausale au lieu de 0,67 ms) ×
perte d'amplitude seule (2·stft + 10·mel) ou la même plus les **critiques GAN figés** du modèle publié (état
d'entraînement au pas 90 351 : adversarial + 30 × feature matching contre l'enregistrement, 2 extraits de 8 192
échantillons par itération, gradient GAN ramené à 0,7 × celui de la reconstruction, comme à l'entraînement).

Pertes finales (stft / mel) :

| Phrase | `mag16` | `mag64` | `gan16` | `gan64` |
|---|---|---|---|---|
| 1 (`2e91…`) | 0,736 / 0,112 | 0,690 / 0,095 | 0,814 / 0,141 | 0,763 / 0,115 |
| 2 (`0000…`) | 0,723 / 0,112 | 0,658 / 0,087 | 0,851 / 0,142 | 0,758 / 0,117 |

La phase anticausale longue reconstruit mieux (mel −15 à −22 %). Les critiques coûtent de la reconstruction, comme
attendu ; avec `cep_anti` 64, ce coût est presque effacé.

Écoute à l'aveugle : chaque bras contre `mag16`, 2 phrases, + repère. **Verdict (décodé par script) :** repère
reconnu ; « tout le reste est identique » (6/6).

### Portée de P2 et P3 (correction)

P2 et P3 ont été jugés sur l'**ajustement direct**, pas sur le réseau. L'inspection des spectrogrammes et des formes
d'onde (même phrase M1, mêmes F0 et durées) montre que ce sont deux défauts différents :

- l'ajustement direct grésille par un **train de clics** : au-dessus de 2,5 kHz, un clic isolé par période, presque rien
  entre deux ; les passages soufflés de la voix d'origine y sont rendus par des impulsions strictement périodiques ;
- le réseau ne fait pas cela : la périodicité de l'enveloppe des aigus à la période de F0 vaut 0,20 pour le réseau,
  0,32 pour la voix d'origine et 0,55 pour l'ajustement (moyenne sur les trames fortes) ; de même, quatre mesures
  antérieures (kurtosis 2–8 kHz, rugosité 30–150 Hz, apériodicité 500 Hz–1 kHz, facteur de crête) placent le réseau
  de l'autre côté de la voix d'origine que l'ajustement.

Conséquence : P2 et P3 montrent que ni la F0, ni des critiques GAN figés, ni une phase anticausale longue ne
corrigent l'**ajustement direct**. Ils ne disent rien du grésillement du **réseau** : la F0, la perte et la
représentation ne sont pas écartées pour lui, et ces résultats ne justifient pas P6.

## 6. Localisation à l'oreille sur le réseau

Après l'inspection des spectrogrammes, la localisation s'est faite par écoute directe (pas de paires : chaque version
sous une lettre neutre, ordre tiré au hasard, « grésille oui / un peu / non »), sur deux phrases M1, avec le réseau
fr5v 90k guidé par les contrôles du corpus (mêmes F0, durées et énergie que l'enregistrement, donc aligné sur lui).

**Hybrides par bande** (masques complémentaires à phase nulle, transition ±8 %), cohérents sur les deux phrases :

| Version | Grésille ? |
|---|---|
| enregistrement (témoin) | non, le meilleur |
| enregistrement < 5 kHz + réseau > 5 kHz | non, le meilleur |
| enregistrement < 2,5 kHz + réseau > 2,5 kHz | non (au pire très léger, ou souffle) |
| réseau < 1 kHz + enregistrement > 1 kHz | non (idem) |
| enregistrement < 1 kHz + réseau > 1 kHz | oui |
| réseau < 2,5 kHz + enregistrement > 2,5 kHz | oui |
| réseau < 5 kHz + enregistrement > 5 kHz | oui |
| réseau (témoin) | oui |

→ le grésillement du réseau est **entre 1 et 2,5 kHz**.

**Amplitude contre phase dans cette bande** (STFT 1 024 / 128, le reste est l'enregistrement). Versions jugées les
meilleures : l'enregistrement et l'amplitude du réseau avec la phase de l'enregistrement, sur les deux phrases ; la
moitié 1–1,6 kHz du réseau sur une phrase seulement. Les autres versions n'ont pas été citées : amplitude de
l'enregistrement avec la phase du réseau, amplitude du réseau lissée sur ±2 trames, réseau 1–2,5 kHz, réseau
1,6–2,5 kHz.
→ à l'échelle d'une fenêtre de 43 ms, le défaut n'est pas dans l'amplitude du réseau ; il passe par sa phase.

**Jitter** (irrégularité d'une période à l'autre ajoutée à l'oscillateur : 0,5 / 1 / 2 % sur toutes les harmoniques,
2 / 4 % au-dessus de 1 kHz) : toutes les versions grésillent, l'enregistrement non. → la régularité des impulsions
d'une période à l'autre n'est pas la cause.

**Mesures** (aucune ne sépare le réseau de l'enregistrement dans 1–2,5 kHz) : énergie de chaque impulsion selon sa
position dans la trame ; variation d'énergie d'une période à l'autre ; rapport harmoniques / inter-harmoniques ;
régularité de la phase d'une trame à l'autre. Sur la plupart, le réseau est un peu plus régulier que l'enregistrement.
Remarque : la F0 de M1 (94–99 Hz) et de NM (87 Hz) est proche de la cadence des trames (93,75 Hz) ; aucun effet de
position dans la trame n'a été mesuré.

Hypothèse restante : à l'intérieur de chaque période, les impulsions du réseau sont trop cohérentes en phase entre 1
et 2,5 kHz (un clic net par période dans cette bande), là où l'enregistrement étale l'énergie. Cela s'accorde avec
l'effet de l'apériodicité fixe au-dessus de 1 kHz (section 0).

**Dispersion forte confinée à la bande** (passe-tout sur le train d'impulsions, seulement entre 0,9 et 2,6 kHz : retard
de groupe +D puis −D avec D = 5 ou 10 ms, ou phase aléatoire lisse ; graves et aigus vérifiés identiques, bande
1,1–2,4 kHz décorrélée à −0,07…0,14) : seules les voix d'origine sont citées comme propres ; aucune des trois
dispersions ne retire le grésillement. → l'hypothèse « impulsions trop cohérentes en phase dans la bande » n'est pas
confirmée sous cette forme.

Rendu libre contre rendu guidé : trois rendus libres du modèle publié, jugés sans voix d'origine sur la même page,
avaient semblé « corrects ». Vérification sur une page avec, pour 3 phrases M1, la voix d'origine, le rendu guidé et le
rendu libre : les deux rendus grésillent sur les 3 phrases, le libre pire que le guidé sur l'une. La localisation faite
sur des rendus guidés vaut donc pour l'usage réel ; un jugement sans référence à côté est plus indulgent.

**Échelle de temps** (amplitude du réseau avec la phase de l'enregistrement, dans 1–2,5 kHz, à des fenêtres STFT de
43, 21, 11, 5 et 2,7 ms) : propre à 43, 21 et ~11 ms ; le grésillement revient à 5 ms et un peu plus à 2,7 ms.
Complément : l'amplitude de l'enregistrement à 5 et 11 ms avec la structure fine du réseau n'est pas citée comme
grésillante (une phrase nette, l'autre « différences fines »). → le grésillement passe par l'**enveloppe courte
(≤ 5 ms) de la bande 1–2,5 kHz**, c'est-à-dire la répartition de l'énergie à l'intérieur de chaque période glottique
(environ 10 ms pour M1).

Sources : la branche bruit ne fournit que 10 à 14 % de l'énergie de M1 dans cette bande (3 à 4 % pour F1) ; la branche
harmonique seule a la même enveloppe par période que le réseau complet. Les enveloppes moyennes par période ne
tranchent pas (calage différent entre fermeture estimée et impulsion de l'oscillateur ; F1 propre s'écarte autant).

Lien possible avec la recette : la perte spectrale d'entraînement utilise des fenêtres de 512, 1 024 et 2 048
échantillons (21 à 85 ms) et un mel à 1 024 ; seuls les critiques GAN contraignent l'enveloppe à l'échelle de 5 ms. Pour
une voix grave (période de 10 ms) l'erreur d'enveloppe au sein de la période est perceptible ; pour F1 (4 ms) elle se
fond dans le timbre. Mesure à l'appui, à confirmer : l'erreur de log-amplitude réseau contre enregistrement dans
1–2,5 kHz est égale pour M1 et F1 à la fenêtre de 512 (0,67–0,70 contre 0,65–0,67), mais nettement plus forte pour
M1 à la fenêtre de 128 (0,93–0,96 contre 0,71). Réserves : l'écart existe aussi sous 1 kHz, et un décalage des
impulsions entre réseau et enregistrement gonfle l'erreur à fenêtre courte davantage pour une période longue.

## 7. Essai : critiques spectraux courts (Tier 2, F1 + M1, 0 → 35k)

Suggestion de l'agent externe, corrigée : deux critiques spectraux à fenêtres courtes, `(128, 32)` et `(256, 64)` (5,3 et
10,7 ms), ajoutés après les critiques existants (`--extra-critic-resolutions 128:32,256:64`) et **exclus du feature
matching** (`--extra-critics-adversarial-only`) : le feature matching compare réel et généré position par position, et les
impulsions de l'oscillateur ne sont pas calées sur l'enregistrement, donc à cette échelle il récompenserait une enveloppe
plate. Code `6b499e5` (un run sans ces options est identique à avant ; tests `tests/test_short_critics.py`).

Run apparié au premier essai Tier 2 (mêmes données, config, graine et recette ; Colab L4, bf16) : 2,0 it/s pendant le GAN
au lieu de 2,6–2,85 ; 11,3 unités (une première tentative a été perdue avec sa VM, faute d'états rapatriés en cours de
route ; la relance rapatriait chaque état).

Validation à 35k, critiques courts / témoin : mel prédit 0,509 / 0,506 ; mel réel 0,486 / 0,484 ; pitch 1,42 / 1,37 demi-ton ;
pauses 0,984 / 0,984 ; voisement 0,964 / 0,965.

Écoute à l'aveugle (M1 phrases 1, 2, 3 ; F1 phrases 1 et 3 ; repère reconnu) : « les voix F sont bonnes, les voix M grésillent
beaucoup dans les deux cas ». **Aucun effet** des critiques courts sur le grésillement.

## 8. Essai : remodeler l'enveloppe dans la période (poids constants)

Enveloppe moyenne de la bande 1–2,5 kHz sur une période (3 phrases M1, normalisée, de 0 à 90 %) : enregistrement
1,45 → 0,60 → 1,50 (forte remontée avant la fermeture suivante) ; réseau 1,22 → 0,69 → 0,90. La bande 1–2,5 kHz du réseau
a été multipliée par un gain fonction de la phase de l'oscillateur, pour lui donner la forme de l'enregistrement (trois
calages) ou une montée en cosinus avant chaque impulsion ; vérifié : l'enveloppe obtenue suit celle de l'enregistrement
(1,44 → 0,53 → 1,55). Écoute directe, 2 phrases : seuls les enregistrements sont propres ; les quatre variantes grésillent.

Lecture : la forme **moyenne** de l'enveloppe dans la période n'est pas en cause. Ce que l'amplitude à court terme de
l'enregistrement apporte (section 6) tient à autre chose : variations d'une période à l'autre, détail spectral à 5 ms,
ou les deux.

## 9. Bilan au 4 décembre

Établi à l'oreille sur le réseau : le grésillement des voix graves est entre 1 et 2,5 kHz, porté par l'amplitude à court
terme (≤ 5 ms), pas par le spectre à 43 ms. Rien de ce qui a été essayé ne le retire : F0, jitter, phase des impulsions
(faible ou forte, dans la bande ou partout), critiques spectraux courts, forme moyenne de l'enveloppe dans la période.
Seule l'apériodicité fixe le masque, au prix du souffle (réentraînement fr5v, section 0).

Options : accepter le compromis de l'apériodicité fixe (réentraînement fr5v à 70k–90k jugé « globalement correct »,
WER inchangé, mais non exportable sans portage) ; ou une autre forme de synthèse pour la branche harmonique (P6), plus
coûteuse, à cadrer d'abord.

Piste annexe, indépendante du grésillement : refaire la F0 des voix graves avec un extracteur qui voise mieux
(FCPE, RMVPE), pour l'intonation.
