# V2 — Grésillement des voix graves : pistes de correction

**Démarré le** 3 décembre 2026 · **Branche** `exp/tier2-asymmetric` · **Statut** : P0, P1 et P2 faits, tous négatifs pour le grésillement ; décision sur P3 en attente.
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

Lecture : sur un réseau entraîné, le grésillement ne tient pas à la phase nulle du train d'impulsions. Avec l'essai
de V1 (dispersion dans l'ajustement direct : léger mieux, « sans être propre »), la piste « impulsions trop pointues »
est écartée comme cause principale. Le passage direct de P1 à P4 (source glottique paramétrique), prévu si P1
réussissait, ne se justifie pas.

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

Lecture : la F0 ne cause pas le grésillement ; avec l'une ou l'autre courbe, l'ajustement direct grésille autant, et
plus que le réseau (comme en V1). En revanche, la F0 stockée est fausse là où pyin ne voise pas, ce qui s'entend sur
l'intonation : c'est un défaut de données distinct, qui touche la prosodie et non le grésillement.

## 4. Bilan et décision

| Piste | Résultat |
|---|---|
| P0 facteur de crête pleine bande | échoue à la porte (13/21) : l'oreille seule juge |
| P1 phase des impulsions, poids constants (MELP 1–3 ms, LF Rd 0,7–1,7) | « pareil » 11/11 : pas la cause |
| P2 F0 de M1 (pyin contre FCPE) | pas la cause du grésillement ; F0 stockée fausse là où pyin ne voise pas (défaut de prosodie, à part) |

Ce qui reste établi : l'ajustement direct, qui a toute liberté par trame, F0 et durées oracle, grésille **plus** que le
réseau, quelle que soit la F0 et la phase de la source ; le GAN, seul terme qui voit la forme d'onde, atténue le
défaut ; le bruit apériodique le masque au prix du souffle.

Deux hypothèses restent ouvertes, et P3 les sépare :

1. **la perte** : les pertes d'amplitude (stft, mel) admettent des solutions qui grésillent ; une perte sensible à la
   phase ou à la forme d'onde (bras « perte » de P3) devrait alors donner un ajustement propre ;
2. **la représentation** : l'enveloppe par trame (cepstre causal 80 + anticausal 16, tenue sur 10,7 ms) ne peut pas
   reproduire M1 ; un cepstre anticausal plus long (bras `cep_anti` de P3) ou une tout autre tête (P6) serait nécessaire.

P4 (source glottique paramétrique) n'est plus prioritaire après P1. P5 (apériodicité apprise) a déjà échoué une fois
par effondrement des parts (section 0).

Piste annexe, indépendante du grésillement : refaire la F0 des voix graves avec un extracteur qui voise mieux
(FCPE, RMVPE), pour l'intonation.
