# Backlog d'amélioration `FrenchG2P v3`

Audit systématique réalisé sur `g2p_4blk_wide_v2_best.pt` (`270/272` E01, `98,89 %` dual-oracle CNRS Lexique383 + Wiktionary ipa-dict, `64/64` E02, `0` `<unk>` / `0` chiffre résiduel sur les `22 511` textes uniques de `fr5v`).

Un éventuel `FrenchG2P v3` conserve exactement le même vocabulaire de 54 symboles (`frontend_fingerprint = 31807ddb...`) : il sera **100 % drop-in compatible** avec le modèle acoustique `TinyVoca` sans ré-entraînement acoustique.

---

## P0 — Impact fort / français courant

### 1. Emprunts anglais, termes tech & sigles modernes
- **Symptômes** :
  - `OK → o k a` (vs `o k e`), `yes → j e` / `i` (vs `j ɛ s`), `Code PIN → k ɔ d p i` (vs `p i n`), `USB-C → y ɛ s b e s` (vs `y ɛ s b e s e`), `.fr → f ɛ ʁ` (vs `ɛ f ɛ ʁ`), `l'OS → l o <sp> ɛ s`, `une IRM → y n i ɛ ʁ ɛ m`.
  - Emprunts : `pizza → p i z z a` (`/pitsa/`), `DJ → d e ʒ i` (`/didʒe/`), `fjord → f ʒ ɔ ʁ` (`/fjɔʁd/`), `React → ʁ a k t`, `Kubernetes → k y b ɛ ʁ n ə t`, `dataset → d a t a z ɛ`, `pipeline → p i p l i n`, `hoodie → ɔ o d i`.
  - **R-dropping UK** hérité d'eSpeak `(en)` : `framework → f ʁ e j m w œ k`, `workflow → w œ k f l o`, `brainstorming → b ʁ e j n s t ɔ m i ŋ`, `newsletter → n j u z l ɛ t ə`, `tee-shirt → t i ʃ œ t`, `sweater → s w ɛ t ə`, `leader → l i d ə`, `burger → b y ʁ ʒ e`.
  - **Coupures `<sp>` CamelCase** : `YouTube → j u <sp> t y b`, `MacBook → m a k <sp> b u k`, `iPhone → i <sp> f ɔ n`, `JavaScript → ʒ a v a <sp> s k ʁ i p t`.
- **Cause** : teacher eSpeak `(en)` non-rhotique + découpage CamelCase + faible couverture tech du corpus.
- **Fix v3** : étendre `_TEACHER_ACRONYMS` / `_FR_LEXICON_OVERRIDES`, restaurer `/ʁ/` sur les emprunts `-er`/`-or`/`-ork`, ajouter ~150 emprunts tech + domaines `.fr`/`.com` au corpus synthétique.

### 2. Homographes fréquents (`ben`, `fils`, `notions`, `l'est`, `sens`, `plus` négatif oral, `-ent`)
- **Symptômes** :
  - `ben` / `eh ben oui` → `b ɛ n` (vs `b ɛ̃`) — **seul vrai défaut lexical** du top 40 dual-oracle Lexique383 + ipa-dict (fréq. 24,2).
  - `mes fils` → `m e f i l s` (vs `m e f i s`, échec E01 `homo_16`) ; `fils` isolé → `f i l`.
  - `nous notions ces notions` → `n u n o s j ɔ̃ ...` (vs `n u n ɔ t j ɔ̃ ...`, échec E01 `homo_20`).
  - `Le délai l'est donc également` → `l ɛ s t` (vs `l ɛ`), `Je vous sens...` → `s ɑ̃ s` (vs `s ɑ̃`).
  - `qu'on la trouve plus` / `Vous ne vous en souvenez plus` → `p l y s` (vs `p l y`).
  - `ces sommes équivalent → e k i v a l ɑ̃`, `ils parent → p a ʁ ɑ̃`.
- **Cause** : règles teacher spaCy incomplètes (négation orale sans `ne`, `sens`, `nous notions`, `ben`) et sur-représentation de *l'est* (point cardinal) dans les templates synthétiques.
- **Fix v3** : règles teacher dédiées + rééquilibrage des templates contrastifs (`mes/tes/ses/nos/vos/leurs fils`, `l'est` verbe vs nom, `sens` après pronoms sujets/objets, `nous notions`, `plus` positif explicite seulement).

### 3. Digramme `gn` dur (`/ɡn/`) sur-converti en `/ɲ/`
- **Symptômes** : `cognitif → k o ɲ i t i f`, `cognition → k o ɲ i s j ɔ̃`, `ignition → i ɲ i s j ɔ̃`, `ignifuge → i ɲ i f y ʒ`, `magnat → m a ɲ a`, `gneiss → ɲ ɛ s`, `gnose → ɲ ɔ z`, `inexpugnable → i n ɛ k s p y ɲ a b l`, `prognathe → p ʁ ɔ ɡ n e j z`.
  *(OK : `stagner, diagnostic, agnostique, gnome, gnou, magma, dogme, énigme, fragment`.)*
- **Cause** : `_post_fix_teacher_phonemes` (`scripts/train_g2p_fr.py`) convertit `[n, j] → [ɲ]` sur tout mot contenant `gn`.
- **Fix v3** : allowlist `_GN_HARD_WORDS` dans `_post_fix_teacher_phonemes` + 1 exemple par famille dans le corpus synthétique.

---

## P1 — Impact moyen

### 4. Liaisons résiduelles interdites ou manquantes
- **Symptômes** : `vingt croissants → v ɛ̃ t k ʁ w a s ɑ̃` (`16` utts `fr5v`), `vraiment atteint / vraiment un → v ʁ ɛ m ɑ̃ t` (`5` utts `fr5v`), `des deux a → d ø z a`, `un ou deux en plus → d ø z ɑ̃`, `Bâtiment 2 A → d ø z a`, `de plus « beau » → p l y s`, `hors œuvre → ɔ ʁ œ v ʁ` (liaison `/z/` manquante), `il semblait inquiet → s ɑ̃ b l ɛ t`.
- **Fix v3** : templates synthétiques ciblés dans `scripts/build_g2p_corpus_fr.py` + garde `de plus` devant guillemet/parenthèse.

### 5. Lacunes Micro-TN (`src/tiny_voca/g2p_fr.py`) & bords CTC `(` `)`
- **Symptômes** :
  - Micro-TN (corrigeable **sans ré-entraînement**) : `200 m³/s → ... k y b ɛ s`, `10s` collé `→ d i ɛ s`, `1/2 L → œ̃ d ə m i ɛ l`, `chap. III → ʃ a p . j j i`, `cf. fig. 3 → s e ɛ f .`, `St. Louis`, `Bd. Haussmann`, `USD` / `CHF`, `Code PIN : 0409`.
  - Bords CTC : `{accolades} → a k o l a d )` (`(` avalée au début), `(Voir annexe.) → ( v w a ʁ a n ɛ k s .` (`)` avalée à la fin).
- **Fix v3** : compléter `normalize_french_for_g2p` (et `js/g2p_fr.js`) + ajouter ~200 phrases courtes encadrées par `(...)` dans le corpus v3.

### 6. Digrammes `ch` `/k/`, `ill` `/l/`, `qu` `/kw/`, `ti+V` `/sj/`
- **Symptômes** : `tachycardie`, `choléra`, `cholestérol`, `écholalie` (`ʃ` au lieu de `k`) ; `pupille`, `bacille`, `codicille` (`j` au lieu de `l`) ; `quartz`, `ubiquité`, `équestre`, `loquace`, `quadrillage` (`k` au lieu de `kw/kɥ`) ; `calvitie`, `satiété` (`t` au lieu de `s`).
- **Fix v3** : ~15 entrées dans `_TEACHER_AUDITED_LEXICON` + `LOANWORDS_AND_TRICKY`.

### 7. Consonnes finales muettes / prononcées
- **Symptômes** : **`succinct → s u tʃ i n`** (vs `/syksɛ̃/`, eSpeak le traite en italien !) ; `persil`, `nombril`, `fournil`, `chenil` (`/l/` prononcé) ; `cinq millions/milliards` (`s ɛ̃` vs `s ɛ̃ k`).
- **Fix v3** : 5 entrées dans `_TEACHER_AUDITED_LEXICON`.

---

## P2 — Cas rares / orthoépie

- `Deja vu` (sans accent sur minuscule suivante) → `d ə ʒ a` (alors que `Etre, Etat, Ecole, Eglise, Evidemment, A, Ca` sont tous OK).
- `hier` en fin de phrase longue (1/60 dans `fr5v`) → `j ɛ e`.
- `rien → ʁ i ɛ̃` (diérèse) vs `ʁ j ɛ̃` (synérèse majoritaire) ; `solennellement → s o l ɛ n ɛ l m ɑ̃` vs `/sɔlanɛlmɑ̃/`.

---

## Top 5 ROI (~80 % du gain pour une v3)

1. **Micro-TN (`g2p_fr.py` + `g2p_fr.js`, 0 GPU)** : `m³/s`, `10s`, `1/2 L`, `chap.`, `St./Ste.`, `Bd.`, `cf.`, `USD/CHF`.
2. **Lexique teacher ~25 mots + allowlist `_GN_HARD_WORDS`** : `ben`, `succinct`, `persil/nombril/fournil/chenil`, `cognit*/igniti*/ignifug*/magnat/gneiss/gnose`, `tachycardie/choléra/cholestérol`, `pupille/bacille`, `quartz/équestre/ubiquité`, `calvitie/satiété`.
3. **4 règles teacher homographes/liaisons + templates** : `nous notions`, `mes/tes/ses/nos/vos/leurs fils`, `sens` verbe, `l'est` verbe, `plus` positif explicite uniquement, `vingt + consonne`, `des deux a`, `un ou deux en plus`, `hors œuvre`, `vraiment + V`.
4. **Pack emprunts tech & sigles + fix r-dropping `(en)`** : `OK`, `PIN`, `USB-C`, `.fr`, `yes`, `pizza`, `DJ`, `fjord`, `iPhone/MacBook/YouTube`, `React/Kubernetes/dataset/pipeline`, `-er/-or/-ork`.
5. **~200 phrases `(...)` aux bords** dans le corpus v3 pour supprimer l'avalement CTC de `(` en début et `)` en fin d'énoncé.

---

## Suivi post-V4 (`g2p_4blk_wide_v4` : 271/272 E01, 94/94 V4 probe, 99,02 % dual-oracle)

P1/P2 résiduels observés lors de l'audit et des écoutes V4 (à corriger dans une éventuelle micro-passe V4.1) :

1. **`pizza` / `pizzas` → `/pitsa/` au lieu de `/pidza/`** : aligné sur la probe V3 italienne sourde (`t s`), mais en français courant (et dans Wiktionary `fr_FR.txt`) l'usage naturel est sonore **`p i d z a`** (comme `mozzarella → m ɔ d z a ʁ ɛ l a`). À corriger dans `scripts/g2p_fr_v4_data.py` + `tests/french_g2p_v3_probe.json`.
2. **`IA` (acronyme isolé, seul échec E01 `sym_29`) → `/j a/` au lieu de `/i a/`** : le modèle glisse `i` en `/j/` sur le sigle `IA` isolé (271/272 E01). Renforcer le contexte `IA` isolé et en phrase dans `scripts/build_g2p_corpus_fr.py`.
3. **`benchmark` (`b ɛ n t ʃ m a ʁ k`) — micro-pause perceptible `ben><chmark`** : sur `v2f_fr5v_115k`, le cluster `n + t + ʃ` avec `t` séparé génère une fermeture occlusive un peu longue (~50 ms) avant `ʃ` ; à ré-écouter sur le nouveau modèle acoustique compact `3L_160_384` (entraîné nativement avec `t ʃ` canonisé), et sinon envisager `b ɛ n ʃ m a ʁ k` ou une durée plus courte.
4. **Quelques rares cas V3 probe sur `wide_v4`** : `C'est OK` (`o <sp> k e`), `dpo@entreprise.fr` (`ɛ ɛ f ɛ ʁ`), `Le manager` (`m a n a d ʒ œ e`), `Vous en prenez plus` (`p l y`), `Rien de plus « beau »` (`p l y s`).

