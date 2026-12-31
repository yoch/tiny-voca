# Legacy Migration Plan: `ymelka/tiny-voca-french` → `ymelka/vocafr`

**Apply ONLY AFTER `ymelka/vocafr` (Model) and `spaces/ymelka/vocafr` (Space) are live and verified.**

Do **NOT** delete, rename, or make `ymelka/tiny-voca-french` private:
- `src/tiny_voca/g2p_fr.py` pins `g2p/g2p_4blk_wide_v4_best.pt` at revision `cb6769a5aca83a76a1a620aa0691aba74a0bd80d`.
- Existing external users (1,040+ monthly downloads) and the `v1` tag depend on those exact paths and the original 5 voices (`F1`, `M1`, `GF2`, `NM`, `SW`).

---

## 1. Model repo `ymelka/tiny-voca-french` (`README.md`)

Add this single line inside the existing YAML frontmatter:

```yaml
new_version: ymelka/vocafr
```

Insert this callout directly below the closing `---` of the frontmatter (leaving the rest of `README.md` untouched):

```markdown
> [!IMPORTANT]
> **This project continues as [VocaFR](https://huggingface.co/ymelka/vocafr).**
> Six new synthetic Apache-2.0 French voices in a single **4.92 MB** file — plus **VocaFR Lite** (**3.14 MB**, 4 voices) running up to **79× real time** locally in the browser.
>
> **[▶ Try VocaFR](https://huggingface.co/spaces/ymelka/vocafr)** · **[Get the model](https://huggingface.co/ymelka/vocafr)**
>
> This repository remains online unchanged for existing integrations (`F1`, `M1`, `GF2`, `NM`, `SW` and pinned G2P revisions). VocaFR uses different voices and filenames and is not a drop-in replacement.
```

---

## 2. Space `spaces/ymelka/tiny-voca-french`

1. In `README.md`, keep `pinned: false` and add directly below the YAML frontmatter:

```markdown
> **This demo has a successor: [VocaFR](https://huggingface.co/spaces/ymelka/vocafr)** (6 voices, from 3.14 MB, up to 79× real time).
> This Space remains online for the original five-voice [ymelka/tiny-voca-french](https://huggingface.co/ymelka/tiny-voca-french) release.
```

2. In `index.html`, insert directly after `<body>` (no automatic JS redirect so the legacy demo stays usable):

```html
<aside aria-label="Nouvelle version" style="padding:12px 20px;background:#1642f0;color:#fff;text-align:center;font:500 15px/1.5 system-ui,sans-serif">
  Ce projet continue sous le nom <strong>VocaFR</strong> : six nouvelles voix Apache 2.0, dès 3,14 Mo.
  <a href="https://huggingface.co/spaces/ymelka/vocafr" target="_blank" rel="noopener" style="color:#fff;font-weight:700;text-decoration:underline;margin-left:8px">Essayer VocaFR ↗</a>
</aside>
```
