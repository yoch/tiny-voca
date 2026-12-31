# Non-destructive Migration Notices for `ymelka/tiny-voca-french`

Apply **only after** `ymelka/vocafr` (Model) and `spaces/ymelka/vocafr` (Static Space) are live and verified.
Do **not** rename, delete, or alter existing files or commit history (`cb6769a5...` is pinned in `src/tiny_voca/g2p_fr.py`).

## 1. Model Repo (`ymelka/tiny-voca-french/README.md`)

Add to YAML frontmatter:
```yaml
new_version: ymelka/vocafr
```

Insert directly below the frontmatter, keeping the existing README intact below:
```markdown
> [!IMPORTANT]
> **This project continues as [VocaFR](https://huggingface.co/ymelka/vocafr).**
> Six new Apache-2.0 French voices in a single 4.92 MB file (`vocafr-standard.gguf`), or four voices in 3.14 MB (`vocafr-lite.gguf`), with neural FrenchG2P included and optional 16 KB WASM SIMD128 acceleration (up to 79× real time).
>
> **[▶ Try VocaFR live](https://huggingface.co/spaces/ymelka/vocafr)** · **[Get the VocaFR model](https://huggingface.co/ymelka/vocafr)**
>
> This repository remains public and unchanged for existing integrations (`F1`, `M1`, `GF2`, `NM`, `SW` and pinned G2P checkpoints). VocaFR uses different voices and filenames and is not a drop-in replacement.
```

## 2. Legacy Space (`spaces/ymelka/tiny-voca-french`)

In `index.html`, insert as the first element inside `<body>` (no auto-redirect, legacy demo remains functional):
```html
<aside aria-label="Nouvelle version" style="padding:12px 20px;background:#1642f0;color:#fff;text-align:center;font:500 15px/1.5 system-ui,sans-serif">
  Ce projet continue sous le nom <strong>VocaFR</strong> : six nouvelles voix Apache 2.0, dès 3,14 Mo.
  <a href="https://huggingface.co/spaces/ymelka/vocafr" target="_blank" rel="noopener" style="color:#fff;font-weight:700;text-decoration:underline;margin-left:8px">Essayer VocaFR ↗</a>
</aside>
```

In Space `README.md`, set `pinned: false` and insert directly below the frontmatter:
```markdown
> **This demo has a successor: [VocaFR](https://huggingface.co/spaces/ymelka/vocafr).**
> This Space remains online for the legacy five-voice release ([ymelka/tiny-voca-french](https://huggingface.co/ymelka/tiny-voca-french)).
```
