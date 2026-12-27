# Technical report v0

[Read the report](liteworld_report_v0.pdf) · [Scientific audit](../docs/cc/SCIENTIFIC_REVIEW.md) · [Presentation references](../docs/cc/EDITORIAL.md)

## Compile

With TeX Live including latexmk, pdfLaTeX, BibTeX, newtx, microtype, titlesec, balance, caption and booktabs, run from the repository root. On Ubuntu the main packages are `latexmk`, `texlive-latex-extra`, `texlive-fonts-extra` and `texlive-publishers`. The vector figures are included. Building the PDF requires no Python environment.

```bash
cd paper
latexmk -pdf -halt-on-error -interaction=nonstopmode -jobname=liteworld_report_v0 main.tex
```

To remove auxiliary files while keeping the article, run `latexmk -c -jobname=liteworld_report_v0 main.tex` in this directory.

## Regenerate figures

Use the [CPU installation](../docs/cc/INSTALL.md), including the thread settings, from the repository root. The optional first command regenerates frames from the controllers after the asset download. The second works offline with the included frames, CSV, archive and results. It replaces the four figure PDFs and two README images.

```bash
MUJOCO_GL=egl python -m liteworld.cc.demo --stills
MPLBACKEND=Agg python scripts/cc_paper.py
```

| Figure | Source and interpretation |
|---|---|
| [1. Method](figures/method.pdf) | [Paired targets](../src/liteworld/cc/learn.py) with illustrative frames from test key 7040003. These frames never enter training. |
| [2. Recovery](figures/recovery.pdf) | [MuJoCo frames and 50 Hz clearance](frames), CTS100 seed 11. Final tracking errors come from the [archive](../results/cc/replay.zip), columns 0 and 6 at the first probe, followed by no-op. See [selection rules](../docs/cc/DEMO.md). |
| [3. Horizon](figures/horizon.pdf) | [Validation authority](../results/cc/authority.json), pooled gain in utility and full gain of the short choice, including the archived key-bootstrap bounds. |
| [4. Effects](figures/effects.pdf) | [Independent reconstruction](../scripts/cc_release_audit.py) of paired binary changes and intervals from the replay archive and split choices. |

The [plot script](../scripts/cc_paper.py) uses Matplotlib with embedded TrueType fonts. Frame crops preserve the pixel aspect ratio. The plotted trace connects consecutive measured control boundaries without smoothing. The fall detector runs ten times faster. The live renderer depends on the graphics driver, and PDF metadata can vary with build time.

## Standalone forest plot

Run `python scripts/cc_forest.py` from the repository root for Figure 4 only. The [standalone script](../scripts/cc_forest.py) stores editable rows in percentage points, ordered as mean, lower bound and upper bound. Its estimates are rounded to eight decimal places. The full figure workflow checks every entry against the independently resampled archive and renders from unrounded numbers.

The vector PDF is 7.16 × 2.45 inches and embeds STIX TrueType fonts. The [white-background PNG](figures/effects.png) is 4,296 × 1,470 pixels at 600 dpi. The paper includes the PDF at native width. Markers, vertical offsets and line weights distinguish coincident estimates even without color.
