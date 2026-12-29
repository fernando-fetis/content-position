---
name: figures
description: 'How every figure of the project is designed, drawn, reviewed and included, from experiments (figures.py of each one) or synthetic (docs/figures/figures.py): the choice of representation, the style of src/utils/plots.py (sizes, fonts, weights, palette, model names and colours), English text, vector output, captions and the review script. Use whenever drawing, changing, reviewing, captioning or including a figure.'
---

# Figures

## Where a figure lives
- From real results: in the experiment that produces them, drawn by its `figures.py` from its summary only (`experiments/NN_name/figures/<name>.pdf`).
- Synthetic (a construction, a schematic, an example with made-up numbers): `docs/figures/figures.py` (`make theory-figures`), which writes `docs/figures/<name>.pdf`. An illustration is never dressed as measured data.
- The same PDF serves the document and the paper, and its text is always in English. A figure that only the paper includes (a smaller version, a selection of panels) is named `paper_<name>.pdf`, here and in its experiment, and is drawn by the function `paper_<name>`. Captions are in the language of the text that includes them.
- Remove a figure, with its code, only after confirming that no text includes it. Figures are regenerated, never edited by hand, and an unchanged figure comes out byte-identical.

## Choosing the representation
- State the one comparison the figure must make readable, and pick the form that makes it a short visual judgement: positions on a shared axis before lengths, lengths before areas, areas before colours; distributions as densities, quantile bands or boxes rather than overlapping points; the same quantity on the same axis across panels; a log scale when values span orders of magnitude.
- Draw the reference the reader compares with (a bound, $y = x$, a chance level).
- One message per figure: split a figure that says two things, remove what does not serve the comparison. If a requested figure has a better representation, propose it with a one-line reason.

## Style
All of it lives in `src/utils/plots.py`; figure code imports its constants and helpers and never writes a size, a weight or a colour of its own.
- Size: `figure(height, width)` takes inches and a fraction of `TEXT_WIDTH`. Figures are drawn at their printed size and included without a width, so that text has the same size in all of them. Those named `paper_*` are drawn inside `with paper_text():`, at `COLUMN` or a fraction of the text width.
- Text: `FS` by default, `FS_SMALL` where it does not fit, `FS_TINY` for numbers inside panels. The notation of the document ($\mathbb{V}$ for variances, $\sigma_{\zeta,f}^2$, $P_h$).
- Lines: `LW_BOLD` (the curve a panel is about), `LW` (data), `LW_THIN` (secondary data, axes), `LW_HAIR` (guides). Markers: `MS*`, and `SCATTER*` for areas.
- Colours: greys from `INK` to `LIGHT`; the components in `PART_COLORS` (positional purple, symbolic green, interaction orange), always in that order; the rules in `METHOD_COLORS` (ours blue, estimators of the same quantity teal, published methods warm, baselines grey); models through `model_label` and `model_color`; ordered series with `ordered(n)`; `CMAP` for signed matrices, `SEQ_CMAP` for sequential quantities. A new colour is added there, in its family.
- Vector only: `save_figure` crops to the content and refuses raster images. Matrices with `matrix()` or `pcolormesh(edgecolors='face', linewidth=MESH_LW)`, never `imshow` or `rasterized=True`.
- Layout: no title that repeats the caption, no frames, no top or right spines. Panels of a row have equal heights, aligned axes and labels (a), (b), ... Direct labels when there are few series; otherwise legends below the panels or in a free corner, never on the data.
- Diagrams: horizontal or vertical arrows that meet a box perpendicular to its edge, flows from left to right or top to bottom, one arrow convention.

## Captions and inclusion
- A caption says what each panel shows, on which data, how it is aggregated and what to look at, without repeating the legend. It never names files or experiments.
- The text cites each figure where it is discussed. Figures float, and never land inside a proof.
- In the document: `image("/experiments/NN_name/figures/<name>.pdf")`, without `width:`. In the paper, `\includegraphics` finds the same files through its `\graphicspath`.

## General rules
- Python with matplotlib only (no plotly or seaborn); diagrams inside a document in a Typst-native tool (CeTZ), never TikZ.
- Real data and real simulations, never an imitation: a published figure is reproduced from its source with the paper cited, and an illustrative curve is labeled as such. An illustrative axis measures something concrete, never "x".
- Fixed seeds; only figures the texts use exist, and a dropped figure is deleted with its code.
- Two series without a palette role: blue and amber (readable with colour blindness), green only as the third.
- Text inside a figure never cites a statement by number.

## Review
`.agents/skills/figures/scripts/review.sh <pdf or folder>` renders to `.temp/figures/` and fails on raster images. `.venv/bin/python .agents/skills/figures/scripts/inclusion.py` checks that every figure is included by a text and named as this skill says. Look at every changed figure: no overlapping text, nothing cut, the comparison readable at printed size.
