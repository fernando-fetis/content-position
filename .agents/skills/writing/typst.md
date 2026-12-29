# Typst

## The project's library (`docs/notes/style.typ`)
- `note`: the template of the document (page, title, abstract, contents, captions, bibliography).
- Environments, sharing one counter: `#definition[title][body]`, `#proposition`, `#corollary`, each with its label (`<def:...>`, `<prop:...>`, `<cor:...>`). `#prompt-box("...")` shows a prompt verbatim, and `ruled-table((header cells), ...)` is a table with horizontal rules only.
- Operators: `EE`, `PP`, `Var`, `Cov`, `Re`, `Im`, `tr`, `softmax`, `unif`, `argmin`, `argmax`, `med`, `cl`, `inner(a, b)`, `ind` (the indicator), `iu` (the imaginary unit). `rev[...]` marks in red the changes of a revision round. Typst has symbols with some of these names (`Im`, `Re`), so a missing macro compiles and prints another glyph. Where a macro exists, always use it; add one for a new operator, not for a symbol just because it recurs, and never shadow a built-in.

## Conventions
- One paragraph per line, a blank line between paragraphs, decimal point (`0.5`), no LaTeX commands.
- Root-absolute imports and images (`/docs/notes/style.typ`, `/experiments/NN_name/figures/<name>.pdf`): compile with `make docs` or `typst compile --root . <file>`.
- `phi.alt` (ϕ), never `phi`; `tilde` for "distributed as".
- Fractions, absolute values and the rest of the uniform math source: the checklist in `editing.md`.

## Pitfalls
- `[|` in math is a double bracket: write `EE_i [abs(x)^2]`.
- `P_h(D)` puts `(D)` in the subscript: write `P_h (D)`.
- Bash heredocs and Python `'''...'''` strings eat the trailing `\` of aligned equations: edit those lines with the Edit tool.
- `image` with only a width inside a shorter box is cropped; `measure` cannot resolve relative widths (use `layout`); weak `v()` collapses (use `block(below: ...)`).
- A font that is not installed silently falls back.
- `#place.flush()` before the bibliography keeps floats out of it. A figure that lands inside a proof moves after it or takes `placement: bottom`.
