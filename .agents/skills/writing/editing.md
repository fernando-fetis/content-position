# Revising and auditing a document

How a document the owner is revising round after round is edited, and the checklist used to audit it. General: it applies to any Typst document (notes, papers, chapters), in any language.

## The revision loop
- At the start of each round, commit and push the owner's own changes as they are (`<doc>: user edits`) before touching anything. Never undo or rewrite them silently; if one looks wrong, fix it as below.
- The document defines a red marker (e.g. `#let rev(body) = text(fill: red, body)`). Every change made by the agent in a round (new text, rewrites and corrections of the owner's text) is wrapped in it, so the owner can review exactly what changed. A deletion cannot be shown in red: mention notable deletions in the reply.
- Edits are surgical: change the fewest words that fix the problem, keep the owner's wording, structure and choices elsewhere. Rewrite a whole paragraph only when asked or when it is unrecoverable, and then mark the whole paragraph.
- When the owner says the red was reviewed, remove the markers (keep the text) before the next changes; only the new round's changes are red. When the owner asks for changes "en negro" (sections not yet read, global cleanups), make them without markers.
- Errors found in the owner's new text (typos, wrong formulas, broken references, notation that changed) are fixed in red, and listed briefly in the reply.
- Wrapping math in the marker: wrap a whole inline formula (`#rev[$...$]`) or a whole display; never wrap part of a formula, and avoid splitting an interval like `[0, pi)` across the marker. A script that strips the markers must skip `$...$` when it balances brackets.
- Verify every claim written (numbers against the summaries, statements against their proofs, descriptions against the code) before marking it as done. Compile and look at the changed pages after each round.

## Audit checklist (run on request, over the whole file)
Source hygiene
- No trailing spaces, no double spaces inside a line, no runs of blank lines (one blank line between blocks), no space before `,` `.` `;` `:` or after `(`.
- One paragraph per line (no hard wrapping); one sentence never split across lines.

Display equations
- One criterion for every display: the opening `$` and the closing `$` on their own lines, the equation between them, indented one level (a label goes after the closing `$`, as `$ <eq:name>`).
- Punctuation that ends the sentence goes inside the display, at the end of the equation.

Uniform math source (the same thing is always typed the same way)
- Absolute values and cardinalities with `abs(x)`, norms with `norm(x)`, never `|x|` or `||x||` (a bare `|` is only a conditional bar, `EE[X | Y]`, with spaces around it).
- Fractions with `frac(a, b)`, not `a / b` or `1/2`, except a slash written on purpose (`\/`) inside a fraction.
- Ellipses `...`, arrows `->`, `|->`, relations `<=`, `>=`, `!=`, `:=` with one space on each side; no `dots`, `arrow`, `lt.eq`.
- An operator with a subscript followed by its argument: one space before a bracket or parenthesis (`EE_i [x]`, `Var_j (p_j)`, `P_h (D)`), consistently, since `P_h(D)` would put `(D)` in the subscript.
- No spaces just inside brackets (`[x]`, not `[ x ]`).
- Text inside math in quotes (`d_"model"`), operators as macros (`Var`, `softmax`); never retype an operator by hand.

Numbers
- Quantities are written as digits ("7 modelos", "4 planos"), never as words, except the article "un/una", pronouns ("cada uno"), idioms ("dos a dos") and the first word of a sentence.
- A number standing alone in prose is text (`0.9`, `64`); a number goes in math only as part of an expression, or when it is listed alongside math values (`las posiciones $0$ y $r$`). Negative numbers in math (`$-0.03$`) for the minus sign.

References
- Every cross-reference points to the most specific unit where the thing is defined: the subsection (x.x.x) rather than its section, the item of a statement ("@prop:x, ítem 2") when only one item is meant.
- One format for panels of a figure ("Figura 3 a", "Figura 3 a, b"), one for items ("@prop:x, ítem 2"), used everywhere.
- No reference to a removed or renamed label, statement item or symbol.

Notation and names
- Every symbol and term matches its current definition (after a rename, grep the old symbol and every reference to it, captions and figures included).
- Proper names (models, tasks, datasets) in one consistent typeface across text, tables and captions.

Figures and captions
- Text inside figures is in the language of the document, with its terms and notation.
- Captions are short, in a slightly smaller size than the body (set once in the template), and do not repeat what the legend or axes already say.
