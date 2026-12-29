# The document and the paper

## The document (`docs/notes/main.typ`)
- The single official text of the project and the source of truth for definitions, notation and names. It is one Typst file with the title, the abstract, the table of contents and the bibliography; layout and macros come from `docs/notes/style.typ`.
- It has no appendices and no proofs. A proof is written in the paper.
- Its order: the setup (attention, tasks, models), the positional and symbolic behavior of a head and its validation, the decomposition under RoPE, and the removal of the rotation. Each statement stands next to the measurements that validate it, is stated once where it belongs, and is cited by label elsewhere.
- The authors polish it together: it changes only on the user's instructions, and never gains results or claims on an agent's initiative. Disagreements are reported, not fixed silently.
- `notes_numbers.py`, next to it, holds its measured numbers: each claim is a fragment of the text written with values computed from the summaries, and the script reports those the text no longer matches. A new number is added there with its fragment; ranges are rounded to the nearest, bounds ("al menos", "a lo más") to the safe side.

## The paper (`docs/paper/`)
- LaTeX on the official ICML 2027 kit (`icml2027.sty`, `icml2027.bst` and the packages they load; ICML supports no other system). `main.tex` holds the packages, the theorem environments, the macros that mirror `docs/notes/style.typ` and the body, followed by the appendix files `appendix_tasks.tex`, `appendix_decomposition.tex`, `appendix_rope.tex`, `appendix_removal.tex` (formal statements with their methodology, results and full figures). `paper_numbers.py` prints the numbers that aggregate several summaries.
- The body presents results in prose and equations, without statement environments, and ends within 8 pages (check after every change); the AI use and impact statements follow it, outside the limit. Every statement is formal in an appendix, with the label it has in the document, and the proofs belong there too.
- The appendix keeps what makes the body reproducible and verifiable, not everything the document says.
- It follows the document: when both say the same thing, symbols, names and numbers agree. Each figure appears once.

## Checking
After every edit run `.venv/bin/python .agents/skills/writing/scripts/check_text.py [notes] [paper]`: it compiles, checks characters, references, overflows, the page limit, the numbers and the labels, and renders to `.temp/pages/` the pages that differ from the committed PDF (`--base` for another revision). Look at those pages: only what was edited changed, and no figure lands inside a proof.
