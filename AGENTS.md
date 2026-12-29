# Project guide

Research project on how much position and how much symbol the attention heads with RoPE use: the exact decomposition of a head's counterfactual logit matrix into positional, symbolic and interaction components, its theory under RoPE, the experiments around it and the paper (target ICML 2027). The prior work it builds on (Urrutia et al.'s positional and symbolic heads, the uses of RoPE's planes) is its lineage, never a competitor.

## Layout
- `docs/`: `notes/main.typ`, the official document (Spanish, Typst, versioned with its PDF; the source of truth for definitions, notation and names), with its layout and macros in `notes/style.typ`; `paper/`, the ICML paper (English, LaTeX); and what they share: `references.bib` and `figures/` (synthetic figures and their script).
- `experiments/NN_name/`: one folder per experiment: code, config, summary, figures and a self-contained README with the exact formulas it computes.
- `docs/notes/notes_numbers.py` and `docs/paper/paper_numbers.py` compute the measured numbers of the two texts from the summaries.
- `src/`: shared code, with the input texts in `src/data/`; `Makefile`: every common command (`make help`); `README.md`: how the project is organized, set up and run. It describes folders, never the contents of single documents or experiments.
- `AGENTS.md` and `.agents/skills/`: this guide and the skills, shared by every coding agent, with the scripts each skill runs (the job table and everything about clusters is in `remote`); `.claude/skills` is a link to the same folder. Edit only the files of `.agents/`, with nothing specific to one agent.
- `todo.md` (untracked): the pending work, short. If present, keep it concise and remove completed items.
- `.temp/` (untracked): scratch space for temporary scripts, handwritten notes and audit reports. No tracked file depends on its contents or mentions them. Never delete what is there without asking.

## Skills
- `experiment`: how an experiment is organized, implemented, documented, verified and removed.
- `writing`: the style of every text, and what is specific to the document and the paper.
- `update-results`: from new raw results to the summary, the figures and the claims of the texts.
- `figures`: how every figure is designed, drawn, reviewed and included.
- `remote`: running experiments on a GPU machine, a SLURM cluster (CENIA) or Modal, their status and their results.
- `new-theory`: from handwritten mathematics to a transcription, a discussion and a place in the repository.
- `audit-experiment`, `audit-repo`: exhaustive audits of one experiment and of the repository.

## Rules
- Do what was asked. A question gets an answer, not edits; anything beyond the request is proposed in one line. An instruction with two meaningfully different readings gets a question first.
- Language: code, comments, commits, READMEs, configuration, figures and the paper are in English; only the document in `docs/notes/` is in Spanish.
- Every measured number in `docs/` comes from an experiment's `results/summary.json`; after changing a summary or a number, run the script of that text. The document changes only on the user's instructions.
- Figures are vector, with English text. The tracked summaries and figures are replaced only when the user asks for it.
- What an experiment computes is exactly what its sources define and describe. Definitions, statements and sections are cited by their label, never by number.
- Develop locally and run campaigns on compute nodes. Respect the requested test location. SLURM setup runs isolated CPU smoke checks before production. Never download model weights to the laptop.
- The code is not tied to one machine or cluster; what is specific to a cluster lives in its profile and in the `remote` skill. A change that would alter queued or running jobs waits until they end.

## Code
- Python 3.12; clean and minimal, with nothing abstracted beyond what is needed. Few comments, precise and concise.
- Type annotations always, in modern syntax (`X | None`, `list[int]`). Single quotes for strings and docstrings (`'text'`, `'''docstring'''`).
- Names follow the notation of the document.
- Never hard-wrap lines at a fixed column, in any file (code, Markdown, Typst, LaTeX): a statement or a paragraph stays on one line however long, and lines break only where the structure calls for it.

## Git
- Commit messages in one line, in English, without any attribution to an AI tool (no `Co-Authored-By`, no "Generated with").
- Commit and push when requested. Never commit secrets, raw results or personal information (names, user names, e-mails, home paths).
