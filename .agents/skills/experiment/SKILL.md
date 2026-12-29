---
name: experiment
description: 'How an experiment of this project is organized, implemented, documented and verified (experiments/NN_name/): folder, stages, config, results and summary, figures, README. Use when creating, changing, cleaning, running locally or documenting an experiment.'
---

# Experiments

An experiment measures something the texts of `docs/` need. Its results are written there; the experiment itself holds code, config, summary, figures and a short README, never a report.

## Naming and order
`experiments/NN_name/`, two digits in natural order (from the shared measurement to the uses); dependencies point to lower numbers, and a config key names the source (e.g. `calibration_experiment: <NN_name>`). Renumbering moves every reference: config keys, `.agents/skills/remote/scripts/launch.py`, READMEs, `README.md`.

## A new experiment
Copy `template/` (next to this file: `run.py`, `figures.py`, `config.yaml`, `README.md`) to `experiments/NN_name/`, fill it in, add its jobs to `.agents/skills/remote/scripts/launch.py`, and run its smoke stages before production.

## Folder (final version only)
```
experiments/NN_name/
  run.py        the stages
  config.yaml   every parameter, and a smoke: block
  README.md     what the experiment measures and how (below)
  figures.py    every figure the texts of docs/ use, and only those
  results/      raw results per case (*.json + *.npz, untracked) and summary.json + summary.npz (tracked)
  figures/      the PDFs of figures.py (tracked)
  *.py          helpers used only by this experiment, few and named by what they hold (e.g. planes.py)
```
No one-off scripts, tests, inspection or merge scripts, backups or stale files: scratch work goes to `.temp/`. Shared code goes to `src/` (`README.md` lists every module); code used by one experiment stays in its folder. A module moves to `src/` when a second experiment needs it, and back into the experiment's folder when only one still imports it.

## Stages (`python src/run.py NN_name <stage> [--force] [--smoke] [--key value ...]`, or `make <stage> E=NN_name` for compute, summarize and check. `make figures` rebuilds all figures)
- `compute(cfg, exp)`: loads models one at a time (`src.core.models.for_each_model`) and writes one raw result per case with `save(result_path(exp, model, case), lambda: ...)`. A finished case is skipped, so a requeued job resumes, and a new variant (a new rule, task or arm) is a new case that runs alone without recomputing the others: design every experiment so. It reads another experiment's raw results only through the config key that names it. The parts come from `src/analysis/counterfactual.py` (closed forms) inside `src.core.models.stream_qk`; forward passes that need no gradients run under `@torch.no_grad()`.
- `summarize(cfg, exp)`: every derived number into `results/summary.json` (`write_summary`): variances averaged over prompts before any ratio, 95% BCa intervals (`src.utils.stats.bootstrap_mean`). It stores only what is used: a number or figure of `docs/`, or a quantity another experiment reads; an analysis nobody uses is removed with its code. No number of `docs/` exists outside a summary.
- `figures(cfg, exp)`: reads only the summary and draws, in `figures.py` (one `draw(cfg, s, out)`), the figures `docs/` includes, in the order they appear; a figure that only the paper includes is named `paper_<name>.pdf`.
- `check(cfg, exp)`: identity checks (edits against the intact model, closed forms against explicit computations) that fail above their tolerance.
- `make smoke` runs every stage of every experiment with `--smoke` (tiny-llama on the CPU, outputs under `.temp/smoke/`); every experiment must pass it, including contexts too short for some analyses (guard empty selections).

## Configuration
Keys shared across experiments: `models` (names of `src/models.yaml`), `tasks` (the lengths $N$ of each task of `src/core/tasks.py`; a case is named `<task>_<N>`), `n` (prompts per case), `seed`, `device` (`auto`), `dtype` (`float32`), `gpus` (1), `n_boot`; per-model values as `{default: ..., <model>: ...}` (`per_model`). Keys that split a run into jobs (`SELECTION` in `src/utils/results.py`) may differ between result files; any other difference makes `summarize` refuse unless `--force`. Every key is read by the code; the `smoke:` block overrides only existing keys.

## Code
General style in `AGENTS.md`; docstrings say what is computed and in which units, and nothing is abstracted beyond what the experiment needs. Names follow the notation of `docs/` (e.g. `var_p` for $Var(p_j)$, `sigma_zeta2`, `w2` for $|tilde(w)^f|^2$), so that the code reads as the text; when the text renames a symbol, the code follows, and docstrings and configs cite definitions, statements and sections by their Typst label in backticks (`prop:plane-closed-forms`, `sec:consistency`), never by number (numbers change whenever a statement is added) and never by naming the document; `.agents/skills/audit-repo/scripts/labels.py` checks that every cited label exists.

## README.md
A self-contained description of the experiment as it is, in English, short and precise. It never mentions the document, the paper, their labels or sections, earlier versions of the experiment or other designs, expected or obtained results, or analysis: it states exactly what the code computes, so that any later change to the texts can be checked against it. Sections:
- one paragraph: what the experiment measures, on which models and data;
- `Importance: high | medium | low`: how much the claims of the document rest on it (shown in status reports, while SLURM priority is set in the job table);
- `## Method`: the data (tasks, lengths, prompts, corpora, windows, seeds), every quantity it computes with its exact formula as the code implements it (in LaTeX math, with every symbol defined), the sets it uses (heads, planes, layers, thresholds), the aggregation (over what, means before ratios, intervals) and the edits or training it applies;
- `## Files`: one line per file;
- `## Running`: the cluster jobs and the local stages;
- `## Config`: the keys that set the design, with their values;
- `## Raw results` and `## Summary`: what each result file and each key of `results/summary.json` holds, with units, without values;
- `## Figures`: each file and what it draws (panels, axes, encodings);
- `## Notes` (optional): what is not stored, names of keys that differ from the symbols.

## Removing an experiment
An experiment that did not work, or that the document no longer uses, is removed with everything only it used, so nothing is left orphaned:
- first, give the user its record to keep outside the repository (the idea, what ran, the results with numbers, why it was removed and what would revive it, and the removed text of the document if it had any); nothing in the repository mentions it afterwards;
- its folder (code, config, README, summary, figures; raw results are kept outside the repository, never deleted without a copy);
- its jobs in `.agents/skills/remote/scripts/launch.py` (and its pilot list), and its rows in any dependency of another experiment (an experiment that reads it must be changed or removed first);
- the shared code in `src/` that only it imported (find the importers of each module), the models of `src/models.yaml` only it uses, the files of `src/data/` only it reads, and the entries of `docs/references.bib` cited only for it;
- what the document says about it, on the user's instructions (sections, figures, numbers, statements developed only for it), and the labels other files cite from those parts;
- then run `.agents/skills/audit-repo/scripts/labels.py`, `make smoke` and `make docs paper`, and update `todo.md`. The other experiments keep their numbers: gaps are fine.

## Verifying a change
For a changed design, run isolated smoke checks and audit the implementation against the methodology, keeping the outputs of the previous design until the new ones replace them. Use the reproduction script only for unchanged methodology with matching raw files and when rebuilding is in scope. New results enter the summary and the texts through the `update-results` skill.
