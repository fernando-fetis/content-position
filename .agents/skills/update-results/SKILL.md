---
name: update-results
description: 'What to do when an experiment has new raw results (fetched from the cluster or computed again): preview them without replacing anything, compare the new summary with the tracked one model by model, judge which claims of the texts hold, weaken or fail, replace the summary and figures, and update the numbers and conclusions of the document and the paper. Use when an experiment finishes, when partial results are inspected, or when asked what changed or whether the claims still hold.'
---

# Updating results

New measurements enter the texts in four steps. Looking at them (steps 1 and 2) changes nothing in the repository; replacing them (steps 3 and 4) is done only when the user asks for it.

## 1. Fetch and preview
- State first which cases are finished (`remote` skill, `scripts/status.py`). Partial results can be previewed, but they never replace a tracked summary unless the user asks.
- `.agents/skills/remote/scripts/fetch.sh NN_name` stages the raw files in a new folder under `.temp/`; compare the number of files with the source.
- `.venv/bin/python .agents/skills/update-results/scripts/preview.py NN_name <staged folder>` summarizes them and draws the figures under `.temp/preview/NN_name/`. The other experiments are read from their own results, so an experiment that depends on another one is previewed against its current raw files.

## 2. Compare and judge
- `.venv/bin/python .agents/skills/update-results/scripts/compare.py NN_name --new .temp/preview/NN_name/results/summary.json` prints the changes of configuration, the keys that appear or disappear, and for each quantity how much it moved over the models, where the most, and how many values changed sign. `--match REGEX` prints every value of the matching keys.
- Changes of configuration come first: with another design, a difference is not a failure to reproduce.
- Look at the new figures next to the current ones.
- List every claim of the document and the paper that rests on the experiment (its figures, the numbers of `notes_numbers.py` and `paper_numbers.py`, the abstract, the introduction and the conclusion included), and give each a verdict: holds, stronger, weaker or fails, with the old and the new number and the models that deviate. A count over models ("in $k$ of the 7") is recounted, not assumed.
- Report to the user in that order: whether anything important changed, the claims that weaken or fail, and what they could mean. A claim that fails is a decision for the user, never a silent rewrite, and neither is a new criterion chosen after seeing the numbers.

## 3. Replace
- Copy the staged raw files to `experiments/NN_name/results/` (remove first those of cases the config no longer has), then `make summarize E=NN_name` and `.venv/bin/python src/run.py NN_name figures`.
- Run `make check E=NN_name` only where the models are available, and the `audit-experiment` skill if the code changed since the last results.
- An experiment that reads this one (a config key ending in `_experiment`) may be out of date: say which.

## 4. Update the texts
- `make numbers` lists the numbers of the document that no longer match; correct them there and in the paper, where the same number may appear in the body, an appendix and a caption. Follow the `writing` skill, with the changes of the document marked in red when a revision round is open.
- Rewrite the conclusions that the new numbers do not support, and nothing else.
- `.venv/bin/python .agents/skills/writing/scripts/check_text.py` until it finds no problem, and look at the changed pages.
- The repository describes only the current results: no text, comment or file mentions the previous ones. Remove the staged and preview folders this process created, once the replacement is verified, and update `todo.md`.
