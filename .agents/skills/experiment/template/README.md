# NN_name

<One paragraph: what the experiment measures, on which models and data. No results.>

Importance: <high | medium | low>.

## Method
<The data, every quantity with the exact formula the code computes (symbols defined), the sets, thresholds and aggregation.>

## Files
- `run.py`: the stages `compute`, `summarize`, `figures`, `check`.
- `figures.py`: the figures.
- `config.yaml`: every parameter; the `smoke:` block runs tiny-llama on the CPU.

## Running
<The cluster jobs (names in .agents/skills/remote/scripts/launch.py) and the stages: `make summarize E=NN_name`, `make check E=NN_name`, `.venv/bin/python src/run.py NN_name figures`.>

## Config
<The keys that set the design, with their values.>

## Raw results
<One line per result file: what it holds, with units.>

## Summary (`results/summary.json`)
<What each key holds, with units, without values.>

## Figures
- `<name>.pdf`: <what it draws>.
