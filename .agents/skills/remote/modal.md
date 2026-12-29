# Modal

Paid GPUs and CPUs on demand, for a short pilot when the user asks for it or when the cluster cannot start in time. Give a cost estimate and get approval before anything beyond a small pilot; full campaigns run on SLURM.

## Setup
- The client lives in the project's `.venv`: `.venv/bin/pip install -r .agents/skills/remote/requirements.txt`.
- Credentials are in `~/.modal.toml`, one profile per account. `.venv/bin/modal profile list` shows them, `MODAL_PROFILE=<name>` chooses one for a command, and `.venv/bin/modal token new --profile <name>` creates one, only if needed. Never print, copy or commit tokens or the names of personal profiles.

## Checks (`scripts/modal_smoke.py`)
Each is `.venv/bin/modal run .agents/skills/remote/scripts/modal_smoke.py::<name>`. None modifies existing results or figures.
- `smoke`: `scripts/smoke.py` on a CPU, with tiny-llama and the synthetic heads, in dependency order. It needs no secrets. The log has one pass per experiment and a final success message.
- `data`: the prompt formats against the tokenizers of every model (`src/core/check_tasks.py`), on a CPU.
- `gpu`: `scripts/pilot.py`, a reduced pipeline on Qwen and Llama weights with a real optimizer step, on one L40S (paid).
- `capacity`: `scripts/capacity.py`, the peak memory of long inference on the 7B and 8B models and of the larger microbatch on the 0.5B, on one L40S (paid).

`data`, `gpu` and `capacity` send only `HF_TOKEN`, as a Modal secret: get authorization to share it before running them.

## Pilots (`scripts/modal_app.py`)
- First the weights, into the shared cache volume: `.venv/bin/modal run .agents/skills/remote/scripts/modal_app.py::download --models a,b`.
- Then one compute stage: `.venv/bin/modal run .agents/skills/remote/scripts/modal_app.py::main --experiment NN_name --gpu A10G --args "..."`. Raw files that the stage reads go in `--inputs` (comma-separated globs). It sends the variables of `.env` as a secret.
- The outputs go to `.temp/pilot/NN_name/results/`; another `--out` keeps earlier runs.
