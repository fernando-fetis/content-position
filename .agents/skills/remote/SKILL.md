---
name: remote
description: 'Running the experiments off the local machine: any GPU machine, a SLURM cluster (the CENIA cluster: access, partitions, QoS, storage, job rules) or Modal for small pilots; launching the job table, monitoring it, reporting its status and bringing the results back to summarize them locally. Use when launching, checking, debugging or collecting experiments, when asked for their status, or for anything about the cluster or Modal.'
---

# Remote compute

Develop and commit changes locally. Deploy a clean checkout of the intended commit. Keep credentials, machine-specific settings, logs and raw outputs outside git. Do not edit code on compute nodes.

Reference files, read the one that applies:
- `cenia/cluster.md`: the policies and practice of the CENIA cluster, with its profile, `cenia/slurm.ini`.
- `modal.md`: setup, checks and pilots on Modal.

Scripts (`scripts/`):
- `launch.py`: the job table (`JOBS`: every job, its time limit and its dependencies) and its submission through `slurm.sbatch`. A new experiment adds its jobs there.
- `status.py`: the state of every job from the laptop. `fetch.sh`: the raw results back to the laptop.
- `prefetch.py`: downloads the weights where the jobs run. `smoke.py`: the smoke stages in dependency order. Both are run by the setup job.
- `modal_smoke.py`, `modal_app.py`, `pilot.py`, `capacity.py`: Modal.

## SLURM
- `launch.py` runs on the login node, from the checkout root, with the profile of the cluster (`--profile PATH`). For a new cluster, copy `slurm.example.ini` to `<cluster>/slurm.ini` and write what is specific to it next to it.
- Inspect the queue, job working directories and existing launcher before updating a checkout. Preserve earlier campaigns, including untracked files. Never move a checkout used by queued or running jobs. Never cancel or move jobs without permission.
- Preview with `python3 .agents/skills/remote/scripts/launch.py --profile PATH --dry-run` (it also works on the laptop). The hours are limits. Estimate elapsed time from comparable jobs in `sacct`, available GPUs, dependencies and queue limits. Coordinate long campaigns with other users.
- For a full run, create `logs/` and use `setsid nohup python3 .agents/skills/remote/scripts/launch.py --profile PATH --watch > logs/launch.log 2>&1 < /dev/null &`. Use `--only pilot` for a subset. Inspect the launch log and verify the queue after submission.
- The CPU setup job prepares the environment, prefetches weights and runs compute, summarize and check for each experiment under `--smoke` in `.temp/smoke/`. It generates no figures. Production jobs require setup success and follow the dependencies in `JOBS`. The toy heads train on CPU.
- Check `logs/<job>_<id>.out` and `logs/done/`. The watcher retries timeouts with a 24-hour limit. Only completed raw files survive a retry. Investigate failures and memory errors before resubmitting. A fresh checkout avoids stale completion markers and raw files.

## CENIA
- `cenia/cluster.md` holds the cluster's policies and practice (choosing between the cluster and Modal, partitions, free GPUs, QoS, job rules, storage, tools, workflow): read it before launching, debugging or cleaning anything there.
- Use the SSH alias `cenia` for Kraken. Only run light commands, git and SLURM submission there. The tracked profile `.agents/skills/remote/cenia/slurm.ini` targets Llaima with one A40 per GPU job.
- Provide a private `.env` with `HF_TOKEN`, `WORK_DIR=$HOME/scratch/content-position-rope` and `MODEL_CACHE=/workspace1/<group>/$USER/content-position-rope/hf`. Keep weights on the node workspace. Never print secrets.
- Check [cluster policies](https://cluster.cenia.cl/), `sacctmgr show qos regular`, `scontrol show node llaima` and `df -h /workspaces/llaima-workspace1` before a campaign. Other partitions may share the GPUs.

## Status and collection
- `.venv/bin/python .agents/skills/remote/scripts/status.py --host cenia` reports the queue, completion markers and approximate remaining time. Check `sacct` and the launch log for failures and blocked dependencies.
- `.agents/skills/remote/scripts/fetch.sh NN_name [host]` retrieves raw files into a new staging directory under `.temp/`. Preserve the source and previous local files. What follows (preview, comparison, replacement, texts) is the `update-results` skill.
