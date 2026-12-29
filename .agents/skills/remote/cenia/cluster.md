# The CENIA cluster

Policies and practice of the CENIA SLURM cluster, for any project that runs there. Official documentation: https://cluster.cenia.cl/ (hardware, usage policy, SLURM policies, storage, guide, FAQ); reread it when something here looks outdated. Account names, hosts and group paths are private and stay out of the repository: they live in each user's SSH config and `.env`.

## Choosing where to run
- The cluster (free) is the default for anything long or heavy (roughly 2 h or more), multi-hour training or big data.
- Modal (paid) only for quick or urgent jobs when the cluster cannot run them in a similar total time; check first for idle cluster GPUs (below) that would do the same job in a similar time.
- When unsure, state the estimated runtime and the choice in one line before launching.

## Access
- The login node (kraken) is reached through an SSH alias (`cenia` in this project), with key authentication; `ProxyJump` aliases for the nodes (llaima, hydra, ...) serve `scp`/`rsync` straight to a node's workspace, never to run work outside a job.
- The login node is only for editing, `git`, `sbatch` and light commands. Nothing heavy there, not even a recursive `du`, `find` or `rm -rf` of a big tree: inventories and mass deletions run inside a small CPU job (`--cpus-per-task=1 --mem=4G`).

## Partitions and nodes
| Partition | Nodes (GPUs) | Use |
|---|---|---|
| `ialab-high` | llaima (8 A40 48 GB), antuco (2 AMD MI210 64 GB, ROCm) | first choice |
| `ialab-low` | hydra (8 Titan RTX 24 GB), ventress (8 RTX 2080 Super 8 GB), scylla (4 1080 Ti + 3 2080 Ti, 11 GB), yodaxico (8 1080 Ti 11 GB), ahsoka | when `ialab-high` has no free GPU and the job fits |
| `ialab-high-unlimit`, `ialab-low-unlimit` | the same nodes | only with QoS `debug` or `long`; no per-GPU CPU or RAM caps; they share the GPUs of the base partitions |

- Use `ialab-high` whenever it has room; when it is full, send to `ialab-low` every job that fits its GPUs instead of waiting. Hydra's Titan RTX is the usual choice (24 GB, Turing: float32 and float16 only, no bfloat16, no FlashAttention 2). The other low nodes have 8 to 11 GB GPUs of old architectures (check that the installed torch wheel still supports them).
- `ialab-low` caps: at most 4 CPUs and 20 GB of RAM per GPU requested (e.g. `--gres=gpu:titan_rtx:1 --cpus-per-task=4 --mem=20G`). Limited partitions allow at most 128 GB of RAM per job; the default is 4 GB per CPU.
- Antuco needs ROCm: torch from the ROCm wheel index, `unset CUDA_VISIBLE_DEVICES` in the job (ROCm reads SLURM's empty value as "no GPU"), and some kernels fail, so fall back to CPU jobs for them.

## Checking free GPUs (per node, never from one queue)
- `sfree`, or per node `scontrol show node <node> | grep -E 'Gres|AllocTRES'` (free GPUs are Gres minus `gres/gpu` in AllocTRES). `squeue -w <node>` lists who holds a node, across all partitions.
- Never infer free GPUs from `squeue -p <partition>`: the `-unlimit` partitions and other users' jobs share the same nodes.
- A pending job with reason `Priority` or `Resources` is just waiting (`sprio -j <id>`, `sshare -u $USER`). `ReqNodeNotAvail` with `--nodelist` means the pinned node is busy. A ban or limit shows as `AssocMaxJobsLimit`, `QOSMax...` or a held job.

## QoS
| QoS | Partitions | Time | GPUs per job | Running / submitted jobs per user | Priority | Preemptible |
|---|---|---|---|---|---|---|
| `regular` | `ialab-high`, `ialab-low` | 24 h | 4 | 4 / 32 | medium | no |
| `debug` | `*-unlimit` | 1 h | 4 | 1 / 4 | high | no |
| `long` | `*-unlimit` | 120 h | no limit | 1 / 4 | medium | yes, by `debug` jobs only, after 2 h of protection |

- `regular` is the default; its limits count across all partitions (idle GPUs elsewhere do not help while 4 jobs run). `debug` is for short tests. `long` is for runs that would otherwise need several 24 h links, or more than 4 GPUs or more CPU or RAM per GPU than the limited partitions allow.
- Preemption of a `long` job is a requeue: the job restarts from scratch with the same script, so it must resume from its own checkpoint (saved often). It is safe during its first 2 h.

## Job rules
- Every job: `--account=default-account`, a `--qos` and a partition that match, and a descriptive `--comment`.
- Time limits close to the expected runtime (about twice a pilot's): the scheduler only backfills jobs that end before the GPUs reserved for other users' jobs, so a 24 h job can wait indefinitely while shorter ones start.
- Dependency chains: `--dependency=afterok:<id>` (or `afterany` for resubmitted copies of a resumable job) with `--kill-on-invalid-dep=yes`. A job resubmitted past its time limit skips itself when already finished.
- While the 32-submit limit is reached nothing new enters the queue, resubmissions included; ask before cancelling a pending job to make room.
- `sbatch --wrap` runs `sh`: wrap in `bash -c '...'` to `source` an environment file. CPU-only jobs: `--gres=none` and `--mem` within one GPU's share of the node, or they may never start.
- Priority is QoS (about 90 % of the weight) plus fair-share (half-life 7 days: heavy recent use lowers it), job size (favors smaller requests) and age, recomputed every 5 min. `scontrol update jobid=<id> nice=<n>` orders one's own jobs (keep n in the tens to hundreds); changing the nice or lowering the time limit of one's own jobs is fine.
- Long campaigns (many jobs, or jobs over a day) are announced in the cluster's users group before launching. Needs beyond the QoS and partition limits go through the additional-resources request on the documentation site.
- Penalties escalate: warning and cancellation, then a one-week block, then longer blocks or losing the account. Never cancel, stop, hold or move a job (one's own or anyone's) without the account owner's approval.

## Storage
| Space | Path | Size | Notes |
|---|---|---|---|
| home | `~` (same on every node) | 50 GB | code, configs, small results; backed up |
| scratch | `~/scratch` | 500 GB | environments, caches, large results; backed up |
| archive | `~/archive` | 200 GB | finished results kept long term; backed up |
| workspace | `/workspace1/<group>/$USER` on each node; from the login node `/workspaces/<node>-workspace1/<group>/$USER` | 200 GB per node | local disk of each node, fast, not backed up, shared with every user of that node |

- Training data and model weights are read from the workspace of the node the job runs on (cluster rule), never from home or scratch. Each node's workspace is separate: a job sent to a new node downloads or copies its inputs there first (point the model cache at `/workspace1/<group>/$USER/...`, which resolves to the local workspace on whichever node runs the job).
- Quotas: `cluster-quota` on the login node (in non-interactive shells, `sudo -n -u quota-checker /usr/local/sbin/custom_commands/cluster-quota.py`). `df` on the NFS mounts shows the whole disk, not the quota. Check free space before downloading into a workspace (`df -h /workspaces/<node>-workspace1`): a full disk breaks every job on that node.
- Measure usage with a CPU job running `du -h --max-depth=2`, and delete caches, duplicate downloads and abandoned data periodically.

## Tools
`sfree` (free resources per node), `sq` (own queue), `sshow <id>`, `stail <id>` and `serror <id>` (job output and errors), `seff <id>` (efficiency of a finished job), `sprio`, `sshare`, `sacct -S <date> -u $USER -X` (`sacct` shows only today's jobs without `-S`). Log files start with a cluster banner (lines starting with "Puedes", "(y sug", "en tu", "Dudas", "----"); strip it when reading.

## Workflow
- Code goes by git: clone once, pull before submitting. A queued job reads the code when it starts, not when it is submitted (only the sbatch script is copied at submission), so never pull changes that would break queued jobs.
- Secrets go by `scp` of `.env`, never committed. Logs go to a `logs/` folder that exists before submitting.
- Verify transfers by comparing sizes or file counts on both sides, never by exit code alone.
- Environments: venv, not conda (`python3 -m venv --without-pip` plus get-pip.py where python3-venv is missing); pip cache in scratch or the workspace.
- A helper that must outlive the SSH session (a submit watcher) runs as `setsid nohup <cmd> > logs/<name>.log 2>&1 < /dev/null &`. Kill helpers by a precise match (`pgrep -f "^python3 .*launch.py"`): `pkill -f <pattern>` also matches and kills its own SSH session.
