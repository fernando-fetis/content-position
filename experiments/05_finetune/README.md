# 05_finetune

Partial RoPE followed by fine-tuning: in Qwen2.5-0.5B and Qwen2.5-1.5B, each KV head keeps the rotation of a quarter of its planes, chosen by a plane rule, the other planes lose it in query and key, and the whole model is fine-tuned under that edit on 50M tokens of FineWeb-Edu; an intact run, with every plane rotating, is fine-tuned on the same tokens. At fixed token budgets along fine-tuning, every run is evaluated by the next-token NLL on windows of WikiText-2 and of Python source at two lengths, and each rule is scored by its gap to the intact run and compared with the variance rule, paired by window.

Importance: medium.

## Method
*Models and runs.* For model $M$ with $L$ layers, $H_{KV}$ KV heads per layer and $F = d_h / 2$ planes per head, a run is `intact` or a rule $r$; the rule gives the mask $\kappa_r \in \{0, 1\}^{L \times H_{KV} \times F}$ of the planes that keep their rotation, $\max(1, \operatorname{round}(\phi F))$ planes per KV head with $\phi = 0.25$ (every query head of a KV head shares its mask). The masks are read from the selection of `04_planes` (key `kept.<rule>_0.25`), which keeps in every KV head the planes of largest score, the score of a plane $f$ being summed over the query heads of the KV head and averaged over the calibration queries (16 windows of 1024 tokens of the first half of the WikiText-2 test set, 16 queries per window):
- `variance`: $\operatorname{Var}_j(p^f_j) + \operatorname{Var}_{i,j}(\epsilon^f_{ij})$, the positional and interaction variance of the plane's term of the counterfactual logit matrix, $A^f_{ij} = d_h^{-1/2} \operatorname{Re}[q^f \overline{k^f(x_i)} e^{\mathrm{i}(T - j)\theta_f}]$ for the query at position $T$, over the context positions $i, j \in [T - 1]$, with $p^f_j = \mathbb{E}_i A^f_{ij} - \mu^f$, $s^f_i = \mathbb{E}_j A^f_{ij} - \mu^f$, $\mu^f = \mathbb{E}_{i,j} A^f_{ij}$, $\epsilon^f_{ij} = A^f_{ij} - \mu^f - p^f_j - s^f_i$ and $q^f$, $k^f$ the plane's unrotated query and key as complex numbers;
- `variance_4096`, `variance_16000`: the same score on calibration windows of 4096 or 16000 tokens;
- `norm` (MHA2MLA): the mean over the tokens of a window of $\lVert q^f \rVert$ times the mean of $\lVert k^f \rVert$;
- `mkl` (MHA2MLA-VLM): at each query, $\mathrm{KL}(\alpha \,\Vert\, \alpha^{(f)})$, with $\alpha$ the attention over the positions $0, \dots, T$ and $\alpha^{(f)}$ the attention with plane $f$ set to zero in query and keys;
- `high`: the $\max(1, \operatorname{round}(\phi F))$ planes of largest frequency $\theta_f$.

Qwen2.5-0.5B runs `intact`, `variance`, `norm`, `mkl`, `high`; Qwen2.5-1.5B runs `intact`, `variance`, `variance_4096`, `variance_16000`, `norm`.

*Edit.* Plane $f$ is the coordinate pair $(f, f + F)$ of the model's query and key layout, with the model's rotation $x \mapsto x \cos(t\theta_f) + \operatorname{rot}(x) \sin(t\theta_f)$ at position $t \in \{0, \dots, T - 1\}$, $\operatorname{rot}(x) = (-x_{F+1:2F}, x_{1:F})$. In every layer and KV head, the rotated query and key of a plane with $\kappa_r = 0$ receive the inverse rotation, $x \mapsto x \cos(t\theta_f) - \operatorname{rot}(x) \sin(t\theta_f)$, with the model's own float32 $\cos$ and $\sin$ tables, and the attention is the causal scaled dot-product attention of the edited queries and keys; the edit is differentiable. `intact` runs the unedited model.

*Data.* The documents of the file `sample/10BT/000_00000.parquet` of `HuggingFaceFW/fineweb-edu` (sample-10BT, pinned revision), in file order, each tokenized without special tokens and followed by the end-of-text token, concatenated and cut to the first $n = 5 \cdot 10^7$ tokens. These are reshaped into $\lfloor n / 2048 \rfloor$ sequences of 2048 tokens, and step $k$ uses sequences $32k, \dots, 32k + 31$, for $S = \lfloor \lfloor n / 2048 \rfloor / 32 \rfloor$ steps (the remaining sequences are not used). Every run of a model sees the same sequences in the same order.

*Training.* AdamW on every parameter, with weight decay 0.1 on the parameters with at least two dimensions and 0 on the others, $\beta = (0.9, 0.95)$, gradient norm clipped at 1. At step $k \in \{0, \dots, S - 1\}$ the learning rate is $\eta_k = \eta_{\max} (k + 1) / W$ for $k < W$ and
$$\eta_k = \eta_{\max} \left( \rho + (1 - \rho) \frac{1 + \cos(\pi (k - W) / (S - W))}{2} \right)$$
otherwise, with $\eta_{\max} = 5 \cdot 10^{-5}$, $\rho = 0.1$ and $W = \max(1, \operatorname{round}(0.02 S))$. The loss of a step is the mean next-token cross-entropy over the 32 sequences, accumulated over micro-batches of 8 sequences (4 for Qwen2.5-1.5B), with bfloat16 autocast, float32 weights and optimizer state, and gradient checkpointing.

*Evaluation steps.* The evaluations run after $k$ updates for $k \in \{\min(\operatorname{round}(\tau / 65536), S) : \tau \in \{0, 5 \cdot 10^6, 1.25 \cdot 10^7, 2.5 \cdot 10^7, 5 \cdot 10^7\}\}$, $65536 = 32 \cdot 2048$ the tokens per step; the step-$k$ evaluation has seen $65536\,k$ training tokens, and $k = 0$ is the edit before any update.

*Evaluation windows.* For each corpus $c$ and length $\ell \in \{1024, 4096\}$, 16 windows $w$ of exactly $\ell$ tokens (with the tokenizer's special tokens): `wiki`, the second half of the WikiText-2 test set (`src/data/wikitext_test.txt`), and `code`, the Python standard library source (`src/data/stdlib.txt`); 64 passages of $8\ell + 4000$ characters are drawn, each starting at a uniform line start of the corpus span (seed 1, passages may overlap), tokenized and cut to their first $\ell$ tokens, and the first 16 that reach $\ell$ tokens are the windows. The windows are the same for every run, step and model with the same tokenizer.

*Quantities.* For run $r$, step $k$ and window $w = (w_0, \dots, w_{\ell - 1})$,
$$\mathrm{NLL}_{r,k}(w) = -\frac{1}{\ell - 1} \sum_{t=0}^{\ell - 2} \log P_{r,k}(w_{t+1} \mid w_0, \dots, w_t)$$
in nats per token, with the model in evaluation mode, float32 and the run's edit in force. For each rule $r$, corpus and length:
- the gap $g_{r,k} = \frac{1}{16} \sum_w \left( \mathrm{NLL}_{r,k}(w) - \mathrm{NLL}_{\mathrm{intact},k}(w) \right)$;
- the paired difference with the variance rule, $\Delta_{r,k}(w) = \mathrm{NLL}_{r,k}(w) - \mathrm{NLL}_{\mathrm{variance},k}(w)$, its mean over the 16 windows and the 95% BCa bootstrap interval of that mean (10000 resamples of the windows, seed 0), for every rule other than `variance`;
- the agreement with the exact edit, $\max_{r, c, \ell, w} \lvert \mathrm{NLL}_{r,0}(w) - \mathrm{NLL}^{\mathrm{exact}}_r(w) \rvert$ over the edited runs, with $\mathrm{NLL}^{\mathrm{exact}}_r$ the NLL of the same windows that `04_planes` stores for rule $r$ at fraction 0.25, computed from the logits of the unrotated query and key in the removed planes.

## Files
- `run.py`: the stages `compute` (per model and run: the fine-tuning with its evaluations), `summarize`, `figures`, `check`.
- `train.py`: the training tokens, the learning-rate schedule, the evaluation steps and the fine-tuning loop.
- `figures.py`: the figure.
- `config.yaml`: every parameter; the `smoke:` block runs tiny-llama on the CPU, trained on the start of the WikiText-2 test set.
- The edits are `partial_rope_train` (the differentiable edit, used in training and evaluation) and `partial_rope` (the exact one, used by `check`) of `src/core/partial_rope.py`; the NLL is `src/core/evaluation.py`.

## Running
On a SLURM cluster, one job per model and run (`psym-05-<model>-<run>` in `.agents/skills/remote/scripts/launch.py`, with `--rule <run>`), after the job of `04_planes` of the same model, whose selection holds the masks; the jobs download the FineWeb-Edu file and cache its tokens per tokenizer. Use `make summarize E=05_finetune` for the summary and `make check E=05_finetune` on a compute node for the checks. `check` verifies, on one window of 256 tokens of the evaluation half of WikiText-2, that both edits with every plane kept give the intact logits using matched kernels (tolerance $10^{-5}$), that the maximum next-token KL between edits with every other plane removed is at most $10^{-6}$ nats and that they give the same NLL with the mask of every rule of the model (tolerance $10^{-5}$), and that the evaluation steps are clipped to $S$.

## Config
- `models`: `qwen2.5-0.5b`, `qwen2.5-1.5b`; `runs`: the runs of each model, as in Method; `rule`: one run per job, or `all`.
- `fraction`: 0.25; `selection_experiment`: `04_planes`.
- `data`: the FineWeb-Edu repository, file and revision; `tokens`: 50000000; `seq`: 2048; `batch`: 32; `micro`: 8, and 4 for Qwen2.5-1.5B.
- `optimizer`: `lr` 5e-5, `warmup` 0.02, `final` 0.1, `weight_decay` 0.1, `betas` (0.9, 0.95), `clip` 1.0; `train_dtype`: bfloat16.
- `eval_tokens`: 0, 5000000, 12500000, 25000000, 50000000.
- `text`: `wiki` (`wikitext_test`, span [0.5, 1.0]) and `code` (`stdlib`); `text_n`: 16; `text_tokens`: 1024, 4096.
- `check`: `tokens` 256, `tolerance` 1e-5, `agreement_tolerance` 1e-5, `nll_tolerance` 1e-4.
- `seed`: 0 (the windows use seed + 1); `n_boot`: 10000.
- `figures.keys`: `wiki_1024`, `wiki_4096`, `code_1024`.

## Raw results
- `results/<model>__<run>.json` + `.npz`: `steps`, the evaluation steps; `step_<k>.text.<corpus>_<length>`, $\mathrm{NLL}_{r,k}(w)$ of the 16 windows (nats per token); `loss`, the training loss of each of the $S$ steps (nats per token).
- `results/tokens__<tokenizer>.npy`: the cached training tokens.

## Summary (`results/summary.json`)
Per model, `models.<model>`:
- `tokens`: the training tokens seen at each evaluation step, $65536\,k$.
- `gap.<corpus>_<length>.<rule>`: $g_{r,k}$ at each evaluation step (nats per token).
- `versus_variance.<corpus>_<length>.<rule>`: at each evaluation step, `mean` and `ci` (lower and upper bound) of $\Delta_{r,k}$ (nats per token).
- `exact_agreement`: the agreement with the exact edit (nats per token); summarization fails on missing or nonfinite step-zero comparisons, incorrect window counts or a maximum error of at least `nll_tolerance`.

## Figures
- `finetune.pdf`: one row per model (Qwen2.5-0.5B, Qwen2.5-1.5B) and one column per entry of `figures.keys`, (a) WikiText-2 at 1024 tokens, (b) at 4096 and (c) code at 1024; in each panel, the gap $g_{r,k}$ of each rule (one colour per rule, markers at the evaluation steps) against the training tokens seen (millions, ticks at `eval_tokens`), on a logarithmic vertical axis shared by every panel.

## Notes
- The config key `rule` and the raw key `loss` keep their names: `rule` selects a run (a rule or `intact`), and `loss` is the training loss, not the evaluation NLL.
