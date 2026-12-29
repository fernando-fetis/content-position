# 03_causal

Edits of the attention logits of groups of heads in seven pretrained base models (Qwen2.5 0.5B, 1.5B, 3B and 7B; Llama 3.2 1B and 3B; Llama 3.1 8B): in every head of a group and at every query, the logit of each context key is replaced by the diagonal of the counterfactual matrix of the head at that query with some of its components removed. The groups are chosen by the positional ratio, the interaction fraction and the variances of the components measured on calibration prompts of PG-19; each edited model is evaluated on the answered prompts of the evaluated task cases and on text, against the intact model and against control groups matched on the variance that the edit removes.

Importance: high.

## Method

**Counterfactual matrix and components.** For a head with scale $c$ (the attention scaling of the model, $1/\sqrt{d_h}$), planes $f \in [F]$ with frequencies $\theta_f$ and a query at position $r$ of a prompt $X_0, \dots, X_T$, write the unrotated query and keys of plane $f$ as complex numbers $q^f, k_t^f \in \mathbb{C}$ (coordinates $f$ and $f + F$ of the head), $w_t^f := q^f \overline{k_t^f}$ and $\zeta_t^f := e^{i (r - t) \theta_f}$. On the context $t \in [r - 1] = \{1, \dots, r - 1\}$ the counterfactual matrix is $A_{ij} = c \sum_f \mathrm{Re}(w_i^f \zeta_j^f)$, $i, j \in [r - 1]$, and its components are
$$\mu = \frac{1}{(r-1)^2} \sum_{i,j} A_{ij}, \quad p_j = \frac{1}{r-1} \sum_i A_{ij} - \mu, \quad s_i = \frac{1}{r-1} \sum_j A_{ij} - \mu, \quad \epsilon_{ij} = A_{ij} - \mu - p_j - s_i.$$
The edits compute them in closed form from the means $\tilde w^f := \frac{1}{r-1} \sum_{t=1}^{r-1} w_t^f$ and $\tilde \zeta^f := \frac{1}{r-1} \sum_{t=1}^{r-1} \zeta_t^f$: $\mu = c \sum_f \mathrm{Re}(\tilde w^f \tilde \zeta^f)$, $s_t = c \sum_f \mathrm{Re}(w_t^f \tilde \zeta^f) - \mu$, $p_t = c \sum_f \mathrm{Re}(\tilde w^f \zeta_t^f) - \mu$ and $\epsilon_{tt} = \lambda_t - \mu - s_t - p_t$, where $\lambda_t = A_{tt}$ is the logit of key $t$ computed from the rotated query and key, all in float64.

**Calibration statistics.** The groups use, per query head $h$, statistics of the calibration set $D_\mathrm{cal}$: 16 prompts of `text`(4096) (fragments of 4096 tokens from the validation books of PG-19), each measured at its last token, $r = T$. With $V_p(h)$, $V_s(h)$, $V_\epsilon(h)$ the means over the 16 prompts of $\mathrm{Var}_j(p_j)$, $\mathrm{Var}_i(s_i)$ and $\mathrm{Var}_{i,j}(\epsilon_{ij})$, and $a_0(h)$ the mean over them of the attention of the last token on position 0:
$$P_h = \frac{V_p + V_\epsilon}{V_s + V_p + 2 V_\epsilon}, \qquad b_{h,3} = \frac{V_\epsilon}{V_s + V_p + V_\epsilon}.$$
The non-sink heads are $\mathcal{H} = \{h : a_0(h) \le 0.8\}$. The run refuses a calibration measured at any position other than the last token.

**Groups.** For each fraction $\psi \in \{0.1, 0.25\}$, $M_\psi = \max(1, \mathrm{round}(\psi \lvert \mathcal{H} \rvert))$ (Python's `round`, half to even), and the groups are:
- $G_\mathrm{pos}^\psi$ (`positional_<100ψ>`): the $M_\psi$ heads of $\mathcal{H}$ with the largest $P_h$;
- $G_\mathrm{sym}^\psi$ (`symbolic_<100ψ>`): the $M_\psi$ heads of $\mathcal{H}$ with the smallest $P_h$;
- $G_\mathrm{int}^\psi$ (`interacting_<100ψ>`): the $M_\psi$ heads of $\mathcal{H} \setminus (G_\mathrm{pos}^\psi \cup G_\mathrm{sym}^\psi)$ with the largest $b_{h,3}$;
- $G_\mathrm{rand}^\psi$ (`random_<100ψ>`): $M_\psi$ heads of $\mathcal{H}$ drawn uniformly without replacement (generator seeded with `[seed, 100ψ]`);
- $G_\mathrm{all}$ (`all`): $\mathcal{H}$.

Ties in a ranking go to the smaller flat index $\ell H + h$ (layer $\ell$, head $h$, $H$ heads per layer).

**Edits.** An edit is the set $\mathcal{K} \subseteq \{p, s, \epsilon\}$ of the components it keeps: $\mathcal{K} = \{s\}$ (`no_position`), $\mathcal{K} = \{p\}$ (`no_symbolic`) and $\mathcal{K} = \{p, s\}$ (`no_interaction`). In every head of the group, in every layer at once, and at every query $r \ge 2$, the logit of each context key $t \in [r - 1]$ becomes
$$\tilde\lambda_t = \mu + \mathbf{1}_{p \in \mathcal{K}}\, p_t + \mathbf{1}_{s \in \mathcal{K}}\, s_t + \mathbf{1}_{\epsilon \in \mathcal{K}}\, \epsilon_{tt},$$
while the logits of position 0 and of the query itself, position $r$, are kept; the queries $r \in \{0, 1\}$ have no context and are unchanged. The components are computed from the queries and keys of the edited forward pass, so the edits of earlier layers reach the later ones. The edited heads attend in float64, in chunks of 64 queries; every other head and the rest of the model run in float32.

**Controls.** For an edit $\mathcal{K}$, the removed variance of head $h$ is
$$r_\mathcal{K}(h) = V_\epsilon(h) + \mathbf{1}_{p \notin \mathcal{K}}\, V_p(h) + \mathbf{1}_{s \notin \mathcal{K}}\, V_s(h).$$
For each edit and each group $G \in \{G_\mathrm{pos}^\psi, G_\mathrm{sym}^\psi, G_\mathrm{int}^\psi\}$, the control $C_\mathcal{K}(G)$ (`control_<group>_<100ψ>`) takes the heads of $G$ in decreasing order of $r_\mathcal{K}$ (ties by flat index) and assigns to each the head of $\mathcal{H} \setminus G$, not yet assigned, that minimizes $\lvert \log r_\mathcal{K}(h') - \log r_\mathcal{K}(h) \rvert$ (ties to the smaller flat index), with $r_\mathcal{K}$ clipped below at $10^{-30}$ before the logarithm. $C_\mathcal{K}(G)$ has $\lvert G \rvert$ heads, all outside $G$.

**Evaluation data.**
- Tasks: `index`, `category`, `last_category` and `successor` at $N \in \{12, 1024, 4096\}$, and `fixed_point` at $N = 12$; a case is a task at one $N$, with the first 64 ($N = 12$) or 50 ($N \in \{1024, 4096\}$) prompts of its seeded sequence (seed 0). For a prompt $X$ with answer token $y$, $\ell(X) = \log \mathbb{P}(y \mid X)$, the log-probability of the answer as the next token, in nats; the prompt is answered when $y$ is the most likely next token, and the accuracy of a case is the fraction of its prompts answered by the intact model. The chance level $c$ of a case is the probability of answering a prompt by naming, uniformly, a word compatible with its question: $\frac{1}{7}\sum_c 1/|\mathcal{W}_c|$ for `category` and `last_category` (a word of the named category, the category uniform), $1/|\mathcal{W}| = 1/60$ for `index` and `successor`, and $1/N$ for `fixed_point`. A case is evaluated when its accuracy is at least `chance_factor` $\cdot\, c$ (3c), and the edits are evaluated on its answered prompts only (`answered_only`); only evaluated cases are evaluated under the edits, each separately.
- Text: 16 prompts of `text`(1024), fragments of 1024 tokens $X_0, \dots, X_T$ ($T = 1023$) from distinct test books of PG-19, each starting at a uniform paragraph with enough tokens in both Qwen2.5-0.5B and Llama-3.2-1B, as in the validation sample. Both tokenizers must be available for production runs. The score is $\ell(X) = \frac{1}{T} \sum_{t=1}^{T} \log \mathbb{P}(X_t \mid X_0, \dots, X_{t-1})$, in nats per token.

**Effect.** For a model, an edit $\mathcal{K}$, a group $G$ (or control) and an evaluated case or the text, with $D$ its evaluated prompts,
$$\Delta\ell(\mathcal{K}, G) = \frac{1}{\lvert D \rvert} \sum_{X \in D} \big(\ell(X) - \ell_{\mathcal{K}, G}(X)\big),$$
with $\ell$ under the intact model and $\ell_{\mathcal{K}, G}$ under the edited one, paired by prompt; positive values are damage. The figures aggregate it over the models that evaluate a case: their mean and range.

**Checks.** The groups and controls (sizes $M_\psi$, heads in $\mathcal{H}$, no repeated head, $G_\mathrm{int}^\psi$ disjoint from $G_\mathrm{pos}^\psi \cup G_\mathrm{sym}^\psi$, each control disjoint from its group and of its size); on one prompt of `text`(128), the edited logits of the last query of every head, for each edit, against those built from the explicit matrix $A$ (tolerance $10^{-9}$); and the model with every head keeping $\{p, s, \epsilon\}$ against unedited attention computed in float64 (maximum logit error $10^{-6}$). The maximum next-token KL against native SDPA must also stay below $10^{-6}$ nats. The mean phase uses the normalized sinc ratio to avoid cancellation at low frequencies.

## Files
- `run.py`: the stages `compute` (per model, the intact model on every case and on text, then every edit on every group and control, on the evaluated prompts of the evaluated cases and on text), `summarize`, `figures` and `check`; the calibration table, the groups, the removed variance and the controls.
- `parts.py`: the edit of the logits in closed form (`PartLogits`, `part_edit`) and its two identity checks.
- `figures.py`: the figures.
- `config.yaml`: every parameter; the `smoke:` block runs tiny-llama on the CPU.

## Running
On a SLURM cluster, one job per model, `03-<model>` in `.agents/skills/remote/scripts/launch.py`, which waits for the job that writes the calibration of that model. Locally: `make summarize E=03_causal`, `.venv/bin/python src/run.py 03_causal figures`, `make check E=03_causal`; `summarize` also reads the calibration raw results, to name the groups.

## Config
- `models`: the seven models above.
- `calibration_experiment: 01_measure`, `calibration: calibration_text`: the raw result with the calibration statistics.
- `edits: {no_position: s, no_symbolic: p, no_interaction: ps}`: the components kept besides $\mu$.
- `fractions: [0.1, 0.25]`: $\psi$.
- `tasks`: `index`, `category`, `last_category`, `successor` at `[12, 1024, 4096]`, `fixed_point` at `[12]`. `n: {12: 64, 1024: 50, 4096: 50}`: prompts per case by $N$.
- `chance_factor: 3`: a case is evaluated under the edits when the intact accuracy is at least this times its chance level; `answered_only: true`: only its answered prompts are; `n_boot: 10000`: bootstrap resamples of the intervals.
- `text_n: 16`, `text_tokens: 1024`: the text prompts.
- `chunk: 64`: queries per chunk of the edited heads. `check_tokens: 128`: length of the text prompt of `check`.
- `seed: 0`, `dtype: float32`.

## Raw results
- `<model>__intact.json` + `.npz`: per case, `logprob` ($\ell(X)$ per prompt, nats) and `correct` (1 if answered, else 0); `text`, the mean next-token negative log-likelihood of each text prompt, $-\ell(X)$, in nats per token.
- `<model>__<edit>__<group>.json` + `.npz`, for every group and control: the same under the edit, for the evaluated prompts of the evaluated cases and the text.

## Summary (`results/summary.json`)
- `models.<model>.accuracy.<case>`: accuracy of the intact model on every case of its intact result.
- `models.<model>.evaluated`: the evaluated cases, in config order; `models.<model>.prompts.<case>`: the number of their evaluated prompts; `models.<model>.intervals.<edit>.<group>.<case>`: the 95% BCa interval over the prompts of each $\Delta\ell$.
- `models.<model>.edits.<edit>.<group>.<case|text>`: $\Delta\ell(\mathcal{K}, G)$, in nats (nats per token on `text`), for every group and control.
- `comparisons.psi_min`, `comparisons.longest_n`: the smallest $\psi$ and the largest $N$ of the config.
- `comparisons.edits.<edit>`: a combination is a (model, $\psi$, evaluation) triple, the evaluation an evaluated case or the text, counted when the edit has been evaluated on $G_\mathrm{pos}^\psi$, $G_\mathrm{sym}^\psi$, $G_\mathrm{int}^\psi$ and their controls. `combinations`: their number; `pos_over_sym`, `sym_over_pos`: how many have $\Delta\ell(\mathcal{K}, G_\mathrm{pos}^\psi) > \Delta\ell(\mathcal{K}, G_\mathrm{sym}^\psi)$, and the reverse; `over_control.<positional|symbolic|interacting>`: how many have $\Delta\ell(\mathcal{K}, G) > \Delta\ell(\mathcal{K}, C_\mathcal{K}(G))$; `text_range.<positional|symbolic|interacting|random>`: [min, max] over the models of $\Delta\ell$ on the text at $\psi$ = `psi_min`, in nats per token; `all_longest`: [min, max] of $\Delta\ell(\mathcal{K}, G_\mathrm{all})$ over the models and their evaluated cases with $N$ = `longest_n`, in nats (null when there is none). Comparisons are strict.

## Figures
- `causal_suite.pdf`: one column per case that at least one model evaluates, then the text (`text`(1024)); one row per $\psi$ (two blocks of rows when there are more than five columns). In each panel, three slots on the horizontal axis, labelled by the components each edit removes ($p, \epsilon$; $s, \epsilon$; $\epsilon$); in each slot, per group $G_\mathrm{pos}^\psi$, $G_\mathrm{sym}^\psi$, $G_\mathrm{int}^\psi$, $G_\mathrm{rand}^\psi$ (colours), the range of $\Delta\ell$ over the models that evaluate the case (bar) and its mean over them (filled dot), beside the group the edit targets ($G_\mathrm{pos}^\psi$ for $p, \epsilon$, $G_\mathrm{sym}^\psi$ for $s, \epsilon$, $G_\mathrm{int}^\psi$ for $\epsilon$), the range and mean of its control (thin bar, hollow dot), and the mean for $G_\mathrm{all}$ (dashed line across the slot). Vertical axis $\Delta\ell$ in symmetric log scale (linear within $\pm 0.1$), shared by the case panels, separate for the text.
- `paper_causal.pdf`: 0.59 of the width of a two-column page, for the smallest $\psi$, only the edits that remove the positional and the symbolic component and only the groups $G_\mathrm{pos}$ and $G_\mathrm{sym}$, each with the mean of its control beside it (hollow dot): the two tasks evaluated for the most models (each at the length evaluated for the most models, the longest on a tie) and the text.

## Notes
- Names: in the code and keys, $\epsilon$ is `e` (and `var_e`), $s$ is `s`, $p$ is `p`; the groups are `positional`, `symbolic`, `interacting`, `random`, `all` and `control_<group>`, with the percentage $100\psi$ as suffix.
- The summary stores the mean over prompts only; the per-prompt values are in the raw results.
