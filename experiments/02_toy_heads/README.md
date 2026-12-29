# 02_toy_heads

A single RoPE attention head, with a fixed query and one key per symbol, trained from scratch on its attention over contexts of $N = 30$ symbols for three synthetic tasks (shift, search with one searched symbol, fixed point), with two sets of rotation frequencies (a geometric and an arithmetic progression) and five seeds each. For every trained head it measures, on test contexts, whether the answer gets the largest context logit, the behavior $b_h$ (the shares of positional, symbolic and interaction variance of its counterfactual logit matrix) and the same criterion with the logits reduced to $\mu + K_t$ or to $\lambda_t - K_t$, $K$ the component of the task; it also tracks $b_h$ during training. Trained and measured on the CPU.

Importance: medium.

## Method
*Contexts.* Positions $t \in [N]$, $N = T - 1 = 30$, with the query at position $T$; symbols $x \in \{0, \dots, V - 1\}$, $V = 30$. A context is $X = (X_1, \dots, X_N)$ with answer $y \in [N]$:
- `shift`: $X_t$ independent and uniform on $\{0, \dots, V - 1\}$; $y = T - u_0 = 26$, $u_0 = 5$.
- `search`: $y$ uniform on $[N]$, $X_y = 0$ (the searched set is $\mathcal{B} = \{0\}$) and $X_t$ independent and uniform on $\{1, \dots, V - 1\}$ for $t \ne y$.
- `fixed_point`: $V = N$ and $X_t = \pi(t) - 1$, with $\pi$ uniform over the permutations of $[N]$ with exactly one fixed point, the answer $y$; drawn as $y$ uniform on $[N]$ and a uniform derangement of the other positions (uniform permutations rejected until none of them is fixed).

Test contexts: 2000 per task, from a generator seeded with $10000 + \iota$, $\iota$ the index of the task in (`search`, `shift`, `fixed_point`), the same for every head of the task. Tracking contexts: 256 per task, seed $20000 + \iota$. Training contexts: a fresh batch of 256 per step, from a generator seeded with the head's seed.

*Head.* $F = d_h / 2 = 16$ planes; the parameters are a query $q \in \mathbb{R}^{d_h}$ and a key $k(x) \in \mathbb{R}^{d_h}$ per symbol, with initial entries independent $\mathcal{N}(0, 0.3^2)$ (torch seed: the head's seed). With plane $f$ as the complex numbers $q^f = q_{2f-1} + \mathrm{i}\, q_{2f}$ and $k^f(x) = k(x)_{2f-1} + \mathrm{i}\, k(x)_{2f}$, the logit of symbol $x$ at position $j \in [N]$ is
$$L(x, j) = \frac{1}{\sqrt{d_h}} \sum_{f=1}^{F} \operatorname{Re}\left[ q^f \overline{k^f(x)} e^{\mathrm{i} (T - j) \theta_f} \right],$$
with the frequencies `geometric`, $\theta_f = \beta^{-(f-1)/F}$, $\beta = 10^4$, or `arithmetic`, $\theta_f = 2\pi (f - 1) / N$, $f \in [F]$. There is no value or output projection.

*Components.* For a context $X$, the counterfactual matrix is $A_{ij} = L(X_i, j)$, $i, j \in [N]$, and the context logits are $\lambda_t = A_{tt}$. Its components are $\mu = \mathbb{E}_{i,j} A_{ij}$, $p_j = \mathbb{E}_i A_{ij} - \mu$, $s_i = \mathbb{E}_j A_{ij} - \mu$ and $\epsilon_{ij} = A_{ij} - \mu - p_j - s_i$, with $i, j$ uniform on $[N]$.

*Training.* The loss is the cross-entropy of $\operatorname{softmax}(\lambda_1, \dots, \lambda_N)$ against $y$, averaged over the batch. Adam with learning rate $\eta_k = \frac{\eta_0}{2} (1 + \cos(\pi k / K))$ at step $k$, $\eta_0 = 0.01$, $K = 3000$ steps; all computations in float64.

*Quantities.* On a set $E$ of contexts:
- solved: $\mathbb{1}[\lambda_y > \lambda_t \text{ for every } t \in [N] \setminus \{y\}]$ per context, and the fraction of $E$ solved;
- the behavior
$$b_h(E) = \frac{\left( \mathbb{E}_X[\operatorname{Var}_j(p_j)],\ \mathbb{E}_X[\operatorname{Var}_i(s_i)],\ \mathbb{E}_X[\operatorname{Var}_{i,j}(\epsilon_{ij})] \right)}{\mathbb{E}_X[\operatorname{Var}_j(p_j)] + \mathbb{E}_X[\operatorname{Var}_i(s_i)] + \mathbb{E}_X[\operatorname{Var}_{i,j}(\epsilon_{ij})]} \in \Delta^3,$$
with $X$ uniform on $E$ and the variances over $i, j$ uniform on $[N]$ (the means over contexts are taken before the ratio);
- the edits: with $K$ the component of the task's vertex, $p$ for `shift`, $s$ for `search` and $\epsilon$ for `fixed_point`, and $K_t$ its diagonal value ($p_t$, $s_t$ or $\epsilon_{tt}$), the solved criterion with the logits $\lambda_t$ replaced by $\mu + K_t$ (`only_vertex`) or by $\lambda_t - K_t$ (`without_vertex`).

The fractions solved, $b_h$ and the edits are measured once on the test contexts after training; $b_h$ is also measured on the tracking contexts after $k$ updates, $k \in$ `train.track`. Every quantity is reported per seed, without intervals.

## Files
- `run.py`: the stages `compute` (one head per task, frequencies and seed), `summarize`, `figures`, `check`.
- `heads.py`: the tasks, the head, the components and $b_h$, the edits, the training and the harmonic head of `check`.
- `figures.py`: the figure.
- `config.yaml`: every parameter; the `smoke:` block trains short runs on the CPU.

## Running
SLURM runs `02-toy-heads` on CPU. Use `make summarize E=02_toy_heads` after collecting the raw files. `check` verifies, on the test contexts, that $\mu + p_j + s_i + \epsilon_{ij}$ rebuilds $A$ for a random head (tolerance $10^{-8}$); that the logits $\mathbb{1}[j = T - u_0]$, $\mathbb{1}[x = 0]$ and $\mathbb{1}[x = j - 1]$ solve every context of `shift`, `search` and `fixed_point` with $b_h$ at the task's vertex; and that the head with the $\lfloor N/2 \rfloor + 1$ arithmetic frequencies, query $\sqrt{d_h}$ on the real axis of every plane and keys $k^{m+1}(x) = \overline{a_x(m)}$, $m = 0, \dots, \lfloor N/2 \rfloor$, with $a_x(m) = \frac{c_m}{N} \sum_{u=1}^{N} L_0(x, T - u) e^{-2\pi\mathrm{i} m u / N}$, $c_m = 1$ for $m \in \{0, N/2\}$ and $c_m = 2$ otherwise, reproduces each of these logits $L_0$.

## Config
- `tasks`: `shift`, `search`, `fixed_point`; `frequencies`: `geometric`, `arithmetic`.
- `N`: 30; `V`: 30; `shift`: 5 ($u_0$); `d_h`: 32; `base`: 10000 ($\beta$); `init`: 0.3.
- `train`: `steps` 3000, `batch` 256, `lr` 0.01, `track` (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000).
- `n_track`: 256; `n_test`: 2000; `seeds`: 0 to 4; `check_tolerance`: 1e-8.

## Raw results
- `results/head__<task>_<frequencies>_<seed>.json` + `.npz`: `solved`, `only_vertex`, `without_vertex` (one boolean per test context); `behavior` ($b_h$ on the test contexts, in the order $p, s, \epsilon$); `trajectory` ($b_h$ on the tracking contexts at the steps of `train.track`, steps × 3).

## Summary (`results/summary.json`)
`tasks.<task>.<frequencies>`, one entry per seed:
- `fraction`, `only_vertex`, `without_vertex`: the fractions of the test contexts solved intact, with $\mu + K_t$ and with $\lambda_t - K_t$;
- `behavior`: $b_h$ on the test contexts (seeds × 3, order $p, s, \epsilon$);
- `trajectory`: $b_h$ on the tracking contexts at the steps of `train.track` (seeds × steps × 3).

## Figures
- `pure_tasks.pdf`: (a, b, c) one simplex per task (`shift`, `search`, `fixed point`), with vertices positional (bottom right), symbolic (bottom left) and interaction (top); per head, the trajectory of $b_h$ during training (thin line, coloured by its frequencies), its start (small grey dot) and its final $b_h$ on the test contexts (dot, filled for the geometric frequencies and hollow for the arithmetic ones). (d, e) The coordinate of the task's vertex in $b_h$ on the tracking contexts against the training step (symmetric logarithmic axis), the median over the seeds (line) and their range (band), one colour per task (that of its vertex), with the geometric (d) and the arithmetic (e) frequencies. (f) The fraction of test contexts solved intact, with $\mu + K_t$ and with $\lambda_t - K_t$, one point per seed, coloured by task, the two sets of frequencies side by side (geometric on the left, filled; arithmetic on the right, hollow), with a dotted line at chance, $1/N$.

## Notes
- The config key `shift` is $u_0$.
