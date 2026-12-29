# E000077 — Diagonal state space model against the trained GRU and the deep reservoir on four sequence tasks, with matched trainable parameters

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000077 |
| Techniques | diagonal state space model (S4D-Lin initialisation), trained GRU, deep echo state network, NARMA-10, Mackey-Glass, Lorenz-63, memory task, matched trainable parameters, independent tuning draws per arm, same-length tuning |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered thresholds, a parameter-matched comparison (12 865 against 12 929 trainable parameters) with the GRU and the reservoir on the same tasks, sequences and data seeds, and the same tuning budget (12 independent trials x 3 tuning seeds) per task for the new arm; Shows large effects with intervals that exclude the margin by a wide distance (ratio 29 on Mackey-Glass, 3.8 on Lorenz), so the negative result is not a power problem; reports the opposite result on the memory task (5.5 times lower error than the GRU); Reports parameters, seconds per run (11 to 12 s against 38 to 41 s for the GRU) and divergences per arm, so the comparison is not only about accuracy / − The GRU and deep-reservoir arms are the final runs of E000018-r2 (same tasks, data seeds and tuning budget), not new runs; the ssm arm has 4 tuned hyperparameters against 3 for the GRU and 5 for the reservoir, and the optimizer budget (1500 steps) is the GRU's and may not suit a state space model; Four small synthetic tasks and one state space layer type (S4D-Lin, 8 modes, 2 layers, no gating); no claim about S4, Mamba, real data or longer sequences; the memory task is a pure delay that the GRU also fails to learn in the budget given; The analysis script had a sign error in the direction of the one-sided p-values that I corrected after seeing the results (the plan text defines the hypotheses unambiguously); the corrected values change C1 and C2 from shown to not shown and C3 stays shown |
| Potential benefits | Evidence that a small diagonal state space model is not a drop-in replacement for a GRU on chaotic forecasting at equal trainable parameters and the same optimizer budget, while it is much better at long delays and about 3 times faster to train, which helps choose a recurrent model for short chaotic series or delay tasks |
| Processing time | 00:35:35 |
| Conclusion | H1 is not supported, in line with my expectation of about 20%: with the same trainable parameters as the GRU (about 12 900), a two-layer diagonal state space model (S4D-Lin initialisation, 10 seeds per task, tuned with 12 independent trials of 3 tuning seeds) is far more than 15% worse than the GRU on the two chaotic forecasting tasks: test nRMSE ratio ssm / gru 28.94 [22.34, 37.48] on Mackey-Glass (C1 not shown, Holm p = 1) and 3.84 [2.16, 6.81] on Lorenz (C2 not shown, Holm p = 1), medians 0.199 against 0.0069 and 0.391 against 0.142. C3 is shown (on NARMA-10 the ssm is not more than 15% better than the GRU, ratio 4.17 [2.03, 8.60], Holm p = 4.1e-4; the ssm is in fact worse, median 0.388 against 0.082). Exploratory: on the 30-step memory task the ssm is much better than the GRU (ratio 0.18 [0.15, 0.22]; median 0.173 against 0.919, the GRU does not learn the delay in 1500 steps), and against the deep reservoir the ssm is indistinguishable on NARMA-10 (1.02 [0.62, 1.66]) and Lorenz (1.07 [0.65, 1.76]) but 33 times worse on Mackey-Glass and 5 times better on the memory task; the ssm trains in 11 to 12 s against 38 to 41 s for the GRU. Limits: four small synthetic tasks, one state space layer type (S4D-Lin, 8 modes, 2 layers) with the optimizer budget of the GRU, tuned with 4 hyperparameters against 3 for the GRU; the GRU and reservoir results are those of E000018-r2 (not rerun). |
| Concluded on | 2026-12-27 |
| Fields that may benefit | sequence modelling, state space models, reservoir computing |
| Relevance at conclusion | 2.30N 2.5 · E 2.5 · R 3 · T 1.25 · A 1.5 · C 2.5 |
| Relevance at last commit | 2.30N 2.5 · E 2.5 · R 3 · T 1.25 · A 1.5 · C 2.5 |
| DOI (Zenodo) | [10.5281/zenodo.25722117](https://doi.org/10.5281/zenodo.25722117) (all versions); v1.0.1: [10.5281/zenodo.25725242](https://doi.org/10.5281/zenodo.25725242); v1.0.0: [10.5281/zenodo.25722118](https://doi.org/10.5281/zenodo.25722118) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000077](https://huggingface.co/datasets/Vigomba/experimentsAI-E000077) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-27 · ERS at conclusion: 2.30 · ERS at last commit: 2.30 · Total processing time: 00:35:35 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-23 (completing the count) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000077` before the first tuning run. `derived_from`: E000018.

## 1. Intention and hypothesis

Diagonal state space models (S4D [1]) are linear recurrences with a learned diagonal transition and a pointwise nonlinearity between layers; they are trained like a GRU but evaluated as a convolution. E000018-r2 compared a trained GRU and a deep echo state network on four small synthetic tasks. Does a diagonal state space model with the same number of trainable parameters as the GRU stay close to the GRU on the two chaotic forecasting tasks, and is it at least not much better on NARMA-10? The two searches of 2026-12-27 found echo state networks on NARMA10, Mackey-Glass and Lorenz [2], GRU against reservoir computing on chaotic forecasting [3], and a diagonal linear recurrence only inside a reservoir; no head-to-head of a trained diagonal state space model, a GRU and a reservoir on these tasks with matched parameters was found.

- **Tasks and data:** the four tasks, splits and washout of E000018-r2 (`src/tasks.py` is copied unchanged): NARMA-10, Mackey-Glass (tau 17, horizon 40), Lorenz-63 (horizon 16) and the 30-step memory task, 10 000 steps each, train/validation/test = 5000/2000/3000. Tuning uses the fixed tuning sequence of version 1; every final seed uses a newly generated sequence (data seed 100 + seed).
- **Arms:** `ssm` (new, run here), `gru` and `desn` (the final runs of E000018-r2, copied unchanged into `results/baseline`; they used the same tasks, the same 10 data seeds, 12 trials x 3 tuning seeds per task and arm, GRU hidden 64 with 1500 AdamW steps). The `ssm` arm: encoder Linear(din, h), two blocks of [diagonal S4D layer (8 complex modes per channel, S4D-Lin initialisation, learned step size, zero-order-hold discretisation, causal FFT convolution), GELU, Linear(h, h), residual] and a Linear readout; h is the integer that matches the trainable parameter count of the GRU (hidden 64) on the same input (h = 64 and 12 865 parameters for one input, h = 65 and 13 326 for Lorenz against 12 929 and 13 313). Same optimizer steps, batch size, window and loss as the GRU.
- **Tuning (ssm, equal budget):** 12 independent random-search trials per task (own random stream; learning rate log-U[1e-3, 3e-2], weight decay log-U[1e-6, 0.1], clip log-U[0.1, 10], step-size scale log-U[0.3, 3]), each with 3 tuning seeds (1000, 1001, 1002) on the tuning sequence, same length as the final runs; score = mean validation nRMSE. The ssm arm has 4 tuned hyperparameters, the GRU 3 and the deep reservoir 5 (disclosed).
- **Final runs:** 10 seeds (0 to 9) per task, test nRMSE; a diverged run is scored as predicting the mean (nRMSE 1) and counted. 40 final runs.
- **Confirmatory (Holm over 3, one-sided Welch-Satterthwaite on log test nRMSE, ratio = ssm / gru):** C1 Mackey-Glass: ratio below 1.15; C2 Lorenz: ratio below 1.15; C3 NARMA-10: ratio above 1/1.15 = 0.87 (not more than 15% better). **H1** = C1, C2 and C3 all shown. The queue entry says "not better on NARMA-10"; I formalise it as not more than 15% better, the same margin, because "not better" has no testable threshold.
- **Exploratory (uncorrected):** ratios of ssm against gru on the memory task and against desn on all tasks, seconds per run, divergences.
- **Expectation written before the run:** the diagonal state space model is linear in time with only pointwise nonlinearities between two layers, so I expect it to be competitive on the memory task and on Mackey-Glass but worse on NARMA-10 (a nonlinear recurrence), and on Lorenz to land within 15% only by chance; I put H1 at about 20%, with C3 (not much better than the GRU on NARMA-10) the likeliest to be shown and C1 or C2 the likeliest to fail.
- **Disclosure:** the baselines and their results (E000018-r2) are known to me; the analysis was tested on synthetic data; before the pre-registration commit I ran a 150-step smoke test of the ssm arm with one fixed untuned configuration on each task (its log is in `logs/runs.jsonl`; not used for any decision about the design, hyperparameter ranges or analysis; the test nRMSE was 1.36, 1.23, 1.50 and 0.93 after 150 steps, i.e. no information about the final result); no tuning or final run was made before the plan was pushed.
- **Literature (two real searches, 2026-12-27):** see the paragraph above and [2, 3].

## 2. Methodology

### 2.1 Data
Synthetic sequences generated by `src/tasks.py`; nothing is downloaded.

### 2.2 Models and schedule
As described above (`src/models.py`, `src/main.py`).

### 2.3 Reproduce
```bash
cd experiments/E000077-ssm-vs-gru-reservoir
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 40 new final runs (10 seeds in each of 4 tasks, ssm arm; 1 NARMA-10 run diverged and is scored nRMSE 1), 48 tuning trials (4 tasks x 12 trials x 3 tuning seeds); the gru and desn rows are the final runs of E000018-r2 (`results/baseline`; one NARMA-10 run diverged in each of them there). The tuned configurations of the ssm arm are in `configs/best_<task>_ssm.yaml`.

### 3.1 Test nRMSE and the confirmatory contrasts

Test nRMSE (lower is better), 10 seeds, median (std) [trained parameters, mean seconds, diverged]

| Task | ssm | gru | desn |
|---|---|---|---|
| narma10 | 0.3876 (0.3330) [12865, 12 s, 1] | 0.0820 (0.2907) [12929, 41 s, 1] | 0.4057 (0.1901) [301, 1 s, 1] |
| mackey_glass | 0.1989 (0.0780) [12865, 11 s, 0] | 0.0069 (0.0006) [12929, 38 s, 0] | 0.0055 (0.0098) [301, 1 s, 0] |
| lorenz | 0.3914 (0.6097) [13326, 11 s, 0] | 0.1423 (0.0530) [13313, 38 s, 0] | 0.4416 (0.0305) [301, 1 s, 0] |
| memory30 | 0.1733 (0.0500) [12865, 11 s, 0] | 0.9194 (0.0987) [12929, 38 s, 0] | 0.9442 (0.0786) [301, 1 s, 0] |

Confirmatory contrasts: ratio = test nRMSE ssm / gru (geometric mean ratio [95% CI]), Holm over 3, margin 15%

| Contrast | Task | Ratio [95% CI] | One-sided p | p (Holm) | Shown? |
|---|---|---|---|---|---|
| C1: ssm at most 15% worse than gru (ratio < 1.15) | mackey_glass | 28.94 [22.34, 37.48] | 1 | 1 | no |
| C2: ssm at most 15% worse than gru (ratio < 1.15) | lorenz | 3.84 [2.16, 6.81] | 1 | 1 | no |
| C3: ssm not more than 15% better than gru (ratio > 0.87) | narma10 | 4.17 [2.03, 8.60] | 0.000136 | 0.000409 | yes |

H1 (C1, C2 and C3 all shown): **not supported**

Exploratory (uncorrected): ratio ssm / baseline, geometric mean [95% CI]

| Task | ssm / gru | ssm / desn |
|---|---|---|
| narma10 | 4.17 [2.03, 8.60] | 1.02 [0.62, 1.66] |
| mackey_glass | 28.94 [22.34, 37.48] | 33.24 [19.52, 56.61] |
| lorenz | 3.84 [2.16, 6.81] | 1.07 [0.65, 1.76] |
| memory30 | 0.18 [0.15, 0.22] | 0.19 [0.15, 0.23] |


**Reading by the pre-registered rule:** C1 and C2 are **not shown** (the ssm is far worse than the GRU, not within 15%) and C3 is **shown**, so **H1 is not supported** (my expectation was about 20%). The ratios are large (29 and 3.8) and the intervals are far from the 1.15 margin, so the failure is not a power problem.

### 3.2 Exploratory comparisons (uncorrected)
- Memory task: the ssm has a median test nRMSE of 0.173 against 0.919 for the GRU (ratio 0.18 [0.15, 0.22]) and 0.944 for the deep reservoir; the GRU and the reservoir do not learn the 30-step delay within their budgets (nRMSE near 1 is the mean predictor).
- Against the deep reservoir (ratios ssm / desn): NARMA-10 1.02 [0.62, 1.66] and Lorenz 1.07 [0.65, 1.76] (indistinguishable, wide), Mackey-Glass 33.2 [19.5, 56.6] (the reservoir is far better, median 0.0055).
- Cost: the ssm trains in 11 to 12 s per run, the GRU in 38 to 41 s and the reservoir in 1 s (the reservoir has 301 trained readout parameters, not matched).
- Spread: on Lorenz the ssm test nRMSE ranges from 0.24 to 2.2 across seeds, on NARMA-10 from 0.20 to 1.0 (one divergence), so the ssm is also less stable than the GRU on these tasks.
- Tuned learning rates for the ssm are 0.011 to 0.018, near the top of the range (0.001 to 0.03), and the weight decay is large for two tasks (0.056 and 0.062), so the search range may have been tight at the top for this arm.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization and the batch draws and each final seed also generates a new sequence (data seed 100 + seed), so the intervals cover sequence-to-sequence variation for these four tasks; the task definitions, horizons and splits are fixed. The tuning seeds vary the initialization only, on one tuning sequence. The tuning uses independent draws and 3 tuning seeds per trial for every arm.
- **Baseline reuse.** The GRU and deep reservoir results come from E000018-r2 (same tasks, data seeds, splits and tuning budget) and not from new runs; the code of those arms is the one of that experiment, and their tuned configurations were selected there before this plan was written.
- **Parameter matching.** Matching is on trainable parameters (about 12 900); the state is 64 channels of 16 reals each (1 024 numbers) against 64 for the GRU, and the ssm is evaluated with an FFT convolution; the optimizer budget (1500 steps, batch 32, windows of 100) is the GRU's and may not suit the ssm; the number of tuned hyperparameters differs by arm.
- **Scope.** Four small synthetic tasks, one state space layer type (S4D-Lin, 8 modes, 2 layers); no claim about S4, Mamba, real data or longer sequences; a margin of 15% is a choice of the queue entry.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** (1) The analysis script committed with the plan had the direction of the one-sided p-values reversed (it computed the upper tail for the 'at most 15% worse' tests and the wrong sign for the NARMA-10 test); I found it on the real results, where the confirmatory table showed 'shown' for a ratio of 29, and corrected the two lines (`stats.t.cdf` for C1 and C2 and `stats.t.sf((est + margin) / se)` for C3) before any other analysis; the synthetic test at the time had a similar sign problem that I did not notice (ratio 1.25 with p = 0.04). The hypotheses in the plan text are unambiguous and the corrected script implements them. (2) The learning rates selected for the ssm are near the top of the range, so a wider range could improve the ssm arm; the GRU and reservoir arms had their own ranges in E000018-r2. (3) The baselines were not rerun.

### 3.5 Findings registered
- **F-215 (negative):** the diagonal state space model is far worse than the GRU on Mackey-Glass (ratio 28.94 [22.34, 37.48]) and Lorenz (3.84 [2.16, 6.81]) at matched trainable parameters and not better on NARMA-10; H1 not supported.
- **F-216 (exploratory):** on the 30-step memory task the ssm has 5.5 times lower test nRMSE than the GRU, and trains about 3 times faster.

## 4. Paper draft

**Abstract.** Diagonal state space models are a popular alternative to gated recurrent networks, but they are rarely compared with a GRU and a reservoir on small chaotic forecasting tasks at equal parameters. On NARMA-10, Mackey-Glass, Lorenz-63 and a 30-step memory task (10 seeds, a new sequence per seed) we compared a two-layer S4D-initialised diagonal state space model with a trained GRU and a deep echo state network, matching trainable parameters (about 12 900) and the tuning budget. The state space model was 28.9 times (Mackey-Glass) and 3.8 times (Lorenz) worse than the GRU in test nRMSE, was not better than it on NARMA-10, and was 5.5 times better on the memory task, where the GRU did not learn the delay. Scope is four synthetic tasks and one state space layer type.

**Discussion.** Diagonal linear recurrences with a pointwise nonlinearity between two layers are good at carrying information over long delays (the memory task) but give a weak predictor for the chaotic series, where the nonlinear recurrence of a GRU or the high-dimensional random features of a reservoir with a ridge readout are better; the reservoir is 33 times better than the ssm on Mackey-Glass at 1 s per run. The ssm arm was tuned with a range that put its selected learning rates near the upper end, and the 1500-step budget may favour the GRU; with the baselines taken from an earlier experiment, differences in tuning are possible. The memory task is solved by the ssm because a delay is an exactly representable linear kernel.

**Conclusion.** At equal trainable parameters and the same optimizer budget, a small S4D-initialised state space model is not a drop-in replacement for a GRU on Mackey-Glass and Lorenz forecasting (3.8 to 29 times higher error) but learns a 30-step delay that the GRU does not.

## 5. Relevance score

Both dates: 2026-12-27. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a known model on a combination the searches did not find, so 2.5; E: "confirmed negative or equivalence result" = 3, large effects with 10 seeds but non-inferiority design, reused baselines and small synthetic tasks, so 2.5; R: "one-command reproduction, pinned environment" = 3, no clean-clone run, so 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; a large gain on a synthetic delay task and a speed gain, narrow, scored 1.5; C: "active topic" = 3, a side question of an active topic, scored 2.5). Hand computation: 0.25·2.5 + 0.25·2.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·2.5 = 0.625 + 0.625 + 0.450 + 0.125 + 0.225 + 0.250 = 2.300. ERS = **2.30** (N 2.5, E 2.5, R 3.0, T 1.25, A 1.5, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-27 searches (snippet-level) found echo state networks on NARMA10, Mackey-Glass and Lorenz (arXiv:2612.05144), GRU against reservoir computing on chaotic forecasting (arXiv:1910.05266) and a diagonal linear recurrence only inside a reservoir, but no head-to-head of a trained diagonal state space model, a GRU and a reservoir on these tasks with matched parameters: a known model on a combination the searches did not find, 2.5. |
| E evidence | 2.5 | H1 is not confirmed (C1 and C2 not shown, C3 shown), ten seeds with a new sequence per seed, large effects whose intervals are far from the margin (ratio 29 and 3.8 against 1.15) and a Holm-corrected test; but the contrasts were pre-registered as non-inferiority, the baselines were not rerun, and the tasks are four small synthetic ones, so 2.5. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit c7165668); one-command script; the baselines are committed in results/baseline from E000018-r2; synthetic data, nothing downloaded; 00:35:35 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on small synthetic sequence tasks; no application. |
| A applicability | 1.5 | No gain for the stated purpose: the state space model is not a drop-in GRU replacement on chaotic forecasting, but it learns a 30-step delay that the GRU does not and trains about 3 times faster, a narrow synthetic result: 1.5. |
| C timeliness | 2.5 | State space models and their comparison with recurrent networks and reservoirs are an active topic (the searches returned 2025 and 2026 papers on reservoirs with diagonal recurrence and chaotic forecasting benchmarks), but this small-task comparison is a side question: 2.5. |

Search queries: "diagonal state space model S4D versus GRU and echo state network NARMA-10 Mackey-Glass Lorenz time series prediction equal parameters"; "linear recurrent unit diagonal RNN chaotic time series forecasting compared with GRU and reservoir computing small data".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| E000074 | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.30 |
| E000076 | 2.0 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.03 |
| **E000077 (this)** | 2.5 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.30 |

- WARN: R: sentence identical to E000061: "no clean-clone run and no third-party reproduction...."  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. On the Parameterization and Initialization of Diagonal State Space Models (arXiv:2206.11893).
2. Rank as a memory dial: structure and limits of low-rank echo state networks (arXiv:2612.05144).
3. Backpropagation Algorithms and Reservoir Computing in Recurrent Neural Networks for the Forecasting of Complex Spatiotemporal Dynamics (arXiv:1910.05266).
4. E000018-r2 (this repository), parent.
