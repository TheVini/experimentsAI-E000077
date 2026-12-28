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
