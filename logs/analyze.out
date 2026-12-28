| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (6 trials, mean of 2 tuning seeds for the winner) |
|---|---|---|---|---|---|---|
| euclid | 8 | 59.31 ± 0.28 | [59.07, 59.55] | 47 | 0 | 57.32 / 50.12 |
| euclid_muon | 8 | 65.27 ± 0.39 | [64.95, 65.60] | 50 | 0 | 65.08 / 61.77 |
| hyp | 8 | 64.87 ± 0.40 | [64.54, 65.21] | 62 | 0 | 63.84 / 63.35 |
| hyp_muon | 8 | 64.55 ± 0.26 | [64.33, 64.76] | 74 | 0 | 63.84 / 61.54 |

Confirmatory differences (treatment minus baseline, accuracy points; Welch; Holm over 2 TOST p-values; TOST margin ±1.0 pp)

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| hyp_vs_euclid | +5.56 | [+5.19, +5.94] | +15.98 | 0.0000 | 1.0000 | 1.0000 | no |
| hyp_muon_vs_euclid_muon | -0.73 | [-1.08, -0.37] | -2.21 | 0.0008 | 0.1215 | 0.0608 | no |
| euclid_muon_vs_euclid (exploratory) | +5.96 | [+5.60, +6.33] | +17.56 | 0.0000 | nan | 1.0000 | no |
| hyp_muon_vs_hyp (exploratory) | -0.33 | [-0.69, +0.04] | -0.96 | 0.0786 | nan | 0.0009 | yes |
| hyp_muon_vs_euclid (exploratory) | +5.24 | [+4.95, +5.53] | +19.38 | 0.0000 | nan | 1.0000 | no |

H1 (C1 and C2 both equivalent within the margin): **not supported**

Secondary (exploratory, no correction): mean over seeds

| Arm | Superclass acc. of predicted class (%) | Share of mistakes inside the correct superclass (%) |
|---|---|---|
| euclid | 73.02 ± 0.27 | 33.71 ± 0.30 |
| euclid_muon | 76.89 ± 0.31 | 33.44 ± 0.24 |
| hyp | 76.54 ± 0.28 | 33.20 ± 0.58 |
| hyp_muon | 76.31 ± 0.14 | 33.18 ± 0.33 |
