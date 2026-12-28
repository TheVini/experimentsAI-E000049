# E000049 — Is the accuracy loss of a Poincare-ball head against a Euclidean head, found with a 4-convolution trunk in E000057, specific to that trunk? A replication on CIFAR-100 with a small ResNet trunk

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000049 |
| Techniques | Poincare ball hyperbolic multinomial logistic regression (Ganea et al. 2018), Euclidean linear head with logit temperature, small ResNet trunk, Muon optimizer on the head matrices, AdamW, equivalence testing (TOST, Holm), independent tuning draws per arm |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered thresholds, four independently tuned arms at the same length as the final runs, 8 seeds per arm, no divergence; Detects and reports its own weak point: the Euclidean AdamW arm is 6 pp below the Euclidean Muon arm, with the worst tuning of the four arms, so the AdamW contrast is not read as a geometry effect; Gives the cleaner Muon pair (C2) with its interval and reports the time cost of the Poincare head (62 and 74 s against 47 and 50 s) / − Only 6 random draws per arm with the best 2 confirmed on one more tuning seed; the Euclidean AdamW arm, selected on a validation accuracy of 58.1 (others 63.7 to 64.9), was probably under-tuned, so C1 mostly measures that and contradicts E000057 (Euclidean better by 0.82 pp with 12 draws); One small ResNet of 0.6M parameters, 20 epochs, one dataset; the selected configurations differ between arms, so a difference mixes the geometry with its tuned configuration; The 1.0 pp margin is wide for a 2-pp-level question and the C2 interval [-1.08, -0.37] crosses it, so C2 is inconclusive rather than a demonstrated loss |
| Potential benefits | A warning that a head comparison with few tuning draws can invert in sign: the Poincare head looks 5.6 pp better than a Euclidean head only because the Euclidean AdamW arm was under-tuned (it gains 6 pp with Muon), and with Muon the two heads are within 0.7 pp, so hyperbolic geometry gives no clear gain in this setting |
| Processing time | 01:01:32 |
| Conclusion | H1 is not supported, and the result contradicts the direction of E000057: on CIFAR-100 with a small ResNet trunk (20 epochs, 8 seeds per arm, each arm tuned with 6 independent trials of which the best 2 were re-run with a second tuning seed) the Poincare-ball head trained with AdamW is not equivalent to the Euclidean head within +-1.0 pp but 5.56 pp BETTER (C1: +5.56 pp [+5.19, +5.94]; 64.87 +- 0.40 against 59.31 +- 0.28), and with Muon on the head matrices the Poincare head is 0.73 pp worse (C2: -0.73 pp [-1.08, -0.37]; 64.55 +- 0.26 against 65.27 +- 0.39), inside the margin by the point estimate but not shown equivalent (Holm TOST p = 0.12). The C1 difference is not a clean geometry effect: the Euclidean AdamW arm is 6 pp below the Euclidean Muon arm (59.31 against 65.27) and had the worst tuning (best mean validation 58.09 against 63.7 to 64.9 for the other arms, median trial 50.1, selected learning rate 0.0010), so the best of its 6 random draws was probably far from its optimum, which E000057 with 12 draws and three tuning seeds did not show. Exploratory: Muon helps the Euclidean head by +5.96 pp but not the Poincare head (-0.33 pp [-0.69, +0.04], equivalent within 1.0 pp); the three better arms (euclid_muon, hyp, hyp_muon) are within 0.7 pp of each other; the Poincare head costs 24 to 48% more time per run. Limits: 6 draws per arm, a short 20-epoch schedule, one small ResNet, one dataset, 8 seeds, configurations that differ between arms. |
| Concluded on | 2026-12-28 |
| Fields that may benefit | image classification, hyperbolic geometry, optimization |
| Relevance at conclusion | 1.68N 1.5 · E 1.5 · R 3 · T 1.25 · A 1 · C 2 |
| Relevance at last commit | 1.68N 1.5 · E 1.5 · R 3 · T 1.25 · A 1 · C 2 |
| DOI (Zenodo) | [10.5281/zenodo.25722039](https://doi.org/10.5281/zenodo.25722039) (all versions); v1.0.0: [10.5281/zenodo.25722040](https://doi.org/10.5281/zenodo.25722040) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000049](https://huggingface.co/datasets/Vigomba/experimentsAI-E000049) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-28 · ERS at conclusion: 1.68 · ERS at last commit: 1.68 · Total processing time: 01:01:32 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-23 (completing the count) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000049` before the first run. `derived_from`: E000057. Exploratory tier with a reduced protocol (6 tuning trials, 2 tuning seeds, 8 final seeds), logged in the approval log.

## 1. Intention and hypothesis

E000017 found a Poincare-ball classification head equivalent to a Euclidean head on CIFAR-100 (within 1.0 pp); E000057 repeated it with independent tuning draws per arm and found the Poincare head 0.82 pp worse with AdamW and 1.18 pp worse when Muon trains the head matrices, with a 4-convolution trunk of 0.29M parameters. The literature reports both parity once the feature norm is clipped (arXiv:2107.11472) and gains in other settings. This experiment asks whether the loss of E000057 depends on that trunk, by repeating the comparison with a small ResNet trunk (stem and 4 basic blocks, about 0.6M parameters) and the same heads.

- **Data:** CIFAR-100 (torchvision download, about 169 MB), standardisation, random crop (reflect-pad 4) and horizontal flip on GPU; tuning on a 45k/5k split of the training images (permutation seed 12345 for tuning seed 1000, seed-specific for the other), final runs on the 50k training images and the 10k test set after the last epoch (20 epochs, one-cycle schedule; E000057 used 30, shortened to fit the exploratory tier).
- **Arms (four):** `euclid` (embedding Linear(128,64)+BatchNorm, clipping of the feature norm to a tuned radius R, Linear(64,100) with a tuned logit temperature), `hyp` (same embedding and clipping, exponential map, Poincare multinomial logistic regression with a tuned curvature), `euclid_muon` and `hyp_muon` (Muon on the 2-D head matrices, AdamW on the rest). The heads and the Muon implementation are those of E000057; only the trunk changes.
- **Tuning (equal budget per arm):** 6 independent random-search trials per arm (own random stream), each trained 20 epochs with tuning seed 1000, the best 2 re-run with tuning seed 1001 on its own split; the winner has the best mean validation accuracy over the two seeds. The Muon arms tune one more hyperparameter (the Muon learning rate on the head matrices), as in E000057.
- **Confirmatory (TOST within +-1.0 pp, Holm over 2 on the TOST p-values):** C1 `hyp` - `euclid` (AdamW); C2 `hyp_muon` - `euclid_muon`. **H1** = both equivalences shown. The 1.0 pp margin is the one of E000017 and E000057.
- **Exploratory (uncorrected):** Muon against AdamW within each geometry, `hyp_muon` - `euclid`, superclass accuracy, the share of mistakes inside the right superclass, seconds per run.
- **Adaptation of the queue entry:** the entry names a ResNet trunk and a hyperbolic head on CIFAR-100; the Riemannian-Adam arm of E000057 is not repeated; the protocol is reduced (6 trials, 2 tuning seeds, 8 seeds) to fit the exploratory tier; logged in the approval log.
- **Expectation written before the run:** E000057 found losses of 0.8 to 1.2 pp with the small trunk; a trunk with more capacity can make the head matter less, but the loss could also stay; with 6 trials per arm the tuning noise is larger than in E000057; I put H1 at about 30%.
- **Disclosure:** the analysis script was tested on synthetic data (checking the direction of the TOST p-values); before the pre-registration commit I ran a 1-epoch smoke test of the four arms with one untuned configuration, not used for any decision; I know the results of E000017 and E000057.
- **Literature (two real searches, 2026-12-28):** [1], [2], [3].

## 2. Methodology

### 2.1 Data
CIFAR-100, torchvision download (about 169 MB); the coarse labels are used for evaluation only.

### 2.2 Models and schedule
As described above (`src/model.py`, `src/optim.py`, `src/muon.py`, `src/main.py`).

### 2.3 Reproduce
```bash
cd experiments/E000049-cifar100-resnet-hyperbolic-head
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 32 final runs (8 seeds in each of 4 arms), 0 diverged; 32 tuning runs (4 arms x (6 trials + 2 best trials re-run with a second tuning seed)). The tuned configurations are in `configs/best_<arm>.yaml`.

### 3.1 Test accuracy and the confirmatory contrasts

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


**Reading by the pre-registered rule:** C1 (Poincare against Euclidean, AdamW) is **not shown** equivalent: the difference is +5.56 pp in favour of the Poincare head. C2 (with Muon) is **not shown**: the difference is -0.73 pp, inside +-1.0 pp by the point estimate, but equivalence is not shown (Holm-adjusted TOST p = 0.12). **H1 is not supported** (my expectation was about 30%).

### 3.2 Exploratory comparisons (uncorrected)
- **The C1 difference is probably a tuning artefact.** The Euclidean AdamW arm is 6 pp below the Euclidean Muon arm (59.31 against 65.27) and had the worst tuning of the four arms: best mean validation accuracy 58.09 against 63.72 to 64.90, median validation accuracy of its 6 trials 50.1, selected learning rate 0.0010 (the range is 3e-4 to 1e-2). In E000057, with 12 draws and three tuning seeds, the Euclidean head with AdamW was better than the Poincare head by 0.82 pp; here it is worse by 5.56 pp. I read C1 as a statement about the quality of the tuning draws of this arm, not about geometry.
- Muon against AdamW within each geometry: Euclidean +5.96 pp [+5.60, +6.33]; Poincare -0.33 pp [-0.69, +0.04] (equivalent within 1.0 pp).
- The three better arms are 65.27 (euclid_muon), 64.87 (hyp) and 64.55 (hyp_muon): within 0.7 pp of each other; hyp_muon against euclid is +5.24 pp.
- Seconds per run: Euclidean 47 (AdamW) and 50 (Muon), Poincare 62 and 74 (24 to 48% more).
- Superclass accuracy of the predicted class: 73.0% (euclid), 76.9% (euclid_muon), 76.5% (hyp), 76.3% (hyp_muon); share of mistakes inside the correct superclass about 33% in all arms.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 8 final seeds vary the initialization, the order of the training batches and the augmentation draws; the training set and the test set are fixed and the tuning uses a fixed split of the training images (45k/5k, a different one for each tuning seed), so the intervals do not cover other splits or datasets.
- **Tuning.** Each arm has its own 6 independent tuning draws with the best 2 confirmed with a second seed, fewer than the 12 draws and 3 seeds of E000057; the best of 6 draws can sit far from the optimum; the selected configurations differ between arms, so an arm difference mixes the geometry with its tuned configuration; the Muon arms have one more tuned hyperparameter.
- **Trunk.** One small ResNet of 0.6M parameters; the comparison with E000057 is descriptive only because the protocol also differs; a larger trunk or a fully hyperbolic network could behave differently.
- **Scope.** One dataset with a 20-superclass hierarchy, one hyperbolic head (Poincare MLR with feature clipping), curvature tuned but not learned; no claim about other heads, other datasets or hierarchical tasks.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.

- **Results-time caveats.** (1) The Euclidean AdamW arm was probably under-tuned (6 draws; worst validation accuracy of the four arms), which creates the C1 difference; a 12-draw protocol would have been safer, and the exploratory tier reduced it to 6. (2) The shortened 20-epoch schedule and the small ResNet differ from E000057, so the comparison with it is descriptive. (3) The C2 interval is not inside the margin at the Holm-adjusted level, so C2 is inconclusive.

### 3.5 Findings registered
- **F-225 (inconclusive):** H1 not supported; C1 +5.56 pp for the Poincare head (probably a tuning artefact), C2 -0.73 pp not shown equivalent.
- **F-226 (exploratory):** Muon helps the Euclidean head (+5.96 pp) and not the Poincare head; the three better arms are within 0.7 pp; the Poincare head costs 24 to 48% more time.

## 4. Paper draft

**Abstract.** A Poincare-ball classification head was 0.8 to 1.2 pp worse than a Euclidean head with a small convolutional trunk (E000057). We repeated the comparison on CIFAR-100 with a small ResNet trunk (4 arms: Euclidean or Poincare head, AdamW or Muon on the head matrices; 8 seeds per arm; 6 independent tuning trials per arm). With AdamW the Poincare head appeared 5.56 pp better [5.19, 5.94], but the Euclidean AdamW arm was 6 pp below its Muon counterpart and the worst tuned arm, so we do not read this as a geometry effect. With Muon the Poincare head was 0.73 pp worse [-1.08, -0.37], not shown equivalent within 1.0 pp (Holm p = 0.12). Scope is one small ResNet, one dataset and a short tuning budget.

**Discussion.** The two heads are close when the Euclidean head is trained with Muon (the Poincare head is 0.4 to 0.7 pp lower, with the interval of C2 crossing the margin) and the large AdamW difference comes from one arm that tuning did not bring near its best. This inverts the sign of E000057 (Euclidean better by 0.82 pp with AdamW), which is itself a result: with 6 draws per arm the ranking of two heads can flip, so the exploratory tier is not enough to settle a 1-pp question. The Poincare head took 24 to 48% more time per run and gave no clear gain over the better-tuned Euclidean arm.

**Conclusion.** With Muon the Poincare head is not better than a Euclidean head (-0.73 pp, not shown equivalent), and the 5.56-pp advantage with AdamW is most likely a tuning artefact of the Euclidean AdamW arm.



## 5. Relevance score

Both dates: 2026-12-28. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; a repeat of my own E000057 comparison with a different trunk, so 1.5; E: "confirmed negative or equivalence result" = 3, here one contrast is probably a tuning artefact and the other inconclusive, so 1.5; R: "one-command reproduction, pinned environment" = 3, no clean-clone run, so 3.0; A: "gain only in a narrow toy setting" = 1, scored 1.0; C: "active topic" = 3, a narrow topic, scored 2.0). Hand computation: 0.25·1.5 + 0.25·1.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·2.0 = 0.375 + 0.375 + 0.450 + 0.125 + 0.150 + 0.200 = 1.675. ERS = **1.68** (N 1.5, E 1.5, R 3.0, T 1.25, A 1.0, C 2.0; rounded half-up).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | The two 2026-12-28 searches (snippet-level) found that feature clipping makes hyperbolic classifiers on-par with Euclidean ones (arXiv:2107.11472), an audit in which a Euclidean encoder matches hyperbolic accuracy (arXiv:2309.10013), and a fully Poincare ResNet (arXiv:2303.14027); none repeats a tuned head comparison with and without Muon on a second trunk, but the experiment repeats my own E000057 with a different trunk: 1.5. |
| E evidence | 1.5 | H1 is not confirmed: C1 shows a 5.56 pp difference that is probably a tuning artefact (the Euclidean AdamW arm is 6 pp below its Muon counterpart with the worst tuning), C2 is inconclusive at the 1.0 pp margin, there are only 6 draws per arm and one dataset and trunk, so 1.5. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit b4137ba8); one-command script; CIFAR-100 downloads from the standard source; 01:01:32 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small ResNet; no application. |
| A applicability | 1.0 | No practical conclusion on hyperbolic heads: with Muon the two geometries are within 0.7 pp and the Poincare head costs 24 to 48% more time per run, for one small ResNet on one dataset: 1.0. |
| C timeliness | 2.0 | Hyperbolic heads and their fair comparison are a live topic (the searches returned 2026 papers on hyperbolic models), though a narrow one: 2.0. |

Search queries: "hyperbolic classification head ResNet CIFAR-100 Poincaré ball multinomial logistic regression compared with Euclidean linear classifier same accuracy"; "does hyperbolic geometry help image classification benchmark fair tuning Euclidean baseline feature clipping curvature".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-28: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000042 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.20 |
| E000043 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.73 |
| E000044 | 1.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.05 |
| E000045 | 1.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.10 |
| E000048 | 1.5 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.03 |
| **E000049 (this)** | 1.5 | 1.5 | 3.0 | 3 | 1.25 | 1.0 | 2.0 | 1.68 |

- WARN: R: sentence identical to E000042: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]
- WARN: T: justification is a near duplicate of E000044 (Jaccard 0.82)  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Clipped Hyperbolic Classifiers Are Super-Hyperbolic Classifiers (arXiv:2107.11472).
2. Hyperbolic Image Embeddings and Euclidean encoders, audit of hyperbolic classifiers (arXiv:2309.10013).
3. Fully Poincare ResNet (arXiv:2303.14027).
4. E000057 and E000017 (this repository).
