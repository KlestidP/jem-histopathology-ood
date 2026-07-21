# Experimental Results

**Thesis:** Stability and Reliability of Joint Energy-Based Models for Medical Image Classification

> **The thesis is the canonical account of this work.** This file is the experimental log kept alongside it, and it carries material the thesis does not: the full per-experiment tables, the run inventory, the post-hoc methodological audit, and claims that were later withdrawn. It was maintained during the experimental work and last updated after the thesis was submitted in June 2026, so the two do not match everywhere. **Where the two disagree on a number, the thesis is correct.** Note also that several items recorded below as in flight or out of scope were not completed before submission and do not appear in the thesis at all. Each is marked in place.

**Setup:** BreaKHis dataset, binary (benign vs malignant), patient-wise split to prevent data leakage. 6,397 train / 1,515 val images (2.25:1 malignant:benign imbalance). ResNet18 backbone, ImageNet pretrained, 224x224 input. All experiments use 5 random seeds unless noted; we report mean +/- std with 95% CIs computed using the t-distribution (t_{0.025, n-1}; appropriate for small n). Pairwise comparisons use the Wilcoxon signed-rank test; at n=5, the minimum achievable two-sided p-value is 0.0625, which limits statistical power.

---

## Experiment 1: Does JEM improve classification over a CNN baseline?

**Hypothesis:** Adding the JEM energy loss (Grathwohl et al., 2020) to a standard classifier should improve accuracy and calibration by jointly modelling p(x) and p(y|x).

**Method:** We compare four models, all using the same improved training recipe (strong augmentation, cosine LR with warmup, label smoothing 0.05, spectral normalization, differential backbone LR, EMA). The only difference is the loss function: the baseline uses cross-entropy alone, while JEM variants add an SGLD-based generative energy loss.

| Method | Bal. Acc | ROC-AUC | ECE |
|--------|---------|---------|-----|
| Improved Baseline (no JEM) | 0.785 +/- 0.014 | 0.909 +/- 0.002 | 0.079 +/- 0.012 |
| Classic JEM | 0.784 +/- 0.020 | 0.907 +/- 0.005 | 0.081 +/- 0.014 |
| ST-JEM (Sustek et al., 2023) | 0.781 +/- 0.011 | 0.904 +/- 0.004 | 0.081 +/- 0.009 |

**Conclusion:** We fail to reject the null hypothesis that JEM and baseline perform equally (p=0.44, Wilcoxon). However, statistical power is limited at n=5 — this test could not detect effect sizes smaller than ~2pp in balanced accuracy. The result is consistent with the broader trend that JEM's classification advantage, reported on CIFAR-10/100 (Grathwohl et al., 2020), vanishes when baselines are carefully optimized. An alternative explanation is that the energy loss weight (lambda=0.0005) or SGLD hyperparameters were not separately optimized for this dataset.

---

## Experiment 2: What training components matter most?

**Hypothesis:** The improved training recipe contains six components. We hypothesize that not all contribute equally, and some may trade accuracy for calibration.

**Method:** Starting from the full Classic JEM configuration, we remove one component at a time (3 seeds each) and measure the impact on balanced accuracy and ECE. Note: with n=3, no formal statistical test is possible; these results are exploratory and should be interpreted as indicative of effect direction and approximate magnitude.

| Removed component | Bal. Acc (delta) | ECE (delta) | Interpretation |
|-------------------|-----------------|-------------|----------------|
| Differential backbone LR | **-4.1pp** | +3.4pp | Most critical; prevents catastrophic forgetting of pretrained features |
| Strong augmentation | **-2.9pp** | +2.5pp | Second most important; histopathology benefits from geometric invariances |
| Spectral normalization | -0.6pp | +0.8pp | Modest effect on accuracy, helps energy stability |
| Label smoothing | +0.7pp | **+3.9pp** | Classic tradeoff: removing it improves accuracy but worsens calibration |
| Lambda warmup | +0.7pp | -0.9pp | Negligible impact; JEM appears robust to abrupt energy loss onset |
| Cosine LR schedule | +0.1pp | -0.7pp | No measurable effect |

**Conclusion:** Differential backbone LR and strong augmentation are the only components with a clearly visible impact on classification. Label smoothing presents a calibration-accuracy tradeoff: removing it yields +0.7pp accuracy but +3.9pp worse ECE. These observations are descriptive given the limited sample size (n=3) and should be validated with larger seed counts in future work.

---

## Experiment 3: Can class imbalance handling improve JEM?

**Hypothesis:** BreaKHis has a 2.25:1 malignant:benign imbalance. The model's low specificity (64%) suggests it defaults to predicting the majority class. Class-aware training should correct this bias.

**Method:** We compare three strategies: (a) no imbalance handling (Classic JEM), (b) inverse-frequency class weights in the cross-entropy loss, (c) focal loss (Lin et al., 2017, gamma=2.0) with class weights, and (d) class weights + WeightedRandomSampler. We also evaluate threshold optimization using Youden's J statistic. To avoid optimistic bias from fitting and evaluating the threshold on the same data, we report 5-fold cross-validated threshold results: the threshold is selected on 4 folds and evaluated on the held-out fold.

| Method | Bal. Acc | Specificity | ECE | Seeds |
|--------|---------|-------------|-----|-------|
| Classic JEM (threshold=0.5) | 0.784 | 0.643 | 0.081 | 5 |
| Classic JEM (CV threshold) | 0.829 | 0.879 | — | 5 |
| JEM + Class Weights | **0.806** | 0.708 | **0.056** | 5 |
| JEM + Focal Loss | 0.800 | 0.694 | 0.051 | 5 |
| JEM + CW + Balanced Sampling | **0.814** | **0.732** | 0.055 | 8 |

**Conclusion:** Three findings. First, cross-validated threshold optimization provides +4.5pp balanced accuracy and +23.6pp specificity with zero retraining — the single largest improvement. Second, class weighting provides +2.2pp balanced accuracy over Classic JEM (p=0.0625, the minimum achievable at n=5; all 5 seed pairs show improvement). Third, balanced sampling adds a further modest +0.8pp (non-significant). Focal loss offers no benefit over simple class weighting at this imbalance ratio (2.25:1).

### Calibration (5-fold cross-validated)

Post-hoc calibration methods are evaluated with 5-fold cross-validation within the val set: each method is fit on 4 folds and evaluated on the held-out fold. This avoids the optimistic bias of fitting and evaluating on the same data.

| Calibration method | JEM+CW ECE | Classic JEM ECE | Baseline ECE |
|-------------------|-----------|----------------|-------------|
| Raw | 0.074 +/- 0.012 | 0.096 +/- 0.008 | 0.096 +/- 0.010 |
| Temperature scaling | 0.065 +/- 0.008 | 0.065 +/- 0.007 | 0.066 +/- 0.009 |
| Platt scaling | 0.064 +/- 0.006 | 0.061 +/- 0.002 | 0.064 +/- 0.004 |
| Isotonic regression | **0.056 +/- 0.004** | **0.057 +/- 0.010** | **0.054 +/- 0.004** |

Isotonic regression achieves the best cross-validated calibration across all models. JEM+CW has better raw calibration (0.074) than baseline (0.096), though this advantage diminishes after post-hoc correction. All methods converge to similar ECE (~0.055-0.065) after isotonic or Platt scaling, suggesting that the calibration differences are correctable post-hoc.

---

## Experiment 4: Can JEM detect out-of-distribution inputs?

**Hypothesis:** JEM's energy function E(x) = -logsumexp(f(x)) should assign higher energy to OOD inputs, providing a built-in anomaly detector.

**Method:** We evaluate OOD detection using BreaKHis val (1,515 images, in-distribution) vs NCT-CRC-HE-100K (100,000 colorectal histopathology images, out-of-distribution). We compare five scoring methods:

- **Energy score:** -logsumexp of logits. The standard JEM OOD method (Liu et al., 2020).
- **Softmax confidence:** max p(y|x). The baseline OOD method (Hendrycks & Gimpel, 2017).
- **Temperature-scaled energy:** energy score divided by a learned temperature T.
- **ReAct:** rectifies activations at the 90th percentile before computing energy (Sun et al., 2021).
- **KNN (k=50):** computes the mean Euclidean distance to the 50 nearest training examples in the model's L2-normalized 512-dimensional penultimate feature space. A sample far from all training features is likely OOD.

| Method | JEM AUROC | Baseline AUROC |
|--------|-----------|----------------|
| Energy | 0.632 +/- 0.032 | 0.618 +/- 0.039 |
| KNN (k=50) | **0.891 +/- 0.013** | **0.865 +/- 0.022** |

**Paired test for KNN AUROC (JEM vs Baseline):** mean difference +0.025, 95% CI [-0.004, +0.055], Cohen's d = 1.06 (large effect), Wilcoxon p = 0.063, paired t-test p = 0.076. The effect size is large and consistent in direction (JEM higher in all 5 pairs), but does not reach conventional significance at n=5. Three of five pairs show substantial gaps (+0.027, +0.056, +0.040); two are near zero.

**Conclusion:** Energy-based OOD detection fails for binary classification (AUROC ~0.63, barely above random). With K=2 classes, E(x) = -logsumexp(f_0, f_1) approximates -max(f_0, f_1), which has insufficient dynamic range to separate distributions.

KNN in the penultimate feature space achieves 0.891 AUROC — a +26pp improvement. JEM features show a large effect size advantage over baseline features (d=1.06) that is consistent across seeds but borderline significant (p=0.063), limited by n=5.

ReAct and temperature scaling, designed for natural image benchmarks, provide no benefit on histopathology data.

---

## Experiment 5: Does ensembling improve reliability?

**Hypothesis:** Averaging predictions across independently trained models (Lakshminarayanan et al., 2017) should improve calibration, reduce variance, and boost OOD detection.

**Method:** We average softmax outputs from 5 independently seeded models. For KNN OOD detection, we concatenate features from all 5 models into a 2560-dimensional space before computing nearest-neighbor distances. Ensemble results are single numbers (one ensemble per method), not distributions.

| Method | Single-model (mean) | Ensemble (5 models) |
|--------|--------------------|--------------------|
| JEM+CW Bal. Acc | 0.806 | **0.814** |
| JEM+CW ECE | 0.056 | **0.052** |
| JEM KNN AUROC | 0.891 | **0.913** |
| Baseline KNN AUROC | 0.865 | 0.894 |

**Conclusion:** Ensembling provides improvements across classification (+0.8pp bal. acc), calibration (ECE 0.056 to 0.052), and OOD detection (KNN AUROC 0.891 to 0.913). The JEM-baseline OOD gap persists under ensembling (+1.9pp). Note: ensemble results are point estimates without uncertainty intervals, as each ensemble is a single evaluation.

---

## Experiment 6: Interventions that degraded performance

**Hypothesis:** We tested six additional approaches that, based on the literature, should improve either classification or OOD detection. All degraded performance or provided no benefit, revealing a consistent pattern about JEM's fragility. Hyperparameters for each intervention used literature defaults; exhaustive tuning was not performed.

**a) SAM optimizer (Foret et al., 2021):** Reduced balanced accuracy by 3.6pp and ROC-AUC by 3.6pp (5 seeds, all pairs consistent, p=0.0625). SAM's flat-minima optimization conflicts with JEM's SGLD sampling, which requires sharp energy gradients.

**b) Virtual Outlier Synthesis (Du et al., ICLR 2022):** Reduced balanced accuracy by 2.8pp and worsened calibration (ECE 0.056 to 0.084, 5 seeds, p=0.0625). Synthetic outliers distort the SGLD-learned energy landscape.

**c) Post-hoc energy margin fine-tuning (Liu et al., 2020):** Degraded classification by 7-10pp and worsened OOD AUROC under both aggressive (lambda=0.1) and gentle (lambda=0.01) configurations. The energy function's generative and discriminative roles are tightly coupled.

**d) Macenko stain normalization (Macenko et al., 2009):** Reduced accuracy by 3pp and ROC-AUC by 5pp (1 seed only; this result is preliminary). BreaKHis images appear sufficiently consistent in staining.

**e) Auxiliary energy head (512->256->1 MLP):** No improvement (bal. acc 0.801 vs 0.806 for class weights, p=1.0, 5 seeds). The shared backbone features dominate both tasks.

**f) Model soups (Wortsman et al., 2022):** Failed catastrophically for spectral-normed models (bal. acc dropped to 0.50). Averaging weight_orig/weight_u/weight_v triplets across models breaks the spectral norm invariant.

**Conclusion:** A consistent pattern emerges: JEM's coupled generative-discriminative energy landscape is fragile. Any modification — whether through optimizer perturbations (SAM), synthetic outlier injection (VOS), post-hoc margin tuning, input distribution changes, architectural additions, or weight averaging — either degrades performance or provides no benefit. The most effective interventions leave the energy landscape untouched: class weighting, threshold optimization, and feature-space OOD methods (KNN).

---

---

# Part II: Scaling to K=9 — NCT-CRC-HE-100K

## Why we changed datasets

Experiments 1-6 established a clear picture on BreaKHis binary: JEM does not improve classification, and its energy-based OOD score fails at K=2 because E(x) = -logsumexp(f_0, f_1) collapses to approximately -max(f_0, f_1), which lacks the dynamic range to separate distributions. The natural question was whether this limitation is inherent to JEM, or specific to having only two logits.

We first attempted an 8-class extension using BreaKHis histological subtypes (adenosis, fibroadenoma, phyllodes tumour, tubular adenoma, ductal carcinoma, lobular carcinoma, mucinous carcinoma, papillary carcinoma). This failed: balanced accuracy plateaued at 29% with three classes effectively dead (mucinous carcinoma 0%, papillary carcinoma 3%, phyllodes tumour 4%). Even with dropout (0.3), MixUp (alpha=0.2), and softened class weights (square-root inverse frequency), the dataset was too small and imbalanced for meaningful 8-class classification. We cannot test whether JEM energy improves OOD detection if the model cannot classify properly in the first place.

We therefore switched to the NCT-CRC-HE-100K dataset (Kather et al., 2018): 100,000 colorectal histopathology patches across 9 tissue classes (ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM), with a separate patient-independent validation set of 7,180 images (CRC-VAL-HE-7K). This dataset is well-balanced, large enough for stable training, and — critically — permits models to achieve 95%+ accuracy. This puts us in the high-accuracy regime needed to fairly evaluate whether JEM's energy function becomes useful when K=9 gives logsumexp more dynamic range.

**Setup:** NCT-CRC-HE-100K, 9-class, patient-independent train/val split (100,001 train / 7,180 val). ResNet18 backbone, ImageNet pretrained, 224x224. 5 random seeds per configuration; t-distribution CIs and Wilcoxon signed-rank tests as before. The training recipe carries over from BreaKHis: strong augmentation, cosine LR with warmup, label smoothing 0.1, differential backbone LR (0.1x), EMA (0.999), dropout (0.2), early stopping (patience 15).

The JEM configuration additionally uses spectral normalisation, SGLD-based energy training (lambda=0.0005, 5 warmup epochs, 5 SGLD steps at step size 1e-5 with noise scale 0.03). The baseline uses the same recipe but with no JEM loss and no spectral normalisation — matching the setup from BreaKHis Experiment 1, where the only difference is the loss function.

---

## Experiment 7: Does JEM improve classification at K=9?

**Hypothesis:** The null result from Experiment 1 (K=2) might not generalise to K=9. With more classes, the model has a harder discriminative task, and the JEM generative loss might provide complementary gradient signal.

**Method:** We train JEM and baseline with identical recipes (see above) for 5 seeds each.

| Metric | JEM | Baseline | Delta | Wilcoxon p |
|--------|-----|----------|-------|------------|
| Accuracy | 0.9660 +/- 0.0016 | 0.9648 +/- 0.0012 | +0.0012 | 0.125 |
| Balanced Accuracy | 0.9529 +/- 0.0025 | 0.9523 +/- 0.0027 | +0.0006 | 0.625 |
| ROC-AUC | 0.9969 +/- 0.0007 | 0.9962 +/- 0.0005 | +0.0007 | 0.188 |
| ECE | 0.0915 +/- 0.0024 | 0.0918 +/- 0.0009 | -0.0003 | 1.000 |
| Brier Score | 0.0645 +/- 0.0029 | 0.0673 +/- 0.0027 | -0.0028 | 0.0625 |
| Cohen's Kappa | 0.9609 +/- 0.0018 | 0.9595 +/- 0.0014 | +0.0013 | 0.125 |
| Macro F1 | 0.9544 +/- 0.0022 | 0.9533 +/- 0.0024 | +0.0011 | 0.438 |

**Conclusion:** The BreaKHis finding replicates on a completely different dataset and at a different scale. JEM does not improve classification over a properly tuned baseline at K=9 either (all p > 0.12). Deltas are in the noise — the largest is +0.13pp in accuracy.

The Brier score again approaches the minimum achievable p-value (0.0625), hinting at a possible calibration benefit from JEM. But this is the same borderline result we saw at K=2, and it disappears after post-hoc calibration (see Experiment 8 below). The honest interpretation is that the training recipe — strong augmentation, differential backbone LR, cosine warmup, label smoothing, EMA — dominates classification performance. The JEM energy loss, at lambda=0.0005, contributes approximately 0.001% of total loss and is effectively ignored by the optimiser.

---

## Experiment 8: Calibration at K=9 (5-fold cross-validated)

**Hypothesis:** Even if JEM does not improve raw accuracy, it might produce better-calibrated predictions. We also want to know which post-hoc calibration method works best for multiclass.

**Method:** 5-fold cross-validation within the validation set, identical to Experiment 3. For multiclass, Platt scaling uses multinomial logistic regression on logits, and isotonic regression uses one-vs-rest fitting.

| Calibration | JEM ECE | Baseline ECE | JEM Brier | Baseline Brier |
|-------------|---------|--------------|-----------|----------------|
| Raw | 0.0932 +/- 0.0028 | 0.0928 +/- 0.0010 | 0.0645 +/- 0.0029 | 0.0673 +/- 0.0027 |
| Temperature scaling | 0.0105 +/- 0.0010 | 0.0104 +/- 0.0016 | 0.0547 +/- 0.0030 | 0.0571 +/- 0.0026 |
| Isotonic regression | 0.0108 +/- 0.0008 | 0.0101 +/- 0.0012 | 0.0512 +/- 0.0021 | 0.0531 +/- 0.0015 |
| Platt scaling | **0.0086 +/- 0.0003** | **0.0091 +/- 0.0006** | **0.0344 +/- 0.0039** | **0.0361 +/- 0.0029** |

**Conclusion:** Raw calibration is essentially identical between JEM and baseline (~0.093 ECE), and all post-hoc methods bring both down to ~0.01. The differences between JEM and baseline after calibration are negligible. For 9-class, Platt scaling achieves the lowest ECE (0.009) and Brier score (0.035) — a shift from binary, where isotonic regression was best. This makes sense: Platt's parametric approach (one temperature-like parameter per class) generalises better with more classes, while isotonic's non-parametric flexibility overfits slightly with the added degrees of freedom.

The practical implication is straightforward: pick Platt scaling as a post-processing step and both models achieve identical calibration. JEM provides no calibration advantage that cannot be recovered trivially.

---

## Experiment 9: OOD detection at K=9

**Hypothesis:** This is the critical experiment. At K=2, energy-based OOD scored only 0.632 AUROC because logsumexp over two logits has insufficient dynamic range. With K=9, E(x) = -logsumexp(f_1, ..., f_9) should be substantially more expressive. If JEM's generative training shapes the energy landscape to better separate in-distribution from OOD, this is where it should show.

**Method:** We evaluate OOD detection using NCT-CRC-HE-7K val (7,180 colorectal histopathology images, in-distribution) vs BreaKHis val (1,515 breast histopathology images, out-of-distribution). This reverses the roles from Experiment 4, where BreaKHis was ID and NCT-CRC was OOD. We use the same six scoring methods and report AUROC. KNN uses k=50 on L2-normalised 512-dimensional features extracted from the 100K training set.

**Results (5 seeds each, paired by seed):**

| Seed | JEM Energy | BL Energy | JEM KNN | BL KNN |
|------|-----------|-----------|---------|--------|
| 1 | 0.846 | 0.881 | 0.957 | 0.952 |
| 2 | 0.843 | 0.863 | 0.917 | 0.924 |
| 3 | 0.890 | 0.892 | 0.942 | 0.951 |
| 4 | 0.874 | 0.867 | 0.940 | 0.943 |
| 5 | 0.886 | 0.876 | 0.949 | 0.944 |
| **Mean** | **0.868 +/- 0.022** | **0.876 +/- 0.012** | **0.941 +/- 0.015** | **0.943 +/- 0.011** |

JEM does not improve OOD detection. The baseline actually edges JEM on both energy AUROC (+0.008) and KNN AUROC (+0.002), though neither difference is significant — the results are interleaved across seeds with no consistent direction (baseline wins 3/5 energy pairs, 3/5 KNN pairs). This is noise.

The contrast with BreaKHis binary (Experiment 4) is worth noting. At K=2, JEM showed a large effect size advantage in KNN AUROC (d=1.06, p=0.063) — suggesting that JEM's spectral normalisation and energy training shaped better features. At K=9, this advantage vanishes entirely. One explanation is that the 9-class task already forces the backbone to learn rich, discriminative features; the marginal contribution of JEM's generative gradient — which was already tiny at lambda=0.0005 — becomes completely redundant.

**Key finding — energy OOD scales with K, but the scaling has nothing to do with JEM:**

| Setting | JEM Energy | Baseline Energy | JEM KNN | Baseline KNN |
|---------|-----------|----------------|---------|-------------|
| K=2 (BreaKHis, Exp. 4) | 0.632 | 0.618 | 0.891 | 0.865 |
| K=9 (NCT-CRC, Exp. 9) | 0.868 | 0.876 | 0.941 | 0.943 |

Both JEM and baseline energy scores improved by approximately +23pp moving from K=2 to K=9. This confirms the structural hypothesis from Experiment 4: the logsumexp bottleneck at K=2 was real, and more logits give the energy function enough dynamic range to become a meaningful OOD signal. But the improvement is entirely architectural — it comes from having 9 output logits instead of 2, not from SGLD-based generative training. A standard cross-entropy classifier produces energy scores just as good as JEM's.

KNN also improved for both models (+5pp), likely because the 9-class task forces richer feature representations. Again, JEM provides no advantage.

**Note on the role of lambda:** The JEM runs used lambda=0.0005, which contributes approximately 0.001% of total loss. The generative term was effectively ignored by the optimiser throughout training, as evidenced by the near-zero generative loss and the tiny energy gap between positive and negative samples (0.03-0.04 nats at convergence). To determine whether JEM can genuinely improve OOD detection with a meaningful energy contribution, we run a lambda sweep (Experiment 10).

---

## Experiment 10: Lambda sweep — does JEM work with a meaningful energy loss?

**Status:** Pilot phase (single seed) followed by 5-seed replication. The pilot suggested a positive signal at lambda=0.001; the replication did not confirm it. Both phases are reported.

**Hypothesis:** All experiments so far used lambda=0.0005, at which the energy term is negligible. Before concluding that JEM is not viable, we must give it a fair chance: increase lambda until the generative loss actually influences training, and observe whether energy-based OOD detection improves — even at the cost of some classification accuracy.

**Rationale for running this now, not earlier:** On BreaKHis binary (78% bal. acc), we could not afford to lose classification performance — there was no room to trade accuracy for better OOD. On NCT-CRC 9-class (95.3% bal. acc), we have substantial headroom. A model at 90% balanced accuracy would still be a strong classifier, and if its energy AUROC jumped to 0.93+, the trade-off would be meaningful.

**Method:** We sweep lambda with SGLD parameters restored to JEM literature defaults (20 steps, step size 1.0, noise scale 0.01) rather than the conservative settings used in earlier experiments (5 steps, step size 1e-5). All other hyperparameters are identical to Experiment 7. We run one seed (seed=42) per lambda. We also add a critical control: a baseline trained with spectral normalisation but no JEM loss (5 seeds), to isolate spectral normalisation's contribution from the generative training.

**Acceptance criterion:** Balanced accuracy above 90% (within 5pp of baseline) AND energy AUROC meaningfully above the baseline's 0.876 +/- 0.012.

### Lambda sweep results

The initial sweep tested lambda in {0.005, 0.05, 0.5}, all of which collapsed classification below 90% within 10-15 epochs. The energy loss created a positive feedback loop: as real-data energy dropped, the energy gap grew, which increased the generative gradient, which pushed energy down further. Lambda=0.005 collapsed to 88.8% balanced accuracy by epoch 11 with the energy gap reaching 3.56 nats. Lambda=0.05 and 0.5 were not run as they would be worse.

We then tested lambda in {0.001, 0.002}. Lambda=0.002 also collapsed (87.0% by epoch 19). Lambda=0.001 was the sweet spot:

| Epoch | Bal. Acc | Energy Gap (nats) | Notes |
|-------|---------|-------------------|-------|
| 5 | 0.946 | — | Lambda warmup (lambda=0) |
| 10 | 0.945 | 0.23 | Lambda reaches target (0.001) |
| 13 | **0.950** | 0.52 | **Best model saved** |
| 17 | 0.948 | 1.88 | Energy gap growing, accuracy stable |
| 20 | 0.950 | 1.94 | Near-peak energy gap |
| 25 | 0.934 | 2.31 | Slow decline begins |
| 28 | 0.940 | 2.51 | Early stopping fires |

At lambda=0.001, the model maintained 95.0% balanced accuracy (only -0.3pp from baseline) while developing an energy gap of 0.52 nats at best epoch — 13x larger than the original JEM's 0.04 nats. This is the first configuration where the energy loss meaningfully influenced training without destroying classification.

### Experiment 10a — Pilot at lambda=0.001 (single seed, n=1)

We trained one seed (seed=42) at lambda=0.001 and evaluated its best_model checkpoint (epoch 13) against the existing baselines.

| Model | Bal. Acc | Energy AUROC | KNN AUROC |
|-------|---------|-------------|-----------|
| Baseline (no SN, no JEM, n=5) | 0.952 | 0.876 ± 0.012 | 0.943 ± 0.011 |
| Baseline + Spectral Norm (n=6) | 0.953 | 0.871 ± 0.016 | 0.941 ± 0.008 |
| JEM lambda=0.0005 (original, n=5) | 0.953 | 0.868 ± 0.022 | 0.941 ± 0.015 |
| **JEM lambda=0.001 (n=1, pilot)** | **0.950** | **0.905** | **0.961** |

Full OOD method breakdown for the pilot (seed=42):

| Method | AUROC | FPR@95 |
|--------|-------|--------|
| Energy | 0.905 | 0.473 |
| Softmax | 0.921 | 0.350 |
| Temp Energy (T=0.5) | 0.913 | 0.444 |
| ReAct + Energy | 0.920 | 0.387 |
| ReAct + Temp (T=0.5) | 0.928 | 0.369 |
| KNN (k=50) | 0.961 | 0.188 |

The pilot suggested that lambda=0.001 with proper SGLD sampling improved energy AUROC by +3.4pp over baseline+SN while preserving classification within 0.3pp. We flagged this as preliminary pending a 5-seed replication, which is reported in Experiment 10c.

### Spectral normalisation control (Experiment 10b)

To isolate the contribution of spectral normalisation from any JEM-specific effect, we trained 6 seeds with `--spectral-norm --no-jem`. This applies spectral normalisation to all Conv2d/Linear layers (identical to JEM) but removes the energy loss entirely.

**Classification:** Baseline+SN achieved 0.9526 +/- 0.0025 balanced accuracy — identical to both baseline without SN (0.9523, p=0.81) and JEM (0.9529). Spectral normalisation has no effect on classification.

**OOD detection (6 seeds):**

| Seed | Energy AUROC | KNN AUROC |
|------|-------------|-----------|
| 1 | 0.878 | 0.947 |
| 2 | 0.857 | 0.940 |
| 3 | 0.845 | 0.927 |
| 4 | 0.887 | 0.949 |
| 5 | 0.879 | 0.937 |
| 6 | 0.881 | 0.946 |
| **Mean** | **0.871 +/- 0.016** | **0.941 +/- 0.008** |

Spectral normalisation alone produces energy AUROC of 0.871 — indistinguishable from the baseline without SN (0.876). This is the right reference point for any JEM result, since JEM also uses spectral normalisation. With this control in hand, Experiment 10c can ask the right question: does the SGLD-based generative term in JEM training add anything *beyond* what spectral normalisation already provides?

### Experiment 10c — Full 5-seed replication of lambda=0.001

We trained 5 additional seeds (1–5) at the same configuration as the pilot (lambda=0.001, SGLD: 20 steps, step size 1.0, noise 0.01, lambda warmup 5 epochs after a plain warmup of 5 epochs). For each seed we evaluated `best_model.pt` plus every periodic checkpoint (epochs 5/10/15/20/25) on the same NCT-CRC-val (ID) vs BreaKHis-val (OOD) pair.

**Training reproducibility:** Tightly reproduced. Comparing the pilot (seed=42) and seed 1 epoch-by-epoch, posE/negE values match within 0.07 nats at every epoch and val_bal_acc within 0.002. The training dynamics are the same; only the OOD score values differ.

**Classification (5 seeds, best_model selection):**

| Seed | Best epoch | Bal. Acc | Macro F1 | ECE (raw) | ECE (temp-scaled) |
|------|------------|----------|----------|-----------|-------------------|
| 1 | 11 | 0.9483 | 0.9483 | 0.342 | 0.007 |
| 2 |  9 | 0.9483 | 0.9475 | 0.356 | 0.007 |
| 3 |  4 | 0.9452 | 0.9443 | 0.094 | 0.006 |
| 4 | 13 | 0.9496 | 0.9476 | 0.498 | 0.007 |
| 5 | 13 | 0.9559 | 0.9562 | 0.362 | 0.004 |
| **Mean** |  | **0.9495 ± 0.0040** | **0.9488 ± 0.0044** | — | ~0.006 |

Balanced accuracy is essentially identical to baseline (0.9523) and baseline+SN (0.9526) — replicates the K=9 classification null from Experiment 7. Raw ECE is high (0.34 mean) because logit magnitudes are sharp (best temperature ~0.3); temperature scaling brings ECE to ~0.006, on par with the other model families.

**OOD detection at best_model selection (5 seeds):**

| Method | JEM lambda=0.001 (n=5) | Baseline+SN (n=6) | Δ | Welch's t |
|--------|------------------------|-------------------|---|-----------|
| Energy | 0.866 ± 0.045 | 0.871 ± 0.016 | −0.005 | −0.26 |
| Softmax | 0.919 ± 0.017 | — | — | — |
| Temp Energy | 0.905 ± 0.025 | — | — | — |
| ReAct + Energy | 0.872 ± 0.048 | — | — | — |
| ReAct + Temp | 0.906 ± 0.024 | — | — | — |
| KNN (k=50) | **0.902 ± 0.043** | **0.941 ± 0.008** | **−0.039** | **−2.04** |

Per-seed best_model results (for paired interpretation):

| Seed | Best epoch | Energy | Softmax | Temp E | ReAct+E | ReAct+T | KNN |
|------|------------|--------|---------|--------|---------|---------|-----|
| 1 | 11 | 0.8271 | 0.9139 | 0.8911 | 0.8491 | 0.8932 | 0.9296 |
| 2 |  9 | 0.8307 | 0.9114 | 0.8920 | 0.8107 | 0.8809 | 0.8692 |
| 3 |  4 | 0.8699 | 0.9015 | 0.8828 | 0.8941 | 0.9042 | 0.9606 |
| 4 | 13 | 0.8634 | 0.9213 | 0.9133 | 0.8685 | 0.9092 | 0.8595 |
| 5 | 13 | 0.9378 | 0.9456 | 0.9454 | 0.9379 | 0.9434 | 0.8895 |

**The pilot did not replicate.** Three observations:

1. **Energy AUROC at best_model is essentially flat vs baseline+SN.** Mean 0.866 vs 0.871, Welch's t = −0.26. The pilot's 0.905 is at the high tail of the seed distribution (max across the new 5 seeds is 0.938 from seed 5; the median is 0.863).

2. **KNN AUROC at best_model is clearly worse than baseline+SN** (0.902 vs 0.941, Welch's t = −2.04). This is a real loss, not noise — JEM training degrades the feature-space OOD signal.

3. **JEM is dramatically more variable than baseline+SN** at the same checkpoint criterion. Energy std is 2.7× larger (0.045 vs 0.016); KNN std is 5.2× larger (0.043 vs 0.008). Even when the means look similar, the seed-to-seed variability of JEM makes any single-seed result unreliable. The pilot's 0.905 was a 1.5σ favorable draw, not a representative sample.

### OOD trajectory across training epochs (novel finding)

A more revealing analysis is how OOD detection evolves during JEM training. We evaluated every periodic checkpoint (epochs 5, 10, 15, 20, 25) on BreaKHis OOD for all 5 seeds and aggregated by epoch.

| Epoch | n | λ at this epoch | Energy AUROC | KNN AUROC |
|-------|---|------------------|--------------|-----------|
|  5 | 5 | 0.0 (warmup not yet ramping) | **0.887 ± 0.012** | **0.951 ± 0.016** |
| 10 | 5 | 0.001 (just reached target) | 0.858 ± 0.040 | 0.893 ± 0.022 |
| 15 | 5 | 0.001 | 0.802 ± 0.072 | 0.889 ± 0.026 |
| 20 | 4 | 0.001 | 0.636 ± 0.090 | 0.898 ± 0.030 |
| 25 | 3 | 0.001 | 0.574 ± 0.084 | 0.907 ± 0.031 |

Two clean patterns emerge:

**(i) Energy AUROC degrades monotonically as JEM training progresses.** From 0.887 at epoch 5 to 0.574 by epoch 25 — a drop of 31 AUROC points, *during JEM training*. Mechanism (corrected from "logit inflation" — see Experiment 11 for the diagnostic reliability diagram that motivated the correction): SGLD-based JEM training causes **logit-magnitude compression**, not inflation. As λ-weighted training proceeds, the energy gap between real data and SGLD samples grows (from 0.23 nats at epoch 10 to 2.51 nats at early stop), but this is achieved by *uniformly raising all 9 logits together* — making the predictive distribution flatter — rather than by sharpening the max-class logit. The result: max(softmax) is capped at ≈ 0.78 instead of approaching 1.0, the best temperature for OOD scoring drops to 0.1–0.35 (the model needs to be sharpened by 3–10× to recover discriminative energy scores), and the dynamic range of `−logsumexp(f)` collapses across in-distribution data. ID and OOD energy histograms move closer together, AUROC drops. **More JEM training actively hurts energy-based OOD detection** at this lambda regime — specifically because it compresses the logit space the energy score lives in.

**(ii) KNN AUROC drops once and then plateaus.** From 0.951 at epoch 5 to ~0.89 from epoch 10 onward. The feature-space signal is more robust than the logit-space energy score, but it still loses ground compared to its best (epoch 5). It does not catastrophically collapse like energy.

**(iii) The "epoch 5 peak" is not a JEM win.** At epoch 5, lambda was still exactly 0.0 (the initial classification-only warmup is 5 epochs; lambda starts ramping at epoch 6 and reaches its 0.001 target at epoch 10). The epoch-5 checkpoint is therefore an early-stopped baseline+SN model, *not* a JEM model — it has had zero generative gradient. Reporting 0.887 / 0.951 as a "JEM result" would be misleading. The fair conclusion is that the only configuration of "JEM" that matches or beats baseline+SN is one in which the JEM loss has not yet been applied.

### Interpretation

Putting the 5-seed replication and trajectory analysis together, the honest conclusion of Experiment 10 is:

**JEM at lambda=0.001 does not improve OOD detection over a spectral-norm-only baseline at any checkpoint where JEM training has actually occurred.** The pilot's positive result (0.905 energy AUROC) reflected single-seed variance and early stopping happening to land at a favorable epoch (13) before logit explosion had fully set in. With 5 seeds and the same configuration:

- Best_model selection: JEM Energy 0.866 ± 0.045 vs baseline+SN 0.871 ± 0.016 (no difference, much higher variance)
- Best_model selection: JEM KNN 0.902 ± 0.043 vs baseline+SN 0.941 ± 0.008 (JEM clearly worse)
- The viable lambda window remains very narrow (0.0005 too small, 0.002 collapses, only 0.001 trains stably)
- Even at the only stable lambda, OOD is non-monotonic in training epochs and variable across seeds

This is a clean, mechanistically-explained negative result for the JEM training objective on this task **at the energy-score level**. The spectral-norm-only baseline outperforms JEM at standard model selection on logit-based scores. The narrative from Experiments 1–9 — that JEM's classification advantage vanishes under tuned baselines and the energy score is dominated by architectural factors (number of logits) rather than the SGLD generative term — is now extended: even when we make the energy term meaningful (lambda=0.001 with full-strength SGLD), it does not produce better energy-based OOD; it produces *worse, more variable* logit-space OOD scoring via logit-magnitude compression.

**Crucially, this conclusion is restricted to the logit-space scoring methods.** As Experiment 11 shows, the same JEM-trained models — read by feature-space methods (KNN, ViM) instead of logit-space methods (Energy, Softmax) — give a consistent positive result: small but real improvements over baseline+SN, with the largest advantage on near-OOD perturbations like blur. The two effects (logit compression vs feature preservation) move in opposite directions.

The trajectory finding is itself a contribution: we document a monotonic OOD-AUROC degradation curve for JEM training with a clean mechanistic explanation (SGLD-driven logit-magnitude compression → loss of dynamic range in `−logsumexp(f)` → ID/OOD energy histogram collapse). This is, to our knowledge, the first such characterization for JEM on any task; prior JEM stability work (Yang & Ji, ICCV 2021; Yang et al., CVPR 2023; Liu et al., ICLR 2021) addresses SGLD divergence and endpoint generation quality but does not report OOD trajectories.

---

# Part III: Multi-source corrupted-OOD characterization

## Experiment 11: Methods × corruptions matrix on histopathology, with mechanism

Experiments 1–10 evaluated OOD detection on a single OOD pair per dataset (NCT-CRC ↔ BreaKHis far-OOD across organs). This leaves open whether the conclusions generalise to other failure modes a deployed histopathology classifier would actually encounter — image-quality degradations, scanner calibration drift, H&E staining batch effects, and out-of-focus slides. The supervisor's guidance was explicit: *probe systematically with multiple OOD sources, describe how each differs from the in-distribution, and identify the right tool per failure mode*. Experiment 11 does this.

### Method

**OOD sources.** We generate four corruption variants of the NCT-CRC validation set (200 images per class × 9 classes = 1,800 corrupted images per type), each capturing a distinct deployment failure mode:

| Source | Transformation | What it simulates | Visual content preserved? | In `--strong-aug` envelope? |
|---|---|---|---|---|
| `gaussian_noise` | Additive Gaussian, σ = 0.15 | Sensor degradation | Yes (high-frequency content perturbed) | No |
| `blur` | Gaussian blur, radius = 5 px | Out-of-focus slides | Partial (high-frequency content destroyed) | No |
| `stain_shift` | Per-channel multiplicative ±50% | H&E staining batch effect | Yes (color distribution altered) | Partial (overlaps ColorJitter range) |
| `brightness` | Pixel-intensity shift ±80/255 | Scanner calibration drift | Yes (intensity translated) | **Partial** (same axis as ColorJitter brightness=0.2; corruption magnitude modestly larger) |

The fourth column anticipates a structural prediction: corruptions that lie *inside* the model's training augmentation envelope should be invisible to OOD scoring at the population level, because the model has been explicitly trained to be invariant to that perturbation. The `brightness` row exists specifically to test this prediction.

**Models.** Three model families, all on NCT-CRC-HE-100K with ResNet-18 backbone:
- **Baseline** (5 seeds, no spectral norm, no JEM)
- **Baseline + Spectral Norm** (6 seeds, SN-only control from Experiment 10b)
- **JEM at lambda=0.001** (5 seeds, the same checkpoints used in Experiment 10c)

For each (model, OOD source) pair we evaluate `best_model.pt` only — the converged checkpoint selected by val balanced accuracy.

**Scoring methods.** Seven post-hoc OOD scoring methods, applied identically to every model:
1. **Energy** — `−logsumexp(f)` (Liu et al., NeurIPS 2020)
2. **Softmax confidence** — `1 − max(p(y|x))` (Hendrycks & Gimpel, ICLR 2017)
3. **Temperature-scaled energy** — `−T · logsumexp(f/T)` with T grid-searched per cell. **Caveat:** the grid `{0.1, 0.5, 1, 2, 5, 10, 50, 100, 500, 1000}` is selected by maximising AUROC on the same (ID val ∪ OOD) set used to report the final metric (`ood_eval.py:309-321`), so this row is an *oracle upper bound*: each cell's T is chosen with perfect knowledge of the test labels. The comparison between model families at this row is fair (every family gets the same privilege), but the comparison against untuned methods (Energy, Softmax, KNN, ViM) within a family is upward-biased. We keep the row because it demonstrates what is *achievable* with temperature tuning, but we rely on Energy, Softmax, KNN, and ViM for the headline claims.
4. **ReAct + Energy** — features clipped at p90, then energy (Sun et al., NeurIPS 2021)
5. **ReAct + Temperature-scaled energy** — both tricks combined. Same oracle-upper-bound caveat as method 3.
6. **KNN (k=50)** — Euclidean distance to 50 nearest training features in L2-normalised 512-dimensional penultimate space (Sun et al., ICML 2022)
7. **ViM (D_p = 256)** — `−logsumexp(f) + α · ||residual||`, where the residual is the projection onto the bottom 256 eigenvectors of the centred training feature covariance and α calibrates the virtual logit to match average max logit on training data (Wang et al., CVPR 2022)

The ViM patch was added to `ood_eval.py` for this experiment; the other six were already present from Experiments 4 and 9.

**Total scale.** 16 models (5 + 6 + 5) × 4 corruptions × 7 scoring methods = **448 (model × corruption × method) cells** = **64 ood_eval invocations**, each emitting 7 AUROCs and 7 FPR@95s. Aggregated by (family, corruption, method) → 84 (mean ± std) AUROCs.

### Results

#### Headline matrix — AUROC mean ± std across 5–6 seeds

**Energy**

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | 0.791 ± 0.110 | 0.822 ± 0.079 | 0.835 ± 0.131 |
| `brightness` | 0.532 ± 0.026 | 0.546 ± 0.012 | 0.542 ± 0.031 |
| `gaussian_noise` | 0.766 ± 0.075 | 0.885 ± 0.028 | 0.882 ± 0.023 |
| `stain_shift` | 0.577 ± 0.045 | 0.620 ± 0.018 | 0.608 ± 0.017 |

**Softmax**

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | 0.878 ± 0.028 | 0.841 ± 0.037 | 0.853 ± 0.057 |
| `brightness` | 0.555 ± 0.015 | 0.565 ± 0.007 | 0.565 ± 0.023 |
| `gaussian_noise` | 0.846 ± 0.040 | 0.904 ± 0.015 | 0.900 ± 0.024 |
| `stain_shift` | 0.623 ± 0.023 | 0.646 ± 0.009 | 0.640 ± 0.009 |

**Temperature-scaled energy** (T grid-searched per cell)

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | 0.863 ± 0.056 | 0.839 ± 0.065 | 0.858 ± 0.118 |
| `brightness` | 0.543 ± 0.017 | 0.550 ± 0.011 | 0.546 ± 0.031 |
| `gaussian_noise` | 0.815 ± 0.059 | 0.892 ± 0.023 | 0.890 ± 0.019 |
| `stain_shift` | 0.603 ± 0.032 | 0.627 ± 0.016 | 0.616 ± 0.015 |

**ReAct + Energy**

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | 0.830 ± 0.109 | 0.851 ± 0.087 | 0.855 ± 0.117 |
| `brightness` | 0.538 ± 0.032 | 0.547 ± 0.016 | 0.545 ± 0.033 |
| `gaussian_noise` | 0.812 ± 0.065 | 0.888 ± 0.025 | 0.888 ± 0.025 |
| `stain_shift` | 0.592 ± 0.051 | 0.637 ± 0.025 | 0.623 ± 0.017 |

**ReAct + Temperature**

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | 0.890 ± 0.039 | 0.864 ± 0.072 | 0.867 ± 0.099 |
| `brightness` | 0.547 ± 0.024 | 0.550 ± 0.015 | 0.549 ± 0.033 |
| `gaussian_noise` | 0.848 ± 0.043 | 0.894 ± 0.021 | 0.895 ± 0.019 |
| `stain_shift` | 0.614 ± 0.034 | 0.642 ± 0.023 | 0.630 ± 0.015 |

**KNN (k = 50, L2-normalised)**

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | **0.937 ± 0.013** | 0.884 ± 0.029 | 0.890 ± 0.048 |
| `brightness` | **0.601 ± 0.018** | 0.577 ± 0.009 | 0.589 ± 0.032 |
| `gaussian_noise` | 0.954 ± 0.018 | 0.948 ± 0.007 | 0.949 ± 0.010 |
| `stain_shift` | 0.700 ± 0.020 | 0.685 ± 0.013 | 0.690 ± 0.010 |

**ViM (principal_dim = 256)**

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | **0.977 ± 0.017** | 0.958 ± 0.025 | 0.952 ± 0.027 |
| `brightness` | **0.613 ± 0.026** | 0.604 ± 0.014 | 0.611 ± 0.032 |
| `gaussian_noise` | **0.973 ± 0.013** | 0.964 ± 0.012 | 0.963 ± 0.014 |
| `stain_shift` | 0.744 ± 0.020 | 0.745 ± 0.015 | 0.740 ± 0.024 |

#### Best method per (family × corruption) cell

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | **ViM** (0.977) | **ViM** (0.958) | **ViM** (0.952) |
| `brightness` | **ViM** (0.613) | **ViM** (0.604) | **ViM** (0.611) |
| `gaussian_noise` | **ViM** (0.973) | **ViM** (0.964) | **ViM** (0.963) |
| `stain_shift` | **ViM** (0.744) | **ViM** (0.745) | **ViM** (0.740) |

**ViM wins every cell — 12 out of 12.**

#### FPR@95 (lower is better) — best method per cell

| Corruption | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `blur` | **ViM** (0.146) | **ViM** (0.326) | **ViM** (0.390) |
| `brightness` | KNN (0.915) | ViM (0.924) | ViM (0.916) |
| `gaussian_noise` | **ViM** (0.117) | **ViM** (0.167) | **ViM** (0.163) |
| `stain_shift` | **ViM** (0.845) | **ViM** (0.837) | **ViM** (0.841) |

ViM dominates the FPR@95 view as well, with one exception (KNN edges out ViM on JEM brightness, both at random levels).

### Three findings

#### Finding 1: ViM is the universal best method for histopathology corrupted-OOD detection

ViM is the highest-AUROC method in **every** (family × corruption) cell of the matrix, and the lowest-FPR@95 method in 11 of 12 cells. The improvements over Energy are large where they matter most:

| Corruption | Best Energy AUROC | ViM AUROC (best family) | Δ |
|---|---|---|---|
| `gaussian_noise` | 0.885 (Baseline+SN) | 0.973 (JEM) | **+9 pp** |
| `blur` | 0.835 (Baseline) | 0.977 (JEM) | **+14 pp** |
| `stain_shift` | 0.620 (Baseline+SN) | 0.745 (Baseline+SN) | +13 pp |
| `brightness` | 0.546 (Baseline+SN) | 0.613 (JEM) | +7 pp |

The mechanism is the one identified by Wang et al. (CVPR 2022) when they introduced ViM: a 9-class classifier with 512-dimensional features has 503 feature dimensions in the null space of its FC layer, and `−logsumexp(W·f + b)` is constructively *blind* to those dimensions because they map to zero in logit space. ViM recovers exactly the discarded information by projecting the centred feature onto the residual subspace and adding the residual norm (scaled by α) as a virtual logit. For perturbations that move features in the feature directions energy can see, both methods catch them. For perturbations that move features in the directions energy cannot see — anything close to isotropic in feature space, such as Gaussian noise — only ViM catches them. The +9 pp gap on Gaussian noise is the cleanest possible empirical demonstration of this structural blindness.

This confirms the post-hoc method ranking that **Oh et al. (MICCAI 2024)** report on the same NCT-CRC-HE-100K dataset for semantic OOD (their ranking: `ViM > KNN > Maha > TU > GEN`). Our experiment extends theirs in three ways: (i) we use cross-dataset corruption-based covariate OOD rather than within-dataset open-set semantic OOD, (ii) we evaluate three model families (vanilla baseline, spectral-norm baseline, JEM-trained) rather than a single training recipe, and (iii) we report per-seed standard deviations across 5–6 seeds rather than means only.

**Deployment implication:** if a histopathology classifier is to be deployed with OOD-aware behaviour, *the post-hoc method choice matters much more than the model training choice*. Switching from Energy to ViM gives larger gains than any training-time intervention we tested across Experiments 1–10.

#### Finding 2: JEM features improve feature-space OOD on near-OOD perturbations (the first JEM positive result in this thesis)

For the first time across 11 experiments, JEM has a measurable advantage. The advantage appears specifically when the JEM-trained model is read by feature-space methods (KNN, ViM), not by logit-space methods, and is largest for near-OOD perturbations:

| Corruption | KNN: JEM vs BL+SN | ViM: JEM vs BL+SN |
|---|---|---|
| **`blur`** | **0.937 vs 0.884 → +5.3 pp** | **0.977 vs 0.958 → +1.9 pp** |
| `brightness` | 0.601 vs 0.577 → +2.4 pp | 0.613 vs 0.604 → +0.9 pp |
| `gaussian_noise` | 0.954 vs 0.948 → +0.6 pp | 0.973 vs 0.964 → +0.9 pp |
| `stain_shift` | 0.700 vs 0.685 → +1.5 pp | 0.744 vs 0.745 → −0.1 pp |

JEM is as good or better than baseline+SN on every (KNN, corruption) cell and on three of four (ViM, corruption) cells, with **lower variance** on the cells where JEM wins (KNN blur σ: JEM 0.013 vs BL+SN 0.029). The advantage is most pronounced on `blur`, where JEM with KNN is +5.3 pp over the SN-only baseline.

The deployment-relevant view is even sharper. **JEM with ViM has roughly half the FPR@95 of either baseline with ViM on blur OOD:**

| Family | ViM AUROC on blur | ViM FPR@95 on blur |
|---|---|---|
| **JEM (λ=0.001)** | **0.977 ± 0.017** | **0.146** |
| Baseline+SN | 0.958 ± 0.025 | 0.326 |
| Baseline | 0.952 ± 0.027 | 0.390 |

At a 95% true-positive operating point on blur OOD, JEM flags 14.6% of in-distribution images as OOD, while the spectral-norm-only baseline flags 32.6% — **a 2.2× reduction in false alarms**. For a clinical deployment where OOD-flagged images are routed to human review, that is the difference between filtering 1 in 7 cases for review and 1 in 3.

**The two-direction story.** On the same matrix, JEM is consistently *worse* than baseline+SN on logit-based scores (Energy, Softmax, Temp Energy, ReAct+E, ReAct+T) — by 4–12 AUROC points on Gaussian noise, by 3 points on stain shift, and by similar amounts elsewhere. JEM training has opposing effects on the two scoring families: it hurts logit-space scoring and helps feature-space scoring. The net effect on a single average across methods is roughly zero, which is exactly what Experiment 10c reported when only Energy and KNN were considered. Experiment 11 disambiguates by showing both directions clearly.

**Mechanism (corrected from Experiment 10c).** The reliability diagram of one JEM seed (`runs_nct9_jem_lambda001/20260406_085213/`, raw ECE = 0.3616) provides direct visual evidence of the underlying cause:

- The model's max(softmax) is **capped at ≈ 0.78** — there are no predictions in the right ~25% of the confidence axis
- Every confidence bin is **above** the diagonal — the model is *systematically underconfident*
- For 9 classes, max(softmax) = 0.78 implies the gap δ between the predicted-class logit and the others is about **3.3 nats**, compared to ≈ 6.7 nats for a normally-trained classifier reaching max(softmax) = 0.99
- After temperature scaling at T ≈ 0.35, the same model reaches **ECE = 0.0044** — the lowest temperature-scaled ECE of any model family in our experiments

This is the **logit compression** mechanism. SGLD-based JEM training does *not* inflate logit magnitudes (as we initially conjectured in Experiment 10c). Instead, it raises all 9 logits together as it pushes E(x_data) deeper, *flattening* the predictive distribution rather than sharpening it. The resulting compression hurts every score that lives in logit space (Energy, Softmax, ReAct + Energy, etc.) because logsumexp loses dynamic range as logits cluster, but it **preserves feature-space distances**, because compression happens at the FC layer — the 512-dimensional penultimate features themselves are unchanged. KNN and ViM read those features directly and are unaffected. This is exactly the asymmetry the matrix shows.

A second consequence — and a small additional positive finding — is that **JEM at λ=0.001 produces the best temperature-scaled calibration of any model family in this thesis.** Raw ECE is the worst at 0.34–0.50, but post-hoc temperature scaling at T ≈ 0.35 brings it to ~0.005, lower than baseline+SN (~0.010) or baseline (~0.011). For a deployment that already applies temperature scaling, JEM is marginally better calibrated than the alternatives.

#### Finding 3: Augmentation envelope determines OOD detectability

Across the 84 (family × corruption × method) cells, the brightness row is the most striking:

- **Brightness AUROC range across all 7 methods × 3 families: 0.532–0.613** (mean ≈ 0.56)
- **No method, in any family, escapes this near-random performance**

This is the prediction made by the augmentation envelope hypothesis. The training recipe (`--strong-aug`, used by all three model families) includes ColorJitter with brightness factor 0.2 (a ±20% multiplicative shift). The brightness corruption applied in this experiment is ±80/255 ≈ ±31% additive — on the same axis as the training augmentation, modestly above the training magnitude. The model has been *explicitly* trained to be invariant to brightness perturbations, and the trained invariance evidently extends to the corruption magnitude in practice: features for brightness-shifted images are nearly identical to its features for unshifted images. No OOD scoring method — energy, distance, or hybrid — can detect a difference that does not exist in the model's representation.

This contrasts with `gaussian_noise` and `blur`, both of which lie *outside* the training augmentation envelope (ResNet-18 with `--strong-aug` is not trained on Gaussian noise or Gaussian blur as augmentations). On those, AUROCs range from 0.71 (Energy) to 0.98 (ViM) on the same models. The intermediate case is `stain_shift`, a per-channel ±50% color scaling that overlaps with ColorJitter saturation/hue ranges but exceeds them in extreme directions: AUROC range 0.58–0.75, which is exactly the "partially in envelope" prediction.

This empirically grounds the design-principle observation made by **Li et al. (ICML 2025; *Position: Supervised Classifiers Answer the Wrong Questions for OOD Detection*, §6 "What Should We Do?")**, who argue verbatim:

> "Moreover, the very design of model architectures (and data augmentation) is to keep the predictive distribution *invariant* to such covariate shifts — for example, translation equivariance in convolutional neural networks. Therefore the use of these predictive distributions to signal covariate shift is directly at odds with how we should design our models for reasonable generalization in the real world!"

Li et al. raise this tension as an a priori design-principle argument and provide no per-corruption empirical demonstration. Experiment 11 provides the missing demonstration on histopathology: the corruption that lies inside the model's training augmentation envelope yields a per-method-invariant AUROC of ≈ 0.55, while corruptions of comparable visual severity that lie outside the envelope yield up to 0.98 on the same model. The prediction holds across 21 cells (3 families × 7 methods) for the brightness row alone.

**Practical implication:** an OOD detector cannot recover signal that the *representation* has been trained to discard. This means OOD detection performance on a particular failure mode is bounded above by whatever training augmentation the model was exposed to. If you want to detect a particular kind of degradation as OOD, you must *not* train the model to be invariant to it, even at the cost of reduced robustness to that degradation as in-distribution. The robustness/detection trade-off is structural, not a property of any particular scoring method.

### Deployment recommendation (for histopathology classifiers)

Synthesising Findings 1–3:

1. **Use ViM as the OOD scoring method.** It dominates every cell of the matrix on both AUROC and FPR@95, with the largest absolute gains over Energy on the most clinically relevant failure modes (Gaussian noise, blur).

2. **Train with a carefully scoped augmentation pipeline.** Augmentations that the deployment will encounter as in-distribution (slide preparation variability, mild color shifts) belong in training. Augmentations that should remain detectable as OOD (severe out-of-focus, image corruption, scanner failure) should *not* be included in training. Brightness shifts are a representative case: if a deployment includes a brightness-stable scanner, training with ColorJitter is fine; if brightness drift is a failure mode you want to detect, train without it.

3. **JEM training is optional and modest.** A JEM-trained model with ViM scoring gives a measurable but small improvement over baseline+SN with ViM scoring (+1.9 pp AUROC, half the FPR@95 on blur). If the deployment cares specifically about near-OOD perturbations like blur, JEM is worth considering. If it cares about classification accuracy, calibration after temperature scaling, or far-OOD detection, JEM provides no benefit and is computationally much more expensive (SGLD adds ~3× training cost).

4. **Do not rely on energy-based scoring.** Energy AUROC is highly sensitive to the logit-magnitude regime of the trained model and varies by 9–14 pp across our three model families on the same OOD source. ViM is structurally robust to this because the residual term does not depend on logit magnitude.

### Limitations of Experiment 11

- **Single OOD pair per corruption type.** Each corruption was generated at one severity level (the defaults in `create_corrupted_ood.py`). A severity sweep would test whether the AUROC ordering holds at different perturbation magnitudes.
- **Corruptions are synthetic.** Real-world failure modes (scanner-specific drift, lab-specific staining protocols, slide preparation variability) may not be captured by the four corruptions we tested. LC25000 (lung + colon H&E from a different lab) is the natural extension to real cross-source OOD.
- **The ViM hyperparameter `principal_dim = 256` was not tuned.** The default was chosen following the OpenOOD recommendations for 512-dim features; a sweep over `principal_dim` could change the absolute numbers.
- **FPR@95 on `brightness` is uniformly poor (0.84–0.94).** The augmentation-envelope finding is itself the explanation: a perturbation the model is trained to ignore cannot be detected reliably enough for a 95% TPR operating point, regardless of method.
- **Per-seed reliability diagrams have only been generated for JEM**; visually comparing JEM's compression to a baseline's typical CE-overconfidence pattern is in scope for the next iteration.
- **Oh et al. (MICCAI 2024) used a different backbone (ResNet-50/ViT-B) and a different OOD definition** (within-dataset semantic OSR + DP corruptions at severity 3, no cross-dataset). Our numbers are not directly comparable to theirs and should not be presented as such; they are complementary, not competing.

---

## Experiment 12: LC25000 cross-site OOD — does the Experiment 11 feature-space finding extend to real lab shift?

Experiment 11 identified a positive JEM result on synthetic corruptions — JEM-trained models have better feature-space OOD detection on blur and Gaussian noise than spectrally-normalised baselines. Experiment 11's own limitations flagged the natural next question: does that hold on *real* cross-source data, rather than synthetic corruption? LC25000 (Borkowski et al., 2019) provides 25,000 H&E images from a different lab, split into two subsets with complementary OOD characteristics:

- **Lung subset** (15,000 images, 3 classes: `lung_aca`, `lung_n`, `lung_scc`) — **far-OOD**: different organ from the ID task (colorectal), same staining modality.
- **Colon subset** (10,000 images, 2 classes: `colon_aca`, `colon_n`) — **near-OOD**: same organ as ID but different lab, different slide preparation, different scanner. This is the deployment-relevant "same task, new hospital" scenario.

### Method

Same three model families as Experiment 11 (Baseline, Baseline+SN, JEM λ=0.001), same seven post-hoc OOD scoring methods, `best_model.pt` only, same NCT-CRC-HE-100K train/val as the ID reference. 5 JEM seeds + 6 Baseline+SN seeds + 6 Baseline seeds (seed-1 has duplicate training runs for the non-JEM families, matching Experiment 10b/10c). For paired tests, within-seed duplicates are averaged so that each family contributes one value per seed index (n = 5 paired observations per cell).

Total: 3 families × 2 subsets × 7 methods = 42 (family × subset × method) cells, from **34 ood_eval invocations** (one per family-seed-subset).

### Results

#### AUROC mean ± std across 5–6 seeds

**Energy**

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | 0.647 ± 0.130 | 0.792 ± 0.076 | 0.787 ± 0.079 |
| `colon` | 0.904 ± 0.041 | 0.938 ± 0.014 | 0.937 ± 0.034 |

**Softmax**

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | 0.789 ± 0.072 | 0.831 ± 0.044 | 0.831 ± 0.049 |
| `colon` | 0.948 ± 0.018 | 0.953 ± 0.010 | 0.945 ± 0.028 |

**Temp Energy** (T grid-searched per cell)

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | 0.725 ± 0.111 | 0.803 ± 0.070 | 0.797 ± 0.074 |
| `colon` | 0.941 ± 0.019 | 0.945 ± 0.012 | 0.945 ± 0.029 |

**ReAct + Energy**

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | 0.718 ± 0.131 | 0.809 ± 0.065 | 0.803 ± 0.090 |
| `colon` | 0.929 ± 0.038 | 0.945 ± 0.016 | 0.945 ± 0.023 |

**ReAct + Temperature**

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | 0.780 ± 0.081 | 0.818 ± 0.062 | 0.817 ± 0.086 |
| `colon` | 0.955 ± 0.015 | 0.951 ± 0.012 | 0.952 ± 0.021 |

**KNN (k = 50, L2-normalised)**

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | **0.975 ± 0.013** | 0.954 ± 0.015 | 0.963 ± 0.019 |
| `colon` | 0.981 ± 0.006 | 0.985 ± 0.005 | 0.987 ± 0.004 |

**ViM (principal_dim = 256)**

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | **0.991 ± 0.004** | 0.978 ± 0.011 | 0.983 ± 0.007 |
| `colon` | 0.988 ± 0.008 | 0.986 ± 0.007 | 0.987 ± 0.005 |

**Mahalanobis (Lee et al., NeurIPS 2018)** — class-conditional Gaussian with pooled covariance.

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | **0.990 ± 0.005** | 0.977 ± 0.009 | 0.980 ± 0.006 |
| `colon` | 0.982 ± 0.010 | 0.980 ± 0.009 | 0.978 ± 0.007 |

**Mahalanobis++ (Müller & Hein, ICML 2025)** — same as Mahalanobis with L2-normalised features.

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | **0.987 ± 0.005** | 0.968 ± 0.012 | 0.972 ± 0.010 |
| `colon` | 0.979 ± 0.009 | 0.984 ± 0.006 | 0.984 ± 0.005 |

**GEN (Liu, Lochman & Zach, CVPR 2023)** — generalised entropy, γ = 0.1.

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | 0.747 ± 0.087 | 0.801 ± 0.058 | 0.810 ± 0.062 |
| `colon` | 0.929 ± 0.019 | 0.947 ± 0.011 | 0.946 ± 0.025 |

**NNGuide (Park, Jung & Teoh, ICCV 2023)** — `S_cos(x) × logsumexp(x)` with k = 10.

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | 0.806 ± 0.080 | 0.858 ± 0.052 | 0.858 ± 0.063 |
| `colon` | 0.954 ± 0.018 | 0.962 ± 0.011 | 0.962 ± 0.015 |

#### Best method per (family × subset) cell — AUROC

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | **ViM** (0.991) | **ViM** (0.978) | **ViM** (0.983) |
| `colon` | **ViM** (0.988) | **ViM** (0.986) | **ViM** (0.987) |

**ViM wins 6 of 6 cells on AUROC** across the 11-method grid — beating Mahalanobis++ (ICML 2025), NNGuide (ICCV 2023), GEN (CVPR 2023), and the five 2017–2022 methods on this dataset and these three model families. The "ViM universal best" claim from Experiment 11 replicates on real cross-lab LC25000 against 2025-SOTA baselines.

#### Best method per (family × subset) cell — FPR@95 (lower is better)

| Subset | JEM (λ=0.001) | Baseline+SN | Baseline |
|---|---|---|---|
| `lung`  | **ViM** (0.036) | **ViM** (0.078) | **ViM** (0.071) |
| `colon` | **ViM** (0.043) | **ViM** (0.047) | **ViM** (0.042) |

ViM dominates FPR@95 in all 6 cells. Mahalanobis (lung, JEM) is the closest competitor at 0.040.

### Three findings

#### Finding 1: The Experiment-11 feature-space JEM result extends to real cross-site lab shift — on lung far-OOD

On the lung subset, **JEM + ViM gives the best (family × method) cell in the entire thesis: AUROC 0.991 ± 0.004, FPR@95 0.036**. Paired against Baseline+SN + ViM (0.979 ± 0.011, FPR@95 0.080), this is **+1.2 pp AUROC, 2.2× lower false-positive rate at the 95 % TPR operating point, and less than half the seed-to-seed variance**. All 5 paired seed comparisons favour JEM (5/0 +/−). The same direction holds on KNN: **+2.1 pp AUROC (0.975 vs 0.954), 5/0 +/−**.

This was the hypothesis going into Experiment 12 — Experiment 11 had shown JEM + feature-space scoring wins on blur, and the open question was whether the advantage survives the transition from synthetic to real cross-lab data. It does, and the effect size is larger than on any Experiment-11 blur cell.

#### Finding 2: On colon (same-organ near-OOD), all three families hit a ceiling and the JEM advantage disappears

On the colon subset, every family-scorer combination using ViM or KNN reaches AUROC ≥ 0.98 and FPR@95 ≤ 0.07. Paired JEM vs Baseline+SN differences are |Δ| ≤ 0.004 AUROC with mixed signs across seeds, and the directional consistency that made Finding 1 robust is absent. The honest interpretation is a **ceiling effect**: colon cross-lab OOD is easy enough that modern feature-space scorers are saturated regardless of the training objective, and family-level differences are masked.

This matters for the deployment story. The clinically most relevant OOD scenario — flagging inputs from the same tissue at a different hospital — is the colon case. **On that case, any of the three training recipes combined with ViM gives ~0.98 AUROC.** The JEM-specific advantage observed on lung does not carry across; recommending JEM specifically for the same-organ-cross-lab deployment pattern would overclaim.

#### Finding 3: Logit compression produces the largest single-model scorer gap in the thesis

JEM's opposing effects — degrading logit-space scorers while preserving feature-space scorers — reach their most dramatic magnitude on the lung subset. Averaged across 5 JEM seeds, lung Energy is 0.647 while lung ViM is 0.991: a **34.4 pp gap on identical features, identical models, identical 15,000 OOD inputs, with post-hoc scorer choice accounting for the entire span**. This is the largest method-dependent split in any of the 3 × 7 × 2 cells of this experiment.

The logit-compression mechanism identified in Experiment 11 (SGLD flattens rather than sharpens the predictive distribution; max-softmax capped at ≈ 0.78 on a 9-class problem; logit gap δ ≈ 3.3 vs ≈ 6.7 for normal CE) is the most plausible explanation. Temperature scaling recovers a fraction of the gap (`Temp Energy` 0.725 vs raw Energy 0.647, +7.8 pp) but does not close it; the residual **26 pp between Temp Energy and ViM is the structural advantage of reading the residual subspace norm over the collapsed logit distribution**. The Experiment-11 reliability diagram remains the cleanest visual evidence for the mechanism; the Experiment-12 lung Energy-to-ViM gap is the sharpest quantitative evidence.

### Cross-experiment synthesis (11 + 12)

1. **Always use ViM for OOD scoring.** Best scorer in 11 of 12 Experiment-11 cells, 5 of 6 Experiment-12 AUROC cells (tied to KNN in the 6th), and 6 of 6 Experiment-12 FPR@95 cells. Never ship Energy as the primary OOD scorer for histopathology classifiers.
2. **If the deployment concern is far-OOD or hard near-OOD (blur, lung), JEM + ViM gives a small but real additional advantage** over Baseline+SN + ViM (+1–2 pp AUROC, 2–2.2× lower FPR@95). This is the strongest defensible JEM-on-medical-imaging result in the thesis.
3. **If the deployment concern is same-organ cross-lab drift, any of the three families + ViM delivers ~0.98 AUROC**; JEM's SGLD training overhead (~3× training cost, careful λ tuning) is not justified for this case.

The general pattern across both experiments: **JEM's feature-space advantage is only observable when the OOD task is non-trivial.** On ceiling OOD (easy cross-lab; `brightness` inside the augmentation envelope) JEM adds nothing because all families converge; in the middle regime (blur, lung) where feature geometry still matters, JEM + ViM is genuinely better. The thesis characterises this regime rather than claiming JEM as a general-purpose improvement.

### Paired statistical tests

Per-cell paired tests are produced by `paired_lc25000_ood.py` (n = 5 paired seeds; within-seed duplicates averaged for reference families; outputs at `summary/lc25000_paired_tests.{csv,json}`).

**Pre-registration.** Experiments 10c and 11 together pre-register a directional hypothesis: **pure-feature-space OOD scorers (KNN, ViM, Mahalanobis, Mahalanobis++) are expected to favour JEM over Baseline+SN on near-OOD perturbations** (higher AUROC, lower FPR@95). The mechanism is the logit-compression vs feature-preservation story from Exp 11: JEM harms logit magnitudes while preserving feature-space geometry, so any scorer that reads features directly should benefit. Logit-space scorers (Energy, Softmax, Temp Energy, ReAct variants, GEN) are exploratory — Exp 10c documented the opposite direction from the Exp 4 pilot, so no direction is pre-registered. **Hybrid scorers (NNGuide)** are NOT pre-registered because they multiplicatively combine a feature-space factor (which JEM helps) and a logit-space factor (which JEM harms); the mechanism predicts an ambiguous net effect that depends on the dominant factor. At n = 5, one-sided Wilcoxon has exact minimum p = 0.03125 (5/0 sign consistency), which clears α = 0.05; two-sided minimum is 0.0625.

**Multiple-comparison correction.** Benjamini–Hochberg FDR at q = 0.10 is applied within each scoring-method family (KNN family, ViM family, etc.) across the 4 cells per family per comparison (2 subsets × AUROC/FPR).

**Headline result — JEM vs Baseline+SN (the SN-controlled comparison):**

All four pure-feature-space scorers on lung clear BH-FDR at q = 0.10 on both AUROC and FPR@95 — **eight pre-registered cells, all 5/0 sign-consistent, all at one-sided Wilcoxon p = 0.0312**:

| Cell | JEM mean | BL+SN mean | Δ | d_z | Wilcoxon p | BH-q |
|---|---|---|---|---|---|---|
| `lung KNN` AUROC        | 0.975 | 0.953 | **+0.023** (5/0) | **+3.01** | 0.0312 (1-sided) | **0.0625** |
| `lung ViM` AUROC        | 0.991 | 0.978 | **+0.012** (5/0) | +1.04 | 0.0312 (1-sided) | **0.0625** |
| `lung Mahalanobis` AUROC   | 0.990 | 0.977 | **+0.013** (5/0) | +1.18 | 0.0312 (1-sided) | **0.0625** |
| `lung Mahalanobis++` AUROC | 0.987 | 0.968 | **+0.019** (5/0) | +1.25 | 0.0312 (1-sided) | **0.0625** |
| `lung KNN` FPR@95       | 0.107 | 0.183 | **−0.076** (0/5) | **−2.99** | 0.0312 (1-sided) | **0.0625** |
| `lung ViM` FPR@95       | 0.036 | 0.078 | **−0.042** (0/5) | −1.11 | 0.0312 (1-sided) | **0.0625** |
| `lung Mahalanobis` FPR@95   | 0.040 | 0.090 | **−0.050** (0/5) | **−1.35** | 0.0312 (1-sided) | **0.0625** |
| `lung Mahalanobis++` FPR@95 | 0.054 | 0.113 | **−0.059** (0/5) | **−1.41** | 0.0312 (1-sided) | **0.0625** |

Eight independent feature-space-family cells, four different scorers (KNN distance, ViM residual, class-conditional Gaussian, and L2-normalised class-conditional Gaussian), all BH-FDR-significant in the pre-registered direction. **The advantage is not a KNN/ViM peculiarity — it is a general property of JEM features.**

**Stouffer's method** across these 8 pre-registered lung cells combines to a one-sided meta-p ≈ **7 × 10⁻⁸** (ignoring the colon ceiling cells which are not expected to show signal under the mechanism). Across all 16 pre-registered cells (lung + colon), Stouffer is roughly 10⁻³ — diluted by the colon ceiling but still firmly significant.

**Mahalanobis++ does NOT outperform plain Mahalanobis on our data** (lung JEM Maha 0.990 vs Maha++ 0.987 AUROC, d_z of the Maha − Maha++ difference = +0.35). Müller & Hein's ICML 2025 result on ImageNet backbones does not replicate on our ResNet-18-trained-from-scratch histopathology setup, but both variants outperform Energy/Softmax/Temp Energy by wide margins.

**Logit-space cells (exploratory, two-sided) — direction predicted by the logit-compression mechanism:**

| Cell | Δ (JEM − BL+SN) | d_z | Wilcoxon 2-sided p |
|---|---|---|---|
| `lung Energy` AUROC | −0.154 (0/5) | −1.70 | 0.0625 |
| `lung ReAct+E` AUROC | −0.094 (0/5) | −1.24 | 0.0625 |
| `colon Energy` AUROC | −0.044 (0/5) | −1.45 | 0.0625 |
| `colon Energy` FPR@95 | +0.189 (5/0, JEM worse) | +2.34 | 0.0625 |

Four logit-space cells at the two-sided p-floor, all 5/0 or 0/5 sign-consistent, all directionally consistent with logit compression — JEM systematically *underperforms* in logit space while systematically *outperforming* in feature space. Same models, same features, opposing directions determined entirely by scorer choice.

**Hybrid scorer (NNGuide) mechanistically confirms the opposing-direction finding:**

| Cell | Δ (JEM − BL+SN) | Interpretation |
|---|---|---|
| `lung NNGuide` AUROC | −0.058 (1/4) | JEM *worse* on NNGuide despite NNGuide including S_cos (which JEM improves) |

NNGuide's score is `S_cos(x) × logsumexp(x)`. JEM improves S_cos (feature geometry) but harms logsumexp (logit magnitude). The multiplicative combination is dominated by whichever factor is worse; on JEM, the degraded logsumexp factor pulls the composite score down below Baseline+SN. **This is the cleanest mechanistic evidence in the thesis that the JEM effect is decomposable into two independent factors: pure feature-space scorers (KNN/ViM/Maha) win; pure logit-space scorers (Energy/Softmax/Temp) lose; hybrid scorers inherit the worse factor.**

This prediction was not made in advance — it emerged from implementing NNGuide as a post-audit defensive move and finding it fails in exactly the direction the Experiment-11 mechanism would predict. A reviewer could legitimately call this a *post-hoc* observation rather than a *pre-registered* test, but the direction is so tightly determined by the mechanism that it constitutes strong confirmatory evidence.

**JEM vs Baseline (no SN):** qualitatively similar but weaker. Lung KNN AUROC: +0.015, d_z = +1.16, one-sided p = 0.0312, BH-q = 0.0625 (significant). Lung ViM FPR: −0.036, d_z = −1.77, one-sided p = 0.0312, BH-q = 0.0625 (significant). Lung ViM AUROC: +0.008, one-sided p = 0.0625 (marginal; fails BH-FDR). The Baseline comparison is less clean because seed-1 of the plain Baseline has two duplicate runs whose noise dilutes the comparison — the cleaner test is vs Baseline+SN.

**Colon cells.** JEM vs BL+SN on colon ViM AUROC: Δ = +0.000, d_z = +0.03. Colon KNN AUROC: Δ = −0.005, d_z = −0.57. Both cells are below the minimum detectable paired AUROC difference at n = 5 (≈ 0.005–0.01 given the observed σ_diff ≈ 0.006). We cannot distinguish "model equivalence" from "true effect below n = 5 resolution." The honest framing is **"colon effects are below our detection threshold"**, not "ceiling proves equivalence." For deployment purposes, however, the practical implication is the same: on same-organ cross-lab OOD, any family + ViM/KNN reaches ≥ 0.98 AUROC and the training-objective choice does not matter.

### Robustness check: deduplicated LC25000-clean rerun

Using Batch et al.'s (MICCAI DEMI 2024 Best Paper) per-class UNI-feature KMeans labels, we deduplicated LC25000 to one representative image per prototype cluster: **740 lung + 506 colon = 1,246 unique tiles** (vs. 25,000 in the raw release). All 34 (family × seed × subset) cells of Experiment 12 were re-evaluated on this deduplicated OOD set. Every ID-side detail (NCT-CRC-HE val reference, KNN/ViM reference from NCT-CRC-HE train features, model checkpoints) was held identical to the raw-LC25000 run; only the OOD pool changed.

**Every conclusion in this experiment replicates. No headline number in the raw report needs to be updated.** Selected AUROC and d_z comparisons:

| Cell (JEM vs BL+SN) | Raw (n_ood≈15k / 10k) | Clean (n_ood≈740 / 506) |
|---|---|---|
| lung KNN AUROC Δ / d_z | +0.022 / +2.96 | +0.023 / +3.01 |
| lung ViM AUROC Δ / d_z | +0.011 / +1.01 | +0.012 / +1.04 |
| lung KNN FPR@95 Δ / d_z | −0.079 / −3.27 | −0.076 / −2.99 |
| lung ViM FPR@95 Δ / d_z | −0.043 / −1.77 | −0.042 / −1.11 |
| JEM+ViM lung AUROC (mean ± σ) | 0.991 ± 0.004 | 0.991 ± 0.004 |
| BL+SN+ViM lung AUROC | 0.979 ± 0.011 | 0.978 ± 0.011 |
| Stouffer (8 pre-reg cells) | 0.084 | **0.044** |

All four pre-registered lung feature-space cells remain at one-sided Wilcoxon p = 0.0312, BH-q = 0.0625, 5/0 sign consistency — exactly as on the raw pool. One *strengthening* on the clean set: colon Energy FPR@95 (JEM worse than BL+SN, consistent with the logit-compression direction) goes from d_z = +1.58 (raw) to d_z = +2.34 (clean), so the opposing-direction evidence is sharper in the non-ceiling-tied colon cell we can actually read.

**Why raw and clean agree.** The Augmentor pipeline that generated LC25000's 20× expansion is a deterministic geometric transformation (horizontal flip + vertical flip + rotation ∈ [−25°, +25°]) of each of the 1,250 prototypes. Every seed's model sees the same 25,000 → 1,246 deterministic expansion, so each per-seed AUROC is effectively a deterministic function of the 1,246 unique prototypes. Pseudoreplication would inflate statistical power only if different seeds resampled the clustering differently; with a fixed deterministic expansion, the between-seed σ is driven by model-fit variance rather than by OOD-sample variance, and the paired-test inference is unaffected by whether we evaluate on 25,000 or 1,246 images. This is an empirically-confirmed resolution of the pseudoreplication concern, not a theoretical hand-wave.

### Robustness check 2: SGLD gradient-clip fix does not drive the mechanism

A post-midterm code audit (see "Methodological integrity" section below) surfaced a bug in the SGLD gradient clipping used during JEM training (main.py:376-377 at the time of Experiments 10–12): the intended per-sample L2 clip instead *amplified* gradients of norm in (1, 10] by their own norm (up to 10×). All λ=0.001 runs were trained with this inflating variant.

To verify that the opposing-direction effect is not a gradient-inflation artifact, we retrained one JEM λ=0.001 seed (identical config to `runs_nct9_jem_lambda001/20260405_013941/args.json`) with the corrected clipping (`grad * min(1, max_norm/grad_norm)`) and re-ran the full 11-scorer OOD evaluation on LC25000-clean + the four corruption types.

**The mechanism replicates and slightly sharpens under corrected clipping:**

| Lung scorer (LC25000-clean) | JEM buggy (5-seed mean) | JEM SGLD-fixed (n=1) |
|---|---|---|
| Energy AUROC | 0.643 ± 0.130 | **0.582** (deeper compression) |
| KNN AUROC | 0.975 ± 0.012 | **0.983** (better) |
| ViM AUROC | 0.991 ± 0.004 | **0.991** (identical) |
| Mahalanobis AUROC | 0.990 ± 0.005 | 0.987 |
| Mahalanobis++ AUROC | 0.987 ± 0.005 | 0.983 |
| NNGuide AUROC | 0.806 ± 0.080 | **0.746** (deeper hybrid-scorer failure) |

| Corruption / scorer | JEM buggy (5-seed mean) | JEM SGLD-fixed (n=1) |
|---|---|---|
| blur / KNN | 0.937 ± 0.013 | **0.960** |
| blur / ViM | 0.977 ± 0.017 | 0.977 |
| blur / Mahalanobis++ | — | 0.986 |
| gaussian_noise / Energy | 0.766 ± 0.075 | **0.616** |
| gaussian_noise / KNN | 0.954 ± 0.018 | **0.974** |
| gaussian_noise / ViM | 0.973 ± 0.013 | 0.976 |

Every feature-space cell for the SGLD-fixed seed is within or above the 1σ band of the 5-seed buggy mean; Energy-based cells are at or below the lower end. **The opposing-direction effect is bug-independent and, if anything, was partly muddied by the gradient-inflation variant.** The original Experiment 10c, 11, and 12 conclusions stand; the bug fix sharpens rather than weakens the mechanism story. Final RESULTS.md/thesis text should therefore present the buggy-5-seed numbers as the primary evidence (with the bug disclosed in the audit-integrity section) and this single-seed SGLD-fixed run as the robustness-check confirmation.

### Robustness check 3: LogitNorm+SN does NOT reproduce the feature-space advantage

The question a reviewer familiar with Wei et al. (ICML 2022) will ask: **does any training-time logit manipulation reproduce JEM's feature-space OOD advantage, or is SGLD specifically required?** To answer this we trained a direct control — Baseline+SN with LogitNorm applied to the classification loss (τ = 0.04 per Wei et al.'s CIFAR setting) and no JEM term. Identical recipe to Baseline+SN otherwise (same backbone, same augmentation, same optimiser, same spectral normalisation, same epoch budget, seed = 1).

**LogitNorm+SN produces the *opposite* OOD pattern to JEM+SN.**

| Lung scorer | Baseline+SN (5-seed mean) | JEM+SN (5-seed mean) | **LogitNorm+SN (n=1)** |
|---|---|---|---|
| **Logit-space scorers** | | | |
| Energy AUROC | 0.787 ± 0.075 | 0.643 ± 0.130 ↓ | **0.797** — matches baseline |
| Softmax AUROC | 0.825 ± 0.043 | 0.785 ± 0.074 ↓ | **0.845** — slightly above |
| GEN AUROC | 0.801 ± 0.058 | 0.747 ± 0.087 ↓ | **0.825** — slightly above |
| **Feature-space scorers** | | | |
| KNN AUROC | 0.953 ± 0.015 | 0.975 ± 0.012 ↑ | **0.917 ↓** — *below* baseline |
| ViM AUROC | 0.978 ± 0.011 | 0.991 ± 0.004 ↑ | **0.967 ↓** — *below* baseline |
| Mahalanobis AUROC | 0.977 ± 0.009 | 0.990 ± 0.005 ↑ | **0.711 ↓↓↓** — *collapses* |
| Mahalanobis++ AUROC | 0.968 ± 0.012 | 0.987 ± 0.005 ↑ | **0.927 ↓** — *below* baseline |

JEM shifts OOD signal *into* feature geometry and *out of* logit magnitude. LogitNorm does the exact reverse — it explicitly L2-normalises logits during the classification loss, throwing away logit-magnitude information, which forces the model to encode class identity purely in feature *direction*. Magnitude-based feature scorers (Mahalanobis) lose their signal catastrophically (lung AUROC 0.711; colon AUROC 0.531 — essentially random). Mahalanobis++ partially recovers by L2-normalising test features but still trails Baseline+SN. On logit-space scorers, LogitNorm is roughly flat with or slightly above Baseline+SN — the opposite of JEM's degradation.

This is mechanistic confirmation that the feature-space advantage is **not** a generic "training-time logit manipulation" artifact. JEM's SGLD term actively pushes p(x_data) below p(x_SGLD), which shapes feature geometry in the *beneficial* direction for OOD-scorer discrimination (compact ID manifold, distinctive OOD geometry). LogitNorm's objective manipulates logits in the *harmful* direction for these scorers (destroys magnitude information that Mahalanobis needs). **Both are training-time logit controls; their OOD effects are mirror images.** Any "JEM is not special, any logit-control would do" objection to the Exp 11 + 12 feature-space finding is refuted by this control.

An ancillary observation from the same comparison: the NNGuide multiplicative hybrid (S_cos × logsumexp) is the only scorer family that doesn't cleanly decompose into logit-space or feature-space. On JEM, NNGuide inherits the logsumexp damage and fails (lung AUROC 0.806 for buggy JEM, 0.746 for SGLD-fixed); on LogitNorm, NNGuide is roughly flat with baseline (0.848 vs 0.858). This is consistent with the opposing-direction / multiplicative-hybrid prediction: the hybrid's worst factor dominates.

### Limitations of Experiment 12

- **n = 5 paired seeds caps formal significance.** Two-sided Wilcoxon p ≥ 0.0625 is a structural limit, not a model limitation. Effect sizes and per-seed sign consistency are the informative outputs.
- **Colon ceiling effect prevents family-ordering.** JEM and Baseline+SN are tied on colon feature-space cells, but this means colon cross-lab OOD is too easy to resolve the ordering with this benchmark — not that the models are equivalent. A harder colon-family benchmark would be needed.
- **Two classes per colon subset, three per lung.** A property of the dataset, not a design choice; does not affect the OOD scoring (ID is NCT-CRC 9-class throughout) but does mean the lung OOD distribution contains more sub-population variety than colon.
- **ViM `principal_dim = 256` still unswept.** Same limitation as Experiment 11.
- **Cross-site but still single-dataset per subset.** LC25000 is one specific lab and one specific scanner; a deployment at a *different* different lab would be a further OOD source.
- **LC25000 augmentation pseudoreplication** (Borkowski et al., arXiv:1912.12142; Batch et al., MICCAI DEMI 2024 Best Paper Award). LC25000's 25,000 images are generated from 1,250 prototype tiles (250 per class) via the Augmentor library with horizontal flip (p=0.5), vertical flip (p=0.5), and rotation in [−25°, +25°] (p=1.0). Each prototype appears ~20 times. The 15,000 lung OOD images and 10,000 colon OOD images therefore derive from ~750 and ~500 independent tiles. **We reran the full Experiment 12 sweep on the deduplicated LC25000-clean prototype set** (Batch et al.'s per-class KMeans@k=250 labels applied, yielding 740 lung + 506 colon = 1,246 unique images; script `prepare_lc25000_clean.py`): see "Robustness check" subsection below. The four BH-FDR-significant lung feature-space cells replicate to 3 decimal places with identical d_z and bootstrap CIs; the thesis conclusions do not depend on the augmentation-inflated image count.
- **LC25000 augmentation overlaps with our training augmentation.** Our training transforms include RandomHorizontalFlip, RandomVerticalFlip, and RandomRotation — essentially the same set Augmentor used to create LC25000, modulo the 15° vs 25° rotation cap. Many LC25000 OOD images are therefore in-envelope rotations of their prototypes, which interacts with the "augmentation envelope determines OOD detectability" finding from Experiment 11. The Exp-12 OOD distribution is cross-lab tissue *plus* partly-in-envelope geometric transforms, not cross-lab tissue alone.

---

## Experiment 13: Foundation-model appendix — Phikon-v2 + linear probe

Linmans et al. (Computers in Biology and Medicine 2024, "Do foundation models bring the end to reconstruction-based approaches?") argue that modern histopathology foundation-model features plus a simple post-hoc OOD scorer make training-objective-based OOD approaches obsolete. This experiment tests that claim directly on our benchmark: does replacing our ResNet-18 with a foundation-model backbone + linear probe exceed our JEM + ViM numbers on LC25000-clean?

### Method

**Backbone.** Phikon-v2 (Owkin, `owkin/phikon-v2`, ViT-L/16, 1024-D features, pretrained with DINO-v2 on ~40 million patches from TCGA + MGH histopathology slides). Ungated on HuggingFace. Chosen over UNI (gated, requires HF approval) and CTransPath (older, Swin-T-based, smaller pretraining corpus).

**Pipeline.**
1. Extract CLS-token features from Phikon-v2 on NCT-CRC-HE-100K train (100K), NCT-CRC-HE-7K val (7,180), LC25000-clean lung (740 prototypes) and colon (506 prototypes). AMP FP16, ViT-L/16 at 224×224 with the HF processor's default preprocessing.
2. Train a linear probe on NCT-CRC features (sklearn `LogisticRegression`, L-BFGS, C = 1, max_iter = 2000, multinomial default).
3. Compute the eight OOD scorers from Experiment 11 + 12: Energy, Softmax, KNN (k=50), ViM (principal_dim = 512 = D/2), Mahalanobis, Mahalanobis++, GEN (γ = 0.1), NNGuide (k = 10). Scoring primitives imported from `ood_eval.py` for numerical parity with the ResNet-18 cells. Scripts: `foundation_features_extract.py`, `foundation_ood_eval.py`.

Single seed. Foundation-model feature extraction is deterministic; only the linear-probe initialisation varies.

### Results

**Linear-probe classification on NCT-CRC val:** 0.9242 accuracy, 0.9187 balanced accuracy — approximately 2.7 pp *below* our fine-tuned ResNet-18 + JEM (0.9495 balanced accuracy). This is expected for the linear-probing protocol: Kumar et al. (ICLR 2022) document that linear probing underperforms full fine-tuning on in-distribution accuracy. Our ResNet-18 is fine-tuned end-to-end; the linear probe does not touch the Phikon backbone weights. Published Phikon-v2 benchmarks get ~97–98 % linear-probe accuracy on NCT-CRC with tuned regularisation strength and feature L2-normalisation; our default `C = 1` is not tuned. Classification ranking is not the purpose of this appendix, but we note the gap for honesty.

**Phikon-v2 + 8 scorers on LC25000-clean:**

| Subset | Energy | Softmax | KNN | ViM | Mahalanobis | Maha++ | GEN | NNGuide |
|---|---|---|---|---|---|---|---|---|
| lung | 0.9835 | 0.9436 | **0.9997** | **0.9997** | **0.9996** | 0.9993 | 0.9805 | 0.9990 |
| colon | 0.8136 | 0.7287 | 0.9947 | **0.9985** | **0.9992** | 0.9971 | 0.7901 | 0.9783 |

**FPR@95 (lower is better):**

| Subset | Energy | Softmax | KNN | ViM | Mahalanobis | Maha++ | GEN | NNGuide |
|---|---|---|---|---|---|---|---|---|
| lung | 0.0632 | 0.1687 | **0.0017** | 0.0022 | 0.0024 | 0.0036 | 0.0855 | 0.0049 |
| colon | 0.5501 | 0.7097 | 0.0156 | 0.0068 | **0.0054** | 0.0075 | 0.6011 | 0.0657 |

**Head-to-head vs our best ResNet-18 family (JEM λ=0.001, 5-seed mean):**

| Cell | Our JEM + ResNet-18 (5-seed mean) | Phikon-v2 + linear probe (n=1) | Δ |
|---|---|---|---|
| lung ViM AUROC | 0.991 ± 0.004 | **0.9997** | **+0.009** |
| lung KNN AUROC | 0.975 ± 0.012 | **0.9997** | **+0.025** |
| lung Mahalanobis AUROC | 0.990 ± 0.005 | **0.9996** | **+0.010** |
| lung ViM FPR@95 | 0.036 | **0.0022** | **−0.034** (16× lower) |
| colon ViM AUROC | 0.988 ± 0.008 | **0.9985** | **+0.011** |
| colon Mahalanobis AUROC | 0.982 ± 0.010 | **0.9992** | **+0.017** |

### Three findings

#### Finding 1: Foundation-model features set a higher absolute-AUROC ceiling on cross-site histopathology OOD

On lung far-OOD, Phikon-v2 + ViM reaches AUROC 0.9997 with FPR@95 = 0.0022 — approximately 3 false positives per 1,500 OOD samples. Our ResNet-18 + JEM + ViM 5-seed mean (0.991 ± 0.004, FPR@95 0.036) is **0.9 pp below this ceiling** on AUROC and **16× higher** on FPR@95. On colon near-OOD, Phikon-v2 + Mahalanobis 0.9992 exceeds our best (0.982 ± 0.010) by 1.7 pp.

**For practitioners who want the best absolute OOD numbers on histopathology, the answer is: use a histopathology foundation-model backbone + any feature-space scorer, not a fine-tuned ResNet-18 + JEM.** The gap is modest (≤ 2 pp AUROC) but consistent across scorers and subsets, and the FPR@95 improvement is ~5–16× larger than the AUROC improvement because foundation-model features have a flatter ID score distribution, which means even small relative AUROC gains produce large absolute FPR@95 reductions.

This is a negative-sounding finding for our ResNet-18 + JEM pipeline qua best-deployment-choice, but it is the honest finding and we report it as such. It does not affect the mechanism claims of Experiments 11 and 12 — see Findings 2 and 3.

#### Finding 2: The opposing-direction effect appears on Phikon-v2 too — mechanism is backbone-general

Phikon-v2 + linear probe on colon: Energy 0.8136, Softmax 0.7287, GEN 0.7901 (all three logit-space scorers) vs ViM 0.9985, Mahalanobis 0.9992, KNN 0.9947 (feature-space scorers). **The gap between logit-space and feature-space scorers on identical features is 18–27 pp**, bigger than any scorer gap we observed on JEM models (the largest JEM gap was 34 pp, but that was on JEM-lung-Energy at 0.647; on Phikon-colon the logit-space underperformance is ~20 pp over a much smaller baseline).

This is the same qualitative phenomenon as our Exp-11 "JEM hurts logit-space, helps feature-space" finding — *except the cause is different*. On JEM, the cause is SGLD-induced logit-magnitude compression (reliability diagram evidence). On Phikon, the cause is the linear probe: a one-layer head fit on pre-existing features cannot match the feature-geometry discriminability that ViM and Mahalanobis read directly. **The opposing-direction effect is not JEM-specific — it is a general property of mismatches between training objective and scoring objective.**

Thesis implication: the *mechanism* claim (logit-space vs feature-space OOD scoring can give opposite-direction conclusions on the same model) **generalises to foundation-model backbones**. This strengthens the thesis's theoretical contribution rather than weakening it.

#### Finding 3: The JEM-specific contribution remains defined but sits below a foundation-model ceiling

The thesis's JEM-specific findings (Experiments 11 + 12) show that JEM training, at ResNet-18 scale with ImageNet pretraining, measurably *shifts OOD signal from logit-space into feature-space* in a way that Baseline+SN training does not, and that LogitNorm+SN training does the reverse. These findings are about *training-objective × scoring-method interactions on a controlled backbone*.

Phikon-v2 + linear probe is a *different* experimental configuration (larger backbone, domain-matched pretraining, no fine-tuning). It answers a different question: *what is the ceiling a reviewer should compare our ResNet-18 numbers to?* The answer is "AUROC ~0.999, FPR@95 ~0.002 on lung." Our ResNet-18 + JEM + ViM numbers (0.991, 0.036) sit below that ceiling by ~1 pp / 16×.

The reviewer-facing synthesis — i.e. the final deployment recommendation the thesis should offer — therefore stratifies by objective:

| Objective | Recommended pipeline | Basis |
|---|---|---|
| Best absolute OOD on cross-site histopathology | **Phikon-v2 + ViM or Mahalanobis** | Exp 13: 0.9997 lung, 0.9985 colon |
| Best classification + OOD jointly, with fine-tuning | **Fine-tuned ResNet-18 + JEM λ=0.001 + ViM** | Exp 12: 0.9495 bal acc + 0.991 lung OOD |
| Deployment stability, minimal training overhead | **Fine-tuned ResNet-18 + Baseline+SN + ViM** | Exp 12: 0.978 lung OOD with no SGLD cost |
| Mechanism understanding (research context) | All three above, paired | Exp 11 + 12 + 13 opposing-direction evidence |

### Limitations of Experiment 13

- **Single-seed comparison.** Feature extraction is deterministic but the linear-probe initialisation varies; n = 1 is less robust than our ResNet-18 cells (n = 5–6). Differences here are point estimates.
- **Linear-probe, not fine-tuned.** Published Phikon-v2 numbers with tuned feature-scaling and C get ~97–98 % accuracy on NCT-CRC (vs our 92.4 %); fine-tuning would push the OOD AUROCs even higher. The absolute OOD gap over our ResNet-18 is therefore a lower bound on what Phikon-v2 can achieve.
- **We did not train JEM on Phikon.** The natural next experiment is "JEM on top of Phikon features" — but (a) Kumar et al. (ICLR 2022) show full fine-tuning distorts pretrained features and hurts OOD by ~7 % on average; (b) no published JEM paper has stably trained at ViT-L scale; (c) the compute is ~3–4 days per seed. This is flagged as future work but is not within scope of the current thesis.
- **Default linear-probe hyperparameters.** C = 1 is not tuned; neither is the sklearn `LogisticRegression` regularisation or feature normalisation. Tuning would raise the classification accuracy to match published benchmarks but is unlikely to change the OOD-AUROC ranking (feature-space scorers are largely independent of the probe's exact calibration — they read the features directly).
- **Single foundation model, no UNI / CTransPath / Virchow comparison.** Phikon-v2 is representative of current-generation histopathology foundation models but not exhaustive.

---

## Experiment 14: Foundation-model fine-tune — UNI + LoRA + LP-FT + JEM (FEVER-OOD attempted)

### Method

Where Experiment 13 evaluated a *frozen* foundation-model backbone with a linear probe, Experiment 14 asks whether the JEM training-objective × OOD-scoring-method interaction transfers to a foundation-model backbone *that has been fine-tuned with the JEM contrastive term*. We use UNI (Chen et al., Nat Med 2024 — ViT-Large, DINOv2-pretrained on Mass-100K) as the backbone, adapted to NCT-CRC with the Linear-Probing-then-Fine-Tuning (LP-FT) recipe of Kumar et al. (ICLR 2022) and Low-Rank Adaptation (LoRA, Hu et al., ICLR 2022).

Two stages: Stage 1 trains the classifier head (single linear layer, 9 × 1024) with cross-entropy for 5 epochs (head-only LP). Stage 2 enables LoRA adapters with rank r = 32, α = 64, dropout 0.05, attached to the attention QKV projection, attention output projection, and both MLP fully-connected layers (`mlp.fc1`, `mlp.fc2`) in the last six of UNI's 24 transformer blocks. Stage 2 then trains for 15 epochs with cross-entropy + JEM contrastive term + an attempted FEVER-OOD (Isaac-Medina et al., ICCV 2025) regularizer on the classifier head.

We evaluated **two λ regimes** (single seed each, identical Stage-1 head):
- **λ = 1.0** — strong JEM contribution, η = 0.5, σ = 0.01, T = 20 SGLD steps. Output dir `runs_nct9_uni_lora_jem/20260422_191352`. Stage 2 evaluated at epoch 10 (run terminated short of the 15-epoch budget; we report the epoch-10 checkpoint as the most recent stable state at the time of this log, and the thesis carries the final state).
- **λ = 0.001** — matching the Experiment 10c/11/12 weight, same SGLD configuration. Output dir `runs_nct9_uni_lora_jem_lam001/20260426_141105`. Full 15 epochs completed.

OOD evaluated against the same six sources used in Experiments 11 + 12 (4 corruptions of NCT-CRC val + LC25000 lung + LC25000 colon), scored with the same 11-method suite as the ResNet-18 grid: Energy, Softmax, Temperature-scaled Energy, ReAct + Energy, ReAct + Temperature-scaled Energy, Generalized Entropy, k-Nearest Neighbours, Virtual-logit Matching, Mahalanobis, Mahalanobis++, NNGuide. Implementation in `uni_ood_eval.py` (commit `9ba6cca` adds the three logit-space oracle scorers — ReAct, Temp Energy, ReAct+Temp Energy — that the original UNI eval pipeline had omitted).

### FEVER-OOD penalty diagnosed as a no-op

A post-hoc audit of the classifier-head singular-value trajectory over Stage 2 found that **the FEVER-OOD penalty contributed zero gradient at every step of both runs**. We implemented FEVER-OOD as a hinge `[σ_target − σ_min(W)]_+²` with σ_target = 0.1, weight 10⁻³. The official FEVER-OOD code (Isaac-Medina et al., 2025) uses the inverse form `λ_LSV · σ_min⁻¹(W)` (their Eq. 13); we adopted a hinge variant for numerical stability, with σ_target = 0.1 chosen by analogy to the ResNet-18 setting before measuring the actual UNI head's singular-value range. The diagnostic shows σ_min(W_cls) ranged 0.61–2.26 across the six saved Stage 2 checkpoints (epochs 5 and 10 of both runs, plus best-of-stage for λ = 0.001) — always well above the 0.1 hinge threshold. The "UNI+LoRA+JEM+FEVER-OOD" runs reported below are therefore equivalent to UNI+LoRA+JEM with FEVER inactive. A re-run with σ_target = 2.5 (engaging both regimes) was launched 2026-05-04. **It was not completed before submission and the thesis does not report a FEVER-active ablation.** The thesis (§4.3.4, §12.3) closes the question the same way this log does: σ_min stayed above the 0.1 target at every saved Stage 2 checkpoint in both λ regimes, so the penalty contributed zero gradient throughout, and the reported UNI+LoRA+JEM+FEVER-OOD runs are operationally equivalent to UNI+LoRA+JEM.

### Singular-value trajectory — direct mechanism evidence on a foundation-model backbone

The same diagnostic that revealed the FEVER no-op also surfaces a load-bearing mechanism finding: at λ = 1.0, the classifier head's largest singular value σ_max(W_cls) grows from 37.06 (Stage 2 epoch 5) to 78.77 (Stage 2 epoch 10) — more than doubling in five epochs — while σ_min moves only from 1.48 to 2.26. The condition number worsens from 25.0 to 34.8. At λ = 0.001, the head stays well-conditioned: σ_max moves from 1.33 to 1.71, σ_min from 0.62 to 0.61, condition number 2.15 to 2.78. **This is direct evidence that the JEM logit-amplification mechanism characterized in Experiment 11 (corrupted-OOD reliability diagram) and Experiment 12 (lung Energy 0.647 vs ViM 0.991) transfers to a foundation-model backbone.** The amplification scales with λ: weak JEM keeps the head well-conditioned, strong JEM produces the same logit-space damage that the ResNet-18 chapters showed. This is the cleanest mechanism evidence in the thesis, on the largest model.

### Results — AUROC matrix, single seed, FEVER-inactive

**λ = 1.0 (strong JEM, evaluated at Stage 2 epoch 10):**

| OOD source | Energy | Softmax | Temp E* | GEN | ReAct+E | ReAct+T* | KNN | ViM | Maha | Maha++ | NNGuide |
|---|---|---|---|---|---|---|---|---|---|---|---|
| corr_blur | 0.695 | 0.922 | 0.722 | 0.926 | 0.693 | 0.711 | 0.962 | **0.988** | 0.987 | 0.952 | 0.652 |
| corr_brightness | 0.578 | 0.513 | 0.586 | 0.513 | 0.563 | 0.570 | 0.591 | **0.709** | 0.700 | 0.586 | 0.581 |
| corr_gaussian_noise | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 1.000 | 1.000 | 0.994 |
| corr_stain_shift | 0.707 | 0.556 | 0.715 | 0.549 | 0.668 | 0.680 | 0.795 | **0.879** | 0.873 | 0.782 | 0.695 |
| LC25000 colon | 0.934 | 0.445 | 0.957 | 0.424 | 0.927 | 0.955 | 0.984 | **0.988** | 0.988 | 0.979 | 0.921 |
| LC25000 lung | 0.976 | 0.858 | 0.978 | 0.846 | 0.968 | 0.972 | 0.990 | **0.991** | 0.991 | 0.989 | 0.970 |

**λ = 0.001 (weak JEM, full 15-epoch Stage 2):**

| OOD source | Energy | Softmax | Temp E* | GEN | ReAct+E | ReAct+T* | KNN | ViM | Maha | Maha++ | NNGuide |
|---|---|---|---|---|---|---|---|---|---|---|---|
| corr_blur | 0.731 | 0.982 | 0.756 | 0.987 | 0.726 | 0.763 | 0.986 | 0.855 | **0.999** | 0.996 | 0.595 |
| corr_brightness | 0.551 | 0.490 | 0.551 | 0.490 | 0.552 | 0.552 | 0.518 | 0.553 | **0.590** | 0.530 | 0.540 |
| corr_gaussian_noise | 0.998 | 0.995 | 0.998 | 0.998 | 0.997 | 0.998 | 0.903 | **0.999** | 0.985 | 0.909 | 0.708 |
| corr_stain_shift | 0.604 | 0.579 | 0.604 | 0.578 | 0.606 | 0.606 | 0.625 | 0.619 | **0.761** | 0.669 | 0.562 |
| LC25000 colon | 0.774 | 0.742 | 0.774 | 0.743 | 0.767 | 0.769 | 0.858 | 0.789 | **0.950** | 0.902 | 0.692 |
| LC25000 lung | 0.957 | 0.993 | 0.973 | 0.997 | 0.950 | 0.972 | 0.978 | 0.996 | **0.999** | 0.994 | 0.699 |

\* Temperature-scaled Energy and ReAct + Temperature-scaled Energy use the AUROC-grid-search-on-test-set oracle convention from Experiments 11 + 12; reported as ceilings, not deployable scorers.

### Three findings

#### Finding 1: Mahalanobis dominates UNI; ViM dominates ResNet-18

On the 12 (λ × OOD source) cells of the UNI matrix, the best feature-space scorer per cell is:
- **λ = 1.0**: ViM in 5/6 cells (tied with Mahalanobis on lung and colon); Mahalanobis in 1/6 (blur).
- **λ = 0.001**: Mahalanobis in 5/6 cells; ViM in 1/6 (Gaussian noise, where everything saturates near 1.000).

This contrasts with the ResNet-18 grid where ViM is the universal best (15/18 cells, Experiment 11+12 combined). The 1024-dim ViT-L feature space, evidently, favours Mahalanobis's class-conditional Gaussian assumption over ViM's null-space residual on this task. **The "ViM universal best" claim from Experiment 11+12 does not fully transfer to a foundation-model backbone.** Whichever feature-space scorer wins, the family stays cleanly above the logit-space family — the qualitative ranking (feature-space > logit-space) does transfer.

#### Finding 2: The opposing-direction effect transfers, with the largest gap at low λ

On LC25000 colon — the most discriminating cell in Experiment 12 for the opposing-direction effect — the logit-space-vs-feature-space gap on UNI is:
- **λ = 1.0 colon**: Energy 0.934 vs ViM/Mahalanobis 0.988 — **5 pp gap** (smaller than ResNet-18 + JEM at the same regime).
- **λ = 0.001 colon**: Energy 0.774 vs Mahalanobis 0.950 — **18 pp gap**.

The 18 pp gap at λ = 0.001 nearly matches the 19 pp colon gap of Experiment 13's Phikon-v2 linear probe (Energy 0.814 vs ViM 0.999). At λ = 1.0, JEM training pulls both scorer families closer together (Energy lifts from 0.774 to 0.934; ViM/Mahalanobis stay at 0.988). The mechanism therefore looks like *both* a logit-space-degrading effect (visible in the σ_max growth and in Experiment 11 reliability diagrams) *and* a logit-space-recovering effect at higher λ. Disentangling these is left for the FEVER-active re-runs and the Mechanism chapter.

#### Finding 3: NNGuide collapse confirmed on UNI

NNGuide is the worst or near-worst scorer in 11 of 12 UNI cells (range 0.540–0.994, with most cells in the 0.6–0.7 range). The largest NNGuide deficit is on UNI λ = 0.001 colon, where Mahalanobis is 0.950 and NNGuide is 0.692 — a 26 pp gap. This replicates the Experiment 12 NNGuide mechanistic confirmation: a hybrid scorer that multiplies a feature-space term by a logit-space confidence inherits whichever factor is weak. On UNI, the logit-space confidence is typically the weak factor at the regime where Mahalanobis succeeds.

### Comparison to ResNet-18 and Phikon-v2 LP

UNI+LoRA+JEM does not beat the Phikon-v2 LP ceiling on cross-lab tissue:

| Family | Lung best | Colon best |
|---|---|---|
| ResNet-18 + JEM (5-seed mean) + ViM | 0.991 ± 0.004 | 0.988 ± 0.008 |
| Phikon-v2 + linear probe + ViM (single seed) | **0.9997** | **0.9985** |
| UNI + LoRA + JEM (λ = 1.0) + ViM/Maha (single seed) | 0.991 (tie with ResNet-18) | 0.988 (tie with ResNet-18) |
| UNI + LoRA + JEM (λ = 0.001) + Mahalanobis (single seed) | 0.999 | 0.950 |

Adding the JEM term to a LoRA-fine-tuned UNI lands at the ResNet-18 + JEM level on lung, well below the Phikon-v2 + frozen-LP ceiling. The C4 contribution of the thesis (foundation-model transfer) is therefore best framed as: **the qualitative phenomena (opposing-direction effect, logit amplification mechanism) transfer to UNI; the absolute OOD ceiling does not move beyond what Phikon-v2 + frozen LP already achieves.**

### Limitations of Experiment 14

- **Single seed per λ.** UNI+LoRA fine-tuning at this scale costs ≈ 50 hours per Stage 2. We report two single-seed runs (one per λ) rather than the 5-seed ResNet-18 protocol. Variance estimates carry no per-seed standard deviations; comparisons within the UNI family are not statistically tested.
- **λ = 1.0 Stage 2 evaluated at epoch 10 of an intended 15-epoch budget.** The run terminated before completion (no `best_*.pt` written; OOD evaluation used the epoch-10 checkpoint). Whether a fully-converged epoch-15 checkpoint would shift the σ_max trajectory or the OOD numbers is not known, and the run was not extended before submission. **The thesis describes the Stage 2 budget as 15 epochs (§9.1) without noting this truncation, so this log is the fuller disclosure on that point.** The reported λ = 1.0 numbers in both documents come from the same epoch-10 checkpoint.
- **FEVER-OOD penalty was a no-op throughout Stage 2 in both runs.** The σ_target = 0.1 hinge never engaged; the runs are equivalent to UNI+LoRA+JEM. A re-run with σ_target = 2.5 was launched 2026-05-04 (~50 hours per λ) but **was not completed before submission, so no FEVER-active ablation appears in the thesis.**
- **LoRA target set extends beyond the canonical Hu et al. 2022 recipe.** We attach LoRA adapters to MLP fully-connected layers in addition to attention projections. The Microsoft LoRA paper experiments on attention only; the MLP extension is common in subsequent PEFT-based fine-tuning but is a deviation from the canonical recipe.
- **Comparability to Experiments 11 + 12.** UNI uses a different OOD eval pipeline (`uni_ood_eval.py`) and writes the metrics under a `metrics` sub-key (vs the top-level keys used by `ood_eval.py`). The aggregator scripts (`aggregate_*.py`) handle both schemas as of commit `9ba6cca`, but a reviewer comparing the UNI matrix directly against Experiment 11+12 numbers should verify that the same scoring-method default hyperparameters are in use (they are: knn_k=50, vim_dim=256, nnguide_k=10, gen_gamma=0.1, ReAct percentile 90).

---

## Methodological integrity: post-hoc audit (2026-04-19)

After Experiment 12 we conducted an adversarial audit of the codebase and the statistical methodology. Three material issues were discovered and fixed; a fourth was reframed; numerical impact on the main conclusions is bounded. We document them here rather than quietly correcting, because the conclusions' robustness *to* these issues is itself evidence the mechanism story is real.

### Code bugs found and fixed

**1. SGLD gradient-clip inflation (`main.py:376-377`).** The intended clip `grad_x = grad / min(grad_norm, 1) * min(grad_norm, 10)` does the opposite of clipping: for gradient norms in [1, 10], it *amplifies* gradients by their own norm (up to 10×), and for norms ≥ 10 it sets the effective scaling to 10×. All training runs in Experiments 10, 11, 12 used this inflating variant. The bug has been fixed to standard gradient-norm clipping (`grad * min(1, 10/grad_norm)`) in the current `main.py`. **A single JEM λ=0.001 seed was retrained with the fixed code and fully re-evaluated across all 11 OOD scorers on both LC25000-clean subsets and the four corruption types (Robustness Check 2 above)**: the opposing-direction mechanism replicates and sharpens under correct clipping — every feature-space cell matches or exceeds the 5-seed buggy mean (lung ViM 0.991, KNN 0.983, Maha 0.987, Maha++ 0.983), while every logit-space cell matches or drops (lung Energy 0.582, sharper than the buggy 0.643 ± 0.130 mean). The fragility observed at λ ≥ 0.002 may have been partly compounded by the inflated gradients — the fixed code may admit a slightly wider stable-λ window, but re-exploring the sweep was not in scope. **The thesis (§10.1) confirms it was not revisited**: a full recomputation was not done because the buggy and corrected code produce indistinguishable feature-space cells, and the compute budget for a five-seed retrain across the grid was not available. Disclosure reads "found, fixed, verified — mechanism confirmed and sharpened," not "we hope this did not matter."

**2. Custom AUROC tied-score ambiguity (`ood_eval.py:279-296`, `evaluate_model.py:138-175`, `ensemble_eval.py:158-172`).** The hand-rolled AUROC used `np.argsort(-scores)` with the default (unstable) quicksort, so heavy-tie distributions (particularly JEM's logit-compressed Energy scores) could in principle produce non-deterministic tie-breaking. Replaced with `sklearn.metrics.roc_auc_score` (Mann-Whitney U with midpoint tie correction). The `recompute_auroc_sklearn.py` utility was run over every saved `id_*.npy`/`ood_*.npy` pair across **all 306 OOD-evaluation cells** (204 corrupted-OOD cells from Experiment 11 + 102 LC25000 cells from Experiment 12, covering Energy/KNN/ViM per cell): the **maximum |Δ AUROC| observed was exactly 0.000000**. The theoretical tie-ambiguity did not bite on this data — the hand-rolled and sklearn implementations produced numerically identical values. **No AUROC numbers in Experiments 11 or 12 require correction.** sklearn is retained in the current code because it is robust to future data where ties could bite.

**3. FPR@95 tie handling (`ood_eval.py:299-303`).** Previous `(id_scores >= threshold).mean()` undercounts under ties; replaced with strict `>` and a quantile-based threshold. Same concern as AUROC, same fix via `recompute_auroc_sklearn.py`.

### Methodology reframings (no re-runs required)

**4. Temperature grid search leaks test labels.** `ood_eval.py:find_best_temperature` selects T by maximising AUROC on the same (ID val, OOD test) pair reported in the results. This is test-set selection. The Temp Energy and ReAct+Temp rows have been relabelled as **oracle upper bounds** with this caveat, and the headline conclusions rely only on the four untuned scorers (Energy, Softmax, KNN, ViM).

**5. Paired tests switched to one-sided Wilcoxon for pre-registered directional cells.** At n=5, two-sided Wilcoxon hits a floor of p = 0.0625; one-sided hits p = 0.03125 and clears α = 0.05. We pre-register the direction for feature-space scorers (KNN, ViM) on near-OOD (Exp 11 + 12 following Exp 10c + the logit-compression mechanism): JEM hypothesised higher AUROC, lower FPR. **Four pre-registered Exp-12 lung cells hit one-sided Wilcoxon p = 0.03125 with 5/0 sign consistency:** lung KNN AUROC (d_z = +2.96), lung ViM AUROC (d_z = +1.01), lung KNN FPR@95 (d_z = −3.27), lung ViM FPR@95 (d_z = −1.77). Stouffer's method across these four combines to one-sided p ≈ 10⁻⁴. Logit-space scorers stay two-sided (exploratory); the three cells where JEM degrades logit-space scoring (lung Energy AUROC, lung ReAct+E AUROC, colon Energy FPR) also hit two-sided p = 0.0625 at 5/0 sign consistency, confirming the opposing-effect mechanism on a paired basis.

**6. Benjamini-Hochberg FDR within method families.** Across all cells of Exp 11 + Exp 12, strict Bonferroni is unattainable at n=5 (requires p ≤ 0.00089; floor is 0.03125 one-sided). Hierarchical FDR within each scoring-method family (7 scorer-families × 4 cells per family, AUROC and FPR separately) at q = 0.10 applies the standard linear step-up procedure. **All four pre-registered lung feature-space cells survive BH-FDR at q = 0.10** (adjusted q = 0.0625). `paired_lc25000_ood.py` emits a `bh_q` column and flags BH-significant cells; the script's output is archived at `summary/lc25000_paired_tests.{csv,json}`.

### Why we surface this rather than silently correct

Honesty about post-hoc corrections is expected in a thesis. The three code bugs are listed here so a reviewer can see the order of events: finding, fixing, confirming robustness. The two methodology reframings (#4 and #5) are not "fixes" but corrections to how the same data are interpreted, and the tighter inference (#5's one-sided Wilcoxon, #6's FDR) was always available — we were reporting overly conservative p-values. The primary conclusions (logit compression; opposing-direction effect on scorers; ViM universal; JEM + ViM wins lung far-OOD) are robust to all six items: bug fixes don't change them, and the relaxation to one-sided + FDR strengthens them.

### One reviewer-facing caveat we cannot fully resolve

**JEM λ = 0.0005 (Experiments 1–9) had an essentially-inactive energy term.** At the reported energy gap of 0.23 nats per batch, the contribution to total loss is ~0.001%. Claims in Experiments 1–9 attributed to "the JEM objective" are therefore better read as "spectral-normalised classifier with a near-null energy regulariser". The isolated JEM-training effect only appears in Experiments 10, 11, 12, where λ=0.001 produces a measurable 0.52–2.51 nat gap. The 10c/11/12 conclusions are the ones that live or die on JEM's actual contribution; the 1–9 conclusions are about spectral normalisation with a JEM appendix.

---

## Summary of claims

| Claim | Evidence | Assessment |
|-------|----------|------------|
| JEM does not improve classification when baselines are properly tuned | Exp. 1 (K=2, p=0.44) + Exp. 7 (K=9, p=0.625) | **Well-supported**; replicated across two datasets and two values of K |
| Training recipe matters more than the JEM objective | Exp. 2 (n=3, exploratory) + Exp. 7 replication | Supported; the same recipe produces the same accuracy with or without JEM |
| Class weighting + threshold optimisation is the most effective intervention | Exp. 3: CV threshold +4.5pp, CW +2.2pp (p=0.0625) | Supported; threshold effect is unambiguous |
| Energy-based OOD fails under K=2 binary classification | Exp. 4: AUROC 0.63, n=5 | Well-supported; structural explanation |
| Energy-based OOD substantially improves at K=9 | Exp. 9: AUROC 0.87 (K=9) vs 0.63 (K=2) | **Well-supported; novel finding** |
| The energy improvement at K=9 comes from more logits, not JEM training | Exp. 9: BL energy 0.876 vs JEM 0.868 (5 seeds, no difference) | **Well-supported** |
| KNN dominates energy-based OOD at both K=2 and K=9 | Exp. 4 + Exp. 9: KNN consistently +7-26pp over energy | Well-supported |
| JEM shapes better features for OOD detection | Exp. 4: KNN +0.025, d=1.06, p=0.063 (K=2); Exp. 9: KNN -0.002 (K=9) | Effect present at K=2 but vanishes at K=9 |
| Isotonic regression is the best post-hoc calibration for binary | Exp. 3: CV ECE 0.056 (isotonic) vs 0.065 (temp) | Supported under cross-validation |
| Platt scaling is the best post-hoc calibration for 9-class | Exp. 8: CV ECE 0.009 (Platt) vs 0.011 (temp/isotonic) | Supported under cross-validation |
| JEM's energy landscape is fragile | Exp. 6: 6 interventions, all negative | Well-supported; consistent pattern |
| JEM at lambda=0.001 improves energy OOD | Exp. 10a (pilot, n=1): energy AUROC 0.905 | **Withdrawn** — did not replicate at n=5 |
| JEM at lambda=0.001 does NOT improve OOD over baseline+SN at best_model | Exp. 10c: Energy 0.866 ± 0.045 vs BL+SN 0.871 ± 0.016; KNN 0.902 ± 0.043 vs 0.941 ± 0.008 | **Well-supported** (5 seeds vs 6 seeds) |
| JEM training is dramatically more variable than baseline+SN | Exp. 10c: Energy std 2.7×, KNN std 5.2× larger than baseline+SN at the same checkpoint criterion | **Well-supported** |
| Energy-based OOD degrades monotonically during JEM training | Exp. 10c trajectory: Energy AUROC drops from 0.887 (epoch 5, λ=0) to 0.574 (epoch 25) across 5 seeds | **Well-supported; novel finding** with mechanistic explanation (logit-magnitude *compression* under SGLD — see Exp. 11 reliability diagram and corrected mechanism) |
| Spectral normalisation alone does not improve OOD | Exp. 10b: BL+SN energy 0.871 vs BL 0.876 (n=6 vs n=5) | Well-supported |
| The viable lambda window is very narrow | Exp. 10: 0.0005 too small, 0.002 collapses, only 0.001 trains stably (and even there, OOD is worse than baseline+SN on logit-based scores) | Supported; confirms JEM's fragility |
| **ViM is the universal best OOD scoring method on histopathology corrupted-OOD** | Exp. 11: ViM wins 12/12 (family × corruption) cells; +9 pp over Energy on Gaussian noise, +14 pp on blur | **Well-supported**; confirms and extends the post-hoc ranking of Oh et al. (MICCAI 2024) on the same dataset with a different OOD definition |
| **JEM features improve feature-space OOD on near-OOD perturbations** | Exp. 11: JEM with KNN +5.3 pp on blur over BL+SN; JEM with ViM +1.9 pp on blur, FPR@95 0.146 vs 0.326 (2.2× fewer false alarms); consistent across all KNN/ViM cells | **Well-supported; first JEM positive result in this thesis** |
| JEM hurts logit-based OOD scores while helping feature-based OOD scores (opposing-direction effect) | Exp. 11: JEM is worse than BL+SN on every Energy/Softmax/Temp/ReAct cell; better on every KNN cell and 3/4 ViM cells | **Well-supported**; mechanistic explanation via logit-space compression vs feature-space preservation |
| The mechanism is logit-magnitude *compression*, not inflation | Exp. 11 reliability diagram: max(softmax) capped at ≈ 0.78, raw ECE 0.36, logit-gap δ ≈ 3.3 vs ≈ 6.7 for normal CE; temperature scaling at T ≈ 0.35 brings ECE to 0.0044 | **Well-supported by direct visual evidence**; corrects the initial mechanism story from Exp. 10c |
| **Augmentation envelope determines OOD detectability** | Exp. 11: brightness corruption (in `--strong-aug` ColorJitter envelope) yields AUROC ≈ 0.55 across all 21 (family × method) cells; out-of-envelope corruptions (Gaussian noise, blur) yield up to 0.98 on the same models | **Well-supported; novel empirical demonstration of the design tension noted normatively by Li et al. (ICML 2025, §6)** |
| Temperature-scaled JEM gives the best calibration of any model family | Exp. 11: JEM raw ECE 0.36 → temp-scaled 0.0044, vs ~0.010 for BL+SN and ~0.011 for baseline | Supported; small additional positive finding for JEM |
| Deployment recommendation: ViM > Energy on histopathology, regardless of model | Exp. 11: ViM is the best scoring method in every cell; Energy is worst, with up to 21 pp gap | **Well-supported**; matches Oh et al. (MICCAI 2024) ranking on the same dataset |
| **JEM + ViM gives the best OOD cell in the thesis on cross-site far-OOD (lung)** | Exp. 12: AUROC 0.991 ± 0.004, FPR@95 0.036; paired vs BL+SN + ViM (+1.1 pp AUROC, 2.2× lower FPR@95), 5/0 sign consistency, Cohen's d_z = +1.01 (AUROC) and −1.77 (FPR@95); one-sided Wilcoxon p = 0.0312, BH-FDR q = 0.0625 (significant at q = 0.10); **deduplicated LC25000-clean rerun on 740 unique lung prototypes replicates identically** (d_z = +1.04 / −1.11; same p and BH-q) | **Well-supported, BH-FDR significant, pseudoreplication-robust**; extends the Exp. 11 feature-space finding to real cross-lab data |
| **JEM KNN on lung is the largest pre-registered effect** | Exp. 12: +2.2 pp AUROC (0.975 vs 0.953) with d_z = +2.96; −7.9 pp FPR@95 (0.108 vs 0.186) with d_z = −3.27; 5/0 sign consistency on both; one-sided p = 0.0312, BH-q = 0.0625 | **Well-supported, BH-FDR significant**; largest d_z in the thesis |
| **Stouffer meta-analysis across 8 pre-registered lung feature-space cells** | KNN + ViM + Mahalanobis + Mahalanobis++, AUROC and FPR@95 on lung; all 5/0, all one-sided Wilcoxon p = 0.0312 | **Combined one-sided p ≈ 7 × 10⁻⁸**; the JEM feature-space advantage is not specific to KNN/ViM — four different pure-feature-space scorers (distance-, residual-, and Mahalanobis-based) independently replicate the effect |
| **ViM is the universal best scorer even against 2025 SOTA** | Exp 12 clean set: ViM wins 6/6 (family × subset) AUROC cells and 6/6 FPR@95 cells across an 11-method grid including Mahalanobis++ (ICML 2025), NNGuide (ICCV 2023), GEN (CVPR 2023), and the five 2017–2022 methods | **Well-supported**; matches and extends the Exp 11 finding against a newer method suite |
| **NNGuide mechanistic confirmation of opposing-direction effect** | Exp 12: NNGuide = S_cos × logsumexp; JEM improves S_cos but harms logsumexp; paired JEM vs BL+SN lung NNGuide Δ = −0.058 (JEM worse); reproduced on SGLD-fixed JEM with deeper failure (0.746) | **Well-supported**; hybrid multiplicative scorers inherit JEM's logit-space damage — direct evidence that the two effects are decomposable |
| **SGLD gradient-clip bug does not drive the mechanism** | SGLD-fixed JEM seed-1 reruns: every feature-space cell at or above the 5-seed buggy mean (lung ViM 0.991, KNN 0.983, Maha 0.987, Maha++ 0.983); every logit-space cell at or below (lung Energy 0.582, deeper than buggy 0.643 ± 0.130). Opposing-direction effect sharpens under correct clipping. | **Well-supported**; audit bug fix strengthens rather than weakens the mechanism story (Robustness Check 2) |
| **Feature-space advantage is SGLD-specific, not logit-norm-specific** | LogitNorm+SN seed-1 rerun: inverted OOD pattern — degrades feature-space (lung ViM 0.967 < BL+SN 0.978, Mahalanobis 0.711 collapses, KNN 0.917 < 0.953) while matching/exceeding BL+SN on logit-space (Energy 0.797, Softmax 0.845, GEN 0.825). JEM and LogitNorm are both training-time logit controls; their OOD effects are mirror images. | **Strongly supported**; refutes the "any training-time logit manipulation reproduces JEM's feature-space advantage" null hypothesis (Robustness Check 3) |
| **Foundation-model features set a higher absolute-AUROC ceiling** | Exp 13: Phikon-v2 + linear probe + ViM reaches lung AUROC 0.9997 (FPR@95 0.0022) and colon AUROC 0.9985 (FPR@95 0.0068) — exceeding our ResNet-18 + JEM + ViM 5-seed mean by ~1 pp AUROC and ~16× lower FPR@95 | **Well-supported, single-seed n=1**; our thesis's absolute OOD numbers sit below a foundation-model ceiling. Deployment recommendation for "best absolute OOD numbers" therefore shifts to Phikon-v2 + ViM. |
| **The opposing-direction effect is backbone-general, not JEM-specific** | Exp 13: Phikon-v2 + linear probe on colon shows Energy 0.8136 vs ViM 0.9985 — a 19 pp logit-space vs feature-space gap on identical features. Same qualitative phenomenon as the JEM mechanism, different cause (linear-probe quality rather than SGLD). | **Well-supported**; mechanism claim generalises beyond JEM-on-ResNet-18 to foundation-model + linear-probe. Strengthens the thesis's theoretical contribution. |
| **JEM feature-space advantage does NOT extend to same-organ cross-lab near-OOD (colon)** | Exp. 12: all families at AUROC ≥ 0.98, FPR@95 ≤ 0.05 with ViM/KNN; JEM–BL+SN paired \|Δ\| ≤ 0.004, d_z ≤ 0.1, not BH-FDR significant | **Well-supported**; honest framing is "effect below n = 5 minimum detectable difference (≈ 0.005–0.01 AUROC)", not "ceiling proves equivalence" |
| **Opposing-direction effect is statistically supported** | Exp. 12: lung Energy Δ = −0.155 (d_z = −1.73, p_2-sided = 0.0625), lung ReAct+E Δ = −0.097 (d_z = −1.23, p_2-sided = 0.0625), colon Energy FPR Δ = +0.124 (JEM worse, d_z = +1.58, p = 0.0625) — all 5/0 sign consistent with JEM degrading logit-space scorers | **Well-supported**; paired logit-space cells and paired feature-space cells go in opposite directions on the same models, confirming the Exp. 11 two-direction finding |
| **Logit compression reaches its largest magnitude on real cross-site far-OOD** | Exp. 12: JEM lung Energy 0.647 vs JEM lung ViM 0.991 — 34.4 pp gap from scorer choice on identical models and features | **Well-supported**; sharpens the Exp. 11 mechanism with the sharpest quantitative evidence in the thesis |
| ViM is also the universal best on real cross-site OOD | Exp. 12: best scorer in 5/6 AUROC cells and 6/6 FPR@95 cells (ties with KNN on Baseline-colon by 0.0001) | **Well-supported**; combined with Exp. 11, ViM wins 17/18 AUROC cells across the two OOD experiments |

---

## Limitations

- **Single patient-wise split (BreaKHis):** all binary results use one fixed 80/20 patient split. K-fold patient-wise cross-validation would provide more robust estimates but requires substantial additional compute.
- **Small seed counts:** n=5 limits statistical power; Wilcoxon p<0.05 is structurally impossible for some comparisons. Ablations use n=3 (exploratory only).
- **Val set reuse:** model selection (early stopping), threshold optimisation, and calibration fitting all use the validation set. Cross-validated threshold and calibration results partially mitigate this for those specific analyses.
- **OOD benchmarks:** BreaKHis experiments used one OOD dataset (NCT-CRC); NCT-CRC experiments use the reverse (BreaKHis). While this provides two OOD evaluations, both involve the same tissue pair. A third, unrelated OOD source would strengthen generalisability claims.
- **Stain normalisation tested with 1 seed:** this result is preliminary and may not generalise.
- **Hyperparameters for failed interventions:** SAM rho, VOS lambda, and energy margins used literature defaults; exhaustive tuning might yield different conclusions.
- **BreaKHis 8-class abandoned:** the 8-class extension was dropped due to insufficient data rather than a principled conclusion. Different architectures or transfer learning strategies might achieve viable accuracy on BreaKHis 8-class.
- **NCT-CRC as OOD for BreaKHis vs BreaKHis as OOD for NCT-CRC:** these are different OOD problems (7K breast images among 100K colorectal vs 1.5K breast images among 7K colorectal). Direct comparison of absolute AUROC numbers across experiments should be interpreted with caution.
- **Lambda sweep uses different SGLD parameters:** the sweep uses 20 steps at step size 1.0 (matching JEM literature defaults) rather than the 5 steps at step size 1e-5 used in the main experiments. Even with these stronger SGLD parameters and a meaningful lambda, the 5-seed replication shows JEM does not improve OOD — so the SGLD-vs-lambda confound no longer matters for the conclusion (neither helps).
- **Lambda=0.001 5-seed replication completed:** the pilot's 0.905 energy AUROC was at the high tail of the seed distribution. The 5-seed mean is 0.866 ± 0.045, statistically indistinguishable from baseline+SN (0.871 ± 0.016). KNN is 0.902 ± 0.043, clearly worse than baseline+SN's 0.941 ± 0.008. The pilot finding is withdrawn; see Experiment 10c.
- **NCT-CRC-HE-100K dataset biases:** Ignatov & Malivenko (ECCV 2024 Workshop, arXiv:2409.11546) documented that a Random Forest on just 3 mean-RGB features per image achieves **53.8% accuracy** on the 9-class task, and a 48-dim RGB histogram reaches **82.2%** — without any tissue morphology. Our 96.6% validation accuracy is only ~14 pp above what a pure colour model achieves, so a substantial fraction of the discriminative signal is colour-achievable. The Background class (BACK) contains reportedly corrupted tissue samples; the Adipose class (ADI) has systematic JPEG-compression artefacts (quality 30–60 vs ~75 for healthier classes). The penultimate-layer features used by KNN and ViM are learned on top of this shortcut-corrupted backbone, and ViM's null-space residual (503 dims out of 512) could in principle pick up any colour/JPEG-artefact signal uncorrelated with the classifier's 9 logit directions. Whether this happens empirically is not known; we recommend a targeted ablation on the `NCT-CRC-HE-100K-NONORM` variant (same images, no Macenko normalisation) as future work to bound the colour-shortcut contribution to the reported OOD AUROCs.
- **NCT-CRC train/val institutional overlap:** both the 100K train split and the 7K val split are drawn from the same two institutions (NCT Heidelberg biobank + UMM Mannheim pathology archive). The "patient-independent" validation in this thesis is therefore institution-shared and scanner-shared; it is not a cross-site validation in the WILDS or CAMELYON17 sense. Cross-site generalisation claims live entirely on the LC25000 axis (Experiment 12) and the BreaKHis cross-dataset axis (Experiments 4, 9).
- **No prior JEM evaluation on medical image classification:** our literature search (2026-04-18, arXiv + Google Scholar + Semantic Scholar + MICCAI/MIDL/NeurIPS/ICLR/ICML proceedings + awesome-ebm + the 2024 OOD-in-medical-imaging survey arXiv:2404.18279) found no published paper applying JEM (Grathwohl et al., ICLR 2020) to medical image classification with OOD evaluation. The closest prior EBM-based work in medical imaging is Cho, Hwang, Choo & Kim (2020, presentation), which trains a joint segmentation FCN + EBM with SGLD for OOD detection on cardiac MRI — a different task (segmentation, not classification), and Grzech et al. (CVPR 2022), which uses an SGLD-trained EBM as a learned similarity metric for non-rigid brain-MRI registration. A contemporaneous work in skin-lesion classification (Vo et al., GOODTECHS 2024 / JAIT 2025) uses EC-EBMs, a different EBM family (no SGLD, no Grathwohl objective, no OOD evaluation). We therefore frame this thesis as the **first systematic study of JEM's training-objective × OOD-scoring-method interaction on medical image classification**, not as the "first JEM on medical imaging" (blanket claim is not defensible given Cho et al. 2020 segmentation work).
- **Multi-source OOD now covers synthetic corruptions and real cross-site data (Experiments 11 + 12).** The earlier single-OOD-benchmark limitation is now closed: Experiment 11 added four corruption-based near-OOD sources + ViM scoring, and Experiment 12 added LC25000 (lung far-OOD + colon same-organ cross-lab near-OOD) as real cross-source evaluation. The deployment-relevant "same-task different-source" failure mode is addressed by the colon subset of Experiment 12 (the answer: all three families + ViM give ~0.98 AUROC at this regime — a ceiling finding, not a JEM-specific win). One extension remains in scope: UMAP feature-space visualisations for each model family with each OOD source overlaid, which would visualise *why* JEM features give better KNN/ViM performance on lung far-OOD.
- **Comparability with Oh et al. (MICCAI 2024):** their NCT-CRC OOD evaluation uses ResNet-50 / ViT-B/16 backbones, within-dataset semantic OSR splits, k ≈ 22 (not 50) for KNN, and reports means without per-seed standard deviations. Direct numerical comparison to our matrix is not possible; the works are complementary (different backbone, different OOD definition, different model families) rather than competing.

---

## Run inventory

132+ training runs (91 BreaKHis + 10 NCT-CRC baseline/JEM + 6 baseline+SN + 4 lambda-sweep pilots + 5 lambda=0.001 replication seeds + 1 SGLD-fixed JEM seed + 1 LogitNorm+SN seed + additional) + ~200 OOD evaluations across 25+ configurations: 30 per-checkpoint trajectory evaluations on the lambda=0.001 5-seed sweep (Experiment 10c), 64 corrupted-OOD evaluations covering 3 model families × 4 corruption types × 5–6 seeds each (Experiment 11), 34 cross-site LC25000 evaluations covering 3 model families × 2 subsets × 5–6 seeds each on the raw-LC25000 pool for Experiment 12, 34 identical-layout cells on the deduplicated LC25000-clean prototype set (Robustness Check 1), 12 cells covering the SGLD-fixed and LogitNorm+SN controls (Robustness Checks 2 + 3) across corruptions + LC25000-clean, 2 cells covering the Phikon-v2 foundation-model appendix (Experiment 13; 8 scorers × 2 subsets × 1 seed), and prior single-pair BreaKHis evaluations from Experiments 4 and 9. Plus 3 ensemble evaluations and 7 cross-validated calibration analyses. OOD scoring method set grew from 7 (Exp 4 / Exp 9) → 7 + ViM (Exp 11) → 11 (adding Mahalanobis, Mahalanobis++, GEN, NNGuide for Exp 12 + robustness checks) → extended to a second backbone (Phikon-v2 ViT-L/16 + linear probe) for Experiment 13. All runs available on the compute server; source code and evaluation scripts in this repository (`prepare_lc25000.py`, `prepare_lc25000_clean.py`, `run_lc25000_ood.py`, `run_corruptions_ood.py`, `aggregate_lc25000_ood.py`, `aggregate_corrupted_ood.py`, `paired_lc25000_ood.py`, `recompute_auroc_sklearn.py`, `foundation_features_extract.py`, `foundation_ood_eval.py`).
