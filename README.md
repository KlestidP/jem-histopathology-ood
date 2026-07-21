# Joint Energy-Based Models for Medical Image Classification

Code for the thesis *Stability and Reliability of Joint Energy-Based Models for Medical Image Classification*.

A Joint Energy-Based Model (JEM, Grathwohl et al., ICLR 2020) reinterprets a classifier as an energy-based generative model, training p(x) and p(y|x) together. The claim that motivates it is that this should give you a better classifier and a built-in out-of-distribution detector for free. This repository tests that claim on histopathology, across two datasets, two class counts, and eleven OOD scoring methods.

The short version of what we found is that JEM does not improve classification once the baseline is properly tuned, and its effect on OOD detection depends entirely on where you read the score from. JEM degrades every scorer that reads the logits and improves every scorer that reads the penultimate features.

The thesis is the canonical account of this work, and it is what you should cite and read first. [breast_jem_project/RESULTS.md](breast_jem_project/RESULTS.md) is the experimental log kept alongside it, holding the full per-experiment tables, the run inventory, the post-hoc methodological audit, and the claims that were later withdrawn. Experiment numbers used throughout this README refer to that log. Where the log records something as in flight or incomplete, it points to the thesis, which supersedes it.

## What is here

All code lives in `breast_jem_project/`. There are 25 scripts covering five stages: dataset preparation, training, per-run evaluation, OOD scoring, and aggregation with paired statistics.

Nothing here downloads or ships data, and no checkpoints are committed. You bring the datasets, the `prepare_*` scripts lay them out, and everything downstream reads that layout.

### Datasets

Four public datasets are used. None are redistributed here.

| Dataset | Role | Source |
|---|---|---|
| BreaKHis v1 | In-distribution, binary and 8-class breast histology | [Spanhol et al.](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) |
| NCT-CRC-HE-100K and CRC-VAL-HE-7K | In-distribution, 9-class colorectal | [Zenodo 1214456](https://zenodo.org/records/1214456) |
| LC25000 | Cross-site OOD, lung and colon | [Borkowski et al., arXiv:1912.12142](https://arxiv.org/abs/1912.12142) |
| LC25000-clean cluster labels | Deduplication of the above | [GeorgeBatch/LC25000-clean](https://github.com/GeorgeBatch/LC25000-clean) |

The LC25000-clean labels matter more than they look. LC25000's 25,000 images are Augmentor-generated from only 1,250 prototype tiles, a 20x duplication factor. Scoring all 25,000 as independent samples inflates the effective sample size and produces confidence intervals that are far too tight. `prepare_lc25000_clean.py` uses the published cluster labels to keep one representative per prototype, and the deduplicated rerun is what makes the Experiment 12 numbers defensible.

## Pipeline

### 1. Prepare datasets

```bash
python prepare_breakhis_patientwise.py --src-root BreaKHis_v1 --out-root data/breakhis_binary
python prepare_breakhis_8class_patientwise.py --src-root BreaKHis_v1 --out-root data/breakhis_8class
python prepare_nct_crc_9class.py --train-src NCT-CRC-HE-100K --val-src CRC-VAL-HE-7K --out-root data/nct_crc_9class
python prepare_lc25000.py --src lc25000_raw --out-root data/lc25000_ood
python prepare_lc25000_clean.py --src lc25000_raw --clusters LC25000-clean --out-root data/lc25000_ood_clean
python create_corrupted_ood.py data/nct_crc_9class/val data/nct_crc_corrupted 200
```

The BreaKHis splits are patient-wise by construction. Patient IDs are parsed from the filenames, images are grouped per patient, label consistency is asserted within each patient, and the split runs over patients rather than over images. This is the whole point of those two scripts. An image-level split scatters a single patient's magnification patches across train and val and inflates validation accuracy.

NCT-CRC uses the official 100K train and 7K validation archives, which come from different patient pools. Note that both archives draw from the same two institutions, so this is patient-independent but not cross-site. Cross-site claims in the thesis rest on LC25000 alone.

`create_corrupted_ood.py` is the one script that takes positional arguments instead of flags.

### 2. Train

`main.py` is the ResNet-18 pipeline behind Experiments 1 through 12. It carries the JEM energy term with SGLD sampling and a replay buffer, plus the training recipe the ablations pick apart: spectral normalization, differential backbone learning rate, strong augmentation, cosine schedule with warmup, label smoothing, and EMA.

```bash
# JEM at the one lambda that trains stably
python main.py --data-root data/nct_crc_9class --output-dir runs_nct9_jem_lambda001 \
    --lambda-px 0.001 --sgld-steps 20 --sgld-step-size 1.0 \
    --spectral-norm --strong-aug --pretrained --amp --seed 1

# Matched baseline, no energy term
python main.py --data-root data/nct_crc_9class --output-dir runs_nct9_baseline_sn \
    --no-jem --spectral-norm --strong-aug --pretrained --amp --seed 1
```

`main_uni.py` is the separate foundation-model arm behind Experiment 14, a UNI ViT-L/16 trunk with LoRA adapters on the last six transformer blocks and a two-stage linear-probe-then-finetune schedule. It is a complement to `main.py`, not a replacement. UNI weights are gated, so accept the license on HuggingFace and run `huggingface-cli login` before first use.

That experiment is where the mechanism evidence is cleanest. At lambda 1.0 the classifier head's largest singular value more than doubles across five epochs of stage 2, while at lambda 0.001 the head stays well-conditioned. The logit-amplification effect characterised on ResNet-18 transfers to a foundation-model backbone, and it scales with lambda.

### 3. Evaluate a run

```bash
python evaluate_model.py --checkpoint runs_.../best_model.pt --data-root data/nct_crc_9class --output runs_.../
```

This writes `metrics.json`, `predictions.csv`, and the confusion and calibration tables that every downstream aggregation reads. Run it before `aggregate_seeds.py`, `crossval_calibration.py`, or `analyze_reproducibility.py`, all three of which are pure consumers of its output.

### 4. Score OOD

`ood_eval.py` is the core of the repository and the file most of the results depend on. It hooks the penultimate layer and scores in-distribution against OOD with eleven methods. Four read the logits (Energy, Softmax, GEN, ReAct), four read the features (KNN, ViM, Mahalanobis, Mahalanobis++), one is hybrid (NNGuide), and two are temperature-tuned variants.

```bash
python ood_eval.py --checkpoint runs_.../best_model.pt \
    --id-root data/nct_crc_9class/val --train-root data/nct_crc_9class/train \
    --ood-root data/lc25000_ood_clean/lung/val --output runs_.../ood_lc25000_lung
```

Two sweep drivers run this across every model family, seed, and OOD source. Both skip cells that already have results, so they resume cleanly after an interruption.

```bash
python run_lc25000_ood.py --lc25000-root data/lc25000_ood_clean
python run_corruptions_ood.py --corrupted-root data/nct_crc_corrupted
```

The Temp Energy and ReAct+Temp rows select their temperature by maximising AUROC on the same OOD set they report on. That is test-set selection, and RESULTS.md labels those two rows as oracle upper bounds rather than deployable scores. Every headline conclusion rests on the untuned scorers instead.

For the foundation-model appendix, extract features first and then score them with a linear probe.

```bash
python foundation_features_extract.py --model phikon-v2 --data data/nct_crc_9class/train --output summary/phikon/train.npz
python foundation_ood_eval.py --train-features summary/phikon/train.npz \
    --id-features summary/phikon/id.npz --ood-features summary/phikon/ood.npz --output summary/phikon/lung
```

`foundation_ood_eval.py` and `uni_ood_eval.py` both import their scorers from `ood_eval.py` on purpose, so their output lands in the same schema and drops straight into the same aggregators.

### 5. Aggregate and test

```bash
python aggregate_seeds.py --parent-dir runs_nct9_jem_lambda001 --output summary/
python aggregate_lc25000_ood.py
python aggregate_corrupted_ood.py
python paired_lc25000_ood.py
python crossval_calibration.py --run-dirs runs_.../ --output summary/
```

`aggregate_*` answers what the numbers are. `paired_lc25000_ood.py` answers whether the differences are real, and it is where the statistical work lives: paired seed-wise comparison, Cohen's d_z, bootstrap and t confidence intervals, one-sided and two-sided Wilcoxon, sign tests, Benjamini-Hochberg FDR within each scorer family, and a Stouffer meta-analysis over the pre-registered cells. The pre-registered directions are declared in code, in the `PREREG_DIRECTION` table.

`crossval_calibration.py` exists because fitting a calibrator and evaluating it on the same data is optimistic. It runs 5-fold cross-validation inside the validation set, fitting temperature, isotonic, and Platt scaling on four folds and evaluating on the fifth.

`recompute_auroc_sklearn.py` is an audit artifact. The original AUROC was hand-rolled with an unstable sort, which could in principle break ties non-deterministically on JEM's compressed energy scores. This script recomputes every saved score array with sklearn and reports the differences. Across all 150 cells of Experiments 11 and 12 the maximum absolute difference was exactly zero, so no reported AUROC needed correcting. The same utility found no FPR@95 value needing correction after the tie-handling fix.

## Running this yourself

Three of the aggregation scripts will not run as-is. `aggregate_lc25000_ood.py`, `aggregate_corrupted_ood.py`, and `paired_lc25000_ood.py` hardcode a `PROJ` constant pointing at the JupyterHub container the experiments were run on, along with a table mapping seeds to specific run timestamps. Edit `PROJ` and the `FAMILIES` registry at the top of each file to match your own run directories. The two `run_*_ood.py` drivers have the same defaults but expose them as `--proj` and `--id-data-root`, so those you can pass on the command line.

Everything else is fully parameterised.

```bash
pip install -r breast_jem_project/requirements.txt
```

A GPU is needed for training and for any script that loads a checkpoint. The aggregation and statistics scripts are CPU-only and just read JSON and CSV. `run_lc25000_ood.py` uses `int | None` type syntax and so needs Python 3.10 or newer.

## Reading the results

A few things are worth knowing before taking any number at face value.

**The lambda caveat.** Experiments 1 through 9 ran at lambda 0.0005, where the energy term contributes roughly 0.001 percent of the total loss. Those results are better described as a spectral-normalised classifier with a near-null energy regulariser than as JEM. The isolated effect of JEM training only appears in Experiments 10 through 12, at lambda 0.001, where the energy gap is measurable. Those are the experiments that live or die on JEM's actual contribution.

**Small seed counts.** Most comparisons use five seeds. Two-sided Wilcoxon floors at p = 0.0625 at that sample size, which is why the pre-registered directional tests are one-sided and why effect sizes and sign consistency carry more weight here than p-values do.

**A known disagreement.** RESULTS.md describes ensemble KNN as concatenating features across the five models to 2560 dimensions. `ensemble_eval.py` averages them to 512 instead. The two do not match, and the code is what produced the numbers.

**Experiment 14 is single-seed and the FEVER-OOD penalty never fired.** Both UNI runs use one seed each, at roughly 50 hours per stage 2, so nothing inside that family is statistically tested. The FEVER-OOD hinge was set at a target of 0.1 while the head's smallest singular value stayed in the 0.61 to 2.26 range throughout, so it contributed zero gradient at every step. Those runs are therefore UNI plus LoRA plus JEM with FEVER inactive, and both the thesis and RESULTS.md say so plainly. A re-run with the hinge target raised to 2.5 was launched but not finished before submission, so no FEVER-active ablation exists in either document. The lambda 1.0 run also stopped at epoch 10 of an intended 15, which RESULTS.md records and the thesis does not.

**Three bugs were found in a post-hoc audit.** An SGLD gradient-clip that amplified rather than clipped, an unstable sort in the hand-rolled AUROC, and undercounting in the FPR@95 tie handling. All three are fixed in the current code, and the conclusions were re-verified against the fixes rather than quietly corrected. `recompute_auroc_sklearn.py` is the verification artifact for the second and third. The audit section of RESULTS.md documents all three, along with two reframings of how the same data should be interpreted.

## Citation

If this code is useful to you, please cite the thesis:

> Klestid Poloska. *Stability and Reliability of Joint Energy-Based Models for Medical Image Classification.* Bachelor thesis, Constructor University, School of Computer Science and Engineering, 2026. Supervised by Prof. Dr. Markus Wenzel.

Please also cite the datasets. BreaKHis, NCT-CRC-HE, and LC25000 each carry their own licence and citation requirements, and the LC25000-clean cluster labels are the work of Batch et al.
