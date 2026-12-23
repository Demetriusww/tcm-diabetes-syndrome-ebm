# TCM diabetes syndrome prediction: EBM revision code

Reproducible experiment source for a six-class Traditional Chinese Medicine
(TCM) syndrome prediction study. The repository separates model roles, keeps
the nested feature-selection protocol auditable, and excludes all controlled
clinical data.

## Model roles

| Role | Model | Use |
|---|---|---|
| Primary classifier | Explainable Boosting Machine (EBM) | Main performance and native additive explanations |
| Deployment backend | EBM | Prediction and local explanation API |
| Numerical comparator and cross-model explanation check | XGBoost + TreeSHAP | Independent eight-model comparison and TreeSHAP robustness only |
| Comparison baselines | LR, SVM-RBF, RF, LightGBM, CatBoost, MLP | Fair eight-model comparison under the same nested protocol |
| Text baseline | TF-IDF + linear SVM/LR | Input-modality comparison on aligned outer folds |

EBM is **not** claimed to have the highest observed predictive accuracy. In the
revised rerun, XGBoost has higher OOF accuracy and macro-F1. EBM is retained as
the primary model because it provides a native explanation interface, stable
deployment semantics, and competitive performance.

## Final eight-model comparison

The final comparison contains exactly eight models: EBM, XGBoost, LR,
SVM-RBF, RF, LightGBM, CatBoost, and MLP. All eight share the same 5x5 outer
split indices and each model independently selects its feature count `k` by
mean inner-validation Macro F1 over the candidate grid
`{5, 8, 10, 15, 20, 30, 40, 50, 60, 71}`, with ties resolved toward the
smaller `k`. XGBoost therefore no longer reuses EBM predictions or EBM's
selected feature subset.

Before any other model is run, the primary EBM protocol must pass its
original-environment regression gate: the locked EBM core outputs must match
the archived reference at `atol=0`, and all 25 outer folds must select
`k=60`. The gate report is `09_八模型对比/ebm_gate_check.json`.

## What is included

- numbered preprocessing, modeling, statistics, explanation, and validation scripts;
- the final fixed 60-feature deployment catalog;
- the 71-item input feature schema;
- the locked eight-model nested protocol (`configs/eight_model_protocol.json`);
- raw annotation agreement and final expert-label locking analyses;
- an EBM inference and native-explanation backend;
- pinned CPU and revision environments.

## What is not included

No TCM-SD records, clinical text, annotation workbooks, sampling manifests,
expert rationales, patient-level predictions, trained artifacts, or paper
delivery packages are committed. See [data/README.md](data/README.md).

TCM-SD remains subject to its original `CC BY-NC-SA 4.0` license. The MIT
license here covers only newly written source code.

## Quick start

The benchmark environment for the final eight-model comparison and the EBM
artifact rebuild is Python 3.9.13 with `interpret==0.4.1`. Install the locked
packages before running the final pipeline:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-eight-model.txt
python -m compileall -q experiment
```

`requirements-revision.txt` (Python 3.10+) belongs to the historical revision
chain (`28–39`) and must not be used to claim reproduction of the original EBM
artifact. The source of truth for package versions is
[`configs/environment_versions_artifact_build.json`](configs/environment_versions_artifact_build.json).

The controlled inputs are intentionally absent. After approved access and
local preparation, follow [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Reproducibility invariants

- Feature ranking and candidate-`k` selection occur inside each outer training
  partition.
- All eight models share one fixed set of nested outer split indices, while
  each model performs its own inner candidate-`k` selection.
- The common candidate grid and primary deployment count are defined only in
  [`configs/experiment.json`](configs/experiment.json).
- The final deployment feature catalog contains exactly 60 unique features.
- The EBM regression gate must be `passed` with `k=60` in 25/25 outer folds and
  zero cell differences on the three locked core files before the other seven
  models are evaluated.
- The 214-record holdout is a same-source held-out shard, not an independent
  multicenter external validation cohort.
- Program labels are implementation references, not a clinical gold standard.

## Audited parameter and statistical record

The model roles, explicit EBM/XGBoost parameters, inverse-frequency class
weights, and fold-derived random seeds are recorded in
[`configs/model_audit.json`](configs/model_audit.json) and explained in
[`docs/MODEL_AUDIT.md`](docs/MODEL_AUDIT.md). Use base seed `42` with the
documented repeat/fold derivation; do not describe the pipeline as reusing one
fixed global seed everywhere.

For the fixed 60-feature deployment catalog, the EBM-versus-TreeSHAP rank
association is `rho=0.8978`, two-sided `P=2.583e-22`, with `n=60` ranked
features. This is explanation robustness evidence, not clinical or causal
validation.

## Repository layout

```text
configs/                 fixed schemas, selected features, experiment settings
experiment/annotation/   agreement analysis
experiment/deploy/       EBM backend
experiment/scripts/      preprocessing through revision validation
docs/                    data boundary and reproducibility notes
data/                    private-input layout only
```

## Citation

Citation metadata is provided in [CITATION.cff](CITATION.cff). The public code
URL is:

`https://github.com/Demetriusww/tcm-diabetes-syndrome-ebm`

## License

Source code: [MIT](LICENSE). Source data and derived patient-level tables:
not included; governed by their original agreements and licenses.
