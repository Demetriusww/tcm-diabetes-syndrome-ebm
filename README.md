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
| Cross-model check | XGBoost + TreeSHAP | Numerical comparison and explanation robustness only |
| Text baseline | TF-IDF + linear SVM/LR | Input-modality comparison on aligned outer folds |

EBM is **not** claimed to have the highest observed predictive accuracy. In the
revised rerun, XGBoost has higher OOF accuracy and macro-F1. EBM is retained as
the primary model because it provides a native explanation interface, stable
deployment semantics, and competitive performance.

## What is included

- numbered preprocessing, modeling, statistics, explanation, and validation scripts;
- the final fixed 60-feature deployment catalog;
- the 71-item input feature schema;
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

Use Python 3.10 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-revision.txt
python -m compileall -q experiment
```

The controlled inputs are intentionally absent. After approved access and
local preparation, follow [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Reproducibility invariants

- Feature ranking and candidate-`k` selection occur inside each outer training
  partition.
- The common candidate grid and primary deployment count are defined only in
  [`configs/experiment.json`](configs/experiment.json).
- The final deployment feature catalog contains exactly 60 unique features.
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
