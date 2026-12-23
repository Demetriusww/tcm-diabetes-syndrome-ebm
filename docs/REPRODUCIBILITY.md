# Reproducibility guide

## Scope

The public repository contains the experiment source, fixed 60-feature
deployment schema, model role definitions, and validation logic. It does not
contain controlled clinical data or patient-level outputs.

The final comparison has the following roles:

- **EBM**: primary classifier, native explanation model, and deployment backend.
- **XGBoost + TreeSHAP**: numerical comparator and cross-model explanation check only.
- **LR, SVM-RBF, RF, LightGBM, CatBoost, MLP**: fair comparison baselines that
  independently select their own feature count `k`.
- **TF-IDF + linear SVM/LR**: aligned text-input baseline.

The 214-record holdout is a held-out shard derived from the same TCM-SD data
ecosystem. It is not an independent multicenter external validation set.

The final eight-model protocol is `model_specific_k_v3_original_env`, recorded
in `configs/eight_model_protocol.json`. Every model runs the full nested 5x5
protocol: feature ranking by chi-square, inner 4-fold selection of `k` over
`{5, 8, 10, 15, 20, 30, 40, 50, 60, 71}` using that model's own inner
Macro F1, ties resolved toward the smaller `k`, and outer fitting on the
model-specific selected subset. All eight models share the same outer split
indices.

## Fixed analysis settings

All final scripts read the feature-selection grid and the deployment feature
count from `configs/experiment.json`. The candidate grid is fixed before outer
test evaluation. Feature ranking and `k` selection are performed only inside
each outer training partition.

The final revision has 60 selected deployment features. This fixed catalog is
provided in `configs/selected_features_final.json` and
`configs/deployment_feature_catalog_60.csv`. It must not be confused with the
per-fold feature lists, which can differ across nested folds.

## Inputs

Place private inputs according to `data/README.md`. At minimum, the main model
scripts expect these prebuilt tables under `experiment/outputs/`:

```text
dataset_final_6class.csv
dataset_external_test_6class.csv
feature_matrix_raw.csv
external_test_feature_matrix.csv
label_mapping_guideline.csv
```

These tables can be rebuilt from the licensed source data by running the
numbered preprocessing scripts in order, subject to the source-data license.

## Historical main-model revision sequence

Scripts `28–39` are the historical EBM main-model build, explanation, and
delivery chain. They are retained for provenance and for regenerating the
locked EBM artifacts. They are not the final eight-model comparison pipeline.
Run them from the repository root in the Python 3.10+ environment described by
`requirements-revision.txt`:

```powershell
python -m pip install -r requirements-revision.txt
python experiment/scripts/28_ebm_nested_main.py
python experiment/scripts/29_ebm_native_export.py
python experiment/scripts/30_validate_ebm_outputs.py
python experiment/scripts/31_k_sensitivity.py
python experiment/scripts/32_aligned_text_baseline.py
python experiment/scripts/33_rebuild_final_revision.py
python experiment/scripts/34_local_case_explanations.py
python experiment/scripts/35_treeshap_crosscheck.py
python experiment/scripts/36_build_revision_delivery.py
python experiment/scripts/37_validate_revision_delivery.py
python experiment/scripts/39_validate_model_audit.py
```

Scripts `28` and `31` are computationally expensive. Use the existing
checkpoint/resume options for local reruns. A smoke test is available only for
pipeline debugging and cannot be reported as study performance.

## Final eight-model comparison (benchmark protocol)

The final paper benchmark must run on the original artifact environment:
Python 3.9.13 with `numpy==1.26.4`, `pandas==1.4.4`,
`scikit-learn==1.0.2`, `scipy==1.9.1`, `xgboost==1.7.6`,
`interpret==0.4.1`, `matplotlib==3.5.2`, `joblib==1.1.0`,
`lightgbm==4.6.0`, and `catboost==1.2.10`. Install the locked package set with
`requirements-eight-model.txt`; the machine-readable version record is
`configs/environment_versions_artifact_build.json`.

The final pipeline is `41–44`. Run from the repository root:

```powershell
python -m pip install -r requirements-eight-model.txt
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage environment
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage ebm-gate
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage fit --threads 1
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage holdout --threads 1
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage analyze --threads 1
python experiment/scripts/42_validate_eight_model_delivery.py
python experiment/scripts/43_ebm_native_waterfall_figures.py
python experiment/scripts/44_ebm_global_shap_style_figures.py
```

The `ebm-gate` stage is a hard gate. The EBM results must reproduce the locked
`nested_summary`, `holdout_summary`, and `outer_fold_selected_features` at
`atol=0`, and the `k` assertion must be `{"60": 25}`. Only when
`ebm_gate_check.json` reports `status="passed"` and
`paper_results_usable=true` may XGBoost and the six baselines be fitted. The
gate also asserts that all 25 outer splits use the same patient IDs as the
reference protocol. Script `42` validates checkpoints, `k` selection records,
OOF/holdout metrics, confidence intervals, and McNemar / paired permutation /
DeLong tests with Holm correction. Scripts `43` and `44` regenerate the EBM
native waterfall and global SHAP-style figures.

## Parameters, weights, and random seeds

The exact model parameters and class-weight formula are recorded in
`configs/model_audit.json` and `docs/MODEL_AUDIT.md`. The pipeline is
deterministic, but the outer split, inner split, inner model, and outer model
seeds are derived from base seed 42 using repeat and fold identifiers. The
final deployment model uses seed 42.

For the eight-model comparison, every model uses the same seed derivation:
`outer_split_seed = 42 + repeat * 101`,
`inner_split_seed = outer_split_seed + outer_fold * 17`, and
`inner_model_seed = inner_split_seed + inner_fold`. Because the outer split
seed depends only on the repeat, all eight models share identical outer
train/test partitions.

Do not report that one fixed global seed was reused throughout. Run
`python experiment/scripts/39_validate_model_audit.py` to compare the audit
record with the executable source settings and verify the reported two-sided
Spearman statistic.

The original revision artifacts were generated under Python 3.9.13 with
`interpret==0.4.1` and `xgboost==1.7.6`. Those artifact-build pins are kept
separately in `requirements-artifact-build.txt`; the current pipeline pins in
`requirements-revision.txt` must not overwrite the artifact provenance.

## Annotation consistency

The raw agreement analysis can be reproduced with:

```powershell
python experiment/annotation/analyze_annotations.py `
  --data-dir data/annotations `
  --out-dir outputs/annotation
```

This produces first- and second-round Cohen's kappa, percentage agreement,
class-level metrics, and confusion matrices. Program comparisons are descriptive
implementation checks, not a clinical gold standard.

The final locked labels require the private expert-adjudication file described
in `docs/annotation_protocol.md`. That file is excluded from version control.
After the private file has been prepared:

```powershell
python experiment/annotation/lock_final_labels.py `
  --merged outputs/annotation/合并标注明细.csv `
  --adjudication data/private/expert_adjudication.csv `
  --out-dir outputs/annotation_final
```

This verifies complete adjudication coverage, explicitly marks consensus
overrides, locks one final label per record, and recomputes fixed-label
agreement metrics and confusion matrices.

## Verification

Before reporting results:

```powershell
python -m compileall -q experiment
python experiment/scripts/37_validate_revision_delivery.py
```

Also verify that no private files are staged:

```powershell
git status --short
git ls-files
```

Generated files and all clinical inputs are ignored by `.gitignore`.

## Reporting boundaries

- Do not state that EBM has the highest observed predictive performance.
  XGBoost has higher OOF accuracy and macro-F1 in the rerun.
- EBM is selected for native interpretability, deployment consistency, and
  competitive performance.
- Do not call the 214 records an independent external or multicenter cohort.
- Do not describe agreement with program-generated labels as clinical accuracy.
- The 60-feature deployment catalog is fixed for the application; per-fold
  nested feature lists remain fold-specific.
- EBM-versus-TreeSHAP rank agreement is explanation robustness evidence. The
  Spearman `n` is the number of ranked features, not the number of patients.
