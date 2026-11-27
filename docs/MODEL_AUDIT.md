# Model, weight, seed, and explanation audit

The machine-readable record is `configs/model_audit.json`. The values below
were checked against the executable settings in
`experiment/scripts/28_ebm_nested_main.py`.

## Model roles

- EBM is the primary classifier, native explanation model, and deployment backend.
- XGBoost is a numerical comparator; its TreeSHAP output is used only as a
  cross-model explanation check.
- XGBoost is not part of the serving path.

## EBM parameters

The outer model explicitly sets `outer_bags=8`, `inner_bags=0`,
`interactions=0`, `max_rounds=2000`, `early_stopping_rounds=50`, and
`min_samples_leaf=5`.

The inner candidate-`k` model sets `outer_bags=1`, `inner_bags=0`,
`interactions=0`, `max_rounds=300`, `early_stopping_rounds=20`, and
`min_samples_leaf=5`.

Under `interpret==0.4.1`, the artifact-effective defaults are
`learning_rate=0.01`, `max_leaves=3`, `max_bins=256`, `validation_size=0.15`,
and `n_jobs=-2`. These are documented defaults, not arguments explicitly
passed by the experiment script.

## XGBoost parameters

The comparator explicitly sets `n_estimators=500`, `max_depth=4`,
`learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`,
`min_child_weight=1`, `objective="multi:softprob"`, `tree_method="hist"`,
`eval_metric="mlogloss"`, and `n_jobs=-1`.

For six-class `multi:softprob`, `n_estimators=500` means 500 boosting rounds.
One tree is fitted per class in each round, so this is 3000 fitted trees, not
500 trees in total.

## Class weights

Every training partition uses inverse-frequency weights:

```text
w_i = n_samples / (n_classes * count(y_i))
```

This applies to inner candidate-`k` selection, outer-fold EBM fitting,
outer-fold XGBoost fitting, and final deployment fitting.

## Randomness

The experiment is deterministic but does not reuse one global random seed
everywhere. Base seed 42 is expanded as follows:

```text
outer_split_seed = 42 + repeat * 101
inner_split_seed = outer_split_seed + outer_fold * 17
inner_model_seed = inner_split_seed + inner_fold
outer_model_seed = outer_split_seed + outer_fold
deployment_model_seed = 42
bootstrap_and_permutation_rng = numpy.random.default_rng(42)
```

Use this derivation when describing randomness. Do not write that one fixed
global random seed was used throughout.

## Explanation robustness result

On the fixed 60-feature deployment catalog, the two-sided Spearman test for
EBM global importance versus XGBoost TreeSHAP global importance is:

```text
rho = 0.8977539087704194
P   = 2.5833450998541894e-22
n   = 60
df  = 58
t   = 15.521296563650798
```

There are rank ties involving 2 EBM items and 6 TreeSHAP items. Top-5 overlap
is 4/5 and Top-10 overlap is 6/10.

The sample unit for `n=60` is the ranked feature list, not 60 patients. Rank
agreement supports explanation robustness only; it is not clinical validation
or causal evidence.

## Reproduce the source audit

```powershell
python experiment/scripts/39_validate_model_audit.py
```
