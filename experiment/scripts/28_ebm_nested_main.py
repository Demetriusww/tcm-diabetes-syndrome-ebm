# -*- coding: utf-8 -*-
"""Nested-CV experiment with EBM as the fixed primary model.

The outer test fold is never used by feature ranking, k selection, or model
fitting.  Each inner training fold performs its own chi-square ranking.  An
XGBoost model follows the identical nested protocol and is used only as a
cross-model comparator and TreeSHAP robustness check.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import binomtest, norm, spearmanr
from sklearn.feature_selection import chi2
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from config_common import (
    CANDIDATE_FEATURE_COUNTS,
    PRIMARY_FEATURE_COUNT,
    RANDOM_STATE,
)

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "experiment" / "outputs"
OUT_DIR = ROOT / "experiment" / "outputs_ebm_main"
FIG_DIR = OUT_DIR / "figures"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"

CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]
MODEL_ORDER = ["EBM", "XGBoost"]
CANDIDATE_K = CANDIDATE_FEATURE_COUNTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true", default=True)
    return parser.parse_args()


def setup_fonts() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def ensure_dirs() -> None:
    for path in [OUT_DIR, FIG_DIR, CHECKPOINT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_inputs() -> Tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    List[str],
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    train_labels = pd.read_csv(
        INPUT_DIR / "dataset_final_6class.csv",
        encoding="utf-8-sig",
        usecols=["user_id", "syndrome_guideline"],
    )
    holdout_labels = pd.read_csv(
        INPUT_DIR / "dataset_external_test_6class.csv",
        encoding="utf-8-sig",
        usecols=["user_id", "syndrome_guideline"],
    )
    feature_matrix = pd.read_csv(
        INPUT_DIR / "feature_matrix_raw.csv",
        encoding="utf-8-sig",
    )
    holdout_feature_matrix = pd.read_csv(
        INPUT_DIR / "external_test_feature_matrix.csv",
        encoding="utf-8-sig",
    )
    feature_matrix["user_id"] = feature_matrix["user_id"].astype(str)
    holdout_feature_matrix["user_id"] = holdout_feature_matrix["user_id"].astype(str)
    train_labels["user_id"] = train_labels["user_id"].astype(str)
    holdout_labels["user_id"] = holdout_labels["user_id"].astype(str)

    feature_names = [
        col[:-6]
        for col in feature_matrix.columns
        if col.endswith("_match") and col[:-6] in feature_matrix.columns
    ]
    if len(feature_names) != 71:
        raise RuntimeError(f"Expected 71 binary features, found {len(feature_names)}")
    if feature_matrix[feature_names].isna().any().any():
        raise RuntimeError("Binary feature matrix contains missing values")
    values = set(np.unique(feature_matrix[feature_names].to_numpy()).tolist())
    if not values.issubset({0, 1}):
        raise RuntimeError(f"Unexpected non-binary feature values: {values}")
    if not set(feature_names).issubset(holdout_feature_matrix.columns):
        raise RuntimeError("Training and holdout feature matrices use different features")

    train = train_labels.merge(
        feature_matrix[["user_id"] + feature_names],
        on="user_id",
        how="left",
        validate="one_to_one",
    )
    holdout = holdout_labels.merge(
        holdout_feature_matrix[["user_id"] + feature_names],
        on="user_id",
        how="left",
        validate="one_to_one",
    )
    if train[feature_names].isna().any().any():
        raise RuntimeError("Some training labels could not be mapped to features")
    if holdout[feature_names].isna().any().any():
        raise RuntimeError("Some holdout labels could not be mapped to features")

    missing_train = sorted(set(CLASS_ORDER) - set(train["syndrome_guideline"]))
    missing_holdout = sorted(set(CLASS_ORDER) - set(holdout["syndrome_guideline"]))
    if missing_train or missing_holdout:
        raise RuntimeError(
            f"Missing classes: train={missing_train}, holdout={missing_holdout}"
        )

    train = train.sort_values("user_id").reset_index(drop=True)
    holdout = holdout.sort_values("user_id").reset_index(drop=True)
    class_to_idx = {name: idx for idx, name in enumerate(CLASS_ORDER)}
    y = train["syndrome_guideline"].map(class_to_idx).to_numpy(dtype=int)
    y_holdout = holdout["syndrome_guideline"].map(class_to_idx).to_numpy(dtype=int)
    X = train[feature_names].to_numpy(dtype=np.int8)
    X_holdout = holdout[feature_names].to_numpy(dtype=np.int8)
    user_ids = train["user_id"].to_numpy(dtype=str)
    holdout_ids = holdout["user_id"].to_numpy(dtype=str)
    return (
        train,
        X,
        y,
        user_ids,
        feature_names,
        holdout,
        X_holdout,
        y_holdout,
        holdout_ids,
    )


def balanced_weights(y: np.ndarray, n_classes: int = 6) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * counts[y])


def rank_features_chi2(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return feature indices ranked only from the supplied training data."""
    scores, _ = chi2(X, y)
    scores = np.nan_to_num(scores, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
    return np.argsort(-scores, kind="mergesort")


def ebm_model(seed: int = RANDOM_STATE, inner: bool = False):
    from interpret.glassbox import ExplainableBoostingClassifier

    if inner:
        return ExplainableBoostingClassifier(
            random_state=seed,
            outer_bags=1,
            inner_bags=0,
            interactions=0,
            max_rounds=300,
            early_stopping_rounds=20,
            min_samples_leaf=5,
        )
    return ExplainableBoostingClassifier(
        random_state=seed,
        outer_bags=8,
        inner_bags=0,
        interactions=0,
        max_rounds=2000,
        early_stopping_rounds=50,
        min_samples_leaf=5,
    )


def xgb_model(seed: int = RANDOM_STATE):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        objective="multi:softprob",
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
    )


def ordered_proba(model: Any, X: np.ndarray, n_classes: int = 6) -> np.ndarray:
    raw = np.asarray(model.predict_proba(X), dtype=float)
    # interpret 0.7 wraps the six legacy EBM class probabilities as
    # (n_samples, n_classes, 2), while decision_function still returns the
    # original multiclass logits. Recover the probabilities from those logits
    # instead of interpreting the malformed nested array as class scores.
    if raw.ndim == 3 and hasattr(model, "decision_function"):
        logits = np.asarray(model.decision_function(X), dtype=float)
        if logits.shape != (len(X), n_classes):
            raise RuntimeError(
                "EBM predict_proba is nested and decision_function has an "
                f"unexpected shape: {logits.shape}"
            )
        logits -= np.max(logits, axis=1, keepdims=True)
        raw = np.exp(logits)
        raw /= raw.sum(axis=1, keepdims=True)
    if raw.ndim != 2:
        raise RuntimeError(
            f"Model predict_proba returned unexpected shape: {raw.shape}"
        )
    classes = np.asarray(model.classes_, dtype=int)
    ordered = np.zeros((len(X), n_classes), dtype=float)
    for source_col, class_idx in enumerate(classes):
        ordered[:, class_idx] = raw[:, source_col]
    row_sums = ordered.sum(axis=1)
    if np.any(row_sums <= 0):
        raise RuntimeError("A model produced an invalid probability row")
    ordered /= row_sums[:, None]
    return ordered


def safe_macro_auc(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_classes: int = 6,
) -> float:
    aucs = []
    for class_idx in range(n_classes):
        binary = (y_true == class_idx).astype(int)
        if len(np.unique(binary)) == 2:
            aucs.append(float(roc_auc_score(binary, proba[:, class_idx])))
    return float(np.mean(aucs)) if aucs else float("nan")


def metric_record(
    y_true: np.ndarray,
    proba: np.ndarray,
) -> Dict[str, float]:
    y_pred = np.argmax(proba, axis=1)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        labels=list(range(len(CLASS_ORDER))),
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                labels=list(range(len(CLASS_ORDER))),
                zero_division=0,
            )
        ),
        "macro_auc": safe_macro_auc(y_true, proba),
    }


def per_class_record(
    y_true: np.ndarray,
    proba: np.ndarray,
) -> List[Dict[str, Any]]:
    y_pred = np.argmax(proba, axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_ORDER))),
        average=None,
        zero_division=0,
    )
    rows = []
    for class_idx, cls in enumerate(CLASS_ORDER):
        rows.append(
            {
                "syndrome": cls,
                "precision": float(precision[class_idx]),
                "recall": float(recall[class_idx]),
                "f1": float(f1[class_idx]),
                "support": int(support[class_idx]),
            }
        )
    return rows


def select_k_nested(
    X_train: np.ndarray,
    y_train: np.ndarray,
    candidate_k: Sequence[int],
    inner_splits: int,
    seed: int,
    outer_repeat: int,
    outer_fold: int,
) -> Tuple[int, pd.DataFrame]:
    splitter = StratifiedKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=seed,
    )
    score_rows: List[Dict[str, Any]] = []
    score_values = {k: [] for k in candidate_k}

    for inner_fold, (inner_train_idx, inner_valid_idx) in enumerate(
        splitter.split(X_train, y_train),
        start=1,
    ):
        X_inner_train = X_train[inner_train_idx]
        y_inner_train = y_train[inner_train_idx]
        X_inner_valid = X_train[inner_valid_idx]
        y_inner_valid = y_train[inner_valid_idx]
        ranked = rank_features_chi2(X_inner_train, y_inner_train)
        weights = balanced_weights(y_inner_train)

        for k in candidate_k:
            selected = ranked[:k]
            model = ebm_model(seed=seed + inner_fold, inner=True)
            model.fit(
                X_inner_train[:, selected],
                y_inner_train,
                sample_weight=weights,
            )
            proba = ordered_proba(model, X_inner_valid[:, selected])
            macro_f1 = f1_score(
                y_inner_valid,
                np.argmax(proba, axis=1),
                average="macro",
                labels=list(range(len(CLASS_ORDER))),
                zero_division=0,
            )
            score_values[k].append(float(macro_f1))
            score_rows.append(
                {
                    "repeat": outer_repeat,
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "k": k,
                    "macro_f1": float(macro_f1),
                }
            )

    means = {k: float(np.mean(values)) for k, values in score_values.items()}
    chosen = max(candidate_k, key=lambda k: (means[k], -k))
    summary = pd.DataFrame(score_rows)
    return chosen, summary


def fit_final_pair(
    X_train: np.ndarray,
    y_train: np.ndarray,
    selected: np.ndarray,
    seed: int,
) -> Tuple[Any, Any]:
    weights = balanced_weights(y_train)
    primary = ebm_model(seed=seed, inner=False)
    comparator = xgb_model(seed=seed)
    primary.fit(X_train[:, selected], y_train, sample_weight=weights)
    comparator.fit(X_train[:, selected], y_train, sample_weight=weights)
    return primary, comparator


def checkpoint_path(repeat: int, fold: int) -> Path:
    return CHECKPOINT_DIR / f"outer_repeat_{repeat:02d}_fold_{fold:02d}.joblib"


def run_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    user_ids: np.ndarray,
    feature_names: List[str],
    repeats: int,
    outer_folds: int,
    inner_folds: int,
    candidate_k: Sequence[int],
    smoke: bool,
    resume: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_rows: List[Dict[str, Any]] = []
    fold_metric_rows: List[Dict[str, Any]] = []
    inner_score_frames: List[pd.DataFrame] = []
    selected_rows: List[Dict[str, Any]] = []

    for repeat in range(1, repeats + 1):
        outer_seed = RANDOM_STATE + repeat * 101
        outer = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=outer_seed,
        )
        for fold, (train_idx, test_idx) in enumerate(
            outer.split(X, y),
            start=1,
        ):
            ckpt = checkpoint_path(repeat, fold)
            if resume and ckpt.exists():
                payload = joblib.load(ckpt)
                print(
                    f"[resume] repeat={repeat} fold={fold} "
                    f"k={payload['k']}",
                    flush=True,
                )
            else:
                start = time.time()
                X_outer_train = X[train_idx]
                y_outer_train = y[train_idx]
                chosen_k, inner_scores = select_k_nested(
                    X_outer_train,
                    y_outer_train,
                    candidate_k,
                    inner_folds,
                    seed=outer_seed + fold * 17,
                    outer_repeat=repeat,
                    outer_fold=fold,
                )
                ranked_outer = rank_features_chi2(X_outer_train, y_outer_train)
                selected = ranked_outer[:chosen_k]
                ebm, xgb = fit_final_pair(
                    X_outer_train,
                    y_outer_train,
                    selected,
                    seed=outer_seed + fold,
                )
                X_test_selected = X[test_idx][:, selected]
                proba_map = {
                    "EBM": ordered_proba(ebm, X_test_selected),
                    "XGBoost": ordered_proba(xgb, X_test_selected),
                }
                payload = {
                    "repeat": repeat,
                    "fold": fold,
                    "k": chosen_k,
                    "selected_indices": selected,
                    "selected_features": [feature_names[i] for i in selected],
                    "train_indices": train_idx,
                    "test_indices": test_idx,
                    "proba_map": proba_map,
                    "inner_scores": inner_scores,
                    "elapsed_seconds": time.time() - start,
                }
                joblib.dump(payload, ckpt)
                print(
                    f"[done] repeat={repeat} fold={fold} k={chosen_k} "
                    f"time={payload['elapsed_seconds']:.1f}s",
                    flush=True,
                )

            inner_score_frames.append(payload["inner_scores"])
            chosen_k = int(payload["k"])
            selected = np.asarray(payload["selected_indices"], dtype=int)
            test_idx = np.asarray(payload["test_indices"], dtype=int)
            for rank, feature_idx in enumerate(selected, start=1):
                selected_rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": int(payload["fold"]),
                        "k": chosen_k,
                        "rank": rank,
                        "feature": feature_names[int(feature_idx)],
                    }
                )
            for model_name in MODEL_ORDER:
                proba = np.asarray(payload["proba_map"][model_name], dtype=float)
                metrics = metric_record(y[test_idx], proba)
                metric_row = {
                    "repeat": repeat,
                    "outer_fold": int(payload["fold"]),
                    "model": model_name,
                    "k": chosen_k,
                    "n_test": len(test_idx),
                    **metrics,
                }
                fold_metric_rows.append(metric_row)
                y_pred = np.argmax(proba, axis=1)
                for row_idx, dataset_idx in enumerate(test_idx):
                    row = {
                        "repeat": repeat,
                        "outer_fold": int(payload["fold"]),
                        "model": model_name,
                        "user_id": user_ids[dataset_idx],
                        "y_true": int(y[dataset_idx]),
                        "y_true_label": CLASS_ORDER[int(y[dataset_idx])],
                        "y_pred": int(y_pred[row_idx]),
                        "y_pred_label": CLASS_ORDER[int(y_pred[row_idx])],
                        "correct": bool(y_pred[row_idx] == y[dataset_idx]),
                    }
                    for class_idx, cls in enumerate(CLASS_ORDER):
                        row[f"prob_{cls}"] = float(proba[row_idx, class_idx])
                    prediction_rows.append(row)

            if smoke:
                print("[smoke] stopping after the first outer fold", flush=True)
                return (
                    pd.DataFrame(prediction_rows),
                    pd.DataFrame(fold_metric_rows),
                    pd.concat(inner_score_frames, ignore_index=True),
                    pd.DataFrame(selected_rows),
                )

    return (
        pd.DataFrame(prediction_rows),
        pd.DataFrame(fold_metric_rows),
        pd.concat(inner_score_frames, ignore_index=True),
        pd.DataFrame(selected_rows),
    )


def extract_prediction_arrays(
    pred_df: pd.DataFrame,
    model_name: str,
    repeat: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sub = pred_df[pred_df["model"] == model_name].copy()
    if repeat is not None:
        sub = sub[sub["repeat"] == repeat]
    sub = sub.sort_values("user_id")
    y_true = sub["y_true"].to_numpy(dtype=int)
    y_pred = sub["y_pred"].to_numpy(dtype=int)
    proba = sub[[f"prob_{cls}" for cls in CLASS_ORDER]].to_numpy(dtype=float)
    return y_true, y_pred, proba


def exact_mcnemar_p(b_count: int, c_count: int) -> float:
    total = b_count + c_count
    if total == 0:
        return 1.0
    return float(
        binomtest(
            min(b_count, c_count),
            total,
            p=0.5,
            alternative="two-sided",
        ).pvalue
    )


def mcnemar_comparison(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    dataset_name: str,
) -> pd.DataFrame:
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b_count = int(np.sum(correct_a & ~correct_b))
    c_count = int(np.sum(~correct_a & correct_b))
    p_value = exact_mcnemar_p(b_count, c_count)
    return pd.DataFrame(
        [
            {
                "dataset": dataset_name,
                "model_a": "EBM",
                "model_b": "XGBoost",
                "n": len(y_true),
                "accuracy_ebm": float(np.mean(correct_a)),
                "accuracy_xgb": float(np.mean(correct_b)),
                "delta_accuracy_ebm_minus_xgb": float(
                    np.mean(correct_a) - np.mean(correct_b)
                ),
                "ebm_only_correct": b_count,
                "xgb_only_correct": c_count,
                "p_value_exact": p_value,
            }
        ]
    )


def compute_auc_components(
    y_binary: np.ndarray,
    scores: np.ndarray,
) -> Tuple[int, int, np.ndarray, np.ndarray, float]:
    positive = scores[y_binary == 1]
    negative = scores[y_binary == 0]
    n_pos = len(positive)
    n_neg = len(negative)
    psi_pos = (positive[:, None] > negative[None, :]) + 0.5 * (
        positive[:, None] == negative[None, :]
    )
    psi_neg = (negative[:, None] > positive[None, :]) + 0.5 * (
        negative[:, None] == positive[None, :]
    )
    a = psi_pos.mean(axis=1)
    b = psi_neg.mean(axis=1)
    auc_value = float(a.mean())
    return n_pos, n_neg, a, b, auc_value


def delong_pair(
    n_pos: int,
    n_neg: int,
    a1: np.ndarray,
    b1: np.ndarray,
    auc1: float,
    a2: np.ndarray,
    b2: np.ndarray,
    auc2: float,
    return_boundary_note: bool = False,
) -> Tuple[float, float] | Tuple[float, float, str]:
    var1 = (
        float(np.sum((a1 - auc1) ** 2) / (n_pos - 1)) / n_pos
        + float(np.sum((b1 - auc1) ** 2) / (n_neg - 1)) / n_neg
    )
    var2 = (
        float(np.sum((a2 - auc2) ** 2) / (n_pos - 1)) / n_pos
        + float(np.sum((b2 - auc2) ** 2) / (n_neg - 1)) / n_neg
    )
    covariance = (
        float(np.sum((a1 - auc1) * (a2 - auc2)) / (n_pos - 1)) / n_pos
        + float(np.sum((b1 - auc1) * (b2 - auc2)) / (n_neg - 1)) / n_neg
    )
    variance_diff = var1 + var2 - 2 * covariance
    if variance_diff <= 0:
        if np.isclose(auc1, auc2, rtol=0.0, atol=1e-12):
            if return_boundary_note:
                return 0.0, 1.0, "zero_variance_equal_auc_p1"
            return 0.0, 1.0
        if return_boundary_note:
            return float("nan"), float("nan"), "zero_variance_unequal_auc"
        return float("nan"), float("nan")
    z_value = (auc1 - auc2) / np.sqrt(variance_diff)
    p_value = 2 * (1 - norm.cdf(abs(z_value)))
    if return_boundary_note:
        return float(z_value), float(p_value), ""
    return float(z_value), float(p_value)


def delong_comparison(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    dataset_name: str,
) -> pd.DataFrame:
    rows = []
    for class_idx, cls in enumerate(CLASS_ORDER):
        y_binary = (y_true == class_idx).astype(int)
        n_pos, n_neg, a1, b1, auc1 = compute_auc_components(
            y_binary,
            proba_a[:, class_idx],
        )
        _, _, a2, b2, auc2 = compute_auc_components(
            y_binary,
            proba_b[:, class_idx],
        )
        z_value, p_value = delong_pair(
            n_pos,
            n_neg,
            a1,
            b1,
            auc1,
            a2,
            b2,
            auc2,
        )
        rows.append(
            {
                "dataset": dataset_name,
                "syndrome": cls,
                "auc_ebm": auc1,
                "auc_xgb": auc2,
                "delta_auc_ebm_minus_xgb": auc1 - auc2,
                "z": z_value,
                "p_value": p_value,
            }
        )
    result = pd.DataFrame(rows)
    result["p_bonferroni"] = np.minimum(1.0, result["p_value"] * len(CLASS_ORDER))
    return result


def macro_f1_delta_tests(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    dataset_name: str,
    n_bootstrap: int,
    n_permutations: int,
) -> pd.DataFrame:
    def macro_f1(pred: np.ndarray, indices: np.ndarray | None = None) -> float:
        if indices is None:
            return float(
                f1_score(
                    y_true,
                    pred,
                    average="macro",
                    labels=list(range(len(CLASS_ORDER))),
                    zero_division=0,
                )
            )
        return float(
            f1_score(
                y_true[indices],
                pred[indices],
                average="macro",
                labels=list(range(len(CLASS_ORDER))),
                zero_division=0,
            )
        )

    observed = macro_f1(pred_a) - macro_f1(pred_b)
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    bootstrap_deltas = np.empty(n_bootstrap, dtype=float)
    for idx in range(n_bootstrap):
        sample = rng.integers(0, n, size=n)
        bootstrap_deltas[idx] = macro_f1(pred_a, sample) - macro_f1(pred_b, sample)
    ci_low, ci_high = np.percentile(bootstrap_deltas, [2.5, 97.5])

    permutation_deltas = np.empty(n_permutations, dtype=float)
    for idx in range(n_permutations):
        swap = rng.random(n) < 0.5
        perm_a = np.where(swap, pred_b, pred_a)
        perm_b = np.where(swap, pred_a, pred_b)
        permutation_deltas[idx] = macro_f1(perm_a) - macro_f1(perm_b)
    p_permutation = float(
        (1 + np.sum(np.abs(permutation_deltas) >= abs(observed)))
        / (n_permutations + 1)
    )
    return pd.DataFrame(
        [
            {
                "dataset": dataset_name,
                "comparison": "EBM minus XGBoost",
                "macro_f1_ebm": macro_f1(pred_a),
                "macro_f1_xgb": macro_f1(pred_b),
                "delta_macro_f1": observed,
                "bootstrap_ci_low": float(ci_low),
                "bootstrap_ci_high": float(ci_high),
                "p_paired_permutation": p_permutation,
                "n_bootstrap": n_bootstrap,
                "n_permutations": n_permutations,
            }
        ]
    )


def bootstrap_metrics_and_classes(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_boot: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    point = metric_record(y_true, proba)
    point_classes = per_class_record(y_true, proba)
    boot_metrics = {key: np.empty(n_boot, dtype=float) for key in point}
    boot_classes = {
        cls: {key: np.empty(n_boot, dtype=float) for key in ["precision", "recall", "f1"]}
        for cls in CLASS_ORDER
    }
    for boot_idx in range(n_boot):
        sample = rng.integers(0, n, size=n)
        boot_proba = proba[sample]
        boot_y = y_true[sample]
        metrics = metric_record(boot_y, boot_proba)
        for key in point:
            boot_metrics[key][boot_idx] = metrics[key]
        class_rows = per_class_record(boot_y, boot_proba)
        for class_idx, row in enumerate(class_rows):
            cls = CLASS_ORDER[class_idx]
            for key in ["precision", "recall", "f1"]:
                boot_classes[cls][key][boot_idx] = row[key]

    metric_rows = []
    for metric_name, estimate in point.items():
        lo, hi = np.nanpercentile(boot_metrics[metric_name], [2.5, 97.5])
        metric_rows.append(
            {
                "metric": metric_name,
                "estimate": estimate,
                "ci_low": float(lo),
                "ci_high": float(hi),
                "n_bootstrap": n_boot,
            }
        )
    class_rows_out = []
    for class_idx, row in enumerate(point_classes):
        cls = CLASS_ORDER[class_idx]
        out = {
            "syndrome": cls,
            "support": row["support"],
        }
        for metric_name in ["precision", "recall", "f1"]:
            values = boot_classes[cls][metric_name]
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
            out[metric_name] = row[metric_name]
            out[f"{metric_name}_ci_low"] = float(lo)
            out[f"{metric_name}_ci_high"] = float(hi)
        class_rows_out.append(out)
    return pd.DataFrame(metric_rows), pd.DataFrame(class_rows_out)


def summarize_predictions(
    pred_df: pd.DataFrame,
    fold_metrics_df: pd.DataFrame,
    repeats: int,
    n_boot: int,
    is_holdout: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    class_rows = []
    ci_rows = []
    repeat_rows = []
    for model_name in MODEL_ORDER:
        repeat_metrics = []
        for repeat in range(1, repeats + 1):
            y_true, _, proba = extract_prediction_arrays(
                pred_df,
                model_name,
                repeat=repeat if not is_holdout else None,
            )
            record = metric_record(y_true, proba)
            record.update({"model": model_name, "repeat": repeat})
            repeat_metrics.append(record)
            repeat_rows.append(record)
        repeat_df = pd.DataFrame(repeat_metrics)
        row = {"model": model_name, "n_repeats": repeats}
        for metric_name in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "macro_auc",
        ]:
            values = repeat_df[metric_name].to_numpy(dtype=float)
            row[f"{metric_name}_mean"] = float(np.nanmean(values))
            row[f"{metric_name}_sd"] = float(np.nanstd(values, ddof=1))
            row[f"{metric_name}_ci_low"] = float(np.nanpercentile(values, 2.5))
            row[f"{metric_name}_ci_high"] = float(np.nanpercentile(values, 97.5))
            ci_rows.append(
                {
                    "dataset": "holdout" if is_holdout else "nested_oof_repeats",
                    "model": model_name,
                    "metric": metric_name,
                    "class": "",
                    "estimate": float(np.nanmean(values)),
                    "ci_low": float(np.nanpercentile(values, 2.5)),
                    "ci_high": float(np.nanpercentile(values, 97.5)),
                    "method": "percentile across repeated outer CV",
                    "n_resamples": repeats,
                }
            )
        summary_rows.append(row)

        if not is_holdout:
            y_true, _, proba = extract_prediction_arrays(
                pred_df,
                model_name,
                repeat=1,
            )
        else:
            y_true, _, proba = extract_prediction_arrays(pred_df, model_name)
        boot_metrics, boot_classes = bootstrap_metrics_and_classes(
            y_true,
            proba,
            n_boot,
        )
        boot_metrics.insert(0, "model", model_name)
        boot_classes.insert(0, "model", model_name)
        for _, metric_row in boot_metrics.iterrows():
            ci_rows.append(
                {
                    "dataset": "holdout" if is_holdout else "nested_oof_repeat1",
                    "model": model_name,
                    "metric": metric_row["metric"],
                    "class": "",
                    "estimate": metric_row["estimate"],
                    "ci_low": metric_row["ci_low"],
                    "ci_high": metric_row["ci_high"],
                    "method": "patient-level bootstrap",
                    "n_resamples": metric_row["n_bootstrap"],
                }
            )
        for _, class_row in boot_classes.iterrows():
            out = dict(class_row)
            out["model"] = model_name
            out["dataset"] = "holdout" if is_holdout else "nested_oof_repeat1"
            class_rows.append(out)
            ci_rows.append(
                {
                    "dataset": out["dataset"],
                    "model": model_name,
                    "metric": "f1",
                    "class": out["syndrome"],
                    "estimate": out["f1"],
                    "ci_low": out["f1_ci_low"],
                    "ci_high": out["f1_ci_high"],
                    "method": "patient-level bootstrap",
                    "n_resamples": n_boot,
                }
            )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(class_rows),
        pd.DataFrame(ci_rows),
        pd.DataFrame(repeat_rows),
    )


def confusion_tables(
    pred_df: pd.DataFrame,
    repeat: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts_rows = []
    normalized_rows = []
    long_rows = []
    for model_name in MODEL_ORDER:
        y_true, y_pred, _ = extract_prediction_arrays(
            pred_df,
            model_name,
            repeat=repeat,
        )
        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_ORDER))),
        )
        row_sums = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix, dtype=float),
            where=row_sums != 0,
        )
        counts_rows.append(
            {"model": model_name, **{
                f"pred_{pred_cls}": matrix[true_idx].tolist()
                for true_idx, pred_cls in enumerate(CLASS_ORDER)
            }}
        )
        normalized_rows.append(
            {"model": model_name, **{
                f"pred_{pred_cls}": normalized[true_idx].tolist()
                for true_idx, pred_cls in enumerate(CLASS_ORDER)
            }}
        )
        for true_idx, true_cls in enumerate(CLASS_ORDER):
            for pred_idx, pred_cls in enumerate(CLASS_ORDER):
                long_rows.append(
                    {
                        "model": model_name,
                        "true_label": true_cls,
                        "predicted_label": pred_cls,
                        "count": int(matrix[true_idx, pred_idx]),
                        "row_normalized": float(normalized[true_idx, pred_idx]),
                    }
                )
    return (
        pd.DataFrame(counts_rows),
        pd.DataFrame(normalized_rows),
        pd.DataFrame(long_rows),
    )


def feature_stability(selected_df: pd.DataFrame, repeats: int) -> pd.DataFrame:
    n_runs = repeats * selected_df["outer_fold"].max()
    result = (
        selected_df.groupby("feature")
        .agg(
            selected_runs=("outer_fold", "size"),
            mean_rank=("rank", "mean"),
            best_rank=("rank", "min"),
            worst_rank=("rank", "max"),
        )
        .reset_index()
    )
    result["selection_frequency"] = result["selected_runs"] / n_runs
    k_mode = (
        selected_df.groupby(["repeat", "outer_fold"])["k"]
        .first()
        .value_counts()
        .sort_values(ascending=False)
    )
    return result.sort_values(
        ["selected_runs", "mean_rank", "best_rank"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def top_ebm_importance(model: Any, feature_names: Sequence[str]) -> pd.DataFrame:
    raw = np.asarray(model.term_importances(), dtype=float)
    terms = model.term_features_
    if raw.ndim == 2:
        values = raw.mean(axis=1) if raw.shape[0] == len(terms) else raw.mean(axis=0)
    else:
        values = raw
    rows = []
    for term, value in zip(terms, values):
        term_name = " & ".join(feature_names[int(idx)] for idx in term)
        rows.append({"feature": term_name, "ebm_importance": float(value)})
    return pd.DataFrame(rows).sort_values(
        "ebm_importance",
        ascending=False,
    ).reset_index(drop=True)


def tree_shap_importance(
    xgb: Any,
    X: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    from xgboost import DMatrix

    booster = xgb.get_booster()
    contributions = np.asarray(
        booster.predict(
            DMatrix(X, feature_names=list(feature_names)),
            pred_contribs=True,
        ),
        dtype=float,
    )
    n_samples, n_features = X.shape
    n_classes = len(CLASS_ORDER)
    if contributions.ndim == 3:
        if contributions.shape[1:] != (n_classes, n_features + 1):
            raise RuntimeError(
                "Unexpected XGBoost contribution shape: "
                f"{contributions.shape} for n_samples={n_samples}, "
                f"n_features={n_features}, n_classes={n_classes}"
            )
        class_contributions = contributions[:, :, :-1]
    elif contributions.ndim != 2:
        raise RuntimeError(
            "Unexpected XGBoost contribution dimensions: "
            f"{contributions.shape}"
        )
    elif contributions.shape[1] == n_features + 1:
        class_contributions = contributions[:, None, :-1]
    elif contributions.shape[1] == n_classes * (n_features + 1):
        class_contributions = contributions.reshape(
            n_samples,
            n_classes,
            n_features + 1,
        )[:, :, :-1]
    else:
        raise RuntimeError(
            "Unexpected XGBoost contribution shape: "
            f"{contributions.shape} for n_samples={n_samples}, "
            f"n_features={n_features}, n_classes={n_classes}"
        )
    importance = np.mean(np.abs(class_contributions), axis=(0, 1))
    return (
        pd.DataFrame(
            {
                "feature": list(feature_names),
                "xgb_mean_abs_treeshap": importance,
            }
        )
        .sort_values("xgb_mean_abs_treeshap", ascending=False)
        .reset_index(drop=True)
    )


def explainability_comparison(
    ebm: Any,
    xgb: Any,
    X_holdout: np.ndarray,
    y_holdout: np.ndarray,
    holdout_ids: np.ndarray,
    feature_names: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    ebm_global = top_ebm_importance(ebm, feature_names)
    xgb_global = tree_shap_importance(xgb, X_holdout, feature_names)
    merged = ebm_global.merge(xgb_global, on="feature", how="outer")
    merged["ebm_rank"] = merged["ebm_importance"].rank(
        ascending=False,
        method="min",
    )
    merged["xgb_rank"] = merged["xgb_mean_abs_treeshap"].rank(
        ascending=False,
        method="min",
    )
    merged = merged.sort_values(["ebm_rank", "xgb_rank"]).reset_index(drop=True)
    rho, p_value = spearmanr(
        merged["ebm_rank"],
        merged["xgb_rank"],
        alternative="two-sided",
    )
    n_ranked_features = int(len(merged))
    df_spearman = int(n_ranked_features - 2)
    t_spearman = float(
        rho
        * np.sqrt(
            df_spearman
            / max(1.0 - float(rho) ** 2, np.finfo(float).eps)
        )
    )
    top5_overlap = len(
        set(merged.nsmallest(5, "ebm_rank")["feature"])
        & set(merged.nsmallest(5, "xgb_rank")["feature"])
    )
    top10_overlap = len(
        set(merged.nsmallest(10, "ebm_rank")["feature"])
        & set(merged.nsmallest(10, "xgb_rank")["feature"])
    )

    # EBM term scores encode the exact additive contribution for a binary value.
    term_feature_index = {
        int(term[0]): term_idx
        for term_idx, term in enumerate(ebm.term_features_)
        if len(term) == 1
    }
    local_rows = []
    holdout_proba = ordered_proba(ebm, X_holdout)
    for class_idx, cls in enumerate(CLASS_ORDER):
        class_indices = np.where(y_holdout == class_idx)[0]
        selected_idx = class_indices[int(np.argmax(holdout_proba[class_indices, class_idx]))]
        sample = X_holdout[selected_idx]
        for feature_idx, feature_name in enumerate(feature_names):
            term_idx = term_feature_index.get(feature_idx)
            if term_idx is None:
                continue
            scores = np.asarray(ebm.term_scores_[term_idx], dtype=float)
            value_bin = 2 if sample[feature_idx] == 1 else 1
            contributions = scores[value_bin]
            local_rows.append(
                {
                    "user_id": holdout_ids[selected_idx],
                    "true_label": cls,
                    "predicted_probability": float(holdout_proba[selected_idx, class_idx]),
                    "feature": feature_name,
                    "feature_value": int(sample[feature_idx]),
                    "ebm_class": cls,
                    "ebm_term_contribution": float(contributions[class_idx]),
                }
            )
    local_df = pd.DataFrame(local_rows)
    local_df["abs_contribution"] = local_df["ebm_term_contribution"].abs()
    local_df = local_df.sort_values(
        ["user_id", "abs_contribution"],
        ascending=[True, False],
    ).reset_index(drop=True)
    metadata = {
        "spearman_test_method": "scipy.stats.spearmanr",
        "spearman_alternative": "two-sided",
        "spearman_n": n_ranked_features,
        "spearman_df": df_spearman,
        "spearman_t_statistic": t_spearman,
        "spearman_rank_rho": float(rho),
        "spearman_p_value": float(p_value),
        "ebm_rank_unique_values": int(merged["ebm_rank"].nunique()),
        "xgb_rank_unique_values": int(merged["xgb_rank"].nunique()),
        "ebm_rank_tie_items": int(
            merged["ebm_rank"].duplicated(keep=False).sum()
        ),
        "xgb_rank_tie_items": int(
            merged["xgb_rank"].duplicated(keep=False).sum()
        ),
        "top5_overlap": int(top5_overlap),
        "top10_overlap": int(top10_overlap),
        "top10_union_size": 10,
    }
    return merged, local_df, metadata


def plot_confusion(
    pred_df: pd.DataFrame,
    dataset_name: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.9), dpi=300)
    for ax, model_name in zip(axes, MODEL_ORDER):
        y_true, y_pred, _ = extract_prediction_arrays(pred_df, model_name)
        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_ORDER))),
        )
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CLASS_ORDER)))
        ax.set_xticklabels(CLASS_ORDER, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(CLASS_ORDER)))
        ax.set_yticklabels(CLASS_ORDER, fontsize=8)
        ax.set_xlabel("预测证型")
        ax.set_ylabel("真实证型")
        ax.set_title(model_name, fontsize=12)
        for row in range(len(CLASS_ORDER)):
            for col in range(len(CLASS_ORDER)):
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]}\n{normalized[row, col]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if normalized[row, col] > 0.55 else "#17202A",
                )
    fig.suptitle(f"{dataset_name}：EBM 与 XGBoost 混淆矩阵", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / f"figure_confusion_{'holdout' if '留出' in dataset_name else 'nested_oof'}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(per_class_df: pd.DataFrame, dataset_name: str) -> None:
    primary = per_class_df[per_class_df["dataset"] == (
        "holdout" if "留出" in dataset_name else "nested_oof_repeat1"
    )]
    if primary.empty:
        primary = per_class_df
    x = np.arange(len(CLASS_ORDER))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.4, 5.5), dpi=300)
    for offset, model_name in zip([-width / 2, width / 2], MODEL_ORDER):
        sub = primary[primary["model"] == model_name].set_index("syndrome").loc[CLASS_ORDER]
        ax.bar(
            x + offset,
            sub["f1"],
            width,
            label=model_name,
            yerr=[
                sub["f1"] - sub["f1_ci_low"],
                sub["f1_ci_high"] - sub["f1"],
            ],
            capsize=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title(f"{dataset_name}逐证型 F1 与 95% Bootstrap CI", fontsize=13)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIG_DIR / f"figure_per_class_f1_{'holdout' if '留出' in dataset_name else 'nested_oof'}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def save_model_artifact(
    ebm: Any,
    selected_features: Sequence[str],
    all_features: Sequence[str],
    artifact_path: Path,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    artifact = {
        "primary_model": ebm,
        "model_name": "EBM",
        "feature_names": list(selected_features),
        "all_candidate_features": list(all_features),
        "class_order": list(CLASS_ORDER),
        "positive_value": 1,
        "metadata": metadata,
    }
    joblib.dump(artifact, artifact_path)
    return artifact


def build_run_report(
    summary_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    confusion_long: pd.DataFrame,
    stability_df: pd.DataFrame,
    k_selected: int,
    stats_mcnemar_oof: pd.DataFrame,
    stats_mcnemar_holdout: pd.DataFrame,
    stats_delong_oof: pd.DataFrame,
    stats_delong_holdout: pd.DataFrame,
    stats_delta_oof: pd.DataFrame,
    stats_delta_holdout: pd.DataFrame,
    holdout_summary: pd.DataFrame,
    interpretation_meta: Dict[str, Any],
    args: argparse.Namespace,
) -> str:
    nested = summary_df.set_index("model")
    holdout = holdout_summary.set_index("model")
    lines = [
        "# EBM 主模型嵌套特征筛选与统计重跑报告",
        "",
        "## 1. 统一后的研究口径",
        "",
        "- EBM 事先固定为主预测模型、原生可解释模型和演示系统后端模型。",
        "- XGBoost 使用完全相同的嵌套特征筛选与外层划分，只承担跨模型对照和 TreeSHAP 解释互证。",
        "- 外层分层 5 折，外层测试折不参与卡方排序、k 选择或拟合；内层每一折单独排序和选 k。",
        f"- 候选 k 为 {', '.join(str(k) for k in CANDIDATE_K)}，"
        "以内层验证 Macro F1 的均值选 k；平局时优先选择较小的 k。",
        "- 特征候选池为 71 个二值四诊特征，不使用旧的固定 15 项特征。",
        f"- 本次完成 {args.repeats} 次完整嵌套外层 CV；置信区间采用重复外层 CV 分布和患者级 Bootstrap {args.bootstrap} 次。",
        "",
        "## 2. 嵌套交叉验证结果",
        "",
        "| 模型 | Accuracy | Macro F1 | Weighted F1 | Macro AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name in MODEL_ORDER:
        row = nested.loc[model_name]
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                model_name,
                row["accuracy_mean"],
                row["macro_f1_mean"],
                row["weighted_f1_mean"],
                row["macro_auc_mean"],
            )
        )
    lines.extend(
        [
            "",
            f"重复外层 CV 中出现次数最多的最终 k 为 **{k_selected}**。",
            "",
            "## 3. 留出分片结果",
            "",
            "| 模型 | Accuracy | Macro F1 | Weighted F1 | Macro AUC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for model_name in MODEL_ORDER:
        row = holdout.loc[model_name]
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                model_name,
                row["accuracy_mean"],
                row["macro_f1_mean"],
                row["weighted_f1_mean"],
                row["macro_auc_mean"],
            )
        )
    lines.extend(
        [
            "",
            "## 4. 逐类 F1（外层 OOF，第一次重复）",
            "",
            "| 模型 | 证型 | F1 | 95% CI | Support |",
            "|---|---|---:|---|---:|",
        ]
    )
    oof_classes = per_class_df[per_class_df["dataset"] == "nested_oof_repeat1"]
    for model_name in MODEL_ORDER:
        sub = oof_classes[oof_classes["model"] == model_name].set_index("syndrome")
        for cls in CLASS_ORDER:
            row = sub.loc[cls]
            lines.append(
                f"| {model_name} | {cls} | {row['f1']:.4f} | "
                f"[{row['f1_ci_low']:.4f}, {row['f1_ci_high']:.4f}] | "
                f"{int(row['support'])} |"
            )
    lines.extend(
        [
            "",
            "## 5. 统计检验",
            "",
            "| 数据 | 比较 | 效应量 | 95% CI | p |",
            "|---|---|---:|---|---:|",
        ]
    )
    m_oof = stats_mcnemar_oof.iloc[0]
    m_hold = stats_mcnemar_holdout.iloc[0]
    d_oof = stats_delta_oof.iloc[0]
    d_hold = stats_delta_holdout.iloc[0]
    lines.extend(
        [
            f"| 嵌套 OOF | Accuracy 差（EBM-XGB） | {m_oof['delta_accuracy_ebm_minus_xgb']:+.4f} | - | {m_oof['p_value_exact']:.4f} |",
            f"| 嵌套 OOF | Macro F1 差（EBM-XGB） | {d_oof['delta_macro_f1']:+.4f} | [{d_oof['bootstrap_ci_low']:.4f}, {d_oof['bootstrap_ci_high']:.4f}] | {d_oof['p_paired_permutation']:.4f} |",
            f"| 留出分片 | Accuracy 差（EBM-XGB） | {m_hold['delta_accuracy_ebm_minus_xgb']:+.4f} | - | {m_hold['p_value_exact']:.4f} |",
            f"| 留出分片 | Macro F1 差（EBM-XGB） | {d_hold['delta_macro_f1']:+.4f} | [{d_hold['bootstrap_ci_low']:.4f}, {d_hold['bootstrap_ci_high']:.4f}] | {d_hold['p_paired_permutation']:.4f} |",
            "",
            "逐证型 One-vs-Rest AUC 的配对 DeLong 检验见 `stats_delong_*.csv`；"
            "同时给出原始 p 值与 6 类 Bonferroni 校正 p 值。",
            "",
            "## 6. 可解释性互证",
            "",
            f"- 固定 {interpretation_meta['spearman_n']} 项最终特征的 EBM 与 XGBoost "
            f"TreeSHAP 排名 Spearman 相关系数为 "
            f"ρ={interpretation_meta['spearman_rank_rho']:.4f}，双侧 "
            f"P={interpretation_meta['spearman_p_value']:.3e}，"
            f"n={interpretation_meta['spearman_n']}，"
            f"df={interpretation_meta['spearman_df']}，"
            f"t={interpretation_meta['spearman_t_statistic']:.4f}。",
            f"- Top-5 特征重合 {interpretation_meta['top5_overlap']}/5，"
            f"Top-10 特征重合 {interpretation_meta['top10_overlap']}/10。",
            "- EBM 的全局 term importance 与单病例可加贡献是论文主解释；"
            "TreeSHAP 仅用于检查跨模型解释是否稳定。两种方法的贡献尺度不可直接数值比较。",
            "",
            "## 7. 特征稳定性",
            "",
            "| 特征 | 入选次数 | 入选频率 | 平均排名 |",
            "|---|---:|---:|---:|",
        ]
    )
    for _, row in stability_df.head(15).iterrows():
        lines.append(
            f"| {row['feature']} | {int(row['selected_runs'])} | "
            f"{row['selection_frequency']:.3f} | {row['mean_rank']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 8. 结论边界",
            "",
            "- 214 条留出数据与训练数据来自同一 TCM-SD 数据体系，应称为留出分片，"
            "不能表述为真实多中心外部验证。",
            f"- 本次完整候选上界为 k={CANDIDATE_K[-1]}；最终部署 "
            f"k={PRIMARY_FEATURE_COUNT} 是嵌套外层训练折内选择结果的众数，"
            "不能表述为无约束条件下的全局最优特征数。",
            "- 本次重跑解决了旧流程的全局特征筛选泄漏，并把主模型固定为 EBM；"
            "但 EBM 的入选理由应表述为预测效能、原生可解释性和实时推理的综合权衡，"
            "不能继续写成“因为 Macro F1 第一”。",
            "- 主 artifact 只包含 EBM 推理与原生解释接口；XGBoost 不进入演示系统主链路。",
            "",
        ]
    )
    report = "\n".join(lines)
    report_path = OUT_DIR / "报告_EBM主模型嵌套重跑.md"
    report_path.write_text(report, encoding="utf-8")
    return report


def export_workbook(
    summary_df: pd.DataFrame,
    fold_metrics_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    ci_df: pd.DataFrame,
    confusion_counts: pd.DataFrame,
    confusion_normalized: pd.DataFrame,
    stability_df: pd.DataFrame,
    stats_frames: Iterable[Tuple[str, pd.DataFrame]],
    holdout_summary: pd.DataFrame,
    holdout_per_class: pd.DataFrame,
    holdout_ci: pd.DataFrame,
    holdout_confusion_counts: pd.DataFrame,
    holdout_confusion_normalized: pd.DataFrame,
    interpretation_df: pd.DataFrame,
) -> None:
    out_path = OUT_DIR / "EBM主模型重跑结果.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="嵌套CV汇总", index=False)
        fold_metrics_df.to_excel(writer, sheet_name="逐折指标", index=False)
        per_class_df.to_excel(writer, sheet_name="逐类指标与CI", index=False)
        ci_df.to_excel(writer, sheet_name="置信区间总表", index=False)
        confusion_counts.to_excel(writer, sheet_name="混淆矩阵计数", index=False)
        confusion_normalized.to_excel(
            writer,
            sheet_name="混淆矩阵行归一化",
            index=False,
        )
        stability_df.to_excel(writer, sheet_name="特征稳定性", index=False)
        for sheet_name, frame in stats_frames:
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)
        holdout_summary.to_excel(writer, sheet_name="留出分片汇总", index=False)
        holdout_per_class.to_excel(
            writer,
            sheet_name="留出逐类指标",
            index=False,
        )
        holdout_ci.to_excel(writer, sheet_name="留出置信区间", index=False)
        holdout_confusion_counts.to_excel(
            writer,
            sheet_name="留出混淆矩阵计数",
            index=False,
        )
        holdout_confusion_normalized.to_excel(
            writer,
            sheet_name="留出混淆矩阵归一化",
            index=False,
        )
        interpretation_df.to_excel(writer, sheet_name="解释互证", index=False)


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.repeats = 1
        args.outer_folds = 3
        args.inner_folds = 2
        args.bootstrap = 100
        args.permutations = 200
    ensure_dirs()
    setup_fonts()

    # Smoke mode uses a separate directory and candidate set so it cannot
    # contaminate the formal checkpoints.
    global OUT_DIR, FIG_DIR, CHECKPOINT_DIR
    if args.smoke:
        OUT_DIR = ROOT / "experiment" / "outputs_ebm_main_smoke"
        FIG_DIR = OUT_DIR / "figures"
        CHECKPOINT_DIR = OUT_DIR / "checkpoints"
        ensure_dirs()
        candidate_k = [5, 10]
    else:
        candidate_k = CANDIDATE_K

    (
        train_df,
        X,
        y,
        user_ids,
        feature_names,
        holdout_df,
        X_holdout,
        y_holdout,
        holdout_ids,
    ) = load_inputs()

    print(
        f"training={len(train_df)} holdout={len(holdout_df)} "
        f"features={len(feature_names)}",
        flush=True,
    )
    pred_df, fold_metrics_df, inner_scores_df, selected_df = run_nested_cv(
        X,
        y,
        user_ids,
        feature_names,
        repeats=args.repeats,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        candidate_k=candidate_k,
        smoke=args.smoke,
        resume=args.resume,
    )
    pred_df.to_csv(OUT_DIR / "nested_oof_predictions.csv", index=False, encoding="utf-8-sig")
    fold_metrics_df.to_csv(OUT_DIR / "nested_fold_metrics.csv", index=False, encoding="utf-8-sig")
    inner_scores_df.to_csv(OUT_DIR / "inner_k_scores.csv", index=False, encoding="utf-8-sig")
    selected_df.to_csv(OUT_DIR / "outer_fold_selected_features.csv", index=False, encoding="utf-8-sig")

    # A smoke run is only for interface verification.
    if args.smoke:
        print("=== SMOKE SUCCESS ===")
        print(pred_df.shape, fold_metrics_df.shape)
        return

    summary_df, per_class_df, ci_df, repeat_metrics_df = summarize_predictions(
        pred_df,
        fold_metrics_df,
        repeats=args.repeats,
        n_boot=args.bootstrap,
    )
    summary_df.to_csv(OUT_DIR / "nested_cv_summary.csv", index=False, encoding="utf-8-sig")
    per_class_df.to_csv(OUT_DIR / "nested_per_class_metrics.csv", index=False, encoding="utf-8-sig")
    ci_df.to_csv(OUT_DIR / "confidence_intervals.csv", index=False, encoding="utf-8-sig")
    repeat_metrics_df.to_csv(OUT_DIR / "repeated_outer_metrics.csv", index=False, encoding="utf-8-sig")

    y_true_oof, pred_ebm_oof, proba_ebm_oof = extract_prediction_arrays(
        pred_df,
        "EBM",
        repeat=1,
    )
    _, pred_xgb_oof, proba_xgb_oof = extract_prediction_arrays(
        pred_df,
        "XGBoost",
        repeat=1,
    )
    stats_mcnemar_oof = mcnemar_comparison(
        y_true_oof,
        pred_ebm_oof,
        pred_xgb_oof,
        "nested_oof_repeat1",
    )
    stats_delong_oof = delong_comparison(
        y_true_oof,
        proba_ebm_oof,
        proba_xgb_oof,
        "nested_oof_repeat1",
    )
    stats_delta_oof = macro_f1_delta_tests(
        y_true_oof,
        pred_ebm_oof,
        pred_xgb_oof,
        "nested_oof_repeat1",
        args.bootstrap,
        args.permutations,
    )
    for name, frame in [
        ("stats_mcnemar_oof.csv", stats_mcnemar_oof),
        ("stats_delong_oof.csv", stats_delong_oof),
        ("stats_macro_f1_delta_oof.csv", stats_delta_oof),
    ]:
        frame.to_csv(OUT_DIR / name, index=False, encoding="utf-8-sig")

    counts_df, normalized_df, confusion_long_df = confusion_tables(
        pred_df,
        repeat=1,
    )
    counts_df.to_csv(OUT_DIR / "confusion_matrix_counts_oof.csv", index=False, encoding="utf-8-sig")
    normalized_df.to_csv(OUT_DIR / "confusion_matrix_normalized_oof.csv", index=False, encoding="utf-8-sig")
    confusion_long_df.to_csv(OUT_DIR / "confusion_matrix_long_oof.csv", index=False, encoding="utf-8-sig")
    plot_confusion(pred_df[pred_df["repeat"] == 1], "嵌套 OOF")
    plot_per_class_f1(per_class_df, "嵌套 OOF")

    stability_df = feature_stability(selected_df, args.repeats)
    stability_df.to_csv(OUT_DIR / "feature_selection_stability.csv", index=False, encoding="utf-8-sig")
    k_mode = int(
        selected_df.groupby(["repeat", "outer_fold"])["k"]
        .first()
        .value_counts()
        .index[0]
    )

    # Fit the deployment models with k fixed from nested evidence. Feature
    # ranking is repeated on all non-holdout training records.
    ranked_full = rank_features_chi2(X, y)
    selected_indices = ranked_full[:k_mode]
    selected_features = [feature_names[idx] for idx in selected_indices]
    final_ebm, final_xgb = fit_final_pair(
        X,
        y,
        selected_indices,
        seed=RANDOM_STATE,
    )
    holdout_proba_ebm = ordered_proba(final_ebm, X_holdout[:, selected_indices])
    holdout_proba_xgb = ordered_proba(final_xgb, X_holdout[:, selected_indices])
    holdout_pred_df = build_holdout_predictions(
        holdout_ids,
        y_holdout,
        holdout_proba_ebm,
        holdout_proba_xgb,
    )
    holdout_pred_df.to_csv(OUT_DIR / "holdout_predictions.csv", index=False, encoding="utf-8-sig")
    holdout_summary, holdout_per_class, holdout_ci, _ = summarize_predictions(
        holdout_pred_df,
        pd.DataFrame(),
        repeats=1,
        n_boot=args.bootstrap,
        is_holdout=True,
    )
    holdout_summary.to_csv(OUT_DIR / "holdout_summary.csv", index=False, encoding="utf-8-sig")
    holdout_per_class.to_csv(OUT_DIR / "holdout_per_class_metrics.csv", index=False, encoding="utf-8-sig")
    holdout_ci.to_csv(OUT_DIR / "holdout_confidence_intervals.csv", index=False, encoding="utf-8-sig")
    hold_counts, hold_norm, hold_long = confusion_tables(holdout_pred_df)
    hold_counts.to_csv(OUT_DIR / "confusion_matrix_counts_holdout.csv", index=False, encoding="utf-8-sig")
    hold_norm.to_csv(OUT_DIR / "confusion_matrix_normalized_holdout.csv", index=False, encoding="utf-8-sig")
    hold_long.to_csv(OUT_DIR / "confusion_matrix_long_holdout.csv", index=False, encoding="utf-8-sig")
    plot_confusion(holdout_pred_df, "留出分片")
    plot_per_class_f1(holdout_per_class, "留出分片")

    y_true_hold, pred_ebm_hold, proba_ebm_hold = extract_prediction_arrays(
        holdout_pred_df,
        "EBM",
    )
    _, pred_xgb_hold, proba_xgb_hold = extract_prediction_arrays(
        holdout_pred_df,
        "XGBoost",
    )
    stats_mcnemar_holdout = mcnemar_comparison(
        y_true_hold,
        pred_ebm_hold,
        pred_xgb_hold,
        "holdout",
    )
    stats_delong_holdout = delong_comparison(
        y_true_hold,
        proba_ebm_hold,
        proba_xgb_hold,
        "holdout",
    )
    stats_delta_holdout = macro_f1_delta_tests(
        y_true_hold,
        pred_ebm_hold,
        pred_xgb_hold,
        "holdout",
        args.bootstrap,
        args.permutations,
    )
    for name, frame in [
        ("stats_mcnemar_holdout.csv", stats_mcnemar_holdout),
        ("stats_delong_holdout.csv", stats_delong_holdout),
        ("stats_macro_f1_delta_holdout.csv", stats_delta_holdout),
    ]:
        frame.to_csv(OUT_DIR / name, index=False, encoding="utf-8-sig")

    interpretation_df, local_df, interpretation_meta = explainability_comparison(
        final_ebm,
        final_xgb,
        X_holdout[:, selected_indices],
        y_holdout,
        holdout_ids,
        selected_features,
    )
    interpretation_df.to_csv(
        OUT_DIR / "interpretation_ebm_vs_treeshap.csv",
        index=False,
        encoding="utf-8-sig",
    )
    local_df.to_csv(
        OUT_DIR / "ebm_local_explanations_examples.csv",
        index=False,
        encoding="utf-8-sig",
    )

    schema_df = pd.DataFrame(
        {
            "feature": feature_names,
            "selected_in_final_model": [name in selected_features for name in feature_names],
            "allowed_values": "0/1",
        }
    )
    schema_df.to_csv(OUT_DIR / "input_feature_schema.csv", index=False, encoding="utf-8-sig")
    with (OUT_DIR / "selected_features_final.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "class_order": CLASS_ORDER,
                "k": k_mode,
                "selected_features": selected_features,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    artifact_metadata = {
        "model_role": "EBM is the primary predictor, primary explainer, and backend model.",
        "selection_rationale": (
            "A priori fixed for the joint requirements of predictive performance, "
            "native glass-box interpretability, and real-time deployment."
        ),
        "n_training": int(len(X)),
        "n_holdout": int(len(X_holdout)),
        "k_from_nested_cv": k_mode,
        "class_order": CLASS_ORDER,
        "software": {
            "python": os.sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    final_ebm_artifact = save_model_artifact(
        final_ebm,
        selected_features,
        feature_names,
        OUT_DIR / "ebm_main_artifact.joblib",
        artifact_metadata,
    )
    joblib.dump(
        {
            "validation_only_model": final_xgb,
            "feature_names": selected_features,
            "class_order": CLASS_ORDER,
            "role": "TreeSHAP cross-model validation only; do not use as backend primary.",
        },
        OUT_DIR / "xgboost_validation_artifact.joblib",
    )
    with (OUT_DIR / "model_card.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "primary_model": "EBM",
                "comparator": "XGBoost TreeSHAP only",
                "selection_rationale": artifact_metadata["selection_rationale"],
                "backend_artifact": "ebm_main_artifact.joblib",
                "training_data": "TCM-SD-derived 1886-record six-class development set",
                "holdout_data": (
                    "214-record held-out shard from the same TCM-SD data ecosystem; "
                    "not an independent multicenter external validation."
                ),
                "class_order": CLASS_ORDER,
                "feature_count": len(selected_features),
                "selected_features": selected_features,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    report = build_run_report(
        summary_df,
        per_class_df,
        confusion_long_df,
        stability_df,
        k_mode,
        stats_mcnemar_oof,
        stats_mcnemar_holdout,
        stats_delong_oof,
        stats_delong_holdout,
        stats_delta_oof,
        stats_delta_holdout,
        holdout_summary,
        interpretation_meta,
        args,
    )
    (OUT_DIR / "run_report.txt").write_text(report, encoding="utf-8")

    export_workbook(
        summary_df,
        fold_metrics_df,
        per_class_df,
        ci_df,
        counts_df,
        normalized_df,
        stability_df,
        [
            ("McNemar", pd.concat(
                [stats_mcnemar_oof, stats_mcnemar_holdout],
                ignore_index=True,
            )),
            ("DeLong", pd.concat(
                [stats_delong_oof, stats_delong_holdout],
                ignore_index=True,
            )),
            ("MacroF1差值", pd.concat(
                [stats_delta_oof, stats_delta_holdout],
                ignore_index=True,
            )),
        ],
        holdout_summary,
        holdout_per_class,
        holdout_ci,
        hold_counts,
        hold_norm,
        interpretation_df,
    )

    print("=== FORMAL RUN COMPLETE ===")
    print(summary_df.to_string(index=False))
    print(holdout_summary.to_string(index=False))
    print("selected k:", k_mode)
    print("selected features:", "、".join(selected_features))
    print("report:", OUT_DIR / "报告_EBM主模型嵌套重跑.md")


def build_holdout_predictions(
    holdout_ids: np.ndarray,
    y_holdout: np.ndarray,
    proba_ebm: np.ndarray,
    proba_xgb: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for model_name, proba in [
        ("EBM", proba_ebm),
        ("XGBoost", proba_xgb),
    ]:
        y_pred = np.argmax(proba, axis=1)
        for row_idx, user_id in enumerate(holdout_ids):
            row = {
                "repeat": 1,
                "outer_fold": 0,
                "model": model_name,
                "user_id": user_id,
                "y_true": int(y_holdout[row_idx]),
                "y_true_label": CLASS_ORDER[int(y_holdout[row_idx])],
                "y_pred": int(y_pred[row_idx]),
                "y_pred_label": CLASS_ORDER[int(y_pred[row_idx])],
                "correct": bool(y_pred[row_idx] == y_holdout[row_idx]),
            }
            for class_idx, cls in enumerate(CLASS_ORDER):
                row[f"prob_{cls}"] = float(proba[row_idx, class_idx])
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
