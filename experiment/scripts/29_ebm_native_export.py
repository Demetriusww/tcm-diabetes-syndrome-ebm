# -*- coding: utf-8 -*-
"""Export audited native EBM global and local explanations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiment" / "outputs_ebm_main"
INPUT_DIR = ROOT / "experiment" / "outputs"
ARTIFACT_PATH = OUT_DIR / "ebm_main_artifact.joblib"


def ordered_probabilities(model: Any, X: np.ndarray, n_classes: int) -> np.ndarray:
    raw = np.asarray(model.predict_proba(X), dtype=float)
    ordered = np.zeros((len(X), n_classes), dtype=float)
    for source_idx, class_idx in enumerate(np.asarray(model.classes_, dtype=int)):
        ordered[:, int(class_idx)] = raw[:, source_idx]
    return ordered / ordered.sum(axis=1, keepdims=True)


def load_holdout(feature_names: List[str]) -> pd.DataFrame:
    labels = pd.read_csv(
        INPUT_DIR / "dataset_external_test_6class.csv",
        encoding="utf-8-sig",
        usecols=["user_id", "syndrome_guideline"],
    )
    matrix = pd.read_csv(
        INPUT_DIR / "external_test_feature_matrix.csv",
        encoding="utf-8-sig",
    )
    labels["user_id"] = labels["user_id"].astype(str)
    matrix["user_id"] = matrix["user_id"].astype(str)
    data = labels.merge(
        matrix[["user_id"] + feature_names],
        on="user_id",
        how="left",
        validate="one_to_one",
    )
    if data[feature_names].isna().any().any():
        raise RuntimeError("Holdout feature mapping failed")
    return data.sort_values("user_id").reset_index(drop=True)


def export_global(model: Any, feature_names: List[str]) -> pd.DataFrame:
    native = model.explain_global()._internal_obj["overall"]
    native_names = list(native["names"])
    native_scores = np.asarray(native["scores"], dtype=float)
    if len(native_names) != len(feature_names) or native_scores.shape != (len(feature_names),):
        raise RuntimeError(
            "Unexpected EBM native global explanation dimensions: "
            f"names={len(native_names)}, scores={native_scores.shape}"
        )

    terms = list(model.term_features_)
    term_importances = np.asarray(model.term_importances(), dtype=float)
    if term_importances.ndim == 2:
        term_importances = (
            term_importances.mean(axis=1)
            if term_importances.shape[0] == len(terms)
            else term_importances.mean(axis=0)
        )
    if len(terms) != len(feature_names):
        raise RuntimeError("Expected one EBM term for each selected binary feature")

    rows = []
    for feature_idx, feature_name in enumerate(feature_names):
        term = terms[feature_idx]
        if len(term) != 1 or int(term[0]) != feature_idx:
            raise RuntimeError("Unexpected EBM term ordering")
        rows.append(
            {
                "feature": feature_name,
                "native_explain_global_score": float(native_scores[feature_idx]),
                "term_importance": float(term_importances[feature_idx]),
            }
        )
    result = pd.DataFrame(rows)
    result["rank"] = result["term_importance"].rank(
        ascending=False,
        method="min",
    ).astype(int)
    return result.sort_values("rank").reset_index(drop=True)


def export_term_scores(
    model: Any,
    feature_names: List[str],
    class_order: List[str],
) -> pd.DataFrame:
    rows = []
    for term_idx, term in enumerate(model.term_features_):
        if len(term) != 1:
            continue
        feature_idx = int(term[0])
        scores = np.asarray(model.term_scores_[term_idx], dtype=float)
        for bin_idx in range(min(2, scores.shape[0])):
            for class_idx, class_name in enumerate(class_order):
                rows.append(
                    {
                        "feature": feature_names[feature_idx],
                        "feature_value": bin_idx,
                        "class": class_name,
                        "contribution_logit": float(scores[bin_idx, class_idx]),
                    }
                )
    return pd.DataFrame(rows)


def export_local(
    model: Any,
    X: np.ndarray,
    holdout: pd.DataFrame,
    feature_names: List[str],
    class_order: List[str],
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    probability = ordered_probabilities(model, X, len(class_order))
    prediction = np.argmax(probability, axis=1)
    explanation = model.explain_local(X, name="holdout")
    specific = explanation._internal_obj["specific"]
    if len(specific) != len(X):
        raise RuntimeError("EBM explain_local returned the wrong number of samples")

    class_to_idx = {name: idx for idx, name in enumerate(class_order)}
    row_probability = probability[np.arange(len(X)), prediction]
    local_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    max_reconstruction_error = 0.0
    for sample_idx, sample in enumerate(specific):
        scores = np.asarray(sample["scores"], dtype=float)
        intercepts = np.asarray(sample["extra"]["scores"][0], dtype=float)
        if scores.shape != (len(feature_names), len(class_order)):
            raise RuntimeError(f"Unexpected local score shape: {scores.shape}")
        logits = intercepts + scores.sum(axis=0)
        shifted = np.exp(logits - np.max(logits))
        reconstructed = shifted / shifted.sum()
        error = float(np.max(np.abs(reconstructed - probability[sample_idx])))
        max_reconstruction_error = max(max_reconstruction_error, error)
        if error > 1e-6:
            raise RuntimeError(
                f"Local explanation reconstruction failed for row {sample_idx}: {error}"
            )
        summary_rows.append(
            {
                "user_id": str(holdout.iloc[sample_idx]["user_id"]),
                "y_true": str(holdout.iloc[sample_idx]["syndrome_guideline"]),
                "y_pred": class_order[int(prediction[sample_idx])],
                "predicted_probability": float(row_probability[sample_idx]),
                "reconstruction_max_abs_error": error,
            }
        )
        for class_name in class_order:
            class_idx = class_to_idx[class_name]
            for feature_idx, feature_name in enumerate(feature_names):
                local_rows.append(
                    {
                        "user_id": str(holdout.iloc[sample_idx]["user_id"]),
                        "y_true": str(holdout.iloc[sample_idx]["syndrome_guideline"]),
                        "y_pred": class_order[int(prediction[sample_idx])],
                        "predicted_probability": float(row_probability[sample_idx]),
                        "class": class_name,
                        "feature": feature_name,
                        "feature_value": int(X[sample_idx, feature_idx]),
                        "contribution_logit": float(scores[feature_idx, class_idx]),
                        "intercept_logit": float(intercepts[class_idx]),
                        "reconstructed_logit": float(logits[class_idx]),
                        "reconstructed_probability": float(reconstructed[class_idx]),
                    }
                )
    return pd.DataFrame(local_rows), pd.DataFrame(summary_rows), max_reconstruction_error


def main() -> None:
    artifact = joblib.load(ARTIFACT_PATH)
    if artifact.get("model_name") != "EBM":
        raise RuntimeError("The primary artifact is not EBM")
    model = artifact["primary_model"]
    feature_names = list(artifact["feature_names"])
    class_order = list(artifact["class_order"])
    holdout = load_holdout(feature_names)
    X = holdout[feature_names].to_numpy(dtype=np.int8)

    global_df = export_global(model, feature_names)
    term_scores_df = export_term_scores(model, feature_names, class_order)
    local_df, local_summary_df, max_error = export_local(
        model,
        X,
        holdout,
        feature_names,
        class_order,
    )

    global_df.to_csv(
        OUT_DIR / "ebm_native_global_explanations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    term_scores_df.to_csv(
        OUT_DIR / "ebm_native_term_scores_by_class.csv",
        index=False,
        encoding="utf-8-sig",
    )
    local_df.to_csv(
        OUT_DIR / "ebm_native_local_contributions_holdout.csv",
        index=False,
        encoding="utf-8-sig",
    )
    local_summary_df.to_csv(
        OUT_DIR / "ebm_native_local_summary_holdout.csv",
        index=False,
        encoding="utf-8-sig",
    )

    validation = {
        "status": "passed",
        "explain_global": "model.explain_global()._internal_obj['overall']",
        "explain_local": "model.explain_local(X, name='holdout')._internal_obj['specific']",
        "n_holdout_samples": int(len(X)),
        "n_features": len(feature_names),
        "n_classes": len(class_order),
        "max_abs_probability_reconstruction_error": max_error,
        "tolerance": 1e-6,
        "interpretation_boundary": (
            "EBM native additive logit contributions are the primary explanation; "
            "TreeSHAP is a cross-model robustness check and is not numerically comparable."
        ),
    }
    with (OUT_DIR / "ebm_native_explanation_validation.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(validation, handle, ensure_ascii=False, indent=2)

    top_local = local_df.reindex(
        local_df["contribution_logit"].abs().sort_values(ascending=False).index
    ).head(500)
    with pd.ExcelWriter(
        OUT_DIR / "EBM原生解释结果.xlsx",
        engine="openpyxl",
    ) as writer:
        global_df.to_excel(writer, sheet_name="全局原生解释", index=False)
        term_scores_df.to_excel(writer, sheet_name="特征分箱贡献", index=False)
        local_summary_df.to_excel(writer, sheet_name="局部重建校验", index=False)
        top_local.to_excel(writer, sheet_name="局部贡献Top500", index=False)
        pd.DataFrame([validation]).to_excel(
            writer,
            sheet_name="接口与校验",
            index=False,
        )

    print("NATIVE EBM EXPLANATION EXPORT SUCCESS")
    print("global rows:", len(global_df))
    print("local rows:", len(local_df))
    print("max reconstruction error:", max_error)


if __name__ == "__main__":
    main()
