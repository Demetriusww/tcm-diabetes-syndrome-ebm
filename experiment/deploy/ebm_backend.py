# -*- coding: utf-8 -*-
"""Unified inference and native-explanation backend for the EBM model."""

from __future__ import annotations

import argparse
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


DEFAULT_ARTIFACT = (
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "revision"
    / "01_主模型_EBM"
    / "ebm_revision_artifact.joblib"
)


class PredictionRequest(BaseModel):
    features: Dict[str, float]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.asarray(logits, dtype=float) - np.max(logits)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def _ordered_probabilities(model: Any, X: np.ndarray, class_order: Sequence[str]) -> np.ndarray:
    raw = np.asarray(model.predict_proba(X), dtype=float)
    # interpret 0.7 wraps probabilities from legacy multiclass EBM artifacts
    # as (n_samples, n_classes, 2). The decision function preserves the
    # original multiclass logits, so use those to reconstruct probabilities.
    if raw.ndim == 3 and hasattr(model, "decision_function"):
        logits = np.asarray(model.decision_function(X), dtype=float)
        if logits.shape != (len(X), len(class_order)):
            raise ValueError(
                "Unexpected EBM decision_function shape: "
                f"{logits.shape}, expected {(len(X), len(class_order))}"
            )
        logits -= np.max(logits, axis=1, keepdims=True)
        raw = np.exp(logits)
        raw /= raw.sum(axis=1, keepdims=True)
    if raw.ndim != 2:
        raise ValueError(f"Unexpected EBM predict_proba shape: {raw.shape}")
    ordered = np.zeros((len(X), len(class_order)), dtype=float)
    model_classes = np.asarray(model.classes_, dtype=int)
    for source_idx, class_idx in enumerate(model_classes):
        ordered[:, int(class_idx)] = raw[:, source_idx]
    row_sums = ordered.sum(axis=1)
    if np.any(row_sums <= 0):
        raise ValueError("The EBM produced an invalid probability row")
    return ordered / row_sums[:, None]


class EBMBackend:
    """Load one artifact and serve prediction plus native EBM explanations."""

    def __init__(self, artifact_path: Union[Path, str] = DEFAULT_ARTIFACT) -> None:
        self.artifact_path = Path(artifact_path)
        artifact = joblib.load(self.artifact_path)
        required = {
            "primary_model",
            "feature_names",
            "all_candidate_features",
            "class_order",
            "metadata",
        }
        missing = required - set(artifact)
        if missing:
            raise ValueError(f"Artifact is missing fields: {sorted(missing)}")
        if artifact.get("model_name") != "EBM":
            raise ValueError("The backend artifact must contain EBM as the primary model")
        self.artifact = artifact
        self.model = artifact["primary_model"]
        self.feature_names: List[str] = list(artifact["feature_names"])
        self.all_candidate_features: List[str] = list(artifact["all_candidate_features"])
        self.class_order: List[str] = list(artifact["class_order"])
        self.metadata: Dict[str, Any] = dict(artifact["metadata"])

    def validate_features(self, features: Mapping[str, Any]) -> np.ndarray:
        if not isinstance(features, Mapping):
            raise ValueError("features must be a mapping from feature name to 0/1")
        missing = sorted(set(self.feature_names) - set(features))
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        row = []
        for feature_name in self.feature_names:
            value = features[feature_name]
            if isinstance(value, bool):
                numeric = int(value)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(float(value)):
                    raise ValueError(f"Feature {feature_name} is not finite")
                numeric = int(value)
                if float(value) != numeric:
                    raise ValueError(f"Feature {feature_name} must be binary")
            elif isinstance(value, str) and value.strip() in {"0", "1"}:
                numeric = int(value.strip())
            else:
                raise ValueError(f"Feature {feature_name} must be binary")
            if numeric not in {0, 1}:
                raise ValueError(f"Feature {feature_name} must be 0 or 1")
            row.append(numeric)
        return np.asarray([row], dtype=np.int8)

    def global_explanation(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        raw = np.asarray(self.model.term_importances(), dtype=float)
        terms = list(self.model.term_features_)
        if raw.ndim == 2:
            values = raw.mean(axis=1) if raw.shape[0] == len(terms) else raw.mean(axis=0)
        else:
            values = raw
        rows = []
        for term, value in zip(terms, values):
            term_name = " & ".join(self.feature_names[int(idx)] for idx in term)
            rows.append({"feature": term_name, "importance": float(value)})
        rows.sort(key=lambda row: row["importance"], reverse=True)
        if limit is not None:
            rows = rows[:limit]
        return rows

    def predict(
        self,
        features: Mapping[str, Any],
        include_explanation: bool = True,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        X = self.validate_features(features)
        probability = _ordered_probabilities(self.model, X, self.class_order)[0]
        predicted_idx = int(np.argmax(probability))
        response: Dict[str, Any] = {
            "model": "EBM",
            "predicted_class": self.class_order[predicted_idx],
            "predicted_class_index": predicted_idx,
            "predicted_probability": float(probability[predicted_idx]),
            "probabilities": {
                class_name: float(probability[class_idx])
                for class_idx, class_name in enumerate(self.class_order)
            },
            "artifact": str(self.artifact_path),
        }
        if include_explanation:
            response["local_explanation"] = self.local_explanation(
                X,
                probability,
                top_k=top_k,
            )
        return response

    def local_explanation(
        self,
        X: np.ndarray,
        probability: Optional[np.ndarray] = None,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        explanation = self.model.explain_local(X, name="prediction")
        specific = explanation._internal_obj["specific"][0]
        scores = np.asarray(specific["scores"], dtype=float)
        if scores.shape != (len(self.feature_names), len(self.class_order)):
            raise RuntimeError(
                "Unexpected EBM local explanation shape: "
                f"{scores.shape}, expected "
                f"({len(self.feature_names)}, {len(self.class_order)})"
            )
        intercepts = np.asarray(specific["extra"]["scores"][0], dtype=float)
        if intercepts.shape != (len(self.class_order),):
            raise RuntimeError("Unexpected EBM intercept shape")
        reconstructed_logits = intercepts + scores.sum(axis=0)
        reconstructed_probability = _softmax(reconstructed_logits)
        if probability is None:
            probability = _ordered_probabilities(self.model, X, self.class_order)[0]
        reconstruction_error = float(
            np.max(np.abs(reconstructed_probability - probability))
        )
        if reconstruction_error > 1e-6:
            raise RuntimeError(
                "EBM native local contributions do not reconstruct probabilities; "
                f"max absolute error={reconstruction_error:.3g}"
            )

        class_contributions = {}
        for class_idx, class_name in enumerate(self.class_order):
            rows = []
            for feature_idx, feature_name in enumerate(self.feature_names):
                rows.append(
                    {
                        "feature": feature_name,
                        "value": int(X[0, feature_idx]),
                        "contribution_logit": float(scores[feature_idx, class_idx]),
                    }
                )
            rows.sort(
                key=lambda row: abs(row["contribution_logit"]),
                reverse=True,
            )
            class_contributions[class_name] = rows[:top_k]
        return {
            "method": "EBM native explain_local additive logit contributions",
            "intercepts": {
                class_name: float(intercepts[class_idx])
                for class_idx, class_name in enumerate(self.class_order)
            },
            "reconstructed_logits": {
                class_name: float(reconstructed_logits[class_idx])
                for class_idx, class_name in enumerate(self.class_order)
            },
            "reconstruction_max_abs_probability_error": reconstruction_error,
            "class_contributions_top_k": class_contributions,
        }

    def schema(self) -> Dict[str, Any]:
        k_from_nested_cv = self.metadata.get(
            "k_from_nested_cv",
            self.metadata.get("k"),
        )
        return {
            "model": "EBM",
            "class_order": self.class_order,
            "selected_features": self.feature_names,
            "all_candidate_features": self.all_candidate_features,
            "allowed_values": [0, 1],
            "k_from_nested_cv": k_from_nested_cv,
        }


@lru_cache(maxsize=1)
def get_backend() -> EBMBackend:
    return EBMBackend()


app = FastAPI(
    title="TCM syndrome EBM backend",
    version="1.0.0",
    description=(
        "EBM-only prediction and native explanation API. "
        "XGBoost TreeSHAP is not part of the serving path."
    ),
)


@app.get("/health")
def health() -> Dict[str, Any]:
    backend = get_backend()
    return {
        "status": "ok",
        "model": "EBM",
        "n_selected_features": len(backend.feature_names),
        "k_from_nested_cv": backend.metadata.get("k"),
    }


@app.get("/schema")
def schema() -> Dict[str, Any]:
    return get_backend().schema()


@app.get("/explain/global")
def global_explanation(limit: int = 15) -> Dict[str, Any]:
    backend = get_backend()
    return {
        "method": "EBM native term_importances",
        "model": "EBM",
        "features": backend.global_explanation(limit=max(1, min(limit, 71))),
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> Dict[str, Any]:
    try:
        return get_backend().predict(request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _sample_features(backend: EBMBackend) -> Dict[str, int]:
    matrix_path = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "external_test_feature_matrix.csv"
    )
    import pandas as pd

    matrix = pd.read_csv(matrix_path, encoding="utf-8-sig")
    first = matrix.iloc[0]
    return {name: int(first[name]) for name in backend.feature_names}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.serve:
        import uvicorn

        uvicorn.run("experiment.deploy.ebm_backend:app", host=args.host, port=args.port)
        return
    backend = EBMBackend(args.artifact)
    result = backend.predict(_sample_features(backend))
    print("BACKEND CHECK SUCCESS")
    print("predicted_class:", result["predicted_class"])
    print("predicted_probability:", result["predicted_probability"])
    print(
        "reconstruction_max_abs_error:",
        result["local_explanation"]["reconstruction_max_abs_probability_error"],
    )
    print("selected_features:", len(backend.feature_names))


if __name__ == "__main__":
    main()
