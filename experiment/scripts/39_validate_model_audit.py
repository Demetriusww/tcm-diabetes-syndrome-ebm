# -*- coding: utf-8 -*-
"""Validate the public model audit against executable source settings."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[2]
AUDIT_PATH = ROOT / "configs" / "model_audit.json"
MAIN_PATH = ROOT / "experiment" / "scripts" / "28_ebm_nested_main.py"


def load_main_module() -> Any:
    spec = importlib.util.spec_from_file_location("model_audit_main", MAIN_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {MAIN_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def main() -> None:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    main_module = load_main_module()

    require_equal(audit["audit_status"], "verified_against_source", "audit status")
    require_equal(
        list(main_module.CANDIDATE_K),
        audit["cross_validation"]["candidate_feature_counts"],
        "candidate-k grid",
    )
    require_equal(
        int(main_module.PRIMARY_FEATURE_COUNT),
        audit["cross_validation"]["deployment_feature_count"],
        "deployment feature count",
    )

    outer = main_module.ebm_model(seed=42, inner=False)
    for name, expected in audit["ebm"]["outer_model"].items():
        require_equal(getattr(outer, name), expected, f"EBM outer {name}")

    inner = main_module.ebm_model(seed=42, inner=True)
    for name, expected in audit["ebm"]["inner_k_selection_model"].items():
        require_equal(getattr(inner, name), expected, f"EBM inner {name}")

    xgb = main_module.xgb_model(seed=42)
    xgb_params = xgb.get_params()
    for name in [
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "objective",
        "tree_method",
        "eval_metric",
        "n_jobs",
    ]:
        require_equal(xgb_params[name], audit["xgboost"][name], f"XGBoost {name}")

    labels = np.repeat(np.arange(6), [60, 50, 40, 30, 20, 10])
    weights = main_module.balanced_weights(labels)
    expected_weights = len(labels) / (
        len(np.unique(labels)) * np.bincount(labels)[labels]
    )
    if not np.allclose(weights, expected_weights):
        raise ValueError("Class weights do not follow the inverse-frequency formula")

    agreement = audit["reported_explanation_agreement"]
    n = int(agreement["n"])
    df = int(agreement["df"])
    rho = float(agreement["rho"])
    expected_t = rho * np.sqrt(df / (1.0 - rho**2))
    expected_p = float(2.0 * t.sf(abs(expected_t), df))
    require_equal(n - 2, df, "Spearman degrees of freedom")
    if not np.isclose(expected_t, agreement["t_statistic"], rtol=0, atol=1e-12):
        raise ValueError("Spearman t statistic is inconsistent with rho and df")
    if not np.isclose(expected_p, agreement["p_value"], rtol=1e-12, atol=0):
        raise ValueError("Spearman P value is inconsistent with rho and df")

    summary = {
        "status": "passed",
        "audit": str(AUDIT_PATH.relative_to(ROOT)),
        "candidate_k": list(main_module.CANDIDATE_K),
        "spearman": {
            "rho": rho,
            "two_sided_p": expected_p,
            "n": n,
            "df": df,
            "t": expected_t,
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
