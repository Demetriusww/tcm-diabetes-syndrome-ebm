# -*- coding: utf-8 -*-
"""Validate the revision delivery package against reviewer-facing invariants."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "revision"
DIR_00 = OUT / "00_投稿前必读"
DIR_01 = OUT / "01_主模型_EBM"
DIR_02 = OUT / "02_文本基线公平比较"
DIR_03 = OUT / "03_特征数敏感性"
DIR_04 = OUT / "04_EBM原生解释"
DIR_05 = OUT / "05_标注一致性"
DIR_06 = OUT / "06_复现实验"
DIR_07 = OUT / "07_论文用图表"
DIR_08 = OUT / "08_自动校验"
DIR_09 = OUT / "09_八模型对比"
EIGHT_MODEL_DIR = DIR_09

CANDIDATE_K = [5, 8, 10, 15, 20, 30, 40, 50, 60, 71]
CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]

MODEL_ORDER = [
    "EBM",
    "XGBoost",
    "LR",
    "SVM-RBF",
    "RF",
    "LightGBM",
    "CatBoost",
    "MLP",
]


class Checker:
    def __init__(self) -> None:
        self.rows: List[Dict[str, str]] = []

    def check(self, category: str, name: str, fn: Callable[[], str]) -> None:
        try:
            detail = fn()
            self.rows.append(
                {
                    "category": category,
                    "check": name,
                    "status": "passed",
                    "detail": detail,
                }
            )
        except Exception as exc:
            self.rows.append(
                {
                    "category": category,
                    "check": name,
                    "status": "failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )

    @property
    def failed(self) -> List[Dict[str, str]]:
        return [row for row in self.rows if row["status"] == "failed"]


def require_nonempty(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size == 0:
        raise ValueError(f"Empty file: {path}")


def read_csv(path: Path) -> pd.DataFrame:
    require_nonempty(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def read_csv_allow_empty(path: Path) -> pd.DataFrame:
    require_nonempty(path)
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return pd.DataFrame()
    return pd.read_csv(StringIO(text))


def assert_close(actual: float, expected: float, tolerance: float = 1e-4) -> None:
    if abs(float(actual) - float(expected)) > tolerance:
        raise ValueError(f"Expected {expected}, got {actual}")


def main() -> None:
    DIR_08.mkdir(parents=True, exist_ok=True)
    checker = Checker()

    required_files = [
        DIR_00 / "论文组使用说明.md",
        DIR_00 / "结果摘要.md",
        DIR_00 / "审稿意见逐项响应矩阵.md",
        DIR_00 / "禁用表述与结论边界.md",
        DIR_00 / "局限性清单.md",
        DIR_00 / "图表与正文位置映射.md",
        DIR_00 / "投稿前检查清单.md",
        DIR_01 / "修订主模型报告.md",
        DIR_01 / "nested_selected_outer_predictions.csv",
        DIR_01 / "nested_summary.csv",
        DIR_01 / "holdout_predictions.csv",
        DIR_01 / "holdout_per_class_metrics.csv",
        DIR_01 / "ebm_revision_artifact.joblib",
        DIR_01 / "model_hyperparameters_audit.json",
        DIR_01 / "model_hyperparameters_audit.md",
        DIR_02 / "文本基线公平比较报告.md",
        DIR_02 / "text_outer_predictions.csv",
        DIR_02 / "text_baseline_config.json",
        DIR_03 / "k_sensitivity_fold_selection.csv",
        DIR_04 / "解释互证报告.md",
        DIR_04 / "局部解释病例报告.md",
        DIR_05 / "最终标签锁定与一致性分析.xlsx",
        DIR_05 / "最终汇总指标.csv",
        DIR_05 / "最终逐类指标.csv",
        DIR_05 / "最终标签明细.csv",
        DIR_05 / "最终校验结果.csv",
        DIR_06 / "复现实验说明.md",
        DIR_06 / "environment_versions.json",
        DIR_06 / "environment_versions_artifact_build.json",
        DIR_06 / "environment_versions_audit.json",
        DIR_06 / "environment_versions_eight_model.json",
        DIR_06 / "checksums_sha256.csv",
        DIR_06 / "requirements_eight_model.txt",
        DIR_06 / "scripts" / "33_rebuild_final_revision.py",
        DIR_06 / "scripts" / "41_eight_model_nested_model_specific_k.py",
        DIR_06 / "scripts" / "42_validate_eight_model_delivery.py",
        DIR_06 / "scripts" / "43_ebm_native_waterfall_figures.py",
        DIR_06 / "scripts" / "44_ebm_global_shap_style_figures.py",
        DIR_06 / "deploy" / "ebm_backend.py",
        DIR_07 / "table_01_main_nested_performance.csv",
        DIR_07 / "table_10_eight_model_nested_performance.csv",
        DIR_07 / "table_11_eight_model_holdout_performance.csv",
        DIR_07 / "table_12_eight_model_oof_per_class_metrics.csv",
        DIR_07 / "table_13_eight_model_holdout_per_class_metrics.csv",
        DIR_07 / "table_14_eight_model_confidence_intervals.csv",
        DIR_07 / "table_15_eight_model_mcnemar.csv",
        DIR_07 / "table_16_eight_model_macro_f1_delta.csv",
        DIR_07 / "table_17_eight_model_delong.csv",
        DIR_07 / "figure_01_main_performance.png",
        DIR_07 / "figure_08_annotation_agreement.png",
        DIR_07 / "figure_12_eight_model_nested_performance.png",
        DIR_07 / "figure_13_eight_model_oof_confusion_matrices.png",
        DIR_07 / "figure_14_eight_model_holdout_confusion_matrices.png",
        DIR_07 / "figure_15_eight_model_per_class_f1.png",
        DIR_07 / "figure_16_eight_model_roc.png",
        DIR_07 / "figure_17_eight_model_holdout_performance.png",
        DIR_09 / "八模型比较论文口径.md",
        DIR_09 / "八模型_嵌套交叉验证报告_v2.md",
        DIR_09 / "八模型对比结果.xlsx",
        DIR_09 / "nested_oof_predictions.csv",
        DIR_09 / "nested_summary.csv",
        DIR_09 / "nested_repeat_metrics.csv",
        DIR_09 / "nested_fold_metrics.csv",
        DIR_09 / "nested_per_class_metrics.csv",
        DIR_09 / "nested_confidence_intervals.csv",
        DIR_09 / "holdout_predictions.csv",
        DIR_09 / "holdout_summary.csv",
        DIR_09 / "holdout_per_class_metrics.csv",
        DIR_09 / "holdout_confidence_intervals.csv",
        DIR_09 / "holdout_confusion_matrix_counts.csv",
        DIR_09 / "oof_confusion_matrix_counts.csv",
        DIR_09 / "model_fold_k_selection.csv",
        DIR_09 / "inner_k_scores.csv",
        DIR_09 / "outer_fold_selected_features.csv",
        DIR_09 / "k_selection_distribution.csv",
        DIR_09 / "k_selection_by_repeat.csv",
        DIR_09 / "stats_mcnemar_vs_ebm_oof.csv",
        DIR_09 / "stats_macro_f1_delta_vs_ebm_oof.csv",
        DIR_09 / "stats_delong_vs_ebm_oof.csv",
        DIR_09 / "stats_mcnemar_vs_ebm_holdout.csv",
        DIR_09 / "stats_macro_f1_delta_vs_ebm_holdout.csv",
        DIR_09 / "stats_delong_vs_ebm_holdout.csv",
        DIR_09 / "ebm_gate_check.json",
        DIR_09 / "ebm_gate_check.csv",
        DIR_09 / "ebm_gate_differences.csv",
        DIR_09 / "figures" / "figure_18_eight_model_k_distribution.png",
        DIR_09 / "protocol_config.json",
        DIR_09 / "environment_versions.json",
    ]

    def check_required() -> str:
        missing = []
        for path in required_files:
            try:
                require_nonempty(path)
            except Exception:
                missing.append(str(path.relative_to(OUT)))
        if missing:
            raise FileNotFoundError("Missing/empty: " + "; ".join(missing))
        return f"{len(required_files)} required files are present and non-empty"

    checker.check("files", "required delivery files", check_required)

    nested = read_csv(DIR_01 / "nested_selected_outer_predictions.csv")
    holdout = read_csv(DIR_01 / "holdout_predictions.csv")
    text = read_csv(DIR_02 / "text_outer_predictions.csv")
    annotation = read_csv(DIR_05 / "最终标签明细.csv")
    annotation_summary = read_csv(DIR_05 / "最终汇总指标.csv")
    treeshap = json.loads(
        (DIR_04 / "treeshap_crosscheck_summary.json").read_text(encoding="utf-8")
    )
    hyperparameter_audit = json.loads(
        (DIR_01 / "model_hyperparameters_audit.json").read_text(encoding="utf-8")
    )
    eight_oof_path = DIR_09 / "nested_oof_predictions.csv"
    eight_oof = read_csv(eight_oof_path)
    eight_summary = read_csv(DIR_09 / "nested_summary.csv")
    eight_repeat = read_csv(DIR_09 / "nested_repeat_metrics.csv")
    eight_fold = read_csv(DIR_09 / "nested_fold_metrics.csv")
    eight_per_class = read_csv(DIR_09 / "nested_per_class_metrics.csv")
    eight_ci = read_csv(DIR_09 / "nested_confidence_intervals.csv")
    eight_holdout = read_csv(DIR_09 / "holdout_predictions.csv")
    eight_holdout_summary = read_csv(DIR_09 / "holdout_summary.csv")
    eight_holdout_class = read_csv(DIR_09 / "holdout_per_class_metrics.csv")
    eight_holdout_ci = read_csv(DIR_09 / "holdout_confidence_intervals.csv")
    eight_k_fold = read_csv(DIR_09 / "model_fold_k_selection.csv")
    eight_inner_k = read_csv(DIR_09 / "inner_k_scores.csv")
    eight_selected_features = read_csv(
        DIR_09 / "outer_fold_selected_features.csv"
    )
    eight_k_distribution = read_csv(DIR_09 / "k_selection_distribution.csv")
    eight_k_by_repeat = read_csv(DIR_09 / "k_selection_by_repeat.csv")
    eight_mcnemar = read_csv(DIR_09 / "stats_mcnemar_vs_ebm_oof.csv")
    eight_delta = read_csv(DIR_09 / "stats_macro_f1_delta_vs_ebm_oof.csv")
    eight_delong = read_csv(DIR_09 / "stats_delong_vs_ebm_oof.csv")
    eight_holdout_mcnemar = read_csv(
        DIR_09 / "stats_mcnemar_vs_ebm_holdout.csv"
    )
    eight_holdout_delta = read_csv(
        DIR_09 / "stats_macro_f1_delta_vs_ebm_holdout.csv"
    )
    eight_holdout_delong = read_csv(
        DIR_09 / "stats_delong_vs_ebm_holdout.csv"
    )
    eight_gate = json.loads(
        (DIR_09 / "ebm_gate_check.json").read_text(encoding="utf-8")
    )
    eight_config = json.loads(
        (DIR_09 / "protocol_config.json").read_text(encoding="utf-8")
    )

    def check_nested_coverage() -> str:
        for model in ["EBM", "XGBoost"]:
            for repeat in range(1, 6):
                subset = nested[
                    (nested["model"] == model) & (nested["repeat"] == repeat)
                ]
                if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                    raise ValueError(f"Bad coverage: {model}, repeat {repeat}")
                if subset["outer_fold"].nunique() != 5:
                    raise ValueError(f"Bad fold count: {model}, repeat {repeat}")
        return "EBM and XGBoost: 5 repeats x 1886 unique patients x 5 outer folds"

    checker.check("models", "5x5 nested OOF coverage", check_nested_coverage)

    def check_eight_model_coverage() -> str:
        if len(eight_oof) != 75440:
            raise ValueError(
                f"Expected 75,440 eight-model OOF rows, got {len(eight_oof)}"
            )
        if set(eight_oof["model"]) != set(MODEL_ORDER):
            raise ValueError("Eight-model OOF model set is incomplete")
        for model in MODEL_ORDER:
            for repeat in range(1, 6):
                subset = eight_oof[
                    (eight_oof["model"] == model)
                    & (eight_oof["repeat"] == repeat)
                ]
                if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                    raise ValueError(
                        f"Bad eight-model OOF coverage: {model}, repeat {repeat}"
                    )
                if subset["outer_fold"].nunique() != 5:
                    raise ValueError(
                        f"Bad eight-model fold count: {model}, repeat {repeat}"
                    )
                modeled_ids = (
                    eight_oof[
                        (eight_oof["model"] == "EBM")
                        & (eight_oof["repeat"] == repeat)
                    ]
                    .sort_values(["outer_fold", "user_id"])
                    [["outer_fold", "user_id"]]
                    .reset_index(drop=True)
                )
                compared_ids = (
                    subset.sort_values(["outer_fold", "user_id"])
                    [["outer_fold", "user_id"]]
                    .reset_index(drop=True)
                )
                pd.testing.assert_frame_equal(modeled_ids, compared_ids)
        if len(eight_holdout) != 1712:
            raise ValueError(
                f"Expected 1,712 eight-model holdout rows, got {len(eight_holdout)}"
            )
        holdout_reference = (
            eight_holdout[eight_holdout["model"] == "EBM"]
            .sort_values("user_id")["user_id"]
            .reset_index(drop=True)
        )
        for model in MODEL_ORDER:
            subset = eight_holdout[eight_holdout["model"] == model]
            if len(subset) != 214 or subset["user_id"].nunique() != 214:
                raise ValueError(f"Bad eight-model holdout coverage: {model}")
            pd.testing.assert_series_equal(
                holdout_reference,
                subset.sort_values("user_id")["user_id"].reset_index(drop=True),
            )
        return (
            "8 models x 5 repeats x 1886 patients x 5 shared outer folds; "
            "all models use identical patient indices, plus 8 x 214 holdout"
        )

    checker.check(
        "models",
        "eight-model 5x5 nested and holdout coverage",
        check_eight_model_coverage,
    )

    def check_eight_model_tables() -> str:
        expected_rows = {
            "nested_repeat_metrics": (eight_repeat, 40),
            "nested_fold_metrics": (eight_fold, 200),
            "nested_per_class_metrics": (eight_per_class, 48),
            "nested_confidence_intervals": (eight_ci, 144),
            "holdout_per_class_metrics": (eight_holdout_class, 48),
            "holdout_confidence_intervals": (eight_holdout_ci, 144),
            "stats_mcnemar_vs_ebm_oof": (eight_mcnemar, 7),
            "stats_macro_f1_delta_vs_ebm_oof": (eight_delta, 7),
            "stats_delong_vs_ebm_oof": (eight_delong, 42),
            "stats_mcnemar_vs_ebm_holdout": (eight_holdout_mcnemar, 7),
            "stats_macro_f1_delta_vs_ebm_holdout": (eight_holdout_delta, 7),
            "stats_delong_vs_ebm_holdout": (eight_holdout_delong, 42),
            "model_fold_k_selection": (eight_k_fold, 2000),
            "inner_k_scores": (eight_inner_k, 8000),
        }
        for name, (frame, expected) in expected_rows.items():
            if len(frame) != expected:
                raise ValueError(f"{name}: expected {expected} rows, got {len(frame)}")
        if eight_summary["model"].tolist() != MODEL_ORDER:
            raise ValueError("Nested summary model order is not locked")
        if len(eight_summary) != 8:
            raise ValueError("Nested summary must contain eight rows")
        if eight_holdout_summary["model"].tolist() != MODEL_ORDER:
            raise ValueError("Holdout summary model order is not locked")
        if len(eight_holdout_summary) != 8:
            raise ValueError("Holdout summary must contain eight rows")
        for frame, name in [
            (eight_mcnemar, "McNemar"),
            (eight_delta, "Macro F1 delta"),
            (eight_holdout_mcnemar, "Holdout McNemar"),
            (eight_holdout_delta, "Holdout Macro F1 delta"),
        ]:
            if frame["comparison_model"].tolist() != MODEL_ORDER[1:]:
                raise ValueError(f"{name} comparison-model order is not locked")
        if set(eight_inner_k["k"].astype(int)) != set(CANDIDATE_K):
            raise ValueError("Inner-k score table does not cover all candidate k")
        if set(eight_k_fold["k"].astype(int)) != set(CANDIDATE_K):
            raise ValueError("Fold-k score table does not cover all candidate k")
        fold_group_counts = (
            eight_k_fold.groupby(["model", "repeat", "outer_fold"])
            .size()
            .unique()
            .tolist()
        )
        if fold_group_counts != [10]:
            raise ValueError(
                f"Unexpected candidate-k count per model outer fold: {fold_group_counts}"
            )
        inner_counts = (
            eight_inner_k.groupby(["model", "repeat", "outer_fold", "k"])
            .size()
            .unique()
            .tolist()
        )
        if inner_counts != [4]:
            raise ValueError(f"Unexpected inner-fold count per candidate k: {inner_counts}")
        recomputed_k = (
            eight_k_fold.sort_values(
                ["model", "repeat", "outer_fold", "inner_mean_macro_f1", "k"],
                ascending=[True, True, True, False, True],
            )
            .drop_duplicates(["model", "repeat", "outer_fold"])
            [["model", "repeat", "outer_fold", "k"]]
            .rename(columns={"k": "recomputed_k"})
        )
        reported_k = (
            eight_k_fold[eight_k_fold["is_selected"]]
            [["model", "repeat", "outer_fold", "chosen_k"]]
        )
        tie_check = recomputed_k.merge(
            reported_k,
            on=["model", "repeat", "outer_fold"],
            validate="one_to_one",
        )
        if not (tie_check["recomputed_k"] == tie_check["chosen_k"]).all():
            raise ValueError("Chosen k does not follow max inner Macro F1 then smaller k")
        inner_means = (
            eight_inner_k.groupby(["model", "repeat", "outer_fold", "k"], as_index=False)
            ["macro_f1"]
            .mean()
            .rename(columns={"macro_f1": "recomputed_mean"})
        )
        mean_check = eight_k_fold.merge(
            inner_means,
            on=["model", "repeat", "outer_fold", "k"],
            validate="one_to_one",
        )
        if not np.allclose(
            mean_check["inner_mean_macro_f1"],
            mean_check["recomputed_mean"],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Fold-level inner mean Macro F1 does not reproduce")
        inner_seed_expected = (
            42
            + eight_inner_k["repeat"].astype(int) * 101
            + eight_inner_k["outer_fold"].astype(int) * 17
            + eight_inner_k["inner_fold"].astype(int)
        )
        if not (
            eight_inner_k["inner_model_seed"].astype(int)
            == inner_seed_expected
        ).all():
            raise ValueError("Inner model seed derivation is inconsistent")
        fold_seed_expected = (
            42
            + eight_fold["repeat"].astype(int) * 101
            + eight_fold["outer_fold"].astype(int)
        )
        if not (
            eight_fold["outer_model_seed"].astype(int) == fold_seed_expected
        ).all():
            raise ValueError("Outer model seed derivation is inconsistent")
        chosen = (
            eight_k_fold[eight_k_fold["is_selected"]]
            .groupby(["model", "repeat", "outer_fold"], as_index=False)
            .agg(chosen_k=("k", "first"))
        )
        chosen_flat = chosen.rename(columns={"chosen_k": "expected_k"})
        oof_k = eight_oof.merge(
            chosen_flat,
            on=["model", "repeat", "outer_fold"],
            how="left",
            validate="many_to_one",
        )
        if oof_k["expected_k"].isna().any() or not (
            oof_k["k"].astype(int) == oof_k["expected_k"].astype(int)
        ).all():
            raise ValueError("OOF prediction k does not match the selected k")
        feature_counts = (
            eight_selected_features.groupby(["model", "repeat", "outer_fold"])
            .size()
            .rename("n_features")
            .reset_index()
        )
        audit = feature_counts.merge(
            chosen,
            on=["model", "repeat", "outer_fold"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if (audit["_merge"] != "both").any():
            raise ValueError("Selected-feature directory and chosen-k records disagree")
        if not (audit["n_features"] == audit["chosen_k"]).all():
            raise ValueError("Feature-directory row count differs from chosen k")
        repeated = eight_k_by_repeat.groupby(["model", "repeat"])[
            "n_outer_folds"
        ].sum()
        if len(repeated) != 40 or not (repeated == 5).all():
            raise ValueError("k-by-repeat table does not cover five folds per repeat")
        distribution_totals = (
            eight_k_distribution.groupby("model")["n_outer_folds"].sum()
        )
        if len(distribution_totals) != 8 or not (distribution_totals == 25).all():
            raise ValueError("k distribution does not sum to 25 folds per model")
        table_pairs = {
            "table_10_eight_model_nested_performance.csv": eight_summary,
            "table_11_eight_model_holdout_performance.csv": eight_holdout_summary,
            "table_12_eight_model_oof_per_class_metrics.csv": eight_per_class,
            "table_13_eight_model_holdout_per_class_metrics.csv": eight_holdout_class,
            "table_14_eight_model_confidence_intervals.csv": eight_ci,
            "table_15_eight_model_mcnemar.csv": eight_mcnemar,
            "table_16_eight_model_macro_f1_delta.csv": eight_delta,
            "table_17_eight_model_delong.csv": eight_delong,
        }
        for name, expected in table_pairs.items():
            actual = read_csv(DIR_07 / name)
            pd.testing.assert_frame_equal(
                actual.reset_index(drop=True),
                expected.reset_index(drop=True),
                check_dtype=False,
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )
        return (
            "8 summaries, all locked OOF/holdout/statistical table row counts, "
            "and paper tables 10-17 match"
        )

    checker.check(
        "models",
        "eight-model table completeness and ordering",
        check_eight_model_tables,
    )

    def check_eight_model_configuration() -> str:
        expected = {
            "protocol_version": "model_specific_k_v3_original_env",
            "candidate_k": CANDIDATE_K,
            "repeats": 5,
            "outer_folds": 5,
            "inner_folds": 4,
            "models": MODEL_ORDER,
            "random_state": 42,
        }
        for key, value in expected.items():
            if eight_config.get(key) != value:
                raise ValueError(f"Eight-model configuration mismatch: {key}")
        if eight_config.get("dataset") != {
            "development_n": 1886,
            "same_source_holdout_n": 214,
            "candidate_feature_count": 71,
            "class_order": CLASS_ORDER,
        }:
            raise ValueError("Unexpected eight-model dataset configuration")
        seeds = eight_config.get("seed_derivation", {})
        expected_seeds = {
            "outer_split_seed": "42 + repeat * 101",
            "outer_model_seed": "outer_split_seed + outer_fold",
            "inner_split_seed": "outer_split_seed + outer_fold * 17",
            "inner_model_seed": "inner_split_seed + inner_fold",
        }
        if seeds != expected_seeds:
            raise ValueError("Unexpected seed derivation")
        if set(eight_config.get("hyperparameters", {})) != set(MODEL_ORDER):
            raise ValueError("Eight-model hyperparameter configuration is incomplete")
        return "v3 original-env protocol locks shared splits, model-specific k, seeds, and eight configurations"

    checker.check(
        "models",
        "eight-model configuration",
        check_eight_model_configuration,
    )

    def check_ebm_gate() -> str:
        status = eight_gate.get("status")
        if status != "passed":
            raise ValueError(f"EBM regression gate did not pass: {status}")
        if eight_gate.get("paper_results_usable") is not True:
            raise ValueError("EBM gate does not mark paper results usable")
        if (
            eight_gate.get("protocol_version")
            != "model_specific_k_v3_original_env"
        ):
            raise ValueError("EBM gate protocol version mismatch")
        if eight_gate.get("all_core_files_exact") is not True:
            raise ValueError("EBM gate core files are not all exact")
        k_assertion = eight_gate.get("k_assertion", {})
        if k_assertion.get("distribution") != {"60": 25}:
            raise ValueError(
                f"EBM gate k distribution is not 25/25 at k=60: "
                f"{k_assertion.get('distribution')}"
            )
        if k_assertion.get("passed") is not True:
            raise ValueError("EBM gate k assertion did not pass")
        outer_split = eight_gate.get("outer_split_assertion", {})
        if outer_split.get("passed") is not True:
            raise ValueError("EBM gate outer split assertion did not pass")
        comparisons = list(eight_gate.get("comparisons", []))
        if len(comparisons) != 3:
            raise ValueError("EBM gate must compare three core datasets")
        expected_datasets = {
            "nested_summary",
            "holdout_summary",
            "outer_fold_selected_features",
        }
        if {item.get("dataset") for item in comparisons} != expected_datasets:
            raise ValueError("EBM gate comparison set is incomplete")
        for item in comparisons:
            dataset = item.get("dataset")
            if item.get("exact_match") is not True:
                raise ValueError(f"EBM gate exact match failed: {dataset}")
            if float(item.get("max_absolute_difference", 1.0)) != 0.0:
                raise ValueError(f"EBM gate nonzero difference: {dataset}")
            if int(item.get("n_difference_cells", 0)) != 0:
                raise ValueError(f"EBM gate recorded difference cells: {dataset}")
        gate_table = read_csv(DIR_09 / "ebm_gate_check.csv")
        if len(gate_table) != 3:
            raise ValueError(
                f"Expected 3 EBM gate comparison rows, got {len(gate_table)}"
            )
        if set(gate_table["dataset"].astype(str)) != expected_datasets:
            raise ValueError("EBM gate CSV comparison set is incomplete")
        exact_flags = gate_table["exact_match"].astype(str).str.lower()
        if not (exact_flags == "true").all():
            raise ValueError("EBM gate CSV reports a non-exact comparison")
        differences = read_csv_allow_empty(
            DIR_09 / "ebm_gate_differences.csv"
        )
        if len(differences):
            raise ValueError(
                "Passed EBM gate unexpectedly contains difference rows"
            )
        return (
            "EBM gate passed in the original environment: 3 core datasets "
            "match at atol=0, k=60 in 25/25 outer folds, outer splits aligned"
        )

    checker.check(
        "models",
        "EBM original-environment regression gate",
        check_ebm_gate,
    )

    def check_formal_k60() -> str:
        values = set(nested["k"].astype(int))
        if values != {60}:
            raise ValueError(f"Unexpected k values: {sorted(values)}")
        selection = read_csv(DIR_03 / "k_sensitivity_fold_selection.csv")
        if len(selection) != 25 or set(selection["selected_k"].astype(int)) != {60}:
            raise ValueError("Expanded-k selection is not 25/25 at k=60")
        config = json.loads(
            (DIR_02 / "text_baseline_config.json").read_text(encoding="utf-8")
        )
        if int(config.get("ebm_feature_count", -1)) != 60:
            raise ValueError("Text baseline did not use k=60 EBM statistics")
        return (
            "old formal EBM/XGBoost predictions, expanded-k run, and text "
            "baseline use the legacy fixed k=60 protocol"
        )

    checker.check(
        "models",
        "legacy formal fixed-k protocol (not final eight-model v3)",
        check_formal_k60,
    )

    def check_nested_summary() -> str:
        summary = read_csv(DIR_01 / "nested_summary.csv")
        wide = summary.pivot(index="model", columns="metric", values="mean")
        expected = {
            ("EBM", "accuracy"): 0.924920,
            ("EBM", "macro_f1"): 0.908508,
            ("EBM", "macro_auc"): 0.992584,
            ("XGBoost", "accuracy"): 0.945599,
            ("XGBoost", "macro_f1"): 0.931087,
            ("XGBoost", "macro_auc"): 0.996042,
        }
        for key, value in expected.items():
            assert_close(wide.loc[key], value, 2e-4)
        return "nested metric means match the rebuilt model report"

    checker.check("models", "nested metric consistency", check_nested_summary)

    def check_eight_model_metrics() -> str:
        nested_table = eight_summary.set_index("model")
        holdout_table = eight_holdout_summary.set_index("model")
        metrics = [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "macro_auc",
        ]
        for model in MODEL_ORDER:
            repeat_subset = eight_repeat[eight_repeat["model"] == model]
            if len(repeat_subset) != 5:
                raise ValueError(f"Expected five repeat metrics for {model}")
            for metric in metrics:
                values = repeat_subset[metric].to_numpy(dtype=float)
                row = nested_table.loc[model]
                assert_close(row[f"{metric}_mean"], np.mean(values), 1e-12)
                assert_close(row[f"{metric}_sd"], np.std(values, ddof=1), 1e-12)
                if not (
                    row[f"{metric}_ci_low"]
                    <= row[f"{metric}_mean"]
                    <= row[f"{metric}_ci_high"]
                ):
                    raise ValueError(
                        f"Invalid nested {metric} CI ordering: {model}"
                    )
                holdout_row = holdout_table.loc[model]
                if not (
                    holdout_row[f"{metric}_ci_low"]
                    <= holdout_row[f"{metric}_mean"]
                    <= holdout_row[f"{metric}_ci_high"]
                ):
                    raise ValueError(
                        f"Invalid holdout {metric} CI ordering: {model}"
                    )
        mean_metrics = [f"{metric}_mean" for metric in metrics]
        if (eight_summary[mean_metrics] < 0).any().any() or (
            eight_summary[mean_metrics] > 1
        ).any().any():
            raise ValueError("OOF metrics fall outside [0, 1]")
        if (eight_holdout_summary[mean_metrics] < 0).any().any() or (
            eight_holdout_summary[mean_metrics] > 1
        ).any().any():
            raise ValueError("Holdout metrics fall outside [0, 1]")
        return (
            "eight models' OOF means/SD reproduce from five repeat metrics; "
            "all OOF and holdout CIs contain their estimates and metrics are in [0, 1]"
        )

    checker.check(
        "models",
        "eight-model performance values",
        check_eight_model_metrics,
    )

    def check_eight_model_statistics() -> str:
        frame_specs = [
            (
                "OOF McNemar",
                eight_mcnemar,
                "p_value_exact",
                "delta_accuracy_comparison_minus_reference",
            ),
            (
                "OOF Macro F1",
                eight_delta,
                "p_paired_permutation",
                "delta_macro_f1_comparison_minus_reference",
            ),
            (
                "OOF DeLong",
                eight_delong,
                "p_value",
                "delta_auc_comparison_minus_reference",
            ),
            (
                "holdout McNemar",
                eight_holdout_mcnemar,
                "p_value_exact",
                "delta_accuracy_comparison_minus_reference",
            ),
            (
                "holdout Macro F1",
                eight_holdout_delta,
                "p_paired_permutation",
                "delta_macro_f1_comparison_minus_reference",
            ),
            (
                "holdout DeLong",
                eight_holdout_delong,
                "p_value",
                "delta_auc_comparison_minus_reference",
            ),
        ]
        for name, frame, raw_p, delta_column in frame_specs:
            if set(frame["reference_model"]) != {"EBM"}:
                raise ValueError(f"{name}: reference model is not EBM")
            if frame[raw_p].isna().any() or frame["p_holm"].isna().any():
                raise ValueError(f"{name}: missing p values")
            if ((frame[raw_p] < 0) | (frame[raw_p] > 1)).any():
                raise ValueError(f"{name}: raw p value outside [0, 1]")
            if ((frame["p_holm"] < 0) | (frame["p_holm"] > 1)).any():
                raise ValueError(f"{name}: Holm p value outside [0, 1]")
            expected_holm = np.minimum(
                1.0,
                np.maximum.accumulate(
                    (len(frame) - np.arange(len(frame)))
                    * frame[raw_p]
                    .sort_values(kind="mergesort")
                    .to_numpy(dtype=float)
                ),
            )
            observed_holm = (
                frame[["p_holm", raw_p]]
                .sort_values(raw_p, kind="mergesort")["p_holm"]
                .to_numpy(dtype=float)
            )
            if not np.allclose(observed_holm, expected_holm, atol=1e-12, rtol=0):
                raise ValueError(f"{name}: Holm adjustment is inconsistent")
            if not (frame["p_holm"] >= frame[raw_p] - 1e-12).all():
                raise ValueError(f"{name}: adjusted p is below raw p")

        mcnemar_direction = (
            eight_mcnemar["accuracy_comparison"]
            - eight_mcnemar["accuracy_reference"]
            - eight_mcnemar["delta_accuracy_comparison_minus_reference"]
        )
        if mcnemar_direction.abs().max() > 1e-12:
            raise ValueError("McNemar delta direction is inconsistent")
        delta_direction = (
            eight_delta["macro_f1_comparison"]
            - eight_delta["macro_f1_reference"]
            - eight_delta["delta_macro_f1_comparison_minus_reference"]
        )
        if delta_direction.abs().max() > 1e-12:
            raise ValueError("Macro F1 delta direction is inconsistent")
        delong_direction = (
            eight_delong["auc_comparison"]
            - eight_delong["auc_reference"]
            - eight_delong["delta_auc_comparison_minus_reference"]
        )
        if delong_direction.abs().max() > 1e-12:
            raise ValueError("DeLong delta direction is inconsistent")
        return (
            "OOF and holdout McNemar/Macro-F1/DeLong p values reproduce "
            "Holm correction; all deltas are comparison-minus-EBM reference"
        )

    checker.check(
        "models",
        "eight-model statistics and Holm correction",
        check_eight_model_statistics,
    )

    def check_holdout() -> str:
        if len(holdout) != 428:
            raise ValueError(f"Expected 428 model-prediction rows, got {len(holdout)}")
        for model in ["EBM", "XGBoost"]:
            subset = holdout[holdout["model"] == model]
            if len(subset) != 214 or subset["user_id"].nunique() != 214:
                raise ValueError(f"Bad holdout coverage: {model}")
        per_class = read_csv(DIR_01 / "holdout_per_class_metrics.csv")
        ebm_classes = per_class[per_class["model"] == "EBM"]
        if len(ebm_classes) != 6 or ebm_classes["syndrome"].nunique() != 6:
            raise ValueError("EBM holdout per-class table is incomplete")
        return "214 same-source holdout records for each model; six EBM class rows"

    checker.check("models", "holdout and per-class completeness", check_holdout)

    def check_holdout_boundary() -> str:
        card = json.loads(
            (DIR_01 / "model_card.json").read_text(encoding="utf-8")
        )
        boundary = str(card.get("holdout_boundary", "")).lower()
        if "not independent" not in boundary or "multicenter" not in boundary:
            raise ValueError("Model card does not state the non-independent boundary")
        return "model card labels the 214 records as same-source, not independent multicenter"

    checker.check("models", "holdout terminology boundary", check_holdout_boundary)

    def check_spearman_metadata() -> str:
        required = [
            "spearman_test_method",
            "spearman_alternative",
            "spearman_n",
            "spearman_df",
            "spearman_t_statistic",
            "spearman_rank_rho",
            "spearman_p_value",
            "ebm_rank_tie_items",
            "xgb_rank_tie_items",
        ]
        missing = [key for key in required if key not in treeshap]
        if missing:
            raise ValueError(
                "TreeSHAP summary is missing: " + ", ".join(missing)
            )
        if treeshap["spearman_test_method"] != "scipy.stats.spearmanr":
            raise ValueError("Unexpected Spearman test method")
        if treeshap["spearman_alternative"] != "two-sided":
            raise ValueError("Spearman test is not explicitly two-sided")
        if int(treeshap["spearman_n"]) != 60 or int(treeshap["spearman_df"]) != 58:
            raise ValueError("Spearman n/df do not reflect 60 ranked features")
        assert_close(treeshap["spearman_rank_rho"], 0.8977539087704194, 1e-12)
        assert_close(treeshap["spearman_p_value"], 2.5833450998541903e-22, 1e-30)
        assert_close(treeshap["spearman_t_statistic"], 15.521296563650798, 1e-10)
        if int(treeshap["ebm_rank_tie_items"]) != 2:
            raise ValueError("Unexpected EBM rank tie count")
        if int(treeshap["xgb_rank_tie_items"]) != 6:
            raise ValueError("Unexpected TreeSHAP rank tie count")
        report = (DIR_04 / "解释互证报告.md").read_text(encoding="utf-8")
        if "双侧" not in report or "2.583e-22" not in report or "n=60" not in report:
            raise ValueError("TreeSHAP report does not state two-sided P and n=60")
        return "rho=0.8978, two-sided P=2.583e-22, n=60, df=58, ties documented"

    checker.check(
        "explainability",
        "Spearman significance metadata",
        check_spearman_metadata,
    )

    def check_hyperparameters() -> str:
        if hyperparameter_audit.get("audit_status") != "verified":
            raise ValueError("Hyperparameter audit status is not verified")
        roles = hyperparameter_audit.get("model_roles", {})
        expected_roles = {
            "primary_predictor": "EBM",
            "native_explanation_model": "EBM",
            "deployment_backend": "EBM",
            "numerical_comparator": "XGBoost",
            "cross_model_explanation_check": "XGBoost TreeSHAP only",
        }
        if roles != expected_roles:
            raise ValueError("Audited model roles are inconsistent")

        ebm_expected = {
            "outer_bags": 8,
            "inner_bags": 0,
            "interactions": 0,
            "max_rounds": 2000,
            "early_stopping_rounds": 50,
            "min_samples_leaf": 5,
        }
        ebm_outer = hyperparameter_audit["ebm_explicit_parameters"]["outer_model"]
        for key, value in ebm_expected.items():
            if ebm_outer.get(key) != value:
                raise ValueError(f"Wrong EBM outer parameter: {key}")
        if int(hyperparameter_audit["ebm_explicit_parameters"]["outer_model"]["random_state"]) != 42:
            raise ValueError("Wrong EBM deployment random_state")

        inner = hyperparameter_audit["ebm_explicit_parameters"]["inner_k_selection_model"]
        for key, value in {
            "outer_bags": 1,
            "inner_bags": 0,
            "interactions": 0,
            "max_rounds": 300,
            "early_stopping_rounds": 20,
            "min_samples_leaf": 5,
        }.items():
            if inner.get(key) != value:
                raise ValueError(f"Wrong EBM inner parameter: {key}")

        effective = hyperparameter_audit["ebm_effective_artifact_parameters"]
        for key, value in {
            "learning_rate": 0.01,
            "max_leaves": 3,
            "max_bins": 256,
            "validation_size": 0.15,
            "n_jobs": -2,
        }.items():
            if effective.get(key) != value:
                raise ValueError(f"Wrong EBM effective artifact parameter: {key}")

        xgb = hyperparameter_audit["xgboost_parameters"]["explicit_and_effective"]
        for key, value in {
            "n_estimators": 500,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 1,
            "objective": "multi:softprob",
            "tree_method": "hist",
            "eval_metric": "mlogloss",
            "n_jobs": -1,
        }.items():
            if xgb.get(key) != value:
                raise ValueError(f"Wrong XGBoost parameter: {key}")

        if "n_samples / (n_classes * count(y_i))" not in hyperparameter_audit[
            "class_weights"
        ]["formula"]:
            raise ValueError("Class-weight formula is not documented")
        if len(hyperparameter_audit["class_weights"]["scope"]) < 4:
            raise ValueError("Class-weight application scope is incomplete")

        seeds = hyperparameter_audit["seed_derivation"]
        expected_seed_rules = {
            "base_seed": 42,
            "outer_split_seed": "42 + repeat * 101",
            "inner_split_seed": "outer_split_seed + outer_fold * 17",
            "inner_model_seed": "inner_split_seed + inner_fold",
            "outer_model_seed": "outer_split_seed + outer_fold",
            "deployment_model_seed": 42,
        }
        for key, value in expected_seed_rules.items():
            if seeds.get(key) != value:
                raise ValueError(f"Wrong seed derivation rule: {key}")

        build_env = hyperparameter_audit["artifact_build_environment"]
        audit_env = hyperparameter_audit["audit_environment"]
        if build_env.get("interpret") != "0.4.1":
            raise ValueError("Artifact build environment is not interpret 0.4.1")
        if not audit_env.get("python") or not audit_env.get("xgboost"):
            raise ValueError("Audit environment provenance is incomplete")

        card = json.loads(
            (DIR_01 / "model_card.json").read_text(encoding="utf-8")
        )
        if card.get("hyperparameter_audit") != hyperparameter_audit:
            raise ValueError("Model card audit copy does not match audit JSON")

        return "model roles, parameters, weights, seeds, and environments match the audit"

    checker.check(
        "models",
        "hyperparameter and seed audit",
        check_hyperparameters,
    )

    def check_hyperparameters_against_source() -> str:
        module_path = ROOT / "experiment" / "scripts" / "28_ebm_nested_main.py"
        spec = importlib.util.spec_from_file_location(
            "revision_main_for_parameter_audit",
            module_path,
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load main experiment module")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if list(module.CANDIDATE_K) != [5, 8, 10, 15, 20, 30, 40, 50, 60, 71]:
            raise ValueError("Source candidate-k grid differs from the audit")
        outer = module.ebm_model(seed=42, inner=False)
        inner = module.ebm_model(seed=42, inner=True)
        for key, value in {
            "outer_bags": 8,
            "inner_bags": 0,
            "interactions": 0,
            "max_rounds": 2000,
            "early_stopping_rounds": 50,
            "min_samples_leaf": 5,
        }.items():
            if getattr(outer, key) != value:
                raise ValueError(f"Source EBM outer parameter mismatch: {key}")
        for key, value in {
            "outer_bags": 1,
            "inner_bags": 0,
            "interactions": 0,
            "max_rounds": 300,
            "early_stopping_rounds": 20,
            "min_samples_leaf": 5,
        }.items():
            if getattr(inner, key) != value:
                raise ValueError(f"Source EBM inner parameter mismatch: {key}")
        xgb = module.xgb_model(seed=42)
        if xgb.get_params().get("objective") != "multi:softprob":
            raise ValueError("Source XGBoost objective mismatch")
        return "candidate-k grid and explicit EBM/XGBoost source arguments match the audit"

    checker.check(
        "models",
        "audit against source",
        check_hyperparameters_against_source,
    )

    def check_eight_model_report_truthfulness() -> str:
        ranking = eight_summary.set_index("model").sort_values(
            ["macro_f1_mean", "accuracy_mean", "macro_auc_mean"],
            ascending=False,
        )
        best_model = str(ranking.index[0])
        report = (DIR_01 / "修订主模型报告.md").read_text(encoding="utf-8")
        if f"数值最高者为 **{best_model}**" not in report:
            raise ValueError(
                "Main report does not state the actual OOF Macro-F1 winner"
            )
        if "数值排名、Holm 校正后的统计显著性和 EBM 主模型角色必须分开陈述" not in report:
            raise ValueError(
                "Main report does not preserve the ranking/role/statistics boundary"
            )
        if "临床优效性" not in report:
            raise ValueError("Main report does not state the clinical claim boundary")
        return (
            f"main report names the actual OOF Macro-F1 winner ({best_model}) "
            "and keeps statistical significance separate from model role"
        )

    checker.check(
        "models",
        "model comparison honesty",
        check_eight_model_report_truthfulness,
    )

    def check_text_alignment() -> str:
        if len(text) != 18860:
            raise ValueError(f"Expected 18860 text prediction rows, got {len(text)}")
        for model in ["TF-IDF+LR", "TF-IDF+SVM"]:
            for repeat in range(1, 6):
                subset = text[
                    (text["model"] == model) & (text["repeat"] == repeat)
                ]
                if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                    raise ValueError(f"Bad text coverage: {model}, {repeat}")
                if subset["outer_fold"].nunique() != 5:
                    raise ValueError(f"Bad text fold count: {model}, {repeat}")
        ebm_ids = set(
            nested[(nested["model"] == "EBM") & (nested["repeat"] == 1)]["user_id"]
        )
        text_ids = set(
            text[(text["model"] == "TF-IDF+LR") & (text["repeat"] == 1)]["user_id"]
        )
        if ebm_ids != text_ids:
            raise ValueError("Repeat-1 patient IDs do not match")
        return "TF-IDF+LR/SVM: 5x5 coverage and exact repeat-1 patient-ID alignment with EBM"

    checker.check("baseline", "text baseline alignment", check_text_alignment)

    def check_annotation() -> str:
        if len(annotation) != 300 or annotation["user_id"].nunique() != 300:
            raise ValueError("Final annotation table is not 300 unique patients")
        if annotation["最终标签"].nunique() != 10:
            raise ValueError("Final annotation label space is not 10 classes")
        checks = pd.read_csv(DIR_05 / "最终校验结果.csv", encoding="utf-8-sig")
        failed = checks[checks["结果"] != "通过"]
        if len(failed):
            raise ValueError(f"Annotation workbook checks failed: {len(failed)}")
        return "300 unique locked labels, 10-class space, all workbook checks passed"

    checker.check("annotation", "locked annotation completeness", check_annotation)

    def check_annotation_metrics() -> str:
        table = annotation_summary.set_index("分析项")
        expected = [
            ("第一轮 A vs B（全部10类）", 0.6000, 0.4794829531),
            ("第二轮 A vs B（全部10类）", 0.8666666667, 0.8484580608),
            ("第二轮 A 手工标签 vs 程序", 0.9900, 0.9885632958),
            ("第二轮 B 手工标签 vs 程序", 0.8566666667, 0.8371212121),
            ("第二轮 A/B共识 vs 程序（260例）", 0.9884615385, 0.9864583333),
            ("专家最终 vs 程序标签", 0.9433333333, 0.9351252337),
        ]
        for name, agreement, kappa in expected:
            assert_close(table.loc[name, "百分比一致率"], agreement, 1e-6)
            assert_close(table.loc[name, "Cohen_kappa"], kappa, 1e-6)
        return "first/second-round kappa, hand-vs-program, consensus, and final comparisons match"

    checker.check("annotation", "agreement metrics", check_annotation_metrics)

    def check_label_overlap() -> str:
        development_ids = set(
            nested[(nested["model"] == "EBM") & (nested["repeat"] == 1)]["user_id"]
        )
        holdout_ids = set(holdout[holdout["model"] == "EBM"]["user_id"])
        label_ids = set(annotation["user_id"])
        development_overlap = len(label_ids & development_ids)
        holdout_overlap = len(label_ids & holdout_ids)
        if development_overlap != 240 or holdout_overlap != 0:
            raise ValueError(
                f"Unexpected overlap: development={development_overlap}, holdout={holdout_overlap}"
            )
        return "300 annotation records: 240 overlap development, 0 overlap holdout"

    checker.check("annotation", "annotation/model coverage", check_label_overlap)

    def check_confusion_matrices() -> str:
        expected_sums = {
            "最终混淆矩阵_a1_b1.csv": 300,
            "最终混淆矩阵_a2_b2.csv": 300,
            "最终混淆矩阵_final_a1.csv": 300,
            "最终混淆矩阵_final_b1.csv": 300,
            "最终混淆矩阵_final_a2.csv": 300,
            "最终混淆矩阵_final_b2.csv": 300,
            "最终混淆矩阵_final_program.csv": 300,
            "最终混淆矩阵_a2_program.csv": 300,
            "最终混淆矩阵_b2_program.csv": 300,
            "最终混淆矩阵_consensus_program.csv": 260,
        }
        for name, expected in expected_sums.items():
            matrix = read_csv(DIR_05 / name)
            numeric = matrix.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0)
            total = int(numeric.to_numpy().sum())
            if total != expected:
                raise ValueError(f"{name}: expected {expected}, got {total}")
        return f"{len(expected_sums)} fixed-label confusion matrices have correct totals"

    checker.check("annotation", "confusion matrix totals", check_confusion_matrices)

    def check_figures() -> str:
        expected_names = {
            f"figure_{index:02d}_main_performance.png"
            for index in [1]
        }
        expected_names.update(
            {
                "figure_02_holdout_confusion_ebm.png",
                "figure_03_holdout_per_class_f1_ebm.png",
                "figure_04_text_vs_structured.png",
                "figure_05_k_selection_frequency.png",
                "figure_06_k_sensitivity_inner_macro_f1.png",
                "figure_07_ebm_vs_treeshap_rank.png",
                "figure_08_annotation_agreement.png",
                "figure_09_case_438116_correct_ebm_native.png",
                "figure_10_case_478917_correct_ebm_native.png",
                "figure_11_case_452158_misclassified_ebm_native.png",
                "figure_12_eight_model_nested_performance.png",
                "figure_13_eight_model_oof_confusion_matrices.png",
                "figure_14_eight_model_holdout_confusion_matrices.png",
                "figure_15_eight_model_per_class_f1.png",
                "figure_16_eight_model_roc.png",
                "figure_17_eight_model_holdout_performance.png",
            }
        )
        figures = sorted(DIR_07.glob("*.png"))
        actual_names = {path.name for path in figures}
        if actual_names != expected_names:
            missing = sorted(expected_names - actual_names)
            extra = sorted(actual_names - expected_names)
            raise ValueError(
                f"Paper figure set mismatch; missing={missing}, extra={extra}"
            )
        bad = []
        for path in figures:
            data = path.read_bytes()
            if len(data) < 5000 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
                bad.append(path.name)
        if bad:
            raise ValueError("Invalid/empty PNG files: " + ", ".join(bad))
        return f"{len(figures)} expected non-empty PNG figures, including figures 12-17"

    checker.check("figures", "paper figure files", check_figures)

    def check_k_distribution_figure() -> str:
        path = DIR_09 / "figures" / "figure_18_eight_model_k_distribution.png"
        require_nonempty(path)
        data = path.read_bytes()
        if len(data) < 5000 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("figure_18 is not a valid non-empty PNG")
        return "supplementary figure_18 k-selection distribution is a valid PNG"

    checker.check(
        "figures",
        "model-specific k distribution figure",
        check_k_distribution_figure,
    )

    def check_eight_model_workbook() -> str:
        workbook = DIR_09 / "八模型对比结果.xlsx"
        if not zipfile.is_zipfile(workbook):
            raise ValueError("Eight-model workbook is not a valid XLSX ZIP package")
        expected_sheets = [
            "嵌套OOF汇总",
            "重复外层指标",
            "逐折指标",
            "外折选k",
            "内层k评分",
            "k分布",
            "k按重复分布",
            "外折特征目录",
            "OOF逐类指标",
            "OOF置信区间",
            "OOF混淆矩阵",
            "留出汇总",
            "留出逐类指标",
            "留出置信区间",
            "留出混淆矩阵",
            "McNemar_OOF",
            "MacroF1差值_OOF",
            "DeLong_OOF",
            "McNemar_留出",
            "MacroF1差值_留出",
            "DeLong_留出",
            "EBM回归闸门",
        ]
        with zipfile.ZipFile(workbook) as archive:
            workbook_xml = archive.read("xl/workbook.xml")
            root = ET.fromstring(workbook_xml)
            namespace = {
                "main": (
                    "http://schemas.openxmlformats.org/"
                    "spreadsheetml/2006/main"
                )
            }
            sheet_names = [
                element.attrib["name"]
                for element in root.findall(".//main:sheet", namespace)
            ]
        if sheet_names != expected_sheets:
            raise ValueError(f"Unexpected eight-model workbook sheets: {sheet_names}")
        return "eight-model workbook is a valid XLSX package with 22 locked sheets"

    checker.check(
        "models",
        "eight-model workbook integrity",
        check_eight_model_workbook,
    )

    def check_forbidden_claims() -> str:
        forbidden = [
            "EBM 性能最优",
            "两模型差异不显著",
            "差异未达到统计显著",
            "214 例独立外部验证",
            "214 例为独立外部",
            "模型已临床部署",
            "提升基层辨证一致性",
            "XGBoost 的 Macro F1 优势经 Holm 校正后仍显著",
            "Macro F1 经 Holm 校正后显著",
        ]
        negation_markers = ["不得", "不应", "不能", "禁止", "并非", "不是"]
        problems = []
        for path in sorted(OUT.glob("0[0-9]_*/*.md")):
            for line_no, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                # The prohibited-wording table intentionally lists the rejected
                # phrasing in its first column.  Its surrounding header labels
                # make the context explicit, so it is not a manuscript claim.
                if (
                    path.name == "禁用表述与结论边界.md"
                    and line.startswith("|")
                    and line_no > 4
                ):
                    continue
                for phrase in forbidden:
                    if phrase in line and not any(marker in line for marker in negation_markers):
                        problems.append(f"{path.name}:{line_no}: {phrase}")
        if problems:
            raise ValueError("Positive forbidden claims: " + "; ".join(problems))
        return "no unnegated forbidden conclusion statements found in delivery Markdown"

    checker.check("wording", "forbidden claims", check_forbidden_claims)

    def check_parameter_wording() -> str:
        forbidden_patterns = [
            re.compile(r"全局随机种子(?:固定)?[：:=为 ]*42"),
            re.compile(r"全流程(?:始终)?(?:固定)?使用(?:同一|一个)随机种子"),
        ]
        problems = []
        for path in sorted(OUT.rglob("*.md")):
            for line_no, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                for pattern in forbidden_patterns:
                    if pattern.search(line):
                        problems.append(
                            f"{path.relative_to(OUT)}:{line_no}: {pattern.pattern}"
                        )
        if problems:
            raise ValueError(
                "Incorrect randomness wording remains: " + "; ".join(problems)
            )

        required_text = {
            DIR_00 / "结果摘要.md": ["双侧", "2.583×10^-22", "n=60"],
            DIR_01 / "model_hyperparameters_audit.md": [
                "逆频率",
                "3000 棵树",
                "artifact 构建环境",
            ],
            DIR_06 / "复现实验说明.md": [
                "基础种子：42",
                "42 + repeat * 101",
                "逆频率权重",
            ],
        }
        missing = []
        for path, phrases in required_text.items():
            text = path.read_text(encoding="utf-8")
            for phrase in phrases:
                if phrase not in text:
                    missing.append(f"{path.name}: {phrase}")
        if missing:
            raise ValueError("Required parameter wording missing: " + "; ".join(missing))
        return "seed derivation, weights, and Spearman P are written without a false fixed-seed claim"

    checker.check(
        "wording",
        "hyperparameter and seed wording",
        check_parameter_wording,
    )

    def check_environment_provenance() -> str:
        artifact_env = json.loads(
            (DIR_06 / "environment_versions_artifact_build.json").read_text(
                encoding="utf-8"
            )
        )
        audit_env = json.loads(
            (DIR_06 / "environment_versions_audit.json").read_text(
                encoding="utf-8"
            )
        )
        combined = json.loads(
            (DIR_06 / "environment_versions.json").read_text(encoding="utf-8")
        )
        eight_env = json.loads(
            (DIR_06 / "environment_versions_eight_model.json").read_text(
                encoding="utf-8"
            )
        )
        if artifact_env.get("interpret") != "0.4.1":
            raise ValueError("Artifact environment is not interpret 0.4.1")
        if artifact_env.get("python") != "3.9.13":
            raise ValueError("Artifact environment Python version was overwritten")
        if combined.get("artifact_build") != artifact_env:
            raise ValueError("Combined provenance artifact_build block differs")
        if combined.get("audit_run") != audit_env:
            raise ValueError("Combined provenance audit_run block differs")
        if combined.get("eight_model_run") != eight_env:
            raise ValueError("Combined provenance eight_model_run block differs")
        for key in [
            "python",
            "numpy",
            "pandas",
            "scikit_learn",
            "scipy",
            "lightgbm",
            "catboost",
            "matplotlib",
            "joblib",
        ]:
            if not eight_env.get(key):
                raise ValueError(f"Eight-model environment lacks {key}")
        requirements = (DIR_06 / "requirements_revision.txt").read_text(
            encoding="utf-8"
        )
        for line in [
            "numpy==1.26.4",
            "pandas==1.4.4",
            "scikit-learn==1.0.2",
            "xgboost==1.7.6",
            "interpret==0.4.1",
        ]:
            if line not in requirements:
                raise ValueError(f"Artifact requirement missing: {line}")
        eight_requirements = (DIR_06 / "requirements_eight_model.txt").read_text(
            encoding="utf-8"
        )
        for package in ["lightgbm", "catboost", "openpyxl"]:
            if f"{package}==" not in eight_requirements:
                raise ValueError(
                    f"Eight-model requirement missing: {package}"
                )
        source_script = (
            DIR_06
            / "scripts"
            / "41_eight_model_nested_model_specific_k.py"
        )
        if source_script.stat().st_size < 50000:
            raise ValueError("Eight-model source script copy is unexpectedly small")
        return (
            "artifact-build, audit-run, and eight-model environments and "
            "requirements are separately locked"
        )

    checker.check(
        "reproducibility",
        "environment provenance separation",
        check_environment_provenance,
    )

    def check_artifact() -> str:
        artifact_path = DIR_01 / "ebm_revision_artifact.joblib"
        artifact = joblib.load(artifact_path)
        if artifact.get("model_name") != "EBM":
            raise ValueError("Artifact primary model is not EBM")
        features = list(artifact.get("feature_names", []))
        if len(features) != 60 or len(set(features)) != 60:
            raise ValueError(f"Artifact feature schema is not 60 unique features: {len(features)}")
        metadata = dict(artifact.get("metadata", {}))
        if int(metadata.get("k", -1)) != 60:
            raise ValueError("Artifact metadata k is not 60")
        return "EBM artifact loads with 60 unique selected features and k=60 metadata"

    checker.check("backend", "EBM artifact schema", check_artifact)

    def check_backend_module() -> str:
        module_path = ROOT / "experiment" / "deploy" / "ebm_backend.py"
        spec = importlib.util.spec_from_file_location("revision_ebm_backend", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load backend module")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        backend = module.EBMBackend(
            DIR_01 / "ebm_revision_artifact.joblib"
        )
        schema = backend.schema()
        if schema.get("model") != "EBM" or int(schema.get("k_from_nested_cv", -1)) != 60:
            raise ValueError("Backend schema is not EBM with k=60")
        if len(schema.get("selected_features", [])) != 60:
            raise ValueError("Backend schema does not contain 60 selected features")
        zeros = {name: 0 for name in schema["selected_features"]}
        response = backend.predict(zeros, include_explanation=True, top_k=5)
        error = float(
            response["local_explanation"][
                "reconstruction_max_abs_probability_error"
            ]
        )
        if error > 1e-6:
            raise ValueError(f"Backend native explanation reconstruction error: {error}")
        return f"backend predicts and explains with native EBM; reconstruction error={error:.3e}"

    checker.check("backend", "backend load/predict/explain", check_backend_module)

    def check_checksums() -> str:
        checksum_path = DIR_06 / "checksums_sha256.csv"
        table = read_csv(checksum_path)
        required = {
            "01_主模型_EBM/ebm_revision_artifact.joblib",
            "01_主模型_EBM/model_hyperparameters_audit.json",
            "01_主模型_EBM/nested_summary.csv",
            "05_标注一致性/最终汇总指标.csv",
            "07_论文用图表/figure_01_main_performance.png",
            "07_论文用图表/figure_12_eight_model_nested_performance.png",
            "07_论文用图表/figure_13_eight_model_oof_confusion_matrices.png",
            "07_论文用图表/figure_14_eight_model_holdout_confusion_matrices.png",
            "07_论文用图表/figure_15_eight_model_per_class_f1.png",
            "07_论文用图表/figure_16_eight_model_roc.png",
            "07_论文用图表/figure_17_eight_model_holdout_performance.png",
            "09_八模型对比/figures/figure_18_eight_model_k_distribution.png",
            "09_八模型对比/八模型对比结果.xlsx",
            "09_八模型对比/nested_summary.csv",
            "09_八模型对比/model_fold_k_selection.csv",
            "09_八模型对比/inner_k_scores.csv",
            "09_八模型对比/outer_fold_selected_features.csv",
            "09_八模型对比/k_selection_distribution.csv",
            "09_八模型对比/stats_mcnemar_vs_ebm_oof.csv",
            "09_八模型对比/stats_macro_f1_delta_vs_ebm_oof.csv",
            "09_八模型对比/stats_delong_vs_ebm_oof.csv",
            "09_八模型对比/ebm_gate_check.json",
            "09_八模型对比/ebm_gate_check.csv",
            "09_八模型对比/ebm_gate_differences.csv",
            "06_复现实验/scripts/41_eight_model_nested_model_specific_k.py",
            "06_复现实验/scripts/42_validate_eight_model_delivery.py",
            "06_复现实验/scripts/43_ebm_native_waterfall_figures.py",
            "06_复现实验/scripts/44_ebm_global_shap_style_figures.py",
        }
        available = set(table["relative_path"])
        missing = required - available
        if missing:
            raise ValueError("Checksums missing required paths: " + ", ".join(sorted(missing)))
        nine_files = {
            str(path.relative_to(OUT)).replace("\\", "/")
            for path in DIR_09.rglob("*")
            if path.is_file()
        }
        missing_nine = nine_files - available
        if missing_nine:
            raise ValueError(
                "Checksums omit eight-model files: "
                + ", ".join(sorted(missing_nine)[:10])
            )
        mismatches = []
        for row in table.itertuples(index=False):
            path = OUT / str(row.relative_path)
            if not path.is_file():
                mismatches.append(f"missing file: {row.relative_path}")
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != str(row.sha256):
                mismatches.append(f"hash mismatch: {row.relative_path}")
        if mismatches:
            raise ValueError("; ".join(mismatches[:10]))
        return f"{len(table)} files have matching SHA256 entries"

    checker.check("reproducibility", "checksum manifest", check_checksums)

    results = pd.DataFrame(checker.rows)
    results.to_csv(DIR_08 / "validation_results.csv", index=False, encoding="utf-8-sig")
    payload: Dict[str, Any] = {
        "status": "passed" if not checker.failed else "failed",
        "checks_total": int(len(results)),
        "checks_passed": int((results["status"] == "passed").sum()),
        "checks_failed": int((results["status"] == "failed").sum()),
        "failed_checks": checker.failed,
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    (DIR_08 / "validation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# 交付包自动校验报告",
        "",
        f"- 状态：`{payload['status']}`",
        f"- 检查总数：{payload['checks_total']}",
        f"- 通过：{payload['checks_passed']}",
        f"- 失败：{payload['checks_failed']}",
        "",
        "## 检查明细",
        "",
        "| 类别 | 检查项 | 状态 | 说明 |",
        "|---|---|---|---|",
    ]
    for row in results.itertuples(index=False):
        lines.append(
            f"| {row.category} | {row.check} | {row.status} | "
            f"{str(row.detail).replace('|', '/')} |"
        )
    lines.append("")
    (DIR_08 / "validation_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if checker.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
