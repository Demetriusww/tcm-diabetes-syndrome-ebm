# -*- coding: utf-8 -*-
"""Validate the final eight-model experiment delivery before handoff."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata as importlib_metadata
import hashlib
import json
import math
import platform
import re
import struct
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.image as matplotlib_image
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "revision" / "09_八模型对比"
FINAL_DIR = ROOT / "outputs" / "revision" / "00_投稿前必读"
MODELS = [
    "EBM",
    "XGBoost",
    "LR",
    "SVM-RBF",
    "RF",
    "LightGBM",
    "CatBoost",
    "MLP",
]
EXPECTED_DEVELOPMENT_N = 1886
EXPECTED_HOLDOUT_N = 214
EXPECTED_REPEATS = 5
EXPECTED_ENVIRONMENT = {
    "python": "3.9.13",
    "numpy": "1.26.4",
    "pandas": "1.4.4",
    "scikit_learn": "1.0.2",
    "scipy": "1.9.1",
    "xgboost": "1.7.6",
    "interpret": "0.4.1",
    "matplotlib": "3.5.2",
    "joblib": "1.1.0",
    "lightgbm": "4.6.0",
    "catboost": "1.2.10",
}
EXPECTED_EBM = {
    "accuracy_mean": 0.9249204665959703,
    "macro_f1_mean": 0.9085081997069328,
    "macro_auc_mean": 0.9925837530536109,
}
EXPECTED_EBM_HOLDOUT = {
    "accuracy_mean": 0.9532710280373832,
    "macro_f1_mean": 0.9432237877430772,
    "macro_auc_mean": 0.9986726270277412,
}


class Validation:
    def __init__(self) -> None:
        self.checks: List[Dict[str, Any]] = []

    def add(self, name: str, passed: bool, detail: Any) -> None:
        self.checks.append(
            {
                "check": name,
                "passed": bool(passed),
                "detail": detail,
            }
        )
        marker = "PASS" if passed else "FAIL"
        print(f"[{marker}] {name}: {detail}", flush=True)

    @property
    def passed(self) -> bool:
        return all(item["passed"] for item in self.checks)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Not a valid PNG file: {path}")
    return struct.unpack(">II", header[16:24])


def check_checkpoint_coverage(validation: Validation) -> None:
    checkpoint_root = OUT_DIR / "checkpoints" / "outer_folds"
    counts = {}
    for model in MODELS:
        counts[model] = sum(
            (
                checkpoint_root
                / model.lower().replace("-", "_")
                / f"repeat_{repeat:02d}"
                / f"fold_{fold:02d}.joblib"
            ).is_file()
            for repeat in range(1, EXPECTED_REPEATS + 1)
            for fold in range(1, 6)
        )
    validation.add(
        "eight_models_25_outer_fold_checkpoints",
        all(value == 25 for value in counts.values()),
        counts,
    )


def check_gate(validation: Validation) -> None:
    gate = read_json(OUT_DIR / "ebm_gate_check.json")
    k_distribution = gate.get("k_assertion", {}).get("distribution", {})
    comparisons = gate.get("comparisons", [])
    exact = all(
        item.get("exact_match") is True
        and float(item.get("max_absolute_difference", math.inf)) == 0.0
        for item in comparisons
    )
    validation.add(
        "ebm_gate_status",
        gate.get("status") == "passed" and gate.get("paper_results_usable") is True,
        {
            "status": gate.get("status"),
            "paper_results_usable": gate.get("paper_results_usable"),
        },
    )
    validation.add(
        "ebm_gate_exact_regression",
        exact and len(comparisons) == 3,
        comparisons,
    )
    validation.add(
        "ebm_gate_k60_all_25_folds",
        k_distribution == {"60": 25},
        k_distribution,
    )
    validation.add(
        "ebm_gate_outer_split_assertion",
        gate.get("outer_split_assertion", {}).get("passed") is True,
        gate.get("outer_split_assertion"),
    )
    superseded_active_files = [
        name
        for name in (
            "ebm_regression_check.json",
            "ebm_regression_check.csv",
            "ebm_regression_differences.csv",
        )
        if (OUT_DIR / name).exists()
    ]
    validation.add(
        "superseded_ebm_regression_files_not_active",
        not superseded_active_files,
        superseded_active_files,
    )


def check_k_selection(validation: Validation) -> None:
    frame = read_csv(OUT_DIR / "model_fold_k_selection.csv")
    required = {"model", "repeat", "outer_fold", "chosen_k"}
    validation.add(
        "k_selection_columns",
        required.issubset(frame.columns),
        sorted(required.difference(frame.columns)),
    )
    counts = frame.groupby("model").size().reindex(MODELS)
    duplicates = int(
        frame.duplicated(["model", "repeat", "outer_fold"]).sum()
    )
    validation.add(
        "k_selection_25_folds_each",
        counts.notna().all() and (counts == 25).all() and duplicates == 0,
        {
            "counts": {key: int(value) for key, value in counts.items()},
            "duplicates": duplicates,
        },
    )
    ebm_k = frame.loc[frame["model"] == "EBM", "chosen_k"].astype(int)
    validation.add(
        "k_selection_ebm_all_60",
        len(ebm_k) == 25 and (ebm_k == 60).all(),
        {"n": int(len(ebm_k)), "unique": sorted(ebm_k.unique().tolist())},
    )
    candidate_path = OUT_DIR / "inner_k_candidate_summary.csv"
    candidates = read_csv(candidate_path)
    candidate_counts = candidates.groupby("model").size().reindex(MODELS)
    candidate_fold_counts = (
        candidates.groupby("model")[["repeat", "outer_fold"]]
        .apply(lambda frame: len(frame.drop_duplicates()))
        .reindex(MODELS)
    )
    validation.add(
        "k_candidate_summary_complete",
        candidates.shape[1] > 0
        and candidate_counts.notna().all()
        and (candidate_counts == 250).all()
        and candidate_fold_counts.notna().all()
        and (candidate_fold_counts == 25).all()
        and not candidates.duplicated(
            ["model", "repeat", "outer_fold", "k"]
        ).any(),
        {
            "candidate_counts": {
                key: int(value) for key, value in candidate_counts.items()
            },
            "fold_counts": {
                key: int(value) for key, value in candidate_fold_counts.items()
            },
        },
    )


def check_nested_predictions(validation: Validation) -> None:
    frame = read_csv(OUT_DIR / "nested_oof_predictions.csv")
    probability_columns = [
        "prob_气阴两虚",
        "prob_痰热互结",
        "prob_肝肾阴虚",
        "prob_热盛伤津",
        "prob_肝胃郁热",
        "prob_阴阳两虚",
    ]
    counts = frame.groupby("model").size().reindex(MODELS)
    validation.add(
        "nested_oof_8_models_5_repeats",
        counts.notna().all()
        and (
            counts
            == EXPECTED_DEVELOPMENT_N * EXPECTED_REPEATS
        ).all(),
        {key: int(value) for key, value in counts.items()},
    )
    unique_per_repeat = (
        frame.groupby(["model", "repeat"])["user_id"].nunique().unstack()
    )
    validation.add(
        "nested_oof_complete_patient_coverage",
        (unique_per_repeat == EXPECTED_DEVELOPMENT_N).all().all(),
        {
            "min": int(unique_per_repeat.min().min()),
            "max": int(unique_per_repeat.max().max()),
        },
    )
    probability_sums = frame[probability_columns].sum(axis=1).to_numpy(float)
    probability_ok = bool(
        np.isfinite(frame[probability_columns].to_numpy(float)).all()
        and np.allclose(probability_sums, 1.0, atol=1e-6, rtol=0.0)
    )
    validation.add(
        "nested_oof_probabilities_finite_and_normalized",
        probability_ok,
        {
            "min_sum": float(probability_sums.min()),
            "max_sum": float(probability_sums.max()),
        },
    )
    mismatch_count = int(
        (
            frame[probability_columns].to_numpy(float).argmax(axis=1)
            != frame["y_pred"].to_numpy(int)
        ).sum()
    )
    argmax_matches = mismatch_count == 0
    validation.add(
        "nested_oof_predicted_label_matches_argmax",
        argmax_matches,
        {"mismatch_count": mismatch_count},
    )
    reference = (
        frame[frame["model"] == "EBM"][["repeat", "user_id", "y_true"]]
        .sort_values(["repeat", "user_id"])
        .reset_index(drop=True)
    )
    alignment = {}
    for model in MODELS:
        current = (
            frame[frame["model"] == model][["repeat", "user_id", "y_true"]]
            .sort_values(["repeat", "user_id"])
            .reset_index(drop=True)
        )
        alignment[model] = bool(current.equals(reference))
    validation.add(
        "nested_oof_patient_label_alignment",
        all(alignment.values()),
        alignment,
    )


def check_holdout_predictions(validation: Validation) -> None:
    frame = read_csv(OUT_DIR / "holdout_predictions.csv")
    probability_columns = [
        "prob_气阴两虚",
        "prob_痰热互结",
        "prob_肝肾阴虚",
        "prob_热盛伤津",
        "prob_肝胃郁热",
        "prob_阴阳两虚",
    ]
    counts = frame.groupby("model").size().reindex(MODELS)
    validation.add(
        "holdout_8_models_214_patients",
        counts.notna().all() and (counts == EXPECTED_HOLDOUT_N).all(),
        {key: int(value) for key, value in counts.items()},
    )
    unique_counts = frame.groupby("model")["user_id"].nunique().reindex(MODELS)
    validation.add(
        "holdout_unique_patient_coverage",
        unique_counts.notna().all() and (unique_counts == EXPECTED_HOLDOUT_N).all(),
        {key: int(value) for key, value in unique_counts.items()},
    )
    probability_sums = frame[probability_columns].sum(axis=1).to_numpy(float)
    probability_ok = bool(
        np.isfinite(frame[probability_columns].to_numpy(float)).all()
        and np.allclose(probability_sums, 1.0, atol=1e-6, rtol=0.0)
    )
    validation.add(
        "holdout_probabilities_finite_and_normalized",
        probability_ok,
        {
            "min_sum": float(probability_sums.min()),
            "max_sum": float(probability_sums.max()),
        },
    )
    mismatch_count = int(
        (
            frame[probability_columns].to_numpy(float).argmax(axis=1)
            != frame["y_pred"].to_numpy(int)
        ).sum()
    )
    validation.add(
        "holdout_predicted_label_matches_argmax",
        mismatch_count == 0,
        {"mismatch_count": mismatch_count},
    )
    reference = (
        frame[frame["model"] == "EBM"][["user_id", "y_true"]]
        .sort_values("user_id")
        .reset_index(drop=True)
    )
    alignment = {}
    for model in MODELS:
        current = (
            frame[frame["model"] == model][["user_id", "y_true"]]
            .sort_values("user_id")
            .reset_index(drop=True)
        )
        alignment[model] = bool(current.equals(reference))
    validation.add(
        "holdout_patient_label_alignment",
        all(alignment.values()),
        alignment,
    )


def check_summaries(validation: Validation) -> None:
    nested = read_csv(OUT_DIR / "nested_summary.csv")
    holdout = read_csv(OUT_DIR / "holdout_summary.csv")
    validation.add(
        "nested_summary_8_models",
        nested["model"].tolist() == MODELS,
        nested["model"].tolist(),
    )
    validation.add(
        "holdout_summary_8_models",
        holdout["model"].tolist() == MODELS,
        holdout["model"].tolist(),
    )
    nested_raw = {
        row["model"]: row
        for row in read_csv_rows(OUT_DIR / "nested_summary.csv")
    }["EBM"]
    holdout_raw = {
        row["model"]: row
        for row in read_csv_rows(OUT_DIR / "holdout_summary.csv")
    }["EBM"]
    nested_exact = {
        key: nested_raw[key] == str(value)
        for key, value in EXPECTED_EBM.items()
    }
    holdout_exact = {
        key: holdout_raw[key] == str(value)
        for key, value in EXPECTED_EBM_HOLDOUT.items()
    }
    validation.add(
        "nested_ebm_locked_values",
        all(nested_exact.values()),
        {
            "exact_text_match": nested_exact,
            "serialized_values": {
                key: nested_raw[key] for key in EXPECTED_EBM
            },
            "comparison_note": "Raw UTF-8 CSV decimal strings; no float coercion.",
        },
    )
    validation.add(
        "holdout_ebm_locked_values",
        all(holdout_exact.values()),
        {
            "exact_text_match": holdout_exact,
            "serialized_values": {
                key: holdout_raw[key] for key in EXPECTED_EBM_HOLDOUT
            },
            "comparison_note": "Raw UTF-8 CSV decimal strings; no float coercion.",
        },
    )


def check_per_class_and_confusion(validation: Validation) -> None:
    per_class = read_csv(OUT_DIR / "nested_per_class_metrics.csv")
    holdout_per_class = read_csv(OUT_DIR / "holdout_per_class_metrics.csv")
    required = {
        "model",
        "syndrome",
        "support",
        "precision",
        "recall",
        "f1",
        "f1_ci_low",
        "f1_ci_high",
    }
    validation.add(
        "nested_per_class_48_rows",
        per_class["model"].nunique() == 8
        and len(per_class) == 48
        and required.issubset(per_class.columns)
        and not per_class[list(required)].isna().any().any(),
        {
            "rows": int(len(per_class)),
            "models": int(per_class["model"].nunique()),
            "missing_columns": sorted(required.difference(per_class.columns)),
        },
    )
    validation.add(
        "holdout_per_class_48_rows",
        holdout_per_class["model"].nunique() == 8
        and len(holdout_per_class) == 48
        and required.issubset(holdout_per_class.columns)
        and not holdout_per_class[list(required)].isna().any().any(),
        {
            "rows": int(len(holdout_per_class)),
            "models": int(holdout_per_class["model"].nunique()),
            "missing_columns": sorted(required.difference(holdout_per_class.columns)),
        },
    )
    for filename, expected_total in [
        ("oof_confusion_matrix_long.csv", EXPECTED_DEVELOPMENT_N),
        ("holdout_confusion_matrix_long.csv", EXPECTED_HOLDOUT_N),
    ]:
        frame = read_csv(OUT_DIR / filename)
        totals = frame.groupby("model")["count"].sum().reindex(MODELS)
        validation.add(
            f"{filename}_all_models_complete",
            totals.notna().all() and (totals == expected_total).all(),
            {key: int(value) for key, value in totals.items()},
        )


def check_statistics(validation: Validation) -> None:
    for dataset, expected_model_rows, expected_delong_rows in [
        ("oof", 7, 42),
        ("holdout", 7, 42),
    ]:
        mcnemar = read_csv(OUT_DIR / f"stats_mcnemar_vs_ebm_{dataset}.csv")
        delta = read_csv(OUT_DIR / f"stats_macro_f1_delta_vs_ebm_{dataset}.csv")
        delong = read_csv(OUT_DIR / f"stats_delong_vs_ebm_{dataset}.csv")
        family_ok = (
            len(mcnemar) == expected_model_rows
            and len(delta) == expected_model_rows
            and len(delong) == expected_delong_rows
        )
        raw_columns = [
            (mcnemar, "p_value_exact"),
            (delta, "p_paired_permutation"),
            (delong, "p_value"),
        ]
        holm_ok = True
        for frame, raw_column in raw_columns:
            raw = frame[raw_column].to_numpy(float)
            adjusted = frame["p_holm"].to_numpy(float)
            holm_ok = holm_ok and bool(
                np.isfinite(raw).all()
                and np.isfinite(adjusted).all()
                and np.all(adjusted + 1e-12 >= raw)
                and np.all((adjusted >= 0.0) & (adjusted <= 1.0))
            )
        validation.add(
            f"statistics_{dataset}_families",
            family_ok and holm_ok,
            {
                "mcnemar_rows": int(len(mcnemar)),
                "paired_permutation_rows": int(len(delta)),
                "delong_rows": int(len(delong)),
                "holm_valid": holm_ok,
            },
        )


def check_figures_and_tables(validation: Validation) -> None:
    expected_figures = [
        "figure_12_eight_model_nested_performance.png",
        "figure_13_eight_model_oof_confusion_matrices.png",
        "figure_14_eight_model_holdout_confusion_matrices.png",
        "figure_15_eight_model_per_class_f1.png",
        "figure_16_eight_model_roc.png",
        "figure_17_eight_model_holdout_performance.png",
        "figure_18_eight_model_k_distribution.png",
    ]
    figure_details = {}
    for filename in expected_figures:
        path = OUT_DIR / "figures" / filename
        if not path.is_file():
            figure_details[filename] = {"exists": False}
            continue
        width, height = png_dimensions(path)
        image = matplotlib_image.imread(str(path))
        figure_details[filename] = {
            "exists": True,
            "bytes": int(path.stat().st_size),
            "width": int(width),
            "height": int(height),
            "pixel_std": float(np.nanstd(image)),
        }
    figures_ok = all(
        item.get("exists")
        and item.get("bytes", 0) >= 10_000
        and item.get("width", 0) >= 800
        and item.get("height", 0) >= 600
        and item.get("pixel_std", 0.0) > 0.01
        for item in figure_details.values()
    )
    validation.add("figures_12_to_18_nonblank", figures_ok, figure_details)

    expected_tables = [
        "table_10_eight_model_nested_performance.csv",
        "table_11_eight_model_holdout_performance.csv",
        "table_12_eight_model_oof_per_class_metrics.csv",
        "table_13_eight_model_holdout_per_class_metrics.csv",
        "table_14_eight_model_confidence_intervals.csv",
        "table_15_eight_model_mcnemar.csv",
        "table_16_eight_model_macro_f1_delta.csv",
        "table_17_eight_model_delong.csv",
    ]
    table_details = {}
    for filename in expected_tables:
        path = OUT_DIR / "tables" / filename
        if path.is_file():
            frame = read_csv(path)
            table_details[filename] = {
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
            }
        else:
            table_details[filename] = {"rows": 0, "columns": 0}
    validation.add(
        "tables_10_to_17_nonempty",
        all(item["rows"] > 0 and item["columns"] > 0 for item in table_details.values()),
        table_details,
    )
    per_class = read_csv(OUT_DIR / "nested_per_class_metrics.csv")
    source_tables = {
        "table_10_eight_model_nested_performance.csv": read_csv(
            OUT_DIR / "nested_summary.csv"
        ),
        "table_11_eight_model_holdout_performance.csv": read_csv(
            OUT_DIR / "holdout_summary.csv"
        ),
        "table_12_eight_model_oof_per_class_metrics.csv": per_class[
            per_class["dataset"] == "nested_oof_repeat1"
        ].reset_index(drop=True),
        "table_13_eight_model_holdout_per_class_metrics.csv": read_csv(
            OUT_DIR / "holdout_per_class_metrics.csv"
        ),
        "table_14_eight_model_confidence_intervals.csv": read_csv(
            OUT_DIR / "nested_confidence_intervals.csv"
        ),
        "table_15_eight_model_mcnemar.csv": read_csv(
            OUT_DIR / "stats_mcnemar_vs_ebm_oof.csv"
        ),
        "table_16_eight_model_macro_f1_delta.csv": read_csv(
            OUT_DIR / "stats_macro_f1_delta_vs_ebm_oof.csv"
        ),
        "table_17_eight_model_delong.csv": read_csv(
            OUT_DIR / "stats_delong_vs_ebm_oof.csv"
        ),
    }
    source_mismatches = {}
    for filename, source in source_tables.items():
        table_path = OUT_DIR / "tables" / filename
        if not table_path.is_file():
            source_mismatches[filename] = "missing"
            continue
        exported = read_csv(table_path)
        try:
            pd.testing.assert_frame_equal(
                exported,
                source.reset_index(drop=True),
                check_dtype=False,
            )
        except AssertionError as error:
            source_mismatches[filename] = str(error).splitlines()[0]
    validation.add(
        "tables_10_to_17_match_analyzed_sources",
        not source_mismatches,
        source_mismatches,
    )


def check_environment(validation: Validation) -> None:
    final_manifest = read_json(
        OUT_DIR / "environment_versions_eight_model_final.json"
    )
    gate = read_json(OUT_DIR / "environment_gate_check.json")
    distributions = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit_learn": "scikit-learn",
        "scipy": "scipy",
        "xgboost": "xgboost",
        "interpret": "interpret-core",
        "matplotlib": "matplotlib",
        "joblib": "joblib",
        "lightgbm": "lightgbm",
        "catboost": "catboost",
    }
    installed = {"python": platform.python_version()}
    for key, distribution in distributions.items():
        installed[key] = importlib_metadata.version(distribution)
    mismatches = {
        key: {"expected": final_manifest.get(key), "installed": value}
        for key, value in installed.items()
        if final_manifest.get(key) != value
    }
    pinned_mismatches = {
        key: {
            "required": expected,
            "manifest": final_manifest.get(key),
            "installed": installed.get(key),
        }
        for key, expected in EXPECTED_ENVIRONMENT.items()
        if final_manifest.get(key) != expected or installed.get(key) != expected
    }
    validation.add(
        "final_environment_matches_required_versions",
        not pinned_mismatches,
        pinned_mismatches,
    )
    validation.add(
        "final_environment_manifest_matches_runtime",
        not mismatches,
        mismatches,
    )
    validation.add(
        "environment_gate_reflects_final_state",
        gate.get("status") == "passed"
        and gate.get("ebm_gate_status") == "passed"
        and gate.get("other_models_status") == "complete"
        and gate.get("final_environment_manifest_generated") is True,
        {
            "status": gate.get("status"),
            "ebm_gate_status": gate.get("ebm_gate_status"),
            "other_models_status": gate.get("other_models_status"),
            "final_environment_manifest_generated": gate.get(
                "final_environment_manifest_generated"
            ),
        },
    )
    validation.add(
        "final_environment_gate_status",
        final_manifest.get("ebm_gate_status") == "passed"
        and final_manifest.get("generated_after_ebm_gate") is True,
        {
            "ebm_gate_status": final_manifest.get("ebm_gate_status"),
            "generated_after_ebm_gate": final_manifest.get(
                "generated_after_ebm_gate"
            ),
        },
    )


def check_handoff_documents(validation: Validation) -> None:
    expected = [
        "结果摘要.md",
        "审稿意见逐项响应矩阵.md",
        "投稿前检查清单.md",
        "论文组使用说明.md",
        "禁用表述与结论边界.md",
        "图表与正文位置映射.md",
        "局限性清单.md",
    ]
    missing = [name for name in expected if not (FINAL_DIR / name).is_file()]
    stale_patterns = [
        "实验阻塞，等待可信原始环境重建",
        "当前没有可用于重新投稿的八模型有效结果",
        "EBM 回归闸门尚未执行",
        "最终环境文件故意尚未生成",
    ]
    stale_hits = {}
    for name in expected:
        path = FINAL_DIR / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        hits = [pattern for pattern in stale_patterns if pattern in text]
        if hits:
            stale_hits[name] = hits
    validation.add(
        "handoff_documents_present",
        not missing,
        {"missing": missing},
    )
    validation.add(
        "handoff_documents_no_stale_blocker",
        not stale_hits,
        stale_hits,
    )
    blocker_files = [
        OUT_DIR / "00_原始环境重建阻塞报告.json",
        OUT_DIR / "00_原始环境重建阻塞报告.md",
    ]
    validation.add(
        "superseded_blocker_reports_removed_from_active_root",
        not any(path.exists() for path in blocker_files),
        [str(path) for path in blocker_files if path.exists()],
    )


def build_summary(validation: Validation) -> Dict[str, Any]:
    return {
        "status": "passed" if validation.passed else "failed",
        "generated_at": datetime.now().astimezone().isoformat(),
        "experimental_package_ready": validation.passed,
        "can_send_to_paper_group": validation.passed,
        "manuscript_submission_ready": False,
        "submission_note": (
            "实验部分通过审计后可交给论文组；论文合稿、作者信息、伦理材料、"
            "图表编号和全文数字一致性仍须论文组完成最终校验。"
        ),
        "n_checks": len(validation.checks),
        "n_failed": sum(not item["passed"] for item in validation.checks),
        "checks": validation.checks,
    }


def write_reports(payload: Dict[str, Any]) -> None:
    json_path = OUT_DIR / "final_delivery_audit.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# 八模型实验交付最终审计",
        "",
        f"- 状态：`{payload['status']}`",
        f"- 生成时间：`{payload['generated_at']}`",
        f"- 检查项：`{payload['n_checks']}`",
        f"- 失败项：`{payload['n_failed']}`",
        (
            "- 可交给论文组："
            f"`{payload['can_send_to_paper_group']}`"
        ),
        (
            "- 可直接投稿："
            f"`{payload['manuscript_submission_ready']}`"
        ),
        f"- 说明：{payload['submission_note']}",
        "",
        "## 逐项结果",
        "",
        "| 检查项 | 结果 | 说明 |",
        "|---|---|---|",
    ]
    for item in payload["checks"]:
        detail = json.dumps(item["detail"], ensure_ascii=False)
        if len(detail) > 500:
            detail = detail[:497] + "..."
        lines.append(
            f"| {item['check']} | "
            f"{'通过' if item['passed'] else '失败'} | "
            f"`{detail.replace('|', '/')}` |"
        )
    (OUT_DIR / "final_delivery_audit.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def write_checksum_manifest() -> None:
    destination = OUT_DIR / "SHA256SUMS_active_outputs.csv"
    rows = []
    for path in sorted(OUT_DIR.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(OUT_DIR)
        if relative.parts and relative.parts[0] == "_archive":
            continue
        if path == destination:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        rows.append(
            {
                "relative_path": relative.as_posix(),
                "size_bytes": int(path.stat().st_size),
                "sha256": digest.hexdigest(),
            }
        )
    pd.DataFrame(rows).to_csv(destination, index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/revision/09_八模型对比"),
    )
    parser.add_argument(
        "--final-dir",
        type=Path,
        default=Path("outputs/revision/00_投稿前必读"),
    )
    return parser.parse_args()


def resolve_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    global OUT_DIR, FINAL_DIR
    args = parse_args()
    OUT_DIR = resolve_repo_path(args.output_dir)
    FINAL_DIR = resolve_repo_path(args.final_dir)
    validation = Validation()
    check_checkpoint_coverage(validation)
    check_gate(validation)
    check_k_selection(validation)
    check_nested_predictions(validation)
    check_holdout_predictions(validation)
    check_summaries(validation)
    check_per_class_and_confusion(validation)
    check_statistics(validation)
    check_figures_and_tables(validation)
    check_environment(validation)
    check_handoff_documents(validation)
    payload = build_summary(validation)
    write_reports(payload)
    write_checksum_manifest()
    print(
        f"=== DELIVERY AUDIT {'PASSED' if validation.passed else 'FAILED'} ===",
        flush=True,
    )
    if not validation.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
