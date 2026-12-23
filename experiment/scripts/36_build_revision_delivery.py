# -*- coding: utf-8 -*-
"""Build the review-revision delivery package for the manuscript team."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "revision"
ANALYSIS = ROOT / "outputs" / "annotation"
LEGACY_ARTIFACT_ENV = (
    ROOT / "configs" / "environment_versions_artifact_build.json"
)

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

CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]

BASE_SEED = 42
CANDIDATE_K = [5, 8, 10, 15, 20, 30, 40, 50, 60, 71]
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


def ensure_directories() -> None:
    for path in [
        DIR_00,
        DIR_01,
        DIR_02,
        DIR_03,
        DIR_04,
        DIR_05,
        DIR_06,
        DIR_06 / "scripts",
        DIR_06 / "deploy",
        DIR_07,
        DIR_08,
        DIR_09,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def copy_file(source: Path, target: Path) -> None:
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty source file: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def write_text(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def read_csv_allow_empty(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def format_p_value(value: float) -> str:
    if float(value) < 0.001:
        mantissa, exponent = f"{float(value):.3e}".split("e")
        return f"{mantissa}×10^{int(exponent)}"
    return f"{float(value):.4f}"


def setup_fonts() -> None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_results() -> Dict[str, pd.DataFrame]:
    required = {
        "nested": DIR_01 / "nested_selected_outer_predictions.csv",
        "nested_summary": DIR_01 / "nested_summary.csv",
        "nested_repeat": DIR_01 / "nested_repeat_metrics.csv",
        "holdout": DIR_01 / "holdout_predictions.csv",
        "holdout_summary": DIR_01 / "holdout_summary.csv",
        "holdout_class": DIR_01 / "holdout_per_class_metrics.csv",
        "mcnemar": DIR_01 / "nested_repeat1_mcnemar.csv",
        "delta": DIR_01 / "nested_repeat1_macro_f1_delta.csv",
        "delong": DIR_01 / "nested_repeat1_delong.csv",
        "text_config": DIR_02 / "text_baseline_config.json",
        "text_predictions": DIR_02 / "text_outer_predictions.csv",
        "text_summary": DIR_02 / "text_model_summary.csv",
        "text_mcnemar": DIR_02 / "stats_ebm_vs_text_mcnemar.csv",
        "text_delta": DIR_02 / "stats_ebm_vs_text_macro_f1_delta.csv",
        "text_delong": DIR_02 / "stats_ebm_vs_text_delong.csv",
        "annotation_summary": ANALYSIS / "最终汇总指标.csv",
        "annotation_class": ANALYSIS / "最终逐类指标.csv",
        "annotation_labels": ANALYSIS / "最终标签明细.csv",
        "annotation_checks": ANALYSIS / "最终校验结果.csv",
        "eight_oof": EIGHT_MODEL_DIR / "nested_oof_predictions.csv",
        "eight_summary": EIGHT_MODEL_DIR / "nested_summary.csv",
        "eight_repeat": EIGHT_MODEL_DIR / "nested_repeat_metrics.csv",
        "eight_fold": EIGHT_MODEL_DIR / "nested_fold_metrics.csv",
        "eight_per_class": EIGHT_MODEL_DIR / "nested_per_class_metrics.csv",
        "eight_ci": EIGHT_MODEL_DIR / "nested_confidence_intervals.csv",
        "eight_holdout": EIGHT_MODEL_DIR / "holdout_predictions.csv",
        "eight_holdout_summary": EIGHT_MODEL_DIR / "holdout_summary.csv",
        "eight_holdout_class": EIGHT_MODEL_DIR / "holdout_per_class_metrics.csv",
        "eight_holdout_confusion": (
            EIGHT_MODEL_DIR / "holdout_confusion_matrix_counts.csv"
        ),
        "eight_selected_features": (
            EIGHT_MODEL_DIR / "outer_fold_selected_features.csv"
        ),
        "eight_fold_k": EIGHT_MODEL_DIR / "model_fold_k_selection.csv",
        "eight_inner_k": EIGHT_MODEL_DIR / "inner_k_scores.csv",
        "eight_k_distribution": EIGHT_MODEL_DIR / "k_selection_distribution.csv",
        "eight_k_by_repeat": EIGHT_MODEL_DIR / "k_selection_by_repeat.csv",
        "eight_oof_confusion": (
            EIGHT_MODEL_DIR / "oof_confusion_matrix_counts.csv"
        ),
        "eight_mcnemar": EIGHT_MODEL_DIR / "stats_mcnemar_vs_ebm_oof.csv",
        "eight_delta": EIGHT_MODEL_DIR / "stats_macro_f1_delta_vs_ebm_oof.csv",
        "eight_delong": EIGHT_MODEL_DIR / "stats_delong_vs_ebm_oof.csv",
        "eight_holdout_ci": (
            EIGHT_MODEL_DIR / "holdout_confidence_intervals.csv"
        ),
        "eight_holdout_mcnemar": (
            EIGHT_MODEL_DIR / "stats_mcnemar_vs_ebm_holdout.csv"
        ),
        "eight_holdout_delta": (
            EIGHT_MODEL_DIR / "stats_macro_f1_delta_vs_ebm_holdout.csv"
        ),
        "eight_holdout_delong": (
            EIGHT_MODEL_DIR / "stats_delong_vs_ebm_holdout.csv"
        ),
        "eight_config": EIGHT_MODEL_DIR / "protocol_config.json",
        "eight_environment": EIGHT_MODEL_DIR / "environment_versions.json",
        "eight_report": EIGHT_MODEL_DIR / "八模型_嵌套交叉验证报告_v2.md",
        "ebm_gate_check": EIGHT_MODEL_DIR / "ebm_gate_check.json",
        "ebm_gate_comparisons": EIGHT_MODEL_DIR / "ebm_gate_check.csv",
        "ebm_gate_differences": EIGHT_MODEL_DIR / "ebm_gate_differences.csv",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required results:\n" + "\n".join(missing))

    result = {
        "nested": pd.read_csv(required["nested"], encoding="utf-8-sig"),
        "nested_summary": pd.read_csv(
            required["nested_summary"], encoding="utf-8-sig"
        ),
        "nested_repeat": pd.read_csv(
            required["nested_repeat"], encoding="utf-8-sig"
        ),
        "holdout": pd.read_csv(required["holdout"], encoding="utf-8-sig"),
        "holdout_summary": pd.read_csv(
            required["holdout_summary"], encoding="utf-8-sig"
        ),
        "holdout_class": pd.read_csv(
            required["holdout_class"], encoding="utf-8-sig"
        ),
        "mcnemar": pd.read_csv(required["mcnemar"], encoding="utf-8-sig"),
        "delta": pd.read_csv(required["delta"], encoding="utf-8-sig"),
        "delong": pd.read_csv(required["delong"], encoding="utf-8-sig"),
        "text_predictions": pd.read_csv(
            required["text_predictions"], encoding="utf-8-sig"
        ),
        "text_summary": pd.read_csv(
            required["text_summary"], encoding="utf-8-sig"
        ),
        "text_mcnemar": pd.read_csv(
            required["text_mcnemar"], encoding="utf-8-sig"
        ),
        "text_delta": pd.read_csv(required["text_delta"], encoding="utf-8-sig"),
        "text_delong": pd.read_csv(required["text_delong"], encoding="utf-8-sig"),
        "annotation_summary": pd.read_csv(
            required["annotation_summary"], encoding="utf-8-sig"
        ),
        "annotation_class": pd.read_csv(
            required["annotation_class"], encoding="utf-8-sig"
        ),
        "annotation_labels": pd.read_csv(
            required["annotation_labels"], encoding="utf-8-sig"
        ),
        "annotation_checks": pd.read_csv(
            required["annotation_checks"], encoding="utf-8-sig"
        ),
        "eight_oof": pd.read_csv(required["eight_oof"], encoding="utf-8-sig"),
        "eight_summary": pd.read_csv(
            required["eight_summary"], encoding="utf-8-sig"
        ),
        "eight_repeat": pd.read_csv(
            required["eight_repeat"], encoding="utf-8-sig"
        ),
        "eight_fold": pd.read_csv(required["eight_fold"], encoding="utf-8-sig"),
        "eight_per_class": pd.read_csv(
            required["eight_per_class"], encoding="utf-8-sig"
        ),
        "eight_ci": pd.read_csv(required["eight_ci"], encoding="utf-8-sig"),
        "eight_holdout": pd.read_csv(
            required["eight_holdout"], encoding="utf-8-sig"
        ),
        "eight_holdout_summary": pd.read_csv(
            required["eight_holdout_summary"], encoding="utf-8-sig"
        ),
        "eight_holdout_class": pd.read_csv(
            required["eight_holdout_class"], encoding="utf-8-sig"
        ),
        "eight_holdout_confusion": pd.read_csv(
            required["eight_holdout_confusion"], encoding="utf-8-sig"
        ),
        "eight_selected_features": pd.read_csv(
            required["eight_selected_features"], encoding="utf-8-sig"
        ),
        "eight_fold_k": pd.read_csv(
            required["eight_fold_k"], encoding="utf-8-sig"
        ),
        "eight_inner_k": pd.read_csv(
            required["eight_inner_k"], encoding="utf-8-sig"
        ),
        "eight_k_distribution": pd.read_csv(
            required["eight_k_distribution"], encoding="utf-8-sig"
        ),
        "eight_k_by_repeat": pd.read_csv(
            required["eight_k_by_repeat"], encoding="utf-8-sig"
        ),
        "eight_oof_confusion": pd.read_csv(
            required["eight_oof_confusion"], encoding="utf-8-sig"
        ),
        "eight_mcnemar": pd.read_csv(
            required["eight_mcnemar"], encoding="utf-8-sig"
        ),
        "eight_delta": pd.read_csv(
            required["eight_delta"], encoding="utf-8-sig"
        ),
        "eight_delong": pd.read_csv(
            required["eight_delong"], encoding="utf-8-sig"
        ),
        "eight_holdout_ci": pd.read_csv(
            required["eight_holdout_ci"], encoding="utf-8-sig"
        ),
        "eight_holdout_mcnemar": pd.read_csv(
            required["eight_holdout_mcnemar"], encoding="utf-8-sig"
        ),
        "eight_holdout_delta": pd.read_csv(
            required["eight_holdout_delta"], encoding="utf-8-sig"
        ),
        "eight_holdout_delong": pd.read_csv(
            required["eight_holdout_delong"], encoding="utf-8-sig"
        ),
        "ebm_gate_comparisons": pd.read_csv(
            required["ebm_gate_comparisons"], encoding="utf-8-sig"
        ),
        "ebm_gate_differences": read_csv_allow_empty(
            required["ebm_gate_differences"]
        ),
    }
    result["text_config"] = json.loads(
        required["text_config"].read_text(encoding="utf-8")
    )
    result["hardcoded"] = required
    result["eight_config"] = json.loads(
        required["eight_config"].read_text(encoding="utf-8")
    )
    result["eight_environment"] = json.loads(
        required["eight_environment"].read_text(encoding="utf-8")
    )
    result["ebm_gate_check"] = json.loads(
        required["ebm_gate_check"].read_text(encoding="utf-8")
    )
    return result


def validate_core_data(results: Dict[str, pd.DataFrame]) -> Dict[str, int]:
    nested = results["nested"]
    for model in ["EBM", "XGBoost"]:
        for repeat in range(1, 6):
            subset = nested[(nested["model"] == model) & (nested["repeat"] == repeat)]
            if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                raise RuntimeError(f"Incomplete nested OOF coverage: {model}, {repeat}")
            if subset["outer_fold"].nunique() != 5:
                raise RuntimeError(f"Expected 5 outer folds: {model}, {repeat}")
            if set(subset["k"].astype(int)) != {60}:
                raise RuntimeError(f"Unexpected k in nested predictions: {model}, {repeat}")

    holdout = results["holdout"]
    for model in ["EBM", "XGBoost"]:
        if len(holdout[holdout["model"] == model]) != 214:
            raise RuntimeError(f"Incomplete holdout predictions: {model}")

    text = results["text_predictions"]
    if results["text_config"].get("ebm_feature_count") != 60:
        raise RuntimeError("Text baseline was not aligned to the revised k=60 EBM")
    for model in ["TF-IDF+LR", "TF-IDF+SVM"]:
        for repeat in range(1, 6):
            subset = text[(text["model"] == model) & (text["repeat"] == repeat)]
            if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                raise RuntimeError(f"Incomplete text OOF coverage: {model}, {repeat}")
            if subset["outer_fold"].nunique() != 5:
                raise RuntimeError(f"Expected 5 text outer folds: {model}, {repeat}")

    ebm_ids = set(
        nested[(nested["model"] == "EBM") & (nested["repeat"] == 1)]["user_id"]
    )
    text_ids = set(
        text[(text["model"] == "TF-IDF+LR") & (text["repeat"] == 1)]["user_id"]
    )
    if ebm_ids != text_ids:
        raise RuntimeError("Repeat-1 patient IDs differ between EBM and text baseline")

    labels = results["annotation_labels"]
    if len(labels) != 300 or labels["user_id"].nunique() != 300:
        raise RuntimeError("Locked annotation table must contain 300 unique patients")

    holdout_ids = set(holdout[holdout["model"] == "EBM"]["user_id"])
    label_ids = set(labels["user_id"])
    overlap_development = len(label_ids & ebm_ids)
    overlap_holdout = len(label_ids & holdout_ids)
    if overlap_development != 240 or overlap_holdout != 0:
        raise RuntimeError(
            "Unexpected annotation/model coverage: "
            f"development={overlap_development}, holdout={overlap_holdout}"
        )

    eight_oof = results["eight_oof"]
    if len(eight_oof) != 75440:
        raise RuntimeError(f"Expected 75440 eight-model OOF rows, got {len(eight_oof)}")
    if set(eight_oof["model"]) != set(MODEL_ORDER):
        raise RuntimeError("Eight-model OOF predictions do not contain the locked models")
    split_reference: Dict[Tuple[int, int], pd.Series] = {}
    for model in MODEL_ORDER:
        for repeat in range(1, 6):
            subset = eight_oof[
                (eight_oof["model"] == model) & (eight_oof["repeat"] == repeat)
            ]
            if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                raise RuntimeError(f"Incomplete eight-model OOF coverage: {model}, {repeat}")
            if subset["outer_fold"].nunique() != 5:
                raise RuntimeError(f"Expected 5 eight-model outer folds: {model}, {repeat}")
            if not set(subset["k"].astype(int)).issubset(set(CANDIDATE_K)):
                raise RuntimeError(f"Eight-model k is outside the candidate set: {model}, {repeat}")
            for fold in range(1, 6):
                split = (
                    subset[subset["outer_fold"] == fold]
                    .set_index("user_id")["outer_fold"]
                    .sort_index()
                )
                key = (repeat, fold)
                if key not in split_reference:
                    split_reference[key] = split
                elif not split_reference[key].equals(split):
                    raise RuntimeError(
                        "Eight models do not share identical outer-fold patient splits: "
                        f"repeat={repeat}, fold={fold}, model={model}"
                    )

    eight_holdout = results["eight_holdout"]
    if len(eight_holdout) != 1712:
        raise RuntimeError(
            f"Expected 1712 eight-model holdout rows, got {len(eight_holdout)}"
        )
    for model in MODEL_ORDER:
        subset = eight_holdout[eight_holdout["model"] == model]
        if len(subset) != 214 or subset["user_id"].nunique() != 214:
            raise RuntimeError(f"Incomplete eight-model holdout coverage: {model}")

    fold_k = results["eight_fold_k"]
    if len(fold_k) != len(MODEL_ORDER) * 25 * len(CANDIDATE_K):
        raise RuntimeError(
            "Expected a complete inner-k record for every model, outer fold and candidate"
        )
    selected_features = results["eight_selected_features"]
    for model in MODEL_ORDER:
        for repeat in range(1, 6):
            for fold in range(1, 6):
                key = (repeat, fold)
                subset = results["eight_oof"][
                    (results["eight_oof"]["model"] == model)
                    & (results["eight_oof"]["repeat"] == repeat)
                    & (results["eight_oof"]["outer_fold"] == fold)
                ]
                chosen = sorted(subset["k"].astype(int).unique().tolist())
                if len(chosen) != 1 or chosen[0] not in CANDIDATE_K:
                    raise RuntimeError(
                        f"Invalid chosen k in OOF predictions: {model}, {repeat}, {fold}"
                    )
                selection_rows = selected_features[
                    (selected_features["model"] == model)
                    & (selected_features["repeat"] == repeat)
                    & (selected_features["outer_fold"] == fold)
                ]
                if len(selection_rows) != chosen[0]:
                    raise RuntimeError(
                        "Selected-feature row count does not match chosen k: "
                        f"{model}, {repeat}, {fold}"
                    )
                if selection_rows["feature"].nunique() != chosen[0]:
                    raise RuntimeError(
                        "Selected features are not unique within an outer fold: "
                        f"{model}, {repeat}, {fold}"
                    )
    distribution = results["eight_k_distribution"]
    if len(distribution) == 0:
        raise RuntimeError("k selection distribution is empty")
    distribution_totals = distribution.groupby("model")["n_outer_folds"].sum()
    if not distribution_totals.reindex(MODEL_ORDER).eq(25).all():
        raise RuntimeError("k selection distribution does not sum to 25 folds per model")
    if len(results["eight_k_by_repeat"]) == 0:
        raise RuntimeError("k selection by-repeat table is empty")
    if len(results["eight_inner_k"]) != (
        len(MODEL_ORDER) * 5 * 5 * 4 * len(CANDIDATE_K)
    ):
        raise RuntimeError("Inner k-selection score table is incomplete")

    if len(results["eight_summary"]) != 8:
        raise RuntimeError("Eight-model summary must contain eight rows")
    if len(results["eight_per_class"]) != 48:
        raise RuntimeError("Eight-model OOF per-class table must contain 48 rows")
    if len(results["eight_fold"]) != 200:
        raise RuntimeError("Eight-model fold table must contain 200 rows")
    if len(results["eight_mcnemar"]) != 7:
        raise RuntimeError("Eight-model McNemar table must contain seven comparisons")
    if len(results["eight_delta"]) != 7:
        raise RuntimeError("Eight-model Macro-F1 table must contain seven comparisons")
    if len(results["eight_delong"]) != 42:
        raise RuntimeError("Eight-model DeLong table must contain 42 class comparisons")
    if len(results["eight_holdout_mcnemar"]) != 7:
        raise RuntimeError("Holdout McNemar table must contain seven comparisons")
    if len(results["eight_holdout_delta"]) != 7:
        raise RuntimeError("Holdout Macro-F1 table must contain seven comparisons")
    if len(results["eight_holdout_delong"]) != 42:
        raise RuntimeError("Holdout DeLong table must contain 42 class comparisons")
    gate = results["ebm_gate_check"]
    if gate.get("protocol_version") != "model_specific_k_v3_original_env":
        raise RuntimeError("Unexpected EBM gate protocol version")
    if gate.get("status") != "passed" or gate.get("paper_results_usable") is not True:
        raise RuntimeError("EBM regression gate did not pass; results are not usable")
    if gate.get("all_core_files_exact") is not True:
        raise RuntimeError("EBM regression gate reports non-exact core files")
    k_assertion = gate.get("k_assertion", {})
    if (
        k_assertion.get("passed") is not True
        or k_assertion.get("distribution") != {"60": 25}
    ):
        raise RuntimeError("EBM gate requires k=60 in all 25 outer folds")
    outer_split_assertion = gate.get("outer_split_assertion", {})
    if outer_split_assertion.get("passed") is not True:
        raise RuntimeError("EBM gate outer-split assertion did not pass")
    comparisons = gate.get("comparisons", [])
    expected_gate_datasets = {
        "nested_summary",
        "holdout_summary",
        "outer_fold_selected_features",
    }
    if {str(item.get("dataset")) for item in comparisons} != expected_gate_datasets:
        raise RuntimeError("EBM gate comparison set is incomplete")
    for item in comparisons:
        if (
            item.get("exact_match") is not True
            or float(item.get("max_absolute_difference", np.inf)) != 0.0
        ):
            raise RuntimeError(
                f"EBM gate comparison is not exact: {item.get('dataset')}"
            )
    gate_table = results["ebm_gate_comparisons"]
    if (
        len(gate_table) != 3
        or set(gate_table["dataset"].astype(str)) != expected_gate_datasets
        or not gate_table["exact_match"].astype(bool).all()
        or not gate_table["max_absolute_difference"].astype(float).eq(0.0).all()
    ):
        raise RuntimeError("EBM gate comparison CSV does not match a passing gate")
    if not results["ebm_gate_differences"].empty:
        raise RuntimeError("EBM gate differences table contains active differences")

    return {
        "annotation_development_overlap": overlap_development,
        "annotation_holdout_overlap": overlap_holdout,
        "annotation_not_in_model_evaluation": 300
        - overlap_development
        - overlap_holdout,
    }


def build_master_tables(results: Dict[str, pd.DataFrame]) -> None:
    write_csv(
        DIR_07 / "table_01_main_nested_performance.csv",
        results["eight_summary"],
    )
    write_csv(
        DIR_07 / "table_02_holdout_summary.csv",
        results["eight_holdout_summary"],
    )
    write_csv(
        DIR_07 / "table_03_holdout_per_class_ebm.csv",
        results["holdout_class"][results["holdout_class"]["model"] == "EBM"],
    )
    write_csv(DIR_07 / "table_04_main_model_tests_mcnemar.csv", results["mcnemar"])
    write_csv(
        DIR_07 / "table_05_main_model_tests_macro_f1.csv", results["delta"]
    )
    write_csv(DIR_07 / "table_06_main_model_tests_auc.csv", results["delong"])
    write_csv(DIR_07 / "table_07_text_model_summary.csv", results["text_summary"])
    write_csv(DIR_07 / "table_08_annotation_agreement.csv", results["annotation_summary"])

    distribution = (
        results["annotation_labels"]["最终标签"]
        .value_counts()
        .rename_axis("最终标签")
        .reset_index(name="例数")
    )
    write_csv(DIR_05 / "最终标签分布.csv", distribution)

    nested_counts = (
        results["nested"][
            (results["nested"]["model"] == "EBM")
            & (results["nested"]["repeat"] == 1)
        ]["y_true_label"]
        .value_counts()
        .reindex(CLASS_ORDER)
        .fillna(0)
        .astype(int)
        .rename_axis("证型")
        .reset_index(name="建模集例数")
    )
    holdout_counts = (
        results["holdout"][results["holdout"]["model"] == "EBM"]["y_true_label"]
        .value_counts()
        .reindex(CLASS_ORDER)
        .fillna(0)
        .astype(int)
        .rename_axis("证型")
        .reset_index(name="同源留出分片例数")
    )
    write_csv(
        DIR_07 / "table_09_model_dataset_class_distribution.csv",
        nested_counts.merge(holdout_counts, on="证型", how="outer"),
    )

    write_csv(
        DIR_07 / "table_10_eight_model_nested_performance.csv",
        results["eight_summary"],
    )
    write_csv(
        DIR_07 / "table_11_eight_model_holdout_performance.csv",
        results["eight_holdout_summary"],
    )
    write_csv(
        DIR_07 / "table_12_eight_model_oof_per_class_metrics.csv",
        results["eight_per_class"],
    )
    write_csv(
        DIR_07 / "table_13_eight_model_holdout_per_class_metrics.csv",
        results["eight_holdout_class"],
    )
    write_csv(
        DIR_07 / "table_14_eight_model_confidence_intervals.csv",
        results["eight_ci"],
    )
    write_csv(
        DIR_07 / "table_15_eight_model_mcnemar.csv",
        results["eight_mcnemar"],
    )
    write_csv(
        DIR_07 / "table_16_eight_model_macro_f1_delta.csv",
        results["eight_delta"],
    )
    write_csv(
        DIR_07 / "table_17_eight_model_delong.csv",
        results["eight_delong"],
    )


def copy_eight_model_outputs() -> None:
    if not EIGHT_MODEL_DIR.is_dir():
        raise FileNotFoundError(EIGHT_MODEL_DIR)
    if EIGHT_MODEL_DIR.resolve() != DIR_09.resolve():
        for source in sorted(EIGHT_MODEL_DIR.rglob("*")):
            if "checkpoints" in source.parts:
                continue
            if source.is_file():
                target = DIR_09 / source.relative_to(EIGHT_MODEL_DIR)
                copy_file(source, target)

    figure_map = {
        "figure_12_eight_model_nested_performance.png": (
            "figure_12_eight_model_nested_performance.png"
        ),
        "figure_13_eight_model_oof_confusion_matrices.png": (
            "figure_13_eight_model_oof_confusion_matrices.png"
        ),
        "figure_14_eight_model_holdout_confusion_matrices.png": (
            "figure_14_eight_model_holdout_confusion_matrices.png"
        ),
        "figure_15_eight_model_per_class_f1.png": (
            "figure_15_eight_model_per_class_f1.png"
        ),
        "figure_16_eight_model_roc.png": "figure_16_eight_model_roc.png",
        "figure_17_eight_model_holdout_performance.png": (
            "figure_17_eight_model_holdout_performance.png"
        ),
    }
    for source_name, target_name in figure_map.items():
        copy_file(EIGHT_MODEL_DIR / "figures" / source_name, DIR_07 / target_name)


def build_eight_model_workbook(results: Dict[str, pd.DataFrame]) -> None:
    workbook_path = DIR_09 / "八模型对比结果.xlsx"
    sheets = [
        ("嵌套OOF汇总", results["eight_summary"]),
        ("重复外层指标", results["eight_repeat"]),
        ("逐折指标", results["eight_fold"]),
        ("外折选k", results["eight_fold_k"]),
        ("内层k评分", results["eight_inner_k"]),
        ("k分布", results["eight_k_distribution"]),
        ("k按重复分布", results["eight_k_by_repeat"]),
        ("外折特征目录", results["eight_selected_features"]),
        ("OOF逐类指标", results["eight_per_class"]),
        ("OOF置信区间", results["eight_ci"]),
        ("OOF混淆矩阵", results["eight_oof_confusion"]),
        ("留出汇总", results["eight_holdout_summary"]),
        ("留出逐类指标", results["eight_holdout_class"]),
        ("留出置信区间", results["eight_holdout_ci"]),
        ("留出混淆矩阵", results["eight_holdout_confusion"]),
        ("McNemar_OOF", results["eight_mcnemar"]),
        ("MacroF1差值_OOF", results["eight_delta"]),
        ("DeLong_OOF", results["eight_delong"]),
        ("McNemar_留出", results["eight_holdout_mcnemar"]),
        ("MacroF1差值_留出", results["eight_holdout_delta"]),
        ("DeLong_留出", results["eight_holdout_delong"]),
        ("EBM回归闸门", results["ebm_gate_comparisons"]),
    ]
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        for sheet_name, frame in sheets:
            frame.to_excel(writer, sheet_name=sheet_name, index=False)


def write_eight_model_documents(results: Dict[str, pd.DataFrame]) -> None:
    summary = results["eight_summary"].set_index("model").loc[MODEL_ORDER]
    holdout = results["eight_holdout_summary"].set_index("model").loc[MODEL_ORDER]
    mcnemar = results["eight_mcnemar"].set_index("comparison_model")
    delta = results["eight_delta"].set_index("comparison_model")
    delong = results["eight_delong"]
    distribution = results["eight_k_distribution"]
    ranking = summary.sort_values(
        ["macro_f1_mean", "accuracy_mean", "macro_auc_mean"],
        ascending=False,
    )
    best_macro_model = str(ranking.index[0])
    metric_winners = {
        "Accuracy": str(summary["accuracy_mean"].idxmax()),
        "Macro F1": str(summary["macro_f1_mean"].idxmax()),
        "Macro AUC": str(summary["macro_auc_mean"].idxmax()),
    }
    holdout_winners = {
        "Accuracy": str(holdout["accuracy_mean"].idxmax()),
        "Macro F1": str(holdout["macro_f1_mean"].idxmax()),
        "Macro AUC": str(holdout["macro_auc_mean"].idxmax()),
    }

    oof_rows = "\n".join(
        "| {model} | {accuracy:.4f}±{accuracy_sd:.4f} "
        "[{accuracy_ci_low:.4f}, {accuracy_ci_high:.4f}] | "
        "{macro_f1:.4f}±{macro_f1_sd:.4f} "
        "[{macro_f1_ci_low:.4f}, {macro_f1_ci_high:.4f}] | "
        "{macro_auc:.4f}±{macro_auc_sd:.4f} "
        "[{macro_auc_ci_low:.4f}, {macro_auc_ci_high:.4f}] |".format(
            model=model,
            accuracy=row["accuracy_mean"],
            accuracy_sd=row["accuracy_sd"],
            accuracy_ci_low=row["accuracy_ci_low"],
            accuracy_ci_high=row["accuracy_ci_high"],
            macro_f1=row["macro_f1_mean"],
            macro_f1_sd=row["macro_f1_sd"],
            macro_f1_ci_low=row["macro_f1_ci_low"],
            macro_f1_ci_high=row["macro_f1_ci_high"],
            macro_auc=row["macro_auc_mean"],
            macro_auc_sd=row["macro_auc_sd"],
            macro_auc_ci_low=row["macro_auc_ci_low"],
            macro_auc_ci_high=row["macro_auc_ci_high"],
        )
        for model, row in summary.iterrows()
    )
    holdout_rows = "\n".join(
        "| {model} | {accuracy:.4f} | {macro_f1:.4f} | {macro_auc:.4f} |".format(
            model=model,
            accuracy=row["accuracy_mean"],
            macro_f1=row["macro_f1_mean"],
            macro_auc=row["macro_auc_mean"],
        )
        for model, row in holdout.iterrows()
    )
    k_rows = "\n".join(
        "| {model} | {description} |".format(
            model=model,
            description="；".join(
                f"k={int(row.chosen_k)}: "
                f"{int(row.n_outer_folds)}/25"
                for row in distribution[
                    distribution["model"] == model
                ].sort_values("chosen_k").itertuples(index=False)
            ),
        )
        for model in MODEL_ORDER
    )

    significant_mcnemar = mcnemar[mcnemar["p_holm"] < 0.05]
    significant_delta = delta[delta["p_holm"] < 0.05]
    significant_delong = delong[delong["p_holm"] < 0.05]
    mcnemar_text = "；".join(
        f"{model}（差值 {row['delta_accuracy_comparison_minus_reference']:+.4f}，"
        f"Holm P={format_p_value(row['p_holm'])}）"
        for model, row in significant_mcnemar.iterrows()
    )
    delta_text = "；".join(
        f"{model}（差值 {row['delta_macro_f1_comparison_minus_reference']:+.4f}，"
        f"Holm P={format_p_value(row['p_holm'])}）"
        for model, row in significant_delta.iterrows()
    )
    delong_counts = (
        significant_delong.groupby("comparison_model").size().to_dict()
    )
    delong_text = "；".join(
        f"{model} {delong_counts[model]} 类（"
        + "、".join(
            f"{row['syndrome']} Holm P={format_p_value(row['p_holm'])}"
            for _, row in significant_delong[
                significant_delong["comparison_model"] == model
            ].iterrows()
        )
        + "）"
        for model in MODEL_ORDER[1:]
        if model in delong_counts and delong_counts[model] > 0
    )
    mcnemar_text = mcnemar_text or "无"
    delta_text = delta_text or "无"
    delong_text = delong_text or "无"
    gate = results["ebm_gate_check"]
    gate_rows = "\n".join(
        "| {dataset} | {n_difference_cells} | "
        "{max_absolute_difference:.3e} | {exact_match} |".format(
            **item
        )
        for item in gate["comparisons"]
    )
    gate_statement = (
        "原始环境中 EBM 的嵌套结果、留出结果和外层折特征选择均与锁定结果逐位一致，"
        "允许继续运行其余模型。"
        if gate["status"] == "passed" and gate["paper_results_usable"] is True
        else (
            "EBM 回归闸门未通过，论文组不得静默替换锁定结果，"
            "必须先核对运行环境与差异来源。"
        )
    )

    report = f"""# 八模型统一嵌套比较论文口径

## 比较范围

本轮保留投稿所需的八模型比较：EBM、XGBoost、LR、SVM-RBF、RF、LightGBM、CatBoost 和 MLP。八个模型均在同一 1,886 例开发集、同一套患者级 5 次重复 × 5 个外层折、同一四折内层划分、同一六类标签和同一评价代码上比较。

模型角色必须分开陈述：

- EBM：主预测模型、原生解释模型和演示系统后端。
- XGBoost：树模型数值对照，并承担 TreeSHAP 跨模型解释互证。
- LR、SVM-RBF、RF、LightGBM、CatBoost、MLP：统一协议下的补充比较基线。

因此，“八模型比较”可以写入论文，但不能把数值最高自动等同于最适合临床部署或最适合解释。

## 特征与拟合口径

- 输入候选特征：71 项；八个模型均在每个外层训练折内独立执行卡方排序，并由自身四折内层 Macro F1 从 `{CANDIDATE_K}` 中选 `k`，平局取较小 `k`。
- XGBoost 与六个对照模型均未复用 EBM 的特征列表或旧预测；每个模型、每个外层折的选 `k` 和特征目录见 `model_fold_k_selection.csv` 与 `outer_fold_selected_features.csv`。
- 外层测试折从未参与特征排序、选 `k`、拟合或调参。
- LR、RF、LightGBM、CatBoost 和 MLP 使用逆频率样本权重；SVM-RBF 在校准管线内使用 `class_weight='balanced'`；MLP 通过 `mlp__sample_weight` 传入同一逆频率权重。
- `01_主模型_EBM` 中固定 60 项的 EBM 是部署 artifact；它不替代本目录中八模型逐外折选 `k` 的公平比较结果。

## 5×5 嵌套外层 OOF

| 模型 | Accuracy 均值±SD [95%CI] | Macro F1 均值±SD [95%CI] | Macro AUC 均值±SD [95%CI] |
|---|---:|---:|---:|
{oof_rows}

结论边界：

- 预先指定的选优标准是五次外层重复的 OOF Macro F1 均值；本次数值最优模型为 **{best_macro_model}**。
- 各指标数值最高者分别为 Accuracy={metric_winners["Accuracy"]}、Macro F1={metric_winners["Macro F1"]}、Macro AUC={metric_winners["Macro AUC"]}。这些排名不替代 Holm 校正后的统计结论。
- McNemar 经 Holm 校正后仍有显著 Accuracy 差异：{mcnemar_text}。差值方向均为“比较模型减 EBM”。
- Macro F1 配对置换经 Holm 校正后仍显著：{delta_text}。
- 逐证型 DeLong 经 Holm 校正后的显著差异仅见于：{delong_text}。不能概括为所有模型在各类别均有显著 AUC 差异。

## 各模型选 k 分布

| 模型 | 25 个外层折的选 k 分布 |
|---|---|
{k_rows}

选 `k` 不是全局固定值；论文正文和补充材料必须按模型报告分布，或说明众数及范围，不能重新写成“八模型统一使用 60 项”。

## EBM 回归闸门

- 闸门状态：`{gate["status"]}`；论文结果可用：`{gate["paper_results_usable"]}`。
- {gate_statement}
- `k` 断言：{gate["k_assertion"]["distribution"]}；外层划分断言通过：`{gate["outer_split_assertion"]["passed"]}`。
- 活动差异文件为空才表示通过；差异逐行记录见 `ebm_gate_differences.csv`。

| 数据集 | 差异单元格 | 最大绝对差 | 逐位一致 |
|---|---:|---:|---|
{gate_rows}

## 214 例同源留出分片

| 模型 | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
{holdout_rows}

- 留出分片中 Accuracy 数值最高者为 {holdout_winners["Accuracy"]}，Macro F1 为 {holdout_winners["Macro F1"]}，Macro AUC 为 {holdout_winners["Macro AUC"]}。这是单次同源留出评估，没有用于模型选择，也不构成外部验证或临床优效性证据。
- 214 例来自同一数据体系，只能写作“同源留出分片”。

## 文件入口

- `八模型对比结果.xlsx`：汇总 OOF、重复、逐折、选 k、内层评分、特征目录、逐类指标、区间、混淆矩阵、留出、统计检验和 EBM 回归闸门。
- `nested_summary.csv`、`holdout_summary.csv`：主表。
- `nested_per_class_metrics.csv`、`holdout_per_class_metrics.csv`：逐类指标。
- `stats_mcnemar_vs_ebm_oof.csv`、`stats_macro_f1_delta_vs_ebm_oof.csv`、`stats_delong_vs_ebm_oof.csv`：OOF 统计检验；留出分片另附同名 `_holdout` 文件。
- `figures/`：八模型 OOF、留出、逐类、ROC 和混淆矩阵图。
"""
    write_text(DIR_09 / "八模型比较论文口径.md", report)


def write_main_report(results: Dict[str, pd.DataFrame]) -> None:
    summary = results["eight_summary"].set_index("model")
    holdout = results["eight_holdout_summary"].set_index("model")
    ranking = summary.loc[MODEL_ORDER].sort_values(
        ["macro_f1_mean", "accuracy_mean", "macro_auc_mean"],
        ascending=False,
    )
    best_macro_model = str(ranking.index[0])
    metric_winners = {
        "Accuracy": str(summary.loc[MODEL_ORDER, "accuracy_mean"].idxmax()),
        "Macro F1": str(summary.loc[MODEL_ORDER, "macro_f1_mean"].idxmax()),
        "Macro AUC": str(summary.loc[MODEL_ORDER, "macro_auc_mean"].idxmax()),
    }
    holdout_winners = {
        "Accuracy": str(holdout.loc[MODEL_ORDER, "accuracy_mean"].idxmax()),
        "Macro F1": str(holdout.loc[MODEL_ORDER, "macro_f1_mean"].idxmax()),
        "Macro AUC": str(holdout.loc[MODEL_ORDER, "macro_auc_mean"].idxmax()),
    }
    mcnemar_table = results["eight_mcnemar"].set_index("comparison_model")
    delta_table = results["eight_delta"].set_index("comparison_model")
    delong_table = results["eight_delong"]
    if best_macro_model == "EBM":
        best_comparison_model = str(ranking.drop(index="EBM").index[0])
        best_comparison_note = (
            "EBM 的 OOF Macro F1 数值最高；该排名仍不能替代统计显著性与"
            "临床部署判断。"
        )
    else:
        best_comparison_model = best_macro_model
        best_comparison_note = (
            f"OOF Macro F1 数值最高者为 {best_macro_model}；排名、Holm "
            "校正结果和模型角色必须分开陈述。"
        )
    best_mcnemar = mcnemar_table.loc[best_comparison_model]
    best_delta = delta_table.loc[best_comparison_model]
    best_delong = delong_table[
        delong_table["comparison_model"] == best_comparison_model
    ]
    ebm_higher = best_delong[
        (best_delong["p_holm"] < 0.05)
        & (best_delong["delta_auc_comparison_minus_reference"] < 0)
    ]
    comparison_higher = best_delong[
        (best_delong["p_holm"] < 0.05)
        & (best_delong["delta_auc_comparison_minus_reference"] > 0)
    ]
    local_validation = json.loads(
        (DIR_01 / "ebm_native_explanation_validation.json").read_text(
            encoding="utf-8"
        )
    )

    oof_rows = "\n".join(
        "| {model} | {accuracy:.4f}±{accuracy_sd:.4f} | "
        "{macro_f1:.4f}±{macro_f1_sd:.4f} | "
        "{macro_auc:.4f}±{macro_auc_sd:.4f} |".format(
            model=model,
            accuracy=row["accuracy_mean"],
            accuracy_sd=row["accuracy_sd"],
            macro_f1=row["macro_f1_mean"],
            macro_f1_sd=row["macro_f1_sd"],
            macro_auc=row["macro_auc_mean"],
            macro_auc_sd=row["macro_auc_sd"],
        )
        for model, row in summary.loc[MODEL_ORDER].iterrows()
    )
    holdout_rows = "\n".join(
        "| {model} | {accuracy:.4f} | {macro_f1:.4f} | {macro_auc:.4f} |".format(
            model=model,
            accuracy=row["accuracy_mean"],
            macro_f1=row["macro_f1_mean"],
            macro_auc=row["macro_auc_mean"],
        )
        for model, row in holdout.loc[MODEL_ORDER].iterrows()
    )
    delong_statement = (
        f"相对 {best_comparison_model}，EBM 在 {len(ebm_higher)}/6 类、"
        f"{best_comparison_model} 在 {len(comparison_higher)}/6 类具有 "
        "Holm 校正后显著的 AUC 优势；不能外推为全类别优势。"
    )

    report = f"""# 修订主模型：EBM 主模型、八模型对照与统计边界

## 模型定位

- EBM 是主预测模型、原生解释模型和演示系统后端。
- XGBoost 是数值对照模型，并承担 TreeSHAP 跨模型解释互证；TreeSHAP 不替代 EBM 原生解释。
- LR、SVM-RBF、RF、LightGBM、CatBoost 和 MLP 是同一评价协议下的补充比较基线。
- 主模型选择依据是原生可加解释、解释与部署后端一致及研究原型需求，不是预测性能排名第一。

## 5×5 嵌套外层 OOF

| 模型 | Accuracy 均值±SD | Macro F1 均值±SD | Macro AUC 均值±SD |
|---|---:|---:|---:|
{oof_rows}

- 按预先指定的 OOF Macro F1 均值选优，数值最高者为 **{best_macro_model}**；Accuracy、Macro F1、Macro AUC 的数值最高者分别为 {metric_winners["Accuracy"]}、{metric_winners["Macro F1"]}、{metric_winners["Macro AUC"]}。{best_comparison_note}
- 八模型使用同一 1,886 例开发集、同一患者级 5 次重复 × 5 个外层折、同一四折内层划分和同一评价代码；每个模型在外层训练折内独立卡方排序并从 {CANDIDATE_K} 中选 `k`，不复用 EBM 的特征列表。

## 最优数值模型与 EBM 的关键统计结果

- 用于展示统计差异的数值最优对照模型：**{best_comparison_model}**。
- Accuracy McNemar（Repeat 1）：EBM 单独正确 {int(best_mcnemar["reference_only_correct"])} 例，{best_comparison_model} 单独正确 {int(best_mcnemar["comparison_only_correct"])} 例；未校正 `P={best_mcnemar["p_value_exact"]:.6f}`，Holm 校正 `P={best_mcnemar["p_holm"]:.6f}`。
- Macro F1 差（{best_comparison_model}−EBM）为 `{best_delta["delta_macro_f1_comparison_minus_reference"]:+.6f}`，95% bootstrap CI 为 `[{best_delta["bootstrap_ci_low"]:+.6f}, {best_delta["bootstrap_ci_high"]:+.6f}]`；配对置换未校正 `P={best_delta["p_paired_permutation"]:.6f}`，Holm 校正 `P={best_delta["p_holm"]:.6f}`。
- 逐证型 DeLong 检验经 Holm 校正后：{delong_statement}

## 214 例同源留出分片

| 模型 | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
{holdout_rows}

- 该分片为同源留出数据，不是独立外部队列或多中心验证。
- 该分片不参与模型选择，不能作为临床优效性证据。
- 留出 Accuracy、Macro F1、Macro AUC 的数值最高者分别为 {holdout_winners["Accuracy"]}、{holdout_winners["Macro F1"]}、{holdout_winners["Macro AUC"]}。

## 解释与部署一致性

- EBM 原生解释的概率重建最大绝对误差为 `{float(local_validation["max_abs_probability_reconstruction_error"]):.3e}`，阈值为 `{float(local_validation["tolerance"]):.1e}`。
- EBM 部署 artifact 使用固定 60 项锁定特征，演示系统后端与部署主模型、原生解释走同一模型链路；该部署口径不替代八模型逐外折独立选 `k` 的公平比较。
- 214 例留出评估、八模型统计检验和完整逐类结果均可在 `09_八模型对比` 中复核。

## 结论边界

- 当前实验支持“八模型统一协议下的预测性能比较”；数值排名必须按实际结果报告，不能预设 EBM、XGBoost 或任何模型必然领先。
- 当前实验支持 EBM 作为原生可解释主模型的研究原型定位，不支持临床部署、临床获益或因果机制结论。
- 数值排名、Holm 校正后的统计显著性和 EBM 主模型角色必须分开陈述；不能把任一数字排名直接写成临床优效性。
"""
    write_text(DIR_01 / "修订主模型报告.md", report)


def make_main_performance_figure(results: Dict[str, pd.DataFrame]) -> None:
    summary = (
        results["nested_summary"]
        .pivot(index="model", columns="metric", values="mean")
        .loc[["EBM", "XGBoost"]]
    )
    metrics = ["accuracy", "macro_f1", "macro_auc"]
    labels = ["Accuracy", "Macro F1", "Macro AUC"]
    x = np.arange(len(metrics))
    width = 0.34
    colors = {"EBM": "#2F6B8A", "XGBoost": "#D78B43"}

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300)
    for offset, model in [(-width / 2, "EBM"), (width / 2, "XGBoost")]:
        values = summary.loc[model, metrics].to_numpy(dtype=float)
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=model,
            color=colors[model],
            alpha=0.92,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.002,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("5×5 嵌套外层 OOF 指标")
    ax.set_title("EBM 主模型与 XGBoost 数值对照", pad=28)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DIR_07 / "figure_01_main_performance.png", bbox_inches="tight")
    plt.close(fig)


def make_annotation_figure(results: Dict[str, pd.DataFrame]) -> None:
    summary = results["annotation_summary"]
    selected = [
        "第一轮 A vs B（全部10类）",
        "第二轮 A vs B（全部10类）",
        "第二轮 A 手工标签 vs 程序",
        "第二轮 B 手工标签 vs 程序",
        "专家最终 vs 程序标签",
    ]
    short_labels = ["第一轮\nA/B", "第二轮\nA/B", "A2 vs\n程序", "B2 vs\n程序", "最终 vs\n程序"]
    subset = summary.set_index("分析项").loc[selected]
    agreement = subset["百分比一致率"].to_numpy(dtype=float)
    kappa = subset["Cohen_kappa"].to_numpy(dtype=float)
    x = np.arange(len(selected))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300, sharex=True)
    for ax, values, title, color in [
        (axes[0], agreement, "百分比一致率", "#4C7A6B"),
        (axes[1], kappa, "Cohen's κ", "#9B6A46"),
    ]:
        bars = ax.bar(x, values, width, color=color, alpha=0.92)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("盲态标注与程序规则一致性", fontsize=12)
    fig.tight_layout()
    fig.savefig(DIR_07 / "figure_08_annotation_agreement.png", bbox_inches="tight")
    plt.close(fig)


def copy_annotation_outputs() -> None:
    files = [
        "最终标签锁定与一致性分析.xlsx",
        "最终汇总指标.csv",
        "最终逐类指标.csv",
        "最终标签明细.csv",
        "最终校验结果.csv",
        "专家仲裁明细.csv",
        "合并标注明细.csv",
        "第二轮分歧明细.csv",
        "程序标签不一致明细.csv",
        "第一轮混淆矩阵_全部标签.csv",
        "第二轮混淆矩阵_全部标签.csv",
        "第一轮混淆矩阵_7类映射.csv",
        "第二轮混淆矩阵_7类映射.csv",
        "第一轮混淆矩阵_7类敏感性.csv",
        "第二轮混淆矩阵_7类敏感性.csv",
        "最终混淆矩阵_a1_b1.csv",
        "最终混淆矩阵_a2_b2.csv",
        "最终混淆矩阵_a1_b1_7.csv",
        "最终混淆矩阵_a2_b2_7.csv",
        "最终混淆矩阵_final_a1.csv",
        "最终混淆矩阵_final_b1.csv",
        "最终混淆矩阵_final_a2.csv",
        "最终混淆矩阵_final_b2.csv",
        "最终混淆矩阵_final_program.csv",
        "最终混淆矩阵_a2_program.csv",
        "最终混淆矩阵_b2_program.csv",
        "最终混淆矩阵_consensus_program.csv",
        "A第二轮_vs_程序混淆矩阵.csv",
        "B第二轮_vs_程序混淆矩阵.csv",
        "最终标签锁定说明.md",
    ]
    for name in files:
        copy_file(ANALYSIS / name, DIR_05 / name)


def copy_paper_figures() -> None:
    copies = {
        DIR_01 / "figures/figure_holdout_confusion_matrix.png": DIR_07
        / "figure_02_holdout_confusion_ebm.png",
        DIR_01 / "figures/figure_holdout_per_class_f1.png": DIR_07
        / "figure_03_holdout_per_class_f1_ebm.png",
        DIR_02 / "figures/figure_text_vs_ebm_aligned.png": DIR_07
        / "figure_04_text_vs_structured.png",
        DIR_03 / "figures/figure_k_selection_frequency.png": DIR_07
        / "figure_05_k_selection_frequency.png",
        DIR_03 / "figures/figure_k_sensitivity_inner_macro_f1.png": DIR_07
        / "figure_06_k_sensitivity_inner_macro_f1.png",
        DIR_04 / "figures/figure_ebm_vs_treeshap_rank.png": DIR_07
        / "figure_07_ebm_vs_treeshap_rank.png",
        DIR_04 / "figures/case_438116_ebm_native_contributions.png": DIR_07
        / "figure_09_case_438116_correct_ebm_native.png",
        DIR_04 / "figures/case_478917_ebm_native_contributions.png": DIR_07
        / "figure_10_case_478917_correct_ebm_native.png",
        DIR_04 / "figures/case_452158_ebm_native_contributions.png": DIR_07
        / "figure_11_case_452158_misclassified_ebm_native.png",
    }
    for source, target in copies.items():
        copy_file(source, target)


def write_annotation_scope(overlaps: Dict[str, int]) -> None:
    coverage = pd.DataFrame(
        [
            {
                "核验项": "锁定标签总例数",
                "例数": 300,
                "说明": "两轮盲态标注与最终复核的完整标签表。",
            },
            {
                "核验项": "与1886例开发集重合",
                "例数": overlaps["annotation_development_overlap"],
                "说明": "按 user_id 核验；只能称重合样本，不能称300例全部进入模型。",
            },
            {
                "核验项": "与214例同源留出分片重合",
                "例数": overlaps["annotation_holdout_overlap"],
                "说明": "未与留出分片重合，避免用重标信息污染该分片的评估表述。",
            },
            {
                "核验项": "未进入本次建模或留出评估",
                "例数": overlaps["annotation_not_in_model_evaluation"],
                "说明": "这些记录用于标签一致性研究，不应与模型样本数相加。",
            },
        ]
    )
    write_csv(DIR_05 / "标签覆盖核验.csv", coverage)


def write_00_documents(
    results: Dict[str, pd.DataFrame],
    overlaps: Dict[str, int],
) -> None:
    nested = results["eight_summary"].set_index("model").loc[MODEL_ORDER]
    holdout = (
        results["eight_holdout_summary"].set_index("model").loc[MODEL_ORDER]
    )
    ranking = nested.sort_values(
        ["macro_f1_mean", "accuracy_mean", "macro_auc_mean"],
        ascending=False,
    )
    best_macro_model = str(ranking.index[0])
    oof_winners = {
        "Accuracy": str(nested["accuracy_mean"].idxmax()),
        "Macro F1": str(nested["macro_f1_mean"].idxmax()),
        "Macro AUC": str(nested["macro_auc_mean"].idxmax()),
    }
    holdout_winners = {
        "Accuracy": str(holdout["accuracy_mean"].idxmax()),
        "Macro F1": str(holdout["macro_f1_mean"].idxmax()),
        "Macro AUC": str(holdout["macro_auc_mean"].idxmax()),
    }
    distribution = results["eight_k_distribution"]
    k_summary = "；".join(
        f"{model_name}："
        + "、".join(
            f"k={int(row.chosen_k)}（{int(row.n_outer_folds)}/25）"
            for row in distribution[
                distribution["model"] == model_name
            ].sort_values("chosen_k").itertuples(index=False)
        )
        for model_name in MODEL_ORDER
    )
    eight_mcnemar = results["eight_mcnemar"].set_index("comparison_model")
    eight_delta = results["eight_delta"].set_index("comparison_model")
    xgb_mcnemar = eight_mcnemar.loc["XGBoost"]
    xgb_delta = eight_delta.loc["XGBoost"]
    text = results["text_summary"].set_index("model")
    annotation = results["annotation_summary"].set_index("分析项")
    treeshap = json.loads(
        (DIR_04 / "treeshap_crosscheck_summary.json").read_text(encoding="utf-8")
    )
    oof_rows = "\n".join(
        "| {model} | {accuracy:.4f}±{accuracy_sd:.4f} | "
        "{macro_f1:.4f}±{macro_f1_sd:.4f} | "
        "{macro_auc:.4f}±{macro_auc_sd:.4f} |".format(
            model=model,
            accuracy=row["accuracy_mean"],
            accuracy_sd=row["accuracy_sd"],
            macro_f1=row["macro_f1_mean"],
            macro_f1_sd=row["macro_f1_sd"],
            macro_auc=row["macro_auc_mean"],
            macro_auc_sd=row["macro_auc_sd"],
        )
        for model, row in nested.iterrows()
    )
    holdout_rows = "\n".join(
        "| {model} | {accuracy:.4f} | {macro_f1:.4f} | {macro_auc:.4f} |".format(
            model=model,
            accuracy=row["accuracy_mean"],
            macro_f1=row["macro_f1_mean"],
            macro_auc=row["macro_auc_mean"],
        )
        for model, row in holdout.iterrows()
    )

    readme = f"""# 论文组使用说明

生成日期：{datetime.now().strftime("%Y-%m-%d")}

## 先看结论

本交付包已经提供支撑论文重写的实验数据、统计结果、解释结果、标注一致性结果和复现实验材料。它不等于“稿件已经改完”：论文组必须据此重写摘要、方法、结果、讨论、局限性和结论，不能只在旧稿上替换几个数字后重新投稿。

当前最重要的口径变化如下。

1. 论文保留八模型统一比较：EBM、XGBoost、LR、SVM-RBF、RF、LightGBM、CatBoost 和 MLP。八者使用同一 1,886 例开发集、同一患者级 5×5 外层折、同一四折内层划分和同一评价代码，但每个模型独立选 `k`。
2. EBM 是主预测模型、原生解释模型和演示系统后端；XGBoost 是树模型数值对照并承担 TreeSHAP 跨模型互证；其余六模型是补充比较基线。
3. 八个模型均从 {CANDIDATE_K} 中由自身内层 Macro F1 选 `k`，平局取较小值；固定 60 项只属于 EBM 部署 artifact，不是八模型公平比较的统一特征数。
4. 按 OOF Macro F1 均值，本次数值最优模型为 {best_macro_model}；Accuracy、Macro F1、Macro AUC 的 OOF 数值最高者分别为 {oof_winners["Accuracy"]}、{oof_winners["Macro F1"]}、{oof_winners["Macro AUC"]}。卡方排序、选 `k`、拟合和评价均只在外层训练/评价边界内完成。
5. 214 例是同源留出分片，不是独立外部队列、多中心验证或临床验证。
6. 旧稿的固定 15 特征、旧 30 特征主结果、旧外部验证和旧 ZY-BERT 主基线不得与新结果混表。

## 推荐使用顺序

1. 先读 `结果摘要.md` 和 `禁用表述与结论边界.md`，锁定全文数字与结论边界。
2. 按 `审稿意见逐项响应矩阵.md` 改写摘要、2.1–2.6、3.2–3.4、4.1–4.6 和结语。
3. 使用 `07_论文用图表` 中的统一表格和图，不再从旧目录挑选数字。
4. 论文正文完成后，用 `图表与正文位置映射.md` 逐项核对编号、样本量、指标和统计检验。
5. 最后检查引用、伦理/数据可用性/代码声明、投稿信和目标期刊匹配性。

## 目录说明

- `00_投稿前必读`：结论口径、审稿响应矩阵、局限性和图表映射。
- `01_主模型_EBM`：嵌套重跑、留出分片、统计检验、模型卡和部署 artifact。
- `02_文本基线公平比较`：同一患者折、同一标签、同一评价代码下的文本对照。
- `03_特征数敏感性`：旧固定候选协议结果；本次八模型逐折独立选 `k` 见 `09_八模型对比`。
- `04_EBM原生解释`：全局/局部原生贡献、病例解释和 TreeSHAP 互证。
- `05_标注一致性`：300 例最终锁定标签、两轮 κ、逐类指标和完整混淆矩阵。
- `06_复现实验`：运行顺序、环境、校验和与修订脚本副本。
- `07_论文用图表`：建议直接用于论文的表格和图。
- `08_自动校验`：机器可读校验结果与问题清单。
- `09_八模型对比`：八模型统一嵌套比较的完整结果、统计检验、图表副本和工作簿。

## 交付判断

实验证据层面已足以支撑论文重写；论文正文、图表编号、引用、声明和投稿信完成后，才可判断是否达到重新投稿状态。当前不能把本文件夹直接作为投稿稿件提交。
"""
    write_text(DIR_00 / "论文组使用说明.md", readme)

    summary = f"""# 实验结果摘要

## 数据与标签

- 六类建模开发集：1886 例；同源留出分片：214 例。
- 锁定标注表：300 例，其中与开发集重合 {overlaps["annotation_development_overlap"]} 例，与留出分片重合 {overlaps["annotation_holdout_overlap"]} 例。
- 建模标签：气阴两虚、痰热互结、肝肾阴虚、热盛伤津、肝胃郁热、阴阳两虚。
- 标注空间另含肝郁脾虚、肠道湿热、脾胃不和和待复核；最终 300 例中有 21 例待复核。

## 5×5 嵌套外层 OOF

| 模型 | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
{oof_rows}

- 按 OOF Macro F1 均值，本次数值最优模型为 {best_macro_model}；Accuracy、Macro F1、Macro AUC 的数值最高者分别为 {oof_winners["Accuracy"]}、{oof_winners["Macro F1"]}、{oof_winners["Macro AUC"]}。
- XGBoost 对 EBM 的 Repeat 1 McNemar：EBM 单独正确 {int(xgb_mcnemar["reference_only_correct"])} 例，XGBoost 单独正确 {int(xgb_mcnemar["comparison_only_correct"])} 例，未校正 `P={xgb_mcnemar["p_value_exact"]:.4f}`，Holm 校正 `P={xgb_mcnemar["p_holm"]:.4f}`；Macro F1 差 `{xgb_delta["delta_macro_f1_comparison_minus_reference"]:+.4f}`，配对置换 Holm `P={xgb_delta["p_holm"]:.4f}`。其他模型的完整结果以 `09_八模型对比` 为准。
- 结论：数值排名、Holm 校正后的统计显著性和 EBM 主模型角色必须分开陈述；不能把任一数字排名直接写成临床优效性。

## 模型参数、权重与随机性

- EBM 主模型显式参数：`outer_bags=8`、`inner_bags=0`、`interactions=0`、`max_rounds=2000`、`early_stopping_rounds=50`、`min_samples_leaf=5`、`random_state` 按折派生。
- EBM 内层选 `k` 模型：`outer_bags=1`、`max_rounds=300`、`early_stopping_rounds=20`，其余约束同外层。
- XGBoost 显式参数：`n_estimators=500`、`max_depth=4`、`learning_rate=0.1`、`subsample=0.8`、`colsample_bytree=0.8`、`min_child_weight=1`、`objective=multi:softprob`，并固定 `tree_method=hist`、`eval_metric=mlogloss`。
- 所有训练分区均使用逆频率类别权重：`w_i=n_samples/(6*count(y_i))`。
- 随机性由基础种子 42 按重复编号和折编号派生；最终部署模型与 Bootstrap/置换随机数生成器使用 42。
- 完整审计见 `01_主模型_EBM/model_hyperparameters_audit.json` 和同名 Markdown 文件。

## 214 例同源留出分片

| 模型 | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
{holdout_rows}

留出 Accuracy、Macro F1、Macro AUC 的数值最高者分别为 {holdout_winners["Accuracy"]}、{holdout_winners["Macro F1"]}、{holdout_winners["Macro AUC"]}。该分片只用于单次同源内部留出评估，不能表述为独立外部验证、模型选择依据或临床优效性证据。

## 文本基线

| 模型 | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
| TF-IDF+LR | {text.loc["TF-IDF+LR", "accuracy_mean"]:.4f}±{text.loc["TF-IDF+LR", "accuracy_sd"]:.4f} | {text.loc["TF-IDF+LR", "macro_f1_mean"]:.4f}±{text.loc["TF-IDF+LR", "macro_f1_sd"]:.4f} | {text.loc["TF-IDF+LR", "macro_auc_mean"]:.4f}±{text.loc["TF-IDF+LR", "macro_auc_sd"]:.4f} |
| TF-IDF+SVM | {text.loc["TF-IDF+SVM", "accuracy_mean"]:.4f}±{text.loc["TF-IDF+SVM", "accuracy_sd"]:.4f} | {text.loc["TF-IDF+SVM", "macro_f1_mean"]:.4f}±{text.loc["TF-IDF+SVM", "macro_f1_sd"]:.4f} | {text.loc["TF-IDF+SVM", "macro_auc_mean"]:.4f}±{text.loc["TF-IDF+SVM", "macro_auc_sd"]:.4f} |

两条路径使用相同患者折、标签和评价代码；但文本输入信息更宽，不能宣称严格信息等价。

## 标注一致性

- 第一轮 A/B：一致率 {annotation.loc["第一轮 A vs B（全部10类）", "百分比一致率"]:.2%}，κ={annotation.loc["第一轮 A vs B（全部10类）", "Cohen_kappa"]:.4f}。
- 第二轮 A/B：一致率 {annotation.loc["第二轮 A vs B（全部10类）", "百分比一致率"]:.2%}，κ={annotation.loc["第二轮 A vs B（全部10类）", "Cohen_kappa"]:.4f}。
- 第二轮 A 手工 vs 程序：一致率 {annotation.loc["第二轮 A 手工标签 vs 程序", "百分比一致率"]:.2%}，κ={annotation.loc["第二轮 A 手工标签 vs 程序", "Cohen_kappa"]:.4f}。
- 第二轮 B 手工 vs 程序：一致率 {annotation.loc["第二轮 B 手工标签 vs 程序", "百分比一致率"]:.2%}，κ={annotation.loc["第二轮 B 手工标签 vs 程序", "Cohen_kappa"]:.4f}。
- 第二轮 A/B 共识 vs 程序（260 例）：一致率 {annotation.loc["第二轮 A/B共识 vs 程序（260例）", "百分比一致率"]:.2%}，κ={annotation.loc["第二轮 A/B共识 vs 程序（260例）", "Cohen_kappa"]:.4f}。
- 专家最终 vs 程序：一致率 {annotation.loc["专家最终 vs 程序标签", "百分比一致率"]:.2%}，κ={annotation.loc["专家最终 vs 程序标签", "Cohen_kappa"]:.4f}。

## 解释

- EBM 原生局部解释概率重建最大绝对误差见 `01_主模型_EBM/ebm_native_explanation_validation.json`。
- 固定 60 项特征上的 EBM 与 XGBoost TreeSHAP 排名 Spearman `rho={treeshap["spearman_rank_rho"]:.4f}`，双侧 `P={format_p_value(treeshap["spearman_p_value"])}`，`n={treeshap["spearman_n"]}`，`df={treeshap["spearman_df"]}`，`t={treeshap["spearman_t_statistic"]:.4f}`。
- 排名并列涉及 EBM {treeshap["ebm_rank_tie_items"]} 项、TreeSHAP {treeshap["xgb_rank_tie_items"]} 项；Top-5 重合 {treeshap["top5_overlap"]}/5，Top-10 重合 {treeshap["top10_overlap"]}/10。
- 两种贡献尺度不能直接比较，解释是模型依据而非临床因果机制。
"""
    write_text(DIR_00 / "结果摘要.md", summary)

    response = f"""# 审稿意见逐项响应矩阵

| 审稿意见 | 实验组已完成的证据 | 论文组仍需完成的正文动作 | 状态 |
|---|---|---|---|
| P0：修复推荐 EBM、解释 XGBoost、部署随机森林的逻辑割裂 | EBM 已统一为主预测、原生解释和演示后端；XGBoost 仅保留数值对照与 TreeSHAP 互证；artifact 可加载且 60 项 schema 正确 | 2.3、2.6、3.3、3.4 和摘要统一模型角色；删去随机森林部署叙事 | 实验已完成，正文待改 |
| P0：重构贡献与模型比较叙事 | 已保留八模型统一比较，并形成“指南重标与一致性、结构化 vs 文本、EBM 原生解释互证”三组证据；所有模型共享患者外层折、内层划分、标签和评价代码，但独立选 `k` | 摘要、方法、3.2、讨论和 Cover Letter 报告八模型完整结果；先陈述实际预测排名，再单独解释 EBM 作为主模型/后端的研究原型理由 | 实验已完成，正文待改 |
| P0：特征筛选必须在训练折内完成 | 每个模型在 25 个外层训练折内独立卡方排序并从 {CANDIDATE_K} 中选 `k`；外层测试折未参与选择。完整分布：{k_summary} | 2.1.4 说明嵌套流程、候选集合、平局规则、卡方排序和每模型选 `k` 分布；固定 60 项只写部署 artifact | 实验已完成，正文待改 |
| P0：报告各类别性能与支持度 | 已生成六类 F1、Precision、Recall、Support、bootstrap CI 和留出混淆矩阵 | 3.2 重写表格；小样本类别如肝胃郁热 17 例、阴阳两虚 13 例需明确解释不确定性 | 实验已完成，正文待改 |
| P0：McNemar、DeLong、bootstrap 与多重校正 | OOF McNemar、Macro F1 bootstrap/置换、逐类 AUC DeLong 与 Holm 校正均已生成 | 2.4/2.5 和 3.5 写清检验定义、样本单位、校正与结果解释 | 实验已完成，正文待改 |
| P0：明确独立测试集或改称留出集 | 214 例已核实为同源留出分片，不能称外部/多中心验证 | 全稿将“独立外部验证”改为“同源留出分片”，并在局限性再次说明 | 实验已完成，正文待改 |
| P0：文本基线定义与公平性 | TF-IDF+LR/SVM 与 EBM 使用相同 5×5 患者外层折、标签和评价代码 | 2.5 说明输入字段、向量器、只在训练折拟合、与结构化输入并非严格信息等价 | 实验已完成，正文待改 |
| P0：EBM 原生全局与局部解释 | 已输出 globally/locally additive contributions；概率重建处于机器精度（导出记录 `1.11e-15`，当前后端校验 `8.327e-17`，均低于 `1e-6` 阈值） | 3.3/3.4 改写为 EBM 原生解释；TreeSHAP 只作稳健性互证 | 实验已完成，正文待改 |
| P0：加入一例误判或边界病例 | 已提供 438116、478917 两例正确病例和 452158 一例明确误判 | 3.4 选 1–2 例讨论辨证重叠，禁止反推原始标签错误或作因果解释 | 实验已完成，正文待改 |
| P1：标签锁定的专家复核口径 | 300 例最终标签、两轮 κ、程序一致率和完整混淆矩阵已锁定；专家复核是集中参考复核 | 2.1.3 如实写标注人员、两轮流程、40 例分歧复核和 21 例待复核；不得称第三人独立盲态仲裁 | 实验已完成，正文待改 |
| P1：演示系统与研究原型边界 | 后端与主 EBM artifact 一致，推理和局部解释走同一模型 | 2.6/3.8 写为研究原型，删除临床部署、临床获益或基层一致性提升表述 | 实验已完成，正文待改 |
| P1：局限性节 | 已提供至少 6 条硬边界 | 新增 4.6，逐条写单数据来源、标签主观残余、无外部验证、无结局终点、解释非因果、原型未部署 | 材料已有，正文待写 |
| P1：图表和正文一致 | 已建立统一主表、逐类表、统计表、混淆矩阵、k 选择和解释图 | 按 `图表与正文位置映射.md` 重编号；删去旧 15/30 特征和旧 ZY-BERT 主基线混表 | 待论文组执行 |
| P1：代码与数据声明 | 已生成环境版本、SHA256、脚本副本和逐折输出 | 建立代码仓库、填写数据可用性与伦理声明；投稿前检查链接可访问 | 实验材料已有，论文组待办 |
"""
    write_text(DIR_00 / "审稿意见逐项响应矩阵.md", response)

    forbidden = f"""# 禁用表述与结论边界

以下口径用于防止论文在重写时再次出现逻辑或统计硬伤。

| 禁止写法 | 应采用的写法 | 原因 |
|---|---|---|
| 预先宣称某模型性能最优 | 本次 OOF Macro F1 数值最优为 {best_macro_model}；Accuracy、Macro F1、Macro AUC 的 OOF 数值最高者分别为 {oof_winners["Accuracy"]}、{oof_winners["Macro F1"]}、{oof_winners["Macro AUC"]}。必须按实际结果报告 | 数值排名由本次嵌套结果决定，不能预设 |
| 八模型比较证明 EBM 最优或证明模型机制 | 八模型只说明固定数据、固定评价协议下的预测性能差异；模型角色和研究原型适配性需要独立论证 | 预测比较不自动给出临床优效性或因果机制 |
| 两模型差异不显著/均显著 | 应逐项报告 McNemar、Macro F1 配对置换和 DeLong 的未校正 P 与 Holm 校正 P；不得把“数值更高”写成“所有指标均显著” | 不同检验回答不同问题 |
| 15 项/30 项特征为全局最优 | 八个模型在每个外层训练折内独立从 {CANDIDATE_K} 中选 `k`；固定 60 项只适用于 EBM 部署 artifact | 旧固定候选上限和旧全局最优口径均废止 |
| 214 例独立外部验证/多中心验证 | 214 例同源留出分片 | 没有不同机构、不同时段或独立数据来源证据 |
| 模型已临床部署/提升基层辨证一致性 | 研究原型后端；潜在应用价值尚需前瞻研究和医师判读实验 | 没有临床部署、临床结局或医师使用研究 |
| SHAP/EBM 解释揭示因果机制 | 解释反映模型对输入特征的加性贡献或预测依据 | 观察性模型解释不等于因果效应 |
| 旧 ZY-BERT 或旧单套 5 折文本结果为主公平基线 | 旧结果退出主表；主比较使用统一 5×5 患者折下的 TF-IDF+LR/SVM | 避免评价口径混用和信息量不一致 |
| 300 例全部参与模型训练 | 300 例中已核验 240 例与开发集重合、0 例与留出分片重合 | 标注研究样本与模型评估样本不能混算 |
| 7 类映射 κ=1.0 证明标注完全一致 | 主结果采用 10 类；7 类映射只作输出空间敏感性分析 | 7 类映射掩盖标签方案差异 |

## 推荐的核心表述

“在 1886 例开发集的 5×5 嵌套外层评估中，八个模型使用同一患者折、同一四折内层划分、同一标签和评价代码，并在每个外层训练折内独立选 `k`。本次 OOF Macro F1 数值最优模型为 {best_macro_model}。EBM 作为主模型的选择依据是原生可加解释、解释与部署后端一致性及研究原型需求；部署 artifact 固定使用 60 项特征。”

“214 例结果仅作为同源留出分片的内部验证，仍需独立多中心前瞻研究检验泛化性。”
"""
    write_text(DIR_00 / "禁用表述与结论边界.md", forbidden)

    limitations = f"""# 论文局限性清单

建议在 4.6 节至少完整覆盖以下边界。

1. **数据来源有限**：本研究基于单一数据来源的回顾性资料，不能排除机构、时间、采集流程和病例构成带来的选择偏倚。
2. **缺乏独立外部验证**：214 例为同源留出分片，不是不同医院、不同时段或真正外部多中心队列；泛化性仍未验证。
3. **标签仍有主观残余风险**：虽完成两轮盲态标注和集中专家复核，专家结论不是独立第三人盲态仲裁；最终仍有 21 例待复核。
4. **类别不平衡与少数类不确定性**：开发集阴阳两虚 109 例、肝胃郁热 156 例；留出分片分别 13 和 17 例，逐类区间较宽。
5. **文本对照并非严格信息等价**：文本输入信息更宽，结构化输入为 71 个二值四诊候选特征，八模型逐折独立选 `k`；部署 EBM artifact 固定使用 60 项。结果只能解释为既定输入定义下的对照。
6. **没有临床结局或医师判读终点**：未评价诊断准确性、治疗决策、患者结局、临床工作流影响或基层辨证一致性提升。
7. **解释不是因果推断**：EBM 原生贡献和 TreeSHAP 只描述模型预测依据，不能证明中医证型与特征的因果关系。
8. **演示系统仅为研究原型**：后端已验证主模型、解释和 schema 一致，但未做临床部署、并发压力、安全审计或前瞻性使用评估。
9. **需要外部校准与前瞻验证**：当前概率校准与阈值在真实临床场景中的稳定性未验证，不能直接用于临床决策。
"""
    write_text(DIR_00 / "局限性清单.md", limitations)

    mapping = f"""# 图表与正文位置映射

| 论文位置 | 建议图表 | 文件 | 必须核对的口径 |
|---|---|---|---|
| 3.1 数据与标签 | 标注一致性条形图 | `07_论文用图表/figure_08_annotation_agreement.png` | 10 类主结果；7 类映射只作敏感性 |
| 3.2 模型比较 | 八模型 OOF 指标图 | `07_论文用图表/figure_12_eight_model_nested_performance.png` | 5×5 OOF；按 Macro F1 数值最优为 {best_macro_model} |
| 3.2 模型比较 | 八模型 OOF 混淆矩阵 | `07_论文用图表/figure_13_eight_model_oof_confusion_matrices.png` | 固定六类顺序，完整展示 |
| 3.2 模型比较 | 八模型逐类 F1 | `07_论文用图表/figure_15_eight_model_per_class_f1.png` | 每类 Support 与模型间差异 |
| 3.2 模型比较 | 八模型 ROC | `07_论文用图表/figure_16_eight_model_roc.png` | 宏平均 ROC；与 AUC 表对应 |
| 3.2 模型比较 | 八模型同源留出指标图 | `07_论文用图表/figure_17_eight_model_holdout_performance.png` | 214 例单次留出；Accuracy={holdout_winners["Accuracy"]}、Macro F1={holdout_winners["Macro F1"]}、Macro AUC={holdout_winners["Macro AUC"]} |
| 3.2 模型比较 | 八模型留出混淆矩阵 | `07_论文用图表/figure_14_eight_model_holdout_confusion_matrices.png` | 同源留出，不称外部验证 |
| 3.2 主模型性能 | 留出混淆矩阵 | `07_论文用图表/figure_02_holdout_confusion_ebm.png` | 214 例同源留出分片 |
| 3.2 主模型性能 | 逐类 F1 与 95% CI | `07_论文用图表/figure_03_holdout_per_class_f1_ebm.png` | 六类 Support 与 CI |
| 3.3 解释 | EBM/TreeSHAP 排名互证 | `07_论文用图表/figure_07_ebm_vs_treeshap_rank.png` | 尺度不可直接比较；rho=0.8978，双侧 P=2.583×10^-22，n=60 |
| 3.4 病例 | 正确病例局部解释 | `figure_09`、`figure_10` | 只展示模型依据，不作因果解释 |
| 3.4 病例 | 明确误判病例 | `figure_11_case_452158_misclassified_ebm_native.png` | 预测热盛伤津、真实气阴两虚，概率差 0.4823 |
| 3.5 文本对照 | 结构化 vs 文本 | `figure_04_text_vs_structured.png` | 同一患者折与标签，但非严格信息等价 |
| 3.6 特征数 | 八模型 k 选择分布 | `09_八模型对比/figures/figure_18_eight_model_k_distribution.png` | 按模型报告 25 个外层折的分布；不得写成全局固定 60 |
| 3.6 部署 artifact | 部署 EBM 固定 schema | `01_主模型_EBM/selected_features.csv` | 固定 60 项仅指部署 artifact |
| 补充材料 | 八模型主表、逐类表、区间和统计表 | `table_01`、`table_10` 至 `table_17` | 与正文及 `09_八模型对比/八模型对比结果.xlsx` 逐项一致；`table_04` 至 `table_06` 仅作 EBM/XGBoost 专题细化 |

## 图表编号注意事项

- 正文只使用 `07_论文用图表` 的统一重命名版本，避免与旧稿图号冲突。
- 图题必须写明数据集是“5×5 嵌套 OOF”还是“214 例同源留出分片”。
- 逐类图必须同时给出 Support；不能只展示高 F1 类别。
- 混淆矩阵必须保留完整六类固定顺序，不能删除零计数格。
- TreeSHAP 图只能放在互证小节，不得成为演示系统或主解释图。
- 八模型图用于完整比较；EBM 主模型定位必须另写原生解释和部署一致性依据。
"""
    write_text(DIR_00 / "图表与正文位置映射.md", mapping)

    checklist = f"""# 投稿前检查清单

## 数字与口径

- [ ] 摘要、正文、表格和补充材料全部使用八模型逐折独立选 `k` 的 v2 新结果；固定 `k=60` 只用于部署 EBM artifact。
- [ ] 所有主性能数字来自 5×5 嵌套外层 OOF 或明确标注的 214 例同源留出分片。
- [ ] 删除旧 15 特征、旧 30 特征主结果和旧单套 5 折主表。
- [ ] 保留八模型统一比较，并确认八个模型使用同一患者折、同一四折内层划分、标签和评价代码，且各自独立选 `k`。
- [ ] 按实际结果写 OOF Macro F1 最优为 {best_macro_model}；留出 Accuracy={holdout_winners["Accuracy"]}、Macro F1={holdout_winners["Macro F1"]}、Macro AUC={holdout_winners["Macro AUC"]}；EBM 的主模型选择基于原生解释、部署一致性和研究原型需求。
- [ ] 214 例始终写作同源留出分片。
- [ ] 300 例标注研究只报告 240 例与开发集重合，不写成全部进入训练。

## 方法与统计

- [ ] 2.1.4 说明所有筛选只在外层训练折内完成。
- [ ] 2.4/2.5 写清 McNemar、DeLong、bootstrap、置换和 Holm 校正。
- [ ] 八模型统计表区分未校正 P 与 Holm 校正 P；不得只取有利的检验结果。
- [ ] 2.1.3 写清两轮标注、40 例分歧复核、21 例待复核和专家复核性质。
- [ ] 2.2.2 按 `01_主模型_EBM/model_hyperparameters_audit.md` 记录 EBM/XGBoost 超参数、有效默认参数、逆频率类别权重和逐层种子派生。
- [ ] 不把随机性写成全流程复用同一个固定种子；基础种子为 42，但外层、内层和 deployment 按编号派生。
- [ ] EBM 与 TreeSHAP 排名同时报告 `rho=0.8978`、双侧 `P=2.583×10^-22`、`n=60` 和 `df=58`。
- [ ] 逐类表含 Support、F1 和 95% CI，附完整混淆矩阵。

## 解释与限制

- [ ] 全文解释对象统一为 EBM 原生解释。
- [ ] TreeSHAP 仅作跨模型互证，且写明贡献尺度不可直接比较。
- [ ] 删除因果解释、临床部署和基层一致性提升等功效表述。
- [ ] 4.6 至少覆盖数据来源、标签主观性、外部验证、临床结局、解释非因果、原型未部署。

## 投稿材料

- [ ] 伦理声明或数据授权说明完整。
- [ ] 数据可用性声明与代码仓库链接可访问。
- [ ] 全部图题、表题、补充材料编号一致。
- [ ] 引文与近 5 年同类研究对比表完成。
- [ ] Cover Letter 明确三项增量和本次较前稿的实质改动。
- [ ] 目标期刊近两年主题匹配性已核查。
"""
    write_text(DIR_00 / "投稿前检查清单.md", checklist)

    handoff_rows = [
        ("已交付", "5×5 嵌套 EBM/XGBoost 主结果与统计检验", "01_主模型_EBM"),
        ("已交付", "八模型统一 5×5 嵌套比较、统计与图表", "09_八模型对比"),
        ("已交付", "文本基线公平对照", "02_文本基线公平比较"),
        ("已交付", "外层折内 k 选择与敏感性", "03_特征数敏感性"),
        ("已交付", "EBM 原生解释与 TreeSHAP 互证", "04_EBM原生解释"),
        ("已交付", "300 例最终锁定标签与一致性结果", "05_标注一致性"),
        ("已交付", "复现环境、脚本与 SHA256", "06_复现实验"),
        ("已交付", "统一论文表格与图", "07_论文用图表"),
        ("待论文组", "摘要、引言、方法、结果、讨论和局限性重写", "论文正文"),
        ("待论文组", "图表重编号、引用、伦理/数据/代码声明", "投稿材料"),
        ("待论文组", "Cover Letter 与目标期刊匹配性核查", "投稿信"),
    ]
    write_csv(
        DIR_00 / "交付状态清单.csv",
        pd.DataFrame(handoff_rows, columns=["状态", "交付项", "位置或责任方"]),
    )


def write_05_documents(overlaps: Dict[str, int]) -> None:
    annotation_scope = f"""# 标注一致性论文口径

## 可用于论文的主结果

- 第一轮 A/B（10 类）：300 例，一致率 60.00%，Cohen's κ=0.4795。
- 第二轮 A/B（10 类）：300 例，一致率 86.67%，Cohen's κ=0.8485。
- 第二轮 A 手工标签 vs 程序：300 例，一致率 99.00%，κ=0.9886。
- 第二轮 B 手工标签 vs 程序：300 例，一致率 85.67%，κ=0.8371。
- 第二轮 A/B 共识 vs 程序：260 例，一致率 98.85%，κ=0.9865。
- 专家最终 vs 程序：300 例，一致率 94.33%，κ=0.9351。

## 解释边界

- 专家最终标签是集中复核参考，不是独立第三人盲态仲裁。
- 程序标签来自同一套四诊特征和规则，不是临床金标准。
- 7 类映射敏感性中第二轮 κ=1.0，但该结果掩盖标签空间差异，不能替代 10 类主结果。
- 300 例中 {overlaps["annotation_development_overlap"]} 例与开发集重合、{overlaps["annotation_holdout_overlap"]} 例与 214 例留出分片重合。
- 不能写“300 例全部进入模型训练”。
- 最终仍有 21 例待复核，必须作为标签质量和局限性内容报告。

## 文件优先级

1. `最终标签锁定与一致性分析.xlsx`：完整审计工作簿。
2. `最终汇总指标.csv`：所有 κ 与百分比一致率的主表。
3. `最终逐类指标.csv`：逐类支持数、Precision、Recall、F1。
4. `最终标签明细.csv`：300 例最终锁定标签和来源。
5. `最终混淆矩阵_*.csv`：固定标签顺序的完整混淆矩阵。
6. `最终校验结果.csv`：样本量、主键、标签值域和矩阵合计校验。
"""
    write_text(DIR_05 / "标注一致性论文口径.md", annotation_scope)


def collect_environment() -> Dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "xgboost": xgboost.__version__,
        "matplotlib": matplotlib.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import interpret

        versions["interpret"] = getattr(interpret, "__version__", "0.4.1")
    except Exception:
        versions["interpret"] = "unknown"
    try:
        import fastapi

        versions["fastapi"] = fastapi.__version__
    except Exception:
        versions["fastapi"] = "unknown"
    try:
        import pydantic

        versions["pydantic"] = pydantic.__version__
    except Exception:
        versions["pydantic"] = "unknown"
    return versions


def collect_artifact_environment() -> Dict[str, str]:
    candidates = [
        LEGACY_ARTIFACT_ENV,
        ROOT / "configs" / "environment_versions_artifact_build.json",
        DIR_06 / "environment_versions_artifact_build.json",
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "Could not locate the artifact build environment provenance: "
        + ", ".join(str(path) for path in candidates)
    )


def build_hyperparameter_audit() -> Dict[str, object]:
    ebm_artifact = joblib.load(DIR_01 / "ebm_revision_artifact.joblib")
    xgb_artifact = joblib.load(
        DIR_01 / "xgboost_revision_validation_only.joblib"
    )
    ebm = ebm_artifact["primary_model"]
    xgb = xgb_artifact["validation_only_model"]

    ebm_main_explicit = {
        "random_state": BASE_SEED,
        "outer_bags": 8,
        "inner_bags": 0,
        "interactions": 0,
        "max_rounds": 2000,
        "early_stopping_rounds": 50,
        "min_samples_leaf": 5,
    }
    ebm_inner_explicit = {
        "random_state": "inner_split_seed + inner_fold",
        "outer_bags": 1,
        "inner_bags": 0,
        "interactions": 0,
        "max_rounds": 300,
        "early_stopping_rounds": 20,
        "min_samples_leaf": 5,
    }
    xgb_explicit = {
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
        "random_state": "outer_model_seed or 42 for deployment",
    }
    artifact_param_names = [
        "outer_bags",
        "inner_bags",
        "interactions",
        "max_rounds",
        "early_stopping_rounds",
        "min_samples_leaf",
        "learning_rate",
        "max_leaves",
        "max_bins",
        "validation_size",
        "n_jobs",
        "random_state",
    ]
    ebm_effective = {
        name: getattr(ebm, name)
        for name in artifact_param_names
        if hasattr(ebm, name)
    }
    xgb_artifact_names = [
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
        "random_state",
    ]
    xgb_effective = {
        name: getattr(xgb, name)
        for name in xgb_artifact_names
        if hasattr(xgb, name)
    }

    explicit_checks = {
        **{name: ebm_effective.get(name) == value for name, value in ebm_main_explicit.items()},
        **{name: xgb_effective.get(name) == value for name, value in xgb_explicit.items()
           if name not in {"random_state"}},
    }
    mismatched = [name for name, matched in explicit_checks.items() if not matched]
    if mismatched:
        raise RuntimeError(
            "Artifact parameters do not match the audited configuration: "
            + ", ".join(mismatched)
        )

    artifact_environment = collect_artifact_environment()
    audit_environment = collect_environment()
    audit: Dict[str, object] = {
        "audit_status": "verified",
        "audit_scope": (
            "Explicit source arguments and artifact-effective parameters for the "
            "revised EBM/XGBoost experiment."
        ),
        "source_of_truth": {
            "training": "experiment/scripts/28_ebm_nested_main.py",
            "deployment_rebuild": "experiment/scripts/33_rebuild_final_revision.py",
            "tree_shap_crosscheck": "experiment/scripts/35_treeshap_crosscheck.py",
            "ebm_artifact": "01_主模型_EBM/ebm_revision_artifact.joblib",
            "xgboost_artifact": (
                "01_主模型_EBM/xgboost_revision_validation_only.joblib"
            ),
        },
        "user_summary_verification": {
            "status": "explicit_parameters_correct_wording_needs_correction",
            "explicit_parameter_values": "all listed EBM and XGBoost values match",
            "randomness_wording": (
                "Randomness is deterministic but not one fixed value reused everywhere: "
                "base seed 42 is combined with repeat and fold identifiers."
            ),
        },
        "model_roles": {
            "primary_predictor": "EBM",
            "native_explanation_model": "EBM",
            "deployment_backend": "EBM",
            "numerical_comparator": "XGBoost",
            "cross_model_explanation_check": "XGBoost TreeSHAP only",
        },
        "ebm_explicit_parameters": {
            "outer_model": ebm_main_explicit,
            "inner_k_selection_model": ebm_inner_explicit,
        },
        "ebm_effective_artifact_parameters": ebm_effective,
        "ebm_effective_parameter_note": (
            "learning_rate, max_leaves, max_bins, validation_size and n_jobs use "
            "interpret==0.4.1 defaults; they are artifact-effective parameters, "
            "not arguments explicitly passed by this experiment script."
        ),
        "xgboost_parameters": {
            "explicit_and_effective": xgb_effective,
            "preserved_user_summary": xgb_explicit,
            "tree_count_note": (
                "For six-class multi:softprob, n_estimators=500 denotes 500 boosting "
                "rounds; one tree per class per round gives 3000 fitted trees."
            ),
        },
        "class_weights": {
            "formula": "w_i = n_samples / (n_classes * count(y_i))",
            "n_classes": 6,
            "scope": [
                "inner EBM candidate-k selection",
                "outer/fold EBM fitting",
                "outer/fold XGBoost fitting",
                "final deployment EBM and validation-only XGBoost fitting",
            ],
            "implementation": "balanced_weights in 28_ebm_nested_main.py",
        },
        "cross_validation": {
            "repeats": 5,
            "outer_folds": 5,
            "inner_folds": 4,
            "development_records": 1886,
            "same_source_holdout_records": 214,
            "input_candidate_features": 71,
            "candidate_feature_counts": CANDIDATE_K,
            "deployment_feature_count": 60,
            "selection_method": "chi-square ranking inside the relevant training partition only",
            "tie_break": "prefer the smaller k",
            "selected_k_across_outer_folds": (
                "Each model independently selects k in every outer training "
                "fold; see 09_八模型对比/model_fold_k_selection.csv. The "
                "fixed k=60 value applies only to the deployment EBM artifact."
            ),
        },
        "seed_derivation": {
            "base_seed": BASE_SEED,
            "repeat_indexing": "repeat = 1..5",
            "fold_indexing": "outer_fold = 1..5; inner_fold = 1..4",
            "outer_split_seed": "42 + repeat * 101",
            "inner_split_seed": "outer_split_seed + outer_fold * 17",
            "inner_model_seed": "inner_split_seed + inner_fold",
            "outer_model_seed": "outer_split_seed + outer_fold",
            "deployment_model_seed": 42,
            "bootstrap_and_permutation_rng": "numpy.random.default_rng(42)",
        },
        "artifact_build_environment": artifact_environment,
        "audit_environment": audit_environment,
        "environment_provenance_note": (
            "Artifact build environment and audit-run environment are reported "
            "separately. The older build environment is authoritative for model "
            "generation; the audit environment only verifies files and statistics."
        ),
        "interpretation_boundary": (
            "The EBM/TreeSHAP rank agreement is explanation robustness evidence, "
            "not clinical validity or causal evidence."
        ),
    }
    write_text(
        DIR_01 / "model_hyperparameters_audit.json",
        json.dumps(audit, ensure_ascii=False, indent=2),
    )

    model_card_path = DIR_01 / "model_card.json"
    model_card = json.loads(model_card_path.read_text(encoding="utf-8"))
    model_card["hyperparameter_audit_file"] = "model_hyperparameters_audit.json"
    model_card["hyperparameter_audit"] = audit
    write_text(
        model_card_path,
        json.dumps(model_card, ensure_ascii=False, indent=2),
    )

    ebm_rows = "\n".join(
        f"| EBM 外层 | `{name}` | `{value}` |" for name, value in ebm_main_explicit.items()
    )
    xgb_rows = "\n".join(
        f"| XGBoost | `{name}` | `{value}` |" for name, value in xgb_explicit.items()
    )
    audit_md = f"""# 模型超参数、权重与随机性审计

## 核对结论

用户给出的 EBM 和 XGBoost 显式参数值均与源码及 artifact 一致。需要修正的是随机性表述：实验采用基础种子 42，并按重复编号和外层/内层折编号派生不同种子；不能写成全流程始终使用同一个固定值。

可机器读取的完整记录见 `model_hyperparameters_audit.json`，同一内容也嵌入 `model_card.json`。

## EBM

| 用途 | 参数 | 值 |
|---|---|---:|
{ebm_rows}

内层选 `k` 使用 `outer_bags=1`、`max_rounds=300`、`early_stopping_rounds=20`，其余约束同外层，并显式设置 `inner_bags=0`、`interactions=0`、`min_samples_leaf=5`。

artifact 另有有效默认参数：`learning_rate={ebm_effective.get("learning_rate")}`、`max_leaves={ebm_effective.get("max_leaves")}`、`max_bins={ebm_effective.get("max_bins")}`、`validation_size={ebm_effective.get("validation_size")}`、`n_jobs={ebm_effective.get("n_jobs")}`。这些应表述为 `interpret==0.4.1` 下的 artifact 有效参数，不应写成本实验代码显式传入。

## XGBoost

| 项目 | 参数 | 值 |
|---|---|---:|
{xgb_rows}

六分类 `multi:softprob` 下，500 个 boosting rounds 每轮每类训练一棵树，共对应 3000 棵树；不能写成模型总共只有 500 棵树。

## 类别权重

每个训练分区都使用逆频率权重：

`w_i = n_samples / (n_classes * count(y_i))`

该权重用于内层选 `k`、外层折 EBM、外层折 XGBoost 以及最终部署 EBM 和验证专用 XGBoost。

## 随机种子

- 基础种子：42。
- 第 `repeat` 次外层划分种子：`42 + repeat * 101`。
- 第 `outer_fold` 折内层划分种子：`outer_split_seed + outer_fold * 17`。
- 内层模型种子：`inner_split_seed + inner_fold`。
- 外层模型种子：`outer_split_seed + outer_fold`。
- 最终部署/留出模型种子：42。
- Bootstrap 与置换检验随机数生成器：`numpy.random.default_rng(42)`。

## 环境溯源

- artifact 构建环境：Python {artifact_environment.get("python")}、NumPy {artifact_environment.get("numpy")}、pandas {artifact_environment.get("pandas")}、scikit-learn {artifact_environment.get("scikit_learn")}、SciPy {artifact_environment.get("scipy")}、XGBoost {artifact_environment.get("xgboost")}、interpret {artifact_environment.get("interpret")}。
- 本次审计环境：Python {audit_environment.get("python")}、NumPy {audit_environment.get("numpy")}、pandas {audit_environment.get("pandas")}、scikit-learn {audit_environment.get("scikit_learn")}、SciPy {audit_environment.get("scipy")}、XGBoost {audit_environment.get("xgboost")}、interpret {audit_environment.get("interpret")}。
- 模型生成以 artifact 构建环境为准；审计环境只用于文件、统计量和后端核验。
"""
    write_text(DIR_01 / "model_hyperparameters_audit.md", audit_md)
    return audit


def write_reproduction_documents() -> None:
    versions = collect_artifact_environment()
    audit_versions = collect_environment()
    eight_versions = json.loads(
        (EIGHT_MODEL_DIR / "environment_versions.json").read_text(encoding="utf-8")
    )
    openpyxl_version = importlib.metadata.version("openpyxl")
    pillow_version = importlib.metadata.version("Pillow")
    write_text(
        DIR_06 / "environment_versions_artifact_build.json",
        json.dumps(versions, ensure_ascii=False, indent=2),
    )
    write_text(
        DIR_06 / "environment_versions_audit.json",
        json.dumps(audit_versions, ensure_ascii=False, indent=2),
    )
    write_text(
        DIR_06 / "environment_versions_eight_model.json",
        json.dumps(eight_versions, ensure_ascii=False, indent=2),
    )
    write_text(
        DIR_06 / "environment_versions.json",
        json.dumps(
            {
                "artifact_build": versions,
                "audit_run": audit_versions,
                "eight_model_run": eight_versions,
                "provenance_note": (
                    "Artifact-build, audit-run, and eight-model comparison "
                    "environments are reported separately."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    requirement_lines = [
        "# Captured from the artifact-build environment.",
        f"numpy=={versions['numpy']}",
        f"pandas=={versions['pandas']}",
        f"scikit-learn=={versions['scikit_learn']}",
        f"scipy=={versions['scipy']}",
        f"xgboost=={versions['xgboost']}",
        f"matplotlib=={versions['matplotlib']}",
        f"joblib=={versions['joblib']}",
        f"interpret=={versions['interpret']}",
        f"fastapi=={versions['fastapi']}",
        f"pydantic=={versions['pydantic']}",
    ]
    write_text(DIR_06 / "requirements_revision.txt", "\n".join(requirement_lines))
    eight_requirement_lines = [
        "# Captured from the eight-model comparison environment.",
        f"numpy=={eight_versions['numpy']}",
        f"pandas=={eight_versions['pandas']}",
        f"scikit-learn=={eight_versions['scikit_learn']}",
        f"scipy=={eight_versions['scipy']}",
        f"xgboost=={eight_versions['xgboost']}",
        f"interpret=={eight_versions['interpret']}",
        f"lightgbm=={eight_versions['lightgbm']}",
        f"catboost=={eight_versions['catboost']}",
        f"matplotlib=={eight_versions['matplotlib']}",
        f"joblib=={eight_versions['joblib']}",
        f"pillow=={pillow_version}",
        f"openpyxl=={openpyxl_version}",
        f"fastapi=={versions['fastapi']}",
        f"pydantic=={versions['pydantic']}",
    ]
    write_text(
        DIR_06 / "requirements_eight_model.txt",
        "\n".join(eight_requirement_lines),
    )

    files = [
        "data_common.py",
        "28_ebm_nested_main.py",
        "29_ebm_native_export.py",
        "30_validate_ebm_outputs.py",
        "31_k_sensitivity.py",
        "32_aligned_text_baseline.py",
        "33_rebuild_final_revision.py",
        "34_local_case_explanations.py",
        "35_treeshap_crosscheck.py",
        "36_build_revision_delivery.py",
        "37_validate_revision_delivery.py",
        "41_eight_model_nested_model_specific_k.py",
        "42_validate_eight_model_delivery.py",
        "43_ebm_native_waterfall_figures.py",
        "44_ebm_global_shap_style_figures.py",
    ]
    for name in files:
        source = ROOT / "experiment" / "scripts" / name
        if source.exists():
            copy_file(source, DIR_06 / "scripts" / name)
    copy_file(
        ROOT / "experiment" / "deploy" / "ebm_backend.py",
        DIR_06 / "deploy" / "ebm_backend.py",
    )

    reproduction = f"""# 复现实验说明

## 环境溯源

模型生成以 artifact 构建环境为准；本次审计环境单独记录，不能混写。

### artifact 构建环境

- Python {versions["python"]}
- NumPy {versions["numpy"]}
- pandas {versions["pandas"]}
- scikit-learn {versions["scikit_learn"]}
- SciPy {versions["scipy"]}
- interpret {versions["interpret"]}
- XGBoost {versions["xgboost"]}
- matplotlib {versions["matplotlib"]}
- joblib {versions["joblib"]}
- FastAPI {versions["fastapi"]}

### 本次审计环境

- Python {audit_versions["python"]}
- NumPy {audit_versions["numpy"]}
- pandas {audit_versions["pandas"]}
- scikit-learn {audit_versions["scikit_learn"]}
- SciPy {audit_versions["scipy"]}
- interpret {audit_versions["interpret"]}
- XGBoost {audit_versions["xgboost"]}
- matplotlib {audit_versions["matplotlib"]}
- joblib {audit_versions["joblib"]}

### 八模型比较环境

- Python {eight_versions["python"]}
- NumPy {eight_versions["numpy"]}
- pandas {eight_versions["pandas"]}
- scikit-learn {eight_versions["scikit_learn"]}
- SciPy {eight_versions["scipy"]}
- LightGBM {eight_versions["lightgbm"]}
- CatBoost {eight_versions["catboost"]}
- matplotlib {eight_versions["matplotlib"]}
- joblib {eight_versions["joblib"]}
- openpyxl {openpyxl_version}（仅用于交付工作簿打包，不参与模型训练）

完整版本见 `environment_versions.json`、`environment_versions_artifact_build.json`、`environment_versions_audit.json`、`environment_versions_eight_model.json`、`requirements_revision.txt` 和 `requirements_eight_model.txt`。

## 版本闸门

最终论文基准环境是 Python {versions["python"]}、interpret {versions["interpret"]} 的原始 artifact 构建环境。最终八模型比较必须在同一锁定环境中运行；在 `ebm_gate_check.json` 的 `status` 为 `passed`、`paper_results_usable` 为 `true`、25 个外层折全部选择 `k=60` 且三个核心文件逐位一致之前，不得继续运行 XGBoost 或六个对照模型。

## 运行顺序

最终八模型比较以 `41–44` 为准。先确认 `outputs/revision/01_主模型_EBM` 中已有 EBM 锁定工件，再在项目根目录执行：

```powershell
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage environment
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage ebm-gate
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage fit --threads 1
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage holdout --threads 1
python experiment/scripts/41_eight_model_nested_model_specific_k.py --stage analyze --threads 1
python experiment/scripts/42_validate_eight_model_delivery.py
python experiment/scripts/43_ebm_native_waterfall_figures.py
python experiment/scripts/44_ebm_global_shap_style_figures.py
python experiment/scripts/36_build_revision_delivery.py
python experiment/scripts/37_validate_revision_delivery.py
```

`28–39` 是既有主模型构建、解释和图表的历史复现链；最终八模型公平比较、EBM 回归闸门和最终图表以 `41–44` 为准。若主结果和检查点已经存在，可对支持断点续跑的训练脚本使用其 `--resume` 参数；不得在未核对 checkpoint 的 `k`、随机种子和外层折编号时复用旧文件。

## 关键随机性控制

- 基础种子：42；各层种子按确定的编号派生，并非全流程复用同一个值。
- 第 `repeat` 次外层划分种子：`42 + repeat * 101`。
- 第 `outer_fold` 折内层划分种子：`outer_split_seed + outer_fold * 17`。
- 内层模型种子：`inner_split_seed + inner_fold`。
- 外层 EBM/XGBoost 模型种子：`outer_split_seed + outer_fold`。
- 最终部署/留出模型种子：42；Bootstrap 与置换检验使用 `numpy.random.default_rng(42)`。
- 类别权重为逆频率权重，公式为 `n_samples / (n_classes * count(y_i))`。
- 文本向量器与分类器只在每个外层训练折拟合。
- 患者级 `user_id` 是 OOF 覆盖和跨模型对齐主键。
- 候选 `k` 为 {CANDIDATE_K}；特征数只在每个外层训练折内部选择，外层测试折不参与，平局偏好较小 `k`。

## 统计定义

- 主性能：5×5 患者级嵌套外层 OOF 的均值和重复间标准差。
- 配对分类比较：McNemar 精确检验。
- Macro F1 区间：患者级 bootstrap；差异另有配对置换检验。
- 八模型比较的 Accuracy McNemar、Macro F1 配对置换和逐证型 AUC DeLong 均报告未校正 P 与 Holm 校正 P。
- EBM 与 XGBoost TreeSHAP 排名：固定 60 项特征上的双侧 Spearman 检验。
- 留出分片：214 例同源数据，不属于独立外部验证。

## 复现文件

- `scripts/`：修订主流程、敏感性、文本基线、解释、交付和校验脚本副本。
- `scripts/41_eight_model_nested_model_specific_k.py`：八模型共享外层划分、各模型独立内层选 `k` 的公平嵌套比较、EBM 回归闸门与图表生成脚本。
- `scripts/42_validate_eight_model_delivery.py`：八模型交付文件和统计口径验证。
- `scripts/43_ebm_native_waterfall_figures.py`、`scripts/44_ebm_global_shap_style_figures.py`：EBM 原生局部瀑布图与全局 SHAP 风格图生成脚本。
- `deploy/ebm_backend.py`：EBM 主模型推理与原生解释后端。
- `checksums_sha256.csv`：交付包内主要文件的 SHA256，可用于核对传输完整性。
"""
    write_text(DIR_06 / "复现实验说明.md", reproduction)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksums() -> None:
    rows: List[Dict[str, str]] = []
    excluded_roots = {DIR_08.resolve()}
    checksum_path = (DIR_06 / "checksums_sha256.csv").resolve()
    for path in sorted(OUT.rglob("*")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if resolved == checksum_path:
            continue
        if any(root == resolved or root in resolved.parents for root in excluded_roots):
            continue
        if "__pycache__" in path.parts:
            continue
        rows.append(
            {
                "relative_path": str(path.relative_to(OUT)).replace("\\", "/"),
                "bytes": str(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    write_csv(DIR_06 / "checksums_sha256.csv", pd.DataFrame(rows))


def main() -> None:
    ensure_directories()
    setup_fonts()
    results = load_results()
    overlaps = validate_core_data(results)
    build_hyperparameter_audit()
    build_master_tables(results)
    copy_eight_model_outputs()
    build_eight_model_workbook(results)
    write_eight_model_documents(results)
    write_main_report(results)
    make_main_performance_figure(results)
    make_annotation_figure(results)
    copy_annotation_outputs()
    copy_paper_figures()
    write_annotation_scope(overlaps)
    write_00_documents(results, overlaps)
    write_05_documents(overlaps)
    write_reproduction_documents()
    write_checksums()
    print("REVISION DELIVERY PACKAGE BUILT")
    print("output:", OUT)
    print("annotation coverage:", json.dumps(overlaps, ensure_ascii=False))
    print("paper figures:", len(list(DIR_07.glob("*.png"))))
    print("checksum rows:", len(pd.read_csv(DIR_06 / "checksums_sha256.csv")))


if __name__ == "__main__":
    main()
