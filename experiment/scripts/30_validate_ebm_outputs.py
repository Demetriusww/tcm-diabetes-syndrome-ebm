# -*- coding: utf-8 -*-
"""Validate the formal EBM outputs and persist an auditable report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from config_common import (
    EXPECTED_OUTER_TRAINING_FOLDS,
    PRIMARY_FEATURE_COUNT,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiment" / "outputs_ebm_main"
CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]
MODEL_ORDER = ["EBM", "XGBoost"]
EXPECTED_SELECTED_ROWS = EXPECTED_OUTER_TRAINING_FOLDS * PRIMARY_FEATURE_COUNT
EXPECTED_LOCAL_ROWS = 214 * PRIMARY_FEATURE_COUNT * 6


def require(condition: bool, message: str, checks: List[Dict[str, Any]]) -> None:
    checks.append({"check": message, "passed": bool(condition)})
    if not condition:
        raise AssertionError(message)


def probability_columns() -> List[str]:
    return [f"prob_{class_name}" for class_name in CLASS_ORDER]


def main() -> None:
    checks: List[Dict[str, Any]] = []
    predictions = pd.read_csv(
        OUT_DIR / "nested_oof_predictions.csv",
        encoding="utf-8-sig",
    )
    folds = pd.read_csv(
        OUT_DIR / "nested_fold_metrics.csv",
        encoding="utf-8-sig",
    )
    selected = pd.read_csv(
        OUT_DIR / "outer_fold_selected_features.csv",
        encoding="utf-8-sig",
    )
    per_class = pd.read_csv(
        OUT_DIR / "nested_per_class_metrics.csv",
        encoding="utf-8-sig",
    )
    holdout = pd.read_csv(
        OUT_DIR / "holdout_predictions.csv",
        encoding="utf-8-sig",
    )
    holdout_class = pd.read_csv(
        OUT_DIR / "holdout_per_class_metrics.csv",
        encoding="utf-8-sig",
    )
    intervals = pd.concat(
        [
            pd.read_csv(
                OUT_DIR / "confidence_intervals.csv",
                encoding="utf-8-sig",
            ),
            pd.read_csv(
                OUT_DIR / "holdout_confidence_intervals.csv",
                encoding="utf-8-sig",
            ),
        ],
        ignore_index=True,
    )
    stats_frames = [
        pd.read_csv(path, encoding="utf-8-sig")
        for path in sorted(OUT_DIR.glob("stats_*.csv"))
    ]
    local = pd.read_csv(
        OUT_DIR / "ebm_native_local_contributions_holdout.csv",
        encoding="utf-8-sig",
    )

    require(len(predictions) == 1886 * 2 * 5, "OOF row count is 18860", checks)
    require(len(folds) == 25 * 2, "fold metric rows are 50", checks)
    require(
        len(selected) == EXPECTED_SELECTED_ROWS,
        f"selected feature rows are {EXPECTED_SELECTED_ROWS}",
        checks,
    )
    require(
        selected.groupby(["repeat", "outer_fold"])["k"]
        .first()
        .eq(PRIMARY_FEATURE_COUNT)
        .all(),
        f"all {EXPECTED_OUTER_TRAINING_FOLDS} folds select "
        f"k={PRIMARY_FEATURE_COUNT}",
        checks,
    )
    require(
        selected.groupby(["repeat", "outer_fold"])
        .size()
        .eq(PRIMARY_FEATURE_COUNT)
        .all(),
        f"all {EXPECTED_OUTER_TRAINING_FOLDS} folds contain exactly "
        f"{PRIMARY_FEATURE_COUNT} selected features",
        checks,
    )

    for repeat in range(1, 6):
        for model_name in MODEL_ORDER:
            subset = predictions[
                (predictions["repeat"] == repeat)
                & (predictions["model"] == model_name)
            ]
            require(len(subset) == 1886, f"repeat {repeat} {model_name} OOF rows are 1886", checks)
            require(
                subset["user_id"].nunique() == 1886,
                f"repeat {repeat} {model_name} has 1886 unique patients",
                checks,
            )

    for frame_name, frame in [
        ("OOF", predictions),
        ("holdout", holdout),
    ]:
        probabilities = frame[probability_columns()].to_numpy(dtype=float)
        require(
            np.isfinite(probabilities).all(),
            f"{frame_name} probabilities are finite",
            checks,
        )
        require(
            np.max(np.abs(probabilities.sum(axis=1) - 1.0)) <= 1e-10,
            f"{frame_name} probability rows sum to one",
            checks,
        )
        require(
            ((probabilities >= 0) & (probabilities <= 1)).all(),
            f"{frame_name} probabilities are within [0, 1]",
            checks,
        )

    oof_classes = per_class[per_class["dataset"] == "nested_oof_repeat1"]
    for model_name in MODEL_ORDER:
        subset = oof_classes[oof_classes["model"] == model_name]
        require(
            len(subset) == 6 and set(subset["syndrome"]) == set(CLASS_ORDER),
            f"{model_name} OOF per-class table contains all six classes",
            checks,
        )
        require(
            int(subset["support"].sum()) == 1886,
            f"{model_name} OOF support sums to 1886",
            checks,
        )
    for model_name in MODEL_ORDER:
        subset = holdout_class[holdout_class["model"] == model_name]
        require(
            len(subset) == 6 and set(subset["syndrome"]) == set(CLASS_ORDER),
            f"{model_name} holdout per-class table contains all six classes",
            checks,
        )
        require(
            int(subset["support"].sum()) == 214,
            f"{model_name} holdout support sums to 214",
            checks,
        )

    require(
        intervals["ci_low"].between(0, 1).all()
        and intervals["ci_high"].between(0, 1).all()
        and (intervals["ci_low"] <= intervals["ci_high"]).all(),
        "confidence intervals are ordered and within [0, 1]",
        checks,
    )
    for stats in stats_frames:
        p_columns = [
            column
            for column in stats.columns
            if column == "p_value" or column.startswith("p_")
        ]
        for column in p_columns:
            values = stats[column].dropna().to_numpy(dtype=float)
            require(
                ((values >= 0) & (values <= 1)).all(),
                f"{column} values are within [0, 1]",
                checks,
            )

    require(
        len(local) == EXPECTED_LOCAL_ROWS,
        f"native local contribution rows are {EXPECTED_LOCAL_ROWS}",
        checks,
    )
    require(
        local["user_id"].nunique() == 214,
        "native local explanations cover 214 patients",
        checks,
    )
    require(
        set(local["class"]) == set(CLASS_ORDER),
        "native local explanations cover all six classes",
        checks,
    )
    validation = json.loads(
        (OUT_DIR / "ebm_native_explanation_validation.json").read_text(
            encoding="utf-8"
        )
    )
    require(
        validation["status"] == "passed"
        and validation["max_abs_probability_reconstruction_error"] <= 1e-6,
        "native EBM explanations reconstruct probabilities",
        checks,
    )

    for workbook_name in ["EBM主模型重跑结果.xlsx", "EBM原生解释结果.xlsx"]:
        workbook = load_workbook(OUT_DIR / workbook_name, read_only=True)
        require(len(workbook.sheetnames) > 0, f"{workbook_name} opens and has worksheets", checks)
        workbook.close()

    report = {
        "status": "passed",
        "n_checks": len(checks),
        "n_failed": sum(not check["passed"] for check in checks),
        "checks": checks,
        "key_counts": {
            "nested_oof_prediction_rows": int(len(predictions)),
            "nested_fold_metric_rows": int(len(folds)),
            "outer_fold_selected_feature_rows": int(len(selected)),
            "holdout_prediction_rows": int(len(holdout)),
            "native_local_contribution_rows": int(len(local)),
        },
        "interpretation_boundary": (
            "The 214-record holdout is a held-out shard from the same TCM-SD "
            "data ecosystem, not independent multicenter external validation."
        ),
    }
    with (OUT_DIR / "output_validation_report.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    lines = [
        "# EBM 主模型输出核验",
        "",
        f"- 状态：**{report['status']}**",
        f"- 通过检查：{report['n_checks']} 项",
        f"- 失败检查：{report['n_failed']} 项",
        "",
        "## 关键计数",
        "",
    ]
    for key, value in report["key_counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## 检查结论",
            "",
            "- 所有 OOF 与留出概率行均归一，数值在 [0, 1]。",
            "- 两模型的 6 个证型均保留在逐类指标中，OOF support 合计 1886，留出分片 support 合计 214。",
            f"- {EXPECTED_OUTER_TRAINING_FOLDS} 个外层折均选择 "
            f"k={PRIMARY_FEATURE_COUNT}，且每折保留 "
            f"{PRIMARY_FEATURE_COUNT} 个特征。",
            f"- EBM 原生局部解释覆盖 214 个样本、{PRIMARY_FEATURE_COUNT} "
            "个特征和 6 个证型，并通过概率重建校验。",
            "- 两个 Excel 工作簿均可由 openpyxl 正常打开。",
            "",
            "## 边界",
            "",
            report["interpretation_boundary"],
            "",
        ]
    )
    (OUT_DIR / "输出核验报告.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print("OUTPUT VALIDATION SUCCESS")
    print("checks:", report["n_checks"])
    print("report:", OUT_DIR / "输出核验报告.md")


if __name__ == "__main__":
    main()
