# -*- coding: utf-8 -*-
"""Recompute EBM versus XGBoost TreeSHAP robustness evidence on final k."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "experiment" / "scripts"
MODEL_DIR = ROOT / "outputs" / "revision" / "01_主模型_EBM"
OUT_DIR = ROOT / "outputs" / "revision" / "04_EBM原生解释"
FIG_DIR = OUT_DIR / "figures"


def load_main_module() -> Any:
    path = SCRIPT_DIR / "28_ebm_nested_main.py"
    spec = importlib.util.spec_from_file_location("ebm_main_experiment", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_fonts() -> None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def save_rank_figure(comparison: pd.DataFrame) -> Path:
    plot = comparison.sort_values("ebm_rank").head(20).copy()
    fig, ax = plt.subplots(figsize=(9.8, 7.0), dpi=300)
    ax.scatter(
        plot["ebm_rank"],
        plot["xgb_rank"],
        s=62,
        color="#2F6B8A",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    for row in plot.itertuples():
        ax.annotate(
            row.feature,
            (row.ebm_rank, row.xgb_rank),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
        )
    ax.set_xlabel("EBM 原生全局重要性排名")
    ax.set_ylabel("XGBoost TreeSHAP 全局重要性排名")
    ax.set_title("修订主模型解释稳健性互证：前 20 项 EBM 特征")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIG_DIR / "figure_ebm_vs_treeshap_rank.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    main_module = load_main_module()
    (
        _,
        _,
        _,
        _,
        feature_names,
        _,
        X_holdout_full,
        y_holdout,
        holdout_ids,
    ) = main_module.load_inputs()

    model_card = json.loads(
        (MODEL_DIR / "model_card.json").read_text(encoding="utf-8")
    )
    selected_features = list(model_card["selected_features"])
    selected_indices = [feature_names.index(name) for name in selected_features]
    X_holdout = X_holdout_full[:, selected_indices]

    ebm_artifact = joblib.load(MODEL_DIR / "ebm_revision_artifact.joblib")
    xgb_artifact = joblib.load(
        MODEL_DIR / "xgboost_revision_validation_only.joblib"
    )
    ebm = ebm_artifact["primary_model"]
    xgb = xgb_artifact["validation_only_model"]
    if list(ebm_artifact["feature_names"]) != selected_features:
        raise RuntimeError("EBM artifact feature order does not match model card")
    if list(xgb_artifact["feature_names"]) != selected_features:
        raise RuntimeError("XGBoost artifact feature order does not match model card")

    comparison, _, metadata = main_module.explainability_comparison(
        ebm,
        xgb,
        X_holdout,
        y_holdout,
        holdout_ids,
        selected_features,
    )
    comparison.to_csv(
        MODEL_DIR / "ebm_vs_treeshap_robustness.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison.to_csv(
        OUT_DIR / "ebm_vs_treeshap_robustness.csv",
        index=False,
        encoding="utf-8-sig",
    )
    figure_path = save_rank_figure(comparison)

    metadata.update(
        {
            "k": int(model_card["feature_count"]),
            "n_holdout": int(len(X_holdout)),
            "n_features": int(len(selected_features)),
            "spearman_sample_unit": (
                "fixed final deployment feature rankings, not holdout patients"
            ),
            "ebm_role": "Primary prediction and native explanation model",
            "treeshap_role": "Cross-model robustness check only",
            "scale_boundary": (
                "EBM native contribution and TreeSHAP contribution scales are "
                "not directly comparable."
            ),
        }
    )
    (OUT_DIR / "treeshap_crosscheck_summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = "\n".join(
        [
            "# EBM 原生解释与 XGBoost TreeSHAP 互证",
            "",
            "## 结论",
            "",
            f"- 分析特征数：`k={metadata['k']}`；样本：同源留出分片 {metadata['n_holdout']} 例。",
            f"- 固定 {metadata['spearman_n']} 项最终特征的排名 Spearman 相关系数："
            f"`rho={metadata['spearman_rank_rho']:.4f}`，"
            f"双侧 `P={metadata['spearman_p_value']:.3e}`，"
            f"`n={metadata['spearman_n']}`，`df={metadata['spearman_df']}`，"
            f"`t={metadata['spearman_t_statistic']:.4f}`。",
            f"- 并列秩情况：EBM 受影响特征 {metadata['ebm_rank_tie_items']} 项；"
            f"TreeSHAP 受影响特征 {metadata['xgb_rank_tie_items']} 项。",
            f"- Top-5 重合：`{metadata['top5_overlap']}/5`；"
            f"Top-10 重合：`{metadata['top10_overlap']}/10`。",
            "- EBM 原生可加贡献是论文和演示系统的主解释；TreeSHAP 只作为跨模型稳健性互证。",
            "- 两种方法的贡献尺度不同，不能直接比较单个贡献数值，也不能把一致性写成因果验证。",
            "",
            "## 文件",
            "",
            "- `ebm_vs_treeshap_robustness.csv`：逐特征双模型重要性和排名。",
            f"- `figures/{figure_path.name}`：EBM 前 20 项特征的排名散点图。",
            "- `treeshap_crosscheck_summary.json`：机器可读汇总。",
            "",
        ]
    )
    (OUT_DIR / "解释互证报告.md").write_text(report, encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print("output:", OUT_DIR)


if __name__ == "__main__":
    main()
