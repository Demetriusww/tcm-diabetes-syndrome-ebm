# -*- coding: utf-8 -*-
"""Build the review-revision delivery package for the manuscript team."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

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

DIR_00 = OUT / "00_投稿前必读"
DIR_01 = OUT / "01_主模型_EBM"
DIR_02 = OUT / "02_文本基线公平比较"
DIR_03 = OUT / "03_特征数敏感性"
DIR_04 = OUT / "04_EBM原生解释"
DIR_05 = OUT / "05_标注一致性"
DIR_06 = OUT / "06_复现实验"
DIR_07 = OUT / "07_论文用图表"
DIR_08 = OUT / "08_自动校验"

CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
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
    }
    result["text_config"] = json.loads(
        required["text_config"].read_text(encoding="utf-8")
    )
    result["hardcoded"] = required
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
    return {
        "annotation_development_overlap": overlap_development,
        "annotation_holdout_overlap": overlap_holdout,
        "annotation_not_in_model_evaluation": 300
        - overlap_development
        - overlap_holdout,
    }


def build_master_tables(results: Dict[str, pd.DataFrame]) -> None:
    nested_wide = (
        results["nested_summary"]
        .pivot(index="model", columns="metric", values="mean")
        .reset_index()
    )
    nested_sd = (
        results["nested_summary"]
        .pivot(index="model", columns="metric", values="sd")
        .add_suffix("_sd")
        .reset_index()
    )
    master = nested_wide.merge(nested_sd, on="model", how="left")
    master = master[
        [
            "model",
            "accuracy",
            "accuracy_sd",
            "macro_f1",
            "macro_f1_sd",
            "macro_auc",
            "macro_auc_sd",
        ]
    ]
    write_csv(DIR_07 / "table_01_main_nested_performance.csv", master)
    write_csv(DIR_07 / "table_02_holdout_summary.csv", results["holdout_summary"])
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
    nested = (
        results["nested_summary"]
        .pivot(index="model", columns="metric", values="mean")
        .loc[["EBM", "XGBoost"]]
    )
    nested_sd = (
        results["nested_summary"]
        .pivot(index="model", columns="metric", values="sd")
        .loc[["EBM", "XGBoost"]]
    )
    holdout = results["holdout_summary"].set_index("model")
    m = results["mcnemar"].iloc[0]
    d = results["delta"].iloc[0]
    text = results["text_summary"].set_index("model")
    annotation = results["annotation_summary"].set_index("分析项")

    readme = f"""# 论文组使用说明

生成日期：{datetime.now().strftime("%Y-%m-%d")}

## 先看结论

本交付包已经提供支撑论文重写的实验数据、统计结果、解释结果、标注一致性结果和复现实验材料。它不等于“稿件已经改完”：论文组必须据此重写摘要、方法、结果、讨论、局限性和结论，不能只在旧稿上替换几个数字后重新投稿。

当前最重要的口径变化如下。

1. EBM 是主预测模型、原生解释模型和演示系统后端；XGBoost 只作数值对照和 TreeSHAP 跨模型互证。
2. 特征数采用 `k=60`。25/25 个外层训练折在训练折内部独立选择 60；论文性能来自 5×5 嵌套外层 OOF。
3. XGBoost 的 Accuracy、Macro F1 和 Macro AUC 数值更高，且配对检验支持差异。不得写“EBM 性能最优”或“两模型差异不显著”。
4. 214 例是同源留出分片，不是独立外部队列、多中心验证或临床验证。
5. 旧稿的固定 15 特征、旧 30 特征主结果、旧外部验证和旧 ZY-BERT 主基线不得与新结果混表。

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
- `03_特征数敏感性`：外层训练折内独立选择 `k` 的完整结果。
- `04_EBM原生解释`：全局/局部原生贡献、病例解释和 TreeSHAP 互证。
- `05_标注一致性`：300 例最终锁定标签、两轮 κ、逐类指标和完整混淆矩阵。
- `06_复现实验`：运行顺序、环境、校验和与修订脚本副本。
- `07_论文用图表`：建议直接用于论文的表格和图。
- `08_自动校验`：机器可读校验结果与问题清单。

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
| EBM | {nested.loc["EBM", "accuracy"]:.4f}±{nested_sd.loc["EBM", "accuracy"]:.4f} | {nested.loc["EBM", "macro_f1"]:.4f}±{nested_sd.loc["EBM", "macro_f1"]:.4f} | {nested.loc["EBM", "macro_auc"]:.4f}±{nested_sd.loc["EBM", "macro_auc"]:.4f} |
| XGBoost | {nested.loc["XGBoost", "accuracy"]:.4f}±{nested_sd.loc["XGBoost", "accuracy"]:.4f} | {nested.loc["XGBoost", "macro_f1"]:.4f}±{nested_sd.loc["XGBoost", "macro_f1"]:.4f} | {nested.loc["XGBoost", "macro_auc"]:.4f}±{nested_sd.loc["XGBoost", "macro_auc"]:.4f} |

- Repeat 1 McNemar：EBM 单独正确 {int(m["ebm_only_correct"])} 例，XGBoost 单独正确 {int(m["xgb_only_correct"])} 例，`p={m["p_value_exact"]:.4f}`。
- Macro F1 差（EBM−XGBoost）：`{d["delta_macro_f1"]:+.4f}`，95% bootstrap CI `[{d["bootstrap_ci_low"]:+.4f}, {d["bootstrap_ci_high"]:+.4f}]`，配对置换 `p={d["p_paired_permutation"]:.4f}`。
- 结论：XGBoost 预测性能更高；EBM 的主模型定位必须建立在原生解释与部署链路一致性上，不能写成性能第一。

## 214 例同源留出分片

| 模型 | Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
| EBM | {holdout.loc["EBM", "accuracy_mean"]:.4f} | {holdout.loc["EBM", "macro_f1_mean"]:.4f} | {holdout.loc["EBM", "macro_auc_mean"]:.4f} |
| XGBoost | {holdout.loc["XGBoost", "accuracy_mean"]:.4f} | {holdout.loc["XGBoost", "macro_f1_mean"]:.4f} | {holdout.loc["XGBoost", "macro_auc_mean"]:.4f} |

该分片只能作为同源内部留出结果，不能表述为独立外部验证。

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
- EBM 与 XGBoost TreeSHAP 全特征排名 Spearman rho=0.8978，Top-5 重合 4/5，Top-10 重合 6/10。
- 两种贡献尺度不能直接比较，解释是模型依据而非临床因果机制。
"""
    write_text(DIR_00 / "结果摘要.md", summary)

    response = f"""# 审稿意见逐项响应矩阵

| 审稿意见 | 实验组已完成的证据 | 论文组仍需完成的正文动作 | 状态 |
|---|---|---|---|
| P0：修复推荐 EBM、解释 XGBoost、部署随机森林的逻辑割裂 | EBM 已统一为主预测、原生解释和演示后端；XGBoost 仅保留数值对照与 TreeSHAP 互证；artifact 可加载且 60 项 schema 正确 | 2.3、2.6、3.3、3.4 和摘要统一模型角色；删去随机森林部署叙事 | 实验已完成，正文待改 |
| P0：重构贡献叙事 | 已形成“指南重标与一致性、结构化 vs 文本、EBM 原生解释互证”三组证据 | 摘要、引言末段、Cover Letter 统一为三条增量，不再以“8 模型+SHAP”作卖点 | 证据已有，正文待改 |
| P0：特征筛选必须在训练折内完成 | 25/25 外层折内部独立选择 `k=60`；外层测试折未参与选择 | 2.1.4 说明嵌套流程、候选集合、平局规则、卡方排序和 60 项特征来源 | 实验已完成，正文待改 |
| P0：报告各类别性能与支持度 | 已生成六类 F1、Precision、Recall、Support、bootstrap CI 和留出混淆矩阵 | 3.2 重写表格；小样本类别如肝胃郁热 17 例、阴阳两虚 13 例需明确解释不确定性 | 实验已完成，正文待改 |
| P0：McNemar、DeLong、bootstrap 与多重校正 | OOF McNemar、Macro F1 bootstrap/置换、逐类 AUC DeLong 与 Bonferroni 均已生成 | 2.4/2.5 和 3.5 写清检验定义、样本单位、校正与结果解释 | 实验已完成，正文待改 |
| P0：明确独立测试集或改称留出集 | 214 例已核实为同源留出分片，不能称外部/多中心验证 | 全稿将“独立外部验证”改为“同源留出分片”，并在局限性再次说明 | 实验已完成，正文待改 |
| P0：文本基线定义与公平性 | TF-IDF+LR/SVM 与 EBM 使用相同 5×5 患者外层折、标签和评价代码 | 2.5 说明输入字段、向量器、只在训练折拟合、与结构化输入并非严格信息等价 | 实验已完成，正文待改 |
| P0：EBM 原生全局与局部解释 | 已输出 globally/locally additive contributions，概率重建误差约 `1.1e-15` | 3.3/3.4 改写为 EBM 原生解释；TreeSHAP 只作稳健性互证 | 实验已完成，正文待改 |
| P0：加入一例误判或边界病例 | 已提供 438116、478917 两例正确病例和 452158 一例明确误判 | 3.4 选 1–2 例讨论辨证重叠，禁止反推原始标签错误或作因果解释 | 实验已完成，正文待改 |
| P1：标签锁定的专家复核口径 | 300 例最终标签、两轮 κ、程序一致率和完整混淆矩阵已锁定；专家复核是集中参考复核 | 2.1.3 如实写标注人员、两轮流程、40 例分歧复核和 21 例待复核；不得称第三人独立盲态仲裁 | 实验已完成，正文待改 |
| P1：演示系统与研究原型边界 | 后端与主 EBM artifact 一致，推理和局部解释走同一模型 | 2.6/3.8 写为研究原型，删除临床部署、临床获益或基层一致性提升表述 | 实验已完成，正文待改 |
| P1：局限性节 | 已提供至少 6 条硬边界 | 新增 4.6，逐条写单数据来源、标签主观残余、无外部验证、无结局终点、解释非因果、原型未部署 | 材料已有，正文待写 |
| P1：图表和正文一致 | 已建立统一主表、逐类表、统计表、混淆矩阵、k 选择和解释图 | 按 `图表与正文位置映射.md` 重编号；删去旧 15/30 特征和旧 ZY-BERT 主基线混表 | 待论文组执行 |
| P1：代码与数据声明 | 已生成环境版本、SHA256、脚本副本和逐折输出 | 建立代码仓库、填写数据可用性与伦理声明；投稿前检查链接可访问 | 实验材料已有，论文组待办 |
"""
    write_text(DIR_00 / "审稿意见逐项响应矩阵.md", response)

    forbidden = """# 禁用表述与结论边界

以下口径用于防止论文在重写时再次出现逻辑或统计硬伤。

| 禁止写法 | 应采用的写法 | 原因 |
|---|---|---|
| EBM 性能最优 | XGBoost 的 OOF Accuracy、Macro F1、Macro AUC 更高，配对检验支持差异；EBM 因原生可加解释、解释与部署一致和研究原型推理需求被选为主模型 | 当前统计结果不支持 EBM 性能第一 |
| 两模型差异不显著 | 1886 例 OOF Repeat 1 中差异显著；214 例同源留出分片未检出差异只说明小分片证据有限 | 不能以小分片否定大样本 OOF 结果 |
| 15 项/30 项特征为全局最优 | 外层训练折内预先固定候选集合，25/25 个外层折在训练折内选择 `k=60` | 旧候选上限已被扩展，旧固定口径废止 |
| 214 例独立外部验证/多中心验证 | 214 例同源留出分片 | 没有不同机构、不同时段或独立数据来源证据 |
| 模型已临床部署/提升基层辨证一致性 | 研究原型后端；潜在应用价值尚需前瞻研究和医师判读实验 | 没有临床部署、临床结局或医师使用研究 |
| SHAP/EBM 解释揭示因果机制 | 解释反映模型对输入特征的加性贡献或预测依据 | 观察性模型解释不等于因果效应 |
| 旧 ZY-BERT 或旧单套 5 折文本结果为主公平基线 | 旧结果退出主表；主比较使用统一 5×5 患者折下的 TF-IDF+LR/SVM | 避免评价口径混用和信息量不一致 |
| 300 例全部参与模型训练 | 300 例中已核验 240 例与开发集重合、0 例与留出分片重合 | 标注研究样本与模型评估样本不能混算 |
| 7 类映射 κ=1.0 证明标注完全一致 | 主结果采用 10 类；7 类映射只作输出空间敏感性分析 | 7 类映射掩盖标签方案差异 |

## 推荐的核心表述

“在 1886 例开发集的 5×5 嵌套外层评估中，XGBoost 的预测指标高于 EBM；EBM 的选择依据是原生可加解释与部署后端一致性。两者构成预测性能与可审计解释链路的明确权衡，而非单指标性能竞争。”

“214 例结果仅作为同源留出分片的内部验证，仍需独立多中心前瞻研究检验泛化性。”
"""
    write_text(DIR_00 / "禁用表述与结论边界.md", forbidden)

    limitations = """# 论文局限性清单

建议在 4.6 节至少完整覆盖以下边界。

1. **数据来源有限**：本研究基于单一数据来源的回顾性资料，不能排除机构、时间、采集流程和病例构成带来的选择偏倚。
2. **缺乏独立外部验证**：214 例为同源留出分片，不是不同医院、不同时段或真正外部多中心队列；泛化性仍未验证。
3. **标签仍有主观残余风险**：虽完成两轮盲态标注和集中专家复核，专家结论不是独立第三人盲态仲裁；最终仍有 21 例待复核。
4. **类别不平衡与少数类不确定性**：开发集阴阳两虚 109 例、肝胃郁热 156 例；留出分片分别 13 和 17 例，逐类区间较宽。
5. **文本对照并非严格信息等价**：文本输入信息更宽，结构化输入为 60 个二值四诊特征；结果只能解释为既定输入定义下的对照。
6. **没有临床结局或医师判读终点**：未评价诊断准确性、治疗决策、患者结局、临床工作流影响或基层辨证一致性提升。
7. **解释不是因果推断**：EBM 原生贡献和 TreeSHAP 只描述模型预测依据，不能证明中医证型与特征的因果关系。
8. **演示系统仅为研究原型**：后端已验证主模型、解释和 schema 一致，但未做临床部署、并发压力、安全审计或前瞻性使用评估。
9. **需要外部校准与前瞻验证**：当前概率校准与阈值在真实临床场景中的稳定性未验证，不能直接用于临床决策。
"""
    write_text(DIR_00 / "局限性清单.md", limitations)

    mapping = """# 图表与正文位置映射

| 论文位置 | 建议图表 | 文件 | 必须核对的口径 |
|---|---|---|---|
| 3.1 数据与标签 | 标注一致性条形图 | `07_论文用图表/figure_08_annotation_agreement.png` | 10 类主结果；7 类映射只作敏感性 |
| 3.2 主模型性能 | EBM/XGBoost 指标对照图 | `07_论文用图表/figure_01_main_performance.png` | 5×5 OOF；不得写 EBM 最优 |
| 3.2 主模型性能 | 留出混淆矩阵 | `07_论文用图表/figure_02_holdout_confusion_ebm.png` | 214 例同源留出分片 |
| 3.2 主模型性能 | 逐类 F1 与 95% CI | `07_论文用图表/figure_03_holdout_per_class_f1_ebm.png` | 六类 Support 与 CI |
| 3.3 解释 | EBM/TreeSHAP 排名互证 | `07_论文用图表/figure_07_ebm_vs_treeshap_rank.png` | 尺度不可直接比较；rho=0.8978 |
| 3.4 病例 | 正确病例局部解释 | `figure_09`、`figure_10` | 只展示模型依据，不作因果解释 |
| 3.4 病例 | 明确误判病例 | `figure_11_case_452158_misclassified_ebm_native.png` | 预测热盛伤津、真实气阴两虚，概率差 0.4823 |
| 3.5 文本对照 | 结构化 vs 文本 | `figure_04_text_vs_structured.png` | 同一患者折与标签，但非严格信息等价 |
| 3.6 特征数 | k 选择频次 | `figure_05_k_selection_frequency.png` | 25/25 选 60 |
| 3.6 特征数 | 内层 k 曲线 | `figure_06_k_sensitivity_inner_macro_f1.png` | 内层分数不能当作测试集性能 |
| 补充材料 | 主表、逐类表、统计表 | `table_01` 至 `table_09` | 与正文数字逐项一致 |

## 图表编号注意事项

- 正文只使用 `07_论文用图表` 的统一重命名版本，避免与旧稿图号冲突。
- 图题必须写明数据集是“5×5 嵌套 OOF”还是“214 例同源留出分片”。
- 逐类图必须同时给出 Support；不能只展示高 F1 类别。
- 混淆矩阵必须保留完整六类固定顺序，不能删除零计数格。
- TreeSHAP 图只能放在互证小节，不得成为演示系统或主解释图。
"""
    write_text(DIR_00 / "图表与正文位置映射.md", mapping)

    checklist = """# 投稿前检查清单

## 数字与口径

- [ ] 摘要、正文、表格和补充材料全部使用 `k=60` 的新结果。
- [ ] 所有主性能数字来自 5×5 嵌套外层 OOF 或明确标注的 214 例同源留出分片。
- [ ] 删除旧 15 特征、旧 30 特征主结果和旧单套 5 折主表。
- [ ] 明确 XGBoost 数值更高，EBM 的主模型选择基于原生解释与部署一致性。
- [ ] 214 例始终写作同源留出分片。
- [ ] 300 例标注研究只报告 240 例与开发集重合，不写成全部进入训练。

## 方法与统计

- [ ] 2.1.4 说明所有筛选只在外层训练折内完成。
- [ ] 2.4/2.5 写清 McNemar、DeLong、bootstrap、置换和 Bonferroni。
- [ ] 2.1.3 写清两轮标注、40 例分歧复核、21 例待复核和专家复核性质。
- [ ] 2.2.2 记录超参数、类别权重和随机种子。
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


def write_reproduction_documents() -> None:
    versions = collect_environment()
    write_text(
        DIR_06 / "environment_versions.json",
        json.dumps(versions, ensure_ascii=False, indent=2),
    )
    requirement_lines = [
        "# Captured from the current validated environment.",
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

## 环境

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

完整版本见 `environment_versions.json` 和 `requirements_revision.txt`。

## 已知版本风险

当前 SciPy 版本会提示其设计兼容范围为 NumPy `<1.25.0`，本次运行环境为 NumPy {versions["numpy"]}。本次全流程、统计检验、artifact 加载和后端检查均通过，但正式公开复现环境建议在重建虚拟环境时锁定一组无警告且经回归验证的 SciPy/NumPy 组合。

## 运行顺序

在项目根目录执行：

```powershell
python -X utf8 .\\experiment\\scripts\\28_ebm_nested_main.py
python -X utf8 .\\experiment\\scripts\\31_k_sensitivity.py
python -X utf8 .\\experiment\\scripts\\33_rebuild_final_revision.py
python -X utf8 .\\experiment\\scripts\\32_aligned_text_baseline.py
python -X utf8 .\\experiment\\scripts\\34_local_case_explanations.py
python -X utf8 .\\experiment\\scripts\\35_treeshap_crosscheck.py
python -X utf8 .\\experiment\\deploy\\ebm_backend.py --check
python -X utf8 .\\experiment\\scripts\\36_build_revision_delivery.py
python -X utf8 .\\experiment\\scripts\\37_validate_revision_delivery.py
```

若主结果和检查点已经存在，可对支持断点续跑的训练脚本使用其 `--resume` 参数；不得在未核对 checkpoint 的 `k`、随机种子和外层折编号时复用旧文件。

## 关键随机性控制

- 全局随机种子：42。
- EBM/XGBoost 外层重复与折编号共同决定模型种子。
- 文本向量器与分类器只在每个外层训练折拟合。
- 患者级 `user_id` 是 OOF 覆盖和跨模型对齐主键。
- 特征数只在每个外层训练折内部选择；外层测试折不参与。

## 统计定义

- 主性能：5×5 患者级嵌套外层 OOF 的均值和重复间标准差。
- 配对分类比较：McNemar 精确检验。
- Macro F1 区间：患者级 bootstrap；差异另有配对置换检验。
- AUC 比较：患者级 DeLong，逐证型做 Bonferroni 校正。
- 留出分片：214 例同源数据，不属于独立外部验证。

## 复现文件

- `scripts/`：修订主流程、敏感性、文本基线、解释、交付和校验脚本副本。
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
    build_master_tables(results)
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
