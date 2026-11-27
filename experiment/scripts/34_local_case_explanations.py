# -*- coding: utf-8 -*-
"""Create audited EBM native local-explanation figures and tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "outputs" / "revision" / "01_主模型_EBM"
OUT_DIR = ROOT / "outputs" / "revision" / "04_EBM原生解释"
FIG_DIR = OUT_DIR / "figures"
CASE_IDS = ["438116", "478917", "452158"]


def setup_fonts() -> None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def probability_columns(class_order: List[str]) -> List[str]:
    return [f"prob_{class_name}" for class_name in class_order]


def select_case(
    user_id: str,
    predictions: pd.DataFrame,
    contributions: pd.DataFrame,
    class_order: List[str],
) -> Dict[str, Any]:
    prediction_rows = predictions[
        (predictions["model"] == "EBM")
        & (predictions["user_id"].astype(str) == user_id)
    ]
    if len(prediction_rows) != 1:
        raise RuntimeError(f"Expected one EBM holdout row for {user_id}")
    prediction = prediction_rows.iloc[0]
    rows = contributions[contributions["user_id"].astype(str) == user_id]
    if rows.empty:
        raise RuntimeError(f"No native contributions for {user_id}")

    true_class = str(prediction["y_true_label"])
    predicted_class = str(prediction["y_pred_label"])
    proba = prediction[probability_columns(class_order)].to_numpy(dtype=float)
    predicted_probability = float(
        prediction[f"prob_{predicted_class}"]
    )
    true_probability = float(prediction[f"prob_{true_class}"])
    ordered = np.sort(proba)[::-1]
    margin = float(ordered[0] - ordered[1])

    selected_rows = []
    roles = [("predicted", predicted_class)]
    if true_class != predicted_class:
        roles.append(("true", true_class))
    for role, class_name in roles:
        class_rows = rows[rows["class"] == class_name].copy()
        if len(class_rows) == 0:
            raise RuntimeError(f"Missing class {class_name} for {user_id}")
        class_rows["abs_contribution"] = class_rows["contribution_logit"].abs()
        class_rows = (
            class_rows.sort_values(
                ["abs_contribution", "feature"],
                ascending=[False, True],
            )
            .head(8)
            .copy()
        )
        class_rows["role"] = role
        class_rows["rank_within_role"] = range(1, len(class_rows) + 1)
        selected_rows.append(class_rows)

    top_rows = pd.concat(selected_rows, ignore_index=True)
    return {
        "user_id": user_id,
        "true_class": true_class,
        "predicted_class": predicted_class,
        "correct": bool(prediction["correct"]),
        "predicted_probability": predicted_probability,
        "true_probability": true_probability,
        "top1_top2_margin": margin,
        "top_rows": top_rows,
    }


def draw_contribution_panel(
    ax: Any,
    rows: pd.DataFrame,
    title: str,
) -> None:
    plot = rows.sort_values("contribution_logit")
    labels = [
        f"{row.feature} ({int(row.feature_value)})"
        for row in plot.itertuples()
    ]
    values = plot["contribution_logit"].to_numpy(dtype=float)
    colors = ["#2A9D8F" if value >= 0 else "#D97745" for value in values]
    y_pos = np.arange(len(plot))
    ax.barh(y_pos, values, color=colors, alpha=0.92)
    ax.axvline(0, color="#59636E", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("EBM 原生可加 logit 贡献", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    limit = max(0.2, float(np.nanmax(np.abs(values))) * 1.25)
    ax.set_xlim(-limit, limit)


def save_case_figure(case: Dict[str, Any]) -> Path:
    roles = list(case["top_rows"]["role"].unique())
    if len(roles) == 1:
        fig, axes = plt.subplots(1, 1, figsize=(8.6, 5.4), dpi=300)
        axes = [axes]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300)

    for axis, role in zip(axes, roles):
        rows = case["top_rows"][case["top_rows"]["role"] == role]
        class_name = (
            case["predicted_class"]
            if role == "predicted"
            else case["true_class"]
        )
        probability = (
            case["predicted_probability"]
            if role == "predicted"
            else case["true_probability"]
        )
        draw_contribution_panel(
            axis,
            rows,
            f"{class_name}：p={probability:.4f}",
        )

    fig.suptitle(
        f"病例 {case['user_id']}｜锁定标签：{case['true_class']}｜"
        f"预测：{case['predicted_class']}",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = FIG_DIR / f"case_{case['user_id']}_ebm_native_contributions.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def build_report(
    cases: List[Dict[str, Any]],
    source_texts: Dict[str, Dict[str, Any]],
    figure_paths: Dict[str, Path],
    model_card: Dict[str, Any],
) -> None:
    lines = [
        "# EBM 原生局部解释病例",
        "",
        "## 口径",
        "",
        f"- 解释对象：修订后的 EBM 主模型，`k={model_card['feature_count']}`。",
        "- 图中数值是 EBM 原生可加 logit 贡献，不是 TreeSHAP，也不是概率差。",
        "- 正贡献支持该证型，负贡献降低该证型得分；括号内 `1/0` 表示四诊特征存在或不存在。",
        "- 局部解释用于展示模型推理依据，不构成临床因果解释，也不能替代医师辨证。",
        "",
        "## 病例摘要",
        "",
        "| user_id | 锁定标签 | 模型预测 | 是否正确 | 预测概率 | 真实类概率 | Top1-Top2 |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for case in cases:
        lines.append(
            f"| {case['user_id']} | {case['true_class']} | "
            f"{case['predicted_class']} | {'是' if case['correct'] else '否'} | "
            f"{case['predicted_probability']:.4f} | "
            f"{case['true_probability']:.4f} | "
            f"{case['top1_top2_margin']:.4f} |"
        )
    lines.extend(["", "## 病例解读", ""])
    for case in cases:
        source = source_texts.get(case["user_id"], {})
        if case["correct"]:
            interpretation = (
                "该例预测与锁定标签一致。高贡献四诊证据与证型方向一致，"
                "说明模型依据可被逐项审计；这不等同于临床有效性验证。"
            )
        elif case["top1_top2_margin"] < 0.20:
            interpretation = (
                "该例为边界误判，预测类与真实类概率接近。局部贡献显示模型主要受"
                "缺失或存在的四诊组合影响；应表述为残余辨证不确定性，不能据此断言"
                "原始标签错误或模型存在确定性临床错误。"
            )
        else:
            interpretation = (
                f"该例为明确误判，预测概率为 {case['predicted_probability']:.4f}，"
                f"真实类概率为 {case['true_probability']:.4f}，"
                f"Top1-Top2 差为 {case['top1_top2_margin']:.4f}。局部贡献用于审计"
                "错误来源和残余辨证重叠，不能据此反推原始标签错误，也不能将解释"
                "视为临床因果机制。"
            )
        lines.extend(
            [
                f"### {case['user_id']}",
                "",
                f"- 主诉：{source.get('chief_complaint', '未找到原始主诉')}",
                f"- 舌脉摘要：{source.get('detection', '未找到原始四诊文本')}",
                f"- 判断：{interpretation}",
                f"- 图：`figures/{figure_paths[case['user_id']].name}`",
                "",
                "| 角色 | 证型 | 排名 | 特征 | 取值 | 贡献 logit |",
                "|---|---|---:|---|---:|---:|",
            ]
        )
        for _, row in case["top_rows"].sort_values(
            ["role", "rank_within_role"]
        ).iterrows():
            lines.append(
                f"| {row['role']} | {row['class']} | "
                f"{int(row['rank_within_role'])} | "
                f"{row['feature']} | {int(row['feature_value'])} | "
                f"{row['contribution_logit']:+.4f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## TreeSHAP 定位",
            "",
            "- TreeSHAP 仅用于跨模型全局解释稳健性互证，不出现在主解释图或演示系统主链路。",
            "- EBM 原生贡献与 TreeSHAP 的尺度不同，不能直接比较单个贡献数值。",
            "",
        ]
    )
    (OUT_DIR / "局部解释病例报告.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def load_source_texts() -> Dict[str, Dict[str, Any]]:
    source_path = ROOT / "experiment" / "data" / "zybert" / "test.json"
    result: Dict[str, Dict[str, Any]] = {}
    for line in source_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        user_id = str(record.get("user_id", ""))
        if user_id in CASE_IDS and user_id not in result:
            result[user_id] = record
    missing = set(CASE_IDS) - set(result)
    if missing:
        raise RuntimeError(f"Missing source text for cases: {sorted(missing)}")
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    predictions = pd.read_csv(
        MODEL_DIR / "holdout_predictions.csv",
        encoding="utf-8-sig",
    )
    contributions = pd.read_csv(
        MODEL_DIR / "ebm_native_local_contributions_holdout.csv",
        encoding="utf-8-sig",
    )
    model_card = json.loads(
        (MODEL_DIR / "model_card.json").read_text(encoding="utf-8")
    )
    selected_manifest = json.loads(
        (MODEL_DIR / "selected_features_final.json").read_text(encoding="utf-8")
    )
    class_order = list(selected_manifest["class_order"])
    predictions["user_id"] = predictions["user_id"].astype(str)
    contributions["user_id"] = contributions["user_id"].astype(str)

    cases = [
        select_case(user_id, predictions, contributions, class_order)
        for user_id in CASE_IDS
    ]
    top_rows = pd.concat(
        [case["top_rows"] for case in cases],
        ignore_index=True,
    )
    top_rows.to_csv(
        OUT_DIR / "local_case_top_contributions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = pd.DataFrame(
        [
            {
                "user_id": case["user_id"],
                "true_class": case["true_class"],
                "predicted_class": case["predicted_class"],
                "correct": case["correct"],
                "predicted_probability": case["predicted_probability"],
                "true_probability": case["true_probability"],
                "top1_top2_margin": case["top1_top2_margin"],
            }
            for case in cases
        ]
    )
    summary.to_csv(
        OUT_DIR / "local_case_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    figure_paths = {
        case["user_id"]: save_case_figure(case) for case in cases
    }
    source_texts = load_source_texts()
    build_report(cases, source_texts, figure_paths, model_card)
    print(summary.to_string(index=False))
    print("output:", OUT_DIR)


if __name__ == "__main__":
    main()
