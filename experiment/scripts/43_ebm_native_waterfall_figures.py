# -*- coding: utf-8 -*-
"""Redraw audited EBM native local explanations as waterfall figures."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "outputs" / "revision" / "01_主模型_EBM"
EXPLANATION_DIR = ROOT / "outputs" / "revision" / "04_EBM原生解释"
FIGURE_DIR = ROOT / "outputs" / "revision" / "07_论文用图表"
DATA_DIR = ROOT / "experiment" / "outputs"

ARTIFACT_PATH = MODEL_DIR / "ebm_revision_artifact.joblib"
CATALOG_PATH = MODEL_DIR / "deployment_feature_catalog_60.csv"
FEATURE_MATRIX_PATH = DATA_DIR / "external_test_feature_matrix.csv"
HOLDOUT_PREDICTIONS_PATH = MODEL_DIR / "holdout_predictions.csv"
FULL_CONTRIBUTIONS_PATH = (
    MODEL_DIR / "ebm_native_local_contributions_holdout.csv"
)
AUDITED_TOP_PATH = EXPLANATION_DIR / "local_case_top_contributions.csv"
CASE_SUMMARY_PATH = EXPLANATION_DIR / "local_case_summary.csv"

COLOR_POSITIVE = "#D94A5A"
COLOR_NEGATIVE = "#2F78C4"
COLOR_CONNECTOR = "#8A949E"
COLOR_GRID = "#D9DEE3"
COLOR_TEXT = "#22272B"

CASE_CONFIG = [
    {
        "user_id": "438116",
        "stem": "figure_19_case_438116_waterfall",
        "true_class": "肝胃郁热",
        "predicted_class": "肝胃郁热",
        "predicted_probability": 0.9999843491447375,
        "true_probability": 0.9999843491447375,
    },
    {
        "user_id": "478917",
        "stem": "figure_20_case_478917_waterfall",
        "true_class": "热盛伤津",
        "predicted_class": "热盛伤津",
        "predicted_probability": 0.9669191379656228,
        "true_probability": 0.9669191379656228,
    },
    {
        "user_id": "452158",
        "stem": "figure_21_case_452158_waterfall",
        "true_class": "气阴两虚",
        "predicted_class": "热盛伤津",
        "predicted_probability": 0.7402387827098157,
        "true_probability": 0.2579154036308046,
    },
]


def setup_style() -> None:
    """Use an installed Chinese font and preserve vector text in the PDF."""
    available = {font.name for font in font_manager.fontManager.ttflist}
    chosen = next(
        (
            name
            for name in ("SimHei", "Microsoft YaHei", "SimSun")
            if name in available
        ),
        None,
    )
    if chosen is None:
        raise RuntimeError("No supported Chinese font was found")
    plt.rcParams.update(
        {
            "font.sans-serif": [chosen],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#5D666E",
            "axes.labelcolor": COLOR_TEXT,
            "text.color": COLOR_TEXT,
            "xtick.color": "#4D565E",
            "ytick.color": COLOR_TEXT,
        }
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=-1, keepdims=True)


def model_probabilities(model: Any, X: np.ndarray) -> Tuple[np.ndarray, str]:
    """Return normalized multiclass probabilities and a compatibility note.

    interpret 0.7.8 can unpickle this legacy 0.4.1 artifact but exposes
    predict_proba as an (n_samples, n_classes, 2) one-vs-rest matrix because
    the serialized multiclass link is not restored. decision_function retains
    the exact additive logits, so applying softmax recovers the old interface.
    """
    raw = np.asarray(model.predict_proba(X), dtype=float)
    if raw.ndim == 2 and raw.shape[1] == 6:
        return raw, "direct predict_proba (n_samples, n_classes)"
    if raw.ndim == 3 and raw.shape[1:] == (6, 2):
        eps = np.finfo(float).eps
        one_vs_rest = np.clip(raw[:, :, 1], eps, 1.0 - eps)
        logits = np.log(one_vs_rest) - np.log1p(-one_vs_rest)
        return (
            softmax(logits),
            (
                "compatibility softmax: interpret 0.7.8 returned "
                "(n_samples, 6, 2); one-vs-rest logits recovered from the "
                "positive-class probabilities before multiclass softmax"
            ),
        )
    raise RuntimeError(f"Unexpected predict_proba shape: {raw.shape}")


def explain_cases(
    model: Any,
    X: np.ndarray,
    feature_names: Sequence[str],
    feature_values: np.ndarray,
    class_order: Sequence[str],
) -> List[Dict[str, np.ndarray]]:
    explanation = model.explain_local(X, name="waterfall")._internal_obj["specific"]
    if len(explanation) != len(X):
        raise RuntimeError("EBM explain_local returned the wrong sample count")

    result: List[Dict[str, np.ndarray]] = []
    for sample_idx, sample in enumerate(explanation):
        scores = np.asarray(sample["scores"], dtype=float)
        intercepts = np.asarray(sample["extra"]["scores"][0], dtype=float)
        if scores.shape != (len(feature_names), len(class_order)):
            raise RuntimeError(f"Unexpected local score shape: {scores.shape}")
        if intercepts.shape != (len(class_order),):
            raise RuntimeError(
                f"Unexpected local intercept shape: {intercepts.shape}"
            )
        result.append(
            {
                "scores": scores,
                "intercepts": intercepts,
                "feature_values": feature_values[sample_idx].astype(int),
            }
        )
    return result


def compare_with_full_audit(
    user_id: str,
    scores: np.ndarray,
    intercepts: np.ndarray,
    feature_names: Sequence[str],
    class_order: Sequence[str],
    full_audit: pd.DataFrame,
) -> Tuple[float, int]:
    rows = full_audit[full_audit["user_id"].astype(str) == user_id]
    expected_count = len(feature_names) * len(class_order)
    if len(rows) != expected_count:
        raise RuntimeError(
            f"{user_id}: expected {expected_count} audit rows, got {len(rows)}"
        )

    feature_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    class_to_idx = {name: idx for idx, name in enumerate(class_order)}
    max_contribution_error = 0.0
    max_intercept_error = 0.0
    for _, row in rows.iterrows():
        feature_idx = feature_to_idx[str(row["feature"])]
        class_idx = class_to_idx[str(row["class"])]
        max_contribution_error = max(
            max_contribution_error,
            abs(
                float(scores[feature_idx, class_idx])
                - float(row["contribution_logit"])
            ),
        )
        max_intercept_error = max(
            max_intercept_error,
            abs(
                float(intercepts[class_idx])
                - float(row["intercept_logit"])
            ),
        )
    return max(max_contribution_error, max_intercept_error), len(rows)


def audit_top_rows(
    user_id: str,
    top_rows: pd.DataFrame,
    audited_top: pd.DataFrame,
) -> float:
    if top_rows.empty:
        raise RuntimeError(f"No fresh Top rows for case {user_id}")
    role = str(top_rows["role"].iloc[0])
    class_name = str(top_rows["class"].iloc[0])
    rows = audited_top[
        (audited_top["user_id"].astype(str) == user_id)
        & (audited_top["role"].astype(str) == role)
        & (audited_top["class"].astype(str) == class_name)
    ].copy()
    if rows.empty:
        raise RuntimeError(
            f"No audited Top rows for case {user_id}/{role}/{class_name}"
        )
    lookup = top_rows.set_index(["role", "class", "feature"])
    max_error = 0.0
    for _, row in rows.iterrows():
        key = (
            str(row["role"]),
            str(row["class"]),
            str(row["feature"]),
        )
        if key not in lookup.index:
            raise RuntimeError(f"Missing audited Top row in fresh data: {key}")
        fresh = lookup.loc[key]
        max_error = max(
            max_error,
            abs(
                float(fresh["contribution_logit"])
                - float(row["contribution_logit"])
            ),
        )
    return max_error


def find_holdout_row(
    predictions: pd.DataFrame,
    config: Dict[str, Any],
    tolerance: float = 1e-9,
) -> pd.Series:
    rows = predictions[
        (predictions["model"] == "EBM")
        & (predictions["user_id"].astype(str) == config["user_id"])
    ].copy()
    if rows.empty:
        raise RuntimeError(f"No holdout predictions for {config['user_id']}")
    target_probability = float(config["predicted_probability"])
    column = f"prob_{config['predicted_class']}"
    matched = rows[
        np.isclose(
            rows[column].to_numpy(dtype=float),
            target_probability,
            rtol=0.0,
            atol=tolerance,
        )
    ]
    if len(matched) != 1:
        raise RuntimeError(
            f"{config['user_id']}: expected one holdout row matching "
            f"{target_probability:.16g} at atol={tolerance}, got {len(matched)}"
        )
    row = matched.iloc[0]
    if str(row["y_true_label"]) != config["true_class"]:
        raise RuntimeError(f"{config['user_id']}: true class mismatch")
    if str(row["y_pred_label"]) != config["predicted_class"]:
        raise RuntimeError(f"{config['user_id']}: predicted class mismatch")
    return row


def build_panel_frame(
    user_id: str,
    role: str,
    class_name: str,
    class_idx: int,
    sample: Dict[str, np.ndarray],
    feature_names: Sequence[str],
    display_names: Dict[str, str],
    terminal_probability: float,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    contributions = [
        {
            "user_id": user_id,
            "panel_role": role,
            "class": class_name,
            "feature": feature_name,
            "feature_value": int(sample["feature_values"][idx]),
            "contribution_logit": float(sample["scores"][idx, class_idx]),
            "intercept_logit": float(sample["intercepts"][class_idx]),
        }
        for idx, feature_name in enumerate(feature_names)
    ]
    all_rows = pd.DataFrame(contributions)
    all_rows["abs_contribution"] = all_rows["contribution_logit"].abs()
    all_rows = all_rows.sort_values(
        ["abs_contribution", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)
    top_rows = all_rows.head(10).copy()
    rest = all_rows.iloc[10:].copy()
    rest_contribution = float(rest["contribution_logit"].sum())

    display_rows = top_rows[
        ["feature", "feature_value", "contribution_logit", "abs_contribution"]
    ].copy()
    display_rows.insert(0, "display_order", np.arange(1, 11))
    rest_display = pd.DataFrame(
        [
            {
                "display_order": 11,
                "feature": "其余特征合计",
                "feature_value": np.nan,
                "contribution_logit": rest_contribution,
                "abs_contribution": abs(rest_contribution),
            }
        ]
    )
    display_rows = pd.concat([display_rows, rest_display], ignore_index=True)

    # The waterfall accumulates from the smallest displayed contribution at
    # the bottom to the largest at the top. The 50 non-displayed terms enter
    # first through a single aggregate bar.
    cumulative = float(sample["intercepts"][class_idx])
    starts = np.zeros(len(display_rows), dtype=float)
    ends = np.zeros(len(display_rows), dtype=float)
    for row_idx in range(len(display_rows) - 1, -1, -1):
        starts[row_idx] = cumulative
        cumulative += float(display_rows.loc[row_idx, "contribution_logit"])
        ends[row_idx] = cumulative

    terminal_logit = float(cumulative)
    display_rows["intercept_logit"] = float(sample["intercepts"][class_idx])
    display_rows["cumulative_start"] = starts
    display_rows["cumulative_end"] = ends
    display_rows["terminal_logit"] = terminal_logit
    display_rows["terminal_probability"] = float(terminal_probability)
    display_rows["user_id"] = user_id
    display_rows["panel_role"] = role
    display_rows["class"] = class_name
    display_rows["display_name"] = [
        (
            f"{display_names.get(feature, feature)}"
            f"{'（缺失）' if int(value) == 0 else ''}"
            if not pd.isna(value)
            else "其余特征合计"
        )
        for feature, value in zip(
            display_rows["feature"],
            display_rows["feature_value"],
        )
    ]

    metadata = {
        "intercept_logit": float(sample["intercepts"][class_idx]),
        "terminal_logit": terminal_logit,
        "terminal_probability": float(terminal_probability),
        "rest_contribution": rest_contribution,
        "n_rest_features": int(len(rest)),
    }
    return display_rows, metadata


def draw_waterfall_panel(
    ax: Any,
    panel: pd.DataFrame,
    metadata: Dict[str, float],
    role_label: str,
    class_name: str,
    ylabel_size: float = 7.2,
) -> None:
    row_count = len(panel)
    y_positions = np.arange(row_count - 1, -1, -1, dtype=float)
    intercept = metadata["intercept_logit"]
    terminal_logit = metadata["terminal_logit"]

    ax.axvline(
        intercept,
        color=COLOR_CONNECTOR,
        linestyle=(0, (2, 3)),
        linewidth=0.8,
        zorder=1,
    )
    ax.axvline(
        terminal_logit,
        color=COLOR_CONNECTOR,
        linestyle=(0, (2, 3)),
        linewidth=0.8,
        zorder=1,
    )

    for y, (_, row) in zip(y_positions, panel.iterrows()):
        value = float(row["contribution_logit"])
        start = float(row["cumulative_start"])
        end = float(row["cumulative_end"])
        color = COLOR_POSITIVE if value >= 0 else COLOR_NEGATIVE
        ax.barh(
            y,
            end - start,
            left=start,
            height=0.68,
            color=color,
            edgecolor=color,
            linewidth=0.45,
            alpha=0.96,
            zorder=3,
        )
        ax.hlines(
            y,
            xmin=min(start, end),
            xmax=max(start, end),
            color=color,
            linewidth=0.45,
            alpha=0.55,
            zorder=4,
        )

    # Connect adjacent waterfall steps with a faint guide.
    ordered_y = y_positions[::-1]
    for idx in range(len(ordered_y) - 1):
        top_y = ordered_y[idx + 1]
        upper_end = float(panel.iloc[idx]["cumulative_end"])
        ax.vlines(
            upper_end,
            ordered_y[idx] + 0.35,
            top_y - 0.35,
            color=COLOR_CONNECTOR,
            linewidth=0.55,
            linestyles=(0, (2, 3)),
            alpha=0.70,
            zorder=2,
        )

    labels = panel["display_name"].tolist()
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=ylabel_size)
    ax.set_ylim(-1.35, row_count - 0.10)
    ax.set_xlabel("EBM 原生可加 logit 贡献", fontsize=8.0, labelpad=5)
    ax.set_title(
        f"{role_label}｜{class_name}    P={metadata['terminal_probability']:.6f}",
        loc="left",
        fontsize=10.0,
        fontweight="bold",
        pad=9,
    )
    ax.grid(axis="x", color=COLOR_GRID, linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#667078")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", labelsize=7.5, length=2.5)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    all_positions = np.concatenate(
        [
            panel["cumulative_start"].to_numpy(dtype=float),
            panel["cumulative_end"].to_numpy(dtype=float),
            np.asarray([intercept, terminal_logit]),
        ]
    )
    low = float(np.min(all_positions))
    high = float(np.max(all_positions))
    span = max(high - low, 1.0)
    ax.set_xlim(low - span * 0.12, high + span * 0.14)

    number_offset = span * 0.010
    for y, (_, row) in zip(y_positions, panel.iterrows()):
        value = float(row["contribution_logit"])
        end = float(row["cumulative_end"])
        text = f"{value:+.2f}"
        if value < 0:
            ax.annotate(
                text,
                xy=(end, y),
                xytext=(-3, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=7.2,
                color=COLOR_NEGATIVE,
                fontweight="bold",
                zorder=5,
            )
        else:
            ax.annotate(
                text,
                xy=(end + number_offset, y),
                ha="left",
                va="center",
                fontsize=7.2,
                color=COLOR_POSITIVE,
                fontweight="bold",
                zorder=5,
            )

    ax.text(
        intercept,
        -1.08,
        f"截距 {intercept:+.4f}",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#4B545C",
    )
    final_alignment = "right" if terminal_logit > 0 else "left"
    ax.text(
        terminal_logit,
        row_count - 0.18,
        f"终点 logit {terminal_logit:+.4f}",
        ha=final_alignment,
        va="bottom",
        fontsize=7.5,
        color="#4B545C",
    )


def create_case_figure(
    config: Dict[str, Any],
    panels: List[Dict[str, Any]],
    max_reconstruction_error: float,
) -> Tuple[Path, Path]:
    n_panels = len(panels)
    if n_panels == 1:
        fig = plt.figure(figsize=(6.5, 5.8), facecolor="white")
        grid = fig.add_gridspec(
            1,
            1,
            left=0.245,
            right=0.965,
            bottom=0.105,
            top=0.845,
        )
        axes = [fig.add_subplot(grid[0, 0])]
        ylabel_size = 7.4
    elif n_panels == 2:
        fig = plt.figure(figsize=(6.5, 9.5), facecolor="white")
        grid = fig.add_gridspec(
            2,
            1,
            left=0.245,
            right=0.965,
            bottom=0.075,
            top=0.865,
            hspace=0.43,
        )
        axes = [fig.add_subplot(grid[index, 0]) for index in range(2)]
        ylabel_size = 6.9
    else:
        raise RuntimeError(f"Unsupported panel count: {n_panels}")

    for ax, panel_data in zip(axes, panels):
        draw_waterfall_panel(
            ax,
            panel_data["rows"],
            panel_data["metadata"],
            "预测证型" if panel_data["role"] == "predicted" else "真实证型",
            panel_data["class_name"],
            ylabel_size=ylabel_size,
        )

    decision = ""
    if config["true_class"] != config["predicted_class"]:
        decision = "（误判）"
    fig.suptitle(
        f"病例 {config['user_id']}｜真实：{config['true_class']}｜"
        f"预测：{config['predicted_class']}{decision}",
        fontsize=11.2,
        fontweight="bold",
        y=0.972,
    )
    fig.text(
        0.5,
        0.024 if n_panels == 1 else 0.020,
        (
            "模型口径：EBM，k=60，全开发集重训    "
            f"概率重建最大绝对误差：{max_reconstruction_error:.3e}"
        ),
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#4B545C",
    )

    png_path = FIGURE_DIR / f"{config['stem']}.png"
    pdf_path = FIGURE_DIR / f"{config['stem']}.pdf"
    save_options = {
        "bbox_inches": "tight",
        "facecolor": "white",
        "pad_inches": 0.035,
        "metadata": {
            "Title": f"Case {config['user_id']} EBM native waterfall",
            "Creator": "43_ebm_native_waterfall_figures.py",
        },
    }
    fig.savefig(png_path, dpi=300, **save_options)
    fig.savefig(pdf_path, **save_options)
    plt.close(fig)
    return png_path, pdf_path


def validate_raster(path: Path) -> Dict[str, float]:
    with Image.open(path) as image:
        width_px, height_px = image.size
        dpi = image.info.get("dpi", (300.0, 300.0))
        dpi_x = float(dpi[0])
        dpi_y = float(dpi[1])
    width_cm = width_px / dpi_x * 2.54
    height_cm = height_px / dpi_y * 2.54
    if width_cm > 17.0:
        raise RuntimeError(
            f"{path.name}: width {width_cm:.3f} cm exceeds 17 cm"
        )
    if dpi_x < 299.5 or dpi_y < 299.5:
        raise RuntimeError(f"{path.name}: DPI is below 300 ({dpi})")
    return {
        "width_px": int(width_px),
        "height_px": int(height_px),
        "dpi_x": dpi_x,
        "dpi_y": dpi_y,
        "width_cm": width_cm,
        "height_cm": height_cm,
    }


def build_self_check_markdown(check: Dict[str, Any]) -> str:
    lines = [
        "# EBM 原生解释瀑布图自查表",
        "",
        "## 结论",
        "",
        f"- 总体状态：`{check['status']}`。",
        f"- 锁定工件 SHA256：`{check['artifact_sha256']}`。",
        "- 贡献值来自锁定工件的 `explain_local`；未使用 TreeSHAP、"
        "KernelSHAP 或任何近似重算。",
        (
            "- `interpret 0.7.8` 加载旧工件时 `predict_proba` 的"
            "六类归一化 link 未恢复，脚本使用其正类概率恢复同一 logit，"
            "再执行六类 softmax；贡献值与锁定 CSV 仍逐项一致。"
        ),
        "",
        "## 病例与数值闸门",
        "",
        "| 图 | 病例 | 面板 | 真实证型 | 预测证型 | 终点概率 | "
        "重建误差 | 留出表误差 | 全量贡献误差 | Top 8 审计误差 |",
        "|---|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for case in check["cases"]:
        for panel in case["panels"]:
            lines.append(
                f"| `{case['figure_stem']}` | {case['user_id']} | "
                f"{panel['role_label']} / {panel['class_name']} | "
                f"{case['true_class']} | {case['predicted_class']} | "
                f"{panel['terminal_probability']:.12f} | "
                f"{panel['probability_reconstruction_error']:.3e} | "
                f"{panel['holdout_probability_abs_error']:.3e} | "
                f"{panel['full_contribution_max_abs_error']:.3e} | "
                f"{panel['audited_top_max_abs_error']:.3e} |"
            )
    lines.extend(
        [
            "",
            "## 逐图 Top 10 核对",
            "",
        ]
    )
    for case in check["cases"]:
        lines.append(f"### {case['figure_stem']}")
        lines.append("")
        for panel in case["panels"]:
            lines.append(
                f"**{panel['role_label']}：{panel['class_name']}**"
            )
            lines.append("")
            lines.append("| 排名 | 特征 | 贡献 logit |")
            lines.append("|---:|---|---:|")
            for row in panel["top10"]:
                feature = row["display_label"]
                lines.append(
                    f"| {row['rank']} | {feature} | "
                    f"{row['contribution_logit']:+.16f} |"
                )
            lines.append("")
    lines.extend(
        [
            "## 输出检查",
            "",
            "| 文件 | 尺寸 (cm) | DPI | 检查 |",
            "|---|---:|---:|---|",
        ]
    )
    for output in check["figures"]:
        lines.append(
            f"| `{output['png']}` | "
            f"{output['raster']['width_cm']:.2f} × "
            f"{output['raster']['height_cm']:.2f} | "
            f"{output['raster']['dpi_x']:.0f} | 通过 |"
        )
    lines.extend(
        [
            "",
            "## 说明",
            "",
            "- 单面板图 19、20 的底部为截距，顶部为终点；"
            "Top 10 按绝对贡献降序自上而下排列。",
            "- 图 21 为上下双面板：上为预测证型热盛伤津，"
            "下为真实证型气阴两虚。",
            "- 每面板显示绝对贡献最大的 Top 10；其余 50 项合并为"
            "“其余特征合计”，以保证累计 logit 可精确还原终点。",
            "- 每图配套 CSV 含截面截距、逐项贡献、累计起点/终点、"
            "最终 logit 与终点概率。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    EXPLANATION_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    artifact = joblib.load(ARTIFACT_PATH)
    if artifact.get("model_name") != "EBM":
        raise RuntimeError("The locked artifact is not an EBM model")
    model = artifact["primary_model"]
    feature_names = list(artifact["feature_names"])
    class_order = list(artifact["class_order"])
    if len(feature_names) != 60 or len(class_order) != 6:
        raise RuntimeError("The locked artifact is not the expected 60x6 model")

    catalog = pd.read_csv(CATALOG_PATH, encoding="utf-8-sig")
    catalog = catalog[catalog["selected_in_final_model"].astype(bool)].copy()
    if set(catalog["feature"]) != set(feature_names):
        raise RuntimeError("The deployment catalog does not match artifact features")
    display_names = dict(
        zip(catalog["feature"], catalog["display_label"])
    )

    matrix = pd.read_csv(FEATURE_MATRIX_PATH, encoding="utf-8-sig")
    matrix["user_id"] = matrix["user_id"].astype(str)
    case_ids = [config["user_id"] for config in CASE_CONFIG]
    matrix_by_id = matrix.set_index("user_id")
    missing_cases = [user_id for user_id in case_ids if user_id not in matrix_by_id.index]
    if missing_cases:
        raise RuntimeError(f"Missing case feature rows: {missing_cases}")
    X = matrix_by_id.loc[case_ids, feature_names].to_numpy(dtype=np.int8)

    predictions = pd.read_csv(HOLDOUT_PREDICTIONS_PATH, encoding="utf-8-sig")
    predictions["user_id"] = predictions["user_id"].astype(str)
    holdout_rows = [
        find_holdout_row(predictions, config) for config in CASE_CONFIG
    ]

    full_audit = pd.read_csv(
        FULL_CONTRIBUTIONS_PATH,
        encoding="utf-8-sig",
    )
    full_audit["user_id"] = full_audit["user_id"].astype(str)
    audited_top = pd.read_csv(AUDITED_TOP_PATH, encoding="utf-8-sig")
    audited_top["user_id"] = audited_top["user_id"].astype(str)
    case_summary = pd.read_csv(CASE_SUMMARY_PATH, encoding="utf-8-sig")
    case_summary["user_id"] = case_summary["user_id"].astype(str)

    explanations = explain_cases(
        model,
        X,
        feature_names,
        X,
        class_order,
    )
    model_proba, proba_compatibility_note = model_probabilities(model, X)
    decision_scores = np.asarray(model.decision_function(X), dtype=float)
    if decision_scores.shape != (len(case_ids), len(class_order)):
        raise RuntimeError(
            f"Unexpected decision_function shape: {decision_scores.shape}"
        )

    all_top10_frames: List[pd.DataFrame] = []
    case_outputs: List[Dict[str, Any]] = []
    figure_checks: List[Dict[str, Any]] = []
    global_reconstruction_error = 0.0
    global_decision_error = 0.0
    global_full_contribution_error = 0.0
    global_top_error = 0.0
    global_holdout_error = 0.0

    for sample_idx, config in enumerate(CASE_CONFIG):
        sample = explanations[sample_idx]
        summary = case_summary[case_summary["user_id"] == config["user_id"]]
        if len(summary) != 1:
            raise RuntimeError(
                f"{config['user_id']}: expected one local case summary row"
            )
        summary_row = summary.iloc[0]
        if str(summary_row["true_class"]) != config["true_class"]:
            raise RuntimeError(f"{config['user_id']}: summary true class mismatch")
        if str(summary_row["predicted_class"]) != config["predicted_class"]:
            raise RuntimeError(
                f"{config['user_id']}: summary predicted class mismatch"
            )

        full_error, full_rows_checked = compare_with_full_audit(
            config["user_id"],
            sample["scores"],
            sample["intercepts"],
            feature_names,
            class_order,
            full_audit,
        )
        global_full_contribution_error = max(
            global_full_contribution_error,
            full_error,
        )

        reconstructed_logits = (
            sample["intercepts"] + sample["scores"].sum(axis=0)
        )
        reconstructed_proba = softmax(reconstructed_logits)
        decision_error = float(
            np.max(np.abs(reconstructed_logits - decision_scores[sample_idx]))
        )
        proba_error = float(
            np.max(np.abs(reconstructed_proba - model_proba[sample_idx]))
        )
        global_decision_error = max(global_decision_error, decision_error)
        global_reconstruction_error = max(
            global_reconstruction_error,
            proba_error,
        )
        if proba_error > 1e-6:
            raise RuntimeError(
                f"{config['user_id']}: probability reconstruction error "
                f"{proba_error} exceeds 1e-6"
            )

        holdout_row = holdout_rows[sample_idx]
        predicted_probability = float(
            holdout_row[f"prob_{config['predicted_class']}"]
        )
        true_probability = float(
            holdout_row[f"prob_{config['true_class']}"]
        )
        expected_predicted = float(config["predicted_probability"])
        expected_true = float(config["true_probability"])
        holdout_error = max(
            abs(predicted_probability - expected_predicted),
            abs(true_probability - expected_true),
        )
        global_holdout_error = max(global_holdout_error, holdout_error)
        if holdout_error > 1e-9:
            raise RuntimeError(
                f"{config['user_id']}: holdout probability mismatch "
                f"{holdout_error} exceeds 1e-9"
            )

        roles: List[Tuple[str, str, float]] = [
            (
                "predicted",
                config["predicted_class"],
                predicted_probability,
            )
        ]
        if config["true_class"] != config["predicted_class"]:
            roles.append(
                (
                    "true",
                    config["true_class"],
                    true_probability,
                )
            )

        panel_payloads: List[Dict[str, Any]] = []
        panel_checks: List[Dict[str, Any]] = []
        source_frames: List[pd.DataFrame] = []
        csv_path = EXPLANATION_DIR / f"{config['stem']}_source.csv"
        for role, class_name, terminal_probability in roles:
            class_idx = class_order.index(class_name)
            panel_rows, metadata = build_panel_frame(
                config["user_id"],
                role,
                class_name,
                class_idx,
                sample,
                feature_names,
                display_names,
                terminal_probability,
            )
            terminal_logit_error = abs(
                metadata["terminal_logit"]
                - float(decision_scores[sample_idx, class_idx])
            )
            if terminal_logit_error > 1e-10:
                raise RuntimeError(
                    f"{config['user_id']}/{role}/{class_name}: terminal "
                    f"logit mismatch {terminal_logit_error}"
                )
            if abs(metadata["terminal_probability"] - reconstructed_proba[class_idx]) > 1e-12:
                raise RuntimeError(
                    f"{config['user_id']}/{role}/{class_name}: terminal "
                    "probability mismatch"
                )

            top_for_audit, _ = build_panel_frame(
                config["user_id"],
                role,
                class_name,
                class_idx,
                sample,
                feature_names,
                display_names,
                float(reconstructed_proba[class_idx]),
            )
            top_for_audit = top_for_audit[
                top_for_audit["feature"] != "其余特征合计"
            ].copy()
            top_for_audit["rank_within_role"] = top_for_audit[
                "display_order"
            ].astype(int)
            top_for_audit["user_id"] = config["user_id"]
            top_for_audit["y_true"] = config["true_class"]
            top_for_audit["y_pred"] = config["predicted_class"]
            top_for_audit["role"] = role
            top_for_audit["class"] = class_name
            all_top10_frames.append(top_for_audit)

            audit_error = audit_top_rows(
                config["user_id"],
                top_for_audit,
                audited_top,
            )
            global_top_error = max(global_top_error, audit_error)

            source_rows = panel_rows.copy()
            source_rows["row_type"] = "feature_contribution"
            source_rows.loc[
                source_rows["feature"] == "其余特征合计",
                "row_type",
            ] = "remaining_aggregate"
            source_rows["rank_within_panel"] = source_rows["display_order"]
            source_rows["contribution_abs_logit"] = source_rows[
                "contribution_logit"
            ].abs()
            source_rows["endpoint_probability"] = terminal_probability
            source_frames.append(source_rows)

            panel_payloads.append(
                {
                    "role": role,
                    "class_name": class_name,
                    "rows": panel_rows,
                    "metadata": metadata,
                }
            )
            top10 = []
            for row in panel_rows.head(10).itertuples(index=False):
                top10.append(
                    {
                        "rank": int(row.display_order),
                        "feature": str(row.feature),
                        "display_label": str(row.display_name),
                        "feature_value": int(row.feature_value),
                        "contribution_logit": float(row.contribution_logit),
                    }
                )
            panel_checks.append(
                {
                    "role": role,
                    "role_label": (
                        "预测证型" if role == "predicted" else "真实证型"
                    ),
                    "class_name": class_name,
                    "intercept_logit": metadata["intercept_logit"],
                    "terminal_logit": metadata["terminal_logit"],
                    "terminal_probability": metadata["terminal_probability"],
                    "remaining_contribution": metadata["rest_contribution"],
                    "n_remaining_features": metadata["n_rest_features"],
                    "probability_reconstruction_error": proba_error,
                    "decision_function_logit_max_abs_error": decision_error,
                    "holdout_probability_abs_error": holdout_error,
                    "full_contribution_max_abs_error": full_error,
                    "full_contribution_rows_checked": full_rows_checked,
                    "audited_top_max_abs_error": audit_error,
                    "top10": top10,
                    "source_csv": str(csv_path.relative_to(ROOT)),
                }
            )

        pd.concat(source_frames, ignore_index=True).to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        png_path, pdf_path = create_case_figure(
            config,
            panel_payloads,
            proba_error,
        )
        if not png_path.is_file() or not pdf_path.is_file():
            raise RuntimeError(f"{config['user_id']}: figure output missing")
        raster = validate_raster(png_path)
        figure_checks.append(
            {
                "user_id": config["user_id"],
                "png": str(png_path.relative_to(ROOT)),
                "pdf": str(pdf_path.relative_to(ROOT)),
                "raster": raster,
                "pdf_bytes": pdf_path.stat().st_size,
            }
        )
        case_outputs.append(
            {
                "user_id": config["user_id"],
                "true_class": config["true_class"],
                "predicted_class": config["predicted_class"],
                "figure_stem": config["stem"],
                "png": str(png_path.relative_to(ROOT)),
                "pdf": str(pdf_path.relative_to(ROOT)),
                "panels": panel_checks,
            }
        )

    top10_table = pd.concat(all_top10_frames, ignore_index=True)
    top10_path = EXPLANATION_DIR / "local_case_top10_contributions.csv"
    top10_table.to_csv(top10_path, index=False, encoding="utf-8-sig")

    audit_checks = {
        "top8_rows_in_audited_table": int(len(audited_top)),
        "top10_rows_in_fresh_table": int(len(top10_table)),
        "top8_max_abs_difference": float(global_top_error),
        "top8_tolerance": 1e-12,
        "top8_passed": bool(global_top_error <= 1e-12),
        "top10_source": str(top10_path.relative_to(ROOT)),
        "note": (
            "local_case_top_contributions.csv contains Top 8 per panel. "
            "All of its rows were matched exactly; Top 9-10 come from the "
            "locked explain_local output saved in "
            "local_case_top10_contributions.csv."
        ),
    }
    if not audit_checks["top8_passed"]:
        raise RuntimeError(
            f"Audited Top 8 mismatch: {global_top_error}"
        )

    environment = {
        "python": platform.python_version(),
        "executable": str(Path(sys.executable)),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "interpret": getattr(__import__("interpret"), "__version__", "unknown"),
        "predict_proba_compatibility_note": proba_compatibility_note,
    }
    check = {
        "status": "passed",
        "artifact": str(ARTIFACT_PATH.relative_to(ROOT)),
        "artifact_sha256": sha256_file(ARTIFACT_PATH),
        "artifact_model_name": artifact.get("model_name"),
        "feature_count": len(feature_names),
        "class_count": len(class_order),
        "feature_catalog": str(CATALOG_PATH.relative_to(ROOT)),
        "explanation_method": "EBM explain_local native additive contributions",
        "forbidden_methods_used": {
            "TreeSHAP": False,
            "KernelSHAP": False,
            "approximate_recalculation": False,
        },
        "max_probability_reconstruction_error": global_reconstruction_error,
        "max_decision_function_logit_error": global_decision_error,
        "max_full_contribution_error": global_full_contribution_error,
        "max_holdout_probability_error": global_holdout_error,
        "max_audited_top_error": global_top_error,
        "probability_tolerance": 1e-6,
        "holdout_probability_tolerance": 1e-9,
        "audit_checks": audit_checks,
        "environment": environment,
        "figures": figure_checks,
        "cases": case_outputs,
    }

    json_path = EXPLANATION_DIR / "ebm_waterfall_self_check.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(check, handle, ensure_ascii=False, indent=2)
    markdown_path = EXPLANATION_DIR / "ebm_waterfall_自查表.md"
    markdown_path.write_text(
        build_self_check_markdown(check),
        encoding="utf-8",
    )

    print("EBM NATIVE WATERFALL FIGURES SUCCESS")
    for figure in figure_checks:
        print(
            f"{figure['user_id']}: {figure['png']} "
            f"({figure['raster']['width_cm']:.2f} cm, "
            f"{figure['raster']['dpi_x']:.0f} dpi)"
        )
    print(
        "max probability reconstruction error:",
        f"{global_reconstruction_error:.3e}",
    )
    print("max full contribution error:", f"{global_full_contribution_error:.3e}")
    print("max audited Top 8 error:", f"{global_top_error:.3e}")
    print("self-check:", markdown_path)


if __name__ == "__main__":
    main()
