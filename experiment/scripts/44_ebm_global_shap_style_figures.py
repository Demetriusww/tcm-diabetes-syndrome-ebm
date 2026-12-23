# -*- coding: utf-8 -*-
"""Draw optional global EBM explanation figures from audited contributions."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "outputs" / "revision" / "01_主模型_EBM"
EXPLANATION_DIR = ROOT / "outputs" / "revision" / "04_EBM原生解释"
FIGURE_DIR = ROOT / "outputs" / "revision" / "07_论文用图表"

ARTIFACT_PATH = MODEL_DIR / "ebm_revision_artifact.joblib"
CATALOG_PATH = MODEL_DIR / "deployment_feature_catalog_60.csv"
LOCAL_PATH = MODEL_DIR / "ebm_native_local_contributions_holdout.csv"
GLOBAL_PATH = MODEL_DIR / "ebm_native_global_explanations.csv"

COLOR_VALUE_0 = "#E6A23C"
COLOR_VALUE_1 = "#2A9D8F"
COLOR_ZERO = "#505A63"
COLOR_GRID = "#D9DEE3"
COLOR_TEXT = "#22272B"


def setup_style() -> None:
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


def save_figure(fig: plt.Figure, stem: str) -> Dict[str, Any]:
    png_path = FIGURE_DIR / f"{stem}.png"
    pdf_path = FIGURE_DIR / f"{stem}.pdf"
    options = {
        "bbox_inches": "tight",
        "facecolor": "white",
        "pad_inches": 0.035,
        "metadata": {
            "Title": stem,
            "Creator": "44_ebm_global_shap_style_figures.py",
        },
    }
    fig.savefig(png_path, dpi=300, **options)
    fig.savefig(pdf_path, **options)
    plt.close(fig)
    return {
        "png": str(png_path.relative_to(ROOT)),
        "pdf": str(pdf_path.relative_to(ROOT)),
        "raster": validate_raster(png_path),
        "pdf_bytes": pdf_path.stat().st_size,
    }


def draw_beeswarm(
    local: pd.DataFrame,
    global_importance: pd.DataFrame,
    display_names: Dict[str, str],
) -> Dict[str, Any]:
    top20 = global_importance.head(20).copy()
    features = top20["feature"].tolist()
    predicted_class_rows = local[
        local["class"].astype(str) == local["y_pred"].astype(str)
    ].copy()
    if len(predicted_class_rows) != local["user_id"].nunique() * 60:
        raise RuntimeError(
            "Predicted-class local contribution slice is incomplete"
        )

    source = predicted_class_rows[
        predicted_class_rows["feature"].isin(features)
    ].copy()
    source = source.merge(
        top20[["feature", "native_explain_global_score", "rank"]],
        on="feature",
        how="left",
        validate="many_to_one",
    )
    source["display_label"] = source["feature"].map(display_names)
    expected_rows = len(features) * local["user_id"].nunique()
    if len(source) != expected_rows:
        raise RuntimeError(
            f"B1 expected {expected_rows} rows, got {len(source)}"
        )
    if set(source["feature_value"].astype(int).unique()) - {0, 1}:
        raise RuntimeError("B1 feature values are not strictly binary")

    source = source.sort_values(
        ["rank", "feature_value", "contribution_logit", "user_id"]
    ).reset_index(drop=True)
    source["panel"] = "B1_global_beeswarm"
    source_path = EXPLANATION_DIR / "figure_22_global_beeswarm_source.csv"
    source.to_csv(source_path, index=False, encoding="utf-8-sig")

    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(6.5, 6.5), facecolor="white")
    fig.subplots_adjust(left=0.29, right=0.975, bottom=0.12, top=0.90)

    rank_to_y = {
        rank: len(features) - rank
        for rank in range(1, len(features) + 1)
    }
    for rank in range(1, len(features) + 1):
        group = source[source["rank"] == rank]
        y_center = rank_to_y[rank]
        jitter = rng.normal(0.0, 0.075, len(group))
        for value, color in ((0, COLOR_VALUE_0), (1, COLOR_VALUE_1)):
            mask = group["feature_value"].astype(int).to_numpy() == value
            if not np.any(mask):
                continue
            ax.scatter(
                group.loc[mask, "contribution_logit"],
                y_center + jitter[mask],
                s=14,
                c=color,
                alpha=0.62,
                edgecolors="none",
                zorder=3,
            )

    ax.axvline(
        0.0,
        color=COLOR_ZERO,
        linewidth=0.9,
        linestyle=(0, (2, 3)),
        zorder=1,
    )
    y_ticks = [rank_to_y[rank] for rank in range(1, len(features) + 1)]
    y_labels = [
        display_names.get(top20.iloc[rank - 1]["feature"])
        for rank in range(1, len(features) + 1)
    ]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8.0)
    ax.set_ylim(-0.8, len(features) - 0.2)
    ax.set_xlabel("EBM 原生可加 logit 贡献", fontsize=8.5, labelpad=6)
    ax.set_title(
        "留出集前 20 项特征的逐样本贡献分布",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", color=COLOR_GRID, linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", labelsize=8.0, length=2.5)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_VALUE_0,
            markeredgecolor="none",
            markersize=5,
            label="取值 0",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_VALUE_1,
            markeredgecolor="none",
            markersize=5,
            label="取值 1",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        frameon=False,
        fontsize=8.0,
        ncol=2,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    fig.text(
        0.5,
        0.025,
        "214 例留出集；每例取预测证型的原生贡献",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#4B545C",
    )
    output = save_figure(fig, "figure_22_global_beeswarm_top20")
    output.update(
        {
            "source_csv": str(source_path.relative_to(ROOT)),
            "rows": len(source),
            "features": len(features),
            "samples": int(local["user_id"].nunique()),
            "features_ordered_by_global_importance": features,
        }
    )
    return output


def draw_per_class_heatmap(
    local: pd.DataFrame,
    global_importance: pd.DataFrame,
    class_order: List[str],
    display_names: Dict[str, str],
) -> Dict[str, Any]:
    features = global_importance.head(15)["feature"].tolist()
    subset = local[local["feature"].isin(features)].copy()
    subset["abs_contribution"] = subset["contribution_logit"].abs()
    means = (
        subset.groupby(["feature", "class"], as_index=False)["abs_contribution"]
        .mean()
        .rename(columns={"abs_contribution": "mean_abs_contribution_logit"})
    )
    expected_cells = len(features) * len(class_order)
    if len(means) != expected_cells:
        raise RuntimeError(
            f"B2 expected {expected_cells} cells, got {len(means)}"
        )

    rank_map = {
        str(row["feature"]): int(row["rank"])
        for _, row in global_importance.iterrows()
    }
    means["global_rank"] = means["feature"].map(rank_map)
    means["display_label"] = means["feature"].map(display_names)
    means["panel"] = "B2_per_class_global"
    means = means.sort_values(
        ["global_rank", "class"],
        key=lambda series: (
            series.map({name: idx for idx, name in enumerate(class_order)})
            if series.name == "class"
            else series
        ),
    ).reset_index(drop=True)
    source_path = EXPLANATION_DIR / "figure_23_per_class_global_source.csv"
    means.to_csv(source_path, index=False, encoding="utf-8-sig")

    values = (
        means.pivot(
            index="feature",
            columns="class",
            values="mean_abs_contribution_logit",
        )
        .reindex(index=features, columns=class_order)
        .to_numpy(dtype=float)
    )
    if np.isnan(values).any():
        raise RuntimeError("B2 heatmap contains missing cells")

    fig, ax = plt.subplots(figsize=(6.5, 5.5), facecolor="white")
    fig.subplots_adjust(left=0.25, right=0.89, bottom=0.17, top=0.88)
    image = ax.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap="YlOrRd",
        norm=Normalize(vmin=0.0, vmax=float(np.max(values))),
    )
    ax.set_xticks(np.arange(len(class_order)))
    ax.set_xticklabels(class_order, fontsize=8.0)
    ax.set_yticks(np.arange(len(features)))
    ax.set_yticklabels(
        [display_names.get(feature, feature) for feature in features],
        fontsize=8.0,
    )
    ax.set_xlabel("证型", fontsize=8.5, labelpad=6)
    ax.set_ylabel("")
    ax.set_title(
        "前 15 项特征在六类证型上的平均绝对贡献",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, len(class_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(features), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)

    threshold = float(np.max(values)) * 0.55
    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            value = values[row_idx, col_idx]
            ax.text(
                col_idx,
                row_idx,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color="white" if value > threshold else COLOR_TEXT,
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    colorbar.set_label("平均 |贡献|（logit）", fontsize=8.0)
    colorbar.ax.tick_params(labelsize=7.2, length=2.5)
    fig.text(
        0.5,
        0.035,
        "留出集 214 例；按 6 个证型分别计算平均绝对贡献",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#4B545C",
    )
    output = save_figure(fig, "figure_23_per_class_global_top15")
    output.update(
        {
            "source_csv": str(source_path.relative_to(ROOT)),
            "rows": len(means),
            "features": len(features),
            "classes": len(class_order),
            "features_ordered_by_global_importance": features,
        }
    )
    return output


def build_markdown(check: Dict[str, Any]) -> str:
    lines = [
        "# EBM 全局解释补充图自查表",
        "",
        "## 结论",
        "",
        f"- 总体状态：`{check['status']}`。",
        f"- 锁定工件 SHA256：`{check['artifact_sha256']}`。",
        "- 数据来自留出集 EBM 原生局部可加贡献；"
        "未使用 TreeSHAP、KernelSHAP 或近似重算。",
        (
            f"- 留出集规模：`{check['n_samples']}` 例、"
            f"`{check['n_classes']}` 个证型、"
            f"`{check['n_features']}` 项特征，共 "
            f"`{check['n_contribution_rows']}` 条贡献记录。"
        ),
        "",
        "## 图 22：逐样本贡献分布",
        "",
        "- 取留出集每例的预测证型原生贡献。",
        f"- 特征：全局重要性前 `{check['figure_22']['features']}` 项。",
        f"- 数据点：`{check['figure_22']['rows']}` 个，"
        f"等于 `{check['n_samples']} × "
        f"{check['figure_22']['features']}`。",
        "- 颜色严格按二值特征取值 `0/1` 区分，不使用连续渐变。",
        f"- 源数据：`{check['figure_22']['source_csv']}`。",
        "",
        "## 图 23：逐类平均绝对贡献",
        "",
        f"- 特征：全局重要性前 `{check['figure_23']['features']}` 项。",
        f"- 热图单元：`{check['figure_23']['rows']}` 个，"
        f"等于 `{check['figure_23']['features']} × "
        f"{check['figure_23']['classes']}`。",
        "- 每个单元为对应证型下全部 214 例的平均绝对贡献。",
        f"- 源数据：`{check['figure_23']['source_csv']}`。",
        "",
        "## 输出检查",
        "",
        "| 文件 | 尺寸 (cm) | DPI | 检查 |",
        "|---|---:|---:|---|",
    ]
    for output in (check["figure_22"], check["figure_23"]):
        raster = output["raster"]
        lines.append(
            f"| `{output['png']}` | "
            f"{raster['width_cm']:.2f} × {raster['height_cm']:.2f} | "
            f"{raster['dpi_x']:.0f} | 通过 |"
        )
    lines.extend(
        [
            "",
            "## 说明",
            "",
            "- 图 22 是全局 beeswarm 的论文版："
            "横轴为贡献 logit，纵向抖动仅用于展示分布密度。",
            "- 图 23 使用热图呈现六类证型间的贡献差异；"
            "所有数值均来自锁定工件的原生 EBM 贡献。",
            "- 两张图属于需求单中的可选图 B，"
            "不替换图 A 的病例瀑布图。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    EXPLANATION_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    artifact = joblib.load(ARTIFACT_PATH)
    if artifact.get("model_name") != "EBM":
        raise RuntimeError("The locked artifact is not an EBM model")
    class_order = list(artifact["class_order"])
    artifact_features = list(artifact["feature_names"])

    catalog = pd.read_csv(CATALOG_PATH, encoding="utf-8-sig")
    catalog = catalog[catalog["selected_in_final_model"].astype(bool)].copy()
    if set(catalog["feature"]) != set(artifact_features):
        raise RuntimeError("Feature catalog does not match the locked artifact")
    display_names = dict(zip(catalog["feature"], catalog["display_label"]))

    local = pd.read_csv(LOCAL_PATH, encoding="utf-8-sig")
    local["user_id"] = local["user_id"].astype(str)
    global_importance = pd.read_csv(GLOBAL_PATH, encoding="utf-8-sig")
    global_importance = global_importance.sort_values(
        "rank",
        ascending=True,
    ).reset_index(drop=True)
    if set(global_importance["feature"]) != set(artifact_features):
        raise RuntimeError("Global importance table feature set is inconsistent")
    if local["user_id"].nunique() != 214:
        raise RuntimeError("Expected 214 holdout samples")
    if local["class"].nunique() != 6 or local["feature"].nunique() != 60:
        raise RuntimeError("Expected 6 classes and 60 features")
    expected_rows = 214 * 6 * 60
    if len(local) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} local contribution rows, got {len(local)}"
        )

    figure_22 = draw_beeswarm(
        local,
        global_importance,
        display_names,
    )
    figure_23 = draw_per_class_heatmap(
        local,
        global_importance,
        class_order,
        display_names,
    )

    check = {
        "status": "passed",
        "artifact": str(ARTIFACT_PATH.relative_to(ROOT)),
        "artifact_sha256": sha256_file(ARTIFACT_PATH),
        "explanation_source": "EBM native local additive contributions",
        "forbidden_methods_used": {
            "TreeSHAP": False,
            "KernelSHAP": False,
            "approximate_recalculation": False,
        },
        "n_samples": int(local["user_id"].nunique()),
        "n_classes": int(local["class"].nunique()),
        "n_features": int(local["feature"].nunique()),
        "n_contribution_rows": int(len(local)),
        "class_order": class_order,
        "figure_22": figure_22,
        "figure_23": figure_23,
        "environment": {
            "python": platform.python_version(),
            "executable": str(Path(sys.executable)),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "interpret": getattr(
                __import__("interpret"),
                "__version__",
                "unknown",
            ),
        },
    }
    json_path = EXPLANATION_DIR / "ebm_global_figures_self_check.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(check, handle, ensure_ascii=False, indent=2)
    markdown_path = EXPLANATION_DIR / "ebm_global_图_自查表.md"
    markdown_path.write_text(build_markdown(check), encoding="utf-8")

    print("EBM GLOBAL EXPLANATION FIGURES SUCCESS")
    for name, output in (("figure_22", figure_22), ("figure_23", figure_23)):
        print(
            f"{name}: {output['png']} "
            f"({output['raster']['width_cm']:.2f} cm, "
            f"{output['raster']['dpi_x']:.0f} dpi)"
        )
    print("self-check:", markdown_path)


if __name__ == "__main__":
    main()
