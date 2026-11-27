# -*- coding: utf-8 -*-
"""Generate data overview figures for the final 6-class dataset."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager


OUT_DIR = os.path.join("experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot_class_distribution(df):
    dist = (
        df["syndrome_guideline"]
        .value_counts()
        .reindex(["气阴两虚", "痰热互结", "肝肾阴虚", "热盛伤津", "肝胃郁热", "阴阳两虚"])
    )
    total = int(dist.sum())
    colors = ["#2F6F8F", "#C26B4A", "#5F8F56", "#B08A2E", "#7D6B9E", "#9E5A6B"]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
    bars = ax.bar(dist.index, dist.values, color=colors, width=0.62)
    for bar, (cls, count) in zip(bars, dist.items()):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 14,
            f"{count}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, max(dist.values) * 1.22)
    ax.set_ylabel("样本量")
    ax.set_title(f"六类主要证型样本分布（n={total}）", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_class_distribution.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_feature_heatmap(df, features):
    order = [
        "气阴两虚",
        "痰热互结",
        "肝肾阴虚",
        "热盛伤津",
        "肝胃郁热",
        "阴阳两虚",
    ]
    prev = df.groupby("syndrome_guideline")[features].mean().reindex(order).T

    fig, ax = plt.subplots(figsize=(9.5, 7.2), dpi=300)
    im = ax.imshow(prev.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features)
    for row in range(prev.shape[0]):
        for col in range(prev.shape[1]):
            value = prev.iloc[row, col]
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="#1F2A36" if value < 0.55 else "white",
            )
    ax.set_xlabel("证型")
    ax.set_ylabel("四诊特征")
    ax.set_title("六类证型的核心四诊特征分布", fontsize=14)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("特征出现比例")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_feature_heatmap.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_cjk_font()

    df = pd.read_csv(
        os.path.join(OUT_DIR, "dataset_final_6class.csv"),
        encoding="utf-8-sig",
    )
    spec = pd.read_csv(
        os.path.join(OUT_DIR, "feature_selection_core.csv"),
        encoding="utf-8-sig",
    )
    features = spec["feature"].tolist()

    plot_class_distribution(df)
    plot_feature_heatmap(df, features)


if __name__ == "__main__":
    main()
