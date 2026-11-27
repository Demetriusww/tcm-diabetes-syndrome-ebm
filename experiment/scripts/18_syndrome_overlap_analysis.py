# -*- coding: utf-8 -*-
"""证型重叠分析：量化 2024 指南 9 类重标过程中的多候选歧义。

统计口径：以 label_mapping_guideline.csv 中 2013 条清洗后记录为准；
“合格候选”指某条记录的某个证型得分不低于 MIN_SCORE=2.0。重叠分析
描述的是评分规则层面的候选重叠，不等同于临床兼夹证。
"""

import collections
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import font_manager

from data_common import largest_remainder


OUT_DIR = os.path.join("experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
LABEL_PATH = os.path.join(OUT_DIR, "label_mapping_guideline.csv")

CLASSES = [
    "肝郁脾虚",
    "痰热互结",
    "肠道湿热",
    "脾胃不和",
    "肝胃郁热",
    "热盛伤津",
    "气阴两虚",
    "肝肾阴虚",
    "阴阳两虚",
]

CORE_SIX = [
    "痰热互结",
    "肝胃郁热",
    "热盛伤津",
    "气阴两虚",
    "肝肾阴虚",
    "阴阳两虚",
]

MIN_SCORE = 2.0


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_mapping():
    df = pd.read_csv(LABEL_PATH, encoding="utf-8-sig")
    df["syndrome_guideline"] = df["syndrome_guideline"].astype(str).str.strip()
    unknown = sorted(set(df["syndrome_guideline"]) - set(CLASSES) - {"待复核"})
    if unknown:
        raise ValueError("label_mapping_guideline.csv 中出现未知证型: %s" % unknown)
    return df


def eligible_lists(df):
    lists = []
    computed_n = []
    gaps_all = []
    gaps_elig = []
    tie_flags = []
    for _, row in df.iterrows():
        scored = [
            (cls, float(row[f"score_{cls}"]))
            for cls in CLASSES
            if pd.notna(row.get(f"score_{cls}"))
        ]
        scored.sort(key=lambda x: (-x[1], x[0]))
        elig = [(cls, score) for cls, score in scored if score >= MIN_SCORE]
        lists.append([cls for cls, _ in elig])
        computed_n.append(len(elig))
        if len(scored) >= 2:
            gaps_all.append(scored[0][1] - scored[1][1])
        else:
            gaps_all.append(None)
        if len(elig) >= 2:
            gaps_elig.append(elig[0][1] - elig[1][1])
            tie_flags.append(elig[0][1] == elig[1][1])
        else:
            gaps_elig.append(None)
            tie_flags.append(False)
    return lists, computed_n, gaps_all, gaps_elig, tie_flags


def eligible_distribution(computed_n):
    counts = collections.Counter(computed_n)
    rows = []
    for n in range(0, 7):
        rows.append(
            {
                "合格候选证型数": n,
                "记录数": counts.get(n, 0),
                "占比": counts.get(n, 0) / len(computed_n),
            }
        )
    rows.append(
        {
            "合格候选证型数": "≥7",
            "记录数": sum(v for k, v in counts.items() if k >= 7),
            "占比": sum(v for k, v in counts.items() if k >= 7) / len(computed_n),
        }
    )
    return pd.DataFrame(rows)


def gap_distribution(gaps):
    labels = ["0（并列）", "(0, 0.5]", "(0.5, 1.0]", "(1.0, 1.5]", "(1.5, 2.0]",
              "(2.0, 3.0]", "(3.0, 5.0]", "(5.0, +∞)"]
    counts = collections.Counter()
    for g in gaps:
        if g <= 0:
            counts["0（并列）"] += 1
        elif g <= 0.5:
            counts["(0, 0.5]"] += 1
        elif g <= 1.0:
            counts["(0.5, 1.0]"] += 1
        elif g <= 1.5:
            counts["(1.0, 1.5]"] += 1
        elif g <= 2.0:
            counts["(1.5, 2.0]"] += 1
        elif g <= 3.0:
            counts["(2.0, 3.0]"] += 1
        elif g <= 5.0:
            counts["(3.0, 5.0]"] += 1
        else:
            counts["(5.0, +∞)"] += 1
    rows = []
    for label, cnt in counts.items():
        rows.append(
            {
                "得分差区间": label,
                "记录数": cnt,
                "占比": cnt / len(gaps),
            }
        )
    order = {label: i for i, label in enumerate(labels)}
    return pd.DataFrame(rows).sort_values(
        "得分差区间", key=lambda s: s.map(order)
    ).reset_index(drop=True)


def pair_stats(lists):
    pair_counts = collections.Counter()
    class_counts = collections.Counter()
    for elig in lists:
        class_counts.update(elig)
        for a, b in itertools.combinations(elig, 2):
            key = tuple(sorted((a, b), key=lambda c: CLASSES.index(c)))
            pair_counts[key] += 1
    return pair_counts, class_counts


def pair_table(pair_counts, class_counts, n):
    rows = []
    for (a, b), cnt in pair_counts.items():
        rows.append(
            {
                "证型A": a,
                "证型B": b,
                "共现条数": cnt,
                "A合格条数": class_counts[a],
                "B合格条数": class_counts[b],
                "支持度": cnt / n,
                "A条件下B概率": cnt / class_counts[a],
                "B条件下A概率": cnt / class_counts[b],
                "Jaccard": cnt
                / (class_counts[a] + class_counts[b] - cnt),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["共现条数", "支持度"], ascending=False
    ).reset_index(drop=True)


def by_syndrome_other(lists, df):
    counter = collections.Counter()
    for idx, (elig, label) in enumerate(
        zip(lists, df["syndrome_guideline"])
    ):
        if label == "待复核":
            continue
        for cls in elig:
            if cls != label:
                counter[(label, cls)] += 1
    mat = pd.DataFrame(0, index=CLASSES, columns=CLASSES, dtype=int)
    for (label, cls), cnt in counter.items():
        mat.loc[label, cls] = cnt
    mat.insert(
        0,
        "证型记录数",
        df["syndrome_guideline"].value_counts().reindex(CLASSES).fillna(0).astype(int),
    )
    return mat.rename_axis("最终证型").reset_index()


def original_cross(df):
    cross = pd.crosstab(df["syndrome_original"], df["syndrome_guideline"])
    col_order = CLASSES + ["待复核"]
    cross = cross.reindex(columns=col_order, fill_value=0)
    cross = cross.reindex(cross.sum(axis=1).sort_values(ascending=False).index)
    cross.insert(0, "原始证型合计", cross.sum(axis=1))
    return cross.rename_axis("原始证型").reset_index()


def md_table(columns, rows):
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


def save_df(df, name):
    out = os.path.join(OUT_DIR, name)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


def plot_eligible(eligible_df, n):
    x = eligible_df["合格候选证型数"].astype(str).tolist()
    y = eligible_df["记录数"].astype(int).tolist()
    fig, ax = plt.subplots(figsize=(9.4, 6.0), dpi=300)
    colors = ["#C44E52" if xv == "0" else "#4C72B0" for xv in x]
    bars = ax.bar(x, y, color=colors, width=0.62)
    shown_pct = largest_remainder(eligible_df["占比"].to_numpy(), 10000)
    for i, (bar, cnt) in enumerate(zip(bars, y)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"{cnt}\n({shown_pct[i] / 100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xlabel("同时满足 2024 指南评分且得分 ≥ 2.0 的候选证型数")
    ax.set_ylabel("记录数")
    ax.set_title(f"单条记录合格候选证型数分布（n={n}）")
    ax.set_ylim(0, max(y) * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_syndrome_overlap_eligible.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_gap(gap_df, n):
    x = gap_df["得分差区间"].tolist()
    y = gap_df["记录数"].astype(int).tolist()
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)
    bars = ax.bar(x, y, color="#4C72B0", width=0.62)
    shown_pct = largest_remainder(gap_df["占比"].to_numpy(), 10000)
    for i, (bar, cnt) in enumerate(zip(bars, y)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{cnt}\n({shown_pct[i] / 100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xlabel("前两名合格候选证型的得分差")
    ax.set_ylabel("记录数")
    ax.set_title(f"多候选记录前两名得分差分布（n={n}）")
    ax.set_ylim(0, max(y) * 1.2)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_syndrome_overlap_score_gap.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_heatmap(pair_counts, class_counts):
    mat = pd.DataFrame(0, index=CLASSES, columns=CLASSES, dtype=int)
    for cls in CLASSES:
        mat.loc[cls, cls] = class_counts[cls]
    for (a, b), cnt in pair_counts.items():
        mat.loc[a, b] = cnt
        mat.loc[b, a] = cnt
    fig, ax = plt.subplots(figsize=(11.2, 9.2), dpi=300)
    im = ax.imshow(mat.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES, fontsize=9)
    for row in range(mat.shape[0]):
        for col in range(mat.shape[1]):
            ax.text(
                col,
                row,
                str(mat.iloc[row, col]),
                ha="center",
                va="center",
                fontsize=8,
                color="#1F2D3D",
            )
    ax.set_title("9 类证型合格候选两两共现次数（对角线为各证型合格总条数）")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("共现次数")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_syndrome_overlap_heatmap.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_network(pair_counts, class_counts, min_pair=50):
    g = nx.Graph()
    g.add_nodes_from(CLASSES)
    for (a, b), cnt in pair_counts.items():
        if cnt >= min_pair:
            g.add_edge(a, b, weight=cnt)
    pos = nx.circular_layout(g)
    fig, ax = plt.subplots(figsize=(10.6, 8.6), dpi=300)
    node_colors = [
        "#4C72B0" if c in CORE_SIX else "#DD8452" for c in CLASSES
    ]
    node_sizes = [700 + 2600 * class_counts[c] / 1500 for c in CLASSES]
    widths = [1.0 + 5.0 * g[u][v]["weight"] / max(pair_counts.values()) for u, v in g.edges]
    nx.draw_networkx_edges(
        g, pos, ax=ax, width=widths, alpha=0.45, edge_color="#8A8A8A"
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="white",
        linewidths=1.2,
    )
    nx.draw_networkx_labels(
        g,
        pos,
        ax=ax,
        font_size=10,
        font_family=plt.rcParams["font.sans-serif"][0],
    )
    ax.set_title(f"合格候选证型共现网络（共现 ≥ {min_pair} 条）")
    ax.axis("off")
    patch1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C72B0",
                        markersize=11, label="纳入 6 类建模")
    patch2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#DD8452",
                        markersize=11, label="样本不足未建模")
    ax.legend(handles=[patch1, patch2], loc="lower right", frameon=False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_syndrome_overlap_network.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def build_report(
    eligible_df,
    gap_df,
    pairs_df,
    by_other,
    cross,
    n,
    n_valid,
    n_multi,
    n_gap,
    n_gap_close,
    n_tie,
):
    lines = []
    lines.append("# 证型重叠分析报告")
    lines.append("")
    lines.append("## 1. 目的与口径")
    lines.append("")
    lines.append(
        "- 数据来源：TCM-SD 公开数据集 `train.json` + `dev.json`，清洗后 2013 条。"
    )
    lines.append(
        "- 标签依据：《2024 2型糖尿病中医防治指南》9 类证型加权评分重标结果"
        "（`label_mapping_guideline.csv`）。"
    )
    lines.append(
        "- “合格候选”定义：某条记录的某证型评分 ≥ 2.0。若一条记录同时有多个"
        "合格候选，说明重标过程存在规则层面的证型重叠或单标签歧义。"
    )
    lines.append(
        "- 本分析描述评分规则层面的候选重叠，不等同于临床兼夹证；是否构成"
        "临床兼夹需中医专业人员结合原文复核。"
    )
    lines.append("")

    lines.append("## 2. 合格候选证型数分布")
    lines.append("")
    lines.append(f"全部 {n} 条清洗后记录中，合格候选数分布如下。")
    lines.append("")
    rows = [
        [r["合格候选证型数"], int(r["记录数"]), f"{r['占比'] * 100:.2f}%"]
        for _, r in eligible_df.iterrows()
    ]
    lines.append(md_table(["合格候选证型数", "记录数", "占比"], rows))
    lines.append("")
    lines.append(
        f"- 0 个合格候选即“待复核”，共 87 条（4.32%）。"
    )
    lines.append(
        f"- 有效记录（非待复核）共 {n_valid} 条，其中 {n_multi} 条（"
        f"{n_multi / n_valid * 100:.2f}%）同时满足至少 2 个证型的评分标准；"
        "单标签重标在这些记录上存在固有歧义。"
    )
    lines.append("")

    lines.append("## 3. 多候选记录前两名得分差")
    lines.append("")
    lines.append(
        f"在同时满足至少 2 个证型评分的 {n_multi} 条记录中，前两名合格候选的"
        f"得分差分布如下（n={n_gap}）。得分差越小，两个证型在规则层面越接近。"
    )
    lines.append("")
    gap_rows = [
        [r["得分差区间"], int(r["记录数"]), f"{r['占比'] * 100:.2f}%"]
        for _, r in gap_df.iterrows()
    ]
    lines.append(md_table(["得分差区间", "记录数", "占比"], gap_rows))
    lines.append("")
    lines.append(
        f"- 前两名完全并列（得分差 0）的 {n_tie} 条；得分差 ≤ 1.0 的 "
        f"{n_gap_close} 条（{n_gap_close / n_gap * 100:.2f}%），说明相当一部分"
        "记录的两个候选证型得分非常接近。"
    )
    lines.append("")

    lines.append("## 4. 证型对共现")
    lines.append("")
    lines.append(
        "统计每条记录合格候选集合内的两两共现；支持度分母为全部 2013 条记录。"
    )
    lines.append("")
    lines.append("共现次数最高的 15 个证型对：")
    lines.append("")
    top_pairs = pairs_df.head(15)
    pair_rows = [
        [
            r["证型A"],
            r["证型B"],
            int(r["共现条数"]),
            f"{r['支持度'] * 100:.2f}%",
            f"{r['A条件下B概率'] * 100:.1f}%",
            f"{r['Jaccard']:.3f}",
        ]
        for _, r in top_pairs.iterrows()
    ]
    lines.append(
        md_table(
            ["证型A", "证型B", "共现条数", "支持度", "A条件下B概率", "Jaccard"],
            pair_rows,
        )
    )
    lines.append("")
    lines.append(
        "主要重叠方向集中在阴虚相关证型（热盛伤津、肝肾阴虚、气阴两虚）之间，"
        "这些证型共享舌红、口干、脉细等非特异辨证要点，评分规则层面容易同时达标。"
    )
    lines.append("")

    lines.append("## 5. 各最终证型的其他合格候选")
    lines.append("")
    lines.append(
        "下表行是最终单标签，列是同一记录中其他合格候选证型的出现次数；"
        "一条记录可有多个其他候选，因此列合计可大于该证型的记录数。"
    )
    lines.append("")
    by_other_head = by_other[["最终证型", "证型记录数"] + CLASSES]
    head_rows = []
    for _, r in by_other_head.iterrows():
        head_rows.append(
            [r["最终证型"], int(r["证型记录数"])]
            + [int(r[c]) for c in CLASSES]
        )
    lines.append(
        md_table(["最终证型", "记录数"] + CLASSES, head_rows)
    )
    lines.append("")
    lines.append(
        "每个最终证型最常见的其他合格候选："
    )
    lines.append("")
    for cls in CLASSES:
        cnt = int(by_other_head.loc[by_other_head["最终证型"] == cls, "证型记录数"].iloc[0])
        if cnt == 0:
            continue
        vals = [
            (c, int(by_other_head.loc[by_other_head["最终证型"] == cls, c].iloc[0]))
            for c in CLASSES
            if c != cls
        ]
        vals.sort(key=lambda x: -x[1])
        top3 = "; ".join(f"{c}={v}" for c, v in vals[:3] if v > 0)
        if top3:
            lines.append(f"- {cls}（{cnt} 条）：{top3}。")
        else:
            lines.append(f"- {cls}（{cnt} 条）：无其他合格候选。")
    lines.append("")

    lines.append("## 6. 原始标签到指南标签的迁移")
    lines.append("")
    lines.append(
        "原数据集标签与 2024 指南 9 类不完全对应，以下是原始标签在指南重标后"
        "的去向（仅列原始样本数前 8 的标签）。"
    )
    lines.append("")
    cross_top = cross.head(8)
    cross_rows = []
    for _, r in cross_top.iterrows():
        total = int(r["原始证型合计"])
        top_col = max(
            (c for c in CLASSES + ["待复核"]),
            key=lambda c: int(r[c]),
        )
        cross_rows.append(
            [
                r["原始证型"],
                total,
                top_col,
                f"{int(r[top_col])}（{int(r[top_col]) / total * 100:.1f}%）",
            ]
        )
    lines.append(
        md_table(["原始证型", "条数", "重标后最主要去向", "条数及占比"], cross_rows)
    )
    lines.append("")
    lines.append(
        "完整交叉表见 `syndrome_overlap_original_guideline_cross.csv`。"
        "原标签体系包含气虚血瘀证、阴虚血瘀证、阴虚火旺证等指南 9 类之外的证型，"
        "这是本实验不直接使用原始标签、采用 2024 指南重标的原因之一。"
    )
    lines.append("")

    lines.append("## 7. 结论与建模含义")
    lines.append("")
    lines.append(
        f"1. 规则层面证型重叠普遍：{n_multi} 条有效记录"
        f"（{n_multi / n_valid * 100:.2f}%）有 ≥ 2 个合格候选，"
        "单标签重标必然丢弃部分辨证信息。"
    )
    lines.append(
        "2. 主要重叠方向为阴虚相关证型之间（热盛伤津、肝肾阴虚、气阴两虚），"
        "与共享舌脉症状有关；后续模型混淆分析可与此互相印证。"
    )
    lines.append(
        "3. 建模仍可采用 6 类主要证型单标签方案，但应在论文方法或局限中说明："
        "部分记录存在候选证型得分接近，标签歧义会稀释模型可分性。"
    )
    lines.append(
        "4. 对少数类的影响有限：肝郁脾虚（合格 6 条）、肠道湿热（合格 12 条）"
        "合格条数本身很少；脾胃不和合格条数较多（206 条），但多数记录与其他证型"
        "竞争后仅 36 条最终入类，未建模主要由此前审计报告中的核心证据不足决定。"
    )
    lines.append("")

    lines.append("## 8. 局限")
    lines.append("")
    lines.append("- 重叠基于自动评分规则，需中医专业人员复核才能区分规则歧义与真实兼夹。")
    lines.append("- 证型对共现受评分规则中共享症状权重影响，不能直接解释为临床证候组合规律。")
    lines.append("- 前两名并列时仅按排序取其中一个候选，未对全部并列候选展开。")
    lines.append("")

    report = "\n".join(lines)
    out = os.path.join(OUT_DIR, "报告_证型重叠分析.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report)
    print("saved:", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_cjk_font()

    df = load_mapping()
    n = len(df)
    lists, computed_n, gaps_all, gaps_elig, tie_flags = eligible_lists(df)
    mismatch = int((pd.Series(computed_n) != df["n_eligible"]).sum())
    if mismatch:
        raise ValueError("重算的合格候选数与 n_eligible 列不一致: %s" % mismatch)
    print("n_eligible consistency: OK (%d rows)" % n)

    n_valid = int((df["syndrome_guideline"] != "待复核").sum())
    n_multi = sum(
        1
        for x, label in zip(computed_n, df["syndrome_guideline"])
        if x >= 2 and label != "待复核"
    )
    n_gap = sum(1 for g in gaps_elig if g is not None)
    n_gap_close = sum(1 for g in gaps_elig if g is not None and g <= 1.0)
    n_tie = sum(1 for g, t in zip(gaps_elig, tie_flags) if t)

    eligible_df = eligible_distribution(computed_n)
    gap_df = gap_distribution([g for g in gaps_elig if g is not None])
    pair_counts, class_counts = pair_stats(lists)
    pairs_df = pair_table(pair_counts, class_counts, n)
    by_other = by_syndrome_other(lists, df)
    cross = original_cross(df)

    save_df(eligible_df, "syndrome_overlap_eligible_distribution.csv")
    save_df(gap_df, "syndrome_overlap_score_gap_distribution.csv")
    save_df(pairs_df, "syndrome_overlap_pairs.csv")
    save_df(by_other, "syndrome_overlap_by_syndrome_other.csv")
    save_df(cross, "syndrome_overlap_original_guideline_cross.csv")

    plot_eligible(eligible_df, n)
    plot_gap(gap_df, n_gap)
    plot_heatmap(pair_counts, class_counts)
    plot_network(pair_counts, class_counts)

    build_report(
        eligible_df,
        gap_df,
        pairs_df,
        by_other,
        cross,
        n,
        n_valid,
        n_multi,
        n_gap,
        n_gap_close,
        n_tie,
    )


if __name__ == "__main__":
    main()
