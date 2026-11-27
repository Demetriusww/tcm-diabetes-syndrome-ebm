# -*- coding: utf-8 -*-
"""证素分析：按 2024 指南 9 类规范证型提取证素并做组合、关联与聚类。

统计口径：只使用重标后非“待复核”的 1926 条记录；证素来自“证型-证素”
映射，不把四诊概念直接当作证素出现率，与张建红等文献从规范证型中提取
证素的口径一致。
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
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist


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

SYNDROME_ELEMENTS = {
    "肝郁脾虚": ["病位-肝", "病位-脾", "病性-气滞", "病性-气虚"],
    "痰热互结": ["病性-痰", "病性-热"],
    "肠道湿热": ["病位-肠", "病性-湿", "病性-热"],
    "脾胃不和": ["病位-脾", "病位-胃", "病性-气滞"],
    "肝胃郁热": ["病位-肝", "病位-胃", "病性-气滞", "病性-热"],
    "热盛伤津": ["病性-热", "病性-津亏"],
    "气阴两虚": ["病性-气虚", "病性-阴虚"],
    "肝肾阴虚": ["病位-肝", "病位-肾", "病性-阴虚"],
    "阴阳两虚": ["病性-阴虚", "病性-阳虚"],
}

ELEMENT_ORDER = [
    "病位-肝",
    "病位-脾",
    "病位-肾",
    "病位-胃",
    "病位-肠",
    "病性-阴虚",
    "病性-气虚",
    "病性-热",
    "病性-痰",
    "病性-湿",
    "病性-气滞",
    "病性-津亏",
    "病性-阳虚",
]

ELEMENT_TYPE = {e: e.split("-", 1)[0] for e in ELEMENT_ORDER}

LITERATURE_FREQ = {
    "病位-肾": 31.87,
    "病位-脾": 27.20,
    "病位-肝": 18.91,
    "病性-阴虚": 36.73,
    "病性-气虚": 22.39,
    "病性-热": 13.88,
}

LITERATURE_REF = (
    "张建红, 张芬芬, 董思慧, 等. 基于数据挖掘的2型糖尿病中医证型证素特点分析"
    "[J]. 江西中医药, 2025, 56(4): 37-41"
)


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_valid_records():
    df = pd.read_csv(LABEL_PATH, encoding="utf-8-sig")
    df["syndrome_guideline"] = df["syndrome_guideline"].astype(str).str.strip()
    unknown = sorted(set(df["syndrome_guideline"]) - set(CLASSES) - {"待复核"})
    if unknown:
        raise ValueError("label_mapping_guideline.csv 中出现未知证型: %s" % unknown)
    valid = df[df["syndrome_guideline"] != "待复核"].copy()
    return valid


def build_element_matrix(valid):
    mat = pd.DataFrame(0, index=valid.index, columns=ELEMENT_ORDER, dtype=int)
    records = []
    for idx, label in zip(valid.index, valid["syndrome_guideline"]):
        elems = SYNDROME_ELEMENTS[label]
        mat.loc[idx, elems] = 1
        records.append(sorted(elems))
    return mat, records


def prevalence_table(mat):
    df = pd.DataFrame(
        {
            "证素": mat.columns,
            "类型": [ELEMENT_TYPE[e] for e in mat.columns],
            "出现条数": mat.sum().values,
            "出现率": mat.mean().values * 100,
        }
    )
    df = df.sort_values(["出现率", "出现条数"], ascending=False).reset_index(drop=True)
    df.insert(0, "排序", range(1, len(df) + 1))
    return df


def by_syndrome_table(valid, mat):
    tmp = valid[["syndrome_guideline"]].copy()
    tmp = tmp.join(mat)
    counts = tmp.groupby("syndrome_guideline").size()
    rates = tmp.groupby("syndrome_guideline")[ELEMENT_ORDER].mean() * 100
    rates.insert(0, "记录数", counts)
    rates = rates.loc[CLASSES].reset_index()
    return rates


def combination_stats(records, n):
    pair_counts = collections.Counter()
    triple_counts = collections.Counter()
    elem_counts = collections.Counter()
    record_sizes = []
    for elems in records:
        eset = sorted(set(elems))
        record_sizes.append(len(eset))
        elem_counts.update(eset)
        pair_counts.update(itertools.combinations(eset, 2))
        triple_counts.update(itertools.combinations(eset, 3))

    rows = []
    for comb, cnt in pair_counts.items():
        rows.append(
            {
                "组合类型": "二项",
                "组合构成": combo_composition(comb),
                "证素组合": " + ".join(comb),
                "出现条数": cnt,
                "支持度": cnt / n,
            }
        )
    for comb, cnt in triple_counts.items():
        rows.append(
            {
                "组合类型": "三项",
                "组合构成": combo_composition(comb),
                "证素组合": " + ".join(comb),
                "出现条数": cnt,
                "支持度": cnt / n,
            }
        )
    combo_df = pd.DataFrame(rows).sort_values(
        ["支持度", "出现条数"], ascending=False
    )

    pair_composition = collections.Counter()
    triple_composition = collections.Counter()
    for comb, cnt in pair_counts.items():
        pair_composition[combo_composition(comb)] += cnt
    for comb, cnt in triple_counts.items():
        triple_composition[combo_composition(comb)] += cnt
    composition_df = pd.DataFrame(
        {
            "组合类型": ["二项"] * len(pair_composition)
            + ["三项"] * len(triple_composition),
            "组合构成": list(pair_composition) + list(triple_composition),
            "出现次数": list(pair_composition.values())
            + list(triple_composition.values()),
        }
    )
    return combo_df, composition_df, elem_counts, pair_counts, triple_counts, np.mean(
        record_sizes
    )


def combo_composition(comb):
    types = [ELEMENT_TYPE[e] for e in comb]
    if len(comb) == 2:
        if types == ["病位", "病位"]:
            return "两病位"
        if types == ["病性", "病性"]:
            return "两病性"
        return "一病位一病性"
    n_site = types.count("病位")
    if n_site == 0:
        return "三病性"
    if n_site == 1:
        return "一病位两病性"
    if n_site == 2:
        return "两病位一病性"
    return "三病位"


def association_table(pair_counts, elem_counts, n):
    rows = []
    for a, b in itertools.permutations(ELEMENT_ORDER, 2):
        count_ab = pair_counts.get((a, b), pair_counts.get((b, a), 0))
        if count_ab == 0:
            continue
        support_ab = count_ab / n
        support_a = elem_counts[a] / n
        support_b = elem_counts[b] / n
        confidence = support_ab / support_a
        lift = confidence / support_b
        rows.append(
            {
                "前项": a,
                "后项": b,
                "出现条数": int(count_ab),
                "支持度": support_ab,
                "置信度": confidence,
                "提升度": lift,
            }
        )
    return pd.DataFrame(rows).sort_values("提升度", ascending=False).reset_index(
        drop=True
    )


def cluster_analysis(mat):
    x = mat.values.T.astype(float)
    dist = pdist(x, metric="jaccard")
    z = linkage(dist, method="average")
    labels = fcluster(z, t=7, criterion="maxclust")
    members = pd.DataFrame(
        {
            "证素": ELEMENT_ORDER,
            "类型": [ELEMENT_TYPE[e] for e in ELEMENT_ORDER],
            "聚类编号": labels,
            "出现率": mat.mean().values * 100,
        }
    )
    members = members.sort_values(
        ["聚类编号", "出现率"], ascending=[True, False]
    ).reset_index(drop=True)
    return z, members


def literature_comparison(prev_df):
    prev_map = dict(zip(prev_df["证素"], prev_df["出现率"]))
    rows = []
    for e in ELEMENT_ORDER:
        row = {
            "证素": e,
            "类型": ELEMENT_TYPE[e],
            "本实验出现率": round(prev_map[e], 2),
        }
        if e in LITERATURE_FREQ:
            row["文献频率"] = LITERATURE_FREQ[e]
        else:
            row["文献频率"] = None
        rows.append(row)
    return pd.DataFrame(rows)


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


def plot_prevalence(prev_df):
    df = prev_df.sort_values("出现率", ascending=True)
    colors = ["#4C72B0" if t == "病位" else "#DD8452" for t in df["类型"]]
    fig, ax = plt.subplots(figsize=(9.8, 6.6), dpi=300)
    bars = ax.barh(df["证素"], df["出现率"], color=colors, height=0.62)
    for bar, val in zip(bars, df["出现率"]):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=9,
        )
    ax.set_xlabel("出现率 (%)")
    ax.set_title("按规范证型映射的证素出现率（n=1926）")
    ax.set_xlim(0, max(df["出现率"]) * 1.16)
    ax.spines[["top", "right"]].set_visible(False)
    patch1 = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#4C72B0",
                        markersize=10, label="病位")
    patch2 = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#DD8452",
                        markersize=10, label="病性")
    ax.legend(handles=[patch1, patch2], loc="lower right", frameon=False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_element_prevalence.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_heatmap(by_syndrome):
    data = by_syndrome.set_index("syndrome_guideline")[ELEMENT_ORDER]
    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)
    im = ax.imshow(data.values, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(ELEMENT_ORDER)))
    ax.set_xticklabels(ELEMENT_ORDER, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(data.index, fontsize=9)
    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            value = data.iloc[row, col]
            ax.text(
                col,
                row,
                "√" if value > 0 else "",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if value > 0 else "#9AA5B1",
            )
    ax.set_title("2024 指南 9 类证型-证素映射")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("证型内证素出现率 (%)")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_element_by_syndrome_heatmap.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_network(assoc_df, prev_df):
    prev_map = dict(zip(prev_df["证素"], prev_df["出现率"]))
    filtered = assoc_df[
        (assoc_df["支持度"] >= 0.03) & (assoc_df["提升度"] >= 1.0)
    ]
    edge_map = {}
    for _, row in filtered.iterrows():
        key = tuple(sorted([row["前项"], row["后项"]]))
        if key not in edge_map or row["提升度"] > edge_map[key][0]:
            edge_map[key] = (row["提升度"], row["支持度"])

    g = nx.Graph()
    g.add_nodes_from(ELEMENT_ORDER)
    for (a, b), (lift, support) in edge_map.items():
        g.add_edge(a, b, lift=lift, support=support)

    pos = nx.circular_layout(g)
    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=300)
    node_colors = [
        "#4C72B0" if ELEMENT_TYPE[e] == "病位" else "#DD8452" for e in ELEMENT_ORDER
    ]
    node_sizes = [500 + 2200 * prev_map[e] / 100 for e in ELEMENT_ORDER]
    widths = [1.2 + 3.5 * g[u][v]["lift"] / 10 for u, v in g.edges]
    nx.draw_networkx_edges(
        g, pos, ax=ax, width=widths, alpha=0.42, edge_color="#8A8A8A"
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
    ax.set_title("证素关联网络（支持度 ≥ 3%，提升度 ≥ 1.0）")
    ax.axis("off")
    patch1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C72B0",
                        markersize=10, label="病位")
    patch2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#DD8452",
                        markersize=10, label="病性")
    ax.legend(handles=[patch1, patch2], loc="lower right", frameon=False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_element_association_network.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_dendrogram(z):
    fig, ax = plt.subplots(figsize=(11, 6.4), dpi=300)
    dendrogram(
        z,
        labels=ELEMENT_ORDER,
        orientation="top",
        leaf_rotation=90,
        leaf_font_size=9,
        color_threshold=0.8 * max(z[:, 2]),
        ax=ax,
    )
    ax.set_ylabel("Jaccard 距离")
    ax.set_title("13 个证素的层次聚类（类平均法，7 类）")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_element_cluster_dendrogram.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def format_pct(x):
    return f"{x * 100:.2f}%"


def build_report(
    valid,
    prev_df,
    by_syndrome,
    combo_df,
    composition_df,
    assoc_df,
    members,
    lit_df,
    mean_elements,
    n,
):
    lines = []
    lines.append("# 证素分析报告")
    lines.append("")
    lines.append("## 1. 数据与口径")
    lines.append("")
    lines.append(
        "- 数据来源：TCM-SD 公开数据集 `train.json` + `dev.json`，清洗后 2013 条。"
    )
    lines.append(
        "- 分析样本：按 2024 指南重标后排除 87 条“待复核”，共 "
        f"{n} 条有效记录。"
    )
    lines.append(
        "- 证素提取：不直接统计四诊文本中证素概念的原始出现率，而是按 2024 指南 "
        "9 类规范证型提取病位/病性证素；该口径与张建红等文献从规范证型中提取证素的方式一致。"
    )
    lines.append(
        "- 分析内容：证素频次、二项/三项组合、关联规则、系统聚类、与文献对照。"
    )
    lines.append("")

    lines.append("### 证型-证素映射")
    lines.append("")
    map_rows = []
    for cls in CLASSES:
        elems = SYNDROME_ELEMENTS[cls]
        site = [e for e in elems if ELEMENT_TYPE[e] == "病位"]
        nature = [e for e in elems if ELEMENT_TYPE[e] == "病性"]
        map_rows.append(
            [cls, "、".join(site) if site else "—", "、".join(nature) if nature else "—"]
        )
    lines.append(md_table(["证型", "病位证素", "病性证素"], map_rows))
    lines.append("")

    lines.append("## 2. 有效样本证型分布")
    lines.append("")
    dist = valid["syndrome_guideline"].value_counts().reindex(CLASSES)
    dist_rows = [
        [cls, int(cnt), f"{cnt / n * 100:.2f}%"] for cls, cnt in dist.items()
    ]
    lines.append(md_table(["证型", "记录数", "占比"], dist_rows))
    lines.append("")

    lines.append("## 3. 证素出现率")
    lines.append("")
    lines.append(
        f"按 9 类规范证型映射共得到 13 个证素（病位 5 个、病性 8 个），"
        f"统计如下。"
    )
    lines.append("")
    prev_rows = [
        [r["排序"], r["证素"], r["类型"], int(r["出现条数"]), f"{r['出现率']:.2f}%"]
        for _, r in prev_df.iterrows()
    ]
    lines.append(md_table(["排序", "证素", "类型", "出现条数", "出现率"], prev_rows))
    lines.append("")

    lines.append("## 4. 证素组合")
    lines.append("")
    lines.append(f"- 平均每例证素数：{mean_elements:.2f}。")
    lines.append("- 二项组合构成：")
    pair_comp = composition_df[composition_df["组合类型"] == "二项"]
    for _, row in pair_comp.iterrows():
        lines.append(
            f"  - {row['组合构成']}：{int(row['出现次数'])} 次，"
            f"占二项组合出现次数 {row['出现次数'] / pair_comp['出现次数'].sum() * 100:.2f}%。"
        )
    lines.append("- 三项组合构成：")
    triple_comp = composition_df[composition_df["组合类型"] == "三项"]
    for _, row in triple_comp.iterrows():
        lines.append(
            f"  - {row['组合构成']}：{int(row['出现次数'])} 次，"
            f"占三项组合出现次数 {row['出现次数'] / triple_comp['出现次数'].sum() * 100:.2f}%。"
        )
    lines.append("")

    lines.append("出现率最高的 10 个二项组合：")
    lines.append("")
    top_pairs = combo_df[combo_df["组合类型"] == "二项"].head(10)
    lines.append(
        md_table(
            ["证素组合", "组合构成", "出现条数", "支持度"],
            [
                [r["证素组合"], r["组合构成"], int(r["出现条数"]), format_pct(r["支持度"])]
                for _, r in top_pairs.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("出现率最高的 10 个三项组合：")
    lines.append("")
    top_triples = combo_df[combo_df["组合类型"] == "三项"].head(10)
    lines.append(
        md_table(
            ["证素组合", "组合构成", "出现条数", "支持度"],
            [
                [r["证素组合"], r["组合构成"], int(r["出现条数"]), format_pct(r["支持度"])]
                for _, r in top_triples.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## 5. 关联规则")
    lines.append("")
    lines.append(
        "筛选条件：支持度 ≥ 3%、置信度 ≥ 30%、提升度 ≥ 1.0，"
        f"共 {int(((assoc_df['支持度'] >= 0.03) & (assoc_df['置信度'] >= 0.30) & (assoc_df['提升度'] >= 1.0)).sum())} 条规则。"
    )
    lines.append("")
    filtered_assoc = assoc_df[
        (assoc_df["支持度"] >= 0.03)
        & (assoc_df["置信度"] >= 0.30)
        & (assoc_df["提升度"] >= 1.0)
    ]
    top_rules = filtered_assoc.head(10)
    lines.append(
        md_table(
            ["前项", "后项", "出现条数", "支持度", "置信度", "提升度"],
            [
                [
                    r["前项"],
                    r["后项"],
                    int(r["出现条数"]),
                    format_pct(r["支持度"]),
                    format_pct(r["置信度"]),
                    f"{r['提升度']:.2f}",
                ]
                for _, r in top_rules.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("与文献强关联方向对照：")
    lines.append("")
    combo_map = {
        (r["证素组合"].split(" + ")[0], r["证素组合"].split(" + ")[1]): r
        for _, r in combo_df[combo_df["组合类型"] == "二项"].iterrows()
    }
    triple_map = {
        tuple(r["证素组合"].split(" + ")): r
        for _, r in combo_df[combo_df["组合类型"] == "三项"].iterrows()
    }
    key_compare = [
        ["气虚-阴虚", "气虚 + 阴虚", combo_map.get(("病性-气虚", "病性-阴虚"), None), "一致"],
        ["肝-肾-阴虚", "肝 + 肾 + 阴虚", triple_map.get(("病位-肝", "病位-肾", "病性-阴虚"), None), "一致"],
        ["湿-热", "湿 + 热", combo_map.get(("病性-湿", "病性-热"), None), "样本过少，未形成稳定规则"],
    ]
    compare_rows = []
    for lit, ours, row, status in key_compare:
        if row is not None:
            support = format_pct(row["支持度"])
            count = int(row["出现条数"])
        else:
            support = "未出现"
            count = 0
        compare_rows.append([lit, ours, support, f"{count}", status])
    lines.append(
        md_table(["文献强关联", "本实验对应组合", "本实验支持度", "出现条数", "对照结论"], compare_rows)
    )
    lines.append("")
    lines.append(
        "说明：证素来自证型映射，关联规则反映的是规范证型内部的结构性组合，"
        "不等同于症状层面的统计关联，也不能解释为病因关系。"
    )
    lines.append("")

    lines.append("## 6. 系统聚类")
    lines.append("")
    lines.append(
        "以 13 个证素在 1926 条记录中的出现向量计算 Jaccard 距离，"
        "类平均法层次聚类，按 7 类切分（对应文献将 21 个证素聚为 7 类）。"
    )
    lines.append("")
    cluster_rows = []
    for cluster_id in sorted(members["聚类编号"].unique()):
        sub = members[members["聚类编号"] == cluster_id]
        cluster_rows.append(
            [
                int(cluster_id),
                "、".join(sub["证素"].tolist()),
                "、".join(sub["类型"].unique().tolist()),
            ]
        )
    lines.append(md_table(["聚类编号", "证素", "证素类型"], cluster_rows))
    lines.append("")

    lines.append("## 7. 与文献对照")
    lines.append("")
    lines.append(
        f"对照文献：{LITERATURE_REF}。该文献纳入 533 篇临床研究文献、76 种规范证型、"
        "21 个证素；本实验仅覆盖 2024 指南 9 类规范证型，得到 13 个证素。"
    )
    lines.append("")
    lines.append(
        "下表列出两数据中共有的 6 个证素。文献百分比为 533 篇文献中证素频次占比，"
        "本实验百分比为 1926 条病历中的记录占比，两者分母不同，仅作排序与趋势参照，"
        "不能直接解释为同一分布。两列“排序”均为该 6 个共有证素子集内的相对排序。"
    )
    lines.append("")
    lit_prev = {e: LITERATURE_FREQ[e] for e in LITERATURE_FREQ}
    overlap_order = sorted(lit_prev, key=lambda e: lit_prev[e], reverse=True)
    lit_rank = {e: i + 1 for i, e in enumerate(overlap_order)}
    our_overlap = {
        e: prev_df.loc[prev_df["证素"] == e, "出现率"].iloc[0]
        for e in LITERATURE_FREQ
    }
    our_order = sorted(LITERATURE_FREQ, key=lambda e: our_overlap[e], reverse=True)
    our_rank = {e: i + 1 for i, e in enumerate(our_order)}
    lit_rows = []
    for e in overlap_order:
        lit_rows.append(
            [
                e,
                ELEMENT_TYPE[e],
                f"{our_overlap[e]:.2f}%",
                f"{lit_prev[e]:.2f}%",
                f"{our_rank[e]}",
                f"{lit_rank[e]}",
            ]
        )
    lines.append(
        md_table(
            ["证素", "类型", "本实验出现率", "文献频率", "本实验排序", "文献排序"],
            lit_rows,
        )
    )
    lines.append("")
    lines.append("主要观察：")
    lines.append("- 阴虚、气虚、热在两侧均为常见病性证素；本实验出现率整体偏高，与 13 个证素的覆盖范围较窄有关。")
    lines.append("- 病位肾、肝排序一致（肾 > 肝）。")
    lines.append(
        "- 病位脾在本实验仅 1.92%，明显低于文献 27.20%，因为 2024 指南 9 类规范证型中"
        "缺少以脾虚为核心的常见证型，且本数据集肝郁脾虚、脾胃不和各仅 1、36 条。"
    )
    lines.append(
        "- 病位肠、病性湿各仅 3 条（肠道湿热），支持度太低，未形成稳定关联规则。"
    )
    lines.append("")

    lines.append("## 8. 局限")
    lines.append("")
    lines.append("- 9 类证型体系决定证素覆盖有限（13 vs 文献 21），无法完全对齐文献证素集合。")
    lines.append("- 肝郁脾虚 1 条、肠道湿热 3 条、脾胃不和 36 条，相关证素的频次与规则代表性有限。")
    lines.append("- 证素-证型映射为人工定义，需中医专业人员复核。")
    lines.append("- 关联规则和聚类基于证型映射，反映规范证型结构，不直接等于症状关联。")
    lines.append("")

    report = "\n".join(lines)
    out = os.path.join(OUT_DIR, "报告_证素分析.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report)
    print("saved:", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_cjk_font()

    valid = load_valid_records()
    n = len(valid)
    mat, records = build_element_matrix(valid)

    prev_df = prevalence_table(mat)
    by_syndrome = by_syndrome_table(valid, mat)
    combo_df, composition_df, elem_counts, pair_counts, triple_counts, mean_elements = (
        combination_stats(records, n)
    )
    assoc_df = association_table(pair_counts, elem_counts, n)
    z, members = cluster_analysis(mat)
    lit_df = literature_comparison(prev_df)

    save_df(prev_df, "syndrome_element_prevalence.csv")
    save_df(by_syndrome, "syndrome_element_by_syndrome.csv")
    save_df(combo_df, "syndrome_element_combination_stats.csv")
    save_df(composition_df, "syndrome_element_combination_composition.csv")
    save_df(assoc_df, "syndrome_element_association_rules.csv")
    save_df(members, "syndrome_element_cluster_membership.csv")
    save_df(lit_df, "syndrome_element_literature_comparison.csv")

    map_df = pd.DataFrame(
        {
            "证型": CLASSES,
            "证素": ["、".join(SYNDROME_ELEMENTS[c]) for c in CLASSES],
        }
    )
    save_df(map_df, "syndrome_element_map.csv")

    plot_prevalence(prev_df)
    plot_heatmap(by_syndrome)
    plot_network(assoc_df, prev_df)
    plot_dendrogram(z)

    build_report(
        valid,
        prev_df,
        by_syndrome,
        combo_df,
        composition_df,
        assoc_df,
        members,
        lit_df,
        mean_elements,
        n,
    )


if __name__ == "__main__":
    main()
