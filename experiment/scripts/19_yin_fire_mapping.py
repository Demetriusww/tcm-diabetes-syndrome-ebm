# -*- coding: utf-8 -*-
"""阴虚火旺证映射分析：说明原标签在 2024 指南 9 类体系下的去向。

统计口径：label_mapping_guideline.csv 中 syndrome_original 为“阴虚火旺证”
的 99 条记录；四诊特征复用 feature_matrix_raw.csv 的 71 个概念二进制列与
*_match 原文命中列；6 类建模集以 dataset_final_6class.csv 的 user_id 为准。
本分析只描述原标签到指南标签的映射结果，不把“阴虚火旺”新增为建模类别。
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from data_common import largest_remainder


OUT_DIR = os.path.join("experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
LABEL_PATH = os.path.join(OUT_DIR, "label_mapping_guideline.csv")
FEAT_PATH = os.path.join(OUT_DIR, "feature_matrix_raw.csv")
FINAL_PATH = os.path.join(OUT_DIR, "dataset_final_6class.csv")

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

ORIGINAL = "阴虚火旺证"
DEST_MAIN = ["肝肾阴虚", "热盛伤津", "气阴两虚"]

# 每一项为 (报告指标, 特征列, 原文精确命中词，None 表示取整列概念命中率)。
KEY_EVIDENCE = [
    ("五心烦热（含潮热/颧红等）", "五心烦热", None),
    ("其中：原文命中“五心烦热”", "五心烦热", "五心烦热"),
    ("其中：原文命中“潮热”", "五心烦热", "潮热"),
    ("其中：原文命中“颧红/午后颧红”", "五心烦热", "颧红"),
    ("舌红少苔", "舌红少苔", None),
    ("其中：原文命中“舌红少苔”", "舌红少苔", "舌红少苔"),
    ("苔少", "苔少", None),
    ("苔干", "苔干", None),
    ("脉细数", "脉细数", None),
    ("其中：原文命中“脉细数”", "脉细数", "脉细数"),
    ("脉数", "脉数", None),
    ("心烦易怒", "心烦易怒", None),
    ("口苦", "口苦", None),
    ("小便色黄", "小便色黄", None),
    ("大便干结", "大便干结", None),
    ("面色红赤", "面色红赤", None),
    ("口渴", "口渴", None),
    ("喜冷饮", "喜冷饮", None),
]


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_data():
    label = pd.read_csv(LABEL_PATH, encoding="utf-8-sig")
    feat = pd.read_csv(FEAT_PATH, encoding="utf-8-sig")
    feat = feat.rename(columns={"syndrome_original": "syndrome_original_raw"})
    final = pd.read_csv(FINAL_PATH, encoding="utf-8-sig")
    label["syndrome_original"] = label["syndrome_original"].astype(str).str.strip()
    label["syndrome_guideline"] = label["syndrome_guideline"].astype(str).str.strip()
    unknown = sorted(set(label["syndrome_guideline"]) - set(CLASSES) - {"待复核"})
    if unknown:
        raise ValueError("label_mapping_guideline.csv 中出现未知证型: %s" % unknown)
    final_ids = set(final["user_id"].astype(str))
    return label, feat, final_ids


def concept_columns(feat):
    identity = {"user_id", "source", "lcd_name", "syndrome_original_raw"}
    return [
        c
        for c in feat.columns
        if c not in identity and not c.endswith("_match")
    ]


def rate(series):
    return float(series.mean() * 100) if len(series) else np.nan


def destination_table(yin, final_ids):
    rows = []
    for cls in CLASSES + ["待复核"]:
        sub = yin[yin["syndrome_guideline"] == cls]
        n = len(sub)
        in_final = int(
            sub["user_id"].astype(str).isin(final_ids).sum()
        ) if cls in CORE_SIX else 0
        rows.append(
            {
                "重标证型": cls,
                "条数": n,
                "占99条比例": n / len(yin),
                "进入6类建模集条数": in_final,
            }
        )
    df = pd.DataFrame(rows)
    order = {c: i for i, c in enumerate(CLASSES + ["待复核"])}
    df = df.sort_values("重标证型", key=lambda s: s.map(order)).reset_index(drop=True)
    return df


def feature_prevalence(yin, feat, concepts, final_ids):
    label_feat = (
        pd.read_csv(LABEL_PATH, encoding="utf-8-sig")
        .merge(feat, on=["user_id", "source"], how="left")
    )
    label_feat["syndrome_guideline"] = (
        label_feat["syndrome_guideline"].astype(str).str.strip()
    )
    groups = {
        "99条阴虚火旺": yin,
    }
    for cls in DEST_MAIN:
        groups[f"99条中重标{cls}"] = yin[yin["syndrome_guideline"] == cls]
    for cls in DEST_MAIN:
        groups[f"全数据{cls}"] = label_feat[
            label_feat["syndrome_guideline"] == cls
        ]

    rows = []
    for concept in concepts:
        row = {"四诊特征": concept}
        for name, group in groups.items():
            row[f"{name}出现率"] = rate(group[concept])
            row[f"{name}出现条数"] = int(group[concept].sum())
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df.sort_values("99条阴虚火旺出现率", ascending=False).reset_index(drop=True)
    df.insert(0, "排序", range(1, len(df) + 1))
    return df


def key_evidence_table(yin):
    groups = {"99条阴虚火旺": yin}
    for cls in DEST_MAIN:
        groups[f"99条中重标{cls}"] = yin[yin["syndrome_guideline"] == cls]

    rows = []
    for label, concept, term in KEY_EVIDENCE:
        row = {"指标": label, "特征列": concept, "精确命中词": term}
        for name, group in groups.items():
            if term is None:
                count = int(group[concept].sum())
            else:
                col = group[f"{concept}_match"].fillna("").astype(str)
                count = int(col.str.contains(term, regex=False).sum())
            row[f"{name}条数"] = count
            row[f"{name}出现率"] = count / len(group) * 100 if len(group) else np.nan
        rows.append(row)

    compound = {"指标": "舌红且苔少（同时命中）", "特征列": "舌红/苔少", "精确命中词": None}
    for name, group in groups.items():
        count = int(((group["舌红"] == 1) & (group["苔少"] == 1)).sum())
        compound[f"{name}条数"] = count
        compound[f"{name}出现率"] = count / len(group) * 100 if len(group) else np.nan
    rows.append(compound)
    return pd.DataFrame(rows)


def save_df(df, name):
    out = os.path.join(OUT_DIR, name)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


def md_table(columns, rows):
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


def plot_destination(dest, n):
    order = CLASSES + ["待复核"]
    x = order
    y = [int(dest.loc[dest["重标证型"] == c, "条数"].iloc[0]) for c in x]
    colors = [
        "#4C72B0" if c in CORE_SIX else ("#DD8452" if c != "待复核" else "#C0C0C0")
        for c in x
    ]
    fig, ax = plt.subplots(figsize=(10.6, 6.0), dpi=300)
    bars = ax.bar(x, y, color=colors, width=0.62)
    shown_pct = largest_remainder(np.asarray(y, dtype=float) / n, 10000)
    for i, (bar, cnt) in enumerate(zip(bars, y)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{cnt}\n({shown_pct[i] / 100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xlabel("2024 指南重标证型")
    ax.set_ylabel("记录数")
    ax.set_title(f"原“阴虚火旺证”重标后去向分布（n={n}）")
    ax.set_ylim(0, max(y) * 1.22)
    ax.tick_params(axis="x", labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    patch1 = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#4C72B0",
                        markersize=10, label="纳入 6 类建模")
    patch2 = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#DD8452",
                        markersize=10, label="未纳入 6 类建模")
    patch3 = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#C0C0C0",
                        markersize=10, label="待复核")
    ax.legend(handles=[patch1, patch2, patch3], loc="upper right", frameon=False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_yin_fire_destination.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_feature_heatmap(prevalence, n_all, n_sub):
    top = prevalence.head(18)["四诊特征"].tolist()
    cols = ["99条全部", "重标肝肾阴虚", "重标热盛伤津", "重标气阴两虚"]
    rates = pd.DataFrame(index=top, columns=cols)
    for feat_name in top:
        rates.loc[feat_name, "99条全部"] = prevalence.loc[
            prevalence["四诊特征"] == feat_name, "99条阴虚火旺出现率"
        ].iloc[0]
        for cls in DEST_MAIN:
            col = f"99条中重标{cls}出现率"
            rates.loc[feat_name, f"重标{cls}"] = prevalence.loc[
                prevalence["四诊特征"] == feat_name, col
            ].iloc[0]
    rates = rates.astype(float)
    fig, ax = plt.subplots(figsize=(11.2, 9.0), dpi=300)
    im = ax.imshow(rates.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(
        ["99条全部\n(n=%d)" % n_all]
        + ["重标%s\n(n=%d)" % (c, n_sub[c]) for c in DEST_MAIN],
        fontsize=9,
    )
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top, fontsize=9)
    for row in range(len(top)):
        for col in range(len(cols)):
            ax.text(
                col,
                row,
                f"{rates.iloc[row, col]:.1f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="#1F2D3D",
            )
    ax.set_title("原“阴虚火旺证”与重标后主要去向的特征出现率（%）")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("出现率（%）")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_yin_fire_feature_heatmap.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_key_evidence(key_df, n_sub):
    selected = [
        "五心烦热（含潮热/颧红等）",
        "舌红少苔",
        "苔少",
        "苔干",
        "脉细数",
        "脉数",
        "心烦易怒",
        "口苦",
        "小便色黄",
        "大便干结",
        "面色红赤",
        "喜冷饮",
    ]
    rows = key_df[key_df["指标"].isin(selected)]
    labels = rows["指标"].tolist()
    fig, ax = plt.subplots(figsize=(10.2, 7.2), dpi=300)
    bar_h = 0.26
    pos = np.arange(len(labels))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    legend_names = ["重标肝肾阴虚", "重标热盛伤津", "重标气阴两虚"]
    for i, cls in enumerate(DEST_MAIN):
        vals = [
            float(rows.loc[rows["指标"] == lab, f"99条中重标{cls}出现率"].iloc[0])
            for lab in labels
        ]
        ax.barh(
            pos + (i - 1) * bar_h,
            vals,
            height=bar_h,
            color=colors[i],
            label=f"{legend_names[i]} (n={n_sub[cls]})",
        )
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("记录出现率（%）")
    ax.set_title("99 条原“阴虚火旺证”中关键证候在不同重标去向的出现率")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_yin_fire_key_evidence.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def build_report(
    n,
    n_valid,
    n_pending,
    n_final,
    dest,
    prevalence,
    key_df,
    n_sub,
):
    lines = []
    lines.append("# 阴虚火旺证映射分析报告")
    lines.append("")
    lines.append("## 1. 目的与口径")
    lines.append("")
    lines.append(
        "- 数据来源：TCM-SD 公开数据集 `train.json` + `dev.json`，清洗后 2013 条；"
        "本报告聚焦原标签为“阴虚火旺证”的记录。"
    )
    lines.append(
        "- 标签依据：《2024 2型糖尿病中医防治指南》9 类证型加权评分重标结果"
        "（`label_mapping_guideline.csv`）。"
    )
    lines.append(
        "- 2024 指南 9 类体系没有独立“阴虚火旺证”类别，因此本分析只描述原标签"
        "在指南口径下的去向，不把“阴虚火旺”新增为建模类别。"
    )
    lines.append(
        "- 四诊特征来自 `feature_matrix_raw.csv` 的 71 个概念二进制列；"
        "“原文命中”使用对应 `*_match` 列，与特征抽取脚本的否定处理保持一致。"
    )
    lines.append("")

    lines.append("## 2. 重标去向总览")
    lines.append("")
    lines.append(
        f"共 {n} 条原“阴虚火旺证”记录，其中 {n_valid} 条（"
        f"{n_valid / n * 100:.2f}%）重标为具体证型，{n_pending} 条（"
        f"{n_pending / n * 100:.2f}%）为待复核；{n_final} 条进入 6 类建模集。"
    )
    lines.append("")
    dest_rows = [
        [
            r["重标证型"],
            int(r["条数"]),
            f"{r['占99条比例'] * 100:.2f}%",
            int(r["进入6类建模集条数"]),
        ]
        for _, r in dest.iterrows()
        if int(r["条数"]) > 0
    ]
    lines.append(md_table(["重标证型", "条数", "占 99 条比例", "进入 6 类建模集条数"], dest_rows))
    lines.append("")
    main_n = sum(int(dest.loc[dest["重标证型"] == c, "条数"].iloc[0]) for c in DEST_MAIN)
    lines.append(
        f"- 主要去向为{DEST_MAIN[0]}（{int(dest.loc[dest['重标证型'] == DEST_MAIN[0], '条数'].iloc[0])} 条）、"
        f"{DEST_MAIN[1]}（{int(dest.loc[dest['重标证型'] == DEST_MAIN[1], '条数'].iloc[0])} 条）、"
        f"{DEST_MAIN[2]}（{int(dest.loc[dest['重标证型'] == DEST_MAIN[2], '条数'].iloc[0])} 条），"
        f"三者合计 {main_n} 条（{main_n / n * 100:.2f}%）。"
    )
    lines.append(
        "- 指南晚期肝肾阴虚证的临床表现本身就包含五心烦热、低热颧红、口干咽燥、"
        "视物模糊、舌红少苔、脉细数等阴虚火旺证据，因此“阴虚火旺”并不在指南中"
        "消失，而是被纳入上述证型的诊断要点。"
    )
    lines.append("")

    lines.append("## 3. 关键证候证据覆盖")
    lines.append("")
    lines.append(
        "下表统计 99 条原“阴虚火旺证”在阴虚、火旺相关证候上的覆盖情况，"
        "以及重标为三个主要去向的记录在这些证候上的差异。"
    )
    lines.append("")
    key_rows = []
    for _, r in key_df.iterrows():
        row = [
            r["指标"],
            f"{r['99条阴虚火旺条数']}（{r['99条阴虚火旺出现率']:.1f}%）",
        ]
        for cls in DEST_MAIN:
            row.append(
                f"{r[f'99条中重标{cls}条数']}（{r[f'99条中重标{cls}出现率']:.1f}%）"
            )
        key_rows.append(row)
    lines.append(
        md_table(
            ["指标", "99 条全部"] + [f"重标{cls}" for cls in DEST_MAIN],
            key_rows,
        )
    )
    lines.append("")
    lines.append(
        "- 99 条中“五心烦热（含潮热/颧红等）”整体覆盖 "
        f"{key_df.loc[key_df['指标'] == '五心烦热（含潮热/颧红等）', '99条阴虚火旺出现率'].iloc[0]:.2f}%，"
        "而舌红、脉细、苔少、脉细数等舌脉证据覆盖更高，说明多数记录的“阴虚火旺”"
        "主要由舌脉和口干口渴支持，并非每条都有完整的五心烦热表现。"
    )
    lines.append("")
    both_row = key_df[key_df["指标"] == "舌红且苔少（同时命中）"].iloc[0]
    lines.append(
        "- “舌红少苔”整词命中为 0，是因为原文通常写作“舌红、少苔”等分隔形式；"
        "按特征矩阵分开命中并取同时命中，共 "
        f"{both_row['99条阴虚火旺条数']} 条（{both_row['99条阴虚火旺出现率']:.1f}%），"
        "其中重标为肝肾阴虚的 35 条里有 "
        f"{both_row['99条中重标肝肾阴虚条数']} 条（{both_row['99条中重标肝肾阴虚出现率']:.1f}%）。"
    )
    lines.append("")

    lines.append("## 4. 与主要去向证型的特征对比")
    lines.append("")
    lines.append(
        "下表为 99 条中出现率最高的 15 个四诊概念，并对比重标后三个主要去向"
        "子组的出现率。完整 71 个概念见 `yin_fire_feature_prevalence.csv`。"
    )
    lines.append("")
    top = prevalence.head(15)
    feat_rows = []
    for _, r in top.iterrows():
        row = [
            r["四诊特征"],
            f"{r['99条阴虚火旺出现率']:.1f}%",
        ]
        for cls in DEST_MAIN:
            row.append(f"{r[f'99条中重标{cls}出现率']:.1f}%")
        feat_rows.append(row)
    lines.append(
        md_table(
            ["四诊特征", "99 条全部"] + [f"重标{cls}" for cls in DEST_MAIN],
            feat_rows,
        )
    )
    lines.append("")
    lines.append(
        "- 重标为热盛伤津的子组在口渴（100.0%）、苔干（11.5%）等热盛相关证据上"
        "相对更突出；重标为肝肾阴虚的子组在视物模糊（91.4%）、舌红（94.3%）、"
        "苔少（74.3%）、舌红且苔少（71.4%）等肝肾阴虚证据上更突出；"
        "重标为气阴两虚的子组在神疲乏力（100.0%）上完全覆盖，气虚证据更突出。"
    )
    lines.append("")

    lines.append("## 5. 结论与建模含义")
    lines.append("")
    lines.append(
        "1. 原“阴虚火旺证”不是无效标签，而是原数据集与 2024 指南命名体系不一致"
        "的代表性案例：阴虚火旺的临床证据在指南 9 类中被分散计入肝肾阴虚、"
        "热盛伤津、气阴两虚等方向。"
    )
    lines.append(
        "2. 99 条中有 93 条进入 6 类建模集，样本没有整体损失；2 条进入未建模的"
        "脾胃不和，4 条因评分证据不足待复核。"
    )
    lines.append(
        "3. 建模仍保持 6 类主要证型单标签方案，不新增“阴虚火旺证”第 7 类；"
        "论文方法部分应说明这一映射口径，并在局限中注明标签体系标准化会损失"
        "部分原始辨证信息。"
    )
    lines.append("")

    lines.append("## 6. 局限")
    lines.append("")
    lines.append("- 本分析基于自动评分与特征抽取规则，关键证候的临床判定需中医专业人员复核。")
    lines.append("- “阴虚火旺”在原数据集中是单标签，未提供兼夹证信息，无法估计其与 9 类证型的真实重叠比例。")
    lines.append("- 特征出现率受原记录书写详细程度影响，低出现率不等于临床不存在。")
    lines.append("")

    report = "\n".join(lines)
    out = os.path.join(OUT_DIR, "报告_阴虚火旺映射.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report)
    print("saved:", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_cjk_font()

    label, feat, final_ids = load_data()
    concepts = concept_columns(feat)
    yin = label[label["syndrome_original"] == ORIGINAL].copy()
    yin = yin.merge(feat, on=["user_id", "source"], how="left")
    missing = int(yin[concepts[0]].isna().sum())
    if missing:
        raise ValueError("阴虚火旺记录与特征矩阵关联缺失 %d 条" % missing)
    print("yin_fire rows:", len(yin))

    n = len(yin)
    n_valid = int((yin["syndrome_guideline"] != "待复核").sum())
    n_pending = n - n_valid
    n_final = int(yin["user_id"].astype(str).isin(final_ids).sum())

    dest = destination_table(yin, final_ids)
    prevalence = feature_prevalence(yin, feat, concepts, final_ids)
    key_df = key_evidence_table(yin)

    save_df(dest, "yin_fire_destination.csv")
    save_df(prevalence, "yin_fire_feature_prevalence.csv")
    save_df(key_df, "yin_fire_key_evidence.csv")

    pending = yin[yin["syndrome_guideline"] == "待复核"][
        ["user_id", "source", "syndrome_original", "syndrome_guideline", "top_scores", "n_eligible"]
    ].copy()
    save_df(pending, "yin_fire_pending_cases.csv")

    n_sub = {}
    for cls in DEST_MAIN:
        n_sub[cls] = int((yin["syndrome_guideline"] == cls).sum())

    plot_destination(dest, n)
    plot_feature_heatmap(prevalence, n, n_sub)
    plot_key_evidence(key_df, n_sub)

    build_report(
        n,
        n_valid,
        n_pending,
        n_final,
        dest,
        prevalence,
        key_df,
        n_sub,
    )


if __name__ == "__main__":
    main()
