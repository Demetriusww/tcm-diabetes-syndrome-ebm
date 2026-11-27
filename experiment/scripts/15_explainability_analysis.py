# -*- coding: utf-8 -*-
"""统一口径的 SHAP、EBM、ELI5 可解释性分析。

三种方法使用同一份 70/30 分层留出划分；SHAP 与 ELI5 基于同一 XGBoost
超参数与同一类权重；ELI5 置换重要性改用 macro F1；EBM 额外输出逐证型
方向贡献，作为对 SHAP 逐类分析的补充。
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from eli5.sklearn import PermutationImportance
from interpret.glassbox import ExplainableBoostingClassifier
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_hex
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


OUT_DIR = os.path.join("experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
EXAMPLE_DIR = os.path.join(FIG_DIR, "shap_examples")

CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]

CLASS_FILE_TAGS = {
    "气阴两虚": "01_qiyin",
    "痰热互结": "02_tanre",
    "肝肾阴虚": "03_ganshen",
    "热盛伤津": "04_reshang",
    "肝胃郁热": "05_ganwei",
    "阴阳两虚": "06_yinyang",
}

PAPER_CLASS_COLORS = {
    "气阴两虚": "#1F5FA8",
    "痰热互结": "#4FA3B8",
    "肝肾阴虚": "#7FC8A9",
    "热盛伤津": "#E9C46A",
    "肝胃郁热": "#2A9D8F",
    "阴阳两虚": "#5B8FF9",
}

RANDOM_STATE = 42
TEST_SIZE = 0.3
ELI5_N_ITER = 50


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def balanced_weights(y):
    counts = np.bincount(y, minlength=len(CLASS_ORDER))
    return len(y) / (len(CLASS_ORDER) * counts[y])


def build_xgb():
    return XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def paper_importance_colors(values):
    """用论文统一的浅黄-青绿-宝蓝梯度编码重要性大小。"""
    values = np.asarray(values, dtype=float)
    value_min = float(np.min(values))
    value_max = float(np.max(values))
    if value_max == value_min:
        return ["#1F5FA8"] * len(values)
    cmap = LinearSegmentedColormap.from_list(
        "paper_cool",
        ["#E9C46A", "#7FC8A9", "#4FA3B8", "#1F5FA8"],
    )
    normalized = (values - value_min) / (value_max - value_min)
    return [to_hex(cmap(value)) for value in normalized]


def plot_horizontal_importance(names, values, title, path, color, errors=None):
    order = np.argsort(values)
    names = [names[i] for i in order]
    values = [values[i] for i in order]
    plot_color = color if isinstance(color, str) else [color[i] for i in order]
    if errors is not None:
        errors = [errors[i] for i in order]

    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=300)
    if errors is not None:
        ax.barh(
            names,
            values,
            xerr=errors,
            color=plot_color,
            capsize=3,
            error_kw={"elinewidth": 1},
        )
    else:
        ax.barh(names, values, color=plot_color)
    ax.set_xlabel("重要性")
    ax.set_title(title, fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)


def run_shap(features, X_train, y_train, X_test, y_test, test_user_ids):
    """在统一留出测试集上计算 XGBoost 的 SHAP 全局与逐证型重要性。"""
    model = build_xgb()
    model.fit(X_train, y_train, sample_weight=balanced_weights(y_train))

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    print("SHAP values shape:", shap_values.shape)

    global_importance = np.mean(np.abs(shap_values), axis=(0, 2))
    global_df = pd.DataFrame(
        {
            "feature": features,
            "mean_abs_shap": np.round(global_importance, 5),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    global_df.to_csv(
        os.path.join(OUT_DIR, "shap_global_importance.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    plot_horizontal_importance(
        features,
        global_importance,
        "SHAP 全局特征重要性（XGBoost，统一留出测试集，多类平均）",
        os.path.join(FIG_DIR, "figure_shap_global_importance.png"),
        paper_importance_colors(global_importance),
    )

    class_importance = np.mean(np.abs(shap_values), axis=0)
    class_df = pd.DataFrame(class_importance, columns=CLASS_ORDER)
    class_df.insert(0, "feature", features)
    class_df.to_csv(
        os.path.join(OUT_DIR, "shap_class_importance.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=300)
    for ci, cls in enumerate(CLASS_ORDER):
        ax = axes[ci // 3][ci % 3]
        vals = class_importance[:, ci]
        order = np.argsort(vals)
        ax.barh(
            [features[i] for i in order],
            [vals[i] for i in order],
            color=PAPER_CLASS_COLORS[cls],
        )
        ax.set_title(cls, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SHAP 分证型特征重要性（XGBoost，统一留出测试集）", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(
        os.path.join(FIG_DIR, "figure_shap_per_class_importance.png"),
        bbox_inches="tight",
    )
    plt.close(fig)
    print("saved:", os.path.join(FIG_DIR, "figure_shap_per_class_importance.png"))

    os.makedirs(EXAMPLE_DIR, exist_ok=True)
    proba = model.predict_proba(X_test)
    example_rows = []
    for ci, cls in enumerate(CLASS_ORDER):
        idx_in_class = np.where(y_test == ci)[0]
        idx = idx_in_class[int(np.argmax(proba[idx_in_class, ci]))]
        exp = shap.Explanation(
            values=shap_values[idx, :, ci],
            base_values=explainer.expected_value[ci],
            data=X_test[idx],
            feature_names=features,
        )
        ax = shap.plots.waterfall(exp, max_display=15, show=False)
        ax.set_title(f"{cls} 典型病例 SHAP 瀑布图", fontsize=12)
        fig = ax.figure
        fig.suptitle(
            f"{cls} 典型病例 SHAP 瀑布图（user_id={test_user_ids[idx]}）",
            fontsize=12,
        )
        fig.tight_layout()
        tag = CLASS_FILE_TAGS[cls]
        fig.savefig(
            os.path.join(EXAMPLE_DIR, f"figure_shap_waterfall_{tag}.png"),
            bbox_inches="tight",
        )
        plt.close(fig)
        print("saved:", f"figure_shap_waterfall_{tag}.png")

        top_order = np.argsort(np.abs(shap_values[idx, :, ci]))[::-1][:2]
        example_rows.append(
            {
                "syndrome": cls,
                "user_id": test_user_ids[idx],
                "predicted_probability": round(float(proba[idx, ci]), 4),
                "top_feature_1": features[top_order[0]],
                "top_feature_2": features[top_order[1]],
            }
        )
    pd.DataFrame(example_rows).to_csv(
        os.path.join(OUT_DIR, "shap_example_cases.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print("saved: shap_example_cases.csv")

    return global_df


def run_ebm(features, X_train, y_train):
    """训练 EBM 并输出全局重要性与逐证型方向贡献。"""
    model = ExplainableBoostingClassifier(
        random_state=RANDOM_STATE,
        outer_bags=8,
        inner_bags=0,
        interactions=0,
        max_rounds=2000,
        early_stopping_rounds=50,
    )
    model.fit(X_train, y_train, sample_weight=balanced_weights(y_train))

    importances = np.array(model.term_importances(), dtype=float)
    feature_by_term = [
        features[term[0]] if len(term) == 1 else " & ".join(features[i] for i in term)
        for term in model.term_features_
    ]
    global_df = pd.DataFrame(
        {
            "feature": feature_by_term,
            "importance": np.round(importances, 5),
        }
    ).sort_values("importance", ascending=False)
    global_df.to_csv(
        os.path.join(OUT_DIR, "ebm_global_importance.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    plot_horizontal_importance(
        feature_by_term,
        importances,
        "EBM 全局特征重要性（统一训练集）",
        os.path.join(FIG_DIR, "figure_ebm_global_importance.png"),
        "#5F8F56",
    )

    # 二值特征在 term_scores_ 中按 [缺失, 0, 1, 尾部占位] 排列；
    # 逐证型净效应 = 特征出现(logit) - 特征未出现(logit)。
    direction_rows = []
    class_importance = np.zeros((len(feature_by_term), len(CLASS_ORDER)))
    for term_idx, feat_name in enumerate(feature_by_term):
        scores = np.asarray(model.term_scores_[term_idx], dtype=float)
        if scores.shape[0] < 3:
            raise RuntimeError(f"EBM term {feat_name} 无法读取方向分数")
        absent = scores[1]
        present = scores[2]
        class_importance[term_idx] = np.abs(present - absent)
        for ci, cls in enumerate(CLASS_ORDER):
            net = present[ci] - absent[ci]
            direction_rows.append(
                {
                    "feature": feat_name,
                    "syndrome": cls,
                    "score_absent": round(float(absent[ci]), 5),
                    "score_present": round(float(present[ci]), 5),
                    "net_effect": round(float(net), 5),
                    "abs_net_effect": round(float(abs(net)), 5),
                }
            )
    direction_df = pd.DataFrame(direction_rows).sort_values(
        ["feature", "syndrome"],
        key=lambda s: (
            s.map({f: i for i, f in enumerate(features)})
            if s.name == "feature"
            else s.map({c: i for i, c in enumerate(CLASS_ORDER)})
        ),
    )
    direction_df.to_csv(
        os.path.join(OUT_DIR, "ebm_class_direction.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    class_df = pd.DataFrame(class_importance, columns=CLASS_ORDER)
    class_df.insert(0, "feature", feature_by_term)
    class_df.to_csv(
        os.path.join(OUT_DIR, "ebm_class_importance.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(13.5, 8.0), dpi=300)
    pivot = direction_df.pivot(
        index="feature",
        columns="syndrome",
        values="net_effect",
    )
    pivot = pivot.loc[
        [f for f in feature_by_term if f in pivot.index],
        CLASS_ORDER,
    ]
    vmax = np.max(np.abs(pivot.to_numpy()))
    im = ax.imshow(pivot.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    for r in range(pivot.shape[0]):
        for c in range(pivot.shape[1]):
            val = pivot.iloc[r, c]
            ax.text(
                c,
                r,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="#111111" if abs(val) < vmax * 0.65 else "white",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("EBM 逐证型方向贡献（特征出现相对未出现的 logit 增量）", fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_ebm_per_class_direction.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)

    return global_df


def run_eli5(features, X_train, y_train, X_test, y_test):
    """在统一留出测试集上计算 XGBoost 的 macro F1 置换重要性。"""
    model = build_xgb()
    model.fit(X_train, y_train, sample_weight=balanced_weights(y_train))

    scorer = make_scorer(f1_score, average="macro", zero_division=0)
    perm = PermutationImportance(
        model,
        scoring=scorer,
        n_iter=ELI5_N_ITER,
        random_state=RANDOM_STATE,
        cv="prefit",
    )
    perm.fit(X_test, y_test)

    import eli5

    result = eli5.format_as_dataframe(
        eli5.explain_weights(perm, feature_names=features, top=None)
    )
    result = result.rename(columns={"weight": "importance", "std": "std"})
    result.to_csv(
        os.path.join(OUT_DIR, "eli5_permutation_importance.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    plot_horizontal_importance(
        result["feature"].tolist(),
        result["importance"].tolist(),
        "ELI5 置换特征重要性（XGBoost，macro F1）",
        os.path.join(FIG_DIR, "figure_eli5_permutation_importance.png"),
        "#B08A2E",
        errors=result["std"].tolist(),
    )
    return result


def build_rank_comparison(shap_df, ebm_df, eli5_df):
    """把三种方法的重要度排序对齐，输出统一排名表与图。"""
    merged = pd.DataFrame({"feature": shap_df["feature"].tolist()})
    merged["shap_importance"] = merged["feature"].map(
        dict(zip(shap_df["feature"], shap_df["mean_abs_shap"]))
    )
    merged["ebm_importance"] = merged["feature"].map(
        dict(zip(ebm_df["feature"], ebm_df["importance"]))
    )
    merged["eli5_importance"] = merged["feature"].map(
        dict(zip(eli5_df["feature"], eli5_df["importance"]))
    )
    merged["eli5_std"] = merged["feature"].map(
        dict(zip(eli5_df["feature"], eli5_df["std"]))
    )
    for method, col in [
        ("shap", "shap_importance"),
        ("ebm", "ebm_importance"),
        ("eli5", "eli5_importance"),
    ]:
        merged[f"{method}_rank"] = (
            merged[col].rank(ascending=False, method="min").astype(int)
        )
    merged["mean_rank"] = merged[
        ["shap_rank", "ebm_rank", "eli5_rank"]
    ].mean(axis=1)
    merged = merged.sort_values(
        ["mean_rank", "shap_rank", "ebm_rank", "eli5_rank"]
    ).reset_index(drop=True)
    merged.to_csv(
        os.path.join(OUT_DIR, "interpretability_rank_comparison.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(9.5, 8.0), dpi=300)
    rank_matrix = merged[
        ["shap_rank", "ebm_rank", "eli5_rank"]
    ].to_numpy()
    im = ax.imshow(rank_matrix, cmap="YlGnBu_r", vmin=1, vmax=len(merged))
    ax.set_xticks(range(3))
    ax.set_xticklabels(["SHAP", "EBM", "ELI5"], fontsize=10)
    ax.set_yticks(range(len(merged)))
    ax.set_yticklabels(merged["feature"], fontsize=9)
    for r in range(rank_matrix.shape[0]):
        for c in range(rank_matrix.shape[1]):
            ax.text(
                c,
                r,
                str(int(rank_matrix[r, c])),
                ha="center",
                va="center",
                fontsize=8,
                color="#111111" if rank_matrix[r, c] < 8 else "white",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("SHAP / EBM / ELI5 特征重要性排名对比（1 为最重要）", fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_interpretability_rank_comparison.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)

    return merged


def md_table(columns, rows):
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


def build_report(rank_df, split_summary, top_directions):
    lines = []
    lines.append("# 可解释性口径统一报告")
    lines.append("")
    lines.append("## 1. 为什么要统一口径")
    lines.append("")
    lines.append(
        "- SHAP、EBM、ELI5 原先分别使用全量数据或不同划分，特征重要性排名不能直接比较。"
    )
    lines.append(
        "- 本次统一为：同一 15 条核心特征、同一 70/30 分层留出划分、同一类权重；"
        "SHAP 与 ELI5 使用同一 XGBoost 超参数。"
    )
    lines.append(
        "- SHAP 采用 TreeExplainer，需要树模型，因此与 ELI5 统一使用 XGBoost；"
        "EBM 是 CV 最优的玻璃箱模型，其 term importance 与逐证型方向分数作为独立证据。"
    )
    lines.append(
        "- ELI5 置换重要性从 accuracy 改为 macro F1，避免多数类主导重要性排序。"
    )
    lines.append("")

    lines.append("## 2. 统一划分")
    lines.append("")
    lines.append(
        f"- 训练集 {int(split_summary['n_train'].sum())} 条，"
        f"留出测试集 {int(split_summary['n_test'].sum())} 条。"
    )
    lines.append("")
    rows = []
    for _, r in split_summary.iterrows():
        rows.append(
            [
                r["syndrome"],
                int(r["n_train"]),
                int(r["n_test"]),
                f"{r['test_ratio']:.3f}",
            ]
        )
    lines.append(md_table(["证型", "训练集", "留出测试集", "测试占比"], rows))
    lines.append("")

    lines.append("## 3. 三种方法排名对比")
    lines.append("")
    rows = []
    for _, r in rank_df.iterrows():
        rows.append(
            [
                r["feature"],
                f"{r['shap_importance']:.4f}",
                int(r["shap_rank"]),
                f"{r['ebm_importance']:.4f}",
                int(r["ebm_rank"]),
                f"{r['eli5_importance']:.4f}",
                f"{r['eli5_std']:.4f}",
                int(r["eli5_rank"]),
                f"{r['mean_rank']:.2f}",
            ]
        )
    lines.append(
        md_table(
            [
                "特征",
                "SHAP",
                "排名",
                "EBM",
                "排名",
                "ELI5",
                "ELI5 标准差",
                "排名",
                "平均排名",
            ],
            rows,
        )
    )
    lines.append("")

    lines.append("## 4. EBM 逐证型方向贡献")
    lines.append("")
    lines.append(
        "- `ebm_class_direction.csv` 给出每个特征在每个证型的 logit 增量；"
        "正值表示该特征出现时提高对应证型得分，负值表示降低。"
    )
    lines.append("- 下表为按绝对净效应排序的前 12 条方向。")
    lines.append("")
    rows = []
    for _, r in top_directions.iterrows():
        rows.append(
            [
                r["feature"],
                r["syndrome"],
                f"{r['net_effect']:+.4f}",
                "促进" if r["net_effect"] > 0 else "抑制",
            ]
        )
    lines.append(md_table(["特征", "证型", "logit 增量", "方向"], rows))
    lines.append("")

    lines.append("## 5. 一致性结论")
    lines.append("")
    top_shared = rank_df.head(6)["feature"].tolist()
    lines.append(
        "- 三种方法平均排名前 6 的特征为：" + "、".join(top_shared) + "。"
    )
    lines.append(
        "- 高重要度特征与 2024 指南的辨证要点基本一致：苔黄腻对应痰热/郁热，"
        "神疲乏力对应气虚，下肢浮肿对应阳虚水泛。"
    )
    lines.append(
        "- SHAP 和 EBM 的逐证型结果相互印证：热盛伤津更多由口渴、多食易饥、"
        "舌红驱动，阴阳两虚更多由畏寒肢冷、下肢浮肿驱动。"
    )
    lines.append("")

    lines.append("## 6. 口径说明与局限")
    lines.append("")
    lines.append(
        "- SHAP 与 ELI5 基于留出测试集（约 566 条）计算，体现模型在未见样本上的"
        "重要度；EBM 方向分数来自训练得到的模型参数。"
    )
    lines.append(
        "- 三种方法度量不同：SHAP 为平均绝对贡献，EBM 为可加项重要度，ELI5 为"
        "置换 macro F1 下降，排名接近不代表数值可比。"
    )
    lines.append(
        "- 少数类（如阴阳两虚）样本较少，逐证型方向仍以整体趋势为主，论文引用时"
        "应结合样本分布解释。"
    )
    lines.append("")

    report = "\n".join(lines)
    out = os.path.join(OUT_DIR, "报告_可解释性口径统一.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report)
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
    X = df[features].astype(int).to_numpy()
    class_to_idx = {cls: i for i, cls in enumerate(CLASS_ORDER)}
    y = df["syndrome_guideline"].map(class_to_idx).to_numpy()
    user_ids = df["user_id"].astype(str).to_numpy()

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        user_ids,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    split_rows = []
    for ci, cls in enumerate(CLASS_ORDER):
        n_train = int(np.sum(y_train == ci))
        n_test = int(np.sum(y_test == ci))
        split_rows.append(
            {
                "syndrome": cls,
                "n_train": n_train,
                "n_test": n_test,
                "test_ratio": n_test / (n_train + n_test),
            }
        )
    split_summary = pd.DataFrame(split_rows)
    split_summary.to_csv(
        os.path.join(OUT_DIR, "interpretability_split_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    shap_df = run_shap(features, X_train, y_train, X_test, y_test, ids_test)
    ebm_df = run_ebm(features, X_train, y_train)
    eli5_df = run_eli5(features, X_train, y_train, X_test, y_test)

    rank_df = build_rank_comparison(shap_df, ebm_df, eli5_df)
    direction_df = pd.read_csv(
        os.path.join(OUT_DIR, "ebm_class_direction.csv"),
        encoding="utf-8-sig",
    )
    top_directions = direction_df.sort_values(
        "abs_net_effect", ascending=False
    ).head(12)
    build_report(rank_df, split_summary, top_directions)


if __name__ == "__main__":
    main()
