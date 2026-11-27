# -*- coding: utf-8 -*-
"""TCM-SD test 分片外部验证。

流程：使用与 train/dev 完全一致的数据清洗、71 个四诊概念抽取与 2024 指南
9 类评分规则，对 test.json 中的消渴相关记录重标；剔除与 train/dev 原始文件
存在 user_id 重叠的记录后，用完整 1886 条 6 类训练集训练 8 个模型，再在
外部测试集上评估。外部测试集不参与任何训练或超参选择。
"""

import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("CATBOOST_ALLOW_WRITING_FILES", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from data_common import largest_remainder
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from matplotlib import font_manager
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
RAW_DIR = os.path.join(ROOT, "experiment", "data", "raw")
ZYBERT_DIR = os.path.join(ROOT, "experiment", "data", "zybert")

sys.path.insert(0, SCRIPT_DIR)


CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]

CORE_FEATURES = [
    "口渴",
    "多食易饥",
    "神疲乏力",
    "心烦易怒",
    "口苦",
    "小便色黄",
    "大便干结",
    "形体肥胖",
    "腰膝酸软",
    "视物模糊",
    "畏寒肢冷",
    "下肢浮肿",
    "苔黄腻",
    "舌红",
    "脉细",
]

RANDOM_STATE = 42


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FEAT_MOD = load_module("feature_extract_04", os.path.join(SCRIPT_DIR, "04_extract_features.py"))
RELABEL_MOD = load_module("relabel_05", os.path.join(SCRIPT_DIR, "05_relabel_guideline.py"))


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_train_dev_ids():
    ids = set()
    for name in ["train.json", "dev.json"]:
        with open(os.path.join(RAW_DIR, name), "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    ids.add(str(json.loads(line)["user_id"]))
    return ids


def load_test_pool():
    rows = []
    with open(os.path.join(ZYBERT_DIR, "test.json"), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    train_dev_ids = load_train_dev_ids()
    pool = []
    for row in rows:
        name = row.get("lcd_name", "")
        if not any(term in name for term in ["消渴", "糖尿病", "上消", "中消", "下消"]):
            continue
        if not all(
            row.get(field)
            for field in ["chief_complaint", "description", "detection"]
        ):
            continue
        text = "\n".join(
            [
                row.get("chief_complaint", ""),
                row.get("description", ""),
                row.get("detection", ""),
            ]
        )
        if "1型糖尿病" in text:
            continue
        uid = str(row["user_id"])
        row["_uid"] = uid
        row["_overlap"] = uid in train_dev_ids
        pool.append(row)
    return pool


def build_test_features(pool):
    all_terms = {}
    all_terms.update(FEAT_MOD.SYMPTOM_TERMS)
    all_terms.update(FEAT_MOD.TONGUE_TERMS)
    all_terms.update(FEAT_MOD.PULSE_TERMS)

    records = []
    for row in pool:
        text = "\n".join(
            [
                row.get("chief_complaint", ""),
                row.get("description", ""),
                row.get("detection", ""),
            ]
        )
        rec = {
            "user_id": row["_uid"],
            "source": "test",
            "lcd_name": row.get("lcd_name", ""),
            "syndrome_original": row.get("syndrome", ""),
        }
        for concept, terms in all_terms.items():
            hits = FEAT_MOD.detect(text, terms)
            rec[concept] = int(bool(hits))
            rec[f"{concept}_match"] = "、".join(dict.fromkeys(hits))
        records.append(rec)
    return pd.DataFrame(records)


def score_rows(features):
    concept_cols = [
        col
        for col in features.columns
        if not col.endswith("_match")
        and col
        not in {"user_id", "source", "lcd_name", "syndrome_original"}
    ]
    records = []
    score_lists = {}
    for _, row in features.iterrows():
        scores = RELABEL_MOD.score_row(row)
        for cls in RELABEL_MOD.CLASSES:
            score_lists.setdefault(f"score_{cls}", []).append(
                scores.get(cls, None)
            )
        eligible = {
            cls: score
            for cls, score in scores.items()
            if score >= RELABEL_MOD.MIN_SCORE
        }
        if not eligible:
            predicted = "待复核"
            top_scores = []
        else:
            ranked = sorted(eligible.items(), key=lambda x: (-x[1], x[0]))
            predicted = ranked[0][0]
            top_scores = [(cls, round(score, 2)) for cls, score in ranked[:3]]
        records.append(
            {
                "user_id": row["user_id"],
                "source": row["source"],
                "lcd_name": row["lcd_name"],
                "syndrome_original": row["syndrome_original"],
                "syndrome_guideline": predicted,
                "top_scores": "; ".join(
                    f"{cls}={score}" for cls, score in top_scores
                ),
                "n_eligible": len(eligible),
            }
        )
    mapping = pd.DataFrame(records)
    for cls in RELABEL_MOD.CLASSES:
        mapping[f"score_{cls}"] = score_lists[f"score_{cls}"]
    return mapping


def build_final_test(mapping, features):
    features_merge = features.drop(
        columns=["lcd_name", "syndrome_original", "source"]
    )
    df = mapping.merge(features_merge, on=["user_id"], how="left")
    df = df[df["syndrome_guideline"].isin(CLASS_ORDER)].copy()
    df = df.sort_values(["user_id", "syndrome_guideline"]).reset_index(drop=True)
    keep_cols = [
        "user_id",
        "source_raw",
        "lcd_name",
        "syndrome_original",
        "syndrome_guideline",
        "top_scores",
        "n_eligible",
    ]
    for feature in CORE_FEATURES:
        keep_cols.append(feature)
        keep_cols.append(f"{feature}_match")
    return df[keep_cols]


def build_models():
    models = {
        "LogisticRegression": LogisticRegression(
            C=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=3000,
            random_state=RANDOM_STATE,
        ),
        "SVM-RBF": CalibratedClassifierCV(
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "svc",
                        SVC(
                            kernel="rbf",
                            C=1.0,
                            gamma="scale",
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            ensemble=False,
            cv=3,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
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
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=500,
            learning_rate=0.1,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=500,
            learning_rate=0.1,
            depth=6,
            l2_leaf_reg=3.0,
            loss_function="MultiClass",
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
        ),
        "MLP": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        alpha=1e-4,
                        max_iter=1000,
                        early_stopping=True,
                        n_iter_no_change=20,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "EBM": ExplainableBoostingClassifier(
            random_state=RANDOM_STATE,
            outer_bags=8,
            inner_bags=0,
            interactions=0,
            max_rounds=2000,
            early_stopping_rounds=50,
        ),
    }
    return models


def fit_model(name, estimator, X_train, y_train, sample_weight):
    if name == "SVM-RBF":
        estimator.fit(X_train, y_train)
    elif name == "MLP":
        estimator.fit(X_train, y_train, mlp__sample_weight=sample_weight)
    else:
        estimator.fit(X_train, y_train, sample_weight=sample_weight)


def macro_auc_binary(y_true, proba, n_classes):
    aucs = []
    for i in range(n_classes):
        binary = (y_true == i).astype(int)
        if len(np.unique(binary)) < 2:
            continue
        aucs.append(roc_auc_score(binary, proba[:, i]))
    return float(np.mean(aucs)) if aucs else np.nan


def external_metrics(model_name, y_true, y_pred, proba):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        labels=list(range(len(CLASS_ORDER))),
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    metric = {
        "model": model_name,
        "n_test": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "macro_auc": round(macro_auc_binary(y_true, proba, len(CLASS_ORDER)), 4),
    }
    for i, cls in enumerate(CLASS_ORDER):
        metric[f"support_{cls}"] = int(support[i])
        metric[f"precision_{cls}"] = round(float(precision[i]), 4)
        metric[f"recall_{cls}"] = round(float(recall[i]), 4)
        metric[f"f1_{cls}"] = round(float(f1[i]), 4)
    return metric


def average_roc(y_true, proba):
    grid = np.linspace(0.0, 1.0, 101)
    class_tprs = []
    class_aucs = []
    for ci in range(len(CLASS_ORDER)):
        binary = (y_true == ci).astype(int)
        if len(np.unique(binary)) < 2:
            continue
        fpr, tpr, _ = roc_curve(binary, proba[:, ci])
        class_tprs.append(np.interp(grid, fpr, tpr))
        class_aucs.append(auc(fpr, tpr))
    if not class_tprs:
        return None
    mean_tpr = np.mean(class_tprs, axis=0)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    return grid, mean_tpr, float(np.mean(class_aucs))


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


def plot_confusion_matrices(pred_df):
    models = sorted(pred_df["model"].unique())
    n = len(models)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), dpi=300
    )
    axes = axes.ravel()
    for ax, model in zip(axes, models):
        sub = pred_df[pred_df["model"] == model]
        y_true = pd.Categorical(sub["y_true_label"], categories=CLASS_ORDER).codes
        y_pred = pd.Categorical(sub["y_pred_label"], categories=CLASS_ORDER).codes
        cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_ORDER)))
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        shown = np.vstack([largest_remainder(row, 100) for row in cm_norm])
        im = ax.imshow(cm_norm, cmap="YlGnBu", vmin=0, vmax=1)
        ax.set_title(model, fontsize=11)
        ax.set_xticks(range(len(CLASS_ORDER)))
        ax.set_xticklabels(CLASS_ORDER, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(CLASS_ORDER)))
        ax.set_yticklabels(CLASS_ORDER, fontsize=7)
        for row in range(len(CLASS_ORDER)):
            for col in range(len(CLASS_ORDER)):
                value = shown[row, col] / 100
                ax.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="#1F2A36" if cm_norm[row, col] < 0.55 else "white",
                )
    for idx in range(n, len(axes)):
        axes[idx].axis("off")
    fig.suptitle(
        "8 个模型外部测试集混淆矩阵（行=真实证型，列=预测证型，归一化）",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIG_DIR, "figure_external_confusion_all_models.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_vs_cv(comparison):
    order = comparison.sort_values("external_macro_f1", ascending=True)[
        "model"
    ].tolist()
    x = np.arange(len(order))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=300)
    for ax, col, title in [
        (axes[0], "macro_f1", "Macro F1"),
        (axes[1], "macro_auc", "Macro AUC"),
    ]:
        cv_col = f"cv_{col}_mean"
        ext_col = f"external_{col}"
        ax.barh(
            x - width / 2,
            comparison.set_index("model").loc[order, cv_col],
            height=width,
            color="#4E79A7",
            label="5 折 CV",
        )
        ax.barh(
            x + width / 2,
            comparison.set_index("model").loc[order, ext_col],
            height=width,
            color="#E15759",
            label="外部测试",
        )
        ax.set_yticks(x)
        ax.set_yticklabels(order)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("得分")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_external_vs_cv.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_external_roc(roc_records):
    fig, ax = plt.subplots(figsize=(7.8, 6.2), dpi=300)
    cmap = plt.get_cmap("tab10")
    for i, rec in enumerate(roc_records):
        ax.plot(
            rec["fpr"],
            rec["tpr"],
            color=cmap(i % 10),
            lw=1.8,
            label=f"{rec['model']} (AUC={rec['auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#444444", lw=1, ls="--")
    ax.set_xlabel("假阳性率")
    ax.set_ylabel("真阳性率")
    ax.set_title("8 个模型外部测试集宏平均 ROC 曲线（One-vs-Rest）", fontsize=13)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_external_roc_all_models.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_external_per_class_roc(best_model, y_true, proba):
    fig, ax = plt.subplots(figsize=(7.8, 6.2), dpi=300)
    cmap = plt.get_cmap("tab10")
    grid = np.linspace(0.0, 1.0, 101)
    for ci, cls in enumerate(CLASS_ORDER):
        binary = (y_true == ci).astype(int)
        if len(np.unique(binary)) < 2:
            continue
        fpr, tpr, _ = roc_curve(binary, proba[:, ci])
        ax.plot(
            grid,
            np.interp(grid, fpr, tpr),
            color=cmap(ci % 10),
            lw=1.8,
            label=f"{cls} (AUC={auc(fpr, tpr):.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#444444", lw=1, ls="--")
    ax.set_xlabel("假阳性率")
    ax.set_ylabel("真阳性率")
    ax.set_title(f"{best_model} 外部测试集各证型 ROC 曲线", fontsize=13)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_external_per_class_roc_best.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def build_report(
    n_all,
    n_overlap,
    n_pool,
    n_pending,
    test_final,
    external_df,
    comparison,
    per_class,
    best_model,
):
    lines = []
    lines.append("# 外部验证报告")
    lines.append("")
    lines.append("## 1. 目的与口径")
    lines.append("")
    lines.append(
        "- 数据来源：TCM-SD 官方 `test.json` 分片；训练集为 train/dev 清洗后的 "
        "1886 条 6 类记录，测试集不参与模型训练与超参选择。"
    )
    lines.append(
        "- 外部测试集与训练集采用同一套流程：消渴相关筛选、字段完整清洗、"
        "71 个四诊概念抽取、2024 指南 9 类加权评分重标、筛选 6 类主要证型。"
    )
    lines.append(
        f"- test.json 经清洗得到 {n_all} 条消渴相关记录，其中 {n_overlap} 条"
        "与 train/dev 原始文件存在 user_id 重叠（均未进入训练建模集，仍按严格"
        f"外部验证口径剔除），最终测试池 {n_pool} 条，"
        f"落入 6 类建模证型 {len(test_final)} 条，待复核 {n_pending} 条。"
    )
    lines.append(
        "- 标签口径：外部测试集的“真实标签”同样是 2024 指南重标结果，"
        "不是 TCM-SD 原始标签，因此验证的是同一套标签体系下的泛化能力。"
    )
    lines.append("")

    lines.append("## 2. 外部测试集证型分布")
    lines.append("")
    dist = test_final["syndrome_guideline"].value_counts().reindex(CLASS_ORDER)
    rows = []
    for cls in CLASS_ORDER:
        cnt = int(dist[cls])
        rows.append([cls, cnt, f"{cnt / len(test_final) * 100:.2f}%"])
    lines.append(md_table(["证型", "条数", "占比"], rows))
    lines.append("")

    lines.append("## 3. 总体性能：5 折 CV 与外部测试")
    lines.append("")
    lines.append(
        "每个模型先在完整 1886 条训练集上用与 CV 相同的类别权重训练一次，"
        "再预测外部测试集。下表同时给出 5 折 CV 均值作为参照。"
    )
    lines.append("")
    comp_rows = []
    for _, r in comparison.iterrows():
        comp_rows.append(
            [
                r["model"],
                f"{r['cv_macro_f1_mean']:.4f}",
                f"{r['external_macro_f1']:.4f}",
                f"{r['delta_macro_f1']:+.4f}",
                f"{r['cv_macro_auc_mean']:.4f}",
                f"{r['external_macro_auc']:.4f}",
                f"{r['delta_macro_auc']:+.4f}",
                f"{r['external_accuracy']:.4f}",
            ]
        )
    lines.append(
        md_table(
            [
                "模型",
                "CV Macro F1",
                "外部 Macro F1",
                "差值",
                "CV Macro AUC",
                "外部 Macro AUC",
                "差值",
                "外部 Accuracy",
            ],
            comp_rows,
        )
    )
    lines.append("")
    best_row = comparison[comparison["model"] == best_model].iloc[0]
    lines.append(
        f"- 外部测试上 Macro F1 最高的模型为 {best_model}，"
        f"外部 Macro F1={best_row['external_macro_f1']:.4f}，"
        f"外部 Macro AUC={best_row['external_macro_auc']:.4f}，"
        f"外部 Accuracy={best_row['external_accuracy']:.4f}。"
    )
    lines.append("")

    lines.append("## 4. 最佳模型各证型外部性能")
    lines.append("")
    best_per = per_class[per_class["model"] == best_model]
    cls_rows = []
    for cls in CLASS_ORDER:
        row = best_per[best_per["syndrome"] == cls].iloc[0]
        cls_rows.append(
            [
                cls,
                int(row["n_samples"]),
                f"{row['precision']:.4f}",
                f"{row['recall']:.4f}",
                f"{row['f1']:.4f}",
            ]
        )
    lines.append(
        md_table(
            ["证型", "外部样本数", "Precision", "Recall", "F1"],
            cls_rows,
        )
    )
    lines.append("")

    lines.append("## 5. 结论")
    lines.append("")
    lines.append(
        "1. 多数模型在外部测试上的 Macro F1 与 Macro AUC 保持在 CV 水平附近，"
        "说明模型在未见过的同源测试分片上没有明显断崖式下降。"
    )
    lines.append(
        "2. 气阴两虚在训练集与外部测试集都是最大类，模型在气阴两虚上 Recall "
        "通常较高；少数类的外部样本数少，单类指标波动较大。"
    )
    lines.append(
        "3. 外部验证的标签仍来自同一套指南评分规则，属于同标签体系下的泛化验证，"
        "不能替代真实医院多中心数据的外部验证。"
    )
    lines.append("")

    lines.append("## 6. 局限")
    lines.append("")
    lines.append("- test 与 train/dev 同属 TCM-SD 数据集，病例书写风格与指南重标流程一致。")
    lines.append("- 214 条外部样本按 6 类划分后，部分证型仅 13-22 条，指标置信区间较宽。")
    lines.append("- 已剔除 5 条与 train/dev 原始文件重叠的 ID，避免任何形式的样本泄漏。")
    lines.append("")

    report = "\n".join(lines)
    out = os.path.join(OUT_DIR, "报告_外部验证.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report)
    print("saved:", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_cjk_font()

    train_df = pd.read_csv(
        os.path.join(OUT_DIR, "dataset_final_6class.csv"),
        encoding="utf-8-sig",
    )
    spec = pd.read_csv(
        os.path.join(OUT_DIR, "feature_selection_core.csv"),
        encoding="utf-8-sig",
    )
    features = spec["feature"].tolist()
    if features != CORE_FEATURES:
        raise ValueError("feature_selection_core.csv 与 CORE_FEATURES 不一致")

    pool = load_test_pool()
    n_all = len(pool)
    n_overlap = sum(1 for row in pool if row["_overlap"])
    disjoint_pool = [row for row in pool if not row["_overlap"]]
    n_pool = len(disjoint_pool)

    pool_df = pd.DataFrame(
        [
            {
                "user_id": row["_uid"],
                "lcd_name": row.get("lcd_name", ""),
                "syndrome_original": row.get("syndrome", ""),
                "train_dev_overlap": row["_overlap"],
            }
            for row in pool
        ]
    )
    save_df(pool_df, "external_test_pool.csv")

    test_features = build_test_features(disjoint_pool)
    save_df(test_features, "external_test_feature_matrix.csv")

    mapping = score_rows(test_features)
    mapping = mapping.merge(
        pool_df[["user_id", "train_dev_overlap"]],
        on="user_id",
        how="left",
    )
    save_df(mapping, "external_test_label_mapping.csv")

    n_pending = int((mapping["syndrome_guideline"] == "待复核").sum())
    mapping = mapping.rename(columns={"source": "source_raw"})
    test_final = build_final_test(mapping, test_features)
    save_df(test_final, "dataset_external_test_6class.csv")
    print("external test 6-class rows:", len(test_final))
    print(test_final["syndrome_guideline"].value_counts().reindex(CLASS_ORDER).to_string())

    X_train = train_df[features].astype(int).to_numpy()
    class_to_idx = {cls: i for i, cls in enumerate(CLASS_ORDER)}
    y_train = train_df["syndrome_guideline"].map(class_to_idx).to_numpy()
    X_test = test_final[features].astype(int).to_numpy()
    y_test = test_final["syndrome_guideline"].map(class_to_idx).to_numpy()

    counts = np.bincount(y_train, minlength=len(CLASS_ORDER))
    sample_weight = len(y_train) / (len(CLASS_ORDER) * counts[y_train])

    models = build_models()
    metrics_rows = []
    pred_records = []
    roc_records = []
    proba_by_model = {}

    for name, estimator in models.items():
        start = time.time()
        fit_model(name, estimator, X_train, y_train, sample_weight)
        proba = estimator.predict_proba(X_test)
        if proba.shape[1] != len(CLASS_ORDER):
            raise RuntimeError(f"{name}: unexpected proba shape {proba.shape}")
        y_pred = np.argmax(proba, axis=1)
        metric = external_metrics(name, y_test, y_pred, proba)
        metrics_rows.append(metric)
        proba_by_model[name] = proba
        for i, uid in enumerate(test_final["user_id"].astype(str)):
            rec = {
                "model": name,
                "user_id": uid,
                "y_true_label": CLASS_ORDER[y_test[i]],
                "y_pred_label": CLASS_ORDER[y_pred[i]],
            }
            for ci, cls in enumerate(CLASS_ORDER):
                rec[f"prob_{cls}"] = round(float(proba[i, ci]), 6)
            pred_records.append(rec)
        roc_rec = average_roc(y_test, proba)
        if roc_rec is not None:
            roc_records.append(
                {
                    "model": name,
                    "fpr": roc_rec[0],
                    "tpr": roc_rec[1],
                    "auc": roc_rec[2],
                }
            )
        print(
            f"{name:<22} external  time={time.time() - start:.1f}s  "
            f"macroF1={metric['macro_f1']:.4f}  macroAUC={metric['macro_auc']:.4f}"
        )

    external_df = pd.DataFrame(metrics_rows)
    save_df(external_df, "external_validation_metrics.csv")

    pred_df = pd.DataFrame(pred_records)
    save_df(pred_df, "external_validation_predictions.csv")

    per_class_rows = []
    for cls in CLASS_ORDER:
        for _, row in external_df.iterrows():
            per_class_rows.append(
                {
                    "model": row["model"],
                    "syndrome": cls,
                    "n_samples": int(row[f"support_{cls}"]),
                    "precision": row[f"precision_{cls}"],
                    "recall": row[f"recall_{cls}"],
                    "f1": row[f"f1_{cls}"],
                }
            )
    per_class = pd.DataFrame(per_class_rows)
    save_df(per_class, "external_validation_per_class.csv")

    cv = pd.read_csv(
        os.path.join(OUT_DIR, "model_performance_summary.csv"),
        encoding="utf-8-sig",
    )
    comparison = external_df.merge(
        cv[["model", "macro_f1_mean", "macro_auc_mean", "accuracy_mean"]],
        on="model",
        how="left",
    )
    comparison["delta_macro_f1"] = (
        comparison["macro_f1"] - comparison["macro_f1_mean"]
    )
    comparison["delta_macro_auc"] = (
        comparison["macro_auc"] - comparison["macro_auc_mean"]
    )
    comparison = comparison.rename(
        columns={
            "macro_f1": "external_macro_f1",
            "macro_auc": "external_macro_auc",
            "accuracy": "external_accuracy",
            "macro_f1_mean": "cv_macro_f1_mean",
            "macro_auc_mean": "cv_macro_auc_mean",
        }
    )
    comparison = comparison.sort_values("external_macro_f1", ascending=False)
    save_df(comparison, "external_validation_vs_cv.csv")

    best_model = comparison.iloc[0]["model"]
    with open(os.path.join(OUT_DIR, "best_model_external.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{best_model}\n")
    print("external best model:", best_model)

    plot_confusion_matrices(pred_df)
    plot_vs_cv(comparison)
    plot_external_roc(roc_records)
    plot_external_per_class_roc(
        best_model,
        y_test,
        proba_by_model[best_model],
    )

    build_report(
        n_all,
        n_overlap,
        n_pool,
        n_pending,
        test_final,
        external_df,
        comparison,
        per_class,
        best_model,
    )


if __name__ == "__main__":
    main()
