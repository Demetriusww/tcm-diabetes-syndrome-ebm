# -*- coding: utf-8 -*-
"""TF-IDF text baselines on the 6-class TCM-SD dataset.

Uses the same stratified 5-fold split as the structured-feature experiment
(random_state=42) so the text models can be compared head-to-head with the
8 structured models. The raw text is chief_complaint + description + detection
from the original TCM-SD records.
"""

import json
import os
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
RAW_DIR = os.path.join(ROOT, "experiment", "data", "raw")

CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]

RANDOM_STATE = 42
N_FOLDS = 5
MAX_FEATURES = 20000


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_raw_text_map():
    rows = {}
    for name, source in [("train.json", "train"), ("dev.json", "dev")]:
        path = os.path.join(RAW_DIR, name)
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = "\n".join(
                    [
                        str(obj.get("chief_complaint", "")),
                        str(obj.get("description", "")),
                        str(obj.get("detection", "")),
                    ]
                )
                rows.setdefault((str(obj["user_id"]), source), text)
    return rows


def build_text_dataset():
    df = pd.read_csv(
        os.path.join(OUT_DIR, "dataset_final_6class.csv"),
        encoding="utf-8-sig",
    )
    text_map = load_raw_text_map()
    texts = []
    missing = []
    for uid, source in zip(df["user_id"].astype(str), df["source_raw"]):
        text = text_map.get((uid, source))
        if text is None:
            missing.append((uid, source))
            texts.append("")
        else:
            texts.append(text)
    if missing:
        raise RuntimeError(f"missing raw text for {len(missing)} rows: {missing[:5]}")
    if any(not t.strip() for t in texts):
        raise RuntimeError("empty text found in text dataset")

    out = pd.DataFrame(
        {
            "user_id": df["user_id"].astype(str),
            "source_raw": df["source_raw"],
            "syndrome_guideline": df["syndrome_guideline"],
            "text": texts,
        }
    )
    out = out.reset_index(drop=True)
    return out


def tokenizer(text):
    import jieba

    tokens = [t.strip() for t in jieba.lcut(text)]
    tokens = [t for t in tokens if t and not re.fullmatch(r"\s+", t)]
    return tokens


def build_models():
    tfidf = {
        "analyzer": "word",
        "tokenizer": tokenizer,
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_features": MAX_FEATURES,
        "sublinear_tf": True,
    }
    models = {
        "TF-IDF+LR": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf)),
                (
                    "lr",
                    LogisticRegression(
                        C=1.0,
                        solver="lbfgs",
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "TF-IDF+SVM": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf)),
                (
                    "svc",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
    return models


def fold_metrics(model_name, fold, y_true, y_pred, proba, n_test):
    precision, recall, f1, _ = precision_recall_fscore_support(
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
    macro_auc = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")

    metric = {
        "model": model_name,
        "fold": fold,
        "n_test": n_test,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "macro_auc": round(float(macro_auc), 4),
    }
    for i, cls in enumerate(CLASS_ORDER):
        metric[f"recall_{cls}"] = round(float(recall[i]), 4)
        metric[f"f1_{cls}"] = round(float(f1[i]), 4)
    return metric


def plot_text_vs_structured(summary, structured_summary):
    text_models = summary.sort_values("macro_f1_mean")["model"].tolist()
    best_structured = structured_summary.sort_values(
        "macro_f1_mean", ascending=False
    ).iloc[0]
    order = text_models + [best_structured["model"]]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
    x = np.arange(len(order))
    width = 0.26
    structured_vals = {best_structured["model"]: best_structured}
    acc = [
        summary.loc[summary["model"] == m, "accuracy_mean"].iloc[0]
        if m in summary["model"].tolist()
        else structured_vals[m]["accuracy_mean"]
        for m in order
    ]
    f1 = [
        summary.loc[summary["model"] == m, "macro_f1_mean"].iloc[0]
        if m in summary["model"].tolist()
        else structured_vals[m]["macro_f1_mean"]
        for m in order
    ]
    auc = [
        summary.loc[summary["model"] == m, "macro_auc_mean"].iloc[0]
        if m in summary["model"].tolist()
        else structured_vals[m]["macro_auc_mean"]
        for m in order
    ]
    ax.barh(x - width, acc, height=width, label="Accuracy", color="#4E79A7")
    ax.barh(x, f1, height=width, label="Macro F1", color="#E15759")
    ax.barh(x + width, auc, height=width, label="Macro AUC", color="#59A14F")
    ax.set_yticks(x)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("得分")
    ax.set_title("文本基线 vs 结构化最优模型（5 折平均）", fontsize=14)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_text_baseline_tfidf_vs_structured.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_cjk_font()

    data = build_text_dataset()
    data_path = os.path.join(OUT_DIR, "dataset_text_6class.csv")
    data.to_csv(data_path, index=False, encoding="utf-8-sig")
    print("saved:", data_path)

    X = data["text"].to_numpy()
    class_to_idx = {cls: i for i, cls in enumerate(CLASS_ORDER)}
    y = data["syndrome_guideline"].map(class_to_idx).to_numpy()
    user_ids = data["user_id"].to_numpy()

    models = build_models()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    all_metrics = []
    pred_records = []

    for name, estimator in models.items():
        start = time.time()
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            estimator.fit(X_train, y_train)
            proba = estimator.predict_proba(X_test)
            if proba.shape[1] != len(CLASS_ORDER):
                raise RuntimeError(f"{name}: unexpected proba shape {proba.shape}")
            y_pred = np.argmax(proba, axis=1)

            metric = fold_metrics(
                name,
                fold,
                y_test,
                y_pred,
                proba,
                len(y_test),
            )
            all_metrics.append(metric)
            for i, user_id in enumerate(user_ids[test_idx]):
                rec = {
                    "model": name,
                    "fold": fold,
                    "user_id": user_id,
                    "y_true_label": CLASS_ORDER[y_test[i]],
                    "y_pred_label": CLASS_ORDER[y_pred[i]],
                }
                for ci, cls in enumerate(CLASS_ORDER):
                    rec[f"prob_{cls}"] = round(float(proba[i, ci]), 6)
                pred_records.append(rec)
        print(
            f"{name:<20} folds={N_FOLDS} time={time.time() - start:.1f}s"
        )

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(
        os.path.join(OUT_DIR, "text_baseline_cv_metrics.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    pred_df = pd.DataFrame(pred_records)
    pred_df.to_csv(
        os.path.join(OUT_DIR, "text_baseline_predictions.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    metric_cols = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_auc",
    ]
    summary = (
        metrics_df.groupby("model")[metric_cols]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = ["_".join(col).strip() for col in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(
        os.path.join(OUT_DIR, "text_baseline_model_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    structured = pd.read_csv(
        os.path.join(OUT_DIR, "model_performance_summary.csv"),
        encoding="utf-8-sig",
    )
    plot_text_vs_structured(summary, structured)

    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
