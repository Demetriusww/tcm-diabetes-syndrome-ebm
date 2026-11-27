# -*- coding: utf-8 -*-
"""Run the 8-model, stratified 5-fold CV comparison on the 6-class dataset."""

import json
import os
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
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


OUT_DIR = os.path.join("experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")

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


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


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


def fold_metrics(model_name, fold, y_true, y_pred, proba, class_names, test_ids):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        labels=list(range(len(class_names))),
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
        "n_test": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "macro_auc": round(float(macro_auc), 4),
    }
    for i, cls in enumerate(class_names):
        metric[f"recall_{cls}"] = round(float(recall[i]), 4)
        metric[f"f1_{cls}"] = round(float(f1[i]), 4)
    return metric


def average_roc_over_folds(y_true_list, proba_list, class_names):
    grid = np.linspace(0.0, 1.0, 101)
    class_curves = []
    class_aucs = []
    for ci in range(len(class_names)):
        tprs = []
        aucs = []
        for y_true, proba in zip(y_true_list, proba_list):
            binary = (y_true == ci).astype(int)
            fpr, tpr, _ = roc_curve(binary, proba[:, ci])
            tprs.append(np.interp(grid, fpr, tpr))
            aucs.append(auc(fpr, tpr))
        tprs = np.array(tprs)
        mean_tpr = tprs.mean(axis=0)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0
        class_curves.append(mean_tpr)
        class_aucs.append(float(np.mean(aucs)))
    macro_tpr = np.mean(class_curves, axis=0)
    return grid, macro_tpr, float(np.mean(class_aucs)), class_curves, class_aucs


def plot_confusion_matrices(all_preds):
    models = sorted(all_preds["model"].unique())
    n = len(models)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), dpi=300)
    axes = axes.ravel()
    for ax, model in zip(axes, models):
        sub = all_preds[all_preds["model"] == model]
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
    fig.suptitle("各模型 5 折汇总混淆矩阵（行=真实证型，列=预测证型，归一化）", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIG_DIR, "figure_confusion_matrix_all_models.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_metrics_comparison(summary):
    order = summary.sort_values("macro_f1_mean", ascending=True)["model"].tolist()
    x = np.arange(len(order))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=300)
    ax.barh(x - width, summary.set_index("model").loc[order, "accuracy_mean"], height=width, label="Accuracy", color="#4E79A7")
    ax.barh(x, summary.set_index("model").loc[order, "macro_f1_mean"], height=width, label="Macro F1", color="#E15759")
    ax.barh(x + width, summary.set_index("model").loc[order, "macro_auc_mean"], height=width, label="Macro AUC", color="#59A14F")
    ax.set_yticks(x)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("得分")
    ax.set_title("8 个模型 5 折交叉验证性能对比", fontsize=14)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_metrics_comparison.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_macro_roc(roc_records):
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
    ax.set_title("8 个模型宏平均 ROC 曲线（One-vs-Rest，5 折平均）", fontsize=13)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_roc_all_models.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_best_model_per_class_roc(best_model, class_curves, class_aucs, class_names):
    fig, ax = plt.subplots(figsize=(7.8, 6.2), dpi=300)
    cmap = plt.get_cmap("tab10")
    grid = np.linspace(0.0, 1.0, 101)
    for i, cls in enumerate(class_names):
        ax.plot(
            grid,
            class_curves[i],
            color=cmap(i % 10),
            lw=1.8,
            label=f"{cls} (AUC={class_aucs[i]:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#444444", lw=1, ls="--")
    ax.set_xlabel("假阳性率")
    ax.set_ylabel("真阳性率")
    ax.set_title(f"{best_model} 各证型 ROC 曲线（One-vs-Rest，5 折平均）", fontsize=13)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_roc_per_class_best_model.png")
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
    X = df[features].astype(int).to_numpy()
    class_to_idx = {cls: i for i, cls in enumerate(CLASS_ORDER)}
    y = df["syndrome_guideline"].map(class_to_idx).to_numpy()
    user_ids = df["user_id"].astype(str).to_numpy()

    models = build_models()
    params_rows = [
        {
            "model": name,
            "parameters": json.dumps(
                estimator.get_params(deep=True),
                ensure_ascii=False,
                default=str,
            ),
        }
        for name, estimator in models.items()
    ]
    pd.DataFrame(params_rows).to_csv(
        os.path.join(OUT_DIR, "model_parameters.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    all_metrics = []
    pred_records = []
    roc_records = []
    best_by_model = {}

    for name, estimator in models.items():
        start = time.time()
        fold_true = []
        fold_proba = []
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            counts = np.bincount(y_train, minlength=len(CLASS_ORDER))
            sample_weight = len(y_train) / (len(CLASS_ORDER) * counts[y_train])
            fit_model(name, estimator, X_train, y_train, sample_weight)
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
                CLASS_ORDER,
                user_ids[test_idx],
            )
            all_metrics.append(metric)
            fold_true.append(y_test)
            fold_proba.append(proba)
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

        fpr, tpr, macro_auc, class_curves, class_aucs = average_roc_over_folds(
            fold_true,
            fold_proba,
            CLASS_ORDER,
        )
        roc_records.append(
            {
                "model": name,
                "fpr": fpr,
                "tpr": tpr,
                "auc": macro_auc,
                "class_curves": class_curves,
                "class_aucs": class_aucs,
            }
        )
        best_by_model[name] = (class_curves, class_aucs)
        print(
            f"{name:<22} folds={N_FOLDS}  time={time.time() - start:.1f}s  "
            f"macroAUC={macro_auc:.4f}"
        )

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = os.path.join(OUT_DIR, "cv_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    print("saved:", metrics_path)

    pred_df = pd.DataFrame(pred_records)
    pred_path = os.path.join(OUT_DIR, "cv_predictions.csv")
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    print("saved:", pred_path)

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
    summary_path = os.path.join(OUT_DIR, "model_performance_summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("saved:", summary_path)
    print()
    print(summary.sort_values("macro_f1_mean", ascending=False).to_string(index=False))

    best_model = summary.sort_values("macro_f1_mean", ascending=False).iloc[0]["model"]
    with open(os.path.join(OUT_DIR, "best_model.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{best_model}\n")
    print("best model:", best_model)

    plot_confusion_matrices(pred_df)
    plot_metrics_comparison(summary)
    plot_macro_roc(roc_records)

    class_curves, class_aucs = best_by_model[best_model]
    plot_best_model_per_class_roc(
        best_model,
        class_curves,
        class_aucs,
        CLASS_ORDER,
    )


if __name__ == "__main__":
    main()
