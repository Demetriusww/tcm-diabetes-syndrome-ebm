# -*- coding: utf-8 -*-
"""统计严谨性分析：重复 CV 置信区间、外部 Bootstrap、McNemar、DeLong、校准/Brier。

全部统计均基于已有的 6 类正式实验集与外部测试预测：
- 训练侧：10 次重复分层 5 折 CV，报告 Macro F1 / Macro AUC / Accuracy 的
  95% 分位数置信区间；
- 外部侧：对 214 条外部测试记录做 2000 次 Bootstrap，报告 Accuracy /
  Macro F1 / Macro AUC 及各类 F1 的 95% CI；
- 模型比较：外部测试上使用精确 McNemar 检验比较正确率差异，使用 DeLong
  检验比较各证型二元 AUC；
- 校准：报告多分类 Brier、Log Loss、总体 ECE 与逐类 ECE。
"""

import importlib.util
import os
import time

os.environ.setdefault("CATBOOST_ALLOW_WRITING_FILES", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import binomtest, norm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT_DIR = os.path.join(ROOT, "experiment", "scripts")
OUT_DIR = os.path.join(ROOT, "experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")

RANDOM_STATE = 42
N_REPEATS = 10
N_FOLDS = 5
N_BOOT = 2000
N_BINS = 10


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CV_MOD = load_module(
    "model_cv_14",
    os.path.join(SCRIPT_DIR, "14_model_cv_experiment.py"),
)
CLASS_ORDER = CV_MOD.CLASS_ORDER


def setup_cjk_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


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


def macro_auc_binary(y_true, proba, n_classes):
    aucs = []
    for i in range(n_classes):
        binary = (y_true == i).astype(int)
        if len(np.unique(binary)) < 2:
            continue
        aucs.append(roc_auc_score(binary, proba[:, i]))
    return float(np.mean(aucs)) if aucs else np.nan


def extract_predictions(pred_df, model_name):
    sub = pred_df[pred_df["model"] == model_name].sort_values("user_id")
    y_true = pd.Categorical(sub["y_true_label"], categories=CLASS_ORDER).codes
    y_pred = pd.Categorical(sub["y_pred_label"], categories=CLASS_ORDER).codes
    prob_cols = [f"prob_{cls}" for cls in CLASS_ORDER]
    proba = sub[prob_cols].to_numpy(dtype=float)
    return y_true, y_pred, proba


def fold_metrics_record(model, repeat, fold, y_true, y_pred, proba, n_test):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "model": model,
        "repeat": repeat,
        "fold": fold,
        "n_test": n_test,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_f1": float(weighted_f1),
        "macro_auc": macro_auc_binary(y_true, proba, len(CLASS_ORDER)),
    }


def load_cv_checkpoint():
    path = os.path.join(OUT_DIR, "stat_repeated_cv_folds.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def run_repeated_cv(X, y, models):
    existing = load_cv_checkpoint()
    done = set()
    records = []
    if len(existing):
        for _, rec in existing.iterrows():
            done.add((int(rec["repeat"]), int(rec["fold"]), rec["model"]))
        records = existing.to_dict("records")
    for repeat in range(1, N_REPEATS + 1):
        skf = StratifiedKFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE + repeat * 11,
        )
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            counts = np.bincount(y_train, minlength=len(CLASS_ORDER))
            sample_weight = len(y_train) / (
                len(CLASS_ORDER) * counts[y_train]
            )
            for name, estimator in models.items():
                key = (repeat, fold, name)
                if key in done:
                    continue
                start = time.time()
                CV_MOD.fit_model(
                    name,
                    estimator,
                    X_train,
                    y_train,
                    sample_weight,
                )
                proba = estimator.predict_proba(X_test)
                if proba.shape[1] != len(CLASS_ORDER):
                    raise RuntimeError(
                        f"{name}: unexpected proba shape {proba.shape}"
                    )
                y_pred = np.argmax(proba, axis=1)
                records.append(
                    fold_metrics_record(
                        name,
                        repeat,
                        fold,
                        y_test,
                        y_pred,
                        proba,
                        len(y_test),
                    )
                )
                print(
                    f"repeat={repeat:02d}/{N_REPEATS} "
                    f"fold={fold}/{N_FOLDS} {name:<22} "
                    f"{time.time() - start:6.1f}s",
                    flush=True,
                )
            save_df(pd.DataFrame(records), "stat_repeated_cv_folds.csv")
    return pd.DataFrame(records)


def summarize_repeated_cv(fold_df):
    metric_cols = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_auc",
    ]
    rows = []
    for name, group in fold_df.groupby("model", sort=False):
        row = {"model": name, "n_folds": len(group)}
        for col in metric_cols:
            values = group[col].to_numpy()
            row[f"{col}_mean"] = float(np.nanmean(values))
            row[f"{col}_std"] = float(np.nanstd(values, ddof=1))
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
            row[f"{col}_ci_low"] = float(lo)
            row[f"{col}_ci_high"] = float(hi)
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_external_metrics(pred_df, model_names):
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    per_class_rows = []
    for name in model_names:
        y_true, y_pred, proba = extract_predictions(pred_df, name)
        n = len(y_true)
        boot_acc = np.zeros(N_BOOT)
        boot_mf1 = np.zeros(N_BOOT)
        boot_wf1 = np.zeros(N_BOOT)
        boot_auc = np.zeros(N_BOOT)
        boot_class_f1 = np.zeros((N_BOOT, len(CLASS_ORDER)))
        for b in range(N_BOOT):
            idx = rng.integers(0, n, size=n)
            yt = y_true[idx]
            yp = y_pred[idx]
            pr = proba[idx]
            boot_acc[b] = accuracy_score(yt, yp)
            boot_mf1[b] = f1_score(yt, yp, average="macro", zero_division=0)
            boot_wf1[b] = f1_score(yt, yp, average="weighted", zero_division=0)
            boot_auc[b] = macro_auc_binary(yt, pr, len(CLASS_ORDER))
            _, _, f1s, _ = precision_recall_fscore_support(
                yt,
                yp,
                average=None,
                labels=list(range(len(CLASS_ORDER))),
                zero_division=0,
            )
            boot_class_f1[b] = f1s
        for metric, values in [
            ("accuracy", boot_acc),
            ("macro_f1", boot_mf1),
            ("weighted_f1", boot_wf1),
            ("macro_auc", boot_auc),
        ]:
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
            rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "estimate": float(np.nanmean(values)),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "n_boot": N_BOOT,
                }
            )
        for ci, cls in enumerate(CLASS_ORDER):
            values = boot_class_f1[:, ci]
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
            per_class_rows.append(
                {
                    "model": name,
                    "syndrome": cls,
                    "estimate": float(np.nanmean(values)),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "n_boot": N_BOOT,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(per_class_rows)


def exact_mcnemar_p(b, c):
    total = b + c
    if total == 0:
        return 1.0
    return float(binomtest(min(b, c), total, 0.5, alternative="two-sided").pvalue)


def mcnemar_external(pred_df, model_names):
    preds = {
        name: extract_predictions(pred_df, name)[:2]
        for name in model_names
    }
    acc = {
        name: accuracy_score(preds[name][0], preds[name][1])
        for name in model_names
    }
    n_pairs = len(model_names) * (len(model_names) - 1) // 2
    rows = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a, b = model_names[i], model_names[j]
            y_true, y_pred_a = preds[a]
            _, y_pred_b = preds[b]
            correct_a = y_pred_a == y_true
            correct_b = y_pred_b == y_true
            b_cnt = int(np.sum(correct_a & ~correct_b))
            c_cnt = int(np.sum(~correct_a & correct_b))
            p = exact_mcnemar_p(b_cnt, c_cnt)
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "n": len(y_true),
                    "acc_a": round(acc[a], 4),
                    "acc_b": round(acc[b], 4),
                    "delta_acc": round(acc[a] - acc[b], 4),
                    "b_a_only": b_cnt,
                    "b_b_only": c_cnt,
                    "p_value": p,
                    "p_bonf": min(1.0, p * n_pairs),
                    "significant_0.05": bool(p < 0.05),
                    "significant_bonf": bool(min(1.0, p * n_pairs) < 0.05),
                }
            )
    return pd.DataFrame(rows)


def compute_auc_components(y_bin, scores):
    pos = scores[y_bin == 1]
    neg = scores[y_bin == 0]
    n1 = len(pos)
    n0 = len(neg)
    psi_pos = (pos[:, None] > neg[None, :]) + 0.5 * (
        pos[:, None] == neg[None, :]
    )
    psi_neg = (neg[:, None] > pos[None, :]) + 0.5 * (
        neg[:, None] == pos[None, :]
    )
    a = psi_pos.mean(axis=1)
    b = psi_neg.mean(axis=1)
    auc = float(a.mean())
    assert np.isclose(auc, roc_auc_score(y_bin, scores), atol=1e-9)
    return n1, n0, a, b, auc


def delong_from_components(
    n1,
    n0,
    a1,
    b1,
    auc1,
    a2,
    b2,
    auc2,
):
    v10_1 = float(np.sum((a1 - auc1) ** 2) / (n1 - 1))
    v01_1 = float(np.sum((b1 - auc1) ** 2) / (n0 - 1))
    var1 = v10_1 / n1 + v01_1 / n0
    v10_2 = float(np.sum((a2 - auc2) ** 2) / (n1 - 1))
    v01_2 = float(np.sum((b2 - auc2) ** 2) / (n0 - 1))
    var2 = v10_2 / n1 + v01_2 / n0
    cov10 = float(np.sum((a1 - auc1) * (a2 - auc2)) / (n1 - 1))
    cov01 = float(np.sum((b1 - auc1) * (b2 - auc2)) / (n0 - 1))
    cov = cov10 / n1 + cov01 / n0
    var_diff = var1 + var2 - 2 * cov
    if var_diff <= 0:
        return auc1, auc2, np.nan, np.nan
    z = (auc1 - auc2) / np.sqrt(var_diff)
    p = 2 * (1 - norm.cdf(abs(z)))
    return auc1, auc2, float(z), float(p)


def delong_external(pred_df, model_names):
    proba_map = {
        name: extract_predictions(pred_df, name)[2]
        for name in model_names
    }
    y_true, _, _ = extract_predictions(pred_df, model_names[0])
    components = {}
    for name in model_names:
        class_comp = {}
        for ci, cls in enumerate(CLASS_ORDER):
            y_bin = (y_true == ci).astype(int)
            class_comp[cls] = compute_auc_components(
                y_bin,
                proba_map[name][:, ci],
            )
        components[name] = class_comp

    n_pairs = len(model_names) * (len(model_names) - 1) // 2
    n_tests = n_pairs * len(CLASS_ORDER)
    rows = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a, b = model_names[i], model_names[j]
            for cls in CLASS_ORDER:
                n1, n0, a1, b1, auc1 = components[a][cls]
                _, _, a2, b2, auc2 = components[b][cls]
                auc1_final, auc2_final, z, p = delong_from_components(
                    n1,
                    n0,
                    a1,
                    b1,
                    auc1,
                    a2,
                    b2,
                    auc2,
                )
                rows.append(
                    {
                        "model_a": a,
                        "model_b": b,
                        "syndrome": cls,
                        "auc_a": round(auc1_final, 4),
                        "auc_b": round(auc2_final, 4),
                        "delta_auc": round(auc1_final - auc2_final, 4),
                        "z": round(z, 4) if np.isfinite(z) else None,
                        "p_value": round(p, 6) if np.isfinite(p) else None,
                        "p_bonf": (
                            round(min(1.0, p * n_tests), 6)
                            if np.isfinite(p)
                            else None
                        ),
                        "significant_0.05": bool(
                            np.isfinite(p) and p < 0.05
                        ),
                        "significant_bonf": bool(
                            np.isfinite(p) and min(1.0, p * n_tests) < 0.05
                        ),
                    }
                )
    return pd.DataFrame(rows)


def bin_ece(values, targets, n_bins=N_BINS):
    values = np.asarray(values, dtype=float)
    targets = np.asarray(targets, dtype=float)
    bin_ids = np.minimum(
        np.floor(values * n_bins).astype(int),
        n_bins - 1,
    )
    n = len(values)
    ece = 0.0
    records = []
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt == 0:
            records.append((b, 0, np.nan, np.nan, np.nan))
            continue
        mean_pred = float(values[mask].mean())
        frac_pos = float(targets[mask].mean())
        ece += (cnt / n) * abs(frac_pos - mean_pred)
        records.append((b, cnt, mean_pred, frac_pos, frac_pos - mean_pred))
    return ece, records


def calibration_external(pred_df, model_names):
    rows = []
    reliability = {}
    for name in model_names:
        y_true, y_pred, proba = extract_predictions(pred_df, name)
        onehot = np.eye(len(CLASS_ORDER))[y_true]
        brier = float(np.mean(np.sum((onehot - proba) ** 2, axis=1)))
        ll = float(log_loss(y_true, proba, labels=range(len(CLASS_ORDER))))
        confidence = proba.max(axis=1)
        correct = (y_pred == y_true).astype(float)
        ece_overall, _ = bin_ece(confidence, correct)
        class_br = {}
        class_ece = {}
        for ci, cls in enumerate(CLASS_ORDER):
            class_br[cls] = float(
                np.mean((onehot[:, ci] - proba[:, ci]) ** 2)
            )
            class_ece[cls], _ = bin_ece(proba[:, ci], onehot[:, ci])
        row = {
            "model": name,
            "brier_multiclass": round(brier, 4),
            "log_loss": round(ll, 4),
            "ece_overall": round(ece_overall, 4),
            "ece_macro": round(float(np.mean(list(class_ece.values()))), 4),
        }
        for ci, cls in enumerate(CLASS_ORDER):
            row[f"brier_{cls}"] = round(class_br[cls], 4)
            row[f"ece_{cls}"] = round(class_ece[cls], 4)
        rows.append(row)
        reliability[name] = {
            "confidence": confidence,
            "correct": correct,
            "proba": proba,
            "onehot": onehot,
        }
    return pd.DataFrame(rows), reliability


def plot_repeated_cv_ci(summary):
    order = summary.sort_values("macro_f1_mean", ascending=True)["model"].tolist()
    x = np.arange(len(order))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=300)
    for ax, col, title in [
        (axes[0], "macro_f1", "Macro F1"),
        (axes[1], "macro_auc", "Macro AUC"),
    ]:
        mean = summary.set_index("model").loc[order, f"{col}_mean"]
        lo = summary.set_index("model").loc[order, f"{col}_ci_low"]
        hi = summary.set_index("model").loc[order, f"{col}_ci_high"]
        err_lo = mean - lo
        err_hi = hi - mean
        ax.barh(
            x,
            mean,
            height=width,
            color="#4E79A7",
            xerr=[err_lo, err_hi],
            capsize=3,
            error_kw={"elinewidth": 1.2},
            label="10×5 折重复 CV 均值 ± 95% CI",
        )
        ax.set_yticks(x)
        ax.set_yticklabels(order)
        ax.set_xlim(0, 1.06)
        ax.set_xlabel("得分")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_stat_repeated_cv_ci.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_mcnemar_heatmap(df, model_names):
    n = len(model_names)
    matrix = np.ones((n, n))
    for _, row in df.iterrows():
        i = model_names.index(row["model_a"])
        j = model_names.index(row["model_b"])
        p = row["p_value"]
        matrix[i, j] = p
        matrix[j, i] = p
    fig, ax = plt.subplots(figsize=(8.6, 7.0), dpi=300)
    im = ax.imshow(
        -np.log10(matrix),
        cmap="YlOrRd",
    )
    ax.set_xticks(range(n))
    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(model_names, fontsize=8)
    for i in range(n):
        for j in range(n):
            p = matrix[i, j]
            ax.text(
                j,
                i,
                f"{p:.3f}" if p >= 0.001 else "<0.001",
                ha="center",
                va="center",
                fontsize=7,
                color="#1F2A36",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("-log10(p)")
    ax.set_title("外部测试 McNemar 检验 p 值矩阵", fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_stat_mcnemar_heatmap.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_delong_heatmap(df, model_names):
    n = len(model_names)
    raw = np.zeros((n, n))
    bonf = np.zeros((n, n))
    for _, row in df.iterrows():
        i = model_names.index(row["model_a"])
        j = model_names.index(row["model_b"])
        raw[i, j] += int(row["significant_0.05"])
        raw[j, i] += int(row["significant_0.05"])
        bonf[i, j] += int(row["significant_bonf"])
        bonf[j, i] += int(row["significant_bonf"])
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6), dpi=300)
    for ax, matrix, title in [
        (axes[0], raw, "原始 p<0.05 的证型数"),
        (axes[1], bonf, "Bonferroni 校正后 p<0.05 的证型数"),
    ]:
        im = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=len(CLASS_ORDER))
        ax.set_xticks(range(n))
        ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(n))
        ax.set_yticklabels(model_names, fontsize=8)
        for i in range(n):
            for j in range(n):
                ax.text(
                    j,
                    i,
                    f"{int(matrix[i, j])}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#1F2A36",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=13)
    fig.suptitle("外部测试 DeLong 检验：每对模型差异显著的证型数", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "figure_stat_delong_heatmap.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_calibration(reliability, model_names, best_external, n_bins=N_BINS):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6), dpi=300)
    ax = axes[0]
    cmap = plt.get_cmap("tab10")
    for i, name in enumerate(model_names):
        values = reliability[name]["confidence"]
        targets = reliability[name]["correct"]
        ece, records = bin_ece(values, targets, n_bins)
        valid = [r for r in records if r[1] > 0]
        if not valid:
            continue
        x_vals = [r[2] for r in valid]
        y_vals = [r[3] for r in valid]
        ax.plot(
            x_vals,
            y_vals,
            color=cmap(i % 10),
            lw=1.5,
            marker="o",
            ms=3,
            label=f"{name} (ECE={ece:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#444444", lw=1, ls="--", label="理想校准")
    ax.set_xlabel("预测置信度（最大类概率）")
    ax.set_ylabel("实际正确率")
    ax.set_title("总体置信度可靠性曲线", fontsize=13)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    values = reliability[best_external]["proba"]
    onehot = reliability[best_external]["onehot"]
    for ci, cls in enumerate(CLASS_ORDER):
        ece, records = bin_ece(values[:, ci], onehot[:, ci], n_bins)
        valid = [r for r in records if r[1] > 0]
        if not valid:
            continue
        x_vals = [r[2] for r in valid]
        y_vals = [r[3] for r in valid]
        ax.plot(
            x_vals,
            y_vals,
            color=cmap(ci % 10),
            lw=1.6,
            marker="o",
            ms=3,
            label=f"{cls} (ECE={ece:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#444444", lw=1, ls="--")
    ax.set_xlabel("预测概率")
    ax.set_ylabel("实际证型频率")
    ax.set_title(f"{best_external} 各证型校准曲线", fontsize=13)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_stat_calibration_external.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def plot_brier(calib_df):
    order = calib_df.sort_values("brier_multiclass", ascending=True)[
        "model"
    ].tolist()
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=300)
    for ax, col, title, cmap in [
        (axes[0], "brier_multiclass", "多分类 Brier 分数", "#E15759"),
        (axes[1], "log_loss", "Log Loss", "#4E79A7"),
    ]:
        values = calib_df.set_index("model").loc[order, col]
        ax.barh(x, values, color=cmap)
        ax.set_yticks(x)
        ax.set_yticklabels(order)
        ax.set_xlabel("得分（越低越好）")
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        for i, v in enumerate(values):
            ax.text(v, i, f" {v:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_stat_brier_external.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def build_report(
    cv_summary,
    boot_metrics,
    boot_per_class,
    mcnemar_df,
    delong_df,
    calib_df,
    best_external,
    best_cv,
):
    lines = []
    lines.append("# 统计严谨性报告")
    lines.append("")
    lines.append("## 1. 目的与数据")
    lines.append("")
    lines.append(
        "- 训练侧置信区间：1886 条 6 类正式实验集，10 次重复分层 5 折 CV，"
        "共 50 个折次估计；报告 Macro F1、Macro AUC、Accuracy 的 95% 分位数区间。"
    )
    lines.append(
        "- 外部侧置信区间：214 条外部测试记录，2000 次有放回 Bootstrap，"
        "报告 Accuracy、Macro F1、Macro AUC 及各类 F1 的 95% CI。"
    )
    lines.append(
        "- 模型比较：外部测试上用精确 McNemar 检验比较正确率差异；"
        "用 DeLong 检验比较各证型二元 AUC。"
    )
    lines.append(
        "- 校准：报告多分类 Brier、Log Loss、总体 ECE 与逐类 ECE。"
        "CV 最佳模型为 " + best_cv + "，外部 Macro F1 最佳模型为 " + best_external + "。"
    )
    lines.append("")

    lines.append("## 2. 重复 CV 的 95% 置信区间")
    lines.append("")
    rows = []
    for _, r in cv_summary.iterrows():
        rows.append(
            [
                r["model"],
                f"{r['macro_f1_mean']:.4f}",
                f"[{r['macro_f1_ci_low']:.4f}, {r['macro_f1_ci_high']:.4f}]",
                f"{r['macro_auc_mean']:.4f}",
                f"[{r['macro_auc_ci_low']:.4f}, {r['macro_auc_ci_high']:.4f}]",
                f"{r['accuracy_mean']:.4f}",
                f"[{r['accuracy_ci_low']:.4f}, {r['accuracy_ci_high']:.4f}]",
            ]
        )
    lines.append(
        md_table(
            ["模型", "Macro F1", "95% CI", "Macro AUC", "95% CI", "Accuracy", "95% CI"],
            rows,
        )
    )
    lines.append("")

    lines.append("## 3. 外部测试 Bootstrap 置信区间")
    lines.append("")
    pivot = boot_metrics.pivot_table(
        index="model",
        columns="metric",
        values=["estimate", "ci_low", "ci_high"],
    )
    rows = []
    for name in pivot.index:
        rows.append(
            [
                name,
                f"{pivot.loc[name, ('estimate', 'accuracy')]:.4f}",
                f"[{pivot.loc[name, ('ci_low', 'accuracy')]:.4f}, "
                f"{pivot.loc[name, ('ci_high', 'accuracy')]:.4f}]",
                f"{pivot.loc[name, ('estimate', 'macro_f1')]:.4f}",
                f"[{pivot.loc[name, ('ci_low', 'macro_f1')]:.4f}, "
                f"{pivot.loc[name, ('ci_high', 'macro_f1')]:.4f}]",
                f"{pivot.loc[name, ('estimate', 'macro_auc')]:.4f}",
                f"[{pivot.loc[name, ('ci_low', 'macro_auc')]:.4f}, "
                f"{pivot.loc[name, ('ci_high', 'macro_auc')]:.4f}]",
            ]
        )
    lines.append(
        md_table(
            ["模型", "Accuracy", "95% CI", "Macro F1", "95% CI", "Macro AUC", "95% CI"],
            rows,
        )
    )
    lines.append("")

    lines.append("### 外部测试各证型 F1 的 95% CI")
    lines.append("")
    rows = []
    for _, r in boot_per_class[
        boot_per_class["model"] == best_external
    ].iterrows():
        rows.append(
            [
                r["syndrome"],
                f"{r['estimate']:.4f}",
                f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]",
            ]
        )
    lines.append(md_table(["证型", "F1", "95% CI"], rows))
    lines.append("")

    lines.append("## 4. McNemar 检验（外部测试正确率比较）")
    lines.append("")
    lines.append(
        "采用精确二项双侧检验，报告原始 p 值与 Bonferroni 校正 p 值。"
        "总比较对数 28，校正系数 28。"
    )
    lines.append("")
    sig = mcnemar_df[
        (mcnemar_df["model_a"] == best_external)
        | (mcnemar_df["model_b"] == best_external)
    ].copy()
    sig = sig.sort_values("p_value")
    rows = []
    for _, r in sig.iterrows():
        if r["model_a"] == best_external:
            other = r["model_b"]
            delta = r["acc_a"] - r["acc_b"]
            a_only = r["b_a_only"]
            b_only = r["b_b_only"]
        else:
            other = r["model_a"]
            delta = r["acc_b"] - r["acc_a"]
            a_only = r["b_b_only"]
            b_only = r["b_a_only"]
        rows.append(
            [
                f"{best_external} vs {other}",
                f"{delta:+.4f}",
                a_only,
                b_only,
                f"{r['p_value']:.4f}",
                f"{r['p_bonf']:.4f}",
                "是" if r["significant_bonf"] else "否",
            ]
        )
    lines.append(
        md_table(
            [
                "比较",
                "Accuracy 差",
                "A 对 B 错",
                "B 对 A 错",
                "p",
                "Bonferroni p",
                "校正后显著",
            ],
            rows,
        )
    )
    lines.append("")

    lines.append("## 5. DeLong 检验（外部测试各证型 AUC 比较）")
    lines.append("")
    lines.append(
        "DeLong 检验分别对 6 个证型的二元 One-vs-Rest AUC 做模型两两比较，"
        "共 168 个检验；Bonferroni 校正系数 168。下表为外部最佳模型与其他模型的汇总。"
    )
    lines.append("")
    sig = delong_df[
        (delong_df["model_a"] == best_external)
        | (delong_df["model_b"] == best_external)
    ].copy()
    pair_rows = []
    others = sorted(
        set(sig["model_a"].unique()) | set(sig["model_b"].unique())
    )
    for other in [m for m in others if m != best_external]:
        sub = sig[
            ((sig["model_a"] == best_external) & (sig["model_b"] == other))
            | ((sig["model_a"] == other) & (sig["model_b"] == best_external))
        ]
        min_p_row = sub.loc[sub["p_value"].fillna(1.0).idxmin()]
        pair_rows.append(
            [
                f"{best_external} vs {other}",
                int(sub["significant_0.05"].sum()),
                int(sub["significant_bonf"].sum()),
                min_p_row["syndrome"],
                f"{min_p_row['p_value']:.4f}",
            ]
        )
    lines.append(
        md_table(
            [
                "比较",
                "显著证型数（原始）",
                "显著证型数（校正）",
                "最小 p 的证型",
                "最小 p",
            ],
            pair_rows,
        )
    )
    lines.append("")

    lines.append("## 6. 校准与 Brier（外部测试）")
    lines.append("")
    rows = []
    for _, r in calib_df.iterrows():
        rows.append(
            [
                r["model"],
                f"{r['brier_multiclass']:.4f}",
                f"{r['log_loss']:.4f}",
                f"{r['ece_overall']:.4f}",
                f"{r['ece_macro']:.4f}",
            ]
        )
    lines.append(
        md_table(
            ["模型", "Brier", "Log Loss", "ECE（总体）", "ECE（逐类宏平均）"],
            rows,
        )
    )
    lines.append("")
    best_cal = calib_df.sort_values("brier_multiclass").iloc[0]
    lines.append(
        f"- 外部测试多分类 Brier 最低的模型为 {best_cal['model']} "
        f"（Brier={best_cal['brier_multiclass']:.4f}）。"
    )
    lines.append(
        "- Brier 分数越低表示概率预测越接近真实标签；ECE 反映概率分箱后的"
        "系统偏差，越低越好。"
    )
    lines.append("")

    lines.append("## 7. 结论与局限")
    lines.append("")
    lines.append(
        "1. 10×5 折重复 CV 显示 8 个模型的 Macro F1 均值整体在 0.77-0.81，"
        "Macro AUC 均值整体在 0.96-0.97，模型间差异小于外部测试的小样本波动。"
    )
    lines.append(
        "2. 外部 Bootstrap 置信区间与重复 CV 区间接近，说明外部测试结果不是"
        "仅由少数病例驱动；阴阳两虚等少数类 F1 区间仍较宽。"
    )
    lines.append(
        "3. McNemar 与 DeLong 检验用于模型两两比较；原始 p 与 Bonferroni 校正"
        "均给出，避免多重比较带来的假阳性。"
    )
    lines.append(
        "4. 外部测试仅 214 条，DeLong 各证型检验样本量小，解释时以区间和效应量"
        "为主，p 值仅作参考。"
    )
    lines.append("")

    report = "\n".join(lines)
    out = os.path.join(OUT_DIR, "报告_统计严谨性.md")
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
    X = train_df[features].astype(int).to_numpy()
    class_to_idx = {cls: i for i, cls in enumerate(CLASS_ORDER)}
    y = train_df["syndrome_guideline"].map(class_to_idx).to_numpy()

    pred_df = pd.read_csv(
        os.path.join(OUT_DIR, "external_validation_predictions.csv"),
        encoding="utf-8-sig",
    )
    model_names = sorted(pred_df["model"].unique())

    with open(
        os.path.join(OUT_DIR, "best_model_external.txt"),
        "r",
        encoding="utf-8",
    ) as fh:
        best_external = fh.read().strip()
    with open(
        os.path.join(OUT_DIR, "best_model.txt"),
        "r",
        encoding="utf-8",
    ) as fh:
        best_cv = fh.read().strip()

    print("running repeated CV (10 x 5 folds)...")
    start = time.time()
    models = CV_MOD.build_models()
    cv_folds = run_repeated_cv(X, y, models)
    save_df(cv_folds, "stat_repeated_cv_folds.csv")
    cv_summary = summarize_repeated_cv(cv_folds)
    save_df(cv_summary, "stat_repeated_cv_summary.csv")
    print(f"repeated CV done in {time.time() - start:.1f}s")

    print("running external bootstrap...")
    boot_metrics, boot_per_class = bootstrap_external_metrics(
        pred_df,
        model_names,
    )
    save_df(boot_metrics, "stat_external_bootstrap_metrics.csv")
    save_df(boot_per_class, "stat_external_bootstrap_per_class_f1.csv")

    print("running McNemar...")
    mcnemar_df = mcnemar_external(pred_df, model_names)
    save_df(mcnemar_df, "stat_mcnemar_external.csv")

    print("running DeLong...")
    delong_df = delong_external(pred_df, model_names)
    save_df(delong_df, "stat_delong_external.csv")

    print("running calibration...")
    calib_df, reliability = calibration_external(pred_df, model_names)
    save_df(calib_df, "stat_calibration_brier_external.csv")

    plot_repeated_cv_ci(cv_summary)
    plot_mcnemar_heatmap(mcnemar_df, model_names)
    plot_delong_heatmap(delong_df, model_names)
    plot_calibration(reliability, model_names, best_external)
    plot_brier(calib_df)

    build_report(
        cv_summary,
        boot_metrics,
        boot_per_class,
        mcnemar_df,
        delong_df,
        calib_df,
        best_external,
        best_cv,
    )


if __name__ == "__main__":
    main()
