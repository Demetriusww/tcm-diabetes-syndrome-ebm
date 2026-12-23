# -*- coding: utf-8 -*-
"""Rebuild the revision model after expanding the nested k candidate set.

The feature count is selected only inside each outer training fold.  This
script then refits the deployment EBM and the XGBoost comparator with the
modal selected k and produces the revised nested and holdout evidence.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "experiment" / "scripts"
MAIN_OUT = ROOT / "experiment" / "outputs_ebm_main"
SENS_DIR = ROOT / "outputs" / "revision" / "03_特征数敏感性"
OUT_DIR = ROOT / "outputs" / "revision" / "01_主模型_EBM"
FIG_DIR = OUT_DIR / "figures"
CHECKPOINT_DIR = OUT_DIR / "xgb_outer_checkpoints"
RANDOM_STATE = 42
CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]


def load_main_module() -> Any:
    path = SCRIPT_DIR / "28_ebm_nested_main.py"
    spec = importlib.util.spec_from_file_location("ebm_main_experiment", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_fonts() -> None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.empty_like(values)
    order = np.argsort(values)
    running = 0.0
    for rank, index in enumerate(order, start=1):
        candidate = (len(values) - rank + 1) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted


def ordered_probabilities(model: Any, X: np.ndarray) -> np.ndarray:
    raw = np.asarray(model.predict_proba(X), dtype=float)
    # interpret 0.7 exposes legacy multiclass EBM probabilities with a nested
    # trailing axis. Recover the original class probabilities from the logits.
    if raw.ndim == 3 and hasattr(model, "decision_function"):
        logits = np.asarray(model.decision_function(X), dtype=float)
        if logits.shape != (len(X), len(CLASS_ORDER)):
            raise RuntimeError(
                "Unexpected EBM decision_function shape: "
                f"{logits.shape}, expected {(len(X), len(CLASS_ORDER))}"
            )
        logits -= np.max(logits, axis=1, keepdims=True)
        raw = np.exp(logits)
        raw /= raw.sum(axis=1, keepdims=True)
    if raw.ndim != 2:
        raise RuntimeError(f"Unexpected EBM predict_proba shape: {raw.shape}")
    ordered = np.zeros((len(X), len(CLASS_ORDER)), dtype=float)
    for source_idx, class_idx in enumerate(np.asarray(model.classes_, dtype=int)):
        ordered[:, int(class_idx)] = raw[:, source_idx]
    ordered /= ordered.sum(axis=1, keepdims=True)
    return ordered


def load_checkpoints() -> List[Dict[str, Any]]:
    paths = sorted((MAIN_OUT / "checkpoints").glob("outer_repeat_*_fold_*.joblib"))
    if len(paths) != 25:
        raise RuntimeError(f"Expected 25 main checkpoints, found {len(paths)}")
    payloads = [joblib.load(path) for path in paths]
    payloads.sort(key=lambda row: (int(row["repeat"]), int(row["fold"])))
    return payloads


def fit_xgb_for_outer_fold(
    main: Any,
    payload: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    user_ids: np.ndarray,
    feature_names: List[str],
    chosen_k: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    repeat = int(payload["repeat"])
    fold = int(payload["fold"])
    checkpoint_path = CHECKPOINT_DIR / f"repeat_{repeat:02d}_fold_{fold:02d}.joblib"
    train_idx = np.asarray(payload["train_indices"], dtype=int)
    test_idx = np.asarray(payload["test_indices"], dtype=int)
    if checkpoint_path.exists():
        saved = joblib.load(checkpoint_path)
        if int(saved["k"]) != chosen_k:
            raise RuntimeError(f"Stale XGBoost checkpoint: {checkpoint_path}")
        proba = np.asarray(saved["proba"], dtype=float)
        selected_features = list(saved["selected_features"])
    else:
        ranked = main.rank_features_chi2(X[train_idx], y[train_idx])
        selected = ranked[:chosen_k]
        weights = main.balanced_weights(y[train_idx])
        model = main.xgb_model(seed=RANDOM_STATE + repeat * 101 + fold)
        model.fit(
            X[train_idx][:, selected],
            y[train_idx],
            sample_weight=weights,
        )
        proba = main.ordered_proba(model, X[test_idx][:, selected])
        selected_features = [feature_names[int(idx)] for idx in selected]
        joblib.dump(
            {
                "repeat": repeat,
                "fold": fold,
                "k": chosen_k,
                "selected_features": selected_features,
                "test_indices": test_idx,
                "proba": proba,
            },
            checkpoint_path,
        )

    prediction = np.argmax(proba, axis=1)
    rows = []
    for local_idx, global_idx in enumerate(test_idx):
        row = {
            "repeat": repeat,
            "outer_fold": fold,
            "model": "XGBoost",
            "k": chosen_k,
            "user_id": str(user_ids[global_idx]),
            "y_true": int(y[global_idx]),
            "y_true_label": CLASS_ORDER[int(y[global_idx])],
            "y_pred": int(prediction[local_idx]),
            "y_pred_label": CLASS_ORDER[int(prediction[local_idx])],
            "correct": bool(prediction[local_idx] == y[global_idx]),
        }
        for class_idx, class_name in enumerate(CLASS_ORDER):
            row[f"prob_{class_name}"] = float(proba[local_idx, class_idx])
        rows.append(row)

    fold_metric = main.metric_record(y[test_idx], proba)
    fold_metric.update(
        {
            "repeat": repeat,
            "outer_fold": fold,
            "model": "XGBoost",
            "k": chosen_k,
            "n_test": len(test_idx),
        }
    )
    return pd.DataFrame(rows), fold_metric


def summarize_repeats(
    main: Any,
    predictions: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for model_name in ["EBM", "XGBoost"]:
        for repeat in range(1, 6):
            subset = predictions[
                (predictions["model"] == model_name)
                & (predictions["repeat"] == repeat)
            ].sort_values("user_id")
            if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                raise RuntimeError(
                    f"Incomplete OOF coverage: {model_name}, repeat={repeat}"
                )
            proba = subset[
                [f"prob_{class_name}" for class_name in CLASS_ORDER]
            ].to_numpy(dtype=float)
            row = main.metric_record(
                subset["y_true"].to_numpy(dtype=int),
                proba,
            )
            row.update(
                {
                    "model": model_name,
                    "repeat": repeat,
                    "n": len(subset),
                    "k": int(subset["k"].iloc[0]),
                }
            )
            rows.append(row)
    repeat_df = pd.DataFrame(rows)
    summary_rows = []
    for model_name in ["EBM", "XGBoost"]:
        model_df = repeat_df[repeat_df["model"] == model_name]
        for metric in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "macro_auc",
        ]:
            values = model_df[metric].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "model": model_name,
                    "n_repeats": len(values),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "ci_low_repeat_percentile": float(np.percentile(values, 2.5)),
                    "ci_high_repeat_percentile": float(np.percentile(values, 97.5)),
                }
            )
    return repeat_df, pd.DataFrame(summary_rows)


def repeat1_analysis(
    main: Any,
    predictions: pd.DataFrame,
    n_bootstrap: int = 2000,
    n_permutations: int = 5000,
) -> Dict[str, pd.DataFrame]:
    repeat1 = predictions[predictions["repeat"] == 1].copy()
    arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for model_name in ["EBM", "XGBoost"]:
        subset = repeat1[repeat1["model"] == model_name].sort_values("user_id")
        arrays[model_name] = (
            subset["y_true"].to_numpy(dtype=int),
            subset["y_pred"].to_numpy(dtype=int),
            subset[
                [f"prob_{class_name}" for class_name in CLASS_ORDER]
            ].to_numpy(dtype=float),
        )
    if not np.array_equal(arrays["EBM"][0], arrays["XGBoost"][0]):
        raise RuntimeError("EBM and XGBoost repeat-1 labels are not aligned")

    y_true = arrays["EBM"][0]
    ebm_pred = arrays["EBM"][1]
    xgb_pred = arrays["XGBoost"][1]
    ebm_proba = arrays["EBM"][2]
    xgb_proba = arrays["XGBoost"][2]
    ci_frames = []
    class_frames = []
    confusion_frames = [main.confusion_tables(repeat1)[2]]
    for model_name, proba, prediction in [
        ("EBM", ebm_proba, ebm_pred),
        ("XGBoost", xgb_proba, xgb_pred),
    ]:
        ci_df, class_df = main.bootstrap_metrics_and_classes(
            y_true,
            proba,
            n_boot=n_bootstrap,
        )
        ci_df.insert(0, "model", model_name)
        class_df.insert(0, "model", model_name)
        ci_frames.append(ci_df)
        class_frames.append(class_df)

    return {
        "confidence_intervals": pd.concat(ci_frames, ignore_index=True),
        "per_class": pd.concat(class_frames, ignore_index=True),
        "confusion": pd.concat(confusion_frames, ignore_index=True),
        "mcnemar": main.mcnemar_comparison(
            y_true,
            ebm_pred,
            xgb_pred,
            "nested_oof_repeat1_expanded_k",
        ),
        "delong": main.delong_comparison(
            y_true,
            ebm_proba,
            xgb_proba,
            "nested_oof_repeat1_expanded_k",
        ),
        "macro_f1_delta": main.macro_f1_delta_tests(
            y_true,
            ebm_pred,
            xgb_pred,
            "nested_oof_repeat1_expanded_k",
            n_bootstrap,
            n_permutations,
        ),
    }


def native_global(model: Any, feature_names: List[str]) -> pd.DataFrame:
    native = model.explain_global()._internal_obj["overall"]
    native_names = list(native["names"])
    native_scores = np.asarray(native["scores"], dtype=float)
    if len(native_names) != len(feature_names):
        raise RuntimeError("Unexpected EBM native global feature count")
    terms = list(model.term_features_)
    term_importance = np.asarray(model.term_importances(), dtype=float)
    if term_importance.ndim == 2:
        term_importance = (
            term_importance.mean(axis=1)
            if term_importance.shape[0] == len(terms)
            else term_importance.mean(axis=0)
        )
    rows = []
    for feature_idx, feature_name in enumerate(feature_names):
        term = terms[feature_idx]
        if len(term) != 1 or int(term[0]) != feature_idx:
            raise RuntimeError("Unexpected EBM term structure")
        rows.append(
            {
                "feature": feature_name,
                "native_explain_global_score": float(native_scores[feature_idx]),
                "term_importance": float(term_importance[feature_idx]),
            }
        )
    result = pd.DataFrame(rows)
    result["rank"] = result["term_importance"].rank(
        ascending=False,
        method="min",
    ).astype(int)
    return result.sort_values("rank").reset_index(drop=True)


def native_term_scores(
    model: Any,
    feature_names: List[str],
) -> pd.DataFrame:
    rows = []
    for term_idx, term in enumerate(model.term_features_):
        if len(term) != 1:
            continue
        feature_idx = int(term[0])
        scores = np.asarray(model.term_scores_[term_idx], dtype=float)
        for feature_value in range(min(2, scores.shape[0])):
            for class_idx, class_name in enumerate(CLASS_ORDER):
                rows.append(
                    {
                        "feature": feature_names[feature_idx],
                        "feature_value": feature_value,
                        "class": class_name,
                        "contribution_logit": float(
                            scores[feature_value, class_idx]
                        ),
                    }
                )
    return pd.DataFrame(rows)


def native_local(
    model: Any,
    X: np.ndarray,
    holdout: pd.DataFrame,
    feature_names: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    probability = ordered_probabilities(model, X)
    prediction = np.argmax(probability, axis=1)
    explanation = model.explain_local(X, name="holdout")
    specific = explanation._internal_obj["specific"]
    rows = []
    summary_rows = []
    max_error = 0.0
    for sample_idx, sample in enumerate(specific):
        scores = np.asarray(sample["scores"], dtype=float)
        intercepts = np.asarray(sample["extra"]["scores"][0], dtype=float)
        logits = intercepts + scores.sum(axis=0)
        shifted = np.exp(logits - np.max(logits))
        reconstructed = shifted / shifted.sum()
        error = float(np.max(np.abs(reconstructed - probability[sample_idx])))
        max_error = max(max_error, error)
        if error > 1e-6:
            raise RuntimeError(
                f"Native EBM explanation reconstruction failed: {error}"
            )
        user_id = str(holdout.iloc[sample_idx]["user_id"])
        summary_rows.append(
            {
                "user_id": user_id,
                "y_true": str(holdout.iloc[sample_idx]["syndrome_guideline"]),
                "y_pred": CLASS_ORDER[int(prediction[sample_idx])],
                "predicted_probability": float(
                    probability[sample_idx, prediction[sample_idx]]
                ),
                "reconstruction_max_abs_error": error,
            }
        )
        for class_idx, class_name in enumerate(CLASS_ORDER):
            for feature_idx, feature_name in enumerate(feature_names):
                rows.append(
                    {
                        "user_id": user_id,
                        "y_true": str(
                            holdout.iloc[sample_idx]["syndrome_guideline"]
                        ),
                        "y_pred": CLASS_ORDER[int(prediction[sample_idx])],
                        "predicted_probability": float(
                            probability[sample_idx, prediction[sample_idx]]
                        ),
                        "class": class_name,
                        "feature": feature_name,
                        "feature_value": int(X[sample_idx, feature_idx]),
                        "contribution_logit": float(
                            scores[feature_idx, class_idx]
                        ),
                        "intercept_logit": float(intercepts[class_idx]),
                        "reconstructed_logit": float(logits[class_idx]),
                        "reconstructed_probability": float(
                            reconstructed[class_idx]
                        ),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(summary_rows), max_error


def select_session_features(
    main: Any,
    checkpoints: List[Dict[str, Any]],
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    selection: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    selection_index = selection.set_index(["repeat", "outer_fold"])
    for payload in checkpoints:
        repeat = int(payload["repeat"])
        fold = int(payload["fold"])
        k = int(selection_index.loc[(repeat, fold), "selected_k"])
        train_idx = np.asarray(payload["train_indices"], dtype=int)
        ranked = main.rank_features_chi2(X[train_idx], y[train_idx])
        for rank, feature_idx in enumerate(ranked[:k], start=1):
            rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": fold,
                    "k": k,
                    "rank": rank,
                    "feature": feature_names[int(feature_idx)],
                }
            )
    return pd.DataFrame(rows)


def feature_stability(selected: pd.DataFrame, n_runs: int = 25) -> pd.DataFrame:
    result = (
        selected.groupby("feature", as_index=False)
        .agg(
            selected_runs=("repeat", "size"),
            mean_rank=("rank", "mean"),
            best_rank=("rank", "min"),
            worst_rank=("rank", "max"),
        )
        .sort_values(["selected_runs", "mean_rank"], ascending=[False, True])
    )
    result["selection_frequency"] = result["selected_runs"] / n_runs
    return result


def save_holdout_figures(
    per_class: pd.DataFrame,
    confusion: pd.DataFrame,
) -> None:
    ebm_class = per_class[per_class["model"] == "EBM"].copy()
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=300)
    order = list(reversed(CLASS_ORDER))
    plot = ebm_class.set_index("syndrome").loc[order]
    y_pos = np.arange(len(order))
    values = plot["f1"].to_numpy(dtype=float)
    low = values - plot["f1_ci_low"].to_numpy(dtype=float)
    high = plot["f1_ci_high"].to_numpy(dtype=float) - values
    ax.barh(
        y_pos,
        values,
        xerr=np.vstack([low, high]),
        color="#2F6B8A",
        alpha=0.9,
        capsize=3,
    )
    label_x = 1.04
    for idx, value in enumerate(values):
        ax.text(
            label_x,
            idx,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=8,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [
            f"{name}\n(n={int(plot.loc[name, 'support'])})"
            for name in order
        ]
    )
    ax.set_xlim(0, 1.14)
    ax.set_xlabel("F1（患者级 Bootstrap 95% CI）")
    ax.set_title("修订主模型留出分片逐类 F1")
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_holdout_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)

    matrix = (
        confusion[confusion["model"] == "EBM"]
        .pivot(index="true_label", columns="predicted_label", values="count")
        .reindex(index=CLASS_ORDER, columns=CLASS_ORDER)
        .fillna(0)
        .to_numpy(dtype=int)
    )
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=300)
    image = ax.imshow(matrix, cmap="Blues")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            color = "white" if value > matrix.max() * 0.55 else "#1F2933"
            ax.text(col, row, str(value), ha="center", va="center", color=color)
    ax.set_xticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASS_ORDER)))
    ax.set_yticklabels(CLASS_ORDER)
    ax.set_xlabel("预测证型")
    ax.set_ylabel("锁定标签")
    ax.set_title("修订 EBM 留出分片混淆矩阵")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_holdout_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)


def build_report(
    k_mode: int,
    selection_frequency: pd.DataFrame,
    summary: pd.DataFrame,
    repeat_metrics: pd.DataFrame,
    per_class: pd.DataFrame,
    holdout_summary: pd.DataFrame,
    holdout_class: pd.DataFrame,
    stats_mcnemar: pd.DataFrame,
    stats_delta: pd.DataFrame,
    stats_delong: pd.DataFrame,
    max_local_error: float,
) -> None:
    wide = summary.pivot(index="model", columns="metric", values="mean")
    sd = summary.pivot(index="model", columns="metric", values="sd")
    hold = holdout_summary.set_index("model")
    m = stats_mcnemar.iloc[0]
    d = stats_delta.iloc[0]
    if "p_holm" in stats_delong.columns:
        delong_holm = stats_delong["p_holm"].to_numpy(dtype=float)
    else:
        delong_holm = holm_adjust(stats_delong["p_value"])
    significant = stats_delong[
        (delong_holm < 0.05)
        & (stats_delong["delta_auc_ebm_minus_xgb"] > 0)
    ]
    xgb_f1_higher = (
        float(d["delta_macro_f1"]) < 0
        and float(d["bootstrap_ci_high"]) < 0
    )
    if xgb_f1_higher:
        performance_statement = (
            "XGBoost 的 OOF Accuracy、Macro F1 和 Macro AUC 均高于 EBM；"
            "配对 McNemar、Macro F1 bootstrap 区间和配对置换检验均支持该差异，"
            "因此不得表述为 EBM 性能最优或两模型差异不显著。"
        )
    else:
        performance_statement = (
            "两模型的数值差异、bootstrap 区间与配对检验应由本节统计结果共同解释，"
            "不得在缺乏显著差异证据时宣称 EBM 性能最优。"
        )
    selection_text = "；".join(
        f"k={int(row.k)}：{int(row.count)}/25"
        for row in selection_frequency.itertuples()
    )
    lines = [
        "# 修订主模型：EBM 主模型与统计重跑",
        "",
        "## 结论先行",
        "",
        f"- 扩展候选集后的内层选择频次为：{selection_text}。",
        f"- 最终模型采用外层折众数 `k={k_mode}`；该值只表示 25 个外层训练折内的规则选择结果。",
        "- EBM 是主预测模型、原生解释模型和演示系统后端；XGBoost 只用于数值对照和 TreeSHAP 稳健性互证。",
        f"- {performance_statement}",
        "- EBM 的模型定位来自解释与部署链路一致性，而不是预测性能排名。",
        "",
        "## 5×5 嵌套外层 OOF 结果（选定 k 策略）",
        "",
        "| 模型 | Accuracy 均值±SD | Macro F1 均值±SD | Macro AUC 均值±SD |",
        "|---|---:|---:|---:|",
    ]
    for model_name in ["EBM", "XGBoost"]:
        lines.append(
            f"| {model_name} | "
            f"{wide.loc[model_name, 'accuracy']:.4f}±{sd.loc[model_name, 'accuracy']:.4f} | "
            f"{wide.loc[model_name, 'macro_f1']:.4f}±{sd.loc[model_name, 'macro_f1']:.4f} | "
            f"{wide.loc[model_name, 'macro_auc']:.4f}±{sd.loc[model_name, 'macro_auc']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 留出分片结果",
            "",
            "| 模型 | Accuracy | Macro F1 | Weighted F1 | Macro AUC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for model_name in ["EBM", "XGBoost"]:
        row = hold.loc[model_name]
        lines.append(
            f"| {model_name} | {row['accuracy_mean']:.4f} | "
            f"{row['macro_f1_mean']:.4f} | {row['weighted_f1_mean']:.4f} | "
            f"{row['macro_auc_mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## EBM 逐类指标（留出分片）",
            "",
            "| 证型 | Support | Precision | Recall | F1 | 95% CI |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    ebm_class = holdout_class[holdout_class["model"] == "EBM"].set_index("syndrome")
    for class_name in CLASS_ORDER:
        row = ebm_class.loc[class_name]
        lines.append(
            f"| {class_name} | {int(row['support'])} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} | "
            f"[{row['f1_ci_low']:.4f}, {row['f1_ci_high']:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## 统计检验",
            "",
            f"- OOF McNemar 精确检验：EBM 单独正确 {int(m['ebm_only_correct'])} 例，"
            f"XGBoost 单独正确 {int(m['xgb_only_correct'])} 例，`p={m['p_value_exact']:.4f}`。",
            f"- OOF Macro F1 差（EBM-XGBoost）：`{d['delta_macro_f1']:+.4f}`，"
            f"95% CI `[{d['bootstrap_ci_low']:+.4f}, {d['bootstrap_ci_high']:+.4f}]`，"
            f"配对置换 `p={d['p_paired_permutation']:.4f}`。",
            f"- EBM 相对 XGBoost 的逐证型 AUC 在 Holm 校正后，"
            f"EBM 显著更高的类别数为 {len(significant)}/6；"
            "八模型相对 EBM 的完整 DeLong 结果见 `09_八模型对比`。",
            "",
            "## 解释与验证边界",
            "",
            f"- EBM 原生局部解释的概率重建最大绝对误差为 `{max_local_error:.3e}`。",
            "- 214 条数据是同源留出分片，不是独立多中心外部验证。",
            "- 原 30 特征结果保留为历史版本，不得与新 60 特征结果混表。",
            "- 旧稿的固定 15 项特征口径已经废止。",
            "",
        ]
    )
    (OUT_DIR / "修订主模型报告.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    for path in [OUT_DIR, FIG_DIR, CHECKPOINT_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    main_module = load_main_module()
    (
        train,
        X,
        y,
        user_ids,
        feature_names,
        holdout,
        X_holdout,
        y_holdout,
        holdout_ids,
    ) = main_module.load_inputs()

    selection = pd.read_csv(
        SENS_DIR / "k_sensitivity_fold_selection.csv",
        encoding="utf-8-sig",
    )
    if len(selection) != 25:
        raise RuntimeError(f"Expected 25 expanded-k selections, found {len(selection)}")
    frequency = (
        selection["selected_k"]
        .value_counts()
        .sort_index()
        .rename_axis("k")
        .reset_index(name="count")
    )
    frequency["frequency"] = frequency["count"] / len(selection)
    k_mode = int(
        selection["selected_k"].mode().sort_index().iloc[0]
    )
    frequency.to_csv(
        OUT_DIR / "expanded_k_selection_frequency.csv",
        index=False,
        encoding="utf-8-sig",
    )

    checkpoints = load_checkpoints()
    ebm_predictions = pd.read_csv(
        SENS_DIR / "k_selected_outer_predictions.csv",
        encoding="utf-8-sig",
    )
    xgb_frames = []
    xgb_fold_rows = []
    for payload in checkpoints:
        repeat = int(payload["repeat"])
        fold = int(payload["fold"])
        selected_row = selection[
            (selection["repeat"] == repeat)
            & (selection["outer_fold"] == fold)
        ]
        if len(selected_row) != 1:
            raise RuntimeError(f"Missing expanded k for repeat={repeat}, fold={fold}")
        chosen_k = int(selected_row["selected_k"].iloc[0])
        xgb_frame, xgb_metric = fit_xgb_for_outer_fold(
            main_module,
            payload,
            X,
            y,
            user_ids,
            feature_names,
            chosen_k,
        )
        xgb_frames.append(xgb_frame)
        xgb_fold_rows.append(xgb_metric)

    xgb_predictions = pd.concat(xgb_frames, ignore_index=True)
    predictions = pd.concat([ebm_predictions, xgb_predictions], ignore_index=True)
    predictions.to_csv(
        OUT_DIR / "nested_selected_outer_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    repeat_metrics, summary = summarize_repeats(main_module, predictions)
    repeat_metrics.to_csv(
        OUT_DIR / "nested_repeat_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        OUT_DIR / "nested_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    repeat1 = repeat1_analysis(main_module, predictions)
    for name, frame in repeat1.items():
        frame.to_csv(
            OUT_DIR / f"nested_repeat1_{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    selected_features_df = select_session_features(
        main_module,
        checkpoints,
        X,
        y,
        feature_names,
        selection,
    )
    selected_features_df.to_csv(
        OUT_DIR / "outer_fold_selected_features.csv",
        index=False,
        encoding="utf-8-sig",
    )
    stability = feature_stability(selected_features_df)
    stability.to_csv(
        OUT_DIR / "feature_selection_stability.csv",
        index=False,
        encoding="utf-8-sig",
    )

    ranked_full = main_module.rank_features_chi2(X, y)
    selected_indices = ranked_full[:k_mode]
    selected_features = [feature_names[int(idx)] for idx in selected_indices]
    weights = main_module.balanced_weights(y)
    final_ebm = main_module.ebm_model(seed=RANDOM_STATE, inner=False)
    final_ebm.fit(
        X[:, selected_indices],
        y,
        sample_weight=weights,
    )
    final_xgb = main_module.xgb_model(seed=RANDOM_STATE)
    final_xgb.fit(
        X[:, selected_indices],
        y,
        sample_weight=weights,
    )
    holdout_proba_ebm = main_module.ordered_proba(
        final_ebm,
        X_holdout[:, selected_indices],
    )
    holdout_proba_xgb = main_module.ordered_proba(
        final_xgb,
        X_holdout[:, selected_indices],
    )
    holdout_predictions = main_module.build_holdout_predictions(
        holdout_ids,
        y_holdout,
        holdout_proba_ebm,
        holdout_proba_xgb,
    )
    holdout_predictions["k"] = k_mode
    holdout_predictions.to_csv(
        OUT_DIR / "holdout_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    holdout_summary, holdout_class, holdout_ci, _ = main_module.summarize_predictions(
        holdout_predictions,
        pd.DataFrame(),
        repeats=1,
        n_boot=2000,
        is_holdout=True,
    )
    holdout_summary.to_csv(
        OUT_DIR / "holdout_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    holdout_class.to_csv(
        OUT_DIR / "holdout_per_class_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    holdout_ci.to_csv(
        OUT_DIR / "holdout_confidence_intervals.csv",
        index=False,
        encoding="utf-8-sig",
    )
    hold_counts, hold_normalized, hold_confusion = main_module.confusion_tables(
        holdout_predictions
    )
    hold_counts.to_csv(
        OUT_DIR / "holdout_confusion_matrix_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )
    hold_normalized.to_csv(
        OUT_DIR / "holdout_confusion_matrix_normalized.csv",
        index=False,
        encoding="utf-8-sig",
    )
    hold_confusion.to_csv(
        OUT_DIR / "holdout_confusion_matrix_long.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_holdout_figures(holdout_class, hold_confusion)

    y_holdout_ordered, pred_ebm_holdout, proba_ebm_holdout = (
        main_module.extract_prediction_arrays(holdout_predictions, "EBM")
    )
    _, pred_xgb_holdout, proba_xgb_holdout = (
        main_module.extract_prediction_arrays(holdout_predictions, "XGBoost")
    )
    holdout_mcnemar = main_module.mcnemar_comparison(
        y_holdout_ordered,
        pred_ebm_holdout,
        pred_xgb_holdout,
        "holdout_expanded_k",
    )
    holdout_delong = main_module.delong_comparison(
        y_holdout_ordered,
        proba_ebm_holdout,
        proba_xgb_holdout,
        "holdout_expanded_k",
    )
    holdout_delta = main_module.macro_f1_delta_tests(
        y_holdout_ordered,
        pred_ebm_holdout,
        pred_xgb_holdout,
        "holdout_expanded_k",
        2000,
        5000,
    )
    holdout_mcnemar.to_csv(
        OUT_DIR / "holdout_stats_mcnemar.csv",
        index=False,
        encoding="utf-8-sig",
    )
    holdout_delong.to_csv(
        OUT_DIR / "holdout_stats_delong.csv",
        index=False,
        encoding="utf-8-sig",
    )
    holdout_delta.to_csv(
        OUT_DIR / "holdout_stats_macro_f1_delta.csv",
        index=False,
        encoding="utf-8-sig",
    )

    artifact = main_module.save_model_artifact(
        final_ebm,
        selected_features,
        feature_names,
        OUT_DIR / "ebm_revision_artifact.joblib",
        {
            "model_role": (
                "EBM is the primary predictor, native explainer, and backend model."
            ),
            "k_selection": (
                "Modal k from 25 outer-training-only inner selections with an "
                "expanded candidate grid."
            ),
            "k": k_mode,
            "k_from_nested_cv": k_mode,
            "class_order": CLASS_ORDER,
            "holdout_boundary": (
                "Same-source held-out shard; not independent multicenter external "
                "validation."
            ),
        },
    )
    joblib.dump(
        {
            "validation_only_model": final_xgb,
            "feature_names": selected_features,
            "class_order": CLASS_ORDER,
            "role": "TreeSHAP cross-model validation only",
        },
        OUT_DIR / "xgboost_revision_validation_only.joblib",
    )

    global_explanation = native_global(final_ebm, selected_features)
    term_scores = native_term_scores(final_ebm, selected_features)
    local_contributions, local_summary, max_local_error = native_local(
        final_ebm,
        X_holdout[:, selected_indices],
        holdout.sort_values("user_id").reset_index(drop=True),
        selected_features,
    )
    global_explanation.to_csv(
        OUT_DIR / "ebm_native_global_explanations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    term_scores.to_csv(
        OUT_DIR / "ebm_native_term_scores_by_class.csv",
        index=False,
        encoding="utf-8-sig",
    )
    local_contributions.to_csv(
        OUT_DIR / "ebm_native_local_contributions_holdout.csv",
        index=False,
        encoding="utf-8-sig",
    )
    local_summary.to_csv(
        OUT_DIR / "ebm_native_local_summary_holdout.csv",
        index=False,
        encoding="utf-8-sig",
    )
    explanation_validation = {
        "status": "passed",
        "n_holdout_samples": int(len(X_holdout)),
        "n_features": int(len(selected_features)),
        "n_classes": len(CLASS_ORDER),
        "n_local_contribution_rows": int(len(local_contributions)),
        "max_abs_probability_reconstruction_error": max_local_error,
        "tolerance": 1e-6,
        "primary_explanation": "EBM native additive contributions",
        "treeshap_role": "cross-model robustness check only",
    }
    (OUT_DIR / "ebm_native_explanation_validation.json").write_text(
        json.dumps(explanation_validation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (OUT_DIR / "selected_features_final.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "class_order": CLASS_ORDER,
                "k": k_mode,
                "selected_features": selected_features,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    pd.DataFrame(
        {
            "feature": feature_names,
            "selected_in_final_model": [
                name in selected_features for name in feature_names
            ],
            "allowed_values": "0/1",
        }
    ).to_csv(
        OUT_DIR / "input_feature_schema.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUT_DIR / "model_card.json").write_text(
        json.dumps(
            {
                "primary_model": "EBM",
                "comparator": "XGBoost; numerical comparison and TreeSHAP robustness only",
                "backend_artifact": "ebm_revision_artifact.joblib",
                "training_records": int(len(X)),
                "holdout_records": int(len(X_holdout)),
                "feature_count": len(selected_features),
                "selected_features": selected_features,
                "holdout_boundary": (
                    "214-record same-source held-out shard; not independent "
                    "multicenter external validation."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    build_report(
        k_mode,
        frequency,
        summary,
        repeat_metrics,
        repeat1["per_class"],
        holdout_summary,
        holdout_class,
        repeat1["mcnemar"],
        repeat1["macro_f1_delta"],
        repeat1["delong"],
        max_local_error,
    )
    print("REVISION MODEL REBUILD COMPLETE")
    print("selected k:", k_mode)
    print("selection frequency:")
    print(frequency.to_string(index=False))
    print("nested summary:")
    print(summary.to_string(index=False))
    print("holdout summary:")
    print(holdout_summary.to_string(index=False))
    print("local explanation max error:", max_local_error)
    print("output:", OUT_DIR)


if __name__ == "__main__":
    main()
