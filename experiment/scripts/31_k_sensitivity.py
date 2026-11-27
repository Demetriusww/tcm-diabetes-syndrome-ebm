# -*- coding: utf-8 -*-
"""Nested sensitivity analysis for the number of selected EBM features.

This script reuses the 25 outer-fold checkpoints from the main experiment.
The outer test folds are never used for chi-square ranking, inner model
selection, or choosing k.  The expanded candidate grid is evaluated only on
the corresponding outer training folds.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from config_common import CANDIDATE_FEATURE_COUNTS, PRIMARY_FEATURE_COUNT

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "experiment" / "scripts"
MAIN_OUT = ROOT / "experiment" / "outputs_ebm_main"
CHECKPOINT_DIR = MAIN_OUT / "checkpoints"
OUT_DIR = ROOT / "outputs" / "revision" / "03_特征数敏感性"
FIG_DIR = OUT_DIR / "figures"
SENS_CHECKPOINT_DIR = OUT_DIR / "sensitivity_checkpoints"
CANDIDATE_K = CANDIDATE_FEATURE_COUNTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_main_module():
    path = SCRIPT_DIR / "28_ebm_nested_main.py"
    spec = importlib.util.spec_from_file_location("ebm_main_experiment", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_fonts() -> None:
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_checkpoints() -> List[Dict[str, Any]]:
    paths = sorted(CHECKPOINT_DIR.glob("outer_repeat_*_fold_*.joblib"))
    if len(paths) != 25:
        raise RuntimeError(f"Expected 25 main checkpoints, found {len(paths)}")
    payloads = [joblib.load(path) for path in paths]
    observed = {(int(row["repeat"]), int(row["fold"])) for row in payloads}
    expected = {(repeat, fold) for repeat in range(1, 6) for fold in range(1, 6)}
    if observed != expected:
        raise RuntimeError(f"Unexpected checkpoint grid: {sorted(observed)}")
    return sorted(payloads, key=lambda row: (row["repeat"], row["fold"]))


def sensitivity_checkpoint_path(repeat: int, fold: int) -> Path:
    return SENS_CHECKPOINT_DIR / f"repeat_{repeat:02d}_fold_{fold:02d}.joblib"


def evaluate_candidate_k(
    main: Any,
    X_outer_train: np.ndarray,
    y_outer_train: np.ndarray,
    candidate_k: Sequence[int],
    inner_folds: int,
    seed: int,
    repeat: int,
    outer_fold: int,
) -> Dict[str, Any]:
    splitter = StratifiedKFold(
        n_splits=inner_folds,
        shuffle=True,
        random_state=seed,
    )
    score_rows: List[Dict[str, Any]] = []
    fold_values = {int(k): [] for k in candidate_k}

    for inner_fold, (inner_train_idx, inner_valid_idx) in enumerate(
        splitter.split(X_outer_train, y_outer_train),
        start=1,
    ):
        X_inner_train = X_outer_train[inner_train_idx]
        y_inner_train = y_outer_train[inner_train_idx]
        X_inner_valid = X_outer_train[inner_valid_idx]
        y_inner_valid = y_outer_train[inner_valid_idx]
        ranked = main.rank_features_chi2(X_inner_train, y_inner_train)
        weights = main.balanced_weights(y_inner_train)

        for k in candidate_k:
            selected = ranked[: int(k)]
            model = main.ebm_model(seed=seed + inner_fold, inner=True)
            model.fit(
                X_inner_train[:, selected],
                y_inner_train,
                sample_weight=weights,
            )
            proba = main.ordered_proba(model, X_inner_valid[:, selected])
            macro_f1 = float(
                f1_score(
                    y_inner_valid,
                    np.argmax(proba, axis=1),
                    average="macro",
                    labels=list(range(len(main.CLASS_ORDER))),
                    zero_division=0,
                )
            )
            fold_values[int(k)].append(macro_f1)
            score_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "k": int(k),
                    "macro_f1": macro_f1,
                }
            )

    means = {k: float(np.mean(values)) for k, values in fold_values.items()}
    chosen_k = max(candidate_k, key=lambda k: (means[int(k)], -int(k)))
    return {
        "chosen_k": int(chosen_k),
        "inner_scores": pd.DataFrame(score_rows),
        "candidate_means": means,
    }


def fit_selected_outer_model(
    main: Any,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_train = X[train_idx]
    y_train = y[train_idx]
    ranked = main.rank_features_chi2(X_train, y_train)
    selected = ranked[:k]
    weights = main.balanced_weights(y_train)
    model = main.ebm_model(seed=seed, inner=False)
    model.fit(X_train[:, selected], y_train, sample_weight=weights)
    proba = main.ordered_proba(model, X[test_idx][:, selected])
    return selected, np.argmax(proba, axis=1), proba


def build_prediction_frame(
    main: Any,
    payload: Dict[str, Any],
    user_ids: np.ndarray,
    y: np.ndarray,
    chosen_k: int,
    selected: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
) -> pd.DataFrame:
    test_idx = np.asarray(payload["test_indices"], dtype=int)
    rows = []
    for local_idx, global_idx in enumerate(test_idx):
        row = {
            "repeat": int(payload["repeat"]),
            "outer_fold": int(payload["fold"]),
            "model": "EBM",
            "k": int(chosen_k),
            "user_id": str(user_ids[global_idx]),
            "y_true": int(y[global_idx]),
            "y_true_label": main.CLASS_ORDER[int(y[global_idx])],
            "y_pred": int(y_pred[local_idx]),
            "y_pred_label": main.CLASS_ORDER[int(y_pred[local_idx])],
            "correct": bool(y_pred[local_idx] == y[global_idx]),
            "selected_feature_count": len(selected),
        }
        for class_idx, class_name in enumerate(main.CLASS_ORDER):
            row[f"prob_{class_name}"] = float(proba[local_idx, class_idx])
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_repeat_metrics(
    main: Any,
    predictions: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    repeat_rows = []
    for repeat in range(1, 6):
        subset = predictions[predictions["repeat"] == repeat].sort_values("user_id")
        y_true = subset["y_true"].to_numpy(dtype=int)
        proba = subset[[f"prob_{cls}" for cls in main.CLASS_ORDER]].to_numpy(dtype=float)
        row = main.metric_record(y_true, proba)
        row["model"] = "EBM"
        row["repeat"] = repeat
        row["n"] = len(subset)
        repeat_rows.append(row)
    repeat_df = pd.DataFrame(repeat_rows)

    summary_rows = []
    for metric in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_auc",
    ]:
        values = repeat_df[metric].to_numpy(dtype=float)
        summary_rows.append(
            {
                "model": "EBM",
                "n_repeats": len(values),
                "metric": metric,
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "ci_low_repeat_percentile": float(np.percentile(values, 2.5)),
                "ci_high_repeat_percentile": float(np.percentile(values, 97.5)),
            }
        )

    first_repeat = predictions[predictions["repeat"] == 1].sort_values("user_id")
    y_true = first_repeat["y_true"].to_numpy(dtype=int)
    proba = first_repeat[
        [f"prob_{cls}" for cls in main.CLASS_ORDER]
    ].to_numpy(dtype=float)
    point = main.metric_record(y_true, proba)
    per_class = main.per_class_record(y_true, proba)
    per_class_df = pd.DataFrame(per_class)
    per_class_df.insert(0, "dataset", "nested_oof_repeat1")
    per_class_df.insert(0, "model", "EBM")

    matrix = confusion_matrix(
        y_true,
        np.argmax(proba, axis=1),
        labels=list(range(len(main.CLASS_ORDER))),
    )
    long_rows = []
    for true_idx, true_label in enumerate(main.CLASS_ORDER):
        row_sum = int(matrix[true_idx].sum())
        for pred_idx, pred_label in enumerate(main.CLASS_ORDER):
            long_rows.append(
                {
                    "repeat": 1,
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "count": int(matrix[true_idx, pred_idx]),
                    "row_normalized": (
                        float(matrix[true_idx, pred_idx] / row_sum)
                        if row_sum
                        else 0.0
                    ),
                }
            )
    confusion_df = pd.DataFrame(long_rows)
    return repeat_df, pd.DataFrame(summary_rows), per_class_df, confusion_df


def plot_inner_curve(inner_scores: pd.DataFrame, candidate_k: Sequence[int]) -> None:
    per_outer = (
        inner_scores.groupby(["repeat", "outer_fold", "k"], as_index=False)[
            "macro_f1"
        ]
        .mean()
    )
    rows = []
    for k in candidate_k:
        values = per_outer[per_outer["k"] == k]["macro_f1"].to_numpy(dtype=float)
        rows.append(
            {
                "k": int(k),
                "mean": float(np.mean(values)),
                "low": float(np.percentile(values, 2.5)),
                "high": float(np.percentile(values, 97.5)),
            }
        )
    curve = pd.DataFrame(rows)
    curve.to_csv(
        OUT_DIR / "k_sensitivity_inner_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=300)
    ax.plot(curve["k"], curve["mean"], marker="o", color="#2F6B8A", linewidth=2)
    ax.fill_between(
        curve["k"],
        curve["low"],
        curve["high"],
        color="#8EBAD1",
        alpha=0.25,
        linewidth=0,
    )
    ax.set_xlabel("候选特征数 k")
    ax.set_ylabel("内层验证 Macro F1")
    ax.set_title("嵌套特征数敏感性（25 个外层训练折）")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_k_sensitivity_inner_macro_f1.png", bbox_inches="tight")
    plt.close(fig)


def plot_selection_frequency(frequency: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=300)
    colors = ["#C44E52" if value > 0 else "#D9D9D9" for value in frequency["count"]]
    ax.bar(frequency["k"].astype(str), frequency["count"], color=colors)
    for idx, value in enumerate(frequency["count"]):
        if value:
            ax.text(idx, value + 0.2, str(int(value)), ha="center", va="bottom")
    ax.set_xlabel("内层选中的特征数 k")
    ax.set_ylabel("外层折次数")
    ax.set_title("25 个外层折的 k 选择频次")
    ax.set_ylim(0, max(5, int(frequency["count"].max()) + 2))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_k_selection_frequency.png", bbox_inches="tight")
    plt.close(fig)


def build_report(
    selection_df: pd.DataFrame,
    frequency: pd.DataFrame,
    summary: pd.DataFrame,
    repeat_metrics: pd.DataFrame,
    main_validation: Dict[str, Any],
) -> None:
    selected_values = selection_df["selected_k"].value_counts().sort_index()
    mode_k = int(selection_df["selected_k"].mode().sort_values().iloc[0])
    expanded_only = selection_df[selection_df["selected_k"] > 30]
    metric_map = summary.set_index("metric")
    lines = [
        "# 特征数敏感性分析",
        "",
        "## 结论",
        "",
        f"- 25 个外层折的 k 选择结果："
        + "；".join(
            f"k={int(k)} 选择 {int(v)} 次" for k, v in selected_values.items()
        )
        + "。",
        f"- 众数为 `k={mode_k}`。",
    ]
    if expanded_only.empty:
        lines.append(
            "- 在完整候选集合中，没有任何外层折选择大于 30 的候选值；"
            "本批数据不支持较大的特征子集。"
        )
    else:
        lines.append(
            f"- 有 {len(expanded_only)} 个外层折选择大于 30 的 k，"
            "说明限制候选上界会改变外层折内的规则选择。"
        )
        lines.append(
            f"- 论文性能按 25 个外层折各自选择的 `k` 汇总；"
            f"最终部署模型仅在全部开发集上按预设部署值 `k={PRIMARY_FEATURE_COUNT}` 重训，"
            "不得把该重训模型在训练集上的表现当作验证性能。"
        )
    lines.extend(
        [
            "",
            "## 评价口径",
            "",
            "- 复用主实验 5×5 外层划分，共 25 个外层训练/测试折。",
            "- 每个外层训练集内部重新执行 4 折 StratifiedKFold、卡方排序和 EBM 内层验证。",
            "- 外层测试折不参与特征排序、k 选择或训练。",
            "- 候选集合预先固定为 "
            + "、".join(str(k) for k in CANDIDATE_K)
            + "。",
            "- 平局规则与主实验一致：优先较小 k。",
            "",
            "## 选定策略的嵌套性能",
            "",
            "| 指标 | 5 次重复 OOF 均值 | 标准差 | 重复间 2.5% | 重复间 97.5% |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for metric in [
        "accuracy",
        "macro_f1",
        "macro_auc",
    ]:
        row = metric_map.loc[metric]
        lines.append(
            f"| {metric} | {row['mean']:.4f} | {row['sd']:.4f} | "
            f"{row['ci_low_repeat_percentile']:.4f} | "
            f"{row['ci_high_repeat_percentile']:.4f} |"
        )
    lines.extend(
        [
            "",
            "重复间区间只描述五个重复外层 CV 结果的离散程度，不替代患者层面的 "
            "bootstrap 置信区间。",
            "",
            "## 选择频次",
            "",
            "| k | 选择次数 | 比例 |",
            "|---:|---:|---:|",
        ]
    )
    for _, row in frequency.iterrows():
        lines.append(
            f"| {int(row['k'])} | {int(row['count'])} | {row['frequency']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- 内层 F1 是特征数选择依据，不能当作独立测试性能。",
            "- 固定 k 的外层表现若用于论文，只能作为预先声明的敏感性描述，不能反过来用于挑选 k。",
            "- 主模型原始自动校验状态："
            f"{main_validation.get('status', 'unknown')}；"
            f"{main_validation.get('n_checks', 'unknown')} 项检查，"
            f"失败 {main_validation.get('n_failed', 'unknown')} 项。",
            "",
            "## 文件",
            "",
            "- `k_sensitivity_inner_scores.csv`：全部内层折的候选 k 得分。",
            "- `k_sensitivity_fold_selection.csv`：每个外层折的 k 选择。",
            "- `k_sensitivity_selection_frequency.csv`：k 选择频次。",
            "- `k_selected_outer_predictions.csv`：选定策略的外层预测。",
            "- `k_selected_outer_metrics.csv`：逐外层折指标。",
            "- `k_selected_per_class_metrics.csv`：Repeat 1 汇总 OOF 逐类指标。",
            "- `k_selected_confusion_matrix.csv`：Repeat 1 汇总 OOF 混淆矩阵。",
            "- `figures/figure_k_sensitivity_inner_macro_f1.png`：特征数—内层 Macro F1 图。",
            "- `figures/figure_k_selection_frequency.png`：k 选择频次图。",
        ]
    )
    (OUT_DIR / "特征数敏感性报告.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    for path in [OUT_DIR, FIG_DIR, SENS_CHECKPOINT_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    main_module = load_main_module()

    (
        _,
        X,
        y,
        user_ids,
        feature_names,
        _,
        _,
        _,
        _,
    ) = main_module.load_inputs()
    checkpoints = load_checkpoints()
    inner_frames: List[pd.DataFrame] = []
    selection_rows: List[Dict[str, Any]] = []
    prediction_frames: List[pd.DataFrame] = []
    fold_metric_rows: List[Dict[str, Any]] = []

    for payload in checkpoints:
        repeat = int(payload["repeat"])
        fold = int(payload["fold"])
        train_idx = np.asarray(payload["train_indices"], dtype=int)
        test_idx = np.asarray(payload["test_indices"], dtype=int)
        if set(train_idx).intersection(set(test_idx)):
            raise RuntimeError(f"Train/test overlap in repeat={repeat}, fold={fold}")

        checkpoint = sensitivity_checkpoint_path(repeat, fold)
        if args.resume and checkpoint.exists():
            sensitivity_payload = joblib.load(checkpoint)
            print(f"[resume] repeat={repeat} fold={fold}", flush=True)
        else:
            started = time.time()
            outer_seed = main_module.RANDOM_STATE + repeat * 101
            result = evaluate_candidate_k(
                main_module,
                X[train_idx],
                y[train_idx],
                CANDIDATE_K,
                inner_folds=4,
                seed=outer_seed + fold * 17,
                repeat=repeat,
                outer_fold=fold,
            )
            sensitivity_payload = {
                "repeat": repeat,
                "fold": fold,
                "chosen_k": result["chosen_k"],
                "candidate_means": result["candidate_means"],
                "inner_scores": result["inner_scores"],
                "elapsed_seconds": time.time() - started,
            }
            joblib.dump(sensitivity_payload, checkpoint)
            print(
                f"[done] repeat={repeat} fold={fold} "
                f"k={result['chosen_k']} time={time.time() - started:.1f}s",
                flush=True,
            )

        chosen_k = int(sensitivity_payload["chosen_k"])
        inner_scores = sensitivity_payload["inner_scores"].copy()
        inner_frames.append(inner_scores)
        selection_rows.append(
            {
                "repeat": repeat,
                "outer_fold": fold,
                "selected_k": chosen_k,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
            }
        )

        ranked_outer = main_module.rank_features_chi2(X[train_idx], y[train_idx])
        selected = ranked_outer[:chosen_k]
        original_selected = np.asarray(payload["selected_indices"], dtype=int)
        can_reuse_main_prediction = (
            chosen_k == int(payload["k"])
            and np.array_equal(selected, original_selected)
        )
        if can_reuse_main_prediction:
            proba = np.asarray(payload["proba_map"]["EBM"], dtype=float)
            y_pred = np.argmax(proba, axis=1)
        else:
            selected, y_pred, proba = fit_selected_outer_model(
                main_module,
                X,
                y,
                train_idx,
                test_idx,
                chosen_k,
                seed=main_module.RANDOM_STATE + repeat * 101 + fold,
            )

        predictions = build_prediction_frame(
            main_module,
            payload,
            user_ids,
            y,
            chosen_k,
            selected,
            y_pred,
            proba,
        )
        prediction_frames.append(predictions)
        y_test = y[test_idx]
        metric = main_module.metric_record(y_test, proba)
        metric.update(
            {
                "model": "EBM",
                "repeat": repeat,
                "outer_fold": fold,
                "k": chosen_k,
                "n_test": len(test_idx),
                "reused_main_prediction": bool(can_reuse_main_prediction),
            }
        )
        fold_metric_rows.append(metric)

    inner_scores_df = pd.concat(inner_frames, ignore_index=True)
    selection_df = pd.DataFrame(selection_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    fold_metrics_df = pd.DataFrame(fold_metric_rows)

    per_candidate = []
    for k in CANDIDATE_K:
        subset = inner_scores_df[inner_scores_df["k"] == k]
        per_candidate.append(
            {
                "k": int(k),
                "n_inner_predictions": len(subset),
                "mean_inner_macro_f1": float(subset["macro_f1"].mean()),
                "sd_inner_macro_f1": float(subset["macro_f1"].std(ddof=1)),
                "selected_count": int((selection_df["selected_k"] == k).sum()),
            }
        )
    candidate_df = pd.DataFrame(per_candidate)
    candidate_df["selected_frequency"] = candidate_df["selected_count"] / len(selection_df)

    repeat_df, summary_df, per_class_df, confusion_df = summarize_repeat_metrics(
        main_module,
        predictions_df,
    )

    inner_scores_df.to_csv(
        OUT_DIR / "k_sensitivity_inner_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )
    selection_df.to_csv(
        OUT_DIR / "k_sensitivity_fold_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )
    candidate_df.to_csv(
        OUT_DIR / "k_sensitivity_selection_frequency.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions_df.to_csv(
        OUT_DIR / "k_selected_outer_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fold_metrics_df.to_csv(
        OUT_DIR / "k_selected_outer_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    repeat_df.to_csv(
        OUT_DIR / "k_selected_repeat_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_df.to_csv(
        OUT_DIR / "k_selected_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_class_df.to_csv(
        OUT_DIR / "k_selected_per_class_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    confusion_df.to_csv(
        OUT_DIR / "k_selected_confusion_matrix.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_inner_curve(inner_scores_df, CANDIDATE_K)
    plot_selection_frequency(
        candidate_df.rename(columns={"selected_count": "count"})
    )
    validation_path = MAIN_OUT / "output_validation_report.json"
    main_validation = (
        json.loads(validation_path.read_text(encoding="utf-8"))
        if validation_path.exists()
        else {}
    )
    build_report(
        selection_df,
        candidate_df.rename(columns={"selected_count": "count", "selected_frequency": "frequency"}),
        summary_df,
        repeat_df,
        main_validation,
    )

    print("selected k counts:")
    print(selection_df["selected_k"].value_counts().sort_index().to_string())
    print(f"saved: {OUT_DIR}")


if __name__ == "__main__":
    main()
