# -*- coding: utf-8 -*-
"""Fair text baselines on the exact 5x5 outer folds of the EBM experiment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "experiment" / "scripts"
MAIN_OUT = ROOT / "experiment" / "outputs_ebm_main"
CHECKPOINT_DIR = MAIN_OUT / "checkpoints"
OUT_DIR = ROOT / "outputs" / "revision" / "02_文本基线公平比较"
FIG_DIR = OUT_DIR / "figures"
RAW_DIR = ROOT / "experiment" / "data" / "raw"
RANDOM_STATE = 42
MAX_FEATURES = 20000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=5000)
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


def load_text_map() -> Tuple[Dict[Tuple[str, str], str], pd.DataFrame]:
    result: Dict[Tuple[str, str], str] = {}
    duplicate_rows = []
    for filename, source in [("train.json", "train"), ("dev.json", "dev")]:
        with (RAW_DIR / filename).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = "\n".join(
                    [
                        str(row.get("chief_complaint", "")),
                        str(row.get("description", "")),
                        str(row.get("detection", "")),
                    ]
                )
                key = (str(row["user_id"]), source)
                # The source JSONL contains a few duplicate user/source records.
                # The legacy TF-IDF baseline used the first record; preserve that
                # deterministic rule and document it in the output manifest.
                if key in result:
                    duplicate_rows.append(
                        {
                            "user_id": key[0],
                            "source_raw": source,
                            "resolved_text_source": "first_record",
                            "text_identical": bool(result[key] == text),
                        }
                    )
                    continue
                result[key] = text
    return result, pd.DataFrame(duplicate_rows)


def build_aligned_text(
    data: pd.DataFrame,
    text_map: Dict[Tuple[str, str], str],
) -> np.ndarray:
    source_rows = pd.read_csv(
        ROOT / "experiment" / "outputs" / "dataset_final_6class.csv",
        encoding="utf-8-sig",
        usecols=["user_id", "source_raw"],
    )
    source_rows["user_id"] = source_rows["user_id"].astype(str)
    if source_rows["user_id"].duplicated().any():
        raise RuntimeError("Duplicated user_id in dataset_final_6class.csv")
    source_map = source_rows.set_index("user_id")["source_raw"].to_dict()
    texts = []
    missing = []
    for user_id in data["user_id"].astype(str):
        source = str(source_map.get(user_id, ""))
        text = text_map.get((user_id, source))
        if text is None:
            missing.append((user_id, source))
            text = ""
        texts.append(text)
    if missing:
        raise RuntimeError(f"Missing raw text for {len(missing)} rows: {missing[:5]}")
    if any(not text.strip() for text in texts):
        raise RuntimeError("Empty raw text found in the aligned development set")
    return np.asarray(texts, dtype=object)


def tokenize(text: str) -> List[str]:
    import jieba

    return [
        token.strip()
        for token in jieba.lcut(text)
        if token.strip() and not re.fullmatch(r"\s+", token)
    ]


def build_models() -> Dict[str, Pipeline]:
    vectorizer_args = {
        "analyzer": "word",
        "tokenizer": tokenize,
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_features": MAX_FEATURES,
        "sublinear_tf": True,
    }
    return {
        "TF-IDF+LR": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_args)),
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
                ("tfidf", TfidfVectorizer(**vectorizer_args)),
                (
                    "svm",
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


def ordered_proba(
    model: Pipeline,
    texts: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    raw = np.asarray(model.predict_proba(texts), dtype=float)
    ordered = np.zeros((len(texts), n_classes), dtype=float)
    for source_col, class_idx in enumerate(np.asarray(model.classes_, dtype=int)):
        ordered[:, int(class_idx)] = raw[:, source_col]
    return ordered


def checkpoint_path(model_name: str, repeat: int, fold: int) -> Path:
    safe_name = model_name.replace("+", "_").replace("-", "_")
    return OUT_DIR / "checkpoints" / (
        f"{safe_name}_repeat_{repeat:02d}_fold_{fold:02d}.joblib"
    )


def split_digest(indices: np.ndarray, user_ids: np.ndarray) -> str:
    joined = "\n".join(sorted(str(user_ids[index]) for index in indices))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def exact_mcnemar_p(b_count: int, c_count: int) -> float:
    total = b_count + c_count
    if total == 0:
        return 1.0
    return float(
        binomtest(
            min(b_count, c_count),
            total,
            p=0.5,
            alternative="two-sided",
        ).pvalue
    )


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=list(range(n_classes)),
            zero_division=0,
        )
    )


def paired_comparison(
    main: Any,
    y_true: np.ndarray,
    pred_ebm: np.ndarray,
    pred_text: np.ndarray,
    n_bootstrap: int,
    n_permutations: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    correct_ebm = pred_ebm == y_true
    correct_text = pred_text == y_true
    ebm_only = int(np.sum(correct_ebm & ~correct_text))
    text_only = int(np.sum(~correct_ebm & correct_text))
    mcnemar = pd.DataFrame(
        [
            {
                "dataset": "nested_oof_repeat1_aligned",
                "model_a": "EBM",
                "model_b": "TF-IDF+LR",
                "n": len(y_true),
                "accuracy_ebm": float(np.mean(correct_ebm)),
                "accuracy_tfidf_lr": float(np.mean(correct_text)),
                "delta_accuracy_ebm_minus_text": float(
                    np.mean(correct_ebm) - np.mean(correct_text)
                ),
                "ebm_only_correct": ebm_only,
                "text_only_correct": text_only,
                "p_value_exact": exact_mcnemar_p(ebm_only, text_only),
            }
        ]
    )

    n_classes = len(main.CLASS_ORDER)
    observed = macro_f1(y_true, pred_ebm, n_classes) - macro_f1(
        y_true,
        pred_text,
        n_classes,
    )
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    boot_deltas = np.empty(n_bootstrap, dtype=float)
    for idx in range(n_bootstrap):
        sample = rng.integers(0, n, size=n)
        boot_deltas[idx] = macro_f1(
            y_true[sample],
            pred_ebm[sample],
            n_classes,
        ) - macro_f1(y_true[sample], pred_text[sample], n_classes)
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])

    perm_deltas = np.empty(n_permutations, dtype=float)
    for idx in range(n_permutations):
        swap = rng.random(n) < 0.5
        perm_ebm = np.where(swap, pred_text, pred_ebm)
        perm_text = np.where(swap, pred_ebm, pred_text)
        perm_deltas[idx] = macro_f1(
            y_true,
            perm_ebm,
            n_classes,
        ) - macro_f1(y_true, perm_text, n_classes)
    p_permutation = float(
        (1 + np.sum(np.abs(perm_deltas) >= abs(observed)))
        / (n_permutations + 1)
    )
    delta = pd.DataFrame(
        [
            {
                "dataset": "nested_oof_repeat1_aligned",
                "comparison": "EBM minus TF-IDF+LR",
                "macro_f1_ebm": macro_f1(y_true, pred_ebm, n_classes),
                "macro_f1_tfidf_lr": macro_f1(y_true, pred_text, n_classes),
                "delta_macro_f1": observed,
                "bootstrap_ci_low": float(ci_low),
                "bootstrap_ci_high": float(ci_high),
                "p_paired_permutation": p_permutation,
                "n_bootstrap": n_bootstrap,
                "n_permutations": n_permutations,
            }
        ]
    )
    return mcnemar, delta


def delong_comparison(
    main: Any,
    y_true: np.ndarray,
    proba_ebm: np.ndarray,
    proba_text: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for class_idx, class_name in enumerate(main.CLASS_ORDER):
        y_binary = (y_true == class_idx).astype(int)
        n_pos, n_neg, a1, b1, auc1 = main.compute_auc_components(
            y_binary,
            proba_ebm[:, class_idx],
        )
        _, _, a2, b2, auc2 = main.compute_auc_components(
            y_binary,
            proba_text[:, class_idx],
        )
        z_value, p_value = main.delong_pair(
            n_pos,
            n_neg,
            a1,
            b1,
            auc1,
            a2,
            b2,
            auc2,
        )
        rows.append(
            {
                "syndrome": class_name,
                "auc_ebm": auc1,
                "auc_tfidf_lr": auc2,
                "delta_auc_ebm_minus_text": auc1 - auc2,
                "z": z_value,
                "p_value": p_value,
            }
        )
    result = pd.DataFrame(rows)
    result["p_bonferroni"] = np.minimum(
        1.0,
        result["p_value"] * len(main.CLASS_ORDER),
    )
    return result


def bootstrap_metric_and_class(
    main: Any,
    y_true: np.ndarray,
    proba: np.ndarray,
    model_name: str,
    n_bootstrap: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    point = main.metric_record(y_true, proba)
    point_classes = main.per_class_record(y_true, proba)
    metric_values = {key: np.empty(n_bootstrap, dtype=float) for key in point}
    class_values = {
        cls: {
            key: np.empty(n_bootstrap, dtype=float)
            for key in ["precision", "recall", "f1"]
        }
        for cls in main.CLASS_ORDER
    }
    for idx in range(n_bootstrap):
        sample = rng.integers(0, n, size=n)
        boot_metric = main.metric_record(y_true[sample], proba[sample])
        for key in metric_values:
            metric_values[key][idx] = boot_metric[key]
        for class_idx, class_row in enumerate(
            main.per_class_record(y_true[sample], proba[sample])
        ):
            cls = main.CLASS_ORDER[class_idx]
            for key in ["precision", "recall", "f1"]:
                class_values[cls][key][idx] = class_row[key]

    metric_rows = []
    for key, estimate in point.items():
        low, high = np.nanpercentile(metric_values[key], [2.5, 97.5])
        metric_rows.append(
            {
                "model": model_name,
                "metric": key,
                "estimate": estimate,
                "ci_low": float(low),
                "ci_high": float(high),
                "n_bootstrap": n_bootstrap,
            }
        )
    class_rows = []
    for class_idx, class_row in enumerate(point_classes):
        cls = main.CLASS_ORDER[class_idx]
        row = {
            "model": model_name,
            "syndrome": cls,
            "support": int(class_row["support"]),
        }
        for key in ["precision", "recall", "f1"]:
            low, high = np.nanpercentile(class_values[cls][key], [2.5, 97.5])
            row[key] = float(class_row[key])
            row[f"{key}_ci_low"] = float(low)
            row[f"{key}_ci_high"] = float(high)
        class_rows.append(row)
    return pd.DataFrame(metric_rows), pd.DataFrame(class_rows)


def confusion_long(
    main: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(main.CLASS_ORDER))),
    )
    rows = []
    for true_idx, true_name in enumerate(main.CLASS_ORDER):
        row_sum = int(matrix[true_idx].sum())
        for pred_idx, pred_name in enumerate(main.CLASS_ORDER):
            rows.append(
                {
                    "dataset": "nested_oof_repeat1_aligned",
                    "model": model_name,
                    "true_label": true_name,
                    "predicted_label": pred_name,
                    "count": int(matrix[true_idx, pred_idx]),
                    "row_normalized": (
                        float(matrix[true_idx, pred_idx] / row_sum)
                        if row_sum
                        else 0.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_aligned_comparison(
    summary: pd.DataFrame,
    main_summary: pd.DataFrame,
) -> None:
    selected = summary[summary["model"] == "TF-IDF+LR"].iloc[0]
    main_wide = main_summary.pivot(
        index="model",
        columns="metric",
        values="mean",
    )
    ebm = main_wide.loc["EBM"]
    metrics = ["accuracy", "macro_f1", "macro_auc"]
    labels = ["Accuracy", "Macro F1", "Macro AUC"]
    values_ebm = [float(ebm[metric]) for metric in metrics]
    values_text = [float(selected[f"{metric}_mean"]) for metric in metrics]

    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=300)
    bars_ebm = ax.bar(x - width / 2, values_ebm, width, label="EBM", color="#2F6B8A")
    bars_text = ax.bar(
        x + width / 2,
        values_text,
        width,
        label="TF-IDF+LR",
        color="#D08A3E",
    )
    for bars in [bars_ebm, bars_text]:
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("五折外层 OOF 均值")
    ax.set_title("结构化 EBM 与对齐文本基线", pad=28)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure_text_vs_ebm_aligned.png", bbox_inches="tight")
    plt.close(fig)


def write_report(
    summary: pd.DataFrame,
    repeat_metrics: pd.DataFrame,
    mcnemar: pd.DataFrame,
    delta: pd.DataFrame,
    delong: pd.DataFrame,
) -> None:
    lr = summary[summary["model"] == "TF-IDF+LR"].iloc[0]
    svm = summary[summary["model"] == "TF-IDF+SVM"].iloc[0]
    m = mcnemar.iloc[0]
    d = delta.iloc[0]
    significant_delong = int(
        (
            (delong["p_bonferroni"] < 0.05)
            & (delong["delta_auc_ebm_minus_text"] > 0)
        ).sum()
    )
    lines = [
        "# 文本基线公平比较",
        "",
        "## 结论",
        "",
        f"- 主文本基线 `TF-IDF+LR` 的 5×5 外层 OOF Macro F1 为 "
        f"{lr['macro_f1_mean']:.4f}（重复间标准差 {lr['macro_f1_sd']:.4f}）。",
        f"- 辅助文本基线 `TF-IDF+SVM` 的 Macro F1 为 "
        f"{svm['macro_f1_mean']:.4f}（标准差 {svm['macro_f1_sd']:.4f}）。",
        f"- 与 EBM 的配对 McNemar 检验：EBM 单独正确 {int(m['ebm_only_correct'])} 例，"
        f"文本模型单独正确 {int(m['text_only_correct'])} 例，"
        f"精确双侧 `p={m['p_value_exact']:.4f}`。",
        f"- EBM 减文本模型的 Macro F1 差为 {d['delta_macro_f1']:+.4f}，"
        f"患者级 bootstrap 95% CI "
        f"[{d['bootstrap_ci_low']:+.4f}, {d['bootstrap_ci_high']:+.4f}]，"
        f"配对置换 `p={d['p_paired_permutation']:.4f}`。",
        f"- 逐证型 AUC 的 Bonferroni 校正后，EBM AUC 显著更高的类别数为 "
        f"{significant_delong}/6。",
        "",
        "## 公平性口径",
        "",
        "- 使用与主实验完全相同的 1886 条六类样本、相同标签和 25 个外层训练/测试折。",
        "- 文本向量器和分类器只在每个外层训练折拟合，外层测试折不参与词表构建或调参。",
        "- 文本输入为 `chief_complaint + description + detection`；结构化输入为 71 个二值四诊特征。",
        "- 两条路径标签相同、外层划分相同，但原始文本信息量更宽，故结果应表述为"
        "“在该数据与既定输入定义下的对照”，不能解释为严格的信息等价实验。",
        "- 旧稿中单套 5 折的 `TF-IDF+LR` 结果不进入本主表，避免与 5×5 嵌套外层结果混用。",
        "",
        "## 重复外层结果",
        "",
        "| 模型 | 重复 | Accuracy | Macro F1 | Macro AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in repeat_metrics.sort_values(["model", "repeat"]).iterrows():
        lines.append(
            f"| {row['model']} | {int(row['repeat'])} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['macro_auc']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 文件",
            "",
            "- `aligned_outer_fold_manifest.csv`：外层折编号、样本量及 ID 哈希。",
            "- `text_outer_predictions.csv`：两个文本模型的逐折外层预测概率。",
            "- `text_outer_fold_metrics.csv`：逐外层折指标。",
            "- `text_outer_repeat_metrics.csv`：每次完整重复的 OOF 指标。",
            "- `text_model_summary.csv`：五次重复的均值与标准差。",
            "- `text_per_class_metrics_repeat1.csv`：文本模型逐类指标。",
            "- `text_confidence_intervals_repeat1.csv`：患者级 bootstrap 区间。",
            "- `text_confusion_matrix_repeat1.csv`：混淆矩阵长表。",
            "- `stats_ebm_vs_text_mcnemar.csv`、`stats_ebm_vs_text_macro_f1_delta.csv`：主统计比较。",
            "- `stats_ebm_vs_text_delong.csv`：逐证型 AUC 配对比较。",
        ]
    )
    (OUT_DIR / "文本基线公平比较报告.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    for path in [OUT_DIR, FIG_DIR, OUT_DIR / "checkpoints"]:
        path.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    main_module = load_main_module()
    (
        train_data,
        _,
        y,
        user_ids,
        _,
        _,
        _,
        _,
        _,
    ) = main_module.load_inputs()
    text_map, duplicate_text_rows = load_text_map()
    texts = build_aligned_text(train_data, text_map)

    checkpoint_files = sorted(CHECKPOINT_DIR.glob("outer_repeat_*_fold_*.joblib"))
    if len(checkpoint_files) != 25:
        raise RuntimeError(f"Expected 25 main checkpoints, found {len(checkpoint_files)}")
    main_payloads = [
        joblib.load(path)
        for path in checkpoint_files
    ]
    main_payloads.sort(key=lambda row: (int(row["repeat"]), int(row["fold"])))

    models = build_models()
    prediction_frames: List[pd.DataFrame] = []
    fold_metric_frames: List[pd.DataFrame] = []
    manifest_rows = []

    for payload in main_payloads:
        repeat = int(payload["repeat"])
        fold = int(payload["fold"])
        train_idx = np.asarray(payload["train_indices"], dtype=int)
        test_idx = np.asarray(payload["test_indices"], dtype=int)
        if set(train_idx).intersection(set(test_idx)):
            raise RuntimeError(f"Train/test overlap at repeat={repeat}, fold={fold}")
        manifest_rows.append(
            {
                "repeat": repeat,
                "outer_fold": fold,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "train_id_sha256": split_digest(train_idx, user_ids),
                "test_id_sha256": split_digest(test_idx, user_ids),
            }
        )

        for model_name, model in models.items():
            path = checkpoint_path(model_name, repeat, fold)
            if args.resume and path.exists():
                result = joblib.load(path)
                print(f"[resume] {model_name} repeat={repeat} fold={fold}", flush=True)
            else:
                started = time.time()
                model.fit(texts[train_idx], y[train_idx])
                proba = ordered_proba(
                    model,
                    texts[test_idx],
                    len(main_module.CLASS_ORDER),
                )
                result = {
                    "model": model_name,
                    "repeat": repeat,
                    "outer_fold": fold,
                    "test_indices": test_idx,
                    "proba": proba,
                    "elapsed_seconds": time.time() - started,
                }
                joblib.dump(result, path)
                print(
                    f"[done] {model_name} repeat={repeat} fold={fold} "
                    f"time={result['elapsed_seconds']:.1f}s",
                    flush=True,
                )

            proba = np.asarray(result["proba"], dtype=float)
            y_pred = np.argmax(proba, axis=1)
            metric = main_module.metric_record(y[test_idx], proba)
            metric.update(
                {
                    "model": model_name,
                    "repeat": repeat,
                    "outer_fold": fold,
                    "n_test": len(test_idx),
                }
            )
            fold_metric_frames.append(pd.DataFrame([metric]))

            rows = []
            for local_idx, global_idx in enumerate(test_idx):
                row = {
                    "repeat": repeat,
                    "outer_fold": fold,
                    "model": model_name,
                    "user_id": str(user_ids[global_idx]),
                    "y_true": int(y[global_idx]),
                    "y_true_label": main_module.CLASS_ORDER[int(y[global_idx])],
                    "y_pred": int(y_pred[local_idx]),
                    "y_pred_label": main_module.CLASS_ORDER[int(y_pred[local_idx])],
                    "correct": bool(y_pred[local_idx] == y[global_idx]),
                }
                for class_idx, class_name in enumerate(main_module.CLASS_ORDER):
                    row[f"prob_{class_name}"] = float(proba[local_idx, class_idx])
                rows.append(row)
            prediction_frames.append(pd.DataFrame(rows))

    manifest = pd.DataFrame(manifest_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_metrics = pd.concat(fold_metric_frames, ignore_index=True)

    for repeat in range(1, 6):
        for model_name in models:
            subset = predictions[
                (predictions["repeat"] == repeat)
                & (predictions["model"] == model_name)
            ]
            if len(subset) != len(y) or subset["user_id"].nunique() != len(y):
                raise RuntimeError(
                    f"Incomplete OOF coverage for {model_name}, repeat={repeat}"
                )

    repeat_rows = []
    for repeat in range(1, 6):
        for model_name in models:
            subset = predictions[
                (predictions["repeat"] == repeat)
                & (predictions["model"] == model_name)
            ].sort_values("user_id")
            proba = subset[
                [f"prob_{cls}" for cls in main_module.CLASS_ORDER]
            ].to_numpy(dtype=float)
            row = main_module.metric_record(
                subset["y_true"].to_numpy(dtype=int),
                proba,
            )
            row.update(
                {
                    "model": model_name,
                    "repeat": repeat,
                    "n": len(subset),
                }
            )
            repeat_rows.append(row)
    repeat_metrics = pd.DataFrame(repeat_rows)

    summary_rows = []
    for model_name in models:
        model_repeats = repeat_metrics[repeat_metrics["model"] == model_name]
        for metric in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "macro_auc",
        ]:
            values = model_repeats[metric].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "model": model_name,
                    "n_repeats": len(values),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary_wide = summary.pivot(
        index="model",
        columns="metric",
        values=["mean", "sd"],
    )
    summary_wide.columns = [
        f"{metric}_{stat}" for stat, metric in summary_wide.columns
    ]
    summary_wide = summary_wide.reset_index()
    summary_wide = summary_wide[
        [
            "model",
            "accuracy_mean",
            "accuracy_sd",
            "macro_f1_mean",
            "macro_f1_sd",
            "macro_auc_mean",
            "macro_auc_sd",
        ]
    ]

    # Patient-level statistics use repeat 1 from the final k=60 revision.
    # Never substitute the legacy k=30 predictions from outputs_ebm_main.
    ebm_oof = pd.read_csv(
        OUT_DIR.parent
        / "01_主模型_EBM"
        / "nested_selected_outer_predictions.csv",
        encoding="utf-8-sig",
    )
    ebm_oof = ebm_oof[
        (ebm_oof["repeat"] == 1) & (ebm_oof["model"] == "EBM")
    ].sort_values("user_id")
    text_lr = predictions[
        (predictions["repeat"] == 1) & (predictions["model"] == "TF-IDF+LR")
    ].sort_values("user_id")
    if not np.array_equal(
        ebm_oof["user_id"].to_numpy(dtype=str),
        text_lr["user_id"].to_numpy(dtype=str),
    ):
        raise RuntimeError("EBM and text OOF predictions are not patient-aligned")
    y_repeat1 = ebm_oof["y_true"].to_numpy(dtype=int)
    if not np.array_equal(y_repeat1, text_lr["y_true"].to_numpy(dtype=int)):
        raise RuntimeError("EBM and text OOF labels do not match")
    pred_ebm = ebm_oof["y_pred"].to_numpy(dtype=int)
    pred_text = text_lr["y_pred"].to_numpy(dtype=int)
    proba_ebm = ebm_oof[
        [f"prob_{cls}" for cls in main_module.CLASS_ORDER]
    ].to_numpy(dtype=float)
    proba_text = text_lr[
        [f"prob_{cls}" for cls in main_module.CLASS_ORDER]
    ].to_numpy(dtype=float)

    mcnemar_df, delta_df = paired_comparison(
        main_module,
        y_repeat1,
        pred_ebm,
        pred_text,
        n_bootstrap=args.bootstrap,
        n_permutations=args.permutations,
    )
    delong_df = delong_comparison(
        main_module,
        y_repeat1,
        proba_ebm,
        proba_text,
    )

    ci_frames = []
    class_frames = []
    confusion_frames = []
    for model_name, proba, pred in [
        ("EBM", proba_ebm, pred_ebm),
        ("TF-IDF+LR", proba_text, pred_text),
    ]:
        ci_df, class_df = bootstrap_metric_and_class(
            main_module,
            y_repeat1,
            proba,
            model_name,
            n_bootstrap=args.bootstrap,
        )
        ci_frames.append(ci_df)
        class_frames.append(class_df)
        confusion_frames.append(
            confusion_long(main_module, y_repeat1, pred, model_name)
        )

    main_summary = pd.read_csv(
        OUT_DIR.parent / "01_主模型_EBM" / "nested_summary.csv",
        encoding="utf-8-sig",
    )
    plot_aligned_comparison(summary_wide, main_summary)

    manifest.to_csv(
        OUT_DIR / "aligned_outer_fold_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    duplicate_text_rows.to_csv(
        OUT_DIR / "duplicate_text_source_records.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions.to_csv(
        OUT_DIR / "text_outer_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fold_metrics.to_csv(
        OUT_DIR / "text_outer_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    repeat_metrics.to_csv(
        OUT_DIR / "text_outer_repeat_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_wide.to_csv(
        OUT_DIR / "text_model_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(class_frames, ignore_index=True).to_csv(
        OUT_DIR / "text_per_class_metrics_repeat1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(ci_frames, ignore_index=True).to_csv(
        OUT_DIR / "text_confidence_intervals_repeat1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(confusion_frames, ignore_index=True).to_csv(
        OUT_DIR / "text_confusion_matrix_repeat1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    mcnemar_df.to_csv(
        OUT_DIR / "stats_ebm_vs_text_mcnemar.csv",
        index=False,
        encoding="utf-8-sig",
    )
    delta_df.to_csv(
        OUT_DIR / "stats_ebm_vs_text_macro_f1_delta.csv",
        index=False,
        encoding="utf-8-sig",
    )
    delong_df.to_csv(
        OUT_DIR / "stats_ebm_vs_text_delong.csv",
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "primary_text_baseline": "TF-IDF+LR",
        "auxiliary_text_baseline": "TF-IDF+SVM",
        "text_fields": ["chief_complaint", "description", "detection"],
        "vectorizer": {
            "analyzer": "word",
            "tokenizer": "jieba",
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_features": MAX_FEATURES,
            "sublinear_tf": True,
        },
        "outer_folds": (
            "The same stored 5x5 patient-level outer-fold definitions used by "
            "the revised EBM analysis."
        ),
        "ebm_statistics_reference": (
            "outputs/revision/01_主模型_EBM/nested_selected_outer_predictions.csv"
        ),
        "ebm_feature_count": 60,
        "n_samples": len(y),
        "class_order": list(main_module.CLASS_ORDER),
        "random_state": RANDOM_STATE,
        "duplicate_text_source_records": len(duplicate_text_rows),
        "duplicate_text_resolution": "first record, matching the legacy baseline",
    }
    (OUT_DIR / "text_baseline_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(
        summary_wide,
        repeat_metrics,
        mcnemar_df,
        delta_df,
        delong_df,
    )
    print(summary_wide.to_string(index=False))
    print(mcnemar_df.to_string(index=False))
    print(delta_df.to_string(index=False))
    print(f"saved: {OUT_DIR}")


if __name__ == "__main__":
    main()
