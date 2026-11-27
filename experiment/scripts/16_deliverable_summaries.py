# -*- coding: utf-8 -*-
"""Generate paper-friendly summary tables from the experiment outputs."""

import os

import pandas as pd


OUT_DIR = os.path.join("experiment", "outputs")

CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]


def main():
    cv_metrics = pd.read_csv(
        os.path.join(OUT_DIR, "cv_metrics.csv"),
        encoding="utf-8-sig",
    )
    dist = pd.read_csv(
        os.path.join(OUT_DIR, "class_distribution_final.csv"),
        encoding="utf-8-sig",
    )
    summary = pd.read_csv(
        os.path.join(OUT_DIR, "model_performance_summary.csv"),
        encoding="utf-8-sig",
    )

    ranked = summary.sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    ranked.to_csv(
        os.path.join(OUT_DIR, "model_performance_ranked.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    class_rows = []
    for cls in CLASS_ORDER:
        n = int(dist.loc[dist["syndrome"] == cls, "count"].iloc[0])
        for model in cv_metrics["model"].unique():
            sub = cv_metrics[cv_metrics["model"] == model]
            class_rows.append(
                {
                    "model": model,
                    "syndrome": cls,
                    "n_samples": n,
                    "recall_mean": round(float(sub[f"recall_{cls}"].mean()), 4),
                    "recall_std": round(float(sub[f"recall_{cls}"].std()), 4),
                    "f1_mean": round(float(sub[f"f1_{cls}"].mean()), 4),
                    "f1_std": round(float(sub[f"f1_{cls}"].std()), 4),
                }
            )
    per_class = pd.DataFrame(class_rows)
    per_class.to_csv(
        os.path.join(OUT_DIR, "model_per_class_metrics.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    spec = pd.read_csv(
        os.path.join(OUT_DIR, "feature_selection_core.csv"),
        encoding="utf-8-sig",
    )
    dict_rows = [
        {"column": "user_id", "type": "str", "description": "TCM-SD 原始样本标识"},
        {"column": "source_raw", "type": "str", "description": "数据来源子集：train 或 dev"},
        {"column": "lcd_name", "type": "str", "description": "原始中医病名（消渴病等）"},
        {"column": "syndrome_original", "type": "str", "description": "TCM-SD 原始证型标签（未用于建模）"},
        {"column": "syndrome_guideline", "type": "str", "description": "按 2024 指南规则重标后的证型标签"},
        {"column": "top_scores", "type": "str", "description": "指南评分最高的候选证型及得分"},
        {"column": "n_eligible", "type": "int", "description": "得分达到阈值 2.0 的候选证型数"},
    ]
    for _, row in spec.iterrows():
        dict_rows.append(
            {
                "column": row["feature"],
                "type": "binary",
                "description": f"{row['feature_type']}：{row['rationale']}",
            }
        )
        dict_rows.append(
            {
                "column": f"{row['feature']}_match",
                "type": "str",
                "description": "该四诊概念在原始文本中的命中片段，用于审计",
            }
        )
    pd.DataFrame(dict_rows).to_csv(
        os.path.join(OUT_DIR, "data_dictionary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print("saved: model_performance_ranked.csv")
    print("saved: model_per_class_metrics.csv")
    print("saved: data_dictionary.csv")
    print()
    print(ranked[["model", "accuracy_mean", "macro_f1_mean", "macro_auc_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
