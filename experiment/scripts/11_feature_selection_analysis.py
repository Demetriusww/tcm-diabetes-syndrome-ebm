# -*- coding: utf-8 -*-
"""Feature prevalence and discrimination analysis for the 6-class modeling set."""

import os

import pandas as pd
from scipy.stats import chi2_contingency


OUT_DIR = os.path.join("experiment", "outputs")
MODEL_CLASSES = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]


def concept_columns(df):
    return [
        c
        for c in df.columns
        if not c.endswith("_match")
        and c
        not in {
            "user_id",
            "source",
            "lcd_name",
            "syndrome_original",
            "syndrome_guideline",
        }
    ]


def main():
    features = pd.read_csv(
        os.path.join(OUT_DIR, "feature_matrix_raw.csv"),
        encoding="utf-8-sig",
    )
    mapping = pd.read_csv(
        os.path.join(OUT_DIR, "label_mapping_guideline.csv"),
        encoding="utf-8-sig",
        usecols=["user_id", "syndrome_guideline"],
    )
    features["user_id"] = features["user_id"].astype(str)
    mapping["user_id"] = mapping["user_id"].astype(str)

    df = mapping.merge(features, on="user_id", how="left")
    df = df[df["syndrome_guideline"].isin(MODEL_CLASSES)].copy()
    print("6-class rows:", len(df))
    print(df["syndrome_guideline"].value_counts().sort_index().to_string())

    cols = concept_columns(df)
    rows = []
    for col in cols:
        series = df[col]
        n_pos = int(series.sum())
        prevalence = n_pos / len(df)
        if n_pos == 0:
            rows.append(
                {
                    "feature": col,
                    "n_pos": 0,
                    "prevalence": 0.0,
                    "chi2": None,
                    "p_value": None,
                }
            )
            continue
        crosstab = pd.crosstab(df[col], df["syndrome_guideline"])
        chi2, p, _, _ = chi2_contingency(crosstab)
        rows.append(
            {
                "feature": col,
                "n_pos": n_pos,
                "prevalence": round(prevalence, 4),
                "chi2": round(float(chi2), 2),
                "p_value": float(p),
            }
        )

    out = pd.DataFrame(rows).sort_values("chi2", ascending=False)
    out_path = os.path.join(OUT_DIR, "feature_discrimination_scores.csv")
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("\nsaved:", out_path)
    print("\n=== top 30 by chi2 ===")
    print(out.head(30).to_string(index=False))

    print("\n=== per-class prevalence for all concepts ===")
    class_prev = (
        df.groupby("syndrome_guideline")[cols]
        .mean()
        .round(3)
        .T
    )
    class_prev.to_csv(
        os.path.join(OUT_DIR, "feature_prevalence_by_class.csv"),
        encoding="utf-8-sig",
    )
    print(class_prev.head(40).to_string())


if __name__ == "__main__":
    main()
