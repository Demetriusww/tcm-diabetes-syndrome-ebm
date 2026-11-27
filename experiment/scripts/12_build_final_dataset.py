# -*- coding: utf-8 -*-
"""Build the final 6-class modeling dataset with 15 core TCM features.

The feature set combines the 2024 guideline syndrome essentials with the
observed discriminative power in the cleaned TCM-SD pool.
"""

import os

import pandas as pd


OUT_DIR = os.path.join("experiment", "outputs")

MODEL_CLASSES = [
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

FEATURE_RATIONALE = {
    "口渴": "消渴核心主症，贯穿六类证型",
    "多食易饥": "热盛伤津、肝胃郁热的中消主症",
    "神疲乏力": "气阴两虚的核心气虚表现",
    "心烦易怒": "肝胃郁热主症",
    "口苦": "肝胃郁热主症",
    "小便色黄": "肝胃郁热及湿热内蕴的鉴别要点",
    "大便干结": "热盛伤津、肝胃郁热的津伤/热结表现",
    "形体肥胖": "痰热互结的体质特征",
    "腰膝酸软": "肝肾阴虚、阴阳两虚的肾虚表现",
    "视物模糊": "肝肾阴虚主症",
    "畏寒肢冷": "阴阳两虚阳虚表现",
    "下肢浮肿": "阴阳两虚水湿泛溢表现",
    "苔黄腻": "痰热互结、肝胃郁热的舌象",
    "舌红": "热盛伤津、痰热互结、肝胃郁热的热象",
    "脉细": "气阴两虚、肝肾阴虚、阴阳两虚的脉象",
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    features = pd.read_csv(
        os.path.join(OUT_DIR, "feature_matrix_raw.csv"),
        encoding="utf-8-sig",
    )
    mapping = pd.read_csv(
        os.path.join(OUT_DIR, "label_mapping_guideline.csv"),
        encoding="utf-8-sig",
        usecols=[
            "user_id",
            "source",
            "syndrome_guideline",
            "top_scores",
            "n_eligible",
        ],
    )

    features["user_id"] = features["user_id"].astype(str)
    mapping["user_id"] = mapping["user_id"].astype(str)
    mapping = mapping.rename(columns={"source": "source_raw"})

    df = mapping.merge(features, on="user_id", how="left")
    df = df[df["syndrome_guideline"].isin(MODEL_CLASSES)].copy()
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

    final = df[keep_cols]
    final_path = os.path.join(OUT_DIR, "dataset_final_6class.csv")
    final.to_csv(final_path, index=False, encoding="utf-8-sig")
    print("saved:", final_path)
    print("rows:", len(final), "features:", len(CORE_FEATURES))
    print()
    print("=== class distribution ===")
    dist = final["syndrome_guideline"].value_counts().sort_index()
    for cls, count in dist.items():
        print(f"{count:5d}\t{cls}")

    dist_df = dist.rename_axis("syndrome").reset_index(name="count")
    dist_df["percent"] = (dist_df["count"] / dist_df["count"].sum() * 100).round(2)
    dist_df.to_csv(
        os.path.join(OUT_DIR, "class_distribution_final.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    discrimination = pd.read_csv(
        os.path.join(OUT_DIR, "feature_discrimination_scores.csv"),
        encoding="utf-8-sig",
    )
    spec_rows = []
    for feature in CORE_FEATURES:
        score = discrimination[discrimination["feature"] == feature]
        row = {
            "feature": feature,
            "feature_type": (
                "舌象"
                if feature.startswith(("舌", "苔"))
                else "脉象"
                if feature.startswith("脉")
                else "症状"
            ),
            "rationale": FEATURE_RATIONALE[feature],
            "n_pos": int(final[feature].sum()),
            "prevalence": round(float(final[feature].mean()), 4),
            "chi2": (
                float(score["chi2"].iloc[0])
                if not score.empty and pd.notna(score["chi2"].iloc[0])
                else None
            ),
            "p_value": (
                float(score["p_value"].iloc[0])
                if not score.empty and pd.notna(score["p_value"].iloc[0])
                else None
            ),
        }
        spec_rows.append(row)
    spec = pd.DataFrame(spec_rows)
    spec_path = os.path.join(OUT_DIR, "feature_selection_core.csv")
    spec.to_csv(spec_path, index=False, encoding="utf-8-sig")
    print()
    print("saved:", spec_path)
    print(spec.to_string(index=False))


if __name__ == "__main__":
    main()
