# -*- coding: utf-8 -*-
"""Cross-check relabeled class counts against raw feature columns.

Confirms the merge is lossless and explains why low-support classes stay low:
how many labeled records actually carry each core concept.
"""

import os

import pandas as pd


OUT_DIR = os.path.join("experiment", "outputs")

CORE_MUST = {
    "肝郁脾虚": ["情志抑郁", "胸胁胀闷", "便溏", "脘腹胀满", "纳少纳差", "舌淡", "舌胖", "苔白", "苔腻", "脉弦", "脉缓", "脉弦缓"],
    "肠道湿热": ["大便粘腻", "口臭", "脘腹胀满", "小便色黄", "形体肥胖", "舌红", "舌胖", "苔黄腻", "苔黄", "脉滑数", "脉滑", "脉数"],
    "脾胃不和": ["脘腹胀满", "干呕呃逆", "便溏", "纳少纳差", "水谷不消", "唇周痤疮", "口干", "神疲乏力", "舌淡", "舌胖", "苔腻", "舌暗瘀", "脉弦滑", "脉缓无力", "脉虚"],
}

CORE_FOUR = ["脘腹胀满", "干呕呃逆", "便溏", "纳少纳差"]


def main():
    mapping = pd.read_csv(
        os.path.join(OUT_DIR, "label_mapping_guideline.csv"),
        encoding="utf-8-sig",
    )
    features = pd.read_csv(
        os.path.join(OUT_DIR, "feature_matrix_raw.csv"),
        encoding="utf-8-sig",
    )
    mapping["user_id"] = mapping["user_id"].astype(str)
    features["user_id"] = features["user_id"].astype(str)
    merged = mapping.merge(features, on="user_id", how="left")

    print("mapping rows:", len(mapping))
    print("feature rows:", len(features))
    print("merged rows:", len(merged))
    print("null label after merge:", int(merged["syndrome_guideline"].isna().sum()))
    print()
    print("=== current guideline distribution ===")
    print(merged["syndrome_guideline"].value_counts().sort_index().to_string())
    print()

    for cls, cols in CORE_MUST.items():
        sub = merged[merged["syndrome_guideline"] == cls]
        present = [c for c in cols if c in sub.columns]
        print(f"=== {cls}: {len(sub)} records ===")
        print("concept  hit_count_in_class")
        for c in present:
            print(f"{c}  {int(sub[c].sum())}")
        if cls == "脾胃不和":
            core_sum = sub[CORE_FOUR].sum(axis=1)
            print("core-four count distribution:", core_sum.value_counts().sort_index().to_dict())
            weak = sub[core_sum < 2]
            print("labeled but core-four < 2:", len(weak))
            show = ["user_id", "syndrome_original", "top_scores"] + CORE_FOUR
            show = [c for c in show if c in sub.columns]
            show += [c for c in ["水谷不消", "唇周痤疮", "干呕呃逆", "苔腻", "舌暗瘀"] if c in sub.columns]
            print(weak[show].head(30).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
