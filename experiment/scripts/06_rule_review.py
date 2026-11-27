# -*- coding: utf-8 -*-
"""Review low-support classes and ambiguous assignments."""

import collections
import os

import pandas as pd

from data_common import full_text, load_pool_2013


OUT_DIR = os.path.join("experiment", "outputs")


def text_snippet(row, width=220):
    text = full_text(row).replace("\n", " ").replace("  ", " ")
    return text[:width]


def main():
    rows = load_pool_2013()
    mapping = pd.read_csv(
        os.path.join(OUT_DIR, "label_mapping_guideline.csv"),
        encoding="utf-8-sig",
    )
    features = pd.read_csv(
        os.path.join(OUT_DIR, "feature_matrix_raw.csv"),
        encoding="utf-8-sig",
    )
    concept_cols = [
        col for col in features.columns
        if not col.endswith("_match")
        and col not in {
            "user_id",
            "source",
            "lcd_name",
            "syndrome_original",
        }
    ]
    mapping = mapping.merge(
        features,
        on="user_id",
        how="left",
    )
    row_by_id = {str(row["user_id"]): row for row in rows}
    mapping["text"] = mapping["user_id"].map(
        lambda uid: text_snippet(row_by_id[str(uid)])
    )

    print("=== 肠道湿热相关词汇检索 ===")
    terms = [
        "大便粘",
        "大便黏",
        "粘腻",
        "黏腻",
        "粘滞",
        "黏滞",
        "不爽",
        "臭秽",
        "口臭",
        "口黏",
        "口粘",
        "肛门灼热",
        "湿热",
        "大便不畅",
        "排便不爽",
        "大便不净",
        "黏",
        "粘",
    ]
    for term in terms:
        count = sum(1 for row in rows if term in full_text(row))
        print(f"{count:5d}\t{term}")

    print("\n=== 肝郁脾虚潜在但被判为他型 ===")
    pot = mapping[
        (mapping["情志抑郁"] == 1) | (mapping["胸胁胀闷"] == 1)
    ]
    pot_other = pot[pot["syndrome_guideline"] != "肝郁脾虚"]
    print("潜在记录数:", len(pot), "被判他型:", len(pot_other))
    print(pot_other["syndrome_guideline"].value_counts().head(10).to_string())
    print("\n样例（top scores + 文本）:")
    for _, r in pot_other.head(8).iterrows():
        print("\n-", r["user_id"], "->", r["syndrome_guideline"], "|", r["top_scores"])
        print(
            "   情志抑郁命中:",
            r.get("情志抑郁_match", ""),
            "| 胸胁胀闷命中:",
            r.get("胸胁胀闷_match", ""),
        )
        print("  ", r["text"])

    print("\n=== 被判为肝郁脾虚的样例 ===")
    for _, r in mapping[mapping["syndrome_guideline"] == "肝郁脾虚"].head(8).iterrows():
        print("\n-", r["user_id"], "|", r["top_scores"])
        print(
            "   情志抑郁命中:",
            r.get("情志抑郁_match", ""),
            "| 胸胁胀闷命中:",
            r.get("胸胁胀闷_match", ""),
        )
        print("  ", r["text"])

    print("\n=== 被判为肠道湿热的全部记录 ===")
    for _, r in mapping[mapping["syndrome_guideline"] == "肠道湿热"].iterrows():
        print("\n-", r["user_id"], "|", r["top_scores"])
        print("  ", r["text"])


if __name__ == "__main__":
    main()
