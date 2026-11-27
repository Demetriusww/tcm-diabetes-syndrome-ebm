# -*- coding: utf-8 -*-
"""Quantify how many records each class can reach under different score cutoffs."""

import importlib.util
import os

import pandas as pd


OUT_DIR = os.path.join("experiment", "outputs")
SCRIPT_DIR = os.path.join("experiment", "scripts")


def load_relabel_module():
    path = os.path.join(SCRIPT_DIR, "05_relabel_guideline.py")
    spec = importlib.util.spec_from_file_location("relabel_guideline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    mod = load_relabel_module()
    df = pd.read_csv(
        os.path.join(OUT_DIR, "feature_matrix_raw.csv"),
        encoding="utf-8-sig",
    )
    scores = []
    for _, row in df.iterrows():
        scores.append(mod.score_row(row))

    thresholds = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    print("=== 不同分数阈值下可入类条数（仅看该证型分数） ===")
    header = "证型\t" + "\t".join(str(t) for t in thresholds)
    print(header)
    summary = []
    for cls in mod.CLASSES:
        values = [row.get(cls, 0) for row in scores]
        counts = [sum(1 for v in values if v >= t) for t in thresholds]
        summary.append((cls, counts))
        print(cls + "\t" + "\t".join(str(c) for c in counts))

    print("\n=== 脾胃不和：当前被判为他型但脾胃不和分数 >=1.5 的记录 ===")
    mapping = pd.read_csv(
        os.path.join(OUT_DIR, "label_mapping_guideline.csv"),
        encoding="utf-8-sig",
    )
    features = pd.read_csv(
        os.path.join(OUT_DIR, "feature_matrix_raw.csv"),
        encoding="utf-8-sig",
    )
    features = features.drop(
        columns=["source", "lcd_name", "syndrome_original"],
        errors="ignore",
    )
    merged = mapping.merge(features, on="user_id", how="left")
    merged["score"] = [row.get("脾胃不和", 0) for row in scores]
    cand = merged[
        (merged["syndrome_guideline"] != "脾胃不和")
        & (merged["score"] >= 1.5)
    ].sort_values("score", ascending=False)
    print("候选数:", len(cand))
    for _, r in cand.head(12).iterrows():
        evidence = [
            col
            for col in features.columns
            if not col.endswith("_match")
            and col
            not in {
                "user_id",
                "source",
                "lcd_name",
                "syndrome_original",
            }
            and r.get(col) == 1
        ]
        print("\n-", r["user_id"], "| 现判:", r["syndrome_guideline"], "| 脾胃不和分:", r["score"])
        print("  证据:", "、".join(evidence))

    print("\n=== 脾胃不和核心组合（以指南辨证要点为准） ===")
    core = {
        "脘腹胀满": "脘腹胀满",
        "干呕呃逆": "干呕呃逆",
        "便溏": "便溏",
        "纳少纳差": "纳少纳差",
        "舌下络瘀": "舌暗瘀",
    }
    combo_defs = {
        "脘腹胀满 且 干呕呃逆/便溏/纳差 任一": ["脘腹胀满", "干呕呃逆", "便溏", "纳少纳差"],
        "脘腹胀满 + 干呕呃逆": ["脘腹胀满", "干呕呃逆"],
        "脘腹胀满 + 便溏": ["脘腹胀满", "便溏"],
        "脘腹胀满 + 纳少纳差": ["脘腹胀满", "纳少纳差"],
        "干呕呃逆 + 便溏": ["干呕呃逆", "便溏"],
        "干呕呃逆 + 纳少纳差": ["干呕呃逆", "纳少纳差"],
        "便溏 + 纳少纳差": ["便溏", "纳少纳差"],
    }
    for label, cols in combo_defs.items():
        if label.startswith("脘腹胀满 且"):
            mask = (merged["脘腹胀满"] == 1) & (
                merged[["干呕呃逆", "便溏", "纳少纳差"]].eq(1).any(axis=1)
            )
        else:
            mask = merged[cols].eq(1).all(axis=1)
        already = mask & (merged["syndrome_guideline"] == "脾胃不和")
        print(f"{label}: 满足 {mask.sum()}，其中已判脾胃不和 {already.sum()}")

    core_cols = ["脘腹胀满", "干呕呃逆", "便溏", "纳少纳差"]
    for n in [2, 3]:
        mask = merged[core_cols].sum(axis=1) >= n
        already = mask & (merged["syndrome_guideline"] == "脾胃不和")
        print(f"核心四项至少 {n} 项: 满足 {mask.sum()}，其中已判脾胃不和 {already.sum()}")

    print("\n=== 待复核：若把阈值降到 1.5 可入各类的数量 ===")
    pending_idx = merged[merged["syndrome_guideline"] == "待复核"].index
    for cls in mod.CLASSES:
        vals = [scores[i].get(cls, 0) for i in pending_idx]
        print(f"{cls}: {sum(1 for v in vals if v >= 1.5)}")

    # Export feasibility summary for the paper team.
    rows_out = []
    for cls, counts in summary:
        rec = {"syndrome": cls}
        for t, c in zip(thresholds, counts):
            rec[f"n_score_ge_{t}"] = c
        rows_out.append(rec)
    pd.DataFrame(rows_out).to_csv(
        os.path.join(OUT_DIR, "class_feasibility_scores.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print("\n已导出: class_feasibility_scores.csv")


if __name__ == "__main__":
    main()
