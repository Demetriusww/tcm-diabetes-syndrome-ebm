# -*- coding: utf-8 -*-
"""Audit low-support classes, pending records, and evidence for relabeling."""

import collections
import os
import re
import sys

import pandas as pd

from data_common import full_text, load_pool_2013


OUT_DIR = os.path.join("experiment", "outputs")
GUIDELINE_PATH = os.path.join("experiment", "notes", "guideline_extract.txt")

LOW_SUPPORT_CLASSES = ["肝郁脾虚", "肠道湿热", "脾胃不和"]


def load_all():
    rows = load_pool_2013()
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
    concept_cols = [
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
    ]
    mapping = mapping.merge(features, on="user_id", how="left")
    row_by_id = {str(row["user_id"]): row for row in rows}
    mapping["text"] = mapping["user_id"].map(lambda uid: full_text(row_by_id[str(uid)]))
    return rows, mapping, concept_cols, row_by_id


def print_guideline_sections():
    print("=" * 70)
    print("2024 指南中低支持证型相关辨证要点")
    print("=" * 70)
    text = open(GUIDELINE_PATH, encoding="utf-8").read()
    for name in LOW_SUPPORT_CLASSES:
        positions = [m.start() for m in re.finditer(name, text)]
        print(f"\n### {name}（出现 {len(positions)} 处）")
        seen = set()
        for pos in positions:
            start = max(0, pos - 180)
            end = min(len(text), pos + 420)
            snippet = text[start:end].replace("\n", " ")
            key = snippet[:40]
            if key in seen:
                continue
            seen.add(key)
            print("---")
            print(snippet)


def evidence_text(row, concept_cols):
    parts = []
    for col in concept_cols:
        if row.get(col) == 1:
            match = row.get(f"{col}_match", "")
            parts.append(f"{col}" + (f"[{match}]" if match else ""))
    return "、".join(parts)


def context_snippet(text, keywords, before=40, after=120):
    snippets = []
    for kw in keywords:
        pos = 0
        while True:
            idx = text.find(kw, pos)
            if idx < 0:
                break
            start = max(0, idx - before)
            end = min(len(text), idx + after)
            snippets.append(text[start:end].replace("\n", " "))
            pos = idx + len(kw)
    return snippets[:6]


def main():
    log_path = os.environ.get("REVIEW_LOG")
    if log_path:
        sys.stdout = open(log_path, "w", encoding="utf-8")
    rows, mapping, concept_cols, row_by_id = load_all()
    print_guideline_sections()

    pending = mapping[mapping["syndrome_guideline"] == "待复核"]
    print("\n" + "=" * 70)
    print(f"待复核记录：{len(pending)} 条，按原证型分布")
    print("=" * 70)
    print(pending["syndrome_original"].value_counts().head(15).to_string())
    bad_pending = pending[pending["top_scores"].notna()]
    print(f"\n诊断：待复核但 top_scores 非空 {len(bad_pending)} 条")
    if len(bad_pending):
        print(bad_pending.head(5).to_string(index=False))
    pending_out = pending[
        ["user_id", "source", "lcd_name", "syndrome_original", "syndrome_guideline", "top_scores"]
    ].copy()
    pending_out["evidence"] = pending.apply(lambda r: evidence_text(r, concept_cols), axis=1)
    pending_out["text"] = pending.apply(lambda r: r["text"].replace("\n", " ")[:300], axis=1)
    pending_path = os.path.join(OUT_DIR, "review_pending_cases.csv")
    pending_out.to_csv(pending_path, index=False, encoding="utf-8-sig")
    print(f"已导出: {pending_path}")
    print("\n前 12 条样例：")
    for _, r in pending_out.head(12).iterrows():
        print("\n-", r["user_id"], "|", r["syndrome_original"], "|", r["top_scores"])
        print("  证据:", r["evidence"])
        print("  文本:", r["text"])

    keyword_filters = {
        "肝郁脾虚": {
            "情志相关": ["焦虑", "抑郁", "叹息", "叹气", "情志", "情绪低落", "心烦"],
            "脘腹胀满/纳差": ["脘腹", "痞满", "纳差", "纳少", "纳呆", "食欲"],
            "便溏": ["便溏", "腹泻", "大便稀", "泄泻"],
            "肝气郁结": ["胸胁", "胁胀", "善太息"],
        },
        "肠道湿热": {
            "大便粘滞": ["大便粘", "大便黏", "粘腻", "黏腻", "粘滞", "黏滞", "排便不爽", "不爽"],
            "口臭口黏": ["口臭", "口黏", "口粘", "口中异味", "有异味"],
            "苔黄腻": ["苔黄腻", "黄腻"],
        },
        "脾胃不和": {
            "脘腹痞满": ["脘腹", "痞满", "腹胀", "胃脘"],
            "纳差": ["纳差", "纳少", "纳呆", "食欲", "进食"],
            "呕恶嗳气": ["恶心", "干呕", "嗳气", "呃逆", "泛酸", "呕吐"],
        },
    }

    for cls in LOW_SUPPORT_CLASSES:
        assigned = mapping[mapping["syndrome_guideline"] == cls]
        print("\n" + "=" * 70)
        print(f"{cls}：已重标 {len(assigned)} 条；潜在候选关键词检索")
        print("=" * 70)
        for group, terms in keyword_filters[cls].items():
            hit_ids = set()
            for row in rows:
                text = full_text(row)
                if any(term in text for term in terms):
                    hit_ids.add(str(row["user_id"]))
            n_in_assigned = len(hit_ids & set(assigned["user_id"].astype(str)))
            print(f"{group}: 全文命中 {len(hit_ids)} 条，其中已判 {cls} {n_in_assigned} 条")

        print(f"\n已判 {cls} 的全部记录（{len(assigned)} 条）：")
        for _, r in assigned.iterrows():
            print("\n-", r["user_id"], "|", r["syndrome_original"], "|", r["top_scores"])
            print("  证据:", evidence_text(r, concept_cols))
            print("  文本:", r["text"].replace("\n", " ")[:300])

    print("\n" + "=" * 70)
    print("情志抑郁=1 的全部记录（检查是否为真阳性）")
    print("=" * 70)
    for _, r in mapping[mapping["情志抑郁"] == 1].iterrows():
        print("\n-", r["user_id"], "|", r["syndrome_original"], "| 判为:", r["syndrome_guideline"])
        print("  证据:", evidence_text(r, concept_cols))
        for snip in context_snippet(r["text"], ["焦虑", "抑郁", "叹息", "叹气", "情志"]):
            print("  上下文:", snip)

    low_out = mapping[
        mapping["syndrome_guideline"].isin(LOW_SUPPORT_CLASSES)
    ][
        [
            "user_id",
            "source",
            "lcd_name",
            "syndrome_original",
            "syndrome_guideline",
            "top_scores",
            "text",
        ]
    ].copy()
    low_out["evidence"] = low_out.apply(lambda r: evidence_text(r, concept_cols), axis=1)
    low_out["text"] = low_out.apply(lambda r: r["text"].replace("\n", " ")[:300], axis=1)
    low_path = os.path.join(OUT_DIR, "review_low_support_cases.csv")
    low_out.to_csv(low_path, index=False, encoding="utf-8-sig")
    print(f"\n已导出: {low_path}")

    if log_path:
        sys.stdout.close()


if __name__ == "__main__":
    main()
