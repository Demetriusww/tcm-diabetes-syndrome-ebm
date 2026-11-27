# -*- coding: utf-8 -*-
"""Audit raw keyword coverage for the two rarest relabeled classes."""

import collections
import os

import pandas as pd

from data_common import full_text, load_pool_2013


OUT_DIR = os.path.join("experiment", "outputs")

EMOTION_TERMS = [
    "焦虑",
    "抑郁",
    "叹息",
    "叹气",
    "善太息",
    "长太息",
    "时太息",
    "太息",
    "情志抑郁",
    "情志不舒",
    "情绪低落",
    "闷闷不乐",
    "心烦",
    "烦躁",
    "易怒",
]

BOWEL_TERMS = [
    "大便粘",
    "大便黏",
    "粘腻",
    "黏腻",
    "粘滞",
    "黏滞",
    "不爽",
    "口臭",
    "口黏",
    "口粘",
    "有异味",
    "臭秽",
    "肛门灼热",
]


def negated(text, start):
    if start <= 0:
        return False
    context = text[max(0, start - 8):start]
    return any(neg in context for neg in ["无", "未", "不", "否认"])


def raw_hits(text, term):
    hits = []
    pos = 0
    while True:
        idx = text.find(term, pos)
        if idx < 0:
            break
        hits.append(idx)
        pos = idx + len(term)
    return hits


def contexts(text, term):
    out = []
    for idx in raw_hits(text, term):
        out.append(text[max(0, idx - 35):idx + 70].replace("\n", " "))
    return out


def main():
    rows = load_pool_2013()
    features = pd.read_csv(
        os.path.join(OUT_DIR, "feature_matrix_raw.csv"),
        encoding="utf-8-sig",
    )
    text_by_id = {str(row["user_id"]): full_text(row) for row in rows}

    print("=" * 70)
    print("情志相关词原始命中（n=2013）")
    print("=" * 70)
    for term in EMOTION_TERMS:
        raw = sum(1 for text in text_by_id.values() if term in text)
        unneg = 0
        sample_rows = []
        for uid, text in text_by_id.items():
            if term not in text:
                continue
            any_unneg = False
            for idx in raw_hits(text, term):
                if not negated(text, idx):
                    any_unneg = True
                    break
            if any_unneg:
                unneg += 1
                if len(sample_rows) < 3:
                    sample_rows.append((uid, contexts(text, term)[:2]))
        print(f"\n{term}: 原文命中 {raw}，初步判断未否定 {unneg}")
        for uid, ctxs in sample_rows:
            print(f"  {uid}: {ctxs}")

    emotion_col = features[features["情志抑郁"] == 1]
    print("\n当前 情志抑郁 特征命中:", len(emotion_col))

    print("\n" + "=" * 70)
    print("肠道湿热相关词原始命中（n=2013）")
    print("=" * 70)
    for term in BOWEL_TERMS:
        raw = sum(1 for text in text_by_id.values() if term in text)
        unneg = 0
        sample_rows = []
        for uid, text in text_by_id.items():
            if term not in text:
                continue
            any_unneg = False
            for idx in raw_hits(text, term):
                if not negated(text, idx):
                    any_unneg = True
                    break
            if any_unneg:
                unneg += 1
                if len(sample_rows) < 3:
                    sample_rows.append((uid, contexts(text, term)[:2]))
        print(f"\n{term}: 原文命中 {raw}，初步判断未否定 {unneg}")
        for uid, ctxs in sample_rows:
            print(f"  {uid}: {ctxs}")

    print("\n" + "=" * 70)
    print("组合潜力")
    print("=" * 70)
    bowel_set = {
        str(row["user_id"])
        for row in rows
        if any(term in full_text(row) for term in ["大便粘", "大便黏", "粘腻", "黏腻", "粘滞", "黏滞", "口臭", "口黏", "口粘"])
    }
    emotion_set = {
        str(row["user_id"])
        for row in rows
        if any(
            term in full_text(row)
            for term in ["焦虑", "抑郁", "叹息", "叹气", "太息", "情志抑郁", "情志不舒", "情绪低落", "闷闷不乐"]
        )
    }
    print("肠道湿热要素候选(未做否定过滤):", len(bowel_set))
    print("肝郁要素候选(未做否定过滤):", len(emotion_set))

    assigned = pd.read_csv(
        os.path.join(OUT_DIR, "label_mapping_guideline.csv"),
        encoding="utf-8-sig",
    )
    assigned["user_id"] = assigned["user_id"].astype(str)
    print("其中已判 肠道湿热:", int(assigned[(assigned["user_id"].isin(bowel_set)) & (assigned["syndrome_guideline"] == "肠道湿热")].shape[0]))
    print("其中已判 肝郁脾虚:", int(assigned[(assigned["user_id"].isin(emotion_set)) & (assigned["syndrome_guideline"] == "肝郁脾虚")].shape[0]))

    # Potential combination counts without negation filtering (upper bound).
    def has_any(uid, terms):
        text = text_by_id[uid]
        return any(term in text for term in terms)

    gan_yu_pairs = {
        "情志要素 + 便溏": ["便溏", "腹泻", "大便稀", "泄泻"],
        "情志要素 + 脘腹胀满/纳差": ["脘腹", "痞满", "腹胀", "纳差", "纳少", "纳呆", "食欲不振", "不思饮食"],
        "情志要素 + 舌淡/苔白": ["舌淡", "苔白"],
        "情志要素 + 脉弦": ["脉弦"],
    }
    print("\n肝郁脾虚组合上限（未做否定过滤，可能有重复）：")
    for label, terms in gan_yu_pairs.items():
        count = sum(1 for uid in emotion_set if has_any(uid, terms))
        print(f"  {label}: {count}")

    chang_dao_pairs = {
        "肠道要素 + 苔黄腻": ["苔黄腻", "黄腻"],
        "肠道要素 + 舌胖/齿痕": ["舌胖", "舌体胖", "齿痕"],
        "肠道要素 + 脉滑": ["脉滑", "滑数"],
        "肠道要素 + 形体肥胖": ["肥胖", "体胖", "形体偏胖"],
        "肠道要素 + 小便色黄": ["小便黄", "尿黄", "色黄"],
    }
    print("\n肠道湿热组合上限（未做否定过滤，可能有重复）：")
    for label, terms in chang_dao_pairs.items():
        count = sum(1 for uid in bowel_set if has_any(uid, terms))
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
