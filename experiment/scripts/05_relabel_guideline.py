# -*- coding: utf-8 -*-
"""Relabel the cleaned pool using 2024 guideline-based scoring rules."""

import collections
import os

import pandas as pd


OUT_DIR = os.path.join("experiment", "outputs")
FEATURE_PATH = os.path.join(OUT_DIR, "feature_matrix_raw.csv")


CLASSES = [
    "肝郁脾虚",
    "痰热互结",
    "肠道湿热",
    "脾胃不和",
    "肝胃郁热",
    "热盛伤津",
    "气阴两虚",
    "肝肾阴虚",
    "阴阳两虚",
]


RULES = {
    "肝郁脾虚": {
        "must": ["情志抑郁", "胸胁胀闷"],
        "pos": {
            "情志抑郁": 3.0,
            "胸胁胀闷": 3.0,
            "便溏": 2.0,
            "脘腹胀满": 1.5,
            "纳少纳差": 1.0,
            "舌淡": 1.0,
            "舌胖": 1.5,
            "苔白": 1.0,
            "苔腻": 0.5,
            "脉弦": 1.0,
            "脉缓": 1.0,
            "脉弦缓": 1.5,
        },
        "neg": {
            "大便干结": 1.0,
            "苔黄": 1.5,
            "苔黄腻": 1.5,
            "脉数": 1.0,
            "舌红": 0.5,
            "畏寒肢冷": 1.0,
            "形体肥胖": 0.5,
        },
    },
    "痰热互结": {
        "must": ["苔黄腻", "喜冷饮", "脉弦滑"],
        "pos": {
            "形体肥胖": 2.0,
            "脘腹胀满": 1.5,
            "口干": 1.0,
            "口渴": 1.0,
            "喜冷饮": 3.0,
            "心烦易怒": 1.0,
            "口苦": 1.0,
            "大便干结": 1.0,
            "小便色黄": 1.0,
            "舌红": 1.5,
            "舌胖": 1.0,
            "苔黄腻": 3.0,
            "苔黄": 1.0,
            "脉弦滑": 3.0,
            "脉滑": 1.5,
            "脉弦": 0.5,
        },
        "neg": {
            "便溏": 1.0,
            "畏寒肢冷": 1.5,
            "舌淡": 1.0,
            "苔白": 1.0,
            "脉缓": 0.5,
        },
    },
    "肠道湿热": {
        "must": ["大便粘腻", "口臭"],
        "pos": {
            "大便粘腻": 4.0,
            "口臭": 3.0,
            "脘腹胀满": 1.5,
            "小便色黄": 1.0,
            "形体肥胖": 1.0,
            "舌红": 1.0,
            "舌胖": 1.5,
            "苔黄腻": 2.0,
            "苔黄": 0.5,
            "脉滑数": 3.0,
            "脉滑": 1.0,
            "脉数": 0.5,
        },
        "neg": {
            "大便干结": 1.5,
            "畏寒肢冷": 1.5,
            "舌淡": 1.0,
            "苔白": 1.0,
            "脉缓": 0.5,
        },
    },
    "脾胃不和": {
        "must": ["脘腹胀满", "纳少纳差", "干呕呃逆", "水谷不消", "唇周痤疮"],
        "pos": {
            "脘腹胀满": 2.0,
            "纳少纳差": 2.0,
            "干呕呃逆": 2.0,
            "水谷不消": 2.5,
            "唇周痤疮": 2.5,
            "口干": 0.5,
            "神疲乏力": 1.0,
            "便溏": 1.5,
            "舌淡": 1.0,
            "舌胖": 1.0,
            "苔腻": 1.5,
            "舌暗瘀": 1.0,
            "脉弦滑": 2.0,
            "脉缓无力": 2.0,
            "脉虚": 0.5,
        },
        "neg": {
            "大便干结": 1.0,
            "苔黄腻": 1.0,
            "脉数": 0.5,
        },
    },
    "肝胃郁热": {
        "must": ["心烦易怒", "口苦", "面色红赤"],
        "pos": {
            "形体肥胖": 1.0,
            "脘腹胀满": 1.5,
            "胸胁胀闷": 1.5,
            "面色红赤": 2.5,
            "心烦易怒": 2.5,
            "口干": 1.0,
            "口苦": 2.0,
            "大便干结": 1.0,
            "小便色黄": 1.0,
            "舌红": 1.5,
            "苔黄": 1.5,
            "苔黄腻": 0.5,
            "脉弦数": 3.0,
            "脉弦": 1.0,
            "脉数": 1.0,
        },
        "neg": {
            "便溏": 1.5,
            "情志抑郁": 1.5,
            "舌淡": 1.5,
            "苔白": 1.0,
            "畏寒肢冷": 2.0,
        },
    },
    "热盛伤津": {
        "must": ["口渴", "多食易饥"],
        "pos": {
            "口渴": 2.0,
            "多食易饥": 2.5,
            "皮肤干燥": 2.5,
            "心烦易怒": 1.0,
            "大便干结": 1.5,
            "小便色黄": 1.0,
            "小便短少": 1.0,
            "舌红": 1.0,
            "舌红干": 3.0,
            "苔黄燥": 3.0,
            "苔黄": 1.0,
            "苔干": 1.5,
            "脉细数": 2.5,
            "脉细": 1.0,
            "脉数": 1.0,
        },
        "neg": {
            "便溏": 1.5,
            "畏寒肢冷": 2.0,
            "舌淡": 1.5,
            "苔白": 1.0,
            "苔腻": 0.5,
            "脉滑": 1.0,
        },
    },
    "气阴两虚": {
        "must": ["神疲乏力", "气短懒言"],
        "pos": {
            "神疲乏力": 3.0,
            "气短懒言": 3.0,
            "心悸": 1.0,
            "口干": 1.0,
            "口渴": 0.5,
            "五心烦热": 1.5,
            "小便短少": 1.5,
            "大便干结": 1.0,
            "舌瘦薄": 2.5,
            "苔少": 1.5,
            "苔干": 1.5,
            "脉虚数": 3.0,
            "脉虚": 1.5,
            "脉数": 0.5,
            "脉细": 0.5,
        },
        "neg": {
            "苔黄腻": 1.5,
            "苔腻": 1.0,
            "脉滑": 1.0,
            "畏寒肢冷": 1.5,
            "舌胖": 1.0,
        },
    },
    "肝肾阴虚": {
        "must": ["腰膝酸软", "视物模糊", "五心烦热", "小便浑浊", "多梦遗精"],
        "pos": {
            "小便频数": 1.0,
            "小便浑浊": 2.5,
            "腰膝酸软": 2.5,
            "眩晕耳鸣": 1.0,
            "多梦遗精": 2.0,
            "五心烦热": 2.0,
            "口干": 0.5,
            "皮肤干燥": 1.5,
            "视物模糊": 2.0,
            "皮肤瘙痒": 1.0,
            "舌红": 1.0,
            "苔少": 1.5,
            "舌红干": 1.0,
            "脉细数": 2.5,
            "脉细": 1.0,
            "脉数": 0.5,
        },
        "neg": {
            "畏寒肢冷": 2.0,
            "舌淡": 1.5,
            "苔白": 1.0,
            "苔腻": 1.0,
            "脉滑": 1.0,
        },
    },
    "阴阳两虚": {
        "must": ["畏寒肢冷", "下肢浮肿", "小便浑浊", "饮一溲一", "阳痿"],
        "pos": {
            "小便频数": 1.5,
            "小便浑浊": 2.0,
            "饮一溲一": 3.0,
            "五心烦热": 0.5,
            "口干": 0.5,
            "耳轮干枯": 2.5,
            "面色黧黑": 2.5,
            "腰膝酸软": 1.0,
            "神疲乏力": 1.0,
            "畏寒肢冷": 3.0,
            "下肢浮肿": 2.0,
            "阳痿": 2.5,
            "舌淡": 1.5,
            "苔白": 1.0,
            "苔干": 1.5,
            "脉沉细": 2.0,
            "脉沉": 1.0,
            "脉细": 0.5,
            "脉虚": 0.5,
        },
        "neg": {
            "苔黄腻": 1.5,
            "苔腻": 1.0,
            "脉数": 1.0,
            "舌红": 1.0,
            "脉滑": 1.0,
        },
    },
}


MIN_SCORE = 2.0


def score_row(row):
    scores = {}
    for cls, rule in RULES.items():
        if not any(row[concept] == 1 for concept in rule["must"]):
            continue
        score = sum(
            weight for concept, weight in rule["pos"].items() if row[concept] == 1
        )
        score -= sum(
            weight for concept, weight in rule["neg"].items() if row[concept] == 1
        )
        scores[cls] = score
    return scores


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(FEATURE_PATH, encoding="utf-8-sig")
    concept_cols = [
        col for col in df.columns if not col.endswith("_match") and col not in {
            "user_id",
            "source",
            "lcd_name",
            "syndrome_original",
        }
    ]

    records = []
    score_cols = {}
    for idx, row in df.iterrows():
        scores = score_row(row)
        for cls in CLASSES:
            score_cols.setdefault(f"score_{cls}", []).append(scores.get(cls, None))
        eligible = {cls: score for cls, score in scores.items() if score >= MIN_SCORE}
        if not eligible:
            predicted = "待复核"
            top_scores = []
        else:
            ranked = sorted(eligible.items(), key=lambda x: (-x[1], x[0]))
            predicted = ranked[0][0]
            top_scores = [(cls, round(score, 2)) for cls, score in ranked[:3]]
        rec = {
            "user_id": row["user_id"],
            "source": row["source"],
            "lcd_name": row["lcd_name"],
            "syndrome_original": row["syndrome_original"],
            "syndrome_guideline": predicted,
            "top_scores": "; ".join(f"{cls}={score}" for cls, score in top_scores),
            "n_eligible": len(eligible),
        }
        records.append(rec)

    mapping = pd.DataFrame(records)
    for cls in CLASSES:
        mapping[f"score_{cls}"] = score_cols[f"score_{cls}"]

    mapping_path = os.path.join(OUT_DIR, "label_mapping_guideline.csv")
    mapping.to_csv(mapping_path, index=False, encoding="utf-8-sig")
    print(f"saved: {mapping_path}")

    print("\n=== guideline label distribution ===")
    dist = mapping["syndrome_guideline"].value_counts().sort_index()
    for cls, count in dist.items():
        print(f"{count:5d}\t{cls}")
    total = len(mapping)
    print(f"total: {total}, 待复核: {int((mapping['syndrome_guideline'] == '待复核').sum())}")

    dist_df = dist.rename_axis("syndrome").reset_index(name="count")
    dist_df["percent"] = (dist_df["count"] / total * 100).round(2)
    dist_path = os.path.join(OUT_DIR, "class_distribution_guideline.csv")
    dist_df.to_csv(dist_path, index=False, encoding="utf-8-sig")
    print(f"saved: {dist_path}")

    print("\n=== cross-tab: original syndrome x guideline label (top rows) ===")
    cross = pd.crosstab(
        mapping["syndrome_original"],
        mapping["syndrome_guideline"],
    )
    cross = cross.loc[cross.sum(axis=1).sort_values(ascending=False).index]
    print(cross.head(20).to_string())

    print("\n=== 待复核 records by original syndrome ===")
    pending = mapping[mapping["syndrome_guideline"] == "待复核"]
    print(pending["syndrome_original"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
