# -*- coding: utf-8 -*-
"""Extract TCM four-diagnosis concepts as binary features."""

import collections
import os
import re

import pandas as pd

from data_common import full_text, load_pool_2013


OUT_DIR = os.path.join("experiment", "outputs")


SYMPTOM_TERMS = {
    "形体肥胖": [
        "形体肥胖",
        "形体偏胖",
        "体型偏胖",
        "体型肥胖",
        "体胖",
        "肥胖",
        "形体壮实",
        "超重",
    ],
    "口干": ["口干", "咽干", "口燥", "咽燥", "口中干"],
    "口渴": ["口渴", "烦渴", "渴欲", "多饮", "喜饮", "渴饮"],
    "多食易饥": ["多食易饥", "消谷善饥", "易饥", "善饥", "食欲亢进", "食量大增"],
    "神疲乏力": [
        "神疲乏力",
        "倦怠乏力",
        "神疲",
        "乏力",
        "倦怠",
        "疲乏",
        "四肢无力",
        "全身无力",
        "精神不振",
    ],
    "气短懒言": ["气短懒言", "少气懒言", "气短", "懒言", "少气", "语声低微", "言语无力"],
    "心悸": ["心悸", "心慌", "心跳"],
    "脘腹胀满": [
        "脘腹痞满",
        "脘腹胀满",
        "心下痞满",
        "脘腹满闷",
        "胸脘痞满",
        "胸脘痞闷",
        "腹胀",
        "脘闷",
        "腹满",
        "痞满",
        "腹部胀大",
        "腹部膨隆",
    ],
    "胸胁胀闷": ["胸胁胀闷", "胸胁胀满", "胁肋胀满", "胁肋胀痛", "胁胀", "胁痛", "两胁胀"],
    "情志抑郁": [
        "情志抑郁",
        "善太息",
        "长太息",
        "时太息",
        "叹气",
        "叹息",
        "情绪低落",
        "抑郁",
        "焦虑",
        "闷闷不乐",
        "情志不舒",
    ],
    "心烦易怒": [
        "心烦易怒",
        "心烦",
        "易怒",
        "急躁易怒",
        "急躁",
        "烦躁",
        "焦躁",
        "爱发脾气",
        "脾气急",
    ],
    "口苦": ["口苦", "口中苦"],
    "口臭": ["口臭", "口中异味", "口中有异味"],
    "喜冷饮": ["喜冷饮", "喜饮冷", "欲冷饮", "冷饮", "喜凉饮", "饮水量多", "饮水量大"],
    "纳少纳差": [
        "纳少",
        "纳差",
        "纳呆",
        "食欲不振",
        "不思饮食",
        "食少",
        "进食量减少",
        "进食减少",
        "食量减少",
        "饮食欠佳",
        "纳谷欠佳",
        "食欲欠佳",
        "不想吃饭",
    ],
    "便溏": [
        "便溏",
        "溏便",
        "大便稀溏",
        "大便溏",
        "大便不成形",
        "腹泻",
        "泄泻",
        "便溏不爽",
        "大便稀",
        "大便偏稀",
    ],
    "大便干结": [
        "大便干结",
        "大便偏干",
        "大便干",
        "便干",
        "大便质干",
        "大便干燥",
        "便秘",
        "大便秘结",
        "大便数日一行",
        "大便2-3日一行",
    ],
    "大便粘腻": [
        "大便粘腻",
        "大便黏腻",
        "粘腻不爽",
        "大便粘滞",
        "黏滞不爽",
        "大便粘",
        "大便臭秽",
        "臭秽难闻",
    ],
    "小便色黄": ["小便色黄", "小便黄", "尿黄", "小便短黄", "尿色黄"],
    "小便频数": [
        "小便频数",
        "小便频",
        "尿频",
        "小便次数多",
        "夜尿频",
        "小便数",
        "夜尿增多",
        "夜尿多",
        "夜尿",
    ],
    "小便浑浊": ["浑浊如膏", "浑浊如脂", "混浊如膏", "尿如膏", "浑浊", "混浊", "如脂如膏"],
    "小便短少": ["小便短少", "小便量少", "尿少", "尿量少", "小便短"],
    "腰膝酸软": [
        "腰膝酸软",
        "腰酸",
        "腰膝酸痛",
        "膝软",
        "腰痛",
        "腰酸乏力",
        "腰酸腿软",
        "腰膝无力",
        "下肢酸软",
        "腰膝乏力",
    ],
    "眩晕耳鸣": ["眩晕", "头晕", "头昏", "耳鸣", "目眩", "头晕目眩", "视物旋转"],
    "视物模糊": [
        "视物模糊",
        "视物不清",
        "视物欠清",
        "视物昏花",
        "眼花",
        "视力下降",
        "目昏",
        "雀目",
    ],
    "五心烦热": [
        "五心烦热",
        "手足心热",
        "手心热",
        "脚心热",
        "低热",
        "午后低热",
        "潮热",
        "颧红",
        "午后颧红",
    ],
    "畏寒肢冷": [
        "畏寒肢冷",
        "畏寒",
        "怕冷",
        "恶寒",
        "肢冷",
        "四肢凉",
        "四肢不温",
        "四肢欠温",
        "手足不温",
        "手脚凉",
        "肢凉",
        "怕凉",
        "喜暖",
        "形寒",
    ],
    "肢体麻木": [
        "肢体麻木",
        "双下肢麻木",
        "四肢麻木",
        "手足麻木",
        "麻木刺痛",
        "刺痛",
        "肢体疼痛",
        "麻木",
    ],
    "皮肤干燥": ["皮肤干燥", "皮肤干瘪", "皮肤粗糙", "皮肤干"],
    "皮肤瘙痒": ["皮肤瘙痒", "瘙痒", "身痒", "皮肤痒"],
    "下肢浮肿": ["下肢浮肿", "双下肢浮肿", "下肢水肿", "水肿", "浮肿", "全身浮肿", "肢体浮肿"],
    "面色红赤": ["面色红赤", "面色红", "面红", "面赤"],
    "面色黧黑": ["面色黧黑", "黧黑", "面色晦暗"],
    "唇周痤疮": ["唇周痤疮", "口周痤疮", "面部痤疮", "痤疮", "粉刺"],
    "干呕呃逆": ["干呕", "呃逆", "嗳气", "恶心干呕", "呕恶", "食后恶心"],
    "水谷不消": ["水谷不消", "完谷不化", "食物不化", "不消化", "消化不良"],
    "多梦遗精": ["多梦遗精", "多梦", "遗精", "梦遗"],
    "耳轮干枯": ["耳轮干枯", "耳轮干燥", "耳干"],
    "阳痿": ["阳痿", "性功能减退", "性欲减退"],
    "饮一溲一": ["饮一溲一", "饮多尿多"],
}


TONGUE_TERMS = {
    "舌红": ["舌红", "舌质红", "舌暗红", "舌尖红", "舌边红"],
    "舌红干": ["舌红干", "舌质红干", "舌红而干"],
    "舌红少苔": ["舌红少苔", "舌质红少苔", "舌红苔少"],
    "舌淡": [
        "RE:舌淡(?!红)",
        "RE:舌质淡(?!红)",
        "舌淡胖",
        "舌质淡胖",
        "舌淡暗",
        "舌质淡暗",
        "RE:舌淡紫(?!红)",
    ],
    "舌胖": ["舌胖", "舌体胖", "舌体胖大", "舌胖大", "舌淡胖", "边有齿痕", "齿痕"],
    "舌瘦薄": ["舌瘦", "舌体瘦薄", "舌瘦小", "舌体瘦", "舌质瘦薄"],
    "舌暗瘀": [
        "舌暗",
        "舌质暗",
        "舌紫",
        "舌有瘀斑",
        "瘀斑",
        "瘀点",
        "舌下瘀络",
        "舌下青筋",
        "舌下络脉",
        "络瘀",
        "舌下静脉曲张",
        "唇舌紫暗",
        "舌质紫暗",
    ],
    "苔黄": ["苔黄", "苔黄腻", "黄苔", "黄腻", "黄燥", "苔黄燥"],
    "苔黄腻": ["苔黄腻", "黄腻"],
    "苔黄燥": ["苔黄燥", "黄燥"],
    "苔白": ["苔白", "苔薄白", "苔白腻", "白苔", "苔白而干"],
    "苔腻": ["苔腻", "苔黄腻", "苔白腻", "厚腻", "腻苔"],
    "苔少": ["少苔", "苔少", "无苔", "苔少而干", "苔薄少", "舌苔少", "花剥苔", "剥苔"],
    "苔干": ["苔干", "苔少而干", "苔白而干", "干燥少津", "苔燥", "黄燥", "少津"],
    "苔薄": ["苔薄白", "苔薄", "薄苔"],
}


PULSE_TERMS = {
    "脉弦": ["脉弦", "弦脉", "脉弦滑", "脉弦数", "脉弦缓", "弦滑", "脉弦细"],
    "脉滑": ["脉滑", "滑脉", "脉滑数", "脉弦滑", "滑数"],
    "脉数": ["脉数", "数脉", "脉弦数", "脉滑数", "脉细数", "脉虚数"],
    "脉细": ["脉细", "细脉", "脉细数", "脉弦细", "脉沉细", "脉细涩", "细数"],
    "脉沉": ["脉沉", "沉脉", "脉沉细", "脉沉弦", "沉细"],
    "脉缓": ["脉缓", "缓脉", "脉弦缓", "脉缓无力"],
    "脉虚": ["脉虚", "虚脉", "脉虚数", "脉细弱", "脉弱", "脉无力"],
    "脉涩": ["脉涩", "涩脉", "脉细涩", "脉弦涩"],
    "脉弦滑": ["脉弦滑", "弦滑"],
    "脉弦数": ["脉弦数"],
    "脉滑数": ["脉滑数", "滑数"],
    "脉细数": ["脉细数", "细数"],
    "脉虚数": ["脉虚数"],
    "脉沉细": ["脉沉细", "沉细"],
    "脉弦缓": ["脉弦缓"],
    "脉缓无力": ["脉缓无力"],
}


NEGATORS = ["无明显", "无诉", "否认", "未见", "无不", "无", "不", "未"]
NEGATOR_RE = re.compile(
    r"(无明显|无诉|否认|未见|无不|无|不|未)([^，。；、,.!?]{0,3})$"
)


def direct_negated(text, start):
    if start <= 0:
        return False
    context = text[max(0, start - 8):start]
    return bool(NEGATOR_RE.search(context))


def list_negated(text, start):
    if start <= 1 or text[start - 1] != "、":
        return False
    window = text[max(0, start - 20):start]
    boundary_pos = max(
        [window.rfind(ch) for ch in "。；，,;"] + [-1]
    )
    tail = window[boundary_pos + 1:]
    return "、" in tail and any(neg in tail for neg in NEGATORS)


def special_negated(text, start, term):
    if term == "肥胖":
        before = text[max(0, start - 12):start]
        if "无明显消瘦及" in before or "无明显体重增加" in before:
            return True
    return False


def detect(text, terms):
    occurrences = []
    for term in terms:
        if term.startswith("RE:"):
            for match in re.finditer(term[3:], text):
                occurrences.append((match.start(), match.end(), term, match.group(0)))
        else:
            pos = 0
            while True:
                idx = text.find(term, pos)
                if idx < 0:
                    break
                occurrences.append((idx, idx + len(term), term, term))
                pos = idx + len(term)

    flags = [
        direct_negated(text, start)
        or list_negated(text, start)
        or special_negated(text, start, term)
        for start, _, term, _ in occurrences
    ]

    for i, (start, end, term, _) in enumerate(occurrences):
        if flags[i]:
            continue
        for j, (start2, end2, _, _) in enumerate(occurrences):
            if flags[j] and start >= end2 and start - end2 <= 8:
                between = text[end2:start]
                if not any(boundary in between for boundary in "，。；、,;"):
                    flags[i] = True
                    break

    hits = [
        matched
        for (_, _, _, matched), flag in zip(occurrences, flags)
        if not flag
    ]
    return hits


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_pool_2013()
    print(f"pool rows: {len(rows)}")

    all_terms = {}
    all_terms.update(SYMPTOM_TERMS)
    all_terms.update(TONGUE_TERMS)
    all_terms.update(PULSE_TERMS)

    records = []
    prevalence = collections.Counter()
    for row in rows:
        text = full_text(row)
        rec = {
            "user_id": row["user_id"],
            "source": row["source"],
            "lcd_name": row.get("lcd_name", ""),
            "syndrome_original": row.get("syndrome", ""),
        }
        for concept, terms in all_terms.items():
            hits = detect(text, terms)
            rec[concept] = int(bool(hits))
            if hits:
                prevalence[concept] += 1
            rec[f"{concept}_match"] = "、".join(dict.fromkeys(hits))
        records.append(rec)

    df = pd.DataFrame(records)
    feature_cols = list(all_terms.keys())
    out_path = os.path.join(OUT_DIR, "feature_matrix_raw.csv")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"saved: {out_path}")

    print("\n=== concept prevalence (n=2013) ===")
    for concept, count in sorted(prevalence.items(), key=lambda x: -x[1]):
        print(f"{count:5d}\t{concept}")


if __name__ == "__main__":
    main()
