# -*- coding: utf-8 -*-
"""Export the final k=60 EBM deployment feature catalog."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "outputs" / "revision" / "01_主模型_EBM"
SELECTED_PATH = MODEL_DIR / "selected_features_final.json"
SCHEMA_PATH = MODEL_DIR / "input_feature_schema.csv"
STABILITY_PATH = MODEL_DIR / "feature_selection_stability.csv"
OUTPUT_PATH = MODEL_DIR / "deployment_feature_catalog_60.csv"

CATEGORY_ORDER = {
    "症状/全身表现": 1,
    "舌象": 2,
    "苔象": 3,
    "脉象": 4,
}
EXPECTED_COUNTS = {
    "症状/全身表现": 34,
    "舌象": 6,
    "苔象": 7,
    "脉象": 13,
}

DESCRIPTIONS: Dict[str, str] = {
    "形体肥胖": "形体偏胖或肥胖，常作为痰湿、痰热体质的参考表现。",
    "口干": "自觉口中干燥，常提示津液不足或热邪伤津。",
    "口渴": "口渴、多饮或渴欲饮水，常提示津液耗伤或内有热象。",
    "多食易饥": "食欲亢进、容易饥饿，常见于胃热或中消表现。",
    "神疲乏力": "精神疲倦、乏力，常见于气虚或气阴不足。",
    "气短懒言": "气短、少气懒言或语声低弱，常见于气虚。",
    "心悸": "心中悸动或心慌不适，需结合气血阴阳及痰瘀等因素判断。",
    "脘腹胀满": "脘腹痞满、胀满或腹部胀大，常与中焦气滞、湿阻或食积相关。",
    "胸胁胀闷": "胸胁胀满、闷痛或胁部不适，常与肝气郁滞相关。",
    "心烦易怒": "心烦、烦躁或急躁易怒，常提示肝郁化火或内热扰心。",
    "口苦": "自觉口苦，常作为肝胆郁热或内热的参考表现。",
    "喜冷饮": "偏好冷饮或饮水量增多，常提示内热或津伤。",
    "纳少纳差": "食欲减退、进食减少或纳谷不香，常提示脾胃运化不足。",
    "便溏": "大便稀溏或不成形，常与脾虚、湿盛或脾肾不足相关。",
    "大便干结": "大便干燥、秘结或排便困难，常提示津伤、肠燥或热结。",
    "大便粘腻": "大便黏滞不爽或臭秽，常作为湿热、痰湿的参考表现。",
    "小便色黄": "小便颜色偏黄，常提示内热或湿热。",
    "小便频数": "排尿次数增多或夜尿频，需结合肾气、肾阳及下焦湿热判断。",
    "小便短少": "尿量减少或小便短少，常提示津液不足或水液代谢失常。",
    "腰膝酸软": "腰膝酸软、酸痛或无力，常作为肾虚的参考表现。",
    "眩晕耳鸣": "头晕、目眩或耳鸣，需结合肝肾阴虚、痰湿及肝阳等因素判断。",
    "视物模糊": "视物不清、昏花或视力下降，常与肝肾不足或目窍失养相关。",
    "五心烦热": "手足心热、心烦或潮热，常提示阴虚内热。",
    "畏寒肢冷": "畏寒、怕冷或四肢不温，常提示阳虚或寒象。",
    "肢体麻木": "肢体、手足麻木或刺痛，需结合气血不足与瘀阻判断。",
    "皮肤干燥": "皮肤干燥、粗糙或干瘪，常与阴血不足、津液亏虚相关。",
    "皮肤瘙痒": "皮肤瘙痒或身痒，需结合血虚生风、湿热等因素判断。",
    "下肢浮肿": "下肢或肢体浮肿，常与阳虚水泛、水湿内停相关。",
    "面色红赤": "面色偏红或红赤，常作为热象的参考表现。",
    "唇周痤疮": "口周、面部痤疮或粉刺，常与脾胃湿热、痰热等因素相关。",
    "干呕呃逆": "干呕、恶心、呃逆或嗳气，常提示胃气上逆。",
    "多梦遗精": "多梦、遗精或梦遗，需结合心肾不交、肾虚等因素判断。",
    "耳轮干枯": "耳轮干燥、干枯，常作为肾精不足、阴血亏虚的参考表现。",
    "阳痿": "阳痿、性功能或性欲减退，常作为肾阳不足的参考表现。",
    "舌红": "舌质偏红，常提示热象；需结合苔象和全身表现判断。",
    "舌淡": "舌质偏淡，常与气血不足、阳虚或寒象相关。",
    "舌暗瘀": "舌质暗、紫暗或见瘀斑瘀点，常作为血瘀的参考表现。",
    "舌胖": "舌体胖大或伴齿痕，常与脾虚、湿盛相关。",
    "舌红少苔": "舌红而少苔，常提示阴虚内热或津液不足。",
    "舌瘦薄": "舌体瘦薄，常与阴血不足或津液亏虚相关。",
    "苔黄腻": "舌苔黄而腻，常提示湿热或痰热。",
    "苔黄": "舌苔偏黄，常提示热象；需结合苔质润燥和厚薄判断。",
    "苔腻": "舌苔腻或厚腻，常提示湿浊、痰湿或食积。",
    "苔白": "舌苔偏白，可受寒湿影响；单独出现不具特异性，需结合舌质。",
    "苔薄": "舌苔偏薄，可见于病邪较轻或接近常态，需结合其他四诊信息。",
    "苔少": "少苔、无苔或剥苔，常提示阴津不足。",
    "苔干": "舌苔干燥少津，常提示津液不足或燥热伤津。",
    "脉弦": "脉象端直以长，常与气机郁滞、肝胆病变、疼痛或痰饮相关。",
    "脉滑": "脉来流利圆滑，常与痰湿、食积或实热相关。",
    "脉数": "脉率偏快，常提示热象。",
    "脉细": "脉体细小，常与气血不足或阴虚相关。",
    "脉沉": "轻取不应、重按始得，常提示病位在里。",
    "脉缓": "脉来和缓或偏慢，需结合正常脉象、湿象及脾虚判断。",
    "脉虚": "脉势无力，常提示正气不足。",
    "脉涩": "脉来艰涩不畅，常与血瘀或精血不足相关。",
    "脉弦滑": "脉弦而滑，常与肝郁气滞兼痰湿相关。",
    "脉弦数": "脉弦而数，常与肝郁化热或肝胆郁热相关。",
    "脉滑数": "脉滑而数，常与痰热或湿热相关。",
    "脉细数": "脉细而数，常与阴虚内热或气血不足兼热相关。",
    "脉沉细": "脉沉而细，常提示病位在里并见气血不足或里虚。",
}


def read_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def categorize(feature: str) -> str:
    if feature.startswith("舌"):
        return "舌象"
    if feature.startswith("苔"):
        return "苔象"
    if feature.startswith("脉"):
        return "脉象"
    return "症状/全身表现"


def main() -> None:
    selected = json.loads(SELECTED_PATH.read_text(encoding="utf-8"))
    features = list(selected["selected_features"])
    if selected.get("k") != 60 or len(features) != 60 or len(set(features)) != 60:
        raise RuntimeError("Final deployment feature list is not a unique 60-item set")

    schema = {row["feature"]: row for row in read_csv(SCHEMA_PATH)}
    stability = {row["feature"]: row for row in read_csv(STABILITY_PATH)}
    missing_schema = [feature for feature in features if feature not in schema]
    missing_stability = [feature for feature in features if feature not in stability]
    if missing_schema or missing_stability:
        raise RuntimeError(
            "Final features missing from supporting tables: "
            f"schema={missing_schema}, stability={missing_stability}"
        )
    not_selected = [
        feature
        for feature in features
        if schema[feature]["selected_in_final_model"].strip().lower() != "true"
    ]
    if not_selected:
        raise RuntimeError(f"Final features marked unselected in schema: {not_selected}")

    missing_descriptions = [feature for feature in features if feature not in DESCRIPTIONS]
    if missing_descriptions:
        raise RuntimeError(f"Missing TCM descriptions: {missing_descriptions}")

    model_order = {feature: index + 1 for index, feature in enumerate(features)}
    category_counts = Counter(categorize(feature) for feature in features)
    if dict(category_counts) != EXPECTED_COUNTS:
        raise RuntimeError(
            f"Unexpected category counts: {dict(category_counts)}; "
            f"expected {EXPECTED_COUNTS}"
        )

    display_order = Counter()
    rows = []
    for feature in sorted(
        features,
        key=lambda name: (
            CATEGORY_ORDER[categorize(name)],
            model_order[name],
        ),
    ):
        category = categorize(feature)
        display_order[category] += 1
        stat = stability[feature]
        rows.append(
            {
                "display_order": sum(
                    count
                    for name, count in display_order.items()
                    if CATEGORY_ORDER[name] < CATEGORY_ORDER[category]
                )
                + display_order[category],
                "category_order": CATEGORY_ORDER[category],
                "category": category,
                "category_display_order": display_order[category],
                "feature": feature,
                "display_label": feature,
                "control_type": "checkbox",
                "selection_mode": "multiple",
                "allowed_values": "0/1",
                "present_label": "有",
                "absent_label": "无",
                "unchecked_label": "未检查",
                "default_state": "未检查",
                "unchecked_policy": "block_prediction",
                "required_for_complete_input": "true",
                "model_value_present": "1",
                "model_value_absent": "0",
                "description": DESCRIPTIONS[feature],
                "selected_in_final_model": "true",
                "selected_runs": stat["selected_runs"],
                "selection_frequency_25runs": f"{float(stat['selection_frequency']):.8f}",
                "mean_rank": f"{float(stat['mean_rank']):.8f}",
                "best_rank": stat["best_rank"],
                "worst_rank": stat["worst_rank"],
                "model_order": model_order[feature],
            }
        )

    fieldnames = [
        "display_order",
        "category_order",
        "category",
        "category_display_order",
        "feature",
        "display_label",
        "control_type",
        "selection_mode",
        "allowed_values",
        "present_label",
        "absent_label",
        "unchecked_label",
        "default_state",
        "unchecked_policy",
        "required_for_complete_input",
        "model_value_present",
        "model_value_absent",
        "description",
        "selected_in_final_model",
        "selected_runs",
        "selection_frequency_25runs",
        "mean_rank",
        "best_rank",
        "worst_rank",
        "model_order",
    ]
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("DEPLOYMENT FEATURE CATALOG EXPORTED")
    print("output:", OUTPUT_PATH)
    print("rows:", len(rows))
    print("category counts:", dict(category_counts))
    print("selected in all 25 outer folds:", sum(
        int(row["selected_runs"]) == 25 for row in rows
    ))


if __name__ == "__main__":
    main()
