# -*- coding: utf-8 -*-
"""Prepare reproducible, label-blind annotation data for manual validation.

The annotation workbooks intentionally exclude program labels, original labels,
sampling strata and guideline scores. Those fields are retained only in the
internal audit manifest, outside the folders sent to annotators.
"""

import hashlib
import argparse
import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = ROOT / "data" / "private" / "blind_annotation"

SEED = 20261105
MODEL_CLASSES = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]
UNMODELED_CLASSES = ["脾胃不和", "肠道湿热", "肝郁脾虚"]
PENDING_CLASS = "待复核"
MODELED_SAMPLE_PER_CLASS = 40
PENDING_SAMPLE = 20

FORBIDDEN_EXPORT_COLUMNS = {
    "syndrome_original",
    "syndrome_guideline",
    "top_scores",
    "n_eligible",
    "lcd_name",
    "source",
    "source_raw",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build private, label-blind annotation workbooks."
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Private output directory; never publish its contents.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def load_raw_texts(target_ids: set[str]):
    rows = []
    for filename in ("train.json", "dev.json"):
        path = ROOT / "experiment" / "data" / "raw" / filename
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["user_id"] = str(row["user_id"])
                rows.append(row)
    raw = pd.DataFrame(rows)
    raw = raw[raw["user_id"].isin(target_ids)].copy()
    if raw["user_id"].duplicated().any():
        conflicting = raw.groupby("user_id")[
            ["chief_complaint", "description", "detection"]
        ].nunique(dropna=False)
        if (conflicting > 1).any().any():
            duplicated = conflicting[
                (conflicting > 1).any(axis=1)
            ].index.tolist()
            raise ValueError(
                "Conflicting raw text for target user_id values: "
                f"{duplicated[:5]}"
            )
        # train.json and dev.json repeat some records with identical text.
        raw = raw.drop_duplicates(subset="user_id", keep="first").copy()
    return raw[
        ["user_id", "chief_complaint", "description", "detection"]
    ].copy()


def select_stratified_sample(labels, seed: int):
    parts = []
    for syndrome in MODEL_CLASSES:
        candidates = labels[labels["syndrome_guideline"] == syndrome]
        sampled = candidates.sample(
            n=MODELED_SAMPLE_PER_CLASS,
            random_state=seed,
            replace=False,
        ).copy()
        sampled["sampling_stratum"] = syndrome
        parts.append(sampled)

    pending = labels[labels["syndrome_guideline"] == PENDING_CLASS]
    sampled_pending = pending.sample(
        n=PENDING_SAMPLE,
        random_state=seed + 1,
        replace=False,
    ).copy()
    sampled_pending["sampling_stratum"] = PENDING_CLASS
    parts.append(sampled_pending)

    for syndrome in UNMODELED_CLASSES:
        sampled = labels[labels["syndrome_guideline"] == syndrome].copy()
        sampled["sampling_stratum"] = syndrome
        parts.append(sampled)

    sample = pd.concat(parts, ignore_index=True)
    sample = sample.sample(
        frac=1.0,
        random_state=seed + 2,
        replace=False,
    ).reset_index(drop=True)
    sample.insert(0, "blind_id", [f"BL-{i:04d}" for i in range(1, len(sample) + 1)])
    return sample


def main():
    args = parse_args()
    out_root = args.out_root.resolve()
    internal_dir = out_root / "内部审计_勿发给标注者"
    payload_path = internal_dir / "blind_annotation_payload.json"
    manifest_path = internal_dir / "抽样清单_含程序标签.csv"
    readme_path = out_root / "抽样说明.md"
    seed = int(args.seed)

    feature_path = ROOT / "experiment" / "outputs" / "feature_matrix_raw.csv"
    label_path = ROOT / "experiment" / "outputs" / "label_mapping_guideline.csv"
    features = pd.read_csv(
        feature_path,
        encoding="utf-8-sig",
        dtype={"user_id": str},
    )
    labels = pd.read_csv(
        label_path,
        encoding="utf-8-sig",
        dtype={"user_id": str},
    )
    raw = load_raw_texts(set(features["user_id"]))

    if len(features) != 2013 or len(labels) != 2013:
        raise ValueError(
            f"Expected 2013 cleaned records, got features={len(features)}, "
            f"labels={len(labels)}"
        )
    if set(features["user_id"]) != set(labels["user_id"]):
        raise ValueError("Feature and label user_id sets do not match.")
    if len(raw) != 2013 or set(features["user_id"]) != set(raw["user_id"]):
        raise ValueError("Feature and raw-text user_id sets do not match.")

    metadata_columns = {
        "user_id",
        "source",
        "lcd_name",
        "syndrome_original",
    }
    feature_columns = [
        column
        for column in features.columns
        if column not in metadata_columns and not column.endswith("_match")
    ]
    match_columns = [f"{feature}_match" for feature in feature_columns]
    if len(feature_columns) != 71:
        raise ValueError(f"Expected 71 binary features, got {len(feature_columns)}")
    missing_match_columns = set(match_columns) - set(features.columns)
    if missing_match_columns:
        raise ValueError(f"Missing match columns: {sorted(missing_match_columns)}")

    distribution = labels["syndrome_guideline"].value_counts()
    expected = {
        **{name: 40 for name in MODEL_CLASSES},
        PENDING_CLASS: PENDING_SAMPLE,
        "脾胃不和": int(distribution["脾胃不和"]),
        "肠道湿热": int(distribution["肠道湿热"]),
        "肝郁脾虚": int(distribution["肝郁脾虚"]),
    }
    if expected["脾胃不和"] != 36:
        raise ValueError(f"Expected 36 脾胃不和 records, got {expected['脾胃不和']}")
    if expected["肠道湿热"] != 3:
        raise ValueError(f"Expected 3 肠道湿热 records, got {expected['肠道湿热']}")
    if expected["肝郁脾虚"] != 1:
        raise ValueError(f"Expected 1 肝郁脾虚 record, got {expected['肝郁脾虚']}")

    sample = select_stratified_sample(labels, seed)
    if len(sample) != 300 or sample["user_id"].nunique() != 300:
        raise ValueError("The sample must contain 300 unique records.")

    data = (
        sample[
            ["blind_id", "user_id", "sampling_stratum", "syndrome_guideline"]
        ]
        .merge(raw, on="user_id", how="left", validate="one_to_one")
        .merge(
            features[["user_id", *feature_columns, *match_columns]],
            on="user_id",
            how="left",
            validate="one_to_one",
        )
    )
    if data[["chief_complaint", "description", "detection"]].isna().any().any():
        raise ValueError("Missing raw text in the selected sample.")

    for feature in feature_columns:
        flags = data[feature]
        matches = data[f"{feature}_match"].fillna("").astype(str)
        if not flags.isin([0, 1]).all():
            raise ValueError(f"Non-binary feature values found in {feature}")
        if ((flags == 0) & matches.str.strip().ne("")).any():
            raise ValueError(f"Zero-valued feature {feature} has a match snippet.")
        if ((flags == 1) & matches.str.strip().eq("")).any():
            raise ValueError(f"Positive feature {feature} has no match snippet.")

    exported_columns = [
        "blind_id",
        "user_id",
        "chief_complaint",
        "description",
        "detection",
        *feature_columns,
        *match_columns,
    ]
    forbidden_in_export = set(exported_columns) & FORBIDDEN_EXPORT_COLUMNS
    if forbidden_in_export:
        raise ValueError(
            f"Program labels or metadata leaked into export columns: "
            f"{sorted(forbidden_in_export)}"
        )

    out_root.mkdir(parents=True, exist_ok=True)
    internal_dir.mkdir(parents=True, exist_ok=True)
    for annotator in ("标注者A", "标注者B"):
        (out_root / annotator).mkdir(parents=True, exist_ok=True)

    manifest = data[
        [
            "blind_id",
            "user_id",
            "sampling_stratum",
            "syndrome_guideline",
        ]
    ].copy()
    manifest["random_seed"] = seed
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    payload = {
        "seed": seed,
        "created_date": "2026-11-05",
        "features": feature_columns,
        "rows": data[exported_columns].to_dict(orient="records"),
    }
    for row in payload["rows"]:
        for key, value in list(row.items()):
            if pd.isna(value):
                row[key] = ""
            elif key == "user_id":
                row[key] = str(value)
    payload_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    selected_ids = "\n".join(sample["user_id"].tolist()).encode("utf-8")
    selected_ids_hash = hashlib.sha256(selected_ids).hexdigest()
    stratum_order = [
        *MODEL_CLASSES,
        PENDING_CLASS,
        "脾胃不和",
        "肠道湿热",
        "肝郁脾虚",
    ]
    stratum_counts = sample["sampling_stratum"].value_counts()
    count_lines = "\n".join(
        f"| {stratum} | {int(stratum_counts[stratum])} |"
        for stratum in stratum_order
    )
    readme = f"""# T2DM 中医证型盲态标注数据说明

## 文件用途

本目录包含两名标注者使用的独立盲态标注簿。两份工作簿的数据、顺序和格式完全相同，仅用于由两名中医背景成员分别独立填写。

- `标注者A/盲态标注_300例.xlsx`
- `标注者B/盲态标注_300例.xlsx`

工作簿不包含程序生成证型、原始证型、抽样分层、九类评分或 `top_scores`。这些信息只保存在 `内部审计_勿发给标注者/抽样清单_含程序标签.csv`，不得随标注簿发送给标注者。

## 抽样方案

- 清洗后记录池：2013 条。
- 随机种子：`{seed}`；分层内无放回抽样，最终统一随机打乱。
- 六类建模证型：每类 40 条，共 240 条。
- 待复核：20 条。
- 未建模三类：全部纳入，共 40 条，用于核验剔除决策。
- 合计：300 条，`user_id` 无重复。

原始需求写的是“250 条左右”，但指定分层配额相加为 300 条。本数据优先遵守六类各 40 条和未建模三类全部纳入的明确要求，因此最终为 300 条；没有通过缩减未建模病例或待复核病例来强行凑成 250 条。

| 抽样分层 | 条数 |
|---|---:|
{count_lines}
| 合计 | {len(sample)} |

## 字段

- `盲样编号`：`BL-0001` 至 `BL-0300`，仅用于本批次盲态排序。
- `user_id`：原数据集患者记录编号。
- `主诉`、`现病史`、`查体`：原始文本，未改写。
- 71 个中医四诊特征：`0` 表示词表未命中，`1` 表示命中。
- 71 个 `*_match` 字段：对应特征的自动命中片段，仅用于帮助定位原文，不构成诊断或金标准。
- 空白标注列：主证型、兼证 1、兼证 2、置信度、判断依据、备注。

## 双人标注要求

1. 两名标注者分别使用自己目录中的工作簿，在完成前不查看、不讨论对方结果。
2. 依据 2024 版指南辨证要点独立判断。主证型必须填写；确无可判定主证时选择“待复核”。
3. 兼证最多填写两个，无兼证时填“无”。
4. 置信度按高、中、低填写；判断依据应简述关键症状、舌象或脉象。
5. 不得以 `*_match` 自动命中或程序结果替代独立判断。
6. 两份工作簿完成后，进入第三人仲裁和一致性统计，不直接合并覆盖。

## 可复现信息

- 抽样记录 ID 的顺序 SHA-256：`{selected_ids_hash}`
- 特征数量：71。
- 每例同时提供特征二值列和对应命中片段列。

## 隐私

标注簿只含研究编号和诊疗文本，不含姓名、身份证号、住址或联系方式。诊疗文本仍属于敏感医疗信息，仅限项目组内部双人标注与仲裁使用，不得公开原始工作簿。
"""
    readme_path.write_text(readme, encoding="utf-8")

    print(f"selected rows: {len(sample)}")
    print("stratum counts:")
    print(sample["sampling_stratum"].value_counts().to_string())
    print(f"saved: {manifest_path}")
    print(f"saved: {payload_path}")
    print(f"saved: {readme_path}")
    print(f"selected ID hash: {selected_ids_hash}")


if __name__ == "__main__":
    main()
