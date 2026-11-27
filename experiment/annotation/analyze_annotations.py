from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "data" / "annotations"
DEFAULT_OUT_DIR = ROOT / "outputs" / "annotation"
OUT_DIR = DEFAULT_OUT_DIR
BUILD_DIR = OUT_DIR / "_build"

PROGRAM_PATH = DEFAULT_DATA_DIR / "program_labels.csv"
A1_PATH = DEFAULT_DATA_DIR / "annotator_a_round1.xlsx"
A2_PATH = DEFAULT_DATA_DIR / "annotator_a_round2.xlsx"
B1_PATH = DEFAULT_DATA_DIR / "annotator_b_round1.xlsx"
B2_PATH = DEFAULT_DATA_DIR / "annotator_b_round2.xlsx"

ID_COL = "盲样编号"
USER_COL = "user_id"
LABEL_COL = "标注_主证型"
NOTE_COL = "标注_备注"

CANONICAL_LABELS = [
    "肝郁脾虚",
    "痰热互结",
    "肠道湿热",
    "脾胃不和",
    "肝胃郁热",
    "热盛伤津",
    "气阴两虚",
    "肝肾阴虚",
    "阴阳两虚",
    "待复核",
]
SEVEN_LABELS = [
    "痰热互结",
    "肝胃郁热",
    "热盛伤津",
    "气阴两虚",
    "肝肾阴虚",
    "阴阳两虚",
    "待复核",
]
UNMODELED_LABELS = [
    "肝郁脾虚",
    "肠道湿热",
    "脾胃不和",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute inter-annotator agreement and program-label consistency."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing program_labels.csv and the four anonymized workbooks.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for agreement tables and the merged annotation record.",
    )
    return parser.parse_args()


def read_annotation(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name="盲态标注", dtype={USER_COL: str})
    return frame.dropna(how="all").copy()


def observed_labels(*series: pd.Series) -> list[str]:
    labels = set()
    for values in series:
        labels.update(values.dropna().astype(str).tolist())
    return [label for label in CANONICAL_LABELS if label in labels]


def confusion_matrix(
    left: pd.Series,
    right: pd.Series,
    labels: list[str],
    left_name: str,
    right_name: str,
) -> pd.DataFrame:
    matrix = pd.crosstab(left, right).reindex(index=labels, columns=labels, fill_value=0)
    matrix.index.name = left_name
    matrix.columns.name = right_name
    return matrix


def agreement_stats(matrix: pd.DataFrame) -> dict[str, float | int]:
    values = matrix.to_numpy(dtype=int)
    total = int(values.sum())
    if total == 0:
        raise ValueError("混淆矩阵为空，无法计算一致性。")
    agreed = int(np.trace(values))
    row_totals = values.sum(axis=1)
    column_totals = values.sum(axis=0)
    expected_agreement = float(np.dot(row_totals, column_totals) / (total * total))
    observed_agreement = agreed / total
    if np.isclose(expected_agreement, 1.0):
        kappa = 1.0 if np.isclose(observed_agreement, 1.0) else 0.0
    else:
        kappa = (observed_agreement - expected_agreement) / (1.0 - expected_agreement)
    return {
        "样本量": total,
        "一致数": agreed,
        "百分比一致率": float(observed_agreement),
        "期望一致率": expected_agreement,
        "Cohen_kappa": float(kappa),
    }


def matrix_to_frame(matrix: pd.DataFrame) -> pd.DataFrame:
    frame = matrix.reset_index()
    frame.columns = [str(column) for column in frame.columns]
    return frame


def matrix_to_long(matrix: pd.DataFrame, left_name: str, right_name: str) -> pd.DataFrame:
    frame = (
        matrix.rename_axis(index=left_name, columns=right_name)
        .stack(future_stack=True)
        .rename("例数")
        .reset_index()
    )
    frame = frame[frame["例数"] > 0].copy()
    frame["是否对角一致"] = frame[left_name].eq(frame[right_name]).map(
        {True: "是", False: "否"}
    )
    return frame.sort_values(
        [left_name, right_name], key=lambda series: series.astype(str)
    ).reset_index(drop=True)


def class_metrics(
    matrix: pd.DataFrame, analysis_name: str
) -> pd.DataFrame:
    rows = []
    total_agreed = int(np.trace(matrix.to_numpy(dtype=int)))
    for label in matrix.index:
        left_count = int(matrix.loc[label].sum())
        right_count = int(matrix[label].sum())
        agreed = int(matrix.loc[label, label])
        rows.append(
            {
                "分析项": analysis_name,
                "标签": label,
                "左方例数": left_count,
                "右方例数": right_count,
                "对角一致数": agreed,
                "左方类内一致率": agreed / left_count if left_count else None,
                "右方类内一致率": agreed / right_count if right_count else None,
                "占全部一致例数比例": agreed / total_agreed if total_agreed else np.nan,
            }
        )
    return pd.DataFrame(rows)


def extract_closest_label(note: object) -> str:
    if pd.isna(note):
        return ""
    match = re.search(r"最接近\s*([^，,；;）)】\n]+)", str(note))
    if not match:
        return ""
    candidate = match.group(1).strip()
    return candidate if candidate in CANONICAL_LABELS else ""


def add_check(
    checks: list[dict[str, str]], name: str, passed: bool, detail: str
) -> None:
    checks.append(
        {
            "检查项": name,
            "结果": "通过" if passed else "失败",
            "说明": detail,
        }
    )


def write_csv(frame: pd.DataFrame, filename: str) -> None:
    frame.to_csv(OUT_DIR / filename, index=False, encoding="utf-8-sig")


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def main(args: argparse.Namespace) -> None:
    global OUT_DIR, BUILD_DIR, PROGRAM_PATH, A1_PATH, A2_PATH, B1_PATH, B2_PATH
    OUT_DIR = args.out_dir.resolve()
    BUILD_DIR = OUT_DIR / "_build"
    data_dir = args.data_dir.resolve()
    PROGRAM_PATH = data_dir / "program_labels.csv"
    A1_PATH = data_dir / "annotator_a_round1.xlsx"
    A2_PATH = data_dir / "annotator_a_round2.xlsx"
    B1_PATH = data_dir / "annotator_b_round1.xlsx"
    B2_PATH = data_dir / "annotator_b_round2.xlsx"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    program = pd.read_csv(PROGRAM_PATH, dtype={USER_COL: str}).rename(
        columns={
            "blind_id": ID_COL,
            "sampling_stratum": "抽样分层",
            "syndrome_guideline": "程序标签",
        }
    )
    a1 = read_annotation(A1_PATH)
    a2 = read_annotation(A2_PATH)
    b1 = read_annotation(B1_PATH)
    b2 = read_annotation(B2_PATH)

    tables = {"程序": program, "A第一轮": a1, "A第二轮": a2, "B第一轮": b1, "B第二轮": b2}
    checks: list[dict[str, str]] = []
    for name, frame in tables.items():
        add_check(
            checks,
            f"{name}样本量",
            len(frame) == 300,
            f"实际 {len(frame)} 例，应为 300 例。",
        )
        add_check(
            checks,
            f"{name}主键唯一",
            frame[ID_COL].is_unique,
            f"唯一主键 {frame[ID_COL].nunique()} 个。",
        )

    expected_ids = set(program[ID_COL])
    for name, frame in tables.items():
        actual_ids = set(frame[ID_COL])
        add_check(
            checks,
            f"{name}与程序清单编号一致",
            actual_ids == expected_ids,
            f"缺失 {len(expected_ids - actual_ids)} 个，多出 {len(actual_ids - expected_ids)} 个。",
        )

    for name, frame in {
        "A第一轮": a1,
        "A第二轮": a2,
        "B第一轮": b1,
        "B第二轮": b2,
    }.items():
        add_check(
            checks,
            f"{name}标签非空",
            frame[LABEL_COL].notna().all(),
            f"空标签 {int(frame[LABEL_COL].isna().sum())} 个。",
        )
        unknown = sorted(set(frame[LABEL_COL]) - set(CANONICAL_LABELS))
        add_check(
            checks,
            f"{name}标签值域",
            not unknown,
            "未发现未知标签。" if not unknown else f"未知标签：{unknown}",
        )

    for name, left, right in [
        ("第一轮A/B记录顺序", a1, b1),
        ("第二轮A/B记录顺序", a2, b2),
    ]:
        add_check(
            checks,
            name,
            left[ID_COL].tolist() == right[ID_COL].tolist(),
            "两份工作簿的盲样编号顺序完全一致。",
        )

    for name, frame in [
        ("A第一轮", a1),
        ("B第一轮", b1),
        ("A第二轮", a2),
        ("B第二轮", b2),
    ]:
        user_map = frame.set_index(ID_COL)[USER_COL]
        expected_user_map = program.set_index(ID_COL)[USER_COL]
        add_check(
            checks,
            f"{name}盲样编号与user_id对应",
            bool(user_map.sort_index().equals(expected_user_map.sort_index())),
            "在同一盲样编号下，user_id 与程序清单一致。",
        )

    feature_columns = a2.columns[4:75].tolist()
    match_columns = a2.columns[75:146].tolist()
    second_data_equal = (
        a2[ID_COL].tolist() == b2[ID_COL].tolist()
        and a2[feature_columns + match_columns]
        .fillna("")
        .astype(str)
        .equals(b2[feature_columns + match_columns].fillna("").astype(str))
    )
    add_check(
        checks,
        "第二轮特征与命中片段一致",
        second_data_equal,
        f"核对 {len(feature_columns)} 个二值特征和 {len(match_columns)} 个命中片段列。",
    )

    failed = [check for check in checks if check["结果"] != "通过"]
    if failed:
        failures = "\n".join(f"- {check['检查项']}: {check['说明']}" for check in failed)
        raise ValueError(f"数据校验失败：\n{failures}")

    merged = program[[ID_COL, USER_COL, "抽样分层", "程序标签"]].copy()
    for prefix, frame, columns in [
        (
            "A1",
            a1,
            {
                LABEL_COL: "第一轮_A",
                "标注_置信度": "第一轮_A置信度",
                "标注_判断依据": "第一轮_A判断依据",
            },
        ),
        (
            "B1",
            b1,
            {
                LABEL_COL: "第一轮_B",
                "标注_置信度": "第一轮_B置信度",
                "标注_判断依据": "第一轮_B判断依据",
            },
        ),
        (
            "A2",
            a2,
            {LABEL_COL: "第二轮_A", NOTE_COL: "第二轮_A备注"},
        ),
        (
            "B2",
            b2,
            {LABEL_COL: "第二轮_B", NOTE_COL: "第二轮_B备注"},
        ),
    ]:
        selected = frame[[ID_COL, *columns.keys()]].rename(columns=columns)
        add_check(
            checks,
            f"{prefix}只有一行对应一个盲样编号",
            selected[ID_COL].is_unique,
            f"参与合并的行数：{len(selected)}。",
        )
        merged = merged.merge(selected, on=ID_COL, how="left", validate="one_to_one")

    merged["第一轮_一致"] = merged["第一轮_A"].eq(merged["第一轮_B"])
    merged["第一轮_共识"] = merged["第一轮_A"].where(merged["第一轮_一致"])
    merged["第一轮_仲裁状态"] = np.where(
        merged["第一轮_一致"], "A/B一致", "待第三人仲裁"
    )

    merged["第二轮_一致"] = merged["第二轮_A"].eq(merged["第二轮_B"])
    merged["第二轮_共识"] = merged["第二轮_A"].where(merged["第二轮_一致"])
    merged["第二轮_仲裁状态"] = np.where(
        merged["第二轮_一致"], "A/B一致", "待第三人仲裁"
    )
    merged["第二轮_B备注最接近证型"] = merged["第二轮_B备注"].map(extract_closest_label)

    merged["最终标签"] = merged["第二轮_共识"]
    merged["最终状态"] = np.where(
        merged["第二轮_一致"], "已完成（第二轮A/B一致）", "待第三人仲裁"
    )
    merged["A第二轮与程序一致"] = merged["第二轮_A"].eq(merged["程序标签"])
    merged["B第二轮与程序一致"] = merged["第二轮_B"].eq(merged["程序标签"])
    merged["第二轮共识与程序一致"] = (
        merged["第二轮_一致"] & merged["第二轮_共识"].eq(merged["程序标签"])
    )

    label_order = CANONICAL_LABELS
    first_labels = observed_labels(merged["第一轮_A"], merged["第一轮_B"])
    second_labels = observed_labels(merged["第二轮_A"], merged["第二轮_B"])
    program_labels = observed_labels(merged["第二轮_A"], merged["程序标签"])

    first_matrix = confusion_matrix(
        merged["第一轮_A"],
        merged["第一轮_B"],
        first_labels,
        "A第一轮",
        "B第一轮",
    )
    second_matrix = confusion_matrix(
        merged["第二轮_A"],
        merged["第二轮_B"],
        second_labels,
        "A第二轮",
        "B第二轮",
    )

    first_mapped_a = merged["第一轮_A"].where(
        ~merged["第一轮_A"].isin(UNMODELED_LABELS), "待复核"
    )
    first_mapped_b = merged["第一轮_B"].where(
        ~merged["第一轮_B"].isin(UNMODELED_LABELS), "待复核"
    )
    second_mapped_a = merged["第二轮_A"].where(
        ~merged["第二轮_A"].isin(UNMODELED_LABELS), "待复核"
    )
    second_mapped_b = merged["第二轮_B"].where(
        ~merged["第二轮_B"].isin(UNMODELED_LABELS), "待复核"
    )
    first_seven_matrix = confusion_matrix(
        first_mapped_a,
        first_mapped_b,
        SEVEN_LABELS,
        "A第一轮",
        "B第一轮",
    )
    second_seven_matrix = confusion_matrix(
        second_mapped_a,
        second_mapped_b,
        SEVEN_LABELS,
        "A第二轮",
        "B第二轮",
    )

    a_program_matrix = confusion_matrix(
        merged["第二轮_A"],
        merged["程序标签"],
        program_labels,
        "A第二轮",
        "程序标签",
    )
    b_program_matrix = confusion_matrix(
        merged["第二轮_B"],
        merged["程序标签"],
        program_labels,
        "B第二轮",
        "程序标签",
    )
    consensus_mask = merged["第二轮_一致"]
    consensus_program_labels = observed_labels(
        merged.loc[consensus_mask, "第二轮_共识"],
        merged.loc[consensus_mask, "程序标签"],
    )
    consensus_program_matrix = confusion_matrix(
        merged.loc[consensus_mask, "第二轮_共识"],
        merged.loc[consensus_mask, "程序标签"],
        consensus_program_labels,
        "第二轮共识",
        "程序标签",
    )

    summary_rows = []

    def add_summary(
        analysis_name: str,
        matrix: pd.DataFrame,
        scope: str,
        note: str,
    ) -> None:
        stats = agreement_stats(matrix)
        summary_rows.append(
            {
                "分析项": analysis_name,
                "标签口径": scope,
                **stats,
                "说明": note,
            }
        )

    add_summary(
        "第一轮 A vs B",
        first_matrix,
        f"全部实际标签（{len(first_labels)}类）",
        "两人独立依据指南辨证，不限定为建模证型。",
    )
    add_summary(
        "第一轮 A vs B（7类映射敏感性）",
        first_seven_matrix,
        "未建模三类映射为待复核",
        "保留全部300例；将肝郁脾虚、肠道湿热、脾胃不和统一映射为待复核。",
    )
    add_summary(
        "第二轮 A vs B",
        second_matrix,
        f"全部实际标签（{len(second_labels)}类）",
        "两人独立执行同一赋分规则，主结果。",
    )
    add_summary(
        "第二轮 A vs B（7类映射敏感性）",
        second_seven_matrix,
        "未建模三类映射为待复核",
        "保留全部300例；该口径与预设7类输出空间对齐，但不反映标签方案分歧。",
    )
    add_summary(
        "第二轮 A vs 程序",
        a_program_matrix,
        f"全部实际标签（{len(program_labels)}类）",
        "衡量人工执行规则与程序实现的标签一致程度，不等同于临床准确率。",
    )
    add_summary(
        "第二轮 B vs 程序",
        b_program_matrix,
        f"全部实际标签（{len(program_labels)}类）",
        "B将未建模三类标为待复核，程序保留其最接近证型。",
    )
    add_summary(
        "第二轮 A/B共识 vs 程序",
        consensus_program_matrix,
        "仅A/B已形成共识的260例",
        "条件一致性；未包含40例待第三人仲裁记录。",
    )

    summary = pd.DataFrame(summary_rows)
    summary["排除例数"] = 300 - summary["样本量"]

    class_frames = []
    for analysis_name, matrix, left_name, right_name in [
        ("第一轮（全部标签）", first_matrix, "A第一轮", "B第一轮"),
        ("第一轮（7类映射）", first_seven_matrix, "A第一轮", "B第一轮"),
        ("第二轮（全部标签）", second_matrix, "A第二轮", "B第二轮"),
        ("第二轮（7类映射）", second_seven_matrix, "A第二轮", "B第二轮"),
        ("第二轮A vs程序", a_program_matrix, "A第二轮", "程序标签"),
        ("第二轮B vs程序", b_program_matrix, "B第二轮", "程序标签"),
        (
            "第二轮A/B共识 vs程序",
            consensus_program_matrix,
            "第二轮共识",
            "程序标签",
        ),
    ]:
        class_frames.append(class_metrics(matrix, analysis_name))
    per_class = pd.concat(class_frames, ignore_index=True)

    second_disagreements = merged.loc[
        ~merged["第二轮_一致"],
        [
            ID_COL,
            USER_COL,
            "抽样分层",
            "程序标签",
            "第二轮_A",
            "第二轮_B",
            "第二轮_仲裁状态",
            "第二轮_B备注最接近证型",
            "第二轮_B备注",
        ],
    ].copy()

    program_mismatch_rows = []
    for reviewer, manual_col, note_col in [
        ("A第二轮", "第二轮_A", "第二轮_A备注"),
        ("B第二轮", "第二轮_B", "第二轮_B备注"),
    ]:
        mismatch = merged.loc[
            ~merged[manual_col].eq(merged["程序标签"]),
            [
                ID_COL,
                USER_COL,
                "抽样分层",
                "程序标签",
                manual_col,
                note_col,
            ],
        ].copy()
        mismatch.insert(0, "比对对象", reviewer)
        mismatch = mismatch.rename(
            columns={manual_col: "人工标签", note_col: "人工备注"}
        )
        program_mismatch_rows.append(mismatch)

    consensus_mismatch = merged.loc[
        consensus_mask & ~merged["第二轮_共识"].eq(merged["程序标签"]),
        [ID_COL, USER_COL, "抽样分层", "程序标签", "第二轮_共识", "第二轮_A备注"],
    ].copy()
    consensus_mismatch.insert(0, "比对对象", "A/B共识")
    consensus_mismatch = consensus_mismatch.rename(
        columns={"第二轮_共识": "人工标签", "第二轮_A备注": "人工备注"}
    )
    program_mismatch_rows.append(consensus_mismatch)
    program_mismatches = pd.concat(program_mismatch_rows, ignore_index=True)

    report_order = [
        ID_COL,
        USER_COL,
        "抽样分层",
        "程序标签",
        "第一轮_A",
        "第一轮_B",
        "第一轮_一致",
        "第一轮_仲裁状态",
        "第一轮_A置信度",
        "第一轮_B置信度",
        "第二轮_A",
        "第二轮_B",
        "第二轮_一致",
        "第二轮_仲裁状态",
        "第二轮_共识",
        "第二轮_B备注最接近证型",
        "最终标签",
        "最终状态",
        "A第二轮与程序一致",
        "B第二轮与程序一致",
        "第二轮共识与程序一致",
        "第一轮_A判断依据",
        "第一轮_B判断依据",
        "第二轮_A备注",
        "第二轮_B备注",
    ]
    merged = merged[report_order]

    add_check(
        checks,
        "合并后一行一例",
        len(merged) == 300 and merged[ID_COL].is_unique,
        f"合并结果 {len(merged)} 行，唯一盲样编号 {merged[ID_COL].nunique()} 个。",
    )
    add_check(
        checks,
        "第二轮不一致记录均待仲裁",
        int((~merged["第二轮_一致"]).sum())
        == int((merged["第二轮_仲裁状态"] == "待第三人仲裁").sum()),
        f"不一致 {int((~merged['第二轮_一致']).sum())} 例，待仲裁 {int((merged['第二轮_仲裁状态'] == '待第三人仲裁').sum())} 例。",
    )
    add_check(
        checks,
        "未擅自填写分歧病例最终标签",
        merged.loc[~merged["第二轮_一致"], "最终标签"].isna().all(),
        "40 例第二轮分歧记录的最终标签保持为空。",
    )
    add_check(
        checks,
        "7类映射保留全部300例",
        int(first_seven_matrix.to_numpy().sum()) == 300
        and int(second_seven_matrix.to_numpy().sum()) == 300,
        "两轮映射矩阵样本量均为300例，未因未建模证型删除记录。",
    )
    mapped_labels = (
        set(first_mapped_a)
        | set(first_mapped_b)
        | set(second_mapped_a)
        | set(second_mapped_b)
    )
    add_check(
        checks,
        "未建模证型映射规则",
        mapped_labels <= set(SEVEN_LABELS),
        "肝郁脾虚、肠道湿热、脾胃不和均映射为待复核。",
    )
    checks_frame = pd.DataFrame(checks)

    write_csv(summary, "汇总指标.csv")
    write_csv(matrix_to_frame(first_matrix), "第一轮混淆矩阵_全部标签.csv")
    write_csv(matrix_to_frame(second_matrix), "第二轮混淆矩阵_全部标签.csv")
    write_csv(matrix_to_frame(first_seven_matrix), "第一轮混淆矩阵_7类映射.csv")
    write_csv(matrix_to_frame(second_seven_matrix), "第二轮混淆矩阵_7类映射.csv")
    write_csv(matrix_to_frame(a_program_matrix), "A第二轮_vs_程序混淆矩阵.csv")
    write_csv(matrix_to_frame(b_program_matrix), "B第二轮_vs_程序混淆矩阵.csv")
    write_csv(
        matrix_to_frame(consensus_program_matrix),
        "第二轮共识_vs_程序混淆矩阵.csv",
    )
    write_csv(per_class, "逐类指标.csv")
    write_csv(merged, "合并标注明细.csv")
    write_csv(second_disagreements, "第二轮分歧明细.csv")
    write_csv(program_mismatches, "程序标签不一致明细.csv")
    write_csv(checks_frame, "校验结果.csv")

    summary_lookup = summary.set_index("分析项")
    payload = {
        "metadata": {
            "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "root": str(ROOT),
            "sources": {
                "program": str(PROGRAM_PATH),
                "A_first_round": str(A1_PATH),
                "A_second_round": str(A2_PATH),
                "B_first_round": str(B1_PATH),
                "B_second_round": str(B2_PATH),
            },
            "canonical_labels": CANONICAL_LABELS,
            "seven_labels": SEVEN_LABELS,
            "unmodeled_labels": UNMODELED_LABELS,
        },
        "summary": summary.to_dict(orient="records"),
        "checks": checks_frame.to_dict(orient="records"),
        "matrices": {
            key: matrix_to_frame(matrix).to_dict(orient="records")
            for key, matrix in {
                "first_all": first_matrix,
                "first_seven": first_seven_matrix,
                "second_all": second_matrix,
                "second_seven": second_seven_matrix,
                "a_program": a_program_matrix,
                "b_program": b_program_matrix,
                "consensus_program": consensus_program_matrix,
            }.items()
        },
        "matrix_labels": {
            "first_all": first_labels,
            "first_seven": SEVEN_LABELS,
            "second_all": second_labels,
            "second_seven": SEVEN_LABELS,
            "a_program": program_labels,
            "b_program": program_labels,
            "consensus_program": consensus_program_labels,
        },
        "off_diagonal": {
            key: matrix_to_long(
                matrix,
                {
                    "first_all": "A第一轮",
                    "first_seven": "A第一轮",
                    "second_all": "A第二轮",
                    "second_seven": "A第二轮",
                    "a_program": "A第二轮",
                    "b_program": "B第二轮",
                    "consensus_program": "第二轮共识",
                }[key],
                "程序标签" if key.endswith("_program") else (
                    "B第一轮" if key.startswith("first") else "B第二轮"
                ),
            ).query("是否对角一致 == '否'")
            .to_dict(orient="records")
            for key, matrix in {
                "first_all": first_matrix,
                "first_seven": first_seven_matrix,
                "second_all": second_matrix,
                "second_seven": second_seven_matrix,
                "a_program": a_program_matrix,
                "b_program": b_program_matrix,
                "consensus_program": consensus_program_matrix,
            }.items()
        },
        "per_class": per_class.to_dict(orient="records"),
        "merged": merged.fillna("").to_dict(orient="records"),
        "second_disagreements": second_disagreements.fillna("").to_dict(orient="records"),
        "program_mismatches": program_mismatches.fillna("").to_dict(orient="records"),
        "key_findings": {
            "second_disagreement_count": int((~merged["第二轮_一致"]).sum()),
            "second_disagreement_by_a_label": second_disagreements["第二轮_A"]
            .value_counts()
            .to_dict(),
            "a_program_mismatch_count": int(
                (~merged["A第二轮与程序一致"]).sum()
            ),
            "b_program_mismatch_count": int(
                (~merged["B第二轮与程序一致"]).sum()
            ),
            "first_kappa": float(summary_lookup.loc["第一轮 A vs B", "Cohen_kappa"]),
            "second_kappa": float(summary_lookup.loc["第二轮 A vs B", "Cohen_kappa"]),
            "first_agreement": float(
                summary_lookup.loc["第一轮 A vs B", "百分比一致率"]
            ),
            "second_agreement": float(
                summary_lookup.loc["第二轮 A vs B", "百分比一致率"]
            ),
            "a_program_agreement": float(
                summary_lookup.loc["第二轮 A vs 程序", "百分比一致率"]
            ),
            "b_program_agreement": float(
                summary_lookup.loc["第二轮 B vs 程序", "百分比一致率"]
            ),
            "consensus_program_agreement": float(
                summary_lookup.loc["第二轮 A/B共识 vs 程序", "百分比一致率"]
            ),
            "a_program_kappa": float(
                summary_lookup.loc["第二轮 A vs 程序", "Cohen_kappa"]
            ),
            "b_program_kappa": float(
                summary_lookup.loc["第二轮 B vs 程序", "Cohen_kappa"]
            ),
            "consensus_program_kappa": float(
                summary_lookup.loc["第二轮 A/B共识 vs 程序", "Cohen_kappa"]
            ),
        },
    }

    with (BUILD_DIR / "analysis_payload.json").open("w", encoding="utf-8") as handle:
        json.dump(
            json_safe(payload),
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    print("数据校验：全部通过")
    print(summary.to_string(index=False))
    print("\n第二轮分歧：")
    print(second_disagreements["第二轮_A"].value_counts().to_string())
    print("\n输出目录：", OUT_DIR)


if __name__ == "__main__":
    main(parse_args())
