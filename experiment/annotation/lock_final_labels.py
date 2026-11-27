from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from analyze_annotations import (
    CANONICAL_LABELS,
    ID_COL,
    agreement_stats,
    class_metrics,
    confusion_matrix,
    matrix_to_frame,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MERGED = ROOT / "outputs" / "annotation" / "合并标注明细.csv"
DEFAULT_ADJUDICATION = ROOT / "data" / "private" / "expert_adjudication.csv"
DEFAULT_OUT_DIR = ROOT / "outputs" / "annotation_final"

DECISION_DISAGREEMENT = "disagreement"
DECISION_OVERRIDE = "consensus_override"
DECISION_RETAINED = "consensus_retained"
ALLOWED_DECISION_TYPES = {DECISION_DISAGREEMENT, DECISION_OVERRIDE}

MERGED_REQUIRED_COLUMNS = {
    ID_COL,
    "user_id",
    "抽样分层",
    "程序标签",
    "第一轮_A",
    "第一轮_B",
    "第二轮_A",
    "第二轮_B",
    "第二轮_一致",
    "第二轮_共识",
}
ADJUDICATION_COLUMNS = [
    "blind_id",
    "final_label",
    "decision_type",
    "confidence",
    "rationale",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply private expert adjudications, lock the final labels, and "
            "recompute agreement statistics."
        )
    )
    parser.add_argument(
        "--merged",
        type=Path,
        default=DEFAULT_MERGED,
        help="Merged annotation table produced by analyze_annotations.py.",
    )
    parser.add_argument(
        "--adjudication",
        type=Path,
        default=DEFAULT_ADJUDICATION,
        help="Private expert adjudication CSV; never commit this file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Ignored output directory for aggregate and case-level tables.",
    )
    return parser.parse_args()


def require_columns(
    frame: pd.DataFrame,
    required: set[str],
    source: Path,
) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def parse_boolean(series: pd.Series, column: str) -> pd.Series:
    mapping = {
        True: True,
        False: False,
        1: True,
        0: False,
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    parsed = series.map(
        lambda value: mapping.get(value.strip().lower())
        if isinstance(value, str)
        else mapping.get(value)
    )
    if parsed.isna().any():
        invalid = sorted(series.loc[parsed.isna()].astype(str).unique().tolist())
        raise ValueError(f"{column} contains unrecognized values: {invalid}")
    return parsed.astype(bool)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_check(
    checks: list[dict[str, str]],
    name: str,
    passed: bool,
    detail: str,
) -> None:
    checks.append(
        {
            "check": name,
            "status": "pass" if passed else "fail",
            "detail": detail,
        }
    )


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def comparison_specs(merged: pd.DataFrame) -> list[dict[str, object]]:
    specs: list[dict[str, object]] = [
        {
            "key": "a1_b1",
            "analysis": "Round 1 A vs B",
            "category": "raw inter-annotator agreement",
            "left": "第一轮_A",
            "right": "第一轮_B",
            "left_name": "Annotator A round 1",
            "right_name": "Annotator B round 1",
        },
        {
            "key": "a2_b2",
            "analysis": "Round 2 A vs B",
            "category": "raw inter-annotator agreement",
            "left": "第二轮_A",
            "right": "第二轮_B",
            "left_name": "Annotator A round 2",
            "right_name": "Annotator B round 2",
        },
        {
            "key": "a2_program",
            "analysis": "Round 2 A vs program labels",
            "category": "program-label comparison",
            "left": "第二轮_A",
            "right": "程序标签",
            "left_name": "Annotator A round 2",
            "right_name": "Program label",
        },
        {
            "key": "b2_program",
            "analysis": "Round 2 B vs program labels",
            "category": "program-label comparison",
            "left": "第二轮_B",
            "right": "程序标签",
            "left_name": "Annotator B round 2",
            "right_name": "Program label",
        },
        {
            "key": "final_a1",
            "analysis": "Final locked labels vs A round 1",
            "category": "final-label reference agreement",
            "left": "final_label",
            "right": "第一轮_A",
            "left_name": "Final locked label",
            "right_name": "Annotator A round 1",
        },
        {
            "key": "final_b1",
            "analysis": "Final locked labels vs B round 1",
            "category": "final-label reference agreement",
            "left": "final_label",
            "right": "第一轮_B",
            "left_name": "Final locked label",
            "right_name": "Annotator B round 1",
        },
        {
            "key": "final_a2",
            "analysis": "Final locked labels vs A round 2",
            "category": "final-label reference agreement",
            "left": "final_label",
            "right": "第二轮_A",
            "left_name": "Final locked label",
            "right_name": "Annotator A round 2",
        },
        {
            "key": "final_b2",
            "analysis": "Final locked labels vs B round 2",
            "category": "final-label reference agreement",
            "left": "final_label",
            "right": "第二轮_B",
            "left_name": "Final locked label",
            "right_name": "Annotator B round 2",
        },
        {
            "key": "final_program",
            "analysis": "Final locked labels vs program labels",
            "category": "program-label comparison",
            "left": "final_label",
            "right": "程序标签",
            "left_name": "Final locked label",
            "right_name": "Program label",
        },
    ]

    consensus = merged.loc[merged["round2_agreement"]].copy()
    consensus["consensus_label"] = consensus["第二轮_共识"]
    return [(spec, merged) for spec in specs] + [
        (
            {
                "key": "round2_consensus_program",
                "analysis": "Round 2 A/B consensus vs program labels",
                "category": "conditional program-label comparison",
                "left": "consensus_label",
                "right": "程序标签",
                "left_name": "Round 2 A/B consensus",
                "right_name": "Program label",
            },
            consensus,
        )
    ]


def main(args: argparse.Namespace) -> None:
    merged_path = args.merged.resolve()
    adjudication_path = args.adjudication.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    merged = pd.read_csv(merged_path, dtype={ID_COL: str, "user_id": str})
    adjudication = pd.read_csv(
        adjudication_path,
        dtype={"blind_id": str},
    )
    require_columns(merged, MERGED_REQUIRED_COLUMNS, merged_path)
    require_columns(adjudication, set(ADJUDICATION_COLUMNS), adjudication_path)

    merged[ID_COL] = merged[ID_COL].astype(str).str.strip()
    adjudication["blind_id"] = adjudication["blind_id"].astype(str).str.strip()
    merged["round2_agreement"] = parse_boolean(
        merged["第二轮_一致"],
        "第二轮_一致",
    )
    adjudication["final_label"] = adjudication["final_label"].astype(str).str.strip()
    adjudication["decision_type"] = (
        adjudication["decision_type"].astype(str).str.strip()
    )
    adjudication["confidence"] = adjudication["confidence"].fillna("").astype(str).str.strip()
    adjudication["rationale"] = adjudication["rationale"].fillna("").astype(str).str.strip()

    checks: list[dict[str, str]] = []
    add_check(
        checks,
        "merged table has one row per blind identifier",
        len(merged) == merged[ID_COL].nunique(),
        f"rows={len(merged)}, unique_ids={merged[ID_COL].nunique()}",
    )
    add_check(
        checks,
        "adjudication table has one row per blind identifier",
        len(adjudication) == adjudication["blind_id"].nunique(),
        (
            f"rows={len(adjudication)}, "
            f"unique_ids={adjudication['blind_id'].nunique()}"
        ),
    )
    add_check(
        checks,
        "adjudication identifiers exist in the merged table",
        set(adjudication["blind_id"]) <= set(merged[ID_COL]),
        (
            f"unknown_ids="
            f"{sorted(set(adjudication['blind_id']) - set(merged[ID_COL]))}"
        ),
    )
    add_check(
        checks,
        "adjudication decision types are valid",
        set(adjudication["decision_type"]) <= ALLOWED_DECISION_TYPES,
        (
            f"observed_types="
            f"{sorted(set(adjudication['decision_type']))}"
        ),
    )
    add_check(
        checks,
        "adjudicated labels use the fixed label set",
        set(adjudication["final_label"]) <= set(CANONICAL_LABELS),
        (
            f"unknown_labels="
            f"{sorted(set(adjudication['final_label']) - set(CANONICAL_LABELS))}"
        ),
    )
    add_check(
        checks,
        "adjudications include confidence and rationale",
        adjudication["confidence"].ne("").all()
        and adjudication["rationale"].ne("").all(),
        (
            f"missing_confidence={int(adjudication['confidence'].eq('').sum())}, "
            f"missing_rationale={int(adjudication['rationale'].eq('').sum())}"
        ),
    )

    disagreement_ids = set(merged.loc[~merged["round2_agreement"], ID_COL])
    adjudicated_disagreement_ids = set(
        adjudication.loc[
            adjudication["decision_type"].eq(DECISION_DISAGREEMENT),
            "blind_id",
        ]
    )
    add_check(
        checks,
        "every round-2 disagreement has exactly one adjudication",
        disagreement_ids == adjudicated_disagreement_ids,
        (
            f"disagreements={len(disagreement_ids)}, "
            f"adjudications={len(adjudicated_disagreement_ids)}, "
            f"missing={sorted(disagreement_ids - adjudicated_disagreement_ids)}, "
            f"unexpected={sorted(adjudicated_disagreement_ids - disagreement_ids)}"
        ),
    )

    already_agreed = set(merged.loc[merged["round2_agreement"], ID_COL])
    override_rows = adjudication.loc[
        adjudication["decision_type"].eq(DECISION_OVERRIDE)
    ]
    add_check(
        checks,
        "consensus overrides are explicit and applied only to consensus rows",
        set(override_rows["blind_id"]) <= already_agreed,
        (
            "unexpected_ids="
            f"{sorted(set(override_rows['blind_id']) - already_agreed)}"
        ),
    )

    consensus_labels = merged.set_index(ID_COL)["第二轮_共识"]
    override_changes_value = [
        row.final_label != str(consensus_labels.loc[row.blind_id])
        for row in override_rows.itertuples(index=False)
    ]
    add_check(
        checks,
        "every consensus override changes the original consensus label",
        all(override_changes_value),
        (
            "unchanged_override_ids="
            f"{[row.blind_id for row, changed in zip(override_rows.itertuples(index=False), override_changes_value) if not changed]}"
        ),
    )

    failed_checks = [check for check in checks if check["status"] == "fail"]
    if failed_checks:
        detail = "\n".join(
            f"- {check['check']}: {check['detail']}" for check in failed_checks
        )
        raise ValueError(f"Final-label validation failed:\n{detail}")

    decision_lookup = adjudication.set_index("blind_id")
    final_labels: list[str] = []
    final_sources: list[str] = []
    decision_types: list[str] = []
    confidences: list[str] = []
    rationales: list[str] = []
    for row in merged[[ID_COL, "第二轮_一致", "第二轮_共识"]].itertuples(
        index=False
    ):
        blind_id = str(row[0])
        if blind_id in decision_lookup.index:
            decision = decision_lookup.loc[blind_id]
            final_labels.append(str(decision["final_label"]))
            decision_type = str(decision["decision_type"])
            decision_types.append(decision_type)
            final_sources.append(
                "expert_adjudication"
                if decision_type == DECISION_DISAGREEMENT
                else "expert_consensus_override"
            )
            confidences.append(str(decision["confidence"]))
            rationales.append(str(decision["rationale"]))
        else:
            final_labels.append(str(row[2]))
            decision_types.append(DECISION_RETAINED)
            final_sources.append("round2_consensus")
            confidences.append("")
            rationales.append("")

    merged["final_label"] = final_labels
    merged["final_source"] = final_sources
    merged["decision_type"] = decision_types
    merged["confidence"] = confidences
    merged["rationale"] = rationales

    label_columns = [
        "程序标签",
        "第一轮_A",
        "第一轮_B",
        "第二轮_A",
        "第二轮_B",
        "第二轮_共识",
        "final_label",
    ]
    invalid_label_counts = {
        column: int(
            (
                merged[column].notna()
                & ~merged[column].isin(CANONICAL_LABELS)
            ).sum()
        )
        for column in label_columns
    }
    add_check(
        checks,
        "all labels remain inside the fixed label set after locking",
        all(count == 0 for count in invalid_label_counts.values()),
        f"invalid_counts={invalid_label_counts}",
    )
    add_check(
        checks,
        "every record has a final label",
        merged["final_label"].notna().all() and merged["final_label"].ne("").all(),
        (
            f"missing_final_labels="
            f"{int(merged['final_label'].isna().sum() + merged['final_label'].eq('').sum())}"
        ),
    )

    summary_rows: list[dict[str, object]] = []
    class_frames: list[pd.DataFrame] = []
    matrices: dict[str, pd.DataFrame] = {}
    matrix_axes: dict[str, dict[str, str]] = {}

    for spec, frame in comparison_specs(merged):
        matrix = confusion_matrix(
            frame[str(spec["left"])],
            frame[str(spec["right"])],
            CANONICAL_LABELS,
            str(spec["left_name"]),
            str(spec["right_name"]),
        )
        stats = agreement_stats(matrix)
        key = str(spec["key"])
        matrices[key] = matrix
        matrix_axes[key] = {
            "left": str(spec["left_name"]),
            "right": str(spec["right_name"]),
            "analysis": str(spec["analysis"]),
        }
        summary_rows.append(
            {
                "analysis_key": key,
                "analysis": str(spec["analysis"]),
                "category": str(spec["category"]),
                **stats,
                "excluded": len(merged) - int(stats["样本量"]),
            }
        )
        class_frames.append(class_metrics(matrix, str(spec["analysis"])))

    summary = pd.DataFrame(summary_rows)
    per_class = pd.concat(class_frames, ignore_index=True)

    for key, matrix in matrices.items():
        expected_total = (
            int(merged["round2_agreement"].sum())
            if key == "round2_consensus_program"
            else len(merged)
        )
        add_check(
            checks,
            f"confusion matrix total is complete for {key}",
            int(matrix.to_numpy().sum()) == expected_total,
            (
                f"matrix_total={int(matrix.to_numpy().sum())}, "
                f"expected={expected_total}"
            ),
        )
        add_check(
            checks,
            f"confusion matrix uses the fixed label order for {key}",
            list(matrix.index) == CANONICAL_LABELS
            and list(matrix.columns) == CANONICAL_LABELS,
            f"labels={list(matrix.index)}",
        )

    final_details = merged[
        [
            ID_COL,
            "user_id",
            "抽样分层",
            "程序标签",
            "第一轮_A",
            "第一轮_B",
            "第二轮_A",
            "第二轮_B",
            "第二轮_一致",
            "第二轮_共识",
            "final_label",
            "final_source",
            "decision_type",
            "confidence",
            "rationale",
        ]
    ].copy()
    final_details = final_details.sort_values(ID_COL).reset_index(drop=True)

    checks_frame = pd.DataFrame(checks)
    write_csv(summary, out_dir / "final_summary_metrics.csv")
    write_csv(per_class, out_dir / "final_per_class_metrics.csv")
    write_csv(checks_frame, out_dir / "final_validation.csv")
    write_csv(
        final_details.drop(columns=["rationale"]),
        out_dir / "final_label_details.csv",
    )
    write_csv(
        final_details.loc[
            final_details["decision_type"].ne(DECISION_RETAINED),
            [
                ID_COL,
                "final_label",
                "decision_type",
                "confidence",
                "rationale",
            ],
        ],
        out_dir / "private_expert_adjudications.csv",
    )

    for key, matrix in matrices.items():
        write_csv(matrix_to_frame(matrix), out_dir / f"confusion_{key}.csv")

    manifest = {
        "inputs": {
            "merged_annotation_table": {
                "filename": merged_path.name,
                "sha256": sha256_file(merged_path),
            },
            "private_expert_adjudication": {
                "filename": adjudication_path.name,
                "sha256": sha256_file(adjudication_path),
            },
        },
        "records": len(merged),
        "round2_disagreements": len(disagreement_ids),
        "consensus_overrides": len(override_rows),
        "final_label_counts": {
            label: int(merged["final_label"].eq(label).sum())
            for label in CANONICAL_LABELS
        },
        "decision_type_counts": (
            merged["decision_type"].value_counts().to_dict()
        ),
        "matrix_axes": matrix_axes,
        "reporting_boundary": (
            "Program-label agreement measures implementation similarity and is "
            "not clinical diagnostic accuracy."
        ),
    }
    with (out_dir / "final_lock_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print("Final-label validation: all checks passed")
    print(summary[["analysis", "样本量", "百分比一致率", "Cohen_kappa"]].to_string(index=False))
    print("Output directory:", out_dir)


if __name__ == "__main__":
    main(parse_args())
