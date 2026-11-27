# -*- coding: utf-8 -*-
"""Validate the revision delivery package against reviewer-facing invariants."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "revision"
DIR_00 = OUT / "00_投稿前必读"
DIR_01 = OUT / "01_主模型_EBM"
DIR_02 = OUT / "02_文本基线公平比较"
DIR_03 = OUT / "03_特征数敏感性"
DIR_04 = OUT / "04_EBM原生解释"
DIR_05 = OUT / "05_标注一致性"
DIR_06 = OUT / "06_复现实验"
DIR_07 = OUT / "07_论文用图表"
DIR_08 = OUT / "08_自动校验"


class Checker:
    def __init__(self) -> None:
        self.rows: List[Dict[str, str]] = []

    def check(self, category: str, name: str, fn: Callable[[], str]) -> None:
        try:
            detail = fn()
            self.rows.append(
                {
                    "category": category,
                    "check": name,
                    "status": "passed",
                    "detail": detail,
                }
            )
        except Exception as exc:
            self.rows.append(
                {
                    "category": category,
                    "check": name,
                    "status": "failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )

    @property
    def failed(self) -> List[Dict[str, str]]:
        return [row for row in self.rows if row["status"] == "failed"]


def require_nonempty(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size == 0:
        raise ValueError(f"Empty file: {path}")


def read_csv(path: Path) -> pd.DataFrame:
    require_nonempty(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def assert_close(actual: float, expected: float, tolerance: float = 1e-4) -> None:
    if abs(float(actual) - float(expected)) > tolerance:
        raise ValueError(f"Expected {expected}, got {actual}")


def main() -> None:
    DIR_08.mkdir(parents=True, exist_ok=True)
    checker = Checker()

    required_files = [
        DIR_00 / "论文组使用说明.md",
        DIR_00 / "结果摘要.md",
        DIR_00 / "审稿意见逐项响应矩阵.md",
        DIR_00 / "禁用表述与结论边界.md",
        DIR_00 / "局限性清单.md",
        DIR_00 / "图表与正文位置映射.md",
        DIR_00 / "投稿前检查清单.md",
        DIR_01 / "修订主模型报告.md",
        DIR_01 / "nested_selected_outer_predictions.csv",
        DIR_01 / "nested_summary.csv",
        DIR_01 / "holdout_predictions.csv",
        DIR_01 / "holdout_per_class_metrics.csv",
        DIR_01 / "ebm_revision_artifact.joblib",
        DIR_02 / "文本基线公平比较报告.md",
        DIR_02 / "text_outer_predictions.csv",
        DIR_02 / "text_baseline_config.json",
        DIR_03 / "k_sensitivity_fold_selection.csv",
        DIR_04 / "解释互证报告.md",
        DIR_04 / "局部解释病例报告.md",
        DIR_05 / "最终标签锁定与一致性分析.xlsx",
        DIR_05 / "最终汇总指标.csv",
        DIR_05 / "最终逐类指标.csv",
        DIR_05 / "最终标签明细.csv",
        DIR_05 / "最终校验结果.csv",
        DIR_06 / "复现实验说明.md",
        DIR_06 / "environment_versions.json",
        DIR_06 / "checksums_sha256.csv",
        DIR_06 / "scripts" / "33_rebuild_final_revision.py",
        DIR_06 / "deploy" / "ebm_backend.py",
        DIR_07 / "table_01_main_nested_performance.csv",
        DIR_07 / "figure_01_main_performance.png",
        DIR_07 / "figure_08_annotation_agreement.png",
    ]

    def check_required() -> str:
        missing = []
        for path in required_files:
            try:
                require_nonempty(path)
            except Exception:
                missing.append(str(path.relative_to(OUT)))
        if missing:
            raise FileNotFoundError("Missing/empty: " + "; ".join(missing))
        return f"{len(required_files)} required files are present and non-empty"

    checker.check("files", "required delivery files", check_required)

    nested = read_csv(DIR_01 / "nested_selected_outer_predictions.csv")
    holdout = read_csv(DIR_01 / "holdout_predictions.csv")
    text = read_csv(DIR_02 / "text_outer_predictions.csv")
    annotation = read_csv(DIR_05 / "最终标签明细.csv")
    annotation_summary = read_csv(DIR_05 / "最终汇总指标.csv")

    def check_nested_coverage() -> str:
        for model in ["EBM", "XGBoost"]:
            for repeat in range(1, 6):
                subset = nested[
                    (nested["model"] == model) & (nested["repeat"] == repeat)
                ]
                if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                    raise ValueError(f"Bad coverage: {model}, repeat {repeat}")
                if subset["outer_fold"].nunique() != 5:
                    raise ValueError(f"Bad fold count: {model}, repeat {repeat}")
        return "EBM and XGBoost: 5 repeats x 1886 unique patients x 5 outer folds"

    checker.check("models", "5x5 nested OOF coverage", check_nested_coverage)

    def check_k60() -> str:
        values = set(nested["k"].astype(int))
        if values != {60}:
            raise ValueError(f"Unexpected k values: {sorted(values)}")
        selection = read_csv(DIR_03 / "k_sensitivity_fold_selection.csv")
        if len(selection) != 25 or set(selection["selected_k"].astype(int)) != {60}:
            raise ValueError("Expanded-k selection is not 25/25 at k=60")
        config = json.loads(
            (DIR_02 / "text_baseline_config.json").read_text(encoding="utf-8")
        )
        if int(config.get("ebm_feature_count", -1)) != 60:
            raise ValueError("Text baseline did not use k=60 EBM statistics")
        return "nested predictions, 25/25 fold selection, and text alignment all use k=60"

    checker.check("models", "feature count k=60", check_k60)

    def check_nested_summary() -> str:
        summary = read_csv(DIR_01 / "nested_summary.csv")
        wide = summary.pivot(index="model", columns="metric", values="mean")
        expected = {
            ("EBM", "accuracy"): 0.924920,
            ("EBM", "macro_f1"): 0.908508,
            ("EBM", "macro_auc"): 0.992584,
            ("XGBoost", "accuracy"): 0.945599,
            ("XGBoost", "macro_f1"): 0.931087,
            ("XGBoost", "macro_auc"): 0.996042,
        }
        for key, value in expected.items():
            assert_close(wide.loc[key], value, 2e-4)
        return "nested metric means match the rebuilt model report"

    checker.check("models", "nested metric consistency", check_nested_summary)

    def check_holdout() -> str:
        if len(holdout) != 428:
            raise ValueError(f"Expected 428 model-prediction rows, got {len(holdout)}")
        for model in ["EBM", "XGBoost"]:
            subset = holdout[holdout["model"] == model]
            if len(subset) != 214 or subset["user_id"].nunique() != 214:
                raise ValueError(f"Bad holdout coverage: {model}")
        per_class = read_csv(DIR_01 / "holdout_per_class_metrics.csv")
        ebm_classes = per_class[per_class["model"] == "EBM"]
        if len(ebm_classes) != 6 or ebm_classes["syndrome"].nunique() != 6:
            raise ValueError("EBM holdout per-class table is incomplete")
        return "214 same-source holdout records for each model; six EBM class rows"

    checker.check("models", "holdout and per-class completeness", check_holdout)

    def check_holdout_boundary() -> str:
        card = json.loads(
            (DIR_01 / "model_card.json").read_text(encoding="utf-8")
        )
        boundary = str(card.get("holdout_boundary", "")).lower()
        if "not independent" not in boundary or "multicenter" not in boundary:
            raise ValueError("Model card does not state the non-independent boundary")
        return "model card labels the 214 records as same-source, not independent multicenter"

    checker.check("models", "holdout terminology boundary", check_holdout_boundary)

    def check_xgb_significance() -> str:
        mcnemar = read_csv(DIR_01 / "nested_repeat1_mcnemar.csv").iloc[0]
        delta = read_csv(DIR_01 / "nested_repeat1_macro_f1_delta.csv").iloc[0]
        if float(mcnemar["p_value_exact"]) >= 0.05:
            raise ValueError("Expected repeat-1 McNemar evidence for model difference")
        if float(delta["delta_macro_f1"]) >= 0:
            raise ValueError("Expected XGBoost macro-F1 advantage")
        if float(delta["bootstrap_ci_high"]) >= 0:
            raise ValueError("Expected macro-F1 CI below zero")
        report = (DIR_01 / "修订主模型报告.md").read_text(encoding="utf-8")
        if "XGBoost 的 OOF Accuracy、Macro F1 和 Macro AUC 均高于 EBM" not in report:
            raise ValueError("Main report does not state the XGBoost numerical advantage")
        return "XGBoost advantage is present in statistics and main report wording"

    checker.check("models", "model comparison honesty", check_xgb_significance)

    def check_text_alignment() -> str:
        if len(text) != 18860:
            raise ValueError(f"Expected 18860 text prediction rows, got {len(text)}")
        for model in ["TF-IDF+LR", "TF-IDF+SVM"]:
            for repeat in range(1, 6):
                subset = text[
                    (text["model"] == model) & (text["repeat"] == repeat)
                ]
                if len(subset) != 1886 or subset["user_id"].nunique() != 1886:
                    raise ValueError(f"Bad text coverage: {model}, {repeat}")
                if subset["outer_fold"].nunique() != 5:
                    raise ValueError(f"Bad text fold count: {model}, {repeat}")
        ebm_ids = set(
            nested[(nested["model"] == "EBM") & (nested["repeat"] == 1)]["user_id"]
        )
        text_ids = set(
            text[(text["model"] == "TF-IDF+LR") & (text["repeat"] == 1)]["user_id"]
        )
        if ebm_ids != text_ids:
            raise ValueError("Repeat-1 patient IDs do not match")
        return "TF-IDF+LR/SVM: 5x5 coverage and exact repeat-1 patient-ID alignment with EBM"

    checker.check("baseline", "text baseline alignment", check_text_alignment)

    def check_annotation() -> str:
        if len(annotation) != 300 or annotation["user_id"].nunique() != 300:
            raise ValueError("Final annotation table is not 300 unique patients")
        if annotation["最终标签"].nunique() != 10:
            raise ValueError("Final annotation label space is not 10 classes")
        checks = pd.read_csv(DIR_05 / "最终校验结果.csv", encoding="utf-8-sig")
        failed = checks[checks["结果"] != "通过"]
        if len(failed):
            raise ValueError(f"Annotation workbook checks failed: {len(failed)}")
        return "300 unique locked labels, 10-class space, all workbook checks passed"

    checker.check("annotation", "locked annotation completeness", check_annotation)

    def check_annotation_metrics() -> str:
        table = annotation_summary.set_index("分析项")
        expected = [
            ("第一轮 A vs B（全部10类）", 0.6000, 0.4794829531),
            ("第二轮 A vs B（全部10类）", 0.8666666667, 0.8484580608),
            ("第二轮 A 手工标签 vs 程序", 0.9900, 0.9885632958),
            ("第二轮 B 手工标签 vs 程序", 0.8566666667, 0.8371212121),
            ("第二轮 A/B共识 vs 程序（260例）", 0.9884615385, 0.9864583333),
            ("专家最终 vs 程序标签", 0.9433333333, 0.9351252337),
        ]
        for name, agreement, kappa in expected:
            assert_close(table.loc[name, "百分比一致率"], agreement, 1e-6)
            assert_close(table.loc[name, "Cohen_kappa"], kappa, 1e-6)
        return "first/second-round kappa, hand-vs-program, consensus, and final comparisons match"

    checker.check("annotation", "agreement metrics", check_annotation_metrics)

    def check_label_overlap() -> str:
        development_ids = set(
            nested[(nested["model"] == "EBM") & (nested["repeat"] == 1)]["user_id"]
        )
        holdout_ids = set(holdout[holdout["model"] == "EBM"]["user_id"])
        label_ids = set(annotation["user_id"])
        development_overlap = len(label_ids & development_ids)
        holdout_overlap = len(label_ids & holdout_ids)
        if development_overlap != 240 or holdout_overlap != 0:
            raise ValueError(
                f"Unexpected overlap: development={development_overlap}, holdout={holdout_overlap}"
            )
        return "300 annotation records: 240 overlap development, 0 overlap holdout"

    checker.check("annotation", "annotation/model coverage", check_label_overlap)

    def check_confusion_matrices() -> str:
        expected_sums = {
            "最终混淆矩阵_a1_b1.csv": 300,
            "最终混淆矩阵_a2_b2.csv": 300,
            "最终混淆矩阵_final_a1.csv": 300,
            "最终混淆矩阵_final_b1.csv": 300,
            "最终混淆矩阵_final_a2.csv": 300,
            "最终混淆矩阵_final_b2.csv": 300,
            "最终混淆矩阵_final_program.csv": 300,
            "最终混淆矩阵_a2_program.csv": 300,
            "最终混淆矩阵_b2_program.csv": 300,
            "最终混淆矩阵_consensus_program.csv": 260,
        }
        for name, expected in expected_sums.items():
            matrix = read_csv(DIR_05 / name)
            numeric = matrix.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0)
            total = int(numeric.to_numpy().sum())
            if total != expected:
                raise ValueError(f"{name}: expected {expected}, got {total}")
        return f"{len(expected_sums)} fixed-label confusion matrices have correct totals"

    checker.check("annotation", "confusion matrix totals", check_confusion_matrices)

    def check_figures() -> str:
        figures = sorted(DIR_07.glob("*.png"))
        if len(figures) < 11:
            raise ValueError(f"Expected at least 11 paper figures, got {len(figures)}")
        bad = []
        for path in figures:
            data = path.read_bytes()
            if len(data) < 5000 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
                bad.append(path.name)
        if bad:
            raise ValueError("Invalid/empty PNG files: " + ", ".join(bad))
        return f"{len(figures)} non-empty PNG figures"

    checker.check("figures", "paper figure files", check_figures)

    def check_forbidden_claims() -> str:
        forbidden = [
            "EBM 性能最优",
            "两模型差异不显著",
            "差异未达到统计显著",
            "214 例独立外部验证",
            "214 例为独立外部",
            "模型已临床部署",
            "提升基层辨证一致性",
        ]
        negation_markers = ["不得", "不应", "不能", "禁止", "并非", "不是"]
        problems = []
        for path in sorted(OUT.glob("0[0-7]_*/*.md")):
            for line_no, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                # The prohibited-wording table intentionally lists the rejected
                # phrasing in its first column.  Its surrounding header labels
                # make the context explicit, so it is not a manuscript claim.
                if (
                    path.name == "禁用表述与结论边界.md"
                    and line.startswith("|")
                    and line_no > 4
                ):
                    continue
                for phrase in forbidden:
                    if phrase in line and not any(marker in line for marker in negation_markers):
                        problems.append(f"{path.name}:{line_no}: {phrase}")
        if problems:
            raise ValueError("Positive forbidden claims: " + "; ".join(problems))
        return "no unnegated forbidden conclusion statements found in delivery Markdown"

    checker.check("wording", "forbidden claims", check_forbidden_claims)

    def check_artifact() -> str:
        artifact_path = DIR_01 / "ebm_revision_artifact.joblib"
        artifact = joblib.load(artifact_path)
        if artifact.get("model_name") != "EBM":
            raise ValueError("Artifact primary model is not EBM")
        features = list(artifact.get("feature_names", []))
        if len(features) != 60 or len(set(features)) != 60:
            raise ValueError(f"Artifact feature schema is not 60 unique features: {len(features)}")
        metadata = dict(artifact.get("metadata", {}))
        if int(metadata.get("k", -1)) != 60:
            raise ValueError("Artifact metadata k is not 60")
        return "EBM artifact loads with 60 unique selected features and k=60 metadata"

    checker.check("backend", "EBM artifact schema", check_artifact)

    def check_backend_module() -> str:
        module_path = ROOT / "experiment" / "deploy" / "ebm_backend.py"
        spec = importlib.util.spec_from_file_location("revision_ebm_backend", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load backend module")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        backend = module.EBMBackend(
            DIR_01 / "ebm_revision_artifact.joblib"
        )
        schema = backend.schema()
        if schema.get("model") != "EBM" or int(schema.get("k_from_nested_cv", -1)) != 60:
            raise ValueError("Backend schema is not EBM with k=60")
        if len(schema.get("selected_features", [])) != 60:
            raise ValueError("Backend schema does not contain 60 selected features")
        zeros = {name: 0 for name in schema["selected_features"]}
        response = backend.predict(zeros, include_explanation=True, top_k=5)
        error = float(
            response["local_explanation"][
                "reconstruction_max_abs_probability_error"
            ]
        )
        if error > 1e-6:
            raise ValueError(f"Backend native explanation reconstruction error: {error}")
        return f"backend predicts and explains with native EBM; reconstruction error={error:.3e}"

    checker.check("backend", "backend load/predict/explain", check_backend_module)

    def check_checksums() -> str:
        checksum_path = DIR_06 / "checksums_sha256.csv"
        table = read_csv(checksum_path)
        required = {
            "01_主模型_EBM/ebm_revision_artifact.joblib",
            "01_主模型_EBM/nested_summary.csv",
            "05_标注一致性/最终汇总指标.csv",
            "07_论文用图表/figure_01_main_performance.png",
        }
        available = set(table["relative_path"])
        missing = required - available
        if missing:
            raise ValueError("Checksums missing required paths: " + ", ".join(sorted(missing)))
        return f"{len(table)} files have SHA256 entries"

    checker.check("reproducibility", "checksum manifest", check_checksums)

    results = pd.DataFrame(checker.rows)
    results.to_csv(DIR_08 / "validation_results.csv", index=False, encoding="utf-8-sig")
    payload: Dict[str, Any] = {
        "status": "passed" if not checker.failed else "failed",
        "checks_total": int(len(results)),
        "checks_passed": int((results["status"] == "passed").sum()),
        "checks_failed": int((results["status"] == "failed").sum()),
        "failed_checks": checker.failed,
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    (DIR_08 / "validation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# 交付包自动校验报告",
        "",
        f"- 状态：`{payload['status']}`",
        f"- 检查总数：{payload['checks_total']}",
        f"- 通过：{payload['checks_passed']}",
        f"- 失败：{payload['checks_failed']}",
        "",
        "## 检查明细",
        "",
        "| 类别 | 检查项 | 状态 | 说明 |",
        "|---|---|---|---|",
    ]
    for row in results.itertuples(index=False):
        lines.append(
            f"| {row.category} | {row.check} | {row.status} | "
            f"{str(row.detail).replace('|', '/')} |"
        )
    lines.append("")
    (DIR_08 / "validation_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if checker.failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
