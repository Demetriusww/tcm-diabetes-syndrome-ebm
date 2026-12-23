# -*- coding: utf-8 -*-
"""Fair eight-model nested comparison with model-specific feature counts.

Every model runs the same 5 x 5 outer repeated stratified CV and the same
four inner folds.  Within each outer training fold, chi-square ranking is
performed on every inner training split, and each model independently selects
its own k from the common candidate set by inner Macro F1.  Ties select the
smaller k.  The outer test fold is never used for selection or fitting.

EBM keeps the exact protocol and seed derivation of script 28.  XGBoost and
the six baselines are not allowed to reuse EBM's selected features.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
from importlib import metadata as importlib_metadata
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("CATBOOST_ALLOW_WRITING_FILES", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[2]
FORMAL_DIR = ROOT / "outputs" / "revision" / "01_主模型_EBM"
ENVIRONMENT_MANIFEST = (
    ROOT / "configs" / "environment_versions_artifact_build.json"
)
FINAL_OUT_DIR = ROOT / "outputs" / "revision" / "09_八模型对比"
REQUIRED_CONTROL_DISTRIBUTIONS = ("lightgbm", "catboost")
EBM_IMPORT_PROBES = (
    "ssl",
    "numpy",
    "scipy",
    "scipy.sparse.linalg",
    "pandas",
    "sklearn",
    "sklearn.metrics",
    "sklearn.model_selection",
    "sklearn.ensemble",
    "sklearn.linear_model",
    "sklearn.svm",
    "sklearn.neural_network",
    "sklearn.calibration",
    "interpret",
    "interpret.glassbox",
    "matplotlib",
    "matplotlib.pyplot",
    "joblib",
    "fastapi",
    "pydantic",
)
MODEL_IMPORT_PROBES = {
    "XGBoost": ("xgboost",),
    "LightGBM": ("lightgbm",),
    "CatBoost": ("catboost",),
}
DISTRIBUTION_NAMES = {
    "python": None,
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit_learn": "scikit-learn",
    "scipy": "scipy",
    "xgboost": "xgboost",
    "interpret": "interpret-core",
    "matplotlib": "matplotlib",
    "joblib": "joblib",
    "fastapi": "fastapi",
    "pydantic": "pydantic",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
}
PROTOCOL_VERSION = "model_specific_k_v3_original_env"
OUT_DIR = FINAL_OUT_DIR
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
MAIN = None
CLASS_ORDER: List[str] = []
ALL_CANDIDATE_K: List[int] = []
EBM_GATE_PAYLOAD: Dict[str, Any] | None = None

# These globals are populated only after the standard-library environment gate
# has written its audit record. This lets a broken scientific stack fail
# closed without attempting any model fit.
joblib = None
matplotlib = None
plt = None
np = None
pd = None
scipy = None
sklearn = None
font_manager = None
binomtest = None
norm = None
CalibratedClassifierCV = None
RandomForestClassifier = None
LogisticRegression = None
confusion_matrix = None
f1_score = None
roc_curve = None
StratifiedKFold = None
MLPClassifier = None
Pipeline = None
StandardScaler = None
SVC = None

MODEL_ORDER = [
    "EBM",
    "XGBoost",
    "LR",
    "SVM-RBF",
    "RF",
    "LightGBM",
    "CatBoost",
    "MLP",
]
MODEL_COLORS = {
    "EBM": "#2F6B8A",
    "XGBoost": "#D4873B",
    "LR": "#4E8F68",
    "SVM-RBF": "#B4544D",
    "RF": "#7E6AA6",
    "LightGBM": "#5B82C4",
    "CatBoost": "#A8793D",
    "MLP": "#65737E",
}
RANDOM_STATE = 42
CORE_REGRESSION_FILES = [
    "nested_summary.csv",
    "holdout_summary.csv",
    "outer_fold_selected_features.csv",
]


class GateFailure(RuntimeError):
    """Raised when a formal reproducibility gate must stop the run."""


def load_main_module():
    path = ROOT / "experiment" / "scripts" / "28_ebm_nested_main.py"
    spec = importlib.util.spec_from_file_location("ebm_nested_main_shared_v2", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load shared experiment module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initialize_runtime() -> None:
    """Load the numerical stack only after the environment gate passes."""
    global joblib, matplotlib, plt, np, pd, scipy, sklearn
    global font_manager, binomtest, norm
    global CalibratedClassifierCV, RandomForestClassifier, LogisticRegression
    global confusion_matrix, f1_score, roc_curve, StratifiedKFold
    global MLPClassifier, Pipeline, StandardScaler, SVC
    global MAIN, CLASS_ORDER, ALL_CANDIDATE_K

    import joblib as joblib_module
    import matplotlib as matplotlib_module

    matplotlib_module.use("Agg")
    import matplotlib.pyplot as plt_module
    import numpy as numpy_module
    import pandas as pandas_module
    import scipy as scipy_module
    import sklearn as sklearn_module
    from matplotlib import font_manager as font_manager_module
    from scipy.stats import binomtest as binomtest_function
    from scipy.stats import norm as norm_function
    from sklearn.calibration import CalibratedClassifierCV as calibrated_class
    from sklearn.ensemble import RandomForestClassifier as random_forest_class
    from sklearn.linear_model import LogisticRegression as logistic_class
    from sklearn.metrics import confusion_matrix as confusion_matrix_function
    from sklearn.metrics import f1_score as f1_score_function
    from sklearn.metrics import roc_curve as roc_curve_function
    from sklearn.model_selection import StratifiedKFold as stratified_kfold_class
    from sklearn.neural_network import MLPClassifier as mlp_class
    from sklearn.pipeline import Pipeline as pipeline_class
    from sklearn.preprocessing import StandardScaler as standard_scaler_class
    from sklearn.svm import SVC as svc_class

    joblib = joblib_module
    matplotlib = matplotlib_module
    plt = plt_module
    np = numpy_module
    pd = pandas_module
    scipy = scipy_module
    sklearn = sklearn_module
    font_manager = font_manager_module
    binomtest = binomtest_function
    norm = norm_function
    CalibratedClassifierCV = calibrated_class
    RandomForestClassifier = random_forest_class
    LogisticRegression = logistic_class
    confusion_matrix = confusion_matrix_function
    f1_score = f1_score_function
    roc_curve = roc_curve_function
    StratifiedKFold = stratified_kfold_class
    MLPClassifier = mlp_class
    Pipeline = pipeline_class
    StandardScaler = standard_scaler_class
    SVC = svc_class

    MAIN = load_main_module()
    CLASS_ORDER = list(MAIN.CLASS_ORDER)
    ALL_CANDIDATE_K = list(MAIN.CANDIDATE_K)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODEL_ORDER)
    parser.add_argument("--output-dir", type=Path, default=FINAL_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "environment",
            "ebm-gate",
            "fit",
            "holdout",
            "analyze",
        ],
        default="all",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def configure_paths(smoke: bool, requested_output_dir: Path) -> None:
    global OUT_DIR, FIG_DIR, TABLE_DIR, CHECKPOINT_DIR
    if smoke:
        OUT_DIR = ROOT / "outputs" / "eight_model_nested_smoke"
    else:
        OUT_DIR = (
            requested_output_dir
            if requested_output_dir.is_absolute()
            else ROOT / requested_output_dir
        )
    FIG_DIR = OUT_DIR / "figures"
    TABLE_DIR = OUT_DIR / "tables"
    CHECKPOINT_DIR = OUT_DIR / "checkpoints"


def final_environment_manifest_path() -> Path:
    return OUT_DIR / "environment_versions_eight_model_final.json"


def ensure_dirs() -> None:
    for path in [OUT_DIR, FIG_DIR, TABLE_DIR, CHECKPOINT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def setup_fonts() -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_json_if_exists(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def version_tuple(value: str) -> Tuple[int, ...]:
    parts = []
    for token in str(value).split("."):
        digits = "".join(character for character in token if character.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def read_environment_manifest() -> Dict[str, str]:
    if not ENVIRONMENT_MANIFEST.is_file():
        raise GateFailure(f"Missing environment manifest: {ENVIRONMENT_MANIFEST}")
    payload = json.loads(ENVIRONMENT_MANIFEST.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise GateFailure(f"Invalid environment manifest: {ENVIRONMENT_MANIFEST}")
    return {str(key): str(value) for key, value in payload.items()}


def collect_installed_versions() -> Dict[str, str | None]:
    versions: Dict[str, str | None] = {"python": platform.python_version()}
    for key, distribution in DISTRIBUTION_NAMES.items():
        if key == "python":
            continue
        try:
            versions[key] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def runtime_context() -> Dict[str, Any]:
    path_value = os.environ.get("PATH", "")
    path_entries = [entry for entry in path_value.split(os.pathsep) if entry]
    conda_prefix = os.environ.get("CONDA_PREFIX")
    conda_library_bin = (
        str(Path(conda_prefix) / "Library" / "bin") if conda_prefix else None
    )
    normalized_entries = {
        os.path.normcase(os.path.normpath(entry)) for entry in path_entries
    }
    library_bin_on_path = bool(
        conda_library_bin
        and os.path.normcase(os.path.normpath(conda_library_bin))
        in normalized_entries
    )
    return {
        "sys_executable": sys.executable,
        "sys_prefix": sys.prefix,
        "sys_base_prefix": sys.base_prefix,
        "python_implementation": platform.python_implementation(),
        "conda_prefix": conda_prefix,
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_dll_search_modification_enable": os.environ.get(
            "CONDA_DLL_SEARCH_MODIFICATION_ENABLE"
        ),
        "conda_library_bin": conda_library_bin,
        "conda_library_bin_on_path": library_bin_on_path,
    }


def probe_imports(module_names: Sequence[str]) -> List[Dict[str, Any]]:
    results = []
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
            results.append(
                {
                    "module": module_name,
                    "ok": True,
                    "reported_version": str(
                        getattr(module, "__version__", "n/a")
                    ),
                    "module_file": str(getattr(module, "__file__", "n/a")),
                    "error_type": None,
                    "error": None,
                }
            )
        except Exception as error:
            results.append(
                {
                    "module": module_name,
                    "ok": False,
                    "reported_version": None,
                    "module_file": None,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
    return results


def required_import_probes(selected_models: Sequence[str]) -> List[str]:
    required = list(EBM_IMPORT_PROBES)
    for model_name in selected_models:
        required.extend(MODEL_IMPORT_PROBES.get(model_name, ()))
    return list(dict.fromkeys(required))


def checkpoint_phase(selected_models: Sequence[str]) -> Dict[str, Any]:
    if not selected_models:
        return {
            "status": "not_started",
            "found": 0,
            "expected": 0,
            "per_model": {},
        }
    expected_per_model = 25
    model_counts = {}
    for model_name in selected_models:
        found = sum(
            fold_checkpoint_path(model_name, repeat, fold).is_file()
            for repeat in range(1, 6)
            for fold in range(1, 6)
        )
        model_counts[model_name] = found
    expected_total = expected_per_model * len(selected_models)
    found_total = sum(model_counts.values())
    if found_total == 0:
        status = "not_started"
    elif found_total == expected_total:
        status = "complete"
    else:
        status = "in_progress"
    return {
        "status": status,
        "found": found_total,
        "expected": expected_total,
        "per_model": model_counts,
    }


def manifest_conflicts(manifest: Dict[str, str]) -> List[Dict[str, str]]:
    conflicts = []
    numpy_version = manifest.get("numpy", "")
    interpret_version = manifest.get("interpret", "")
    scipy_version = manifest.get("scipy", "")
    if (
        interpret_version == "0.4.1"
        and version_tuple(numpy_version) >= (1, 24, 0)
    ):
        conflicts.append(
            {
                "packages": "NumPy / interpret-core",
                "declared": f"NumPy {numpy_version}; interpret {interpret_version}",
                "constraint": "interpret-core 0.4.1 requires NumPy <1.24.0",
                "evidence": (
                    "Installed interpret-core metadata declares "
                    "numpy (<1.24.0,>=1.11.1); extra == 'required'."
                ),
            }
        )
    if (
        scipy_version == "1.9.1"
        and version_tuple(numpy_version) >= (1, 25, 0)
    ):
        conflicts.append(
            {
                "packages": "NumPy / SciPy",
                "declared": f"NumPy {numpy_version}; SciPy {scipy_version}",
                "constraint": (
                    "SciPy 1.9.1 metadata declares NumPy <1.25, while the "
                    "artifact manifest records NumPy 1.26.4"
                ),
                "evidence": (
                    "SciPy 1.9.1 metadata supports NumPy versions below 1.25, "
                    "while the artifact manifest records NumPy 1.26.4. Runtime "
                    "import probes determine whether this historical combination "
                    "is usable in the current environment."
                ),
            }
        )
    return conflicts


def write_environment_gate_report(payload: Dict[str, Any]) -> None:
    write_json(OUT_DIR / "environment_gate_check.json", payload)
    lines = [
        "# 原始环境闸门检查",
        "",
        f"- 状态：`{payload['status']}`",
        f"- 训练是否开始：`{payload['training_started']}`",
        f"- 外层折检查点进度：`{payload['checkpoint_progress']['found']}/"
        f"{payload['checkpoint_progress']['expected']}`",
        f"- 环境清单：`{payload['manifest_path']}`",
        f"- 清单 SHA256：`{payload['manifest_sha256']}`",
        f"- 解释器：`{payload['runtime_context']['sys_executable']}`",
        f"- sys.prefix：`{payload['runtime_context']['sys_prefix']}`",
        f"- CONDA_PREFIX：`{payload['runtime_context']['conda_prefix']}`",
        (
            "- Anaconda `Library\\\\bin` 已加入 PATH："
            f"`{payload['runtime_context']['conda_library_bin_on_path']}`"
        ),
        "",
        "## 版本核对",
        "",
        "| 项目 | 清单要求 | 当前版本 | 结果 |",
        "|---|---:|---:|---|",
    ]
    for item in payload["version_checks"]:
        current = item["installed"] if item["installed"] is not None else "未安装"
        lines.append(
            f"| {item['key']} | {item['expected']} | {current} | "
            f"{'通过' if item['match'] else '失败'} |"
        )
    lines.extend(["", "## 实际导入探测", ""])
    failed_imports = [
        item for item in payload["import_probes"] if not item["ok"]
    ]
    if failed_imports:
        lines.extend(
            f"- 失败：`{item['module']}`，"
            f"{item['error_type']}: {item['error']}"
            for item in failed_imports
        )
    else:
        lines.append("- 本阶段所需模块全部导入成功。")
    lines.extend(["", "## 依赖声明风险", ""])
    if payload["manifest_conflicts"]:
        for conflict in payload["manifest_conflicts"]:
            lines.append(
                f"- **{conflict['packages']}**：{conflict['declared']}；"
                f"{conflict['constraint']}。{conflict['evidence']}"
            )
        lines.append(
            "- 这些是依赖声明风险，不替代实际导入和 EBM 逐位复现闸门；"
            "若导入或复现失败，脚本仍会立即终止。"
        )
    else:
        lines.append("- 未发现已知版本冲突。")
    lines.extend(
        [
            "",
            "## 流程状态",
            "",
            f"- EBM 回归闸门：`{payload['ebm_gate_status']}`",
            f"- 其他七个模型：`{payload['other_models_status']}`",
            (
                "- 最终八模型环境清单："
                f"`{payload['final_environment_manifest_generated']}`"
            ),
            f"- 失败项数：`{len(payload['failures'])}`",
            "",
            "## 失败项",
            "",
        ]
    )
    if payload["failures"]:
        lines.extend(f"- {failure}" for failure in payload["failures"])
    else:
        lines.append("- 无。")
    (OUT_DIR / "environment_gate_check.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def write_environment_block_report(payload: Dict[str, Any]) -> None:
    block_payload = {
        "status": "blocked_before_training",
        "training_started": False,
        "reason": "原始环境无法按给定清单严格重建或未通过版本闸门",
        "environment_gate_check": str(OUT_DIR / "environment_gate_check.json"),
        "manifest_path": payload["manifest_path"],
        "manifest_sha256": payload["manifest_sha256"],
            "runtime_context": payload["runtime_context"],
            "import_probes": payload["import_probes"],
        "manifest_conflicts": payload["manifest_conflicts"],
        "failures": payload["failures"],
        "ebm_gate_status": "not_started",
        "other_models_status": "not_started",
        "paper_results_usable": False,
        "archive_of_invalid_run": str(
            OUT_DIR
            / "_archive"
            / "2026-12-02_invalid_interpret_0.7.8"
        ),
        "required_actions": [
            "提供可验证的原始环境镜像、conda-pack 或同版本容器。",
            (
                "或补齐当前解释器缺失的运行依赖/DLL 搜索路径，重新执行本闸门。"
            ),
            (
                "环境闸门通过后，先只运行 EBM；必须达到 25/25 折 k=60 且三个核心文件 "
                "atol=0 逐位一致。"
            ),
            (
                "EBM 闸门通过前，不得运行 XGBoost 或六个对照模型，不得生成最终八模型"
                "环境清单、图表、统计检验或论文数值。"
            ),
        ],
    }
    write_json(OUT_DIR / "00_原始环境重建阻塞报告.json", block_payload)
    lines = [
        "# 原始环境重建阻塞报告",
        "",
        "## 结论",
        "",
        "- 状态：**实验阻塞，训练未开始**。",
        "- 当前解释器未通过版本、实际导入或阶段依赖闸门。",
        "- EBM 回归闸门未执行；其他七个模型未运行。",
        "- 当前 `09_八模型对比` 中的新结果不可用于论文或投稿。",
        "- 不得声称 25/25 个外层折已复现 `k=60`。",
        "- 不得声称原始环境已经重建。",
        "",
        "## 运行时审计",
        "",
        f"- 解释器：{payload['runtime_context']['sys_executable']}。",
        f"- sys.prefix：{payload['runtime_context']['sys_prefix']}。",
        f"- CONDA_PREFIX：{payload['runtime_context']['conda_prefix']}。",
        (
            "- Anaconda `Library\\bin` 是否在 PATH："
            f"{payload['runtime_context']['conda_library_bin_on_path']}。"
        ),
        "",
        "## 依赖声明风险",
        "",
    ]
    for conflict in payload["manifest_conflicts"]:
        lines.extend(
            [
                f"### {conflict['packages']}",
                "",
                f"- 清单声明：{conflict['declared']}。",
                f"- 约束：{conflict['constraint']}。",
                f"- 证据：{conflict['evidence']}",
                "",
            ]
        )
    lines.extend(
        [
            "## 本次闸门失败项",
            "",
        ]
    )
    lines.extend(f"- {failure}" for failure in payload["failures"])
    lines.extend(
        [
            "",
            "## 已执行的封锁",
            "",
            "- 环境闸门在数据加载和任何模型拟合之前运行。",
            "- 环境不一致时脚本以非零状态退出。",
            (
                "- 旧版 `interpret 0.7.8` 环境产生的 09 结果已整体移入 "
                "`_archive/2026-12-02_invalid_interpret_0.7.8/`，不再作为当前投稿材料。"
            ),
            (
                "- `environment_versions_eight_model_final.json` 只有在 EBM 闸门"
                "完全通过后才会生成。"
            ),
            "",
            "## 解除阻塞所需材料",
            "",
            "1. 原始环境镜像、可恢复的 `conda-pack`，或能证明与主模型工件一致的完整版本快照。",
            (
                "2. 若无法提供上述环境，需要项目负责人依据原始环境实际版本记录，"
                "明确此历史版本组合是否可继续作为论文基准，再执行导入测试和 EBM 回归闸门。"
            ),
            (
                "3. 只允许在 EBM 达到 25/25 折 `k=60`，且 `nested_summary.csv`、"
                "`holdout_summary.csv`、`outer_fold_selected_features.csv` "
                "在 `atol=0` 下逐位一致后，继续其他模型。"
            ),
            "",
            "## 当前可用边界",
            "",
            (
                "主模型旧基准 `01_主模型_EBM` 仍可作为历史锁定结果引用；"
                "但它不能被本次失败的新环境重跑结果替换。"
            ),
            "本次阻塞不影响 `01` 至 `07` 的现有文件；这些目录未被改写。",
            "",
        ]
    )
    (OUT_DIR / "00_原始环境重建阻塞报告.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def run_environment_gate(
    stage: str,
    selected_models: Sequence[str],
) -> Dict[str, Any]:
    manifest = read_environment_manifest()
    installed = collect_installed_versions()
    runtime = runtime_context()
    version_checks = []
    failures = []
    for key, expected in manifest.items():
        actual = installed.get(key)
        match = actual == expected
        version_checks.append(
            {
                "key": key,
                "expected": expected,
                "installed": actual,
                "match": match,
            }
        )
        if not match:
            failures.append(
                f"{key}: expected {expected}, installed {actual or 'missing'}"
            )
    probes = probe_imports(required_import_probes(selected_models))
    for probe in probes:
        if not probe["ok"]:
            failures.append(
                f"{probe['module']}: import failed with "
                f"{probe['error_type']}: {probe['error']}"
            )
    if stage != "ebm-gate":
        for distribution in REQUIRED_CONTROL_DISTRIBUTIONS:
            model_name = {
                "lightgbm": "LightGBM",
                "catboost": "CatBoost",
            }[distribution]
            if model_name not in selected_models:
                continue
            actual = installed.get(distribution)
            if actual is None:
                failures.append(
                    f"{distribution}: required by {model_name}, "
                    "but no installed distribution version was found"
                )
    conflicts = manifest_conflicts(manifest)
    passed = not failures
    checkpoint_progress = checkpoint_phase(selected_models)
    ebm_gate_payload = read_json_if_exists(OUT_DIR / "ebm_gate_check.json")
    ebm_gate_status = (
        str(ebm_gate_payload.get("status", "unknown"))
        if ebm_gate_payload
        else "not_started"
    )
    other_model_names = [
        model_name for model_name in selected_models if model_name != "EBM"
    ]
    other_checkpoint_progress = checkpoint_phase(other_model_names)
    payload = {
        "status": "passed" if passed else "blocked",
        "training_started": checkpoint_progress["found"] > 0,
        "stage": stage,
        "models_probed": list(selected_models),
        "manifest_path": str(ENVIRONMENT_MANIFEST),
        "manifest_sha256": file_sha256(ENVIRONMENT_MANIFEST),
        "runtime_context": runtime,
        "installed_versions": installed,
        "version_checks": version_checks,
        "import_probes": probes,
        "manifest_conflicts": conflicts,
        "failures": failures,
        "checkpoint_progress": checkpoint_progress,
        "ebm_gate_status": ebm_gate_status,
        "other_models_status": other_checkpoint_progress["status"],
        "final_environment_manifest_generated": (
            final_environment_manifest_path().is_file()
        ),
        "final_environment_manifest_path": str(
            final_environment_manifest_path()
        ),
    }
    write_environment_gate_report(payload)
    if not passed:
        write_environment_block_report(payload)
        raise GateFailure(
            "Environment gate failed; no data loading or model training was started."
        )
    return payload


def slug(model_name: str) -> str:
    return model_name.lower().replace("-", "_").replace(" ", "_")


def outer_seed(repeat: int) -> int:
    return RANDOM_STATE + repeat * 101


def outer_model_seed(repeat: int, fold: int) -> int:
    return outer_seed(repeat) + fold


def inner_split_seed(repeat: int, fold: int) -> int:
    return outer_seed(repeat) + fold * 17


def inner_model_seed(repeat: int, fold: int, inner_fold: int) -> int:
    return inner_split_seed(repeat, fold) + inner_fold


def fold_checkpoint_path(model_name: str, repeat: int, fold: int) -> Path:
    return (
        CHECKPOINT_DIR
        / "outer_folds"
        / slug(model_name)
        / f"repeat_{repeat:02d}"
        / f"fold_{fold:02d}.joblib"
    )


def holdout_checkpoint_path(model_name: str) -> Path:
    return CHECKPOINT_DIR / "holdout" / f"{slug(model_name)}.joblib"


def array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def build_model(model_name: str, seed: int, inner: bool, threads: int):
    if model_name == "EBM":
        return MAIN.ebm_model(seed=seed, inner=inner)
    if model_name == "XGBoost":
        model = MAIN.xgb_model(seed=seed)
        model.set_params(n_jobs=threads)
        return model
    if model_name == "LR":
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        )
    if model_name == "SVM-RBF":
        svc = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "svc",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        return CalibratedClassifierCV(
            svc,
            method="sigmoid",
            cv=3,
            ensemble=False,
        )
    if model_name == "RF":
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=1,
            class_weight=None,
            random_state=seed,
            n_jobs=threads,
        )
    if model_name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.1,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=20,
            random_state=seed,
            n_jobs=threads,
            verbosity=-1,
        )
    if model_name == "CatBoost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=500,
            learning_rate=0.1,
            depth=6,
            l2_leaf_reg=3.0,
            loss_function="MultiClass",
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=threads,
        )
    if model_name == "MLP":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        alpha=1e-4,
                        max_iter=1000,
                        early_stopping=True,
                        n_iter_no_change=20,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model: {model_name}")


def balanced_oversample_indices(y: np.ndarray, seed: int) -> np.ndarray:
    """Match inverse-frequency class weighting when sample weights are absent.

    scikit-learn 1.0.2's MLPClassifier.fit does not accept sample_weight.
    Repeating each class to the same total count gives every class equal total
    objective weight, which is the inverse-frequency weighting target up to a
    common scale. The shuffle makes the repeated rows seed-deterministic.
    """
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("MLP category balancing requires at least two classes")
    class_indices = [np.flatnonzero(y == label) for label in classes]
    target_count = max(len(indices) for indices in class_indices)
    sampled_parts = []
    for indices in class_indices:
        repeats, remainder = divmod(target_count, len(indices))
        sampled_parts.append(np.tile(indices, repeats))
        if remainder:
            sampled_parts.append(indices[:remainder])
    sampled = np.concatenate(sampled_parts).astype(np.int64, copy=False)
    np.random.RandomState(seed).shuffle(sampled)
    return sampled


def fit_model(model_name: str, model: Any, X: np.ndarray, y: np.ndarray) -> Any:
    weights = MAIN.balanced_weights(y)
    if model_name == "SVM-RBF":
        model.fit(X, y)
    elif model_name == "MLP":
        seed = int(model.named_steps["mlp"].random_state)
        sampled = balanced_oversample_indices(y, seed=seed)
        model.fit(X[sampled], y[sampled])
    else:
        model.fit(X, y, sample_weight=weights)
    return model


def load_context() -> Dict[str, Any]:
    (
        train_df,
        X,
        y,
        user_ids,
        feature_names,
        holdout_df,
        X_holdout,
        y_holdout,
        holdout_ids,
    ) = MAIN.load_inputs()
    return {
        "train_df": train_df,
        "X": X,
        "y": y,
        "user_ids": user_ids.astype(str),
        "feature_names": feature_names,
        "holdout_df": holdout_df,
        "X_holdout": X_holdout,
        "y_holdout": y_holdout,
        "holdout_ids": holdout_ids.astype(str),
    }


def build_split_audit(
    context: Dict[str, Any],
    repeats: int,
    outer_folds: int,
    inner_folds: int,
) -> Tuple[Dict[Tuple[int, int], Dict[str, Any]], Dict[str, Any]]:
    X = context["X"]
    y = context["y"]
    user_ids = context["user_ids"]
    folds: Dict[Tuple[int, int], Dict[str, Any]] = {}
    outer_rows: List[Dict[str, Any]] = []
    inner_rows: List[Dict[str, Any]] = []
    split_assertion_rows: List[Dict[str, Any]] = []
    split_assertions_passed = True
    manifest: Dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "outer_split_seed": "42 + repeat * 101",
        "inner_split_seed": "outer_split_seed + outer_fold * 17",
        "inner_model_seed": "inner_split_seed + inner_fold",
        "outer_model_seed": "outer_split_seed + outer_fold",
        "outer_folds": outer_folds,
        "inner_folds": inner_folds,
        "repeats": repeats,
        "fold_hashes": {},
        "script28_outer_split_assertions": {},
    }
    for repeat in range(1, repeats + 1):
        splitter = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=outer_seed(repeat),
        )
        script28_splitter = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=RANDOM_STATE + repeat * 101,
        )
        script28_splits = list(script28_splitter.split(X, y))
        for fold, (train_idx, test_idx) in enumerate(
            splitter.split(X, y),
            start=1,
        ):
            reference_train_idx, reference_test_idx = script28_splits[fold - 1]
            train_indices_equal = bool(
                np.array_equal(train_idx, reference_train_idx)
            )
            test_indices_equal = bool(
                np.array_equal(test_idx, reference_test_idx)
            )
            train_ids_equal = bool(
                np.array_equal(
                    user_ids[train_idx],
                    user_ids[reference_train_idx],
                )
            )
            test_ids_equal = bool(
                np.array_equal(
                    user_ids[test_idx],
                    user_ids[reference_test_idx],
                )
            )
            overlap = np.intersect1d(train_idx, test_idx)
            union_indices = np.sort(np.concatenate([train_idx, test_idx]))
            coverage_complete = bool(
                np.array_equal(union_indices, np.arange(len(user_ids)))
            )
            fold_assertion_passed = all(
                [
                    train_indices_equal,
                    test_indices_equal,
                    train_ids_equal,
                    test_ids_equal,
                    len(overlap) == 0,
                    coverage_complete,
                ]
            )
            split_assertions_passed &= fold_assertion_passed
            split_assertion_rows.append(
                {
                    "repeat": repeat,
                    "outer_fold": fold,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "train_indices_equal_script28": train_indices_equal,
                    "test_indices_equal_script28": test_indices_equal,
                    "train_user_ids_equal_script28": train_ids_equal,
                    "test_user_ids_equal_script28": test_ids_equal,
                    "n_train_test_overlap": int(len(overlap)),
                    "union_covers_all_development_ids": coverage_complete,
                    "outer_hash": array_digest(train_idx, test_idx),
                    "script28_outer_hash": array_digest(
                        reference_train_idx,
                        reference_test_idx,
                    ),
                    "passed": fold_assertion_passed,
                }
            )
            manifest["script28_outer_split_assertions"][
                f"repeat_{repeat}_fold_{fold}"
            ] = fold_assertion_passed
            inner_splitter = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=inner_split_seed(repeat, fold),
            )
            inner_fold_info = []
            for inner_fold, (inner_train, inner_valid) in enumerate(
                inner_splitter.split(X[train_idx], y[train_idx]),
                start=1,
            ):
                inner_fold_info.append(
                    {
                        "inner_fold": inner_fold,
                        "inner_train_idx": inner_train,
                        "inner_valid_idx": inner_valid,
                        "inner_model_seed": inner_model_seed(
                            repeat,
                            fold,
                            inner_fold,
                        ),
                    }
                )
                for relative_idx in inner_train:
                    dataset_idx = int(train_idx[relative_idx])
                    inner_rows.append(
                        {
                            "repeat": repeat,
                            "outer_fold": fold,
                            "inner_fold": inner_fold,
                            "partition": "train",
                            "user_id": user_ids[dataset_idx],
                        }
                    )
                for relative_idx in inner_valid:
                    dataset_idx = int(train_idx[relative_idx])
                    inner_rows.append(
                        {
                            "repeat": repeat,
                            "outer_fold": fold,
                            "inner_fold": inner_fold,
                            "partition": "valid",
                            "user_id": user_ids[dataset_idx],
                        }
                    )
            outer_hash = array_digest(train_idx, test_idx)
            inner_hash = array_digest(
                *[
                    np.concatenate(
                        [
                            info["inner_train_idx"],
                            info["inner_valid_idx"],
                        ]
                    )
                    for info in inner_fold_info
                ]
            )
            folds[(repeat, fold)] = {
                "repeat": repeat,
                "fold": fold,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "inner_folds": inner_fold_info,
                "outer_model_seed": outer_model_seed(repeat, fold),
                "inner_split_seed": inner_split_seed(repeat, fold),
                "outer_hash": outer_hash,
                "inner_hash": inner_hash,
            }
            manifest["fold_hashes"][f"repeat_{repeat}_fold_{fold}"] = {
                "outer": outer_hash,
                "inner": inner_hash,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
            }
            for dataset_idx in train_idx:
                outer_rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": fold,
                        "partition": "train",
                        "user_id": user_ids[dataset_idx],
                    }
                )
            for dataset_idx in test_idx:
                outer_rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": fold,
                        "partition": "test",
                        "user_id": user_ids[dataset_idx],
                    }
                )
    write_csv(OUT_DIR / "outer_fold_assignments.csv", pd.DataFrame(outer_rows))
    write_csv(OUT_DIR / "inner_fold_assignments.csv", pd.DataFrame(inner_rows))
    write_csv(
        OUT_DIR / "outer_split_assertions.csv",
        pd.DataFrame(split_assertion_rows),
    )
    manifest["script28_outer_split_assertions_all_passed"] = bool(
        split_assertions_passed
    )
    write_json(OUT_DIR / "split_manifest.json", manifest)
    write_json(
        OUT_DIR / "outer_split_assertions.json",
        {
            "status": "passed" if split_assertions_passed else "failed",
            "n_folds_checked": len(split_assertion_rows),
            "all_passed": bool(split_assertions_passed),
            "assertions": split_assertion_rows,
        },
    )
    if not split_assertions_passed:
        raise GateFailure(
            "At least one outer fold does not match script 28 patient IDs "
            "or violates disjoint/complete coverage requirements."
        )
    return folds, manifest


def checkpoint_signature(
    model_name: str,
    fold_info: Dict[str, Any],
    candidate_k: Sequence[int],
    inner_folds: int,
) -> Dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "model": model_name,
        "repeat": int(fold_info["repeat"]),
        "fold": int(fold_info["fold"]),
        "candidate_k": list(candidate_k),
        "inner_folds": inner_folds,
        "outer_model_seed": int(fold_info["outer_model_seed"]),
        "inner_split_seed": int(fold_info["inner_split_seed"]),
        "outer_hash": fold_info["outer_hash"],
        "inner_hash": fold_info["inner_hash"],
    }


def run_model_folds(
    context: Dict[str, Any],
    folds: Dict[Tuple[int, int], Dict[str, Any]],
    model_name: str,
    candidate_k: Sequence[int],
    inner_folds: int,
    resume: bool,
    threads: int,
) -> None:
    X = context["X"]
    y = context["y"]
    user_ids = context["user_ids"]
    feature_names = context["feature_names"]
    for (repeat, fold), fold_info in sorted(folds.items()):
        ckpt = fold_checkpoint_path(model_name, repeat, fold)
        signature = checkpoint_signature(
            model_name,
            fold_info,
            candidate_k,
            inner_folds,
        )
        if resume and ckpt.is_file():
            payload = joblib.load(ckpt)
            if payload.get("signature") != signature:
                raise RuntimeError(
                    f"Checkpoint protocol mismatch: {ckpt}. "
                    "Use a new output directory or --no-resume."
                )
            print(
                f"[resume] {model_name} repeat={repeat} fold={fold} "
                f"k={payload['chosen_k']}",
                flush=True,
            )
            continue

        start = time.time()
        train_idx = np.asarray(fold_info["train_idx"], dtype=int)
        test_idx = np.asarray(fold_info["test_idx"], dtype=int)
        X_outer_train = X[train_idx]
        y_outer_train = y[train_idx]
        score_rows = []
        scores_by_k = {int(k): [] for k in candidate_k}

        for inner_info in fold_info["inner_folds"]:
            inner_train_idx = np.asarray(inner_info["inner_train_idx"], dtype=int)
            inner_valid_idx = np.asarray(inner_info["inner_valid_idx"], dtype=int)
            X_inner_train = X_outer_train[inner_train_idx]
            y_inner_train = y_outer_train[inner_train_idx]
            X_inner_valid = X_outer_train[inner_valid_idx]
            y_inner_valid = y_outer_train[inner_valid_idx]
            ranked = MAIN.rank_features_chi2(X_inner_train, y_inner_train)
            for k in candidate_k:
                selected = ranked[: int(k)]
                estimator = build_model(
                    model_name,
                    seed=int(inner_info["inner_model_seed"]),
                    inner=True,
                    threads=threads,
                )
                fit_model(
                    model_name,
                    estimator,
                    X_inner_train[:, selected],
                    y_inner_train,
                )
                proba = MAIN.ordered_proba(
                    estimator,
                    X_inner_valid[:, selected],
                )
                macro_f1 = float(
                    f1_score(
                        y_inner_valid,
                        np.argmax(proba, axis=1),
                        average="macro",
                        labels=list(range(len(CLASS_ORDER))),
                        zero_division=0,
                    )
                )
                scores_by_k[int(k)].append(macro_f1)
                score_rows.append(
                    {
                        "model": model_name,
                        "repeat": repeat,
                        "outer_fold": fold,
                        "inner_fold": int(inner_info["inner_fold"]),
                        "inner_model_seed": int(inner_info["inner_model_seed"]),
                        "k": int(k),
                        "macro_f1": macro_f1,
                    }
                )
            print(
                f"[inner] {model_name} repeat={repeat} fold={fold} "
                f"inner={inner_info['inner_fold']}",
                flush=True,
            )

        means = {
            int(k): float(np.mean(scores_by_k[int(k)]))
            for k in candidate_k
        }
        chosen_k = int(
            max(candidate_k, key=lambda k: (means[int(k)], -int(k)))
        )
        ranked_outer = MAIN.rank_features_chi2(X_outer_train, y_outer_train)
        selected_indices = ranked_outer[:chosen_k]
        selected_features = [
            feature_names[int(idx)] for idx in selected_indices
        ]
        estimator = build_model(
            model_name,
            seed=int(fold_info["outer_model_seed"]),
            inner=False,
            threads=threads,
        )
        fit_model(
            model_name,
            estimator,
            X_outer_train[:, selected_indices],
            y_outer_train,
        )
        proba = MAIN.ordered_proba(
            estimator,
            X[test_idx][:, selected_indices],
        )
        payload = {
            "signature": signature,
            "model": model_name,
            "repeat": repeat,
            "outer_fold": fold,
            "chosen_k": chosen_k,
            "candidate_mean_macro_f1": means,
            "inner_scores": score_rows,
            "selected_indices": np.asarray(selected_indices, dtype=int),
            "selected_features": selected_features,
            "train_user_ids": user_ids[train_idx].tolist(),
            "test_user_ids": user_ids[test_idx].tolist(),
            "y_true": y[test_idx].astype(int).tolist(),
            "proba": np.asarray(proba, dtype=float),
            "elapsed_seconds": float(time.time() - start),
        }
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, ckpt)
        print(
            f"[done] {model_name} repeat={repeat} fold={fold} "
            f"k={chosen_k} time={payload['elapsed_seconds']:.1f}s",
            flush=True,
        )


def validate_checkpoint_coverage(
    selected_models: Sequence[str],
    folds: Dict[Tuple[int, int], Dict[str, Any]],
) -> List[str]:
    missing = []
    for model_name in selected_models:
        for repeat, fold in sorted(folds):
            path = fold_checkpoint_path(model_name, repeat, fold)
            if not path.is_file():
                missing.append(str(path))
    return missing


def collect_oof(
    context: Dict[str, Any],
    folds: Dict[Tuple[int, int], Dict[str, Any]],
    selected_models: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_rows = []
    fold_metric_rows = []
    inner_rows = []
    selection_rows = []
    for model_name in selected_models:
        for (repeat, fold), fold_info in sorted(folds.items()):
            payload = joblib.load(fold_checkpoint_path(model_name, repeat, fold))
            chosen_k = int(payload["chosen_k"])
            test_idx = np.asarray(fold_info["test_idx"], dtype=int)
            proba = np.asarray(payload["proba"], dtype=float)
            metrics = MAIN.metric_record(context["y"][test_idx], proba)
            fold_metric_rows.append(
                {
                    "model": model_name,
                    "repeat": repeat,
                    "outer_fold": fold,
                    "k": chosen_k,
                    "n_test": len(test_idx),
                    "outer_model_seed": int(fold_info["outer_model_seed"]),
                    **metrics,
                }
            )
            y_pred = np.argmax(proba, axis=1)
            for row_idx, dataset_idx in enumerate(test_idx):
                row = {
                    "model": model_name,
                    "repeat": repeat,
                    "outer_fold": fold,
                    "k": chosen_k,
                    "user_id": context["user_ids"][dataset_idx],
                    "y_true": int(context["y"][dataset_idx]),
                    "y_true_label": CLASS_ORDER[int(context["y"][dataset_idx])],
                    "y_pred": int(y_pred[row_idx]),
                    "y_pred_label": CLASS_ORDER[int(y_pred[row_idx])],
                    "correct": bool(
                        y_pred[row_idx] == context["y"][dataset_idx]
                    ),
                    "selected_feature_count": chosen_k,
                }
                for class_idx, cls in enumerate(CLASS_ORDER):
                    row[f"prob_{cls}"] = float(proba[row_idx, class_idx])
                prediction_rows.append(row)
            inner_rows.extend(payload["inner_scores"])
            for rank, feature in enumerate(payload["selected_features"], start=1):
                selection_rows.append(
                    {
                        "model": model_name,
                        "repeat": repeat,
                        "outer_fold": fold,
                        "k": chosen_k,
                        "rank": rank,
                        "feature": feature,
                    }
                )

    predictions = pd.DataFrame(prediction_rows)
    predictions["model"] = pd.Categorical(
        predictions["model"],
        categories=list(selected_models),
        ordered=True,
    )
    predictions = predictions.sort_values(
        ["model", "repeat", "outer_fold", "user_id"]
    ).reset_index(drop=True)
    predictions["model"] = predictions["model"].astype(str)
    return (
        predictions,
        pd.DataFrame(fold_metric_rows),
        pd.DataFrame(inner_rows),
        pd.DataFrame(selection_rows),
    )


def build_k_tables(
    inner_scores: pd.DataFrame,
    selections: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_summary = (
        inner_scores.groupby(
            ["model", "repeat", "outer_fold", "k"],
            as_index=False,
        )
        .agg(
            inner_mean_macro_f1=("macro_f1", "mean"),
            inner_sd_macro_f1=("macro_f1", "std"),
            n_inner_folds=("macro_f1", "size"),
        )
    )
    chosen_keys = (
        selections.groupby(
            ["model", "repeat", "outer_fold"],
            as_index=False,
        )
        .agg(chosen_k=("k", "first"))
    )
    candidate_table = candidate_summary.merge(
        chosen_keys,
        on=["model", "repeat", "outer_fold"],
        how="left",
        validate="many_to_one",
    )
    candidate_table["rank_within_fold"] = (
        candidate_table.groupby(["model", "repeat", "outer_fold"])[
            "inner_mean_macro_f1"
        ]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    candidate_table["is_selected"] = (
        candidate_table["k"] == candidate_table["chosen_k"]
    )
    candidate_table = candidate_table.sort_values(
        ["model", "repeat", "outer_fold", "k"]
    ).reset_index(drop=True)

    fold_table = chosen_keys.merge(
        candidate_summary,
        left_on=["model", "repeat", "outer_fold", "chosen_k"],
        right_on=["model", "repeat", "outer_fold", "k"],
        how="left",
        validate="one_to_one",
    )
    chosen_rank = (
        candidate_table.loc[
            candidate_table["is_selected"],
            ["model", "repeat", "outer_fold", "rank_within_fold"],
        ]
        .copy()
        .rename(columns={"rank_within_fold": "rank_of_chosen_k"})
    )
    fold_table = fold_table.merge(
        chosen_rank,
        on=["model", "repeat", "outer_fold"],
        how="left",
        validate="one_to_one",
    )
    assert len(fold_table) == len(chosen_keys)
    assert not fold_table.duplicated(
        ["model", "repeat", "outer_fold"]
    ).any()
    assert fold_table["inner_mean_macro_f1"].notna().all()
    fold_table = fold_table[
        [
            "model",
            "repeat",
            "outer_fold",
            "chosen_k",
            "inner_mean_macro_f1",
            "inner_sd_macro_f1",
            "n_inner_folds",
            "rank_of_chosen_k",
        ]
    ].sort_values(["model", "repeat", "outer_fold"]).reset_index(drop=True)

    distribution = (
        chosen_keys.groupby(["model", "chosen_k"], as_index=False)
        .size()
        .rename(columns={"size": "n_outer_folds"})
    )
    total_folds = (
        chosen_keys.groupby("model", as_index=False)
        .size()
        .rename(columns={"size": "n_total"})
    )
    distribution = distribution.merge(
        total_folds,
        on="model",
        how="left",
        validate="many_to_one",
    )
    distribution["frequency"] = (
        distribution["n_outer_folds"] / distribution["n_total"]
    )
    distribution = distribution.sort_values(
        ["model", "chosen_k"]
    ).reset_index(drop=True)

    by_repeat = (
        chosen_keys.groupby(
            ["model", "repeat", "chosen_k"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "n_outer_folds"})
    )
    by_repeat["frequency_within_repeat"] = (
        by_repeat["n_outer_folds"]
        / by_repeat.groupby(["model", "repeat"])["n_outer_folds"].transform("sum")
    )
    return fold_table, candidate_table, distribution, by_repeat


def choose_holdout_k(selections: pd.DataFrame, model_name: str) -> int:
    fold_selections = (
        selections.loc[
            selections["model"] == model_name,
            ["repeat", "outer_fold", "k"],
        ]
        .drop_duplicates()
        .copy()
    )
    fold_selections["k"] = fold_selections["k"].astype(int)
    if fold_selections.duplicated(["repeat", "outer_fold"]).any():
        raise ValueError(
            f"{model_name} has multiple selected k values within an outer fold"
        )
    if fold_selections.empty:
        raise ValueError(f"No outer-fold selections found for {model_name}")
    values = fold_selections["k"].value_counts()
    maximum = int(values.max())
    tied = [int(k) for k, count in values.items() if int(count) == maximum]
    return int(min(tied))


def run_holdout_models(
    context: Dict[str, Any],
    selections: pd.DataFrame,
    selected_models: Sequence[str],
    candidate_k: Sequence[int],
    resume: bool,
    threads: int,
) -> pd.DataFrame:
    X = context["X"]
    y = context["y"]
    feature_names = context["feature_names"]
    ranked_full = MAIN.rank_features_chi2(X, y)
    rows = []
    for model_name in selected_models:
        chosen_k = choose_holdout_k(selections, model_name)
        selected_indices = ranked_full[:chosen_k]
        selected_features = [
            feature_names[int(idx)] for idx in selected_indices
        ]
        signature = {
            "protocol_version": f"{PROTOCOL_VERSION}_holdout",
            "model": model_name,
            "k": chosen_k,
            "selected_features": selected_features,
            "candidate_k": list(candidate_k),
            "model_seed": RANDOM_STATE,
        }
        ckpt = holdout_checkpoint_path(model_name)
        if resume and ckpt.is_file():
            payload = joblib.load(ckpt)
            if payload.get("signature") != signature:
                raise RuntimeError(f"Holdout checkpoint mismatch: {ckpt}")
            print(f"[resume] holdout {model_name} k={chosen_k}", flush=True)
        else:
            start = time.time()
            estimator = build_model(
                model_name,
                seed=RANDOM_STATE,
                inner=False,
                threads=threads,
            )
            fit_model(
                model_name,
                estimator,
                X[:, selected_indices],
                y,
            )
            proba = MAIN.ordered_proba(
                estimator,
                context["X_holdout"][:, selected_indices],
            )
            payload = {
                "signature": signature,
                "model": model_name,
                "k": chosen_k,
                "selected_features": selected_features,
                "holdout_user_ids": context["holdout_ids"].tolist(),
                "y_true": context["y_holdout"].astype(int).tolist(),
                "proba": np.asarray(proba, dtype=float),
                "elapsed_seconds": float(time.time() - start),
            }
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(payload, ckpt)
            print(
                f"[done] holdout {model_name} k={chosen_k} "
                f"time={payload['elapsed_seconds']:.1f}s",
                flush=True,
            )

        proba = np.asarray(payload["proba"], dtype=float)
        y_pred = np.argmax(proba, axis=1)
        for row_idx, user_id in enumerate(context["holdout_ids"]):
            row = {
                "model": model_name,
                "repeat": 1,
                "outer_fold": 0,
                "k": chosen_k,
                "user_id": user_id,
                "y_true": int(context["y_holdout"][row_idx]),
                "y_true_label": CLASS_ORDER[
                    int(context["y_holdout"][row_idx])
                ],
                "y_pred": int(y_pred[row_idx]),
                "y_pred_label": CLASS_ORDER[int(y_pred[row_idx])],
                "correct": bool(
                    y_pred[row_idx] == context["y_holdout"][row_idx]
                ),
                "selected_feature_count": chosen_k,
            }
            for class_idx, cls in enumerate(CLASS_ORDER):
                row[f"prob_{cls}"] = float(proba[row_idx, class_idx])
            rows.append(row)
    return pd.DataFrame(rows)


def extract_arrays(
    predictions: pd.DataFrame,
    model_name: str,
    repeat: int | None = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    subset = predictions[predictions["model"] == model_name].copy()
    if repeat is not None:
        subset = subset[subset["repeat"] == repeat]
    subset = subset.sort_values("user_id").reset_index(drop=True)
    return (
        subset["user_id"].astype(str).to_numpy(),
        subset["y_true"].to_numpy(dtype=int),
        subset["y_pred"].to_numpy(dtype=int),
        subset[[f"prob_{cls}" for cls in CLASS_ORDER]].to_numpy(dtype=float),
        subset["k"].to_numpy(dtype=int),
    )


def summarize_predictions(
    predictions: pd.DataFrame,
    selected_models: Sequence[str],
    repeats: int,
    n_boot: int,
    is_holdout: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    repeat_rows = []
    class_rows = []
    ci_rows = []
    working = predictions.copy()
    if is_holdout:
        working["repeat"] = 1
        working["outer_fold"] = 0
    for model_name in selected_models:
        repeat_metrics = []
        for repeat in range(1, repeats + 1):
            _, y_true, _, proba, _ = extract_arrays(
                working,
                model_name,
                repeat=None if is_holdout else repeat,
            )
            metrics = MAIN.metric_record(y_true, proba)
            repeat_metrics.append(metrics)
            repeat_rows.append(
                {
                    "dataset": "holdout" if is_holdout else "nested_oof",
                    "model": model_name,
                    "repeat": repeat,
                    "n": len(y_true),
                    **metrics,
                }
            )
        repeat_frame = pd.DataFrame(repeat_metrics)
        summary = {
            "dataset": "holdout" if is_holdout else "nested_oof_repeats",
            "model": model_name,
            "n_repeats": repeats,
        }
        for metric in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "macro_auc",
        ]:
            values = repeat_frame[metric].to_numpy(dtype=float)
            # Match the original 28-script aggregation exactly. In particular,
            # a single holdout run must retain an undefined SD (blank in CSV),
            # rather than being rewritten as 0.0.
            summary[f"{metric}_mean"] = float(np.nanmean(values))
            summary[f"{metric}_sd"] = float(
                np.nanstd(values, ddof=1)
                if len(values) > 1
                else np.nan
            )
            lo, hi = (
                np.nanpercentile(values, [2.5, 97.5])
                if len(values) > 1
                else (values[0], values[0])
            )
            summary[f"{metric}_ci_low"] = float(lo)
            summary[f"{metric}_ci_high"] = float(hi)
            ci_rows.append(
                {
                    "dataset": "holdout" if is_holdout else "repeat_distribution",
                    "model": model_name,
                    "metric": metric,
                    "syndrome": "",
                    "estimate": float(np.nanmean(values)),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "method": (
                        "single same-source holdout"
                        if is_holdout
                        else "percentile across repeated outer CV"
                    ),
                    "n_resamples": repeats if not is_holdout else 1,
                }
            )
        summary_rows.append(summary)

        _, y_true, _, proba, _ = extract_arrays(
            working,
            model_name,
            repeat=None if is_holdout else 1,
        )
        boot_metrics, boot_classes = MAIN.bootstrap_metrics_and_classes(
            y_true,
            proba,
            n_boot,
        )
        for row in boot_metrics.itertuples(index=False):
            ci_rows.append(
                {
                    "dataset": "holdout" if is_holdout else "nested_oof_repeat1",
                    "model": model_name,
                    "metric": row.metric,
                    "syndrome": "",
                    "estimate": row.estimate,
                    "ci_low": row.ci_low,
                    "ci_high": row.ci_high,
                    "method": "patient-level bootstrap",
                    "n_resamples": row.n_bootstrap,
                }
            )
        for row in boot_classes.itertuples(index=False):
            class_record = {
                "dataset": "holdout" if is_holdout else "nested_oof_repeat1",
                "model": model_name,
                "syndrome": row.syndrome,
                "support": int(row.support),
                "precision": row.precision,
                "precision_ci_low": row.precision_ci_low,
                "precision_ci_high": row.precision_ci_high,
                "recall": row.recall,
                "recall_ci_low": row.recall_ci_low,
                "recall_ci_high": row.recall_ci_high,
                "f1": row.f1,
                "f1_ci_low": row.f1_ci_low,
                "f1_ci_high": row.f1_ci_high,
            }
            class_rows.append(class_record)
            ci_rows.append(
                {
                    "dataset": class_record["dataset"],
                    "model": model_name,
                    "metric": "f1",
                    "syndrome": row.syndrome,
                    "estimate": row.f1,
                    "ci_low": row.f1_ci_low,
                    "ci_high": row.f1_ci_high,
                    "method": "patient-level bootstrap",
                    "n_resamples": n_boot,
                }
            )
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(repeat_rows),
        pd.DataFrame(class_rows),
        pd.DataFrame(ci_rows),
    )


def holm_adjust(values: Sequence[float]) -> np.ndarray:
    p_values = np.asarray(values, dtype=float)
    finite = np.isfinite(p_values)
    adjusted = np.full_like(p_values, np.nan, dtype=float)
    if not finite.any():
        return adjusted
    indices = np.flatnonzero(finite)
    order = indices[np.argsort(p_values[indices], kind="mergesort")]
    running = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def exact_mcnemar(
    reference_pred: np.ndarray,
    comparison_pred: np.ndarray,
    y_true: np.ndarray,
) -> Tuple[int, int, float]:
    reference_correct = reference_pred == y_true
    comparison_correct = comparison_pred == y_true
    reference_only = int(np.sum(reference_correct & ~comparison_correct))
    comparison_only = int(np.sum(~reference_correct & comparison_correct))
    total = reference_only + comparison_only
    p_value = (
        1.0
        if total == 0
        else float(
            binomtest(
                min(reference_only, comparison_only),
                total,
                0.5,
                alternative="two-sided",
            ).pvalue
        )
    )
    return reference_only, comparison_only, p_value


def paired_macro_f1_test(
    y_true: np.ndarray,
    reference_pred: np.ndarray,
    comparison_pred: np.ndarray,
    n_boot: int,
    n_permutations: int,
) -> Dict[str, float]:
    def macro_f1(
        prediction: np.ndarray,
        indices: np.ndarray | None = None,
    ) -> float:
        if indices is None:
            return float(
                f1_score(
                    y_true,
                    prediction,
                    average="macro",
                    labels=list(range(len(CLASS_ORDER))),
                    zero_division=0,
                )
            )
        return float(
            f1_score(
                y_true[indices],
                prediction[indices],
                average="macro",
                labels=list(range(len(CLASS_ORDER))),
                zero_division=0,
            )
        )

    observed = macro_f1(comparison_pred) - macro_f1(reference_pred)
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    boot_values = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = rng.integers(0, n, size=n)
        boot_values[index] = (
            macro_f1(comparison_pred, sample)
            - macro_f1(reference_pred, sample)
        )
    ci_low, ci_high = np.percentile(boot_values, [2.5, 97.5])
    permutation_values = np.empty(n_permutations, dtype=float)
    for index in range(n_permutations):
        swap = rng.random(n) < 0.5
        perm_reference = np.where(swap, comparison_pred, reference_pred)
        perm_comparison = np.where(swap, reference_pred, comparison_pred)
        permutation_values[index] = (
            macro_f1(perm_comparison) - macro_f1(perm_reference)
        )
    p_value = float(
        (1 + np.sum(np.abs(permutation_values) >= abs(observed)))
        / (n_permutations + 1)
    )
    return {
        "macro_f1_reference": macro_f1(reference_pred),
        "macro_f1_comparison": macro_f1(comparison_pred),
        "delta_macro_f1_comparison_minus_reference": float(observed),
        "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high),
        "p_paired_permutation": p_value,
        "n_bootstrap": n_boot,
        "n_permutations": n_permutations,
    }


def build_statistics(
    predictions: pd.DataFrame,
    selected_models: Sequence[str],
    dataset_name: str,
    repeat: int | None,
    n_boot: int,
    n_permutations: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reference_ids, y_true, reference_pred, reference_proba, _ = extract_arrays(
        predictions,
        "EBM",
        repeat=repeat,
    )
    mcnemar_rows = []
    delta_rows = []
    delong_rows = []
    for model_name in selected_models:
        if model_name == "EBM":
            continue
        ids, y_compare, comparison_pred, comparison_proba, _ = extract_arrays(
            predictions,
            model_name,
            repeat=repeat,
        )
        if not np.array_equal(reference_ids, ids):
            raise RuntimeError(f"Patient order does not align for {model_name}")
        if not np.array_equal(y_true, y_compare):
            raise RuntimeError(f"Labels do not align for {model_name}")
        reference_only, comparison_only, mcnemar_p = exact_mcnemar(
            reference_pred,
            comparison_pred,
            y_true,
        )
        mcnemar_rows.append(
            {
                "dataset": dataset_name,
                "reference_model": "EBM",
                "comparison_model": model_name,
                "n": len(y_true),
                "accuracy_reference": float(np.mean(reference_pred == y_true)),
                "accuracy_comparison": float(
                    np.mean(comparison_pred == y_true)
                ),
                "delta_accuracy_comparison_minus_reference": float(
                    np.mean(comparison_pred == y_true)
                    - np.mean(reference_pred == y_true)
                ),
                "reference_only_correct": reference_only,
                "comparison_only_correct": comparison_only,
                "p_value_exact": mcnemar_p,
            }
        )
        delta_rows.append(
            {
                "dataset": dataset_name,
                "reference_model": "EBM",
                "comparison_model": model_name,
                **paired_macro_f1_test(
                    y_true,
                    reference_pred,
                    comparison_pred,
                    n_boot,
                    n_permutations,
                ),
            }
        )
        for class_idx, cls in enumerate(CLASS_ORDER):
            binary = (y_true == class_idx).astype(int)
            (
                n_pos,
                n_neg,
                a_reference,
                b_reference,
                auc_reference,
            ) = MAIN.compute_auc_components(
                binary,
                reference_proba[:, class_idx],
            )
            (
                _,
                _,
                a_comparison,
                b_comparison,
                auc_comparison,
            ) = MAIN.compute_auc_components(
                binary,
                comparison_proba[:, class_idx],
            )
            z_value, p_value, test_note = MAIN.delong_pair(
                n_pos,
                n_neg,
                a_reference,
                b_reference,
                auc_reference,
                a_comparison,
                b_comparison,
                auc_comparison,
                return_boundary_note=True,
            )
            delong_rows.append(
                {
                    "dataset": dataset_name,
                    "syndrome": cls,
                    "reference_model": "EBM",
                    "comparison_model": model_name,
                    "auc_reference": auc_reference,
                    "auc_comparison": auc_comparison,
                    "delta_auc_comparison_minus_reference": (
                        auc_comparison - auc_reference
                    ),
                    "z": z_value,
                    "p_value": p_value,
                    "test_note": test_note,
                }
            )
    mcnemar = pd.DataFrame(mcnemar_rows)
    mcnemar["p_holm"] = holm_adjust(mcnemar["p_value_exact"])
    delta = pd.DataFrame(delta_rows)
    delta["p_holm"] = holm_adjust(delta["p_paired_permutation"])
    delong = pd.DataFrame(delong_rows)
    delong["p_holm"] = holm_adjust(delong["p_value"])
    return mcnemar, delta, delong


def confusion_outputs(
    predictions: pd.DataFrame,
    selected_models: Sequence[str],
    repeat: int | None,
    dataset_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts_rows = []
    normalized_rows = []
    long_rows = []
    for model_name in selected_models:
        _, y_true, y_pred, _, _ = extract_arrays(
            predictions,
            model_name,
            repeat=repeat,
        )
        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_ORDER))),
        )
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals != 0,
        )
        counts_rows.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                **{
                    f"pred_{pred_cls}": matrix[true_idx].tolist()
                    for true_idx, pred_cls in enumerate(CLASS_ORDER)
                },
            }
        )
        normalized_rows.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                **{
                    f"pred_{pred_cls}": normalized[true_idx].tolist()
                    for true_idx, pred_cls in enumerate(CLASS_ORDER)
                },
            }
        )
        for true_idx, true_cls in enumerate(CLASS_ORDER):
            for pred_idx, pred_cls in enumerate(CLASS_ORDER):
                long_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model_name,
                        "true_label": true_cls,
                        "predicted_label": pred_cls,
                        "count": int(matrix[true_idx, pred_idx]),
                        "row_normalized": float(
                            normalized[true_idx, pred_idx]
                        ),
                    }
                )
    return (
        pd.DataFrame(counts_rows),
        pd.DataFrame(normalized_rows),
        pd.DataFrame(long_rows),
    )


def roc_outputs(
    predictions: pd.DataFrame,
    selected_models: Sequence[str],
    repeat: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows = []
    macro_rows = []
    grid = np.linspace(0.0, 1.0, 301)
    for model_name in selected_models:
        _, y_true, _, proba, _ = extract_arrays(
            predictions,
            model_name,
            repeat=repeat,
        )
        interpolated = []
        for class_idx, cls in enumerate(CLASS_ORDER):
            binary = (y_true == class_idx).astype(int)
            fpr, tpr, threshold = roc_curve(binary, proba[:, class_idx])
            signed_threshold = np.where(
                np.isposinf(threshold),
                np.finfo(float).max,
                threshold,
            )
            for f, t, threshold_value in zip(
                fpr,
                tpr,
                signed_threshold,
            ):
                raw_rows.append(
                    {
                        "model": model_name,
                        "syndrome": cls,
                        "fpr": float(f),
                        "tpr": float(t),
                        "threshold": float(threshold_value),
                    }
                )
            interpolated.append(np.interp(grid, fpr, tpr))
        macro_tpr = np.mean(np.vstack(interpolated), axis=0)
        macro_auc = MAIN.safe_macro_auc(y_true, proba)
        for f, t in zip(grid, macro_tpr):
            macro_rows.append(
                {
                    "model": model_name,
                    "fpr": float(f),
                    "macro_tpr": float(t),
                    "macro_auc": macro_auc,
                }
            )
    return pd.DataFrame(raw_rows), pd.DataFrame(macro_rows)


def regression_compare_frame(
    old: pd.DataFrame,
    new: pd.DataFrame,
    keys: Sequence[str],
    dataset: str,
    ignored_columns: Sequence[str] = (),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    old_work = old.copy()
    new_work = new.copy()
    for frame in [old_work, new_work]:
        for key in keys:
            if key in {"repeat", "outer_fold", "rank"}:
                frame[key] = frame[key].astype(int)
            else:
                frame[key] = frame[key].astype(str)
    if old_work.duplicated(list(keys)).any():
        raise RuntimeError(f"Old regression keys are duplicated for {dataset}")
    if new_work.duplicated(list(keys)).any():
        raise RuntimeError(f"New regression keys are duplicated for {dataset}")
    common_columns = [
        column
        for column in old_work.columns
        if (
            column in new_work.columns
            and column not in ignored_columns
            and column not in keys
        )
    ]
    missing_columns = [
        column for column in old_work.columns if column not in new_work.columns
    ]
    old_renamed = old_work.rename(
        columns={
            column: f"__old__{column}"
            for column in old_work.columns
            if column not in keys
        }
    )
    new_renamed = new_work.rename(
        columns={
            column: f"__new__{column}"
            for column in new_work.columns
            if column not in keys
        }
    )
    merged = old_renamed.merge(
        new_renamed,
        on=list(keys),
        how="outer",
        indicator=True,
    )
    numeric_columns = []
    for column in common_columns:
        if (
            pd.api.types.is_numeric_dtype(old_work[column])
            and pd.api.types.is_numeric_dtype(new_work[column])
            and column not in keys
        ):
            numeric_columns.append(column)
    diff_rows = []
    maximum_difference = 0.0
    n_difference_cells = len(missing_columns)
    missing_row_count = 0
    for column in missing_columns:
        diff_rows.append(
            {
                "dataset": dataset,
                "key": "__schema__",
                "column": column,
                "old_value": "present",
                "new_value": "missing",
                "absolute_difference": np.nan,
            }
        )
    for row_idx, indicator in enumerate(merged["_merge"].astype(str)):
        if indicator == "both":
            continue
        missing_row_count += 1
        diff_rows.append(
            {
                "dataset": dataset,
                "key": "|".join(
                    f"{key}={merged.loc[row_idx, key]}" for key in keys
                ),
                "column": "__row_presence__",
                "old_value": "missing" if indicator == "right_only" else "present",
                "new_value": "missing" if indicator == "left_only" else "present",
                "absolute_difference": np.nan,
            }
        )
        n_difference_cells += 1
    for column in common_columns:
        old_column = f"__old__{column}"
        new_column = f"__new__{column}"
        present_both = merged["_merge"].astype(str) == "both"
        if column in numeric_columns:
            old_values = merged[old_column].to_numpy(dtype=float)
            new_values = merged[new_column].to_numpy(dtype=float)
            equal = np.isclose(
                old_values,
                new_values,
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
            equal &= present_both.to_numpy(dtype=bool)
            absolute_difference = np.abs(old_values - new_values)
            if len(absolute_difference) and np.isfinite(
                absolute_difference
            ).any():
                maximum_difference = max(
                    maximum_difference,
                    float(np.nanmax(absolute_difference)),
                )
            n_difference_cells += int(
                np.sum(~equal & present_both.to_numpy())
            )
            for row_idx in np.flatnonzero(~equal & present_both.to_numpy()):
                diff_rows.append(
                    {
                        "dataset": dataset,
                        "key": "|".join(
                            f"{key}={merged.loc[row_idx, key]}"
                            for key in keys
                        ),
                        "column": column,
                        "old_value": float(old_values[row_idx]),
                        "new_value": float(new_values[row_idx]),
                        "absolute_difference": float(
                            absolute_difference[row_idx]
                        ),
                    }
                )
        else:
            old_values = merged[old_column].astype(str).to_numpy()
            new_values = merged[new_column].astype(str).to_numpy()
            unequal = (old_values != new_values) & present_both.to_numpy()
            n_difference_cells += int(np.sum(unequal))
            for row_idx in np.flatnonzero(unequal):
                diff_rows.append(
                    {
                        "dataset": dataset,
                        "key": "|".join(
                            f"{key}={merged.loc[row_idx, key]}"
                            for key in keys
                        ),
                        "column": column,
                        "old_value": old_values[row_idx],
                        "new_value": new_values[row_idx],
                        "absolute_difference": np.nan,
                    }
                )
    metadata = {
        "dataset": dataset,
        "old_n_rows": int(len(old_work)),
        "new_n_rows": int(len(new_work)),
        "missing_old_columns_in_new": missing_columns,
        "missing_rows": int(missing_row_count),
        "n_compared_columns": len(common_columns),
        "n_difference_cells": n_difference_cells,
        "exact_match": n_difference_cells == 0,
        "max_absolute_difference": maximum_difference,
    }
    return diff_rows, metadata


def summary_to_long(summary: pd.DataFrame, model_name: str) -> pd.DataFrame:
    summary_row = summary[summary["model"] == model_name].iloc[0]
    rows = []
    for metric in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_auc",
    ]:
        rows.append(
            {
                "model": model_name,
                "n_repeats": int(summary_row["n_repeats"]),
                "metric": metric,
                "mean": summary_row[f"{metric}_mean"],
                "sd": summary_row[f"{metric}_sd"],
                "ci_low_repeat_percentile": summary_row[
                    f"{metric}_ci_low"
                ],
                "ci_high_repeat_percentile": summary_row[
                    f"{metric}_ci_high"
                ],
            }
        )
    return pd.DataFrame(rows)


def write_ebm_gate_report(payload: Dict[str, Any]) -> None:
    write_json(OUT_DIR / "ebm_gate_check.json", payload)
    write_csv(
        OUT_DIR / "ebm_gate_check.csv",
        pd.DataFrame(payload["comparisons"]),
    )
    lines = [
        "# EBM 原始环境回归闸门",
        "",
        f"- 状态：`{payload['status']}`",
        f"- 论文结果是否可用：`{payload['paper_results_usable']}`",
        f"- 协议版本：`{payload['protocol_version']}`",
        f"- 旧基准目录：`{payload['old_reference_dir']}`",
        f"- 新运行目录：`{payload['new_run_dir']}`",
        "",
        "## 验收条件",
        "",
        (
            "- 外层折 k 选择："
            f"`{payload['k_assertion']['n_expected_k']}/"
            f"{payload['k_assertion']['n_outer_folds']}` 折为 "
            f"k={payload['k_assertion']['expected_k']}；"
            f"实际通过：`{payload['k_assertion']['passed']}`。"
        ),
        (
            "- 外层患者划分：与 28 号脚本逐折训练/测试患者 ID 一致；"
            f"实际通过：`{payload['outer_split_assertion']['passed']}`。"
        ),
        "- 核心文件：`nested_summary.csv`、`holdout_summary.csv`、"
        "`outer_fold_selected_features.csv`，均采用相对容差 0、"
        "绝对容差 0 逐格比较。",
        "",
        "## 核心文件比较",
        "",
        "| 数据集 | 旧行数 | 新行数 | 比较列数 | 差异单元格 | 最大绝对差 | 结果 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in payload["comparisons"]:
        lines.append(
            f"| {item['dataset']} | {item['old_n_rows']} | "
            f"{item['new_n_rows']} | {item['n_compared_columns']} | "
            f"{item['n_difference_cells']} | "
            f"{item['max_absolute_difference']:.3e} | "
            f"{'通过' if item['exact_match'] else '失败'} |"
        )
    lines.extend(
        [
            "",
            "## 终止规则",
            "",
            "- 本闸门未通过时，脚本立即以非零状态退出。",
            "- 本闸门未通过时，不得运行 XGBoost 或六个对照模型。",
            "- 本闸门未通过时，不得生成最终八模型环境清单、图表或论文数值。",
            "- 逐格差异见 `ebm_gate_differences.csv`。",
            "",
        ]
    )
    (OUT_DIR / "ebm_gate_check.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def write_final_environment_manifest(
    ebm_gate_payload: Dict[str, Any],
    selected_models: Sequence[str],
) -> Dict[str, str]:
    if ebm_gate_payload.get("status") != "passed":
        raise GateFailure(
            "The final eight-model environment manifest cannot be written "
            "before the EBM regression gate passes."
        )
    versions = environment_versions(selected_models)
    required = [
        "python",
        "numpy",
        "pandas",
        "scikit_learn",
        "scipy",
        "interpret",
        "xgboost",
        "matplotlib",
        "joblib",
    ]
    if "LightGBM" in selected_models:
        required.append("lightgbm")
    if "CatBoost" in selected_models:
        required.append("catboost")
    missing = [key for key in required if not versions.get(key)]
    if missing:
        raise GateFailure(
            f"Cannot write final environment manifest; missing versions: {missing}"
        )
    payload = {
        **versions,
        "protocol_version": PROTOCOL_VERSION,
        "source_manifest": ENVIRONMENT_MANIFEST.relative_to(ROOT).as_posix(),
        "source_manifest_sha256": file_sha256(ENVIRONMENT_MANIFEST),
        "ebm_gate_status": ebm_gate_payload["status"],
        "ebm_gate_sha256": file_sha256(OUT_DIR / "ebm_gate_check.json"),
        "generated_after_ebm_gate": True,
    }
    write_json(final_environment_manifest_path(), payload)
    return payload


def run_ebm_gate(
    context: Dict[str, Any],
    folds: Dict[Tuple[int, int], Dict[str, Any]],
    candidate_k: Sequence[int],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    global EBM_GATE_PAYLOAD

    print("[gate-start] EBM only; other models are blocked", flush=True)
    run_model_folds(
        context,
        folds,
        "EBM",
        candidate_k,
        args.inner_folds,
        resume=args.resume,
        threads=args.threads,
    )
    predictions, fold_metrics, inner_scores, selections = collect_oof(
        context,
        folds,
        ["EBM"],
    )
    summary, repeat_metrics, per_class, ci = summarize_predictions(
        predictions,
        ["EBM"],
        repeats=args.repeats,
        n_boot=args.bootstrap,
    )
    holdout_predictions = run_holdout_models(
        context,
        selections,
        ["EBM"],
        candidate_k,
        resume=args.resume,
        threads=args.threads,
    )
    holdout_summary, _, holdout_per_class, holdout_ci = summarize_predictions(
        holdout_predictions,
        ["EBM"],
        repeats=1,
        n_boot=args.bootstrap,
        is_holdout=True,
    )
    holdout_summary.insert(
        holdout_summary.columns.get_loc("model") + 1,
        "k_mode",
        [choose_holdout_k(selections, "EBM")],
    )

    new_summary = summary_to_long(summary, "EBM")
    new_selected = selections.drop(columns=["model"], errors="ignore")
    write_csv(OUT_DIR / "ebm_gate_nested_summary_long.csv", new_summary)
    write_csv(OUT_DIR / "ebm_gate_holdout_summary.csv", holdout_summary)
    write_csv(
        OUT_DIR / "ebm_gate_outer_fold_selected_features.csv",
        new_selected,
    )
    write_csv(OUT_DIR / "ebm_gate_nested_predictions.csv", predictions)
    write_csv(OUT_DIR / "ebm_gate_holdout_predictions.csv", holdout_predictions)

    # The regression gate must compare the exact artifacts that will be handed
    # to the paper team, not pre-serialization in-memory floats. Reading the
    # files back catches both numerical drift and CSV semantic differences
    # (for example NaN versus 0.0) without relaxing rtol=0, atol=0.
    new_summary_artifact = pd.read_csv(
        OUT_DIR / "ebm_gate_nested_summary_long.csv",
        encoding="utf-8-sig",
    )
    new_holdout_artifact = pd.read_csv(
        OUT_DIR / "ebm_gate_holdout_summary.csv",
        encoding="utf-8-sig",
    )
    new_selected_artifact = pd.read_csv(
        OUT_DIR / "ebm_gate_outer_fold_selected_features.csv",
        encoding="utf-8-sig",
    )

    old_summary = pd.read_csv(
        FORMAL_DIR / "nested_summary.csv",
        encoding="utf-8-sig",
    )
    old_summary = old_summary[old_summary["model"] == "EBM"].copy()
    old_holdout = pd.read_csv(
        FORMAL_DIR / "holdout_summary.csv",
        encoding="utf-8-sig",
    )
    old_holdout = old_holdout[old_holdout["model"] == "EBM"].copy()
    old_selected = pd.read_csv(
        FORMAL_DIR / "outer_fold_selected_features.csv",
        encoding="utf-8-sig",
    )
    comparisons = [
        (
            "nested_summary",
            old_summary,
            new_summary_artifact,
            ["model", "metric"],
        ),
        (
            "holdout_summary",
            old_holdout,
            new_holdout_artifact,
            ["model"],
        ),
        (
            "outer_fold_selected_features",
            old_selected,
            new_selected_artifact,
            ["repeat", "outer_fold", "rank"],
        ),
    ]
    difference_rows: List[Dict[str, Any]] = []
    comparison_metadata = []
    for dataset, old_frame, new_frame, keys in comparisons:
        diff_rows, metadata = regression_compare_frame(
            old_frame,
            new_frame,
            keys=keys,
            dataset=dataset,
        )
        difference_rows.extend(diff_rows)
        comparison_metadata.append(metadata)

    selected_folds = (
        selections[["repeat", "outer_fold", "k"]]
        .drop_duplicates()
        .sort_values(["repeat", "outer_fold"])
    )
    k_values = selected_folds["k"].astype(int).tolist()
    expected_fold_count = args.repeats * args.outer_folds
    k_assertion = {
        "expected_k": 60,
        "n_outer_folds": int(len(selected_folds)),
        "n_expected_k": int(sum(value == 60 for value in k_values)),
        "expected_fold_count": int(expected_fold_count),
        "distribution": {
            str(k): int(k_values.count(k)) for k in sorted(set(k_values))
        },
        "passed": bool(
            len(selected_folds) == expected_fold_count
            and all(value == 60 for value in k_values)
        ),
    }
    split_assertions = pd.read_csv(
        OUT_DIR / "outer_split_assertions.csv",
        encoding="utf-8-sig",
    )
    outer_split_assertion = {
        "n_folds_checked": int(len(split_assertions)),
        "expected_fold_count": int(expected_fold_count),
        "all_passed": bool(split_assertions["passed"].all()),
        "passed": bool(
            len(split_assertions) == expected_fold_count
            and split_assertions["passed"].all()
        ),
    }
    core_exact = all(item["exact_match"] for item in comparison_metadata)
    passed = bool(
        core_exact
        and k_assertion["passed"]
        and outer_split_assertion["passed"]
    )
    payload = {
        "status": "passed" if passed else "failed",
        "paper_results_usable": passed,
        "protocol_version": PROTOCOL_VERSION,
        "old_reference_dir": str(FORMAL_DIR),
        "new_run_dir": str(OUT_DIR),
        "tolerance": {"rtol": 0.0, "atol": 0.0},
        "comparison_source": "serialized_gate_outputs_vs_old_artifacts",
        "prediction_reproduction_note": (
            "Core files are compared after CSV serialization. Prediction labels "
            "and holdout probabilities remain subject to the separate "
            "prediction audit recorded by the analysis stage."
        ),
        "k_assertion": k_assertion,
        "outer_split_assertion": outer_split_assertion,
        "comparisons": comparison_metadata,
        "all_core_files_exact": core_exact,
        "final_environment_manifest_generated": False,
        "gate_outputs": {
            "nested_summary": str(
                OUT_DIR / "ebm_gate_nested_summary_long.csv"
            ),
            "holdout_summary": str(
                OUT_DIR / "ebm_gate_holdout_summary.csv"
            ),
            "outer_fold_selected_features": str(
                OUT_DIR / "ebm_gate_outer_fold_selected_features.csv"
            ),
        },
    }
    write_csv(
        OUT_DIR / "ebm_gate_differences.csv",
        pd.DataFrame(difference_rows),
    )
    write_ebm_gate_report(payload)
    EBM_GATE_PAYLOAD = payload
    print(
        f"[gate-result] status={payload['status']} "
        f"k60={k_assertion['n_expected_k']}/{expected_fold_count} "
        f"core_exact={core_exact}",
        flush=True,
    )
    if not passed:
        raise GateFailure(
            "EBM regression gate failed. XGBoost and the six control models "
            "were not started."
        )
    print("[gate-passed] EBM regression reproduced exactly", flush=True)
    return payload


def plot_nested_performance(
    summary: pd.DataFrame,
    selected_models: Sequence[str],
) -> None:
    summary = summary.set_index("model").loc[list(selected_models)]
    figure, axes = plt.subplots(1, 3, figsize=(13.4, 5.6), dpi=300)
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("macro_auc", "Macro AUC"),
    ]
    y = np.arange(len(selected_models))
    for axis, (metric, title) in zip(axes, metrics):
        values = summary[f"{metric}_mean"].to_numpy(dtype=float)
        errors = summary[f"{metric}_sd"].to_numpy(dtype=float)
        axis.barh(
            y,
            values,
            xerr=errors,
            color=[MODEL_COLORS[model] for model in selected_models],
            alpha=0.92,
            capsize=2.5,
            error_kw={"linewidth": 0.8},
        )
        axis.set_yticks(y)
        axis.set_yticklabels(selected_models)
        axis.invert_yaxis()
        axis.set_xlim(0, 1.04)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
        for index, value in enumerate(values):
            axis.text(
                min(value + 0.012, 0.99),
                index,
                f"{value:.4f}",
                va="center",
                fontsize=7.5,
            )
    figure.suptitle(
        "八模型各自嵌套选 k 的 5×5 外层 OOF 性能（均值 ± 重复间 SD）",
        fontsize=14,
    )
    figure.tight_layout(rect=[0, 0, 1, 0.95])
    figure.savefig(
        FIG_DIR / "figure_12_eight_model_nested_performance.png",
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_confusion(
    predictions: pd.DataFrame,
    selected_models: Sequence[str],
    repeat: int | None,
    title: str,
    filename: str,
) -> None:
    n_models = len(selected_models)
    n_columns = 4
    n_rows = int(np.ceil(n_models / n_columns))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(17.2, 3.8 * n_rows + 1.0),
        dpi=300,
    )
    axes = np.atleast_1d(axes).ravel()
    for axis, model_name in zip(axes, selected_models):
        _, y_true, y_pred, _, _ = extract_arrays(
            predictions,
            model_name,
            repeat=repeat,
        )
        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_ORDER))),
        )
        normalized = matrix / np.maximum(
            matrix.sum(axis=1, keepdims=True),
            1,
        )
        axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for true_idx in range(len(CLASS_ORDER)):
            for pred_idx in range(len(CLASS_ORDER)):
                count = matrix[true_idx, pred_idx]
                value = normalized[true_idx, pred_idx]
                axis.text(
                    pred_idx,
                    true_idx,
                    f"{count}\n{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color="white" if value > 0.55 else "#1d2730",
                )
        axis.set_title(model_name)
        axis.set_xticks(range(len(CLASS_ORDER)))
        axis.set_yticks(range(len(CLASS_ORDER)))
        axis.set_xticklabels(CLASS_ORDER, rotation=45, ha="right", fontsize=6.5)
        axis.set_yticklabels(CLASS_ORDER, fontsize=6.5)
        axis.set_xlabel("Predicted", fontsize=8)
        axis.set_ylabel("True", fontsize=8)
    for axis in axes[len(selected_models):]:
        axis.axis("off")
    figure.suptitle(title, fontsize=14)
    figure.tight_layout(rect=[0, 0, 1, 0.95])
    figure.savefig(FIG_DIR / filename, bbox_inches="tight")
    plt.close(figure)


def plot_per_class_f1(
    per_class: pd.DataFrame,
    selected_models: Sequence[str],
) -> None:
    oof = per_class[per_class["dataset"] == "nested_oof_repeat1"]
    figure, axis = plt.subplots(figsize=(14.0, 6.2), dpi=300)
    x = np.arange(len(CLASS_ORDER))
    width = 0.8 / len(selected_models)
    for model_index, model_name in enumerate(selected_models):
        subset = (
            oof[oof["model"] == model_name]
            .set_index("syndrome")
            .loc[CLASS_ORDER]
        )
        offsets = x - 0.4 + width / 2 + model_index * width
        axis.bar(
            offsets,
            subset["f1"].to_numpy(dtype=float),
            width=width,
            color=MODEL_COLORS[model_name],
            label=model_name,
        )
        axis.errorbar(
            offsets,
            subset["f1"].to_numpy(dtype=float),
            yerr=[
                subset["f1"].to_numpy(dtype=float)
                - subset["f1_ci_low"].to_numpy(dtype=float),
                subset["f1_ci_high"].to_numpy(dtype=float)
                - subset["f1"].to_numpy(dtype=float),
            ],
            fmt="none",
            ecolor="#27313A",
            linewidth=0.6,
            capsize=2,
        )
    axis.set_xticks(x)
    axis.set_xticklabels(CLASS_ORDER, rotation=25, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("F1")
    axis.set_title("八模型外层 OOF 逐证型 F1 与 95% Bootstrap CI")
    axis.legend(frameon=False, ncol=4, fontsize=8)
    axis.grid(axis="y", alpha=0.18)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(
        FIG_DIR / "figure_15_eight_model_per_class_f1.png",
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_roc(
    macro_roc: pd.DataFrame,
    selected_models: Sequence[str],
) -> None:
    figure, axis = plt.subplots(figsize=(6.8, 6.0), dpi=300)
    for model_name in selected_models:
        subset = macro_roc[macro_roc["model"] == model_name]
        axis.plot(
            subset["fpr"],
            subset["macro_tpr"],
            color=MODEL_COLORS[model_name],
            linewidth=1.8,
            label=(
                f"{model_name} "
                f"(AUC={subset['macro_auc'].iloc[0]:.3f})"
            ),
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#9AA4AD", linewidth=1)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.01)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("八模型 OOF 宏平均 ROC（Repeat 1）")
    axis.legend(frameon=False, fontsize=7.5, loc="lower right")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(
        FIG_DIR / "figure_16_eight_model_roc.png",
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_holdout_performance(
    holdout_summary: pd.DataFrame,
    selected_models: Sequence[str],
) -> None:
    summary = holdout_summary.set_index("model").loc[list(selected_models)]
    figure, axis = plt.subplots(figsize=(9.2, 5.6), dpi=300)
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("macro_auc", "Macro AUC"),
    ]
    x = np.arange(len(metrics))
    width = 0.8 / len(selected_models)
    for model_index, model_name in enumerate(selected_models):
        values = [
            summary.loc[model_name, f"{metric}_mean"]
            for metric, _ in metrics
        ]
        axis.bar(
            x - 0.4 + width / 2 + model_index * width,
            values,
            width=width,
            color=MODEL_COLORS[model_name],
            label=model_name,
        )
    axis.set_xticks(x)
    axis.set_xticklabels([label for _, label in metrics])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("八模型 214 例同源留出分片性能")
    axis.legend(frameon=False, ncol=4, fontsize=8)
    axis.grid(axis="y", alpha=0.18)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(
        FIG_DIR / "figure_17_eight_model_holdout_performance.png",
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_k_distribution(
    distribution: pd.DataFrame,
    selected_models: Sequence[str],
    candidate_k: Sequence[int],
) -> None:
    figure, axis = plt.subplots(figsize=(12.4, 5.8), dpi=300)
    x = np.arange(len(candidate_k))
    width = 0.8 / len(selected_models)
    for model_index, model_name in enumerate(selected_models):
        subset = distribution[distribution["model"] == model_name]
        lookup = {
            int(row.chosen_k): float(row.frequency)
            for row in subset.itertuples(index=False)
        }
        values = [lookup.get(int(k), 0.0) for k in candidate_k]
        axis.bar(
            x - 0.4 + width / 2 + model_index * width,
            values,
            width=width,
            color=MODEL_COLORS[model_name],
            label=model_name,
        )
    axis.set_xticks(x)
    axis.set_xticklabels([str(k) for k in candidate_k])
    axis.set_xlabel("Selected k")
    axis.set_ylabel("Frequency across 25 outer folds")
    axis.set_title("八模型各外层折内选特征数分布")
    axis.legend(frameon=False, ncol=4, fontsize=8)
    axis.grid(axis="y", alpha=0.18)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(
        FIG_DIR / "figure_18_eight_model_k_distribution.png",
        bbox_inches="tight",
    )
    plt.close(figure)


def build_configuration(
    args: argparse.Namespace,
    candidate_k: Sequence[int],
    selected_models: Sequence[str],
) -> Dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "role": (
            "Fair eight-model comparison. EBM remains the pre-specified "
            "primary predictor, native explainer, and deployment backend; "
            "XGBoost TreeSHAP is used only for cross-model explanation checks."
        ),
        "selection_rule": (
            "Each model independently selects k by mean inner-validation "
            "Macro F1 over four inner folds; ties select the smaller k."
        ),
        "candidate_k": list(candidate_k),
        "repeats": args.repeats,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "models": list(selected_models),
        "random_state": RANDOM_STATE,
        "seed_derivation": {
            "outer_split_seed": "42 + repeat * 101",
            "outer_model_seed": "outer_split_seed + outer_fold",
            "inner_split_seed": "outer_split_seed + outer_fold * 17",
            "inner_model_seed": "inner_split_seed + inner_fold",
        },
        "class_weighting": (
            "w_i = n_samples / (n_classes * count(y_i)); SVM uses "
            "class_weight='balanced'; MLP uses deterministic class-balanced "
            "oversampling to equal class totals because the locked "
            "scikit-learn 1.0.2 MLPClassifier.fit does not accept "
            "sample_weight; the other applicable models use sample_weight."
        ),
        "holdout_k_rule": (
            "Per model, mode across the 25 outer-fold selections; ties select "
            "the smaller k."
        ),
        "hyperparameters": {
            "EBM": {
                "outer": {
                    "outer_bags": 8,
                    "inner_bags": 0,
                    "interactions": 0,
                    "max_rounds": 2000,
                    "early_stopping_rounds": 50,
                    "min_samples_leaf": 5,
                },
                "inner": {
                    "outer_bags": 1,
                    "inner_bags": 0,
                    "interactions": 0,
                    "max_rounds": 300,
                    "early_stopping_rounds": 20,
                    "min_samples_leaf": 5,
                },
            },
            "XGBoost": {
                "n_estimators": 500,
                "max_depth": 4,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 1,
                "objective": "multi:softprob",
                "tree_method": "hist",
                "eval_metric": "mlogloss",
            },
            "LR": {"C": 1.0, "solver": "lbfgs", "max_iter": 3000},
            "SVM-RBF": {
                "scaler": "StandardScaler",
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "class_weight": "balanced",
                "calibration": "sigmoid, cv=3, ensemble=False",
            },
            "RF": {
                "n_estimators": 500,
                "max_depth": None,
                "min_samples_leaf": 1,
            },
            "LightGBM": {
                "n_estimators": 500,
                "learning_rate": 0.1,
                "num_leaves": 31,
                "max_depth": -1,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "min_child_samples": 20,
                "verbosity": -1,
            },
            "CatBoost": {
                "iterations": 500,
                "learning_rate": 0.1,
                "depth": 6,
                "l2_leaf_reg": 3.0,
                "loss_function": "MultiClass",
                "verbose": 0,
            },
            "MLP": {
                "hidden_layer_sizes": [64, 32],
                "activation": "relu",
                "alpha": 0.0001,
                "max_iter": 1000,
                "early_stopping": True,
                "n_iter_no_change": 20,
                "class_balance": (
                    "deterministic oversampling to equal class totals"
                ),
            },
        },
    }


def environment_versions(selected_models: Sequence[str]) -> Dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "joblib": joblib.__version__,
    }
    optional_distributions = {
        "EBM": ("interpret", "interpret-core"),
        "XGBoost": ("xgboost", "xgboost"),
        "LightGBM": ("lightgbm", "lightgbm"),
        "CatBoost": ("catboost", "catboost"),
    }
    for model_name, (key, distribution) in optional_distributions.items():
        if model_name not in selected_models:
            continue
        try:
            versions[key] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            versions[key] = "missing"
    return versions


def write_report(
    summary: pd.DataFrame,
    holdout_summary: pd.DataFrame,
    distribution: pd.DataFrame,
    regression: Dict[str, Any],
    mcnemar_oof: pd.DataFrame,
    delta_oof: pd.DataFrame,
    delong_oof: pd.DataFrame,
    selected_models: Sequence[str],
    args: argparse.Namespace,
) -> None:
    table = summary.set_index("model")
    holdout = holdout_summary.set_index("model")
    best_macro_f1 = table["macro_f1_mean"].idxmax()
    sorted_ranking = table.sort_values(
        ["macro_f1_mean", "accuracy_mean"],
        ascending=False,
    )
    lines = [
        "# 八模型各自嵌套选 k 的公平比较报告（v2）",
        "",
        "## 1. 协议",
        "",
        "- 八个模型使用完全相同的 5 次重复 × 5 个外层折、患者索引、六类标签和评价代码。",
        "- 每个外层训练折执行内层 4 折；每个内层训练集独立执行卡方排序。",
        f"- 候选 k 为 {', '.join(str(k) for k in ALL_CANDIDATE_K)}；每个模型用自身内层 Macro F1 均值选 k，平局取较小 k。",
        "- 外层测试折从未参与特征排序、k 选择、超参数设置或模型拟合。",
        "- 214 例为同源留出分片，不是独立外部验证，也不是多中心验证。",
        "",
        "## 2. 外层 OOF 性能",
        "",
        "| 排名 | 模型 | Accuracy | Macro F1 | Macro AUC |",
        "|---:|---|---:|---:|---:|",
    ]
    for rank, (model_name, row) in enumerate(sorted_ranking.iterrows(), start=1):
        lines.append(
            f"| {rank} | {model_name} | "
            f"{row['accuracy_mean']:.4f}±{row['accuracy_sd']:.4f} | "
            f"{row['macro_f1_mean']:.4f}±{row['macro_f1_sd']:.4f} | "
            f"{row['macro_auc_mean']:.4f}±{row['macro_auc_sd']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"预先指定的最优模型选择标准是五次外层重复的 OOF Macro F1 均值。本结果下数值最高者为 **{best_macro_f1}**。",
            "214 例留出分片没有参与模型选择，不能根据留出结果反向挑选模型。",
            "",
            "## 3. 各模型选 k 分布",
            "",
            "| 模型 | 外层折众数 k | 众数出现次数 | 分布 |",
            "|---|---:|---:|---|",
        ]
    )
    for model_name in selected_models:
        subset = distribution[distribution["model"] == model_name].sort_values(
            ["n_outer_folds", "chosen_k"],
            ascending=[False, True],
        )
        top = subset.iloc[0]
        description = "；".join(
            f"k={int(row.chosen_k)}:{int(row.n_outer_folds)}/25"
            for row in subset.itertuples(index=False)
        )
        lines.append(
            f"| {model_name} | {int(top['chosen_k'])} | "
            f"{int(top['n_outer_folds'])} | {description} |"
        )
    lines.extend(
        [
            "",
            "## 4. EBM 回归校验",
            "",
            f"- 校验状态：`{regression['status']}`。",
        ]
    )
    for item in regression["comparisons"]:
        lines.append(
            f"- {item['dataset']}：差异单元格 {item['n_difference_cells']}，"
            f"最大绝对差 {item['max_absolute_difference']:.3e}。"
        )
    lines.extend(
        [
            "",
            "完整差异逐行记录于 `ebm_gate_differences.csv`。如果状态不是 `passed`，论文组不得静默替换旧主结果，应先核对运行环境和差异来源。",
            "",
            "## 5. 214 例同源留出分片",
            "",
            "| 模型 | 留出 k | Accuracy | Macro F1 | Macro AUC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    holdout_k = (
        holdout_summary.set_index("model")["k_mode"]
        if "k_mode" in holdout_summary.columns
        else None
    )
    for model_name in selected_models:
        row = holdout.loc[model_name]
        k_value = (
            int(holdout_k.loc[model_name])
            if holdout_k is not None
            else int(
                distribution.loc[
                    distribution["model"] == model_name
                ].sort_values(
                    ["n_outer_folds", "chosen_k"],
                    ascending=[False, True],
                ).iloc[0]["chosen_k"]
            )
        )
        lines.append(
            f"| {model_name} | {k_value} | "
            f"{row['accuracy_mean']:.4f} | "
            f"{row['macro_f1_mean']:.4f} | "
            f"{row['macro_auc_mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 6. 统计检验",
            "",
            f"- McNemar 精确检验：{len(mcnemar_oof)} 个模型与 EBM 的配对 Accuracy 比较，Holm 校正。",
            f"- Macro F1：患者级 Bootstrap {args.bootstrap} 次、配对置换 {args.permutations} 次，Holm 校正。",
            f"- DeLong：逐证型 One-vs-Rest AUC，{len(delong_oof)} 个检验构成 DeLong 检验族，Holm 校正。",
            "- 留出分片也单独给出同一组检验，但它只有一个同源留出样本，不能替代重复 OOF 主分析。",
            "",
            "## 7. 解释边界",
            "",
            "- 数值最优模型不等同于最适合临床部署；EBM 的主模型定位由预测性能、原生可加解释和演示系统一致性共同支持。",
            "- 各模型使用各自选出的 k，因此模型性能差异同时包含模型形式与特征子集选择差异；这正是公平嵌套协议要求报告的部分。",
            "- 不应把任一模型的内层选 k 结果描述成固定的全局 60 项特征。",
            "",
        ]
    )
    (OUT_DIR / "八模型_嵌套交叉验证报告_v2.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def export_paper_tables(
    summary: pd.DataFrame,
    holdout_summary: pd.DataFrame,
    per_class: pd.DataFrame,
    holdout_per_class: pd.DataFrame,
    confidence_intervals: pd.DataFrame,
    mcnemar_oof: pd.DataFrame,
    delta_oof: pd.DataFrame,
    delong_oof: pd.DataFrame,
) -> None:
    """Export the paper-facing tables from the same analyzed frames."""
    table_exports = {
        "table_10_eight_model_nested_performance.csv": summary,
        "table_11_eight_model_holdout_performance.csv": holdout_summary,
        "table_12_eight_model_oof_per_class_metrics.csv": per_class[
            per_class["dataset"] == "nested_oof_repeat1"
        ].copy(),
        "table_13_eight_model_holdout_per_class_metrics.csv": (
            holdout_per_class.copy()
        ),
        "table_14_eight_model_confidence_intervals.csv": (
            confidence_intervals.copy()
        ),
        "table_15_eight_model_mcnemar.csv": mcnemar_oof.copy(),
        "table_16_eight_model_macro_f1_delta.csv": delta_oof.copy(),
        "table_17_eight_model_delong.csv": delong_oof.copy(),
    }
    for filename, frame in table_exports.items():
        write_csv(TABLE_DIR / filename, frame)


def analyze(
    context: Dict[str, Any],
    folds: Dict[Tuple[int, int], Dict[str, Any]],
    selected_models: Sequence[str],
    candidate_k: Sequence[int],
    args: argparse.Namespace,
) -> Dict[str, pd.DataFrame]:
    predictions, fold_metrics, inner_scores, selections = collect_oof(
        context,
        folds,
        selected_models,
    )
    fold_k_table, k_candidate_summary, distribution, by_repeat = build_k_tables(
        inner_scores,
        selections,
    )
    write_csv(OUT_DIR / "nested_oof_predictions.csv", predictions)
    write_csv(OUT_DIR / "nested_fold_metrics.csv", fold_metrics)
    write_csv(OUT_DIR / "inner_k_scores.csv", inner_scores)
    write_csv(OUT_DIR / "model_fold_k_selection.csv", fold_k_table)
    write_csv(
        OUT_DIR / "inner_k_candidate_summary.csv",
        k_candidate_summary,
    )
    write_csv(OUT_DIR / "outer_fold_selected_features.csv", selections)
    write_csv(OUT_DIR / "k_selection_distribution.csv", distribution)
    write_csv(OUT_DIR / "k_selection_by_repeat.csv", by_repeat)

    summary, repeat_metrics, per_class, ci = summarize_predictions(
        predictions,
        selected_models,
        repeats=args.repeats,
        n_boot=args.bootstrap,
    )
    write_csv(OUT_DIR / "nested_summary.csv", summary)
    write_csv(OUT_DIR / "nested_repeat_metrics.csv", repeat_metrics)
    write_csv(OUT_DIR / "nested_per_class_metrics.csv", per_class)
    write_csv(OUT_DIR / "nested_confidence_intervals.csv", ci)

    ranking = summary.sort_values(
        ["macro_f1_mean", "accuracy_mean", "macro_auc_mean"],
        ascending=False,
    ).copy()
    ranking["rank_by_oof_macro_f1"] = np.arange(1, len(ranking) + 1)
    write_csv(OUT_DIR / "model_ranking.csv", ranking)

    oof_counts, oof_normalized, oof_long = confusion_outputs(
        predictions,
        selected_models,
        repeat=1,
        dataset_name="nested_oof_repeat1",
    )
    write_csv(OUT_DIR / "oof_confusion_matrix_counts.csv", oof_counts)
    write_csv(
        OUT_DIR / "oof_confusion_matrix_normalized.csv",
        oof_normalized,
    )
    write_csv(OUT_DIR / "oof_confusion_matrix_long.csv", oof_long)

    raw_roc, macro_roc = roc_outputs(predictions, selected_models)
    write_csv(OUT_DIR / "roc_curves.csv", raw_roc)
    write_csv(OUT_DIR / "macro_roc_curves.csv", macro_roc)

    mcnemar_oof, delta_oof, delong_oof = build_statistics(
        predictions,
        selected_models,
        dataset_name="nested_oof_repeat1",
        repeat=1,
        n_boot=args.bootstrap,
        n_permutations=args.permutations,
    )
    write_csv(OUT_DIR / "stats_mcnemar_vs_ebm_oof.csv", mcnemar_oof)
    write_csv(OUT_DIR / "stats_macro_f1_delta_vs_ebm_oof.csv", delta_oof)
    write_csv(OUT_DIR / "stats_delong_vs_ebm_oof.csv", delong_oof)

    holdout_predictions = run_holdout_models(
        context,
        selections,
        selected_models,
        candidate_k,
        resume=args.resume,
        threads=args.threads,
    )
    write_csv(OUT_DIR / "holdout_predictions.csv", holdout_predictions)
    holdout_summary, _, holdout_per_class, holdout_ci = summarize_predictions(
        holdout_predictions,
        selected_models,
        repeats=1,
        n_boot=args.bootstrap,
        is_holdout=True,
    )
    holdout_summary.insert(
        holdout_summary.columns.get_loc("model") + 1,
        "k_mode",
        [
            choose_holdout_k(selections, model_name)
            for model_name in selected_models
        ],
    )
    write_csv(OUT_DIR / "holdout_summary.csv", holdout_summary)
    write_csv(OUT_DIR / "holdout_per_class_metrics.csv", holdout_per_class)
    write_csv(OUT_DIR / "holdout_confidence_intervals.csv", holdout_ci)
    hold_counts, hold_normalized, hold_long = confusion_outputs(
        holdout_predictions,
        selected_models,
        repeat=None,
        dataset_name="same_source_holdout",
    )
    write_csv(OUT_DIR / "holdout_confusion_matrix_counts.csv", hold_counts)
    write_csv(
        OUT_DIR / "holdout_confusion_matrix_normalized.csv",
        hold_normalized,
    )
    write_csv(OUT_DIR / "holdout_confusion_matrix_long.csv", hold_long)

    mcnemar_holdout, delta_holdout, delong_holdout = build_statistics(
        holdout_predictions,
        selected_models,
        dataset_name="same_source_holdout",
        repeat=None,
        n_boot=args.bootstrap,
        n_permutations=args.permutations,
    )
    write_csv(
        OUT_DIR / "stats_mcnemar_vs_ebm_holdout.csv",
        mcnemar_holdout,
    )
    write_csv(
        OUT_DIR / "stats_macro_f1_delta_vs_ebm_holdout.csv",
        delta_holdout,
    )
    write_csv(
        OUT_DIR / "stats_delong_vs_ebm_holdout.csv",
        delong_holdout,
    )

    if args.smoke:
        regression = {
            "status": "smoke_protocol_not_comparable_to_formal_v1",
            "old_reference_dir": str(FORMAL_DIR),
            "new_run_dir": str(OUT_DIR),
            "comparisons": [],
            "all_exact": False,
        }
    else:
        if EBM_GATE_PAYLOAD is None:
            raise GateFailure(
                "The eight-model analysis cannot run before the EBM gate."
            )
        regression = EBM_GATE_PAYLOAD

    plot_nested_performance(summary, selected_models)
    plot_confusion(
        predictions,
        selected_models,
        repeat=1,
        title="八模型 5×5 外层 OOF 混淆矩阵（Repeat 1）",
        filename="figure_13_eight_model_oof_confusion_matrices.png",
    )
    plot_confusion(
        holdout_predictions,
        selected_models,
        repeat=None,
        title="八模型 214 例同源留出分片混淆矩阵",
        filename="figure_14_eight_model_holdout_confusion_matrices.png",
    )
    plot_per_class_f1(per_class, selected_models)
    plot_roc(macro_roc, selected_models)
    plot_holdout_performance(holdout_summary, selected_models)
    plot_k_distribution(distribution, selected_models, candidate_k)

    export_paper_tables(
        summary,
        holdout_summary,
        per_class,
        holdout_per_class,
        ci,
        mcnemar_oof,
        delta_oof,
        delong_oof,
    )

    write_report(
        summary,
        holdout_summary,
        distribution,
        regression,
        mcnemar_oof,
        delta_oof,
        delong_oof,
        selected_models,
        args,
    )
    return {
        "predictions": predictions,
        "fold_metrics": fold_metrics,
        "inner_scores": inner_scores,
        "selections": selections,
        "fold_k_table": fold_k_table,
        "k_candidate_summary": k_candidate_summary,
        "distribution": distribution,
        "summary": summary,
        "repeat_metrics": repeat_metrics,
        "per_class": per_class,
        "ci": ci,
        "ranking": ranking,
        "oof_counts": oof_counts,
        "holdout_predictions": holdout_predictions,
        "holdout_summary": holdout_summary,
        "holdout_per_class": holdout_per_class,
        "mcnemar_oof": mcnemar_oof,
        "delta_oof": delta_oof,
        "delong_oof": delong_oof,
        "mcnemar_holdout": mcnemar_holdout,
        "delta_holdout": delta_holdout,
        "delong_holdout": delong_holdout,
    }


def main() -> None:
    args = parse_args()
    configure_paths(args.smoke, args.output_dir)
    ensure_dirs()
    invalid_models = [m for m in args.models if m not in MODEL_ORDER]
    if invalid_models:
        raise ValueError(f"Unknown models: {invalid_models}")
    selected_models = [m for m in MODEL_ORDER if m in set(args.models)]
    environment_models = (
        ["EBM"] if args.stage == "ebm-gate" else selected_models
    )

    # The standard-library-only environment gate must run before NumPy,
    # scikit-learn, interpret, XGBoost, LightGBM, or CatBoost are imported.
    run_environment_gate(args.stage, environment_models)
    if args.stage == "environment":
        print("=== ENVIRONMENT GATE PASSED ===", flush=True)
        print("output:", OUT_DIR, flush=True)
        return
    initialize_runtime()
    setup_fonts()

    if args.smoke:
        args.repeats = 1
        args.outer_folds = 5
        args.inner_folds = 2
        args.bootstrap = min(args.bootstrap, 50)
        args.permutations = min(args.permutations, 50)
        candidate_k = [5, 10]
    else:
        candidate_k = ALL_CANDIDATE_K
    active_models = ["EBM"] if args.stage == "ebm-gate" else selected_models
    context = load_context()
    folds, split_manifest = build_split_audit(
        context,
        repeats=args.repeats,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
    )
    config = build_configuration(args, candidate_k, active_models)
    config["dataset"] = {
        "development_n": int(len(context["train_df"])),
        "same_source_holdout_n": int(len(context["holdout_df"])),
        "candidate_feature_count": int(len(context["feature_names"])),
        "class_order": CLASS_ORDER,
    }
    write_json(OUT_DIR / "protocol_config.json", config)
    write_json(
        OUT_DIR / "environment_versions.json",
        environment_versions(active_models),
    )
    print(
        f"development={len(context['train_df'])} "
        f"holdout={len(context['holdout_df'])} "
        f"features={len(context['feature_names'])} "
        f"models={active_models}",
        flush=True,
    )

    gate_models = active_models
    ebm_gate_payload = run_ebm_gate(
        context,
        folds,
        candidate_k,
        args,
    )
    if args.stage == "ebm-gate":
        print("=== EBM REGRESSION GATE PASSED ===", flush=True)
        print("output:", OUT_DIR, flush=True)
        return
    write_final_environment_manifest(ebm_gate_payload, selected_models)

    if args.stage in {"all", "fit"}:
        for model_name in gate_models:
            print(f"[model-start] {model_name}", flush=True)
            run_model_folds(
                context,
                folds,
                model_name,
                candidate_k,
                args.inner_folds,
                resume=args.resume,
                threads=args.threads,
            )
            print(f"[model-complete] {model_name}", flush=True)
    missing = validate_checkpoint_coverage(gate_models, folds)
    if missing:
        print(
            f"[waiting] {len(missing)} model-fold checkpoints are still missing",
            flush=True,
        )
        return
    if args.stage == "fit":
        print("=== FIT STAGE COMPLETE ===", flush=True)
        return

    if args.stage == "holdout":
        _, _, _, selections = collect_oof(context, folds, gate_models)
        run_holdout_models(
            context,
            selections,
            gate_models,
            candidate_k,
            resume=args.resume,
            threads=args.threads,
        )
        print("=== HOLDOUT STAGE COMPLETE ===", flush=True)
        return

    outputs = analyze(
        context,
        folds,
        gate_models,
        candidate_k,
        args,
    )
    if args.smoke:
        print("=== SMOKE SUCCESS ===", flush=True)
    else:
        print("=== EIGHT-MODEL MODEL-SPECIFIC-K RUN COMPLETE ===", flush=True)
    print(
        outputs["ranking"][
            [
                "model",
                "accuracy_mean",
                "macro_f1_mean",
                "macro_auc_mean",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("output:", OUT_DIR, flush=True)


if __name__ == "__main__":
    try:
        main()
    except GateFailure as error:
        print(f"[gate-failure] {error}", file=sys.stderr, flush=True)
        raise SystemExit(2)
