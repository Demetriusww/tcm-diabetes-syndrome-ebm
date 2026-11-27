# -*- coding: utf-8 -*-
"""Shared, validated experiment settings used by the final revision scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "experiment.json"


def load_experiment_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load and validate the settings that control feature selection and CV."""
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    dataset = config["dataset"]
    evaluation = config["evaluation"]
    selection = config["feature_selection"]

    candidates = [int(value) for value in selection["candidate_feature_counts"]]
    primary_k = int(selection["primary_feature_count"])
    n_features = int(dataset["n_input_features"])

    if candidates != sorted(set(candidates)):
        raise ValueError("candidate_feature_counts must be unique and ascending")
    if not candidates or candidates[-1] > n_features:
        raise ValueError("candidate_feature_counts must stay within the feature space")
    if primary_k not in candidates:
        raise ValueError("primary_feature_count must be present in the candidate grid")
    if int(evaluation["outer_folds"]) * int(evaluation["repeats"]) != int(
        evaluation["expected_outer_training_folds"]
    ):
        raise ValueError("The expected outer-fold count is inconsistent")

    return config


EXPERIMENT_CONFIG = load_experiment_config()
CANDIDATE_FEATURE_COUNTS = [
    int(value)
    for value in EXPERIMENT_CONFIG["feature_selection"]["candidate_feature_counts"]
]
PRIMARY_FEATURE_COUNT = int(
    EXPERIMENT_CONFIG["feature_selection"]["primary_feature_count"]
)
N_INPUT_FEATURES = int(EXPERIMENT_CONFIG["dataset"]["n_input_features"])
RANDOM_STATE = int(EXPERIMENT_CONFIG["evaluation"]["random_state"])
EXPECTED_OUTER_TRAINING_FOLDS = int(
    EXPERIMENT_CONFIG["evaluation"]["expected_outer_training_folds"]
)
