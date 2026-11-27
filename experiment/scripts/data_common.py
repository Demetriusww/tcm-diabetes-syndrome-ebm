# -*- coding: utf-8 -*-
"""Shared loading and filtering helpers for the T2DM experiment."""

import json
import os


RAW_DIR = os.path.join("experiment", "data", "raw")


def largest_remainder(weights, total_units):
    """Allocate integer display units so rounded shares sum exactly to total_units."""
    import numpy as np

    w = np.asarray(weights, dtype=float)
    if w.sum() == 0:
        return np.zeros(len(w), dtype=int)
    quotas = w / w.sum() * total_units
    units = np.floor(quotas).astype(int)
    remainder = int(total_units - units.sum())
    if remainder > 0:
        fractions = quotas - units
        units[np.argsort(-fractions, kind="stable")[:remainder]] += 1
    elif remainder < 0:
        fractions = quotas - units
        units[np.argsort(fractions, kind="stable")[:(-remainder)]] -= 1
    return units


def load_raw_rows():
    rows = []
    for name, source in [("train.json", "train"), ("dev.json", "dev")]:
        with open(os.path.join(RAW_DIR, name), "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                obj["source"] = source
                rows.append(obj)
    return rows


def full_text(row):
    return "\n".join(
        [
            row.get("chief_complaint", ""),
            row.get("description", ""),
            row.get("detection", ""),
        ]
    )


def is_lcd_related(row):
    name = row.get("lcd_name", "")
    return any(term in name for term in ["消渴", "糖尿病", "上消", "中消", "下消"])


def is_cleaned(row):
    if "1型糖尿病" in full_text(row):
        return False
    return all(
        row.get(field)
        for field in ["chief_complaint", "description", "detection"]
    )


def load_pool_2013():
    rows = load_raw_rows()
    return [row for row in rows if is_lcd_related(row) and is_cleaned(row)]
