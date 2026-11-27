# -*- coding: utf-8 -*-
"""Profile TCM-SD records and build the cleaned 2型糖尿病 pool."""

import collections
import json
import os


RAW_DIR = os.path.join("experiment", "data", "raw")
OUT_DIR = os.path.join("experiment", "outputs")
NOTES_DIR = os.path.join("experiment", "notes")


def load_jsonl(path, source):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["source"] = source
            rows.append(obj)
    return rows


def text_of(row):
    parts = [
        row.get("chief_complaint", ""),
        row.get("description", ""),
        row.get("detection", ""),
    ]
    return "\n".join(parts)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(NOTES_DIR, exist_ok=True)

    rows = load_jsonl(os.path.join(RAW_DIR, "train.json"), "train")
    rows += load_jsonl(os.path.join(RAW_DIR, "dev.json"), "dev")
    print(f"total rows: {len(rows)}")

    lcd_counter = collections.Counter()
    for row in rows:
        lcd_counter[row.get("lcd_name", "")] += 1

    print("\n=== top 30 lcd_name ===")
    for name, count in lcd_counter.most_common(30):
        print(f"{count}\t{name}")

    xiaoke_names = {
        name
        for name in lcd_counter
        if "消渴" in name
    }
    print(f"\n=== lcd_name containing 消渴: {len(xiaoke_names)} ===")
    for name in sorted(xiaoke_names):
        print(f"{lcd_counter[name]}\t{name}")

    pool = [
        row for row in rows
        if row.get("lcd_name", "") in xiaoke_names
    ]
    print(f"\npool by lcd_name: {len(pool)}")

    print("\n=== original syndrome distribution in pool ===")
    for name, count in collections.Counter(
        row.get("syndrome", "") for row in pool
    ).most_common(30):
        print(f"{count}\t{name}")

    print("\n=== text field length stats in pool ===")
    for field in ["chief_complaint", "description", "detection"]:
        lengths = [len(row.get(field, "") or "") for row in pool]
        lengths.sort()
        n = len(lengths)
        print(
            field,
            "min",
            lengths[0],
            "median",
            lengths[n // 2],
            "max",
            lengths[-1],
            "empty",
            sum(1 for x in lengths if x == 0),
        )

    print("\n=== sample records from pool ===")
    for row in pool[:5]:
        print("\n--- record ---")
        for key in [
            "user_id",
            "lcd_id",
            "lcd_name",
            "syndrome",
            "norm_syndrome",
            "source",
        ]:
            print(f"{key}: {row.get(key)}")
        for key in ["chief_complaint", "description", "detection"]:
            value = (row.get(key) or "").replace("\n", " ")
            print(f"{key}: {value[:800]}")


if __name__ == "__main__":
    main()
