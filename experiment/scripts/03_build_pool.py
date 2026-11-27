# -*- coding: utf-8 -*-
"""Compare candidate inclusion criteria for the T2DM pool."""

import collections
import json
import os


RAW_DIR = os.path.join("experiment", "data", "raw")


def load_rows():
    rows = []
    for name, source in [("train.json", "train"), ("dev.json", "dev")]:
        with open(os.path.join(RAW_DIR, name), "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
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


def has_any(text, terms):
    return any(term in text for term in terms)


def main():
    rows = load_rows()
    names = collections.Counter(row.get("lcd_name", "") for row in rows)
    print("=== lcd_name containing 糖/消/渴/尿 ===")
    for name, count in sorted(names.items()):
        if any(term in name for term in ["糖", "消", "渴", "尿"]):
            print(f"{count}\t{name}")

    def lcd_related(row):
        name = row.get("lcd_name", "")
        return any(term in name for term in ["消渴", "糖尿病", "上消", "中消", "下消"])

    def cleaned(rows):
        out = []
        for row in rows:
            text = full_text(row)
            if "1型糖尿病" in text:
                continue
            if not all(
                row.get(field)
                for field in ["chief_complaint", "description", "detection"]
            ):
                continue
            out.append(row)
        return out

    pools = {
        "A lcd_name消渴相关": [row for row in rows if lcd_related(row)],
        "B A或文本含2型糖尿病": [
            row for row in rows
            if lcd_related(row) or "2型糖尿病" in full_text(row)
        ],
        "C A或文本含糖尿病/消渴/血糖升高": [
            row for row in rows
            if lcd_related(row)
            or has_any(
                full_text(row),
                ["2型糖尿病", "糖尿病", "消渴", "血糖升高"],
            )
        ],
        "D 文本含2型糖尿病": [
            row for row in rows if "2型糖尿病" in full_text(row)
        ],
    }
    print("\n=== pool sizes ===")
    for key, pool in pools.items():
        clean = cleaned(pool)
        print(f"{key}: raw={len(pool)} cleaned={len(clean)}")
        print(
            "   lcd_name:",
            dict(
                collections.Counter(
                    row.get("lcd_name", "") for row in clean
                ).most_common(12)
            ),
        )


if __name__ == "__main__":
    main()
