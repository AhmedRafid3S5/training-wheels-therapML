#!/usr/bin/env python3
"""Download medalpaca/medical_meadow_mediqa (and optional companion datasets),
save each as JSONL under Capstone/data/, and print a quick quality report.

Usage:
    pip install datasets
    python download_mediqa.py
    python download_mediqa.py --companion medalpaca/medical_meadow_wikidoc_patient_information
    python download_mediqa.py --out data/raw --target 5000
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent / "data"
PRIMARY = "medalpaca/medical_meadow_mediqa"
TEXT_FIELDS = ("instruction", "input", "output")


def is_empty(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def save_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def report(name: str, rows: list, n_samples: int = 2) -> int:
    print("=" * 72)
    print(f"Dataset: {name}")
    print(f"Rows: {len(rows):,}")
    columns = list(rows[0].keys()) if rows else []
    print(f"Columns: {columns}")

    print("\nEmpty fields (None or whitespace only):")
    for col in columns:
        n_empty = sum(is_empty(r.get(col)) for r in rows)
        print(f"  {col:<12} {n_empty:>7,}  ({n_empty / max(len(rows), 1):.1%})")

    # Exact duplicates: whole row, and same question (instruction + input).
    full_keys = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
    q_keys = [(r.get("instruction"), r.get("input")) for r in rows]
    full_dupes = len(full_keys) - len(set(full_keys))
    q_dupes = len(q_keys) - len(set(q_keys))
    print(f"\nExact duplicate rows:            {full_dupes:,}")
    print(f"Duplicate (instruction, input):  {q_dupes:,}")

    print(f"\nSample rows (first {n_samples}):")
    for i, r in enumerate(rows[:n_samples]):
        print(f"--- row {i} ---")
        for col in columns:
            text = str(r.get(col, ""))
            print(f"  {col}: {text[:300]}{'...' if len(text) > 300 else ''}")
    return len(rows) - full_dupes  # unique rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA_DIR),
                    help=f"output folder (default {DATA_DIR})")
    ap.add_argument("--companion", action="append", default=[],
                    help="extra HF dataset id to download and combine (repeatable)")
    ap.add_argument("--target", type=int, default=5000,
                    help="minimum number of pairs needed (default 5000)")
    args = ap.parse_args()

    out = Path(args.out)
    all_rows = []
    for name in [PRIMARY, *args.companion]:
        ds = load_dataset(name, split="train", cache_dir=str(out / "hf_cache"))
        rows = [dict(r) for r in ds]
        path = out / f"{name.split('/')[-1]}.jsonl"
        save_jsonl(rows, path)
        print(f"\nSaved {len(rows):,} rows -> {path}")
        report(name, rows)
        for r in rows:
            r = {k: r.get(k, "") for k in TEXT_FIELDS}
            r["source"] = name
            all_rows.append(r)

    # Combined view, deduplicated on (instruction, input, output).
    seen, combined = set(), []
    for r in all_rows:
        key = tuple((r[k] or "").strip() for k in TEXT_FIELDS)
        if key not in seen and not is_empty(r["output"]):
            seen.add(key)
            combined.append(r)

    print("=" * 72)
    print(f"Combined unique, non-empty-output pairs: {len(combined):,}")
    if len(combined) >= args.target:
        print(f"OK: meets the {args.target:,}-pair target.")
    else:
        print(f"SHORT by {args.target - len(combined):,} pairs (target {args.target:,}). "
              "Add a companion, e.g. --companion "
              "medalpaca/medical_meadow_wikidoc_patient_information")
    if args.companion:
        path = out / "combined.jsonl"
        save_jsonl(combined, path)
        print(f"Saved combined set -> {path}")


if __name__ == "__main__":
    main()
