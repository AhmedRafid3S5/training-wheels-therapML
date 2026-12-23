#!/usr/bin/env python3
"""Split near_dedup.jsonl into train/val/test (80:10:10) and check for leakage.

Rows with the same or a near-duplicate question, or an identical answer, always
go to the same split.

Pipeline (each step is one section below):
  1. Pick the question text of each row.
  2. Group rows with exact or near-duplicate questions, or identical answers.
  3. Assign whole groups to splits, separately for each source.
  4. Leakage check on the written files, between every pair of splits: exact
     and MinHash near-duplicate questions, and identical answers.
  5. Append the results to logs.md.

Exits with status 1 if any leakage is found.

Usage:
    python split_dataset.py
    python split_dataset.py --threshold 0.85 --seed 7
"""
import argparse
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

from datasketch import MinHashLSH

from near_dedup import (DATA_DIR, TOKEN_RE, UnionFind, build_minhash,
                        cluster, jaccard, load_jsonl, lsh_candidates,
                        save_jsonl, score_pairs, shingles, snippet)

RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
# WikiDoc uses this one instruction on every row; its real question is in `input`.
GENERIC_INSTRUCTION = "answer this question truthfully"
# LSH searches this far below the Jaccard threshold. Questions are short, and a
# 0.1 margin was seen to miss pairs at the threshold; exact Jaccard still decides.
LSH_MARGIN = 0.3


# =============================================================================
# Section 1: Question text
# =============================================================================
def normalize(text: str) -> str:
    """Lower-cased words only, so case, spacing and punctuation don't matter."""
    return " ".join(TOKEN_RE.findall(text.lower()))


def question(row: dict) -> str:
    q = normalize(row["instruction"])
    return normalize(row["input"]) if q == GENERIC_INSTRUCTION else q


# =============================================================================
# Section 2: Group near-duplicate questions and identical answers
# =============================================================================
def group_rows(rows: list[dict], args) -> list[list[int]]:
    by_question = defaultdict(list)  # exact duplicates share a key
    for i, r in enumerate(rows):
        by_question[question(r)].append(i)
    questions = list(by_question)

    sets = [shingles(q, args.ngram) for q in questions]
    hashes = [build_minhash(s, args.num_perm, args.minhash_seed) for s in sets]
    # lsh_candidates already subtracts 0.1 from the threshold it is given.
    candidates = lsh_candidates(hashes, args.threshold - LSH_MARGIN + 0.1, args.num_perm)
    scores = score_pairs(candidates, sets)
    clusters = cluster(len(questions), scores, args.threshold)

    root = {m: keep for keep, members in clusters.items() for m in members}
    uf = UnionFind(len(rows))
    for k, q in enumerate(questions):
        first = by_question[questions[root.get(k, k)]][0]
        for i in by_question[q]:
            uf.union(first, i)
    # Synonym questions ("Pinkeye" / "Conjunctivitis") often share one answer.
    first_with_answer = {}
    for i, r in enumerate(rows):
        uf.union(first_with_answer.setdefault(normalize(r["output"]), i), i)

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[uf.find(i)].append(i)
    return list(groups.values())


# =============================================================================
# Section 3: Assign groups to splits
# =============================================================================
def assign(rows: list[dict], groups: list[list[int]], seed: int) -> dict[str, list[int]]:
    """Give each group to the split furthest below its target, per source."""
    by_source = defaultdict(list)
    for g in groups:
        by_source[Counter(rows[i]["source"] for i in g).most_common(1)[0][0]].append(g)

    rng = random.Random(seed)
    splits = {name: [] for name in RATIOS}
    for source in sorted(by_source):
        source_groups = by_source[source]
        rng.shuffle(source_groups)
        total = sum(map(len, source_groups))
        filled = dict.fromkeys(RATIOS, 0)
        for g in source_groups:
            name = min(RATIOS, key=lambda s: filled[s] / (RATIOS[s] * total))
            splits[name].extend(g)
            filled[name] += len(g)
    for indices in splits.values():
        rng.shuffle(indices)
    return splits


# =============================================================================
# Section 4: Leakage check
# =============================================================================
def check_pair(rows_a: list[dict], rows_b: list[dict],
               args) -> tuple[list[str], list[tuple[str, str, float]], list[str]]:
    """Exact questions, near-duplicate questions and answers shared by two splits."""
    qa, qb = {question(r) for r in rows_a}, {question(r) for r in rows_b}
    exact = sorted(qa & qb)

    # Different seed from the grouping step, so its LSH misses aren't repeated.
    seed = args.minhash_seed + 1
    a, b = sorted(qa), sorted(qb)
    lsh = MinHashLSH(threshold=max(args.threshold - LSH_MARGIN, 0.05),
                     num_perm=args.num_perm)
    sets_a = [shingles(q, args.ngram) for q in a]
    for i, s in enumerate(sets_a):
        lsh.insert(i, build_minhash(s, args.num_perm, seed))
    near = []
    for q in b:
        s = shingles(q, args.ngram)
        for i in lsh.query(build_minhash(s, args.num_perm, seed)):
            score = jaccard(sets_a[i], s)
            if a[i] != q and score >= args.threshold:
                near.append((a[i], q, score))

    answers = sorted({normalize(r["output"]) for r in rows_a}
                     & {normalize(r["output"]) for r in rows_b})
    return exact, near, answers


# =============================================================================
# Section 5: Log
# =============================================================================
def write_log(path: Path, args, splits: dict[str, list[dict]], n_groups: int,
              leaks: dict) -> None:
    total = sum(map(len, splits.values()))
    sources = sorted({r["source"] for rows in splits.values() for r in rows})
    passed = not any(any(found) for found in leaks.values())
    lines = [
        f"## Split + leakage check: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        f"- Input: `{args.inp}` ({total:,} rows, {n_groups:,} groups)",
        f"- Output: `{args.out_dir}`",
        f"- Question near-duplicates: word {args.ngram}-grams, "
        f"num_perm={args.num_perm}, Jaccard >= {args.threshold}",
        f"- Split seed: {args.seed}",
        "",
        "| split | rows | share | " + " | ".join(s.split("/")[-1] for s in sources) + " |",
        "|---" * (3 + len(sources)) + "|",
    ]
    for name, rows in splits.items():
        c = Counter(r["source"] for r in rows)
        lines.append(f"| {name} | {len(rows):,} | {len(rows) / total:.1%} | "
                     + " | ".join(f"{c[s]:,}" for s in sources) + " |")
    lines += ["", f"### Leakage check: {'PASS' if passed else 'FAIL'}", "",
              "| splits | exact question | near_dup question | identical answer |",
              "|---|---|---|---|"]
    lines += [f"| {a} / {b} | {len(e)} | {len(n)} | {len(ans)} |"
              for (a, b), (e, n, ans) in leaks.items()]
    for (a, b), (exact, near, answers) in leaks.items():
        lines += [f"- {a}/{b} exact: {snippet(q)}" for q in exact]
        lines += [f"- {a}/{b} near_dup {s:.3f}: {snippet(x)} <> {snippet(y)}"
                  for x, y, s in near]
        lines += [f"- {a}/{b} identical answer: {snippet(x)}" for x in answers]
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default=str(DATA_DIR / "near_dedup.jsonl"))
    ap.add_argument("--out-dir", default=str(DATA_DIR / "splits"))
    ap.add_argument("--log", default=str(DATA_DIR / "logs.md"))
    ap.add_argument("--threshold", type=float, default=0.8,
                    help="question Jaccard threshold (default 0.8)")
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--num-perm", type=int, default=128)
    ap.add_argument("--minhash-seed", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42, help="split shuffle seed")
    args = ap.parse_args()

    # 1-2. Load and group
    rows = load_jsonl(Path(args.inp))
    groups = group_rows(rows, args)
    print(f"Loaded {len(rows):,} rows in {len(groups):,} groups "
          f"(largest {max(map(len, groups))})")

    # 3. Split and save
    out_dir = Path(args.out_dir)
    for name, indices in assign(rows, groups, args.seed).items():
        save_jsonl([rows[i] for i in indices], out_dir / f"{name}.jsonl")

    # 4. Check the files as written
    splits = {name: load_jsonl(out_dir / f"{name}.jsonl") for name in RATIOS}
    for name, split in splits.items():
        print(f"  {name:<5} {len(split):>5,}  ({len(split) / len(rows):.1%})")
    leaks = {(a, b): check_pair(splits[a], splits[b], args)
             for a, b in combinations(splits, 2)}
    for (a, b), (exact, near, answers) in leaks.items():
        print(f"  {a}/{b}: exact {len(exact)}, near_dup {len(near)}, "
              f"identical answers {len(answers)}")

    # 5. Log
    write_log(Path(args.log), args, splits, len(groups), leaks)
    failed = any(any(found) for found in leaks.values())
    print("Leakage check:", "FAIL" if failed else "PASS")
    sys.exit(failed)


if __name__ == "__main__":
    main()
