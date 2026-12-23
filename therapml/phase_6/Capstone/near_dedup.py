#!/usr/bin/env python3
"""Near-duplicate removal with MinHash + LSH (datasketch).

Background: Lee et al. 2021, "Deduplicating Training Data Makes Language
Models Better" -- near-duplicate examples inflate memorisation and leak
between train/test splits, so we cluster them and keep one per cluster.

Pipeline (each step is one section below):
  1. Load rows from JSONL.
  2. Shingle each row's text into word n-grams (default 3-grams).
  3. Build a MinHash signature per row.
  4. Query MinHashLSH for candidate pairs.
  5. Verify candidates with exact Jaccard on the shingle sets.
  6. Cluster verified pairs (union-find), keep one row per cluster.
  7. Collect boundary pairs (Jaccard near the threshold) for inspection.
  8. Write the deduplicated JSONL and append a run log to logs.md
     (removed rows have reason `near_dup`).

Usage:
    python near_dedup.py
    python near_dedup.py --threshold 0.9 --ngram 3
    python near_dedup.py --in data/combined.jsonl --out data/near_dedup.jsonl
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from datasketch import MinHash, MinHashLSH

DATA_DIR = Path(__file__).resolve().parent / "data"
TEXT_FIELDS = ("instruction", "input", "output")
REASON = "near_dup"


# =============================================================================
# Section 1: Load
# =============================================================================
def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def row_text(row: dict, fields: tuple[str, ...]) -> str:
    """The text compared for near-duplication: the chosen fields joined."""
    return "\n".join(str(row.get(k) or "") for k in fields)


# =============================================================================
# Section 2: Shingling (word n-grams)
# =============================================================================
TOKEN_RE = re.compile(r"\w+")


def shingles(text: str, n: int) -> set[str]:
    """Lower-cased word n-grams. Texts shorter than n words become one shingle."""
    tokens = TOKEN_RE.findall(text.lower())
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


# =============================================================================
# Section 3: MinHash signatures
# =============================================================================
def build_minhash(shingle_set: set[str], num_perm: int, seed: int) -> MinHash:
    m = MinHash(num_perm=num_perm, seed=seed)
    for s in shingle_set:
        m.update(s.encode("utf-8"))
    return m


# =============================================================================
# Section 4: LSH candidate pairs
# =============================================================================
def lsh_candidates(minhashes: list[MinHash], threshold: float,
                   num_perm: int) -> set[tuple[int, int]]:
    """Pairs (i, j), i < j, that share at least one LSH band.

    LSH is approximate: it may miss some pairs above the threshold and return
    some below it, so candidates are verified in Section 5. The LSH threshold
    is set a little below the real one so fewer true pairs are missed.
    """
    lsh = MinHashLSH(threshold=max(threshold - 0.1, 0.05), num_perm=num_perm)
    for i, m in enumerate(minhashes):
        lsh.insert(i, m)
    pairs = set()
    for i, m in enumerate(minhashes):
        for j in lsh.query(m):
            if j != i:
                pairs.add((min(i, j), max(i, j)))
    return pairs


# =============================================================================
# Section 5: Verify with exact Jaccard
# =============================================================================
def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def score_pairs(pairs: set[tuple[int, int]],
                shingle_sets: list[set[str]]) -> dict[tuple[int, int], float]:
    return {(i, j): jaccard(shingle_sets[i], shingle_sets[j]) for i, j in pairs}


# =============================================================================
# Section 6: Cluster (union-find) and keep one per cluster
# =============================================================================
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Smaller index becomes root, so the earliest row is the keeper.
            self.parent[max(ra, rb)] = min(ra, rb)


def cluster(n: int, scores: dict[tuple[int, int], float],
            threshold: float) -> dict[int, list[int]]:
    """Clusters of size > 1, keyed by the kept row (the lowest index)."""
    uf = UnionFind(n)
    for (i, j), s in scores.items():
        if s >= threshold:
            uf.union(i, j)
    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(uf.find(i), []).append(i)
    return {root: members for root, members in clusters.items() if len(members) > 1}


# =============================================================================
# Section 7: Boundary pairs for manual inspection
# =============================================================================
def boundary_pairs(scores: dict[tuple[int, int], float], threshold: float,
                   margin: float) -> list[tuple[int, int, float]]:
    """Pairs with Jaccard within +/- margin of the threshold, closest first."""
    near = [(i, j, s) for (i, j), s in scores.items() if abs(s - threshold) <= margin]
    return sorted(near, key=lambda t: abs(t[2] - threshold))


def merge_status(i: int, j: int, s: float, threshold: float,
                 root: dict[int, int]) -> str:
    """Whether two rows ended up in the same cluster, and how.

    `root` maps each clustered row to its kept row; a row missing from it is
    alone, so it counts as its own root.
    """
    if root.get(i, i) != root.get(j, j):
        return "no"
    return "yes" if s >= threshold else "via cluster"


def snippet(text: str, width: int = 160) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text[:width] + ("..." if len(text) > width else "")


# =============================================================================
# Section 8: Write output and log
# =============================================================================
def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_log(log_path: Path, args, n_in: int, n_out: int,
              clusters: dict[int, list[int]], scores: dict[tuple[int, int], float],
              boundary: list[tuple[int, int, float]], texts: list[str],
              n_candidates: int) -> None:
    removed = sorted((m, keep) for keep, members in clusters.items()
                     for m in members if m != keep)
    lines = [
        f"## Near-dedup run: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        f"- Input: `{args.inp}` ({n_in:,} rows)",
        f"- Output: `{args.out}` ({n_out:,} rows)",
        f"- Fields compared: {', '.join(args.fields)}",
        f"- Shingles: word {args.ngram}-grams, MinHash num_perm={args.num_perm}",
        f"- Jaccard threshold: {args.threshold}",
        f"- LSH candidate pairs: {n_candidates:,}",
        f"- Clusters with near-duplicates: {len(clusters):,}",
        f"- Rows removed (`{REASON}`): {len(removed):,}",
        "",
        "Rows are 0-based line numbers in the input file. "
        "The lowest-numbered row in each cluster is kept.",
        "",
        "### Removed rows",
        "",
        "| removed_row | kept_row | jaccard | reason |",
        "|---|---|---|---|",
    ]
    for m, keep in removed:
        pair = (min(m, keep), max(m, keep))
        # Within a cluster a row may link to the keeper only through other
        # members (chaining), so its direct Jaccard can be below the threshold.
        if pair in scores and scores[pair] >= args.threshold:
            s = f"{scores[pair]:.3f}"
        elif pair in scores:
            s = f"{scores[pair]:.3f} (via cluster)"
        else:
            s = "via cluster"
        lines.append(f"| {m} | {keep} | {s} | {REASON} |")

    lines += [
        "",
        f"### Boundary pairs (threshold {args.threshold} +/- {args.margin}), "
        f"top {min(len(boundary), args.show_boundary)} of {len(boundary)}",
        "",
        "| row_a | row_b | jaccard | merged | text_a | text_b |",
        "|---|---|---|---|---|---|",
    ]
    root = {m: keep for keep, members in clusters.items() for m in members}
    for i, j, s in boundary[:args.show_boundary]:
        merged = merge_status(i, j, s, args.threshold, root)
        lines.append(f"| {i} | {j} | {s:.3f} | {merged} | "
                     f"{snippet(texts[i])} | {snippet(texts[j])} |")
    lines.append("\n")

    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default=str(DATA_DIR / "combined.jsonl"))
    ap.add_argument("--out", default=str(DATA_DIR / "near_dedup.jsonl"))
    ap.add_argument("--log", default=str(DATA_DIR / "logs.md"))
    ap.add_argument("--fields", nargs="+", default=list(TEXT_FIELDS),
                    help="fields joined into the compared text")
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.85,
                    help="Jaccard threshold, 0.8-0.9 recommended (default 0.85)")
    ap.add_argument("--num-perm", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--margin", type=float, default=0.05,
                    help="boundary band around the threshold to inspect")
    ap.add_argument("--show-boundary", type=int, default=20,
                    help="boundary pairs to print and log")
    args = ap.parse_args()

    # 1. Load
    rows = load_jsonl(Path(args.inp))
    texts = [row_text(r, tuple(args.fields)) for r in rows]
    print(f"Loaded {len(rows):,} rows from {args.inp}")

    # 2. Shingle
    shingle_sets = [shingles(t, args.ngram) for t in texts]

    # 3. MinHash
    minhashes = [build_minhash(s, args.num_perm, args.seed) for s in shingle_sets]

    # 4. LSH candidates
    candidates = lsh_candidates(minhashes, args.threshold, args.num_perm)
    print(f"LSH candidate pairs: {len(candidates):,}")

    # 5. Exact Jaccard
    scores = score_pairs(candidates, shingle_sets)
    n_above = sum(s >= args.threshold for s in scores.values())
    print(f"Pairs with Jaccard >= {args.threshold}: {n_above:,}")

    # 6. Cluster and keep one per cluster
    clusters = cluster(len(rows), scores, args.threshold)
    drop = {m for keep, members in clusters.items() for m in members if m != keep}
    kept = [r for i, r in enumerate(rows) if i not in drop]
    print(f"Clusters: {len(clusters):,}  removed ({REASON}): {len(drop):,}  "
          f"kept: {len(kept):,}")

    # 7. Boundary pairs
    boundary = boundary_pairs(scores, args.threshold, args.margin)
    print(f"\nBoundary pairs (Jaccard {args.threshold} +/- {args.margin}): "
          f"{len(boundary):,}; closest {min(len(boundary), args.show_boundary)}:")
    root = {m: keep for keep, members in clusters.items() for m in members}
    for i, j, s in boundary[:args.show_boundary]:
        merged = merge_status(i, j, s, args.threshold, root)
        tag = {"yes": "MERGED", "via cluster": "MERGED via cluster",
               "no": "kept apart"}[merged]
        print(f"  [{s:.3f} {tag}] row {i} vs row {j}")
        print(f"      A: {snippet(texts[i], 120)}")
        print(f"      B: {snippet(texts[j], 120)}")

    # 8. Write output and log
    save_jsonl(kept, Path(args.out))
    write_log(Path(args.log), args, len(rows), len(kept), clusters, scores,
              boundary, texts, len(candidates))
    print(f"\nSaved {len(kept):,} rows -> {args.out}")
    print(f"Appended run log -> {args.log}")


if __name__ == "__main__":
    main()
