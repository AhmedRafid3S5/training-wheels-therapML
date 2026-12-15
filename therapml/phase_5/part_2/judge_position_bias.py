"""Phase 5 · Part 2 · Task 7 — Does the judge itself lose the middle?

context_strategies.py uses Qwen3-8B as the faithfulness judge. This script
measures whether the judge's verdict depends on WHERE the supporting
paragraph sits in its context.

1. Claims with a known answer. For each HotpotQA question, take one gold
   paragraph and one of its supporting sentences. Qwen3-8B writes
     TRUE : the sentence's fact in other words (supported by the paragraph)
     FALSE: the same claim with one detail changed (contradicted by it)
2. Control. Judge each claim with ONLY that paragraph as context. Keep the
   pair only if the judge gets both right; this removes badly written claims,
   so what is left measures position, not claim quality.
3. Sweep. Put the paragraph at fixed positions (start, 25%, 50%, 75%, end)
   among the question's distractors plus unrelated padding, and judge again.

A judge with no position bias says "yes" to every TRUE claim and "no" to
every FALSE claim at every position (the control is 100% by construction).

Start the judge first (from the project root):
    therapml/.venv-vllm/bin/vllm serve Qwen/Qwen3-8B --port 8000 \
        --max-model-len 8192 --gpu-memory-utilization 0.60

Then run:
    .venv/bin/python -m therapml.phase_5.part_2.judge_position_bias --n 100 --chunks 15
    .venv/bin/python -m therapml.phase_5.part_2.judge_position_bias --n 100 --chunks 30 --show-replies
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from therapml.phase_5.part_2 import plots
from therapml.phase_5.part_2.context_strategies import JUDGE, chat, load_hotpotqa, make_is_supported

CLAIM_PROMPT = """Paragraph:
{paragraph}

Sentence from it: {sentence}

Write two claims about the main fact in the sentence.
TRUE: the fact in your own words. Name people and things instead of using pronouns. It must be fully supported by the paragraph.
FALSE: the same claim with exactly one detail changed (a name, number, date or place) so that the paragraph contradicts it.

Reply with exactly two lines:
TRUE: ...
FALSE: ..."""


def short(text, width):
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def judge(claim, context):
    """One judge call. Returns (supported, reply)."""
    log = []
    supported = make_is_supported(log)(claim, context)
    return supported, log[0]["judge_reply"]


# ----------------------------------------------------------------------------
# Step 1: claims with a known answer
# ----------------------------------------------------------------------------

def make_pair(case):
    title = next(t for t in case["gold_titles"] if t in case["support"])
    paragraph = next(c for c in case["gold"] if c.split(":", 1)[0] == title)
    sentence = case["support"][title][0]
    reply = chat(JUDGE, CLAIM_PROMPT.format(paragraph=paragraph, sentence=sentence), max_tokens=200)
    true_claim = false_claim = None
    for line in reply.splitlines():
        line = line.strip()
        if line.upper().startswith("TRUE:"):
            true_claim = line[5:].strip()
        elif line.upper().startswith("FALSE:"):
            false_claim = line[6:].strip()
    if not true_claim or not false_claim:
        return None
    return {"case": case, "title": title, "paragraph": paragraph,
            "true": true_claim, "false": false_claim}


# ----------------------------------------------------------------------------
# Step 2: control (paragraph alone)
# ----------------------------------------------------------------------------

def control(pair):
    yes_true, _ = judge(pair["true"], pair["paragraph"])
    yes_false, _ = judge(pair["false"], pair["paragraph"])
    pair["control_ok"] = yes_true and not yes_false
    return pair


# ----------------------------------------------------------------------------
# Step 3: the position sweep
# ----------------------------------------------------------------------------

def sweep_job(job):
    pair, fraction, kind = job
    distractors = pair["distractors"]
    p = round(fraction * len(distractors))
    chunks = distractors[:p] + [pair["paragraph"]] + distractors[p:]
    claim = pair[kind]
    supported, reply = judge(claim, "\n\n".join(chunks))
    return {
        "title": pair["title"], "kind": kind, "claim": claim,
        "position": p, "n_chunks": len(chunks), "fraction": fraction,
        "supported": supported, "right": supported == (kind == "true"),
        "judge_reply": reply,
    }


def run_parallel(fn, jobs, workers, on_result):
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, j) for j in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            on_result(i, len(jobs), result, results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="HotpotQA questions (one claim pair each)")
    parser.add_argument("--chunks", type=int, default=15, help="paragraphs in the judge's context")
    parser.add_argument("--positions", default="0,0.25,0.5,0.75,1",
                        help="where to put the supporting paragraph, as fractions of the context")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--judge-url", default=JUDGE["url"])
    parser.add_argument("--judge-model", default=JUDGE["model"])
    parser.add_argument("--show-replies", action="store_true", help="print every judge reply in full")
    parser.add_argument("--out", default=None, help="JSONL path (default: bench_results/judge_position_bias_<chunks>.jsonl)")
    args = parser.parse_args()
    JUDGE.update(url=args.judge_url, model=args.judge_model)
    out = args.out or f"bench_results/judge_position_bias_{args.chunks}.jsonl"
    plot_path = out.replace(".jsonl", ".png")
    fractions = [float(f) for f in args.positions.split(",")]

    # +1: the case has 2 gold paragraphs, but only ONE goes into the context
    # (the other may also mention the claim's subject), so the context is
    # 1 supporting paragraph + (chunks - 1) distractors.
    cases = load_hotpotqa(args.n, args.seed, args.chunks + 1)
    print(f"Judge: {JUDGE['model']}   {len(cases)} questions   context = {args.chunks} paragraphs\n", flush=True)

    # Step 1 ------------------------------------------------------------------
    print("== Step 1: writing a TRUE and a FALSE claim for each question ==", flush=True)

    def show_pair(i, total, pair, _):
        if pair is None:
            print(f"[claims {i:>3}/{total}] (could not parse the reply, skipped)", flush=True)
            return
        print(f"[claims {i:>3}/{total}] {short(pair['title'], 28):<28} "
              f"TRUE: {short(pair['true'], 60)}  |  FALSE: {short(pair['false'], 60)}", flush=True)

    pairs = [p for p in run_parallel(make_pair, cases, args.workers, show_pair) if p]

    # Step 2 ------------------------------------------------------------------
    print("\n== Step 2: control - judge each claim with ONLY its paragraph ==", flush=True)

    def show_control(i, total, pair, _):
        mark = "kept" if pair["control_ok"] else "DROPPED"
        print(f"[control {i:>3}/{total}] {short(pair['title'], 28):<28} {mark}", flush=True)

    pairs = run_parallel(control, pairs, args.workers, show_control)
    kept = [p for p in pairs if p["control_ok"]]
    print(f"\nControl: {len(kept)} of {len(pairs)} claim pairs judged right on the paragraph alone; "
          f"only those go into the sweep.", flush=True)

    for pair in kept:
        rng = random.Random(f"{args.seed}-{pair['title']}")  # a str seed is stable across runs
        distractors = list(pair["case"]["distractors"])
        rng.shuffle(distractors)  # same order at every position, so only the position changes
        pair["distractors"] = distractors[: args.chunks - 1]

    # Step 3 ------------------------------------------------------------------
    jobs = [(pair, f, kind) for pair in kept for f in fractions for kind in ("true", "false")]
    print(f"\n== Step 3: sweep - {len(jobs)} judge calls "
          f"({len(kept)} pairs x {len(fractions)} positions x TRUE/FALSE) ==", flush=True)
    checkpoint = max(1, len(jobs) // 10)

    def show_sweep(i, total, r, done):
        verdict = "yes" if r["supported"] else "no "
        mark = "✓" if r["right"] else "✗ WRONG"
        print(f"[{i:>4}/{total}] pos {r['position']:>2}/{r['n_chunks'] - 1} | {r['kind'].upper():<5} → {verdict} {mark:<8}"
              f"| {short(r['claim'], 70)}", flush=True)
        if args.show_replies or not r["right"]:
            print(f"           claim: {r['claim']}", flush=True)
            print(f"           judge: {short(r['judge_reply'], 300)}", flush=True)
        if i % checkpoint == 0 or i == total:
            t = [x for x in done if x["kind"] == "true"]
            f = [x for x in done if x["kind"] == "false"]
            print(f"   --- {i}/{total} done: TRUE judged yes {sum(x['supported'] for x in t)}/{len(t)}, "
                  f"FALSE judged no {sum(not x['supported'] for x in f)}/{len(f)} ---", flush=True)

    results = run_parallel(sweep_job, jobs, args.workers, show_sweep)

    with open(out, "w") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    # Summary -----------------------------------------------------------------
    positions = sorted({r["position"] for r in results})
    last = args.chunks - 1
    print(f"\nJudge position bias: {JUDGE['model']}, {args.chunks} paragraphs, {len(kept)} claim pairs\n")
    print("| Position of the supporting paragraph | TRUE judged yes | 95% CI | FALSE judged no | 95% CI |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    print(f"| control (paragraph alone) | {len(kept)}/{len(kept)} | - | {len(kept)}/{len(kept)} | - |")
    rows = {"true": [], "false": []}
    for p in positions:
        cells = []
        for kind in ("true", "false"):
            rs = [r for r in results if r["position"] == p and r["kind"] == kind]
            right = sum(r["right"] for r in rs)
            lo, hi = plots.wilson(right, len(rs))
            rows[kind].append((p, right / len(rs), lo, hi))
            cells.append(f"{right}/{len(rs)} ({right / len(rs):.2f}) | [{lo:.2f}, {hi:.2f}]")
        print(f"| {p} of 0-{last} | {cells[0]} | {cells[1]} |")

    fig, (ax,) = plots.figure(1)
    labels = {"true": "TRUE claims judged supported", "false": "FALSE claims judged unsupported"}
    ends = []
    for color, kind in zip(plots.SERIES, ("true", "false")):
        xs = [r[0] for r in rows[kind]]
        ends.append(plots.line(ax, xs, [r[1] for r in rows[kind]], [r[2] for r in rows[kind]],
                               [r[3] for r in rows[kind]], color, labels[kind]))
    lowest = min(r[2] for kind in rows for r in rows[kind])
    ax.set_ylim(max(0.0, lowest - 0.05), 1.02)
    ax.set_xlim(-0.5, last + last * 0.45)  # room on the right for the end labels
    ax.set_xticks(positions)
    plots.label_ends(ax, ends)
    plots.style(ax, "", f"Position of the supporting paragraph (0 = first, {last} = last)",
                "Share of claims judged correctly")
    plots.save(fig, plot_path,
               f"Does the judge lose the middle? {JUDGE['model']}, {args.chunks} paragraphs",
               f"{len(kept)} HotpotQA claim pairs that the judge got right on the paragraph alone. "
               f"Shaded: 95% Wilson interval.",
               legend_ax=ax)
    print(f"\nPlot: {plot_path}\nPer-call results (with judge replies): {out}")


if __name__ == "__main__":
    main()
