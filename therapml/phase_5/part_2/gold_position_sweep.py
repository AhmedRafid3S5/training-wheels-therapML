"""Phase 5 · Part 2 · Task 7 — Accuracy by position of the gold paragraphs.

The "Lost in the Middle" curve (Liu et al., 2023) for a small reader:
for every HotpotQA question, the 2 gold paragraphs are placed together, as
one block, at fixed positions in the reader's context (start, 25%, 50%, 75%,
end). The distractors stay in the same order at every position, so the only
thing that changes between the runs of one question is where the gold sits.

For reference, the same questions are also run with the chunks ordered by
the retriever (relevance_first / relevance_last from context_strategies.py);
they are drawn as dashed lines.

Every answer is checked for the gold answer string (accuracy) and scored by
Qwen3-8B for faithfulness, exactly as in context_strategies.py.

Start two vLLM servers first (from the project root):
    therapml/.venv-vllm/bin/vllm serve Qwen/Qwen3-8B --port 8000 \
        --max-model-len 8192 --gpu-memory-utilization 0.60
    therapml/.venv-vllm/bin/vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8001 \
        --max-model-len 8192 --gpu-memory-utilization 0.20

Then run:
    .venv/bin/python -m therapml.phase_5.part_2.gold_position_sweep --n 200 --chunks 15
    .venv/bin/python -m therapml.phase_5.part_2.gold_position_sweep --n 200 --chunks 30 --show-claims
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from therapml.phase_5.part_1.embedding_benchmarks import make_embedding_model
from therapml.phase_5.part_2 import plots
from therapml.phase_5.part_2.context_strategies import (
    EMBED_MODEL, JUDGE, READER, add_scores, answer_and_score, load_hotpotqa, order_by_strategy,
)

REFERENCES = ["relevance_first", "relevance_last"]


def short(text, width):
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def gold_at(case, fraction):
    """The 2 gold paragraphs as one block at *fraction* of the context."""
    d = case["sweep_distractors"]
    p = round(fraction * len(d))
    return d[:p] + case["gold"] + d[p:]


def run_job(job):
    case, label, chunks = job
    result = answer_and_score(case, chunks)
    result["label"] = label
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="number of HotpotQA questions")
    parser.add_argument("--chunks", type=int, default=15, help="paragraphs in the reader's context")
    parser.add_argument("--positions", default="0,0.25,0.5,0.75,1",
                        help="where to put the gold block, as fractions of the context")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-references", action="store_true",
                        help="skip the relevance_first / relevance_last reference runs")
    parser.add_argument("--reader-url", default=READER["url"])
    parser.add_argument("--reader-model", default=READER["model"])
    parser.add_argument("--judge-url", default=JUDGE["url"])
    parser.add_argument("--judge-model", default=JUDGE["model"])
    parser.add_argument("--show-claims", action="store_true",
                        help="print every claim with the judge's verdict and reason")
    parser.add_argument("--out", default=None,
                        help="JSONL path (default: bench_results/gold_position_<reader>_<chunks>.jsonl)")
    args = parser.parse_args()
    READER.update(url=args.reader_url, model=args.reader_model)
    JUDGE.update(url=args.judge_url, model=args.judge_model)
    reader_name = READER["model"].split("/")[-1]
    out = args.out or f"bench_results/gold_position_{reader_name}_{args.chunks}.jsonl"
    plot_path = out.replace(".jsonl", ".png")
    fractions = [float(f) for f in args.positions.split(",")]

    cases = load_hotpotqa(args.n, args.seed, args.chunks)
    for i, case in enumerate(cases):
        # one fixed distractor order per question, used at every position
        rng = random.Random(f"{args.seed}-sweep-{i}")
        case["sweep_distractors"] = list(case["distractors"])
        rng.shuffle(case["sweep_distractors"])
    if not args.no_references:
        print(f"Scoring chunks with {EMBED_MODEL} for the reference strategies...", flush=True)
        add_scores(cases, make_embedding_model(EMBED_MODEL))

    jobs = []
    for case in cases:
        for f in fractions:
            jobs.append((case, f"gold@{f:.2f}", gold_at(case, f)))
        if not args.no_references:
            for s in REFERENCES:
                jobs.append((case, s, order_by_strategy(case["chunks"], case["scores"], s)))

    print(f"\nReader: {READER['model']}   Judge: {JUDGE['model']}")
    print(f"{len(cases)} questions x {args.chunks} paragraphs, gold block at {fractions}"
          f"{'' if args.no_references else ' + ' + ', '.join(REFERENCES)} = {len(jobs)} jobs\n", flush=True)

    checkpoint = max(1, len(jobs) // 10)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_job, j) for j in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            results.append(r)
            gp = r["gold_positions"]
            where = f"gold @ {min(gp)}-{max(gp)}" if gp else "gold @ -"
            mark = "✓" if r["correct"] else "✗"
            faith = "  nan" if r["faithfulness"] != r["faithfulness"] else f"{r['faithfulness']:.2f}"
            print(f"[{i:>4}/{len(jobs)}] {r['label']:<15} {where:<12} {mark} faith {faith} "
                  f"| Q: {short(r['question'], 45)} | A: {short(r['answer'], 70)}", flush=True)
            if args.show_claims:
                for c in r["claims"]:
                    v = "yes" if c["supported"] else "no "
                    print(f"           claim [{v}] {short(c['claim'], 80)}", flush=True)
                    print(f"                 judge: {short(c['judge_reply'], 220)}", flush=True)
            if i % checkpoint == 0 or i == len(jobs):
                acc = sum(x["correct"] for x in results) / len(results)
                print(f"   --- {i}/{len(jobs)} done, accuracy so far {acc:.2f} ---", flush=True)

    with open(out, "w") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    # Summary -----------------------------------------------------------------
    last = args.chunks - 1
    print(f"\nReader: {READER['model']}, {len(cases)} questions x {args.chunks} paragraphs\n")
    print("| Gold block at | Jobs | Answer correct | 95% CI | Faithfulness | 95% CI | No claims |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    curve, refs = [], {}
    for label in [f"gold@{f:.2f}" for f in fractions] + ([] if args.no_references else REFERENCES):
        rs = [r for r in results if r["label"] == label]
        correct = sum(r["correct"] for r in rs)
        a_lo, a_hi = plots.wilson(correct, len(rs))
        f_m, f_lo, f_hi = plots.mean_ci([r["faithfulness"] for r in rs])
        no_claims = sum(r["faithfulness"] != r["faithfulness"] for r in rs)
        if label.startswith("gold@"):
            pos = min(rs[0]["gold_positions"])
            name = f"positions {pos}-{pos + 1} of 0-{last}"
            curve.append((pos, correct / len(rs), a_lo, a_hi, f_m, f_lo, f_hi))
        else:
            name = f"{label} (retriever order)"
            refs[label] = (correct / len(rs), f_m)
        print(f"| {name} | {len(rs)} | {correct / len(rs):.2f} | [{a_lo:.2f}, {a_hi:.2f}] "
              f"| {f_m:.3f} | [{f_lo:.3f}, {f_hi:.3f}] | {no_claims} |")

    fig, (ax_acc, ax_faith) = plots.figure(2)
    xs = [c[0] for c in curve]
    ends_acc = [plots.line(ax_acc, xs, [c[1] for c in curve], [c[2] for c in curve],
                           [c[3] for c in curve], plots.SERIES[0], "gold at fixed position")]
    ends_faith = [plots.line(ax_faith, xs, [c[4] for c in curve], [c[5] for c in curve],
                             [c[6] for c in curve], plots.SERIES[0], "gold at fixed position")]
    for color, s in zip(plots.SERIES[1:], refs):
        ends_acc.append(plots.reference(ax_acc, refs[s][0], color, f"{s} (retriever order)", xs[0], xs[-1]))
        ends_faith.append(plots.reference(ax_faith, refs[s][1], color, f"{s} (retriever order)", xs[0], xs[-1]))
    panels = ((ax_acc, ends_acc, "Answer correct (gold answer in the reply)", "Share of answers"),
              (ax_faith, ends_faith, "Faithfulness (judged by Qwen3-8B)", "Mean faithfulness"))
    for ax, ends, title, ylabel in panels:
        ax.set_xticks(xs)
        ax.set_xlim(-0.5, last + last * 0.75)  # room on the right for the end labels
        ax.set_ylim(0, 1.02)
        plots.style(ax, title, f"Position of the 2 gold paragraphs (0 = first, {last} = last)", ylabel)
        plots.label_ends(ax, ends)
    plots.save(fig, plot_path,
               f"Lost in the middle? {READER['model']}, {args.chunks} paragraphs, {len(cases)} HotpotQA questions",
               "Shaded: 95% interval (Wilson for accuracy, normal for faithfulness). "
               "Dashed: the same questions with chunks ordered by the retriever (bge-large).",
               legend_ax=ax_acc)
    print(f"\nPlot: {plot_path}\nPer-answer results (with claims and judge replies): {out}")


if __name__ == "__main__":
    main()
