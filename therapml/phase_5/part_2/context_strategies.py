"""Phase 5 · Part 2 · Task 7 — "Lost in the Middle" on real data.

Same experiment as TestLostInTheMiddle in
tests/phase_5/part_2/test_context_engineering.py, with every fake replaced
by a real component:

| In the test                        | Here                                              |
| ---------------------------------- | ------------------------------------------------- |
| 6 made-up distractors + 1 fact     | HotpotQA (distractor): 10 Wikipedia paragraphs    |
|                                    | (2 gold, 8 distractors) + 5 unrelated paragraphs  |
|                                    | from other questions = 15 chunks                  |
| hand-set scores (gold = 0.95)      | cosine similarity from BAAI/bge-large-en-v1.5     |
| edge_reader                        | a SMALL reader model (default Qwen2.5-1.5B)       |
| _sentences + substring _supported  | Qwen3-8B: extracts claims, then judges each claim |
|                                    | (one-sentence reason, then a verdict)             |

For each question and each strategy:
  build_context -> small reader answers -> faithfulness(answer, judge_chunks, ...)

The judge always sees the same chunks in the same order (gold paragraphs
first), whatever the strategy. Only the reader sees the strategy's order, so
the judge's own position bias cannot favour one strategy.

Start two vLLM servers first (from the project root):
    therapml/.venv-vllm/bin/vllm serve Qwen/Qwen3-8B --port 8000 \
        --max-model-len 8192 --gpu-memory-utilization 0.60
    therapml/.venv-vllm/bin/vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8001 \
        --max-model-len 8192 --gpu-memory-utilization 0.20

Then run:
    .venv/bin/python -m therapml.phase_5.part_2.context_strategies --n 200
    .venv/bin/python -m therapml.phase_5.part_2.context_strategies --n 200 --gold-in-middle
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from datasets import load_dataset

from therapml.phase_5.part_1.embedding_benchmarks import make_embedding_model
from therapml.phase_5.part_1.rag import build_context, faithfulness

STRATEGIES = ["naive", "relevance_first", "relevance_last"]
EMBED_MODEL = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# filled in from the command line in main()
READER = {"url": "http://localhost:8001", "model": "Qwen/Qwen2.5-1.5B-Instruct"}
JUDGE = {"url": "http://localhost:8000", "model": "Qwen/Qwen3-8B"}


def chat(server, prompt, max_tokens):
    """One chat request to a vLLM server (same body as phase_3's ask(), but
    for any server and model, since the reader and judge are now different)."""
    body = {
        "model": server["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},  # Qwen3; ignored by others
    }
    response = requests.post(f"{server['url']}/v1/chat/completions", json=body)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


# ----------------------------------------------------------------------------
# 1. Data: one HotpotQA question = one "retrieval result" of 15 chunks
# ----------------------------------------------------------------------------

def paragraphs_of(row):
    """Turn a HotpotQA row into (title, "Title: text") pairs."""
    out = []
    for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
        out.append((title, f"{title}: {''.join(sents).strip()}"))
    return out


def load_hotpotqa(n, seed, n_chunks, gold_in_middle=False):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").shuffle(seed=seed)
    rows = ds.select(range(n))

    # paragraphs from questions we do NOT ask about: a pool of unrelated padding
    pool = []
    for row in ds.select(range(n, min(len(ds), 2 * n + 50))):
        pool.extend(paragraphs_of(row))

    cases = []
    for i, row in enumerate(rows):
        rng = random.Random(seed * 100_000 + i)
        gold_titles = set(row["supporting_facts"]["title"])
        gold, distractors = [], []
        for title, chunk in paragraphs_of(row):
            if title in gold_titles:
                gold.append(chunk)
            else:
                distractors.append(chunk)

        # the supporting sentences, e.g. {"Ashley Tisdale": ["She achieved ..."]}
        support = {}
        for title, sent_id in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]):
            sents = row["context"]["sentences"][row["context"]["title"].index(title)]
            if sent_id < len(sents):
                support.setdefault(title, []).append(sents[sent_id].strip())

        # pad up to n_chunks with paragraphs from other questions
        titles_here = set(row["context"]["title"])
        while len(gold) + len(distractors) < n_chunks:
            title, chunk = rng.choice(pool)
            if title not in titles_here:
                titles_here.add(title)
                distractors.append(chunk)

        if gold_in_middle:
            # like the test: bury the gold paragraphs in the middle of the list
            rng.shuffle(distractors)
            half = len(distractors) // 2
            chunks = distractors[:half] + gold + distractors[half:]
        else:
            # a relevance-blind order: everything shuffled
            chunks = gold + distractors
            rng.shuffle(chunks)

        cases.append({
            "question": row["question"],
            "answer": row["answer"],
            "chunks": chunks,                    # what the reader gets (in strategy order)
            "gold": gold,
            "gold_titles": [c.split(":", 1)[0] for c in gold],
            "distractors": distractors,
            "support": support,
            "judge_chunks": gold + distractors,  # what the judge gets, always this order
        })
    return cases


# ----------------------------------------------------------------------------
# 2. Retriever scores: cosine(question, chunk) with a real embedding model
# ----------------------------------------------------------------------------

def add_scores(cases, embed_fn):
    for case in cases:
        q = embed_fn([BGE_QUERY_PREFIX + case["question"]])[0]
        docs = embed_fn(case["chunks"])
        q = q / np.linalg.norm(q)
        docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)
        case["scores"] = (docs @ q).tolist()


# ----------------------------------------------------------------------------
# 3. The LLM pieces: reader (small model), claim extractor and judge (Qwen3-8B)
# ----------------------------------------------------------------------------

def read(question, context):
    prompt = (
        "Answer the question using only the context below. "
        "Reply with one short sentence.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )
    return chat(READER, prompt, max_tokens=128)


EXTRACT_PROMPT = """Question: {question}
Answer: {answer}

List the factual claims that the answer makes.

Rules:
- Each claim must make sense on its own. For that you may copy wording from the question, such as "the director of Jaws".
- Never add a name, number, date or fact that appears in neither the question nor the answer. Do not use your own knowledge.
- Keep each claim whole: do not cut it into pieces that lose who or what it is about.
- If the answer makes no factual claim (for example, it says the context does not contain the answer), write NONE.

Example 1
Question: The director of Jaws was born in which city?
Answer: The director of Jaws, Steven Spielberg, was born in Cincinnati.
Claims:
The director of Jaws is Steven Spielberg.
Steven Spielberg was born in Cincinnati.

Example 2 (the answer gives no name, so the claim gives no name)
Question: The director of Jaws was born in which city?
Answer: The director of Jaws was born in Cincinnati.
Claims:
The director of Jaws was born in Cincinnati.

Now write the claims for the answer above, one per line, with no numbering or bullets.
Claims:"""


def make_extract_claims(question):
    """run_faithfulness only passes the answer, but a short answer such as
    "Yes, both are American." needs the question to become a standalone claim,
    so the question is baked in here (as Ragas does)."""
    def extract_claims(answer):
        if not answer.strip():
            return []
        text = chat(JUDGE, EXTRACT_PROMPT.format(question=question, answer=answer), max_tokens=256)
        claims = []
        for line in text.splitlines():
            line = line.strip().lstrip("-*0123456789.) ").strip()
            if line and line.upper() != "NONE" and line.lower() != "claims:":
                claims.append(line)
        return claims
    return extract_claims


JUDGE_PROMPT = """Passages:
{context}

Claim: {claim}

Is the claim supported by the passages?

Rules:
- Use only the passages. Ignore anything you know from elsewhere.
- The claim is supported if the passages, taken together, state it or clearly imply it. You may combine facts from different passages (for example, one passage says who voiced a character and another says what that person is famous for).
- If any part of the claim is missing from the passages or contradicts them, it is not supported.

Explain in one or two sentences, then end with a last line that is exactly VERDICT: yes or VERDICT: no"""


def make_is_supported(log):
    """is_supported(claim, context) for run_faithfulness, which also records
    every claim, the judge's reason and its verdict in *log*."""
    def is_supported(claim, context):
        reply = chat(JUDGE, JUDGE_PROMPT.format(context=context, claim=claim), max_tokens=200)
        # read the LAST "VERDICT:" in the reply; no verdict counts as "no"
        tail = reply.lower().rsplit("verdict:", 1)
        supported = len(tail) == 2 and tail[1].strip().startswith("yes")
        log.append({"claim": claim, "supported": supported, "judge_reply": reply})
        return supported
    return is_supported


# ----------------------------------------------------------------------------
# Context budget: which chunks fit into the prompt
# ----------------------------------------------------------------------------

def context_budget(chunks, scores, budget, encode, decode):
    # visit the chunks from most to least relevant; sorted() is stable,
    # so chunks with equal scores keep their given order
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])

    selected = []
    remaining = budget
    for i in order:
        tokens = encode(chunks[i])
        if len(tokens) <= remaining:
            # the whole chunk fits: take it and shrink the budget
            selected.append(chunks[i])
            remaining -= len(tokens)
        else:
            # it does not fit: take as many of its first tokens as still fit
            # (if any room is left), then stop
            if remaining > 0:
                selected.append(decode(tokens[:remaining]))
            break
    return selected


# ----------------------------------------------------------------------------
# RAG evaluation metrics (Ragas-style)
# ----------------------------------------------------------------------------

def context_precision(retrieved, relevant):
    # walk down the ranking; at every relevant item, note precision@k
    # (how many of the first k items were relevant), then average these notes
    hits = 0
    total = 0.0
    for k, item in enumerate(retrieved, start=1):
        if item in relevant:
            hits += 1
            total += hits / k
    if hits == 0:
        return 0.0
    return total / hits


def context_recall(retrieved, relevant):
    # which share of the relevant items did we retrieve?
    if len(relevant) == 0:
        return 0.0
    found = [item for item in relevant if item in retrieved]
    return len(found) / len(relevant)


def answer_relevancy(question, answer, generate_questions, embed_fn, n=3):
    # ask for n questions that the answer would answer, then see how close
    # they are to the real question (cosine similarity of the embeddings)
    generated = generate_questions(answer, n)
    vectors = np.array(embed_fn([question] + generated), dtype=float)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    question_vector = vectors[0]
    similarities = vectors[1:] @ question_vector
    return float(similarities.mean())


# ----------------------------------------------------------------------------
# 4. One job = one question under one strategy
# ----------------------------------------------------------------------------

def order_by_strategy(chunks, scores, strategy):
    """The chunks as a list, in the order build_context puts them.
    Trick: order the chunk *indices* with the same function."""
    ids = [str(i) for i in range(len(chunks))]
    order = build_context(ids, scores, strategy, separator=",").split(",")
    return [chunks[int(i)] for i in order]


def answer_and_score(case, chunks):
    """The reader answers from *chunks* (already in the order it should see
    them); Qwen3-8B scores the answer's faithfulness."""
    answer = read(case["question"], "\n\n".join(chunks))
    log = []
    faith = faithfulness(
        answer,
        case["judge_chunks"],  # fixed order for the judge, whatever the reader saw
        make_extract_claims(case["question"]),
        make_is_supported(log),
    )
    return {
        "question": case["question"],
        "gold_answer": case["answer"],
        "answer": answer,
        "faithfulness": faith,
        "correct": case["answer"].lower() in answer.lower(),
        # where the reader saw the gold paragraphs (0 = first chunk)
        "gold_positions": [p for p, c in enumerate(chunks) if c in case["gold"]],
        "n_chunks": len(chunks),
        "claims": log,
    }


def run_one(job):
    case, strategy = job
    chunks = order_by_strategy(case["chunks"], case["scores"], strategy)
    result = answer_and_score(case, chunks)
    result["strategy"] = strategy
    return result


def edge_distance(r):
    """How far the gold paragraph closest to an edge is from that edge
    (0 = it is the first or the last chunk)."""
    last = r["n_chunks"] - 1
    return min(min(p, last - p) for p in r["gold_positions"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="number of HotpotQA questions")
    parser.add_argument("--chunks", type=int, default=15, help="chunks per question (10 + padding)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16, help="parallel requests to vLLM")
    parser.add_argument("--gold-in-middle", action="store_true",
                        help="put the 2 gold paragraphs in the middle of the naive order")
    parser.add_argument("--reader-url", default=READER["url"])
    parser.add_argument("--reader-model", default=READER["model"])
    parser.add_argument("--judge-url", default=JUDGE["url"])
    parser.add_argument("--judge-model", default=JUDGE["model"])
    parser.add_argument("--out", default="bench_results/context_strategies_hotpotqa.jsonl")
    args = parser.parse_args()
    READER.update(url=args.reader_url, model=args.reader_model)
    JUDGE.update(url=args.judge_url, model=args.judge_model)

    cases = load_hotpotqa(args.n, args.seed, args.chunks, args.gold_in_middle)
    add_scores(cases, make_embedding_model(EMBED_MODEL))

    # how good is the retriever? (relevance ordering only helps if scores are right)
    hits = 0
    for case in cases:
        top2 = sorted(range(len(case["chunks"])), key=lambda i: -case["scores"][i])[:2]
        hits += sum(case["chunks"][i] in case["gold"] for i in top2) / 2
    print(f"\nRetriever: {hits / len(cases):.2f} of the gold paragraphs are in its top 2")

    jobs = [(case, s) for case in cases for s in STRATEGIES]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_one, jobs))

    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    order_name = "gold in the middle" if args.gold_in_middle else "shuffled"
    print(f"\nReader: {READER['model']}   Judge: {JUDGE['model']}")
    print(f"{len(cases)} questions x {args.chunks} chunks, naive order = {order_name}\n")
    print(f"| Strategy | Faithfulness | No claims | Answer correct | Mean gold position (0-{args.chunks - 1}) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for s in STRATEGIES:
        rows = [r for r in results if r["strategy"] == s]
        faith = [r["faithfulness"] for r in rows]
        no_claims = sum(np.isnan(faith))
        correct = np.mean([r["correct"] for r in rows])
        position = np.mean([p for r in rows for p in r["gold_positions"]])
        print(f"| {s} | {np.nanmean(faith):.3f} | {no_claims} | {correct:.2f} | {position:.1f} |")

    # the lost-in-the-middle curve: results by where the gold paragraph sat
    print("\nAll jobs, by how far the gold paragraph nearest an edge was from that edge:\n")
    print("| Distance from edge | Jobs | Faithfulness | Answer correct |")
    print("| :--- | :---: | :---: | :---: |")
    for name, low, high in [("0-1 (at an edge)", 0, 1), ("2-3", 2, 3), ("4+ (middle)", 4, 99)]:
        rows = [r for r in results if low <= edge_distance(r) <= high]
        if not rows:
            continue
        faith = np.nanmean([r["faithfulness"] for r in rows])
        correct = np.mean([r["correct"] for r in rows])
        print(f"| {name} | {len(rows)} | {faith:.3f} | {correct:.2f} |")
    print(f"\nPer-question results (with claims and judge replies): {args.out}")


if __name__ == "__main__":
    main()
