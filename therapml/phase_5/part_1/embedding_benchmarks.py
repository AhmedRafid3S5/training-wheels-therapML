from collections import defaultdict
from datasets import load_dataset
from collections.abc import Callable
import time
import numpy as np
from numpy.typing import NDArray

def recall_at_k(retrieved: list[list], relevant: list[set], k: int):
    if len(retrieved) != len(relevant):
        raise ValueError("Must have same length")
    if not retrieved or k <= 0:
        return 0.0

    total_recall = 0.0
    for ret, rel in zip(retrieved, relevant):
        if not rel:
            continue
        hits = len(set(ret[:k]) & set(rel)) # intersect of elements in the 2 sets of docs
        total_recall += hits / len(rel)

    return total_recall / len(retrieved) # Mean over all queries


def precision_at_k(retrieved: list[list], relevant: list[set], k: int):
    if len(retrieved) != len(relevant):
        raise ValueError("Must have same length")
    if not retrieved or k <= 0:
        return 0.0

    total_precision = 0.0
    for ret, rel in zip(retrieved, relevant):
        if not rel:
            continue
        hits = len(set(ret[:k]) & set(rel)) # intersect of elements in the 2 sets of docs
        total_precision += hits / k

    return total_precision / len(retrieved) # Mean over all queries


def preview_dataset():

    """Get a quick view of the dataset and what it contains"""

    corpus_ds  = load_dataset("mteb/NarrativeQARetrieval", "corpus", split="test")
    queries_ds = load_dataset("mteb/NarrativeQARetrieval", "queries", split="test")
    qrels_ds   = load_dataset("mteb/NarrativeQARetrieval", "qrels", split="test")
    
    # --- Print first 5 raw rows of each split ---
    print("=== First 5 Corpus Rows (truncated text) ===")
    for i in range(min(5, len(corpus_ds))):
        row = corpus_ds[i]
        print(f"[{i}] _id={row['_id']!r}, title={row.get('title', '')!r}, text={row['text'][:120]!r}...")
    
    print("\n=== First 5 Queries Rows ===")
    for i in range(min(5, len(queries_ds))):
        print(f"[{i}] {queries_ds[i]}")
    
    print("\n=== First 5 Qrels Rows ===")
    for i in range(min(5, len(qrels_ds))):
        print(f"[{i}] {qrels_ds[i]}")
    
    # Map corpus _id -> integer index 0..N-1 for run_benchmark_embedder
    doc_id_to_idx = {row["_id"]: idx for idx, row in enumerate(corpus_ds)}
    documents = [row["text"] for row in corpus_ds]
    
    # Group relevant corpus indices per query_id
    qrel_map = defaultdict(set)
    for row in qrels_ds:
        if row["score"] > 0 and row["corpus-id"] in doc_id_to_idx:
            qrel_map[row["query-id"]].add(doc_id_to_idx[row["corpus-id"]])
    
    # Take a held-out slice (e.g., 200 queries) for quick benchmarking
    queries, relevant = [], []
    for row in queries_ds:
        qid = row["_id"]
        if qid in qrel_map:
            queries.append(row["text"])
            relevant.append(qrel_map[qid])
        if len(queries) >= 200:
            break
    
    # --- Print first 5 processed benchmark pairs ---
    print("\n=== First 5 Processed (Query -> Relevant Doc) Pairs ===")
    for i in range(min(5, len(queries))):
        rel_indices = sorted(relevant[i])
        first_doc_preview = documents[rel_indices[0]][:120] if rel_indices else ""
        print(f"[{i}] Query: {queries[i]}")
        print(f"    Relevant doc indices: {relevant[i]}")
        print(f"    Relevant doc preview: {first_doc_preview!r}...\n")


def benchmark_embedder(
    embed_fn: Callable[[list[str]], NDArray],
    documents: list[str],
    queries: list[str],
    relevant: list[set[int]],
    ks: tuple[int, ...] = (5, 10),
) -> dict:
    # 1. Embed all documents in ONE call and time that call
    t0 = time.perf_counter()
    doc_vecs = np.asarray(embed_fn(documents), dtype=np.float64)
    elapsed_sec = time.perf_counter() - t0

    num_docs, dim = doc_vecs.shape
    latency_ms_per_doc = (elapsed_sec * 1000.0) / num_docs if num_docs > 0 else 0.0

    # 2. Embed all queries
    query_vecs = np.asarray(embed_fn(queries), dtype=np.float64)

    # 3. Cosine similarity of raw vectors: (Q / ||Q||) @ (D / ||D||)^T
    doc_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    query_norms = np.linalg.norm(query_vecs, axis=1, keepdims=True)

    doc_unit = np.divide(
        doc_vecs, doc_norms, out=np.zeros_like(doc_vecs), where=doc_norms > 0
    )
    query_unit = np.divide(
        query_vecs, query_norms, out=np.zeros_like(query_vecs), where=query_norms > 0
    )

    # Shape: (num_queries, num_docs)
    sim_matrix = query_unit @ doc_unit.T

    # 4. Rank document indices (0 .. num_docs-1) best-first for each query
    ranked_indices = np.argsort(-sim_matrix, axis=1, kind="stable").tolist()

    # 5. Compute Recall@k for every k in ks
    results: dict[str, int | float] = {
        "dimension": int(dim),
        "latency_ms_per_doc": float(latency_ms_per_doc),
    }
    for k in ks:
        results[f"recall@{k}"] = recall_at_k(ranked_indices, relevant, k)

    return results


def make_embedding_model(name: str) -> Callable[[list[str]], NDArray]:
    """Load a SentenceTransformer model and return an embed_fn(texts) -> np.ndarray."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)

    def embed_fn(texts: list[str]) -> NDArray:
        return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    return embed_fn


def load_narrativeqa_subset(max_queries: int = 200):
    corpus_ds  = load_dataset("mteb/NarrativeQARetrieval", "corpus", split="test")
    queries_ds = load_dataset("mteb/NarrativeQARetrieval", "queries", split="test")
    qrels_ds   = load_dataset("mteb/NarrativeQARetrieval", "qrels", split="test")

    doc_id_to_idx = {row["_id"]: idx for idx, row in enumerate(corpus_ds)}
    documents = [row["text"] for row in corpus_ds]

    qrel_map = defaultdict(set)
    for row in qrels_ds:
        if row["score"] > 0 and row["corpus-id"] in doc_id_to_idx:
            qrel_map[row["query-id"]].add(doc_id_to_idx[row["corpus-id"]])

    queries, relevant = [], []
    for row in queries_ds:
        qid = row["_id"]
        if qid in qrel_map:
            queries.append(row["text"])
            relevant.append(qrel_map[qid])
        if len(queries) >= max_queries:
            break

    return documents, queries, relevant


if __name__ == "__main__":
    documents, queries, relevant = load_narrativeqa_subset(max_queries=200)
    print(f"Loaded {len(documents)} documents and {len(queries)} queries.\n")

    models = [
        ("Small", "sentence-transformers/all-MiniLM-L6-v2"),
        ("Large", "BAAI/bge-large-en-v1.5"),
    ]

    print("| Tier | Model | Dim | Latency (ms/doc) | Recall@5 | Recall@10 |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")

    for tier, model_name in models:
        embed_fn = make_embedding_model(model_name)
        # Optional 1-doc warm-up so CUDA kernel initialization doesn't skew latency
        _ = embed_fn(["warmup"])

        metrics = benchmark_embedder(
            embed_fn, documents, queries, relevant, ks=(5, 10)
        )
        print(
            f"| {tier} | `{model_name}` | {metrics['dimension']} | "
            f"{metrics['latency_ms_per_doc']:.2f} | "
            f"{metrics['recall@5']:.4f} | {metrics['recall@10']:.4f} |"
        )



"""
_____________________________________ANALYSIS________________________________

| Tier  |            Model             |  Dim  |  Latency  | Recall@5 |  Recall@10 |
| :---  | :--- | :---: | :---: | :---: | :---: | (ms/doc)  |          |
| Small |     `all-MiniLM-L6-v2`       |  384  |  29.24    |  0.1500  |  0.2450    |
| Large |  `BAAI/bge-large-en-v1.5`    |  1024 |  36.02    |  0.3200  |  0.3600    |

small model has a size of 88MB while large model is about 1.3GB
large model latency is about 23% higher but in the milli second scale this is almost not noticeable
for a small cost in latency and space, we gain almost 2x in recall@5 while small still cant match at recall@10
so for the pipeline, I would choose the larger model since it gives a more richer representation

"""