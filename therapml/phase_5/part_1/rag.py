import numpy as np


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


def parent_document_retrieval(query, parents, embed_fn, split_fn, k):
    """Search small child chunks, but return the ids of the whole parent documents."""
    # 1. Split every parent into children, remembering which parent each child came from
    child_texts = []
    child_parent_ids = []
    for parent_id, text in parents.items():
        for chunk in split_fn(text):
            child_texts.append(chunk)
            child_parent_ids.append(parent_id)

    if not child_texts:
        return []

    # 2. Embed the children and the query
    child_vecs = np.asarray(embed_fn(child_texts), dtype=np.float64)
    query_vec = np.asarray(embed_fn([query])[0], dtype=np.float64)

    # 3. Cosine similarity of the query with every child
    dots = child_vecs @ query_vec
    lengths = np.linalg.norm(child_vecs, axis=1) * np.linalg.norm(query_vec)
    lengths = np.maximum(lengths, 1e-12)  # avoid dividing by zero
    sims = np.round(dots / lengths, 12)

    # 4. Rank children best first (stable sort: on a tie the earlier child wins)
    ranked = np.argsort(-sims, kind="stable")

    # 5. Walk the ranking, collect each parent once, stop at k parents
    result = []
    for i in ranked:
        parent_id = child_parent_ids[i]
        if parent_id not in result:
            result.append(parent_id)
        if len(result) == k:
            break
    return result
