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