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


class BM25Index:
    """BM25 from scratch. Build once from a tokenized corpus, then call get_scores(query)."""

    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.num_docs = len(corpus)

        # How long is each document, and what is the average length?
        self.doc_lengths = [len(doc) for doc in corpus]
        if self.num_docs > 0:
            avg_length = sum(self.doc_lengths) / self.num_docs
        else:
            avg_length = 0.0

        # Length normalisation part of the formula, computed once per document:
        #   k1 * (1 - b + b * |D| / avgdl)
        self.length_norm = []
        for length in self.doc_lengths:
            if avg_length > 0:
                ratio = length / avg_length
            else:
                ratio = 0.0
            self.length_norm.append(k1 * (1 - b + b * ratio))

        # For every term, remember which documents contain it and how often:
        #   postings["king"] = [(doc_index, term_count), ...]
        self.postings = {}
        for doc_index, doc in enumerate(corpus):
            counts = {}
            for term in doc:
                counts[term] = counts.get(term, 0) + 1
            for term, count in counts.items():
                if term not in self.postings:
                    self.postings[term] = []
                self.postings[term].append((doc_index, count))

    def get_scores(self, query_tokens):
        scores = np.zeros(self.num_docs)

        # A repeated query term is counted once per occurrence, so no de-duplication
        for term in query_tokens:
            if term not in self.postings:
                continue  # unknown term, contributes nothing
            docs_with_term = self.postings[term]

            # IDF: rare terms are worth more than common ones
            n = len(docs_with_term)
            idf = np.log(1 + (self.num_docs - n + 0.5) / (n + 0.5))

            # Only the documents that contain the term get a score
            for doc_index, tf in docs_with_term:
                scores[doc_index] += idf * tf * (self.k1 + 1) / (tf + self.length_norm[doc_index])

        return scores


def run_RRF(rankings, k=60):
    scores = {}
    
    #rankings is a list of lists, each item in the rankings is a list of rankings for a particular document
    for ranking in rankings:
        for pos, doc_id in enumerate(ranking):
            rank = pos + 1
            if doc_id not in scores:
                scores[doc_id] = 0.0
            scores[doc_id] += 1/ (k + rank)

    fused = list(scores.items())                          # [(doc_id, combined_score), ...]
    fused.sort(key=lambda pair: pair[1], reverse=True)    # best first
    return fused