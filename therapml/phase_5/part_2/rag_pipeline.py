import re
import numpy as np
from therapml.phase_5.part_1.rag import BM25Index, run_RRF, rerank
from therapml.phase_5.part_2.context_strategies import context_budget

# separate a typed in text to word
def words(text):
    return re.findall(r"\w+", text.lower())


class RagPipeline:
    def __init__(self, documents, embed_fn, llm, encode, decode, token_budget,
                 min_relevance, score_fn, num_candidates, top_n):
        self.documents = documents
        self.embed_fn = embed_fn
        self.llm = llm
        self.encode = encode
        self.decode = decode
        self.token_budget = token_budget
        self.min_relevance = min_relevance
        self.score_fn = score_fn
        self.num_candidates = num_candidates
        self.top_n = top_n

        self.ids = list(documents.keys())
        self.bm25 = BM25Index([words(documents[i]) for i in self.ids])
        vectors = np.array(embed_fn([documents[i] for i in self.ids]), dtype=float)
        #normalize vector embeddings, so dot products direct give cos similarity
        self.doc_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        
    
    def _scores(self, query):
        bm25_scores = self.bm25.get_scores(words(query))
        q = np.asarray(self.embed_fn([query]), dtype=float)[0]
        # dense scores are cos similarity of the query to all docs in the corpus
        dense_scores = self.doc_vectors @ (q / np.linalg.norm(q))
        return bm25_scores, dense_scores

    def _rank(self,query,bm25_scores, dense_scores):
        
        #Rank docs based on bm25 scores, (Only consider positive scores)
        bm25_order = [i for i in np.argsort(-bm25_scores) if bm25_scores[i] > 0]
        # Ranking 2: all documents by cosine similarity
        dense_order = list(np.argsort(-dense_scores))

        rankings = [[self.ids[i] for i in bm25_order],
                    [self.ids[i] for i in dense_order]
                   ]
        fused = run_RRF(rankings, k=60)
        candidates = [(doc_id, self.documents[doc_id]) for doc_id, _ in fused[: self.num_candidates]]
        # fuse using RRF -> rerank top_n and send the top_n docs
        if self.score_fn is not None:
            return rerank(query, candidates, self.score_fn, self.top_n)
        return [doc_id for doc_id, _ in candidates[: self.top_n]]

    def retrieve(self, query):
        # scores calculated once per query
        bm25_scores, dense_scores = self._scores(query)
        return self._rank(query,bm25_scores, dense_scores)

    def answer(self, query):
        bm25_scores, dense_scores = self._scores(query)
        nothing_relevant = bm25_scores.max() <= 0 and dense_scores.max() < self.min_relevance
        if nothing_relevant:
            return {"answer": "I could not find anything relevant.",
                    "doc_ids": [], "contexts": [], "abstained": True}
        doc_ids = self._rank(query,bm25_scores, dense_scores)
        texts = [self.documents[d] for d in doc_ids]
        # scores that keep the retrieval order
        order_scores = [len(texts) - i for i in range(len(texts))]
        contexts = context_budget(texts, order_scores, self.token_budget, self.encode, self.decode)
        doc_ids = doc_ids[: len(contexts)]
        prompt = "Answer the question using only the context.\n\nContext:\n"
        prompt += "\n\n".join(contexts)
        prompt += f"\n\nQuestion: {query}\nAnswer:"
        return {"answer": self.llm(prompt), "doc_ids": doc_ids,
                "contexts": contexts, "abstained": False}

    

