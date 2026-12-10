import sys
import uuid
import numpy as np

# Chroma needs sqlite >= 3.35; the system sqlite is older, so use the bundled one.
try:
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

import chromadb

class ChromaStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.client = chromadb.EphemeralClient() #server hosted in memory
        self.collection   = self.client.create_collection(
            name=f"store_{uuid.uuid4().hex}",
            metadata={"hnsw:space": "cosine"}, #using hnsw indexing with nearest neighbor distance in terms of angle btwn 2 vectors
        )

    def upsert(self, ids, vectors, metadatas=None, batch=1000):
        vectors = np.asarray(vectors, dtype=np.float32)
        for i in range(0, len(ids), batch):
            j = i + batch
            self.collection.upsert(
                ids = list(ids[i:j]), #create a list of ids from idx i to j
                embeddings = vectors[i:j].tolist(),
                metadatas = metadatas[i:j] if metadatas else None,
            )
    
    #delete by ids
    def delete(self, ids):
        self.collection.delete(ids=list(ids))

    def count(self):
        return self.collection.count()

    def search(self, query_vector, k, where=None):
        # no count() guard: it scans SQLite on every call (~2ms at 100K) and Chroma
        # already returns fewer results when k > size, an empty list when empty
        if k <= 0:
            return [] # reutrn empty list
        if where:
            # Chroma allows one operator per field, so split {"year": {"$gte": a, "$lt": b}}
            # into separate conditions, then join them with $and
            conds = []
            for key, v in where.items():
                if isinstance(v, dict) and len(v) > 1:
                    conds += [{key: {op: val}} for op, val in v.items()]
                else:
                    conds.append({key: v})
            where = conds[0] if len(conds) == 1 else {"$and": conds}
        res = self.collection.query(
            query_embeddings = [np.asarray(query_vector, dtype=np.float32).tolist()],
            n_results = k,
            where = where or None,
            include = ["distances"], # skip fetching metadata/documents, ids are always returned
        )

        return [(i, 1.0 - d) for i,d in zip(res["ids"][0], res["distances"][0])]



def get_vector_store(dim: int):
    return ChromaStore(dim) #dim is kindof redundant for chromaDB