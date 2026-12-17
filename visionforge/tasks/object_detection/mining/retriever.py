"""Exact nearest-query retrieval."""

from .index import EmbeddingIndex


def retrieve(queries, query_vectors, candidate_ids, candidate_vectors):
    if len(queries) != len(query_vectors) or not queries:
        raise ValueError("Query embeddings must match nonempty queries")
    index = EmbeddingIndex(candidate_ids, candidate_vectors)
    best = {}
    for query, vector in zip(queries, query_vectors):
        for candidate_id, score in index.search(vector):
            if candidate_id not in best or score > best[candidate_id][0]:
                best[candidate_id] = (score, query)
    return best, index
