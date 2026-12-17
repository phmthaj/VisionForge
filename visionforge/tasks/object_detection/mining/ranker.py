"""Greedy maximal marginal relevance ranking."""

from .index import cosine


def rank_candidates(retrieval, index, budget, diversity_weight, min_similarity):
    vectors = dict(zip(index.ids, index.vectors))
    remaining = {key for key, (score, _) in retrieval.items() if score >= min_similarity}
    selected = []
    while remaining and len(selected) < budget:
        def scores(key):
            similarity = retrieval[key][0]
            diversity = max((cosine(vectors[key], vectors[other[0]]) for other in selected), default=None)
            value = ((1 - diversity_weight) * similarity - diversity_weight * max(0.0, diversity)) if diversity is not None else similarity
            return value, diversity
        key = min(remaining, key=lambda item: (-scores(item)[0], -retrieval[item][0], item))
        value, diversity = scores(key)
        selected.append((key, value, diversity))
        remaining.remove(key)
    return selected
