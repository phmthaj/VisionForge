"""Orchestrate gap-driven retrieval without modifying any dataset."""

import json
from pathlib import Path

from .embedder import load_image
from .index import EmbeddingIndex
from .ranker import rank_candidates
from .retriever import retrieve
from .schemas import Candidate, MiningConfig, MiningQuery, MiningResult
from .selector import filter_candidate_duplicates, filter_protected


def build_queries(dataset, gap_report, config):
    if gap_report.dataset_id != dataset.dataset_id:
        raise ValueError("Gap report does not belong to the reference dataset")
    samples = {s.image_id: s for s in dataset.get_split(gap_report.config.split)}
    if set(samples) != {m.image_id for m in gap_report.image_metrics}:
        raise ValueError("Gap report images do not match the reference split")
    metrics = sorted((m for m in gap_report.image_metrics if m.weak), key=lambda m: (-m.weak_score, m.image_id))
    queries = []
    for metric in metrics:
        sample = samples[metric.image_id]
        if metric.file_path != sample.file_path:
            raise ValueError(f"Gap report image path mismatch: {metric.image_id}")
        evidence = "; ".join(metric.weak_reasons)
        if config.query_mode == "image":
            queries.append(MiningQuery(query_id=sample.image_id, image_id=sample.image_id,
                                       file_path=sample.file_path, evidence=evidence, weak_score=metric.weak_score))
        else:
            for gap in gap_report.box_gaps:
                if gap.image_id != sample.image_id or gap.outcome not in ("fn", "fp"):
                    continue
                bbox = gap.ground_truth_bbox if gap.outcome == "fn" else gap.prediction_bbox
                idx = gap.ground_truth_index if gap.outcome == "fn" else gap.prediction_index
                if bbox is None or idx is None:
                    raise ValueError("Gap report contains an incomplete FP/FN box")
                queries.append(MiningQuery(query_id=f"{sample.image_id}:{gap.outcome}:{idx}",
                                           image_id=sample.image_id, file_path=sample.file_path, bbox=bbox,
                                           evidence=f"{gap.outcome}: {gap.class_name}; {evidence}", weak_score=metric.weak_score))
                if len(queries) >= config.max_queries:
                    break
        if len(queries) >= config.max_queries:
            break
    if not queries:
        raise ValueError("No weak image queries are available for mining")
    return tuple(queries[:config.max_queries]), samples


def mine_candidates(dataset, pool_dataset, gap_report, embedder, config=None, output_dir=None):
    """Rank review candidates; never mutate data or promote images to training."""
    config = config or MiningConfig()
    queries, query_samples = build_queries(dataset, gap_report, config)
    eligible, fingerprints, excluded = filter_protected(pool_dataset, (dataset, pool_dataset), config.near_duplicate_hamming)
    query_images = [load_image(dataset.root_dir, query_samples[q.image_id], q.bbox) for q in queries]
    query_vectors = embedder.embed(query_images)
    if len(query_vectors) != len(queries):
        raise ValueError("Embedding backend returned wrong query count")
    # Validate query vectors even when the candidate pool is empty.
    query_index = EmbeddingIndex([q.query_id for q in queries], query_vectors)
    candidate_vectors = []
    for offset in range(0, len(eligible), config.embedding_batch_size):
        images = [load_image(pool_dataset.root_dir, sample)
                  for sample in eligible[offset:offset + config.embedding_batch_size]]
        batch = embedder.embed(images)
        if len(batch) != len(images):
            raise ValueError("Embedding backend returned wrong candidate count")
        candidate_vectors.extend(batch)
    if len(candidate_vectors) != len(eligible):
        raise ValueError("Embedding backend returned wrong candidate count")
    retrieval, index = retrieve(queries, query_index.vectors, [s.image_id for s in eligible], candidate_vectors)
    kept = filter_candidate_duplicates(eligible, fingerprints, retrieval, excluded, config.near_duplicate_hamming)
    kept_ids = {sample.image_id for sample in kept}
    vectors = dict(zip(index.ids, index.vectors))
    index = EmbeddingIndex(sorted(kept_ids), [vectors[key] for key in sorted(kept_ids)])
    retrieval = {key: value for key, value in retrieval.items() if key in kept_ids}
    ranked = rank_candidates(retrieval, index, config.budget, config.diversity_weight, config.min_similarity)
    samples = {sample.image_id: sample for sample in kept}
    from ..data.fingerprints import annotation_hash
    selected = []
    for image_id, score, diversity in ranked:
        sample = samples[image_id]
        similarity, query = retrieval[image_id]
        selected.append(Candidate(image_id=image_id, file_path=sample.file_path, split=sample.split,
                                  is_labeled=sample.is_labeled, image_sha256=fingerprints[image_id].sha256,
                                  annotations_sha256=annotation_hash(sample), similarity=similarity, query_id=query.query_id,
                                  query_image_id=query.image_id, query_evidence=query.evidence,
                                  diversity_similarity=diversity, selection_score=score,
                                  reason="Nearest weak query with greedy diversity ranking; review annotation before training."))
    result = MiningResult(dataset_id=dataset.dataset_id, pool_dataset_id=pool_dataset.dataset_id,
                          reference_root_dir=str(Path(dataset.root_dir).expanduser().resolve()),
                          pool_root_dir=str(Path(pool_dataset.root_dir).expanduser().resolve()),
                          embedding_model=embedder.model_id, config=config, queries=queries,
                          selected=tuple(selected), excluded=tuple(excluded), candidate_count=len(pool_dataset.samples),
                          limitations=("Candidates require annotation and split review; this service never trains or changes datasets.",
                                       "SHA-256 and dHash are heuristics; near-duplicate and evaluation leakage detection cannot be guaranteed.",
                                       "Object crops are compared with full candidate images; similarity does not establish usefulness or object presence.",
                                       "Measure actual benefit using a controlled retraining and held-out evaluation."))
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=False)
        (path / "mining_result.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (path / "selected_candidates.json").write_text(json.dumps([x.model_dump(mode="json") for x in result.selected], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        index.save(path / "candidate_embeddings.json", metadata={"model_id": embedder.model_id,
                   "dataset_id": pool_dataset.dataset_id,
                   "sha256": {key: fingerprints[key].sha256 for key in index.ids},
                   "note": "Recompute if image bytes, model weights, or preprocessing changes."})
    return result
