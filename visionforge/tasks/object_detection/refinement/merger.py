"""Validate reviewed mining candidates before assigning them to train."""

from pathlib import Path
from ..data.schemas import ImageSample


def reviewed_candidates(dataset, pool, mining_result, reviews):
    if mining_result.dataset_id != dataset.dataset_id or mining_result.pool_dataset_id != pool.dataset_id:
        raise ValueError("Mining result dataset IDs do not match")
    if Path(mining_result.pool_root_dir).resolve() != Path(pool.root_dir).resolve() or Path(mining_result.reference_root_dir).resolve() != Path(dataset.root_dir).resolve():
        raise ValueError("Mining result dataset roots do not match")
    if {c.class_id: c.name for c in dataset.classes} != {c.class_id: c.name for c in pool.classes}:
        raise ValueError("Reference and pool classes do not match")
    selected = {c.image_id: c for c in mining_result.selected}
    if len(selected) != len(mining_result.selected):
        raise ValueError("Duplicate mining candidate IDs")
    review_ids = [r.image_id for r in reviews]
    if len(set(review_ids)) != len(review_ids):
        raise ValueError("Duplicate review IDs")
    if set(review_ids) != set(selected):
        raise ValueError("Every selected candidate requires exactly one review")
    samples = {s.image_id: s for s in pool.samples}
    valid_ids = {c.class_id for c in dataset.classes}
    result = []
    for review in reviews:
        if review.image_id not in samples:
            raise ValueError(f"Missing pool image: {review.image_id}")
        sample, candidate = samples[review.image_id], selected[review.image_id]
        if sample.split not in ("pool", "unassigned") or (sample.file_path, sample.split) != (candidate.file_path, candidate.split):
            raise ValueError(f"Candidate is not in the declared pool: {sample.image_id}")
        if review.verdict == "rejected":
            continue
        if any(a.class_id not in valid_ids or a.iscrowd or a.ignore for a in review.annotations):
            raise ValueError("Reviewed annotations contain unknown or unsupported classes/flags")
        result.append((sample, review, ImageSample(image_id=f"refined:{pool.dataset_id}:{sample.image_id}",
                      file_path=sample.file_path, width=sample.width, height=sample.height, split="train",
                      is_labeled=True, annotations=review.annotations)))
    return result
