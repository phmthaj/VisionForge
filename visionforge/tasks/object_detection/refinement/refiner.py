"""Orchestrate reviewed candidate verification and version creation."""

from .deduplication import verify_new_images
from .merger import reviewed_candidates
from .versioning import create_version


def refine_dataset(dataset, pool, mining_result, reviews, config, output_dir):
    reviews = tuple(reviews)
    reviewed = reviewed_candidates(dataset, pool, mining_result, reviews)
    fingerprints = verify_new_images(dataset, pool, [original for original, _, _ in reviewed], config.near_duplicate_hamming)
    return create_version(dataset, pool, reviewed, fingerprints, reviews, config, output_dir)
