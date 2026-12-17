"""Exact and perceptual duplicate filtering for candidate images."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from .schemas import ExcludedCandidate


@dataclass(frozen=True)
class Fingerprint:
    path: Path
    sha256: str
    pixels_sha256: str
    dhash: int


def fingerprint(root_dir, sample):
    path = Path(sample.file_path).expanduser()
    path = (path if path.is_absolute() else Path(root_dir) / path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    with Image.open(path) as img:
        if img.size != (sample.width, sample.height):
            raise ValueError(f"Image dimensions do not match dataset: {sample.image_id}")
        rgb = img.convert("RGB")
        pixel_hash = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
        thumbnail = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(thumbnail.get_flattened_data() if hasattr(thumbnail, "get_flattened_data") else thumbnail.getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return Fingerprint(path, digest.hexdigest(), pixel_hash, value)


def duplicate(left, right, near_hamming):
    if left.path == right.path or left.sha256 == right.sha256 or left.pixels_sha256 == right.pixels_sha256:
        return "exact_duplicate", 0
    distance = (left.dhash ^ right.dhash).bit_count()
    if distance <= near_hamming:
        return "possible_near_duplicate", distance
    return None


def filter_protected(pool_dataset, references, near_hamming):
    """Reject protected splits and candidate images similar to reference images."""
    protected = []
    seen_paths = set()
    for dataset in references:
        for sample in dataset.samples:
            if sample.split not in ("train", "val", "test"):
                continue
            fp = fingerprint(dataset.root_dir, sample)
            if fp.path not in seen_paths:
                protected.append((sample, fp)); seen_paths.add(fp.path)
    if not any(sample.split in ("val", "test") for sample, _ in protected):
        raise ValueError("At least one validation or test reference image is required for leakage filtering")
    eligible, excluded, fingerprints = [], [], {}
    for sample in sorted(pool_dataset.samples, key=lambda s: s.image_id):
        if sample.split not in ("pool", "unassigned"):
            excluded.append(ExcludedCandidate(image_id=sample.image_id, reason="protected_split", reference_split=sample.split))
            continue
        fp = fingerprint(pool_dataset.root_dir, sample)
        hit = next(((reference, match) for reference, ref_fp in protected
                    if (match := duplicate(fp, ref_fp, near_hamming)) is not None), None)
        if hit:
            reference, (reason, distance) = hit
            excluded.append(ExcludedCandidate(image_id=sample.image_id, reason=reason,
                                             reference_image_id=reference.image_id,
                                             reference_split=reference.split, hamming_distance=distance))
        else:
            eligible.append(sample); fingerprints[sample.image_id] = fp
    return eligible, fingerprints, excluded


def filter_candidate_duplicates(eligible, fingerprints, retrieval, excluded, near_hamming):
    """Keep the most query-relevant representative of each detected duplicate group."""
    kept = []
    for sample in sorted(eligible, key=lambda s: (-retrieval[s.image_id][0], s.image_id)):
        fp = fingerprints[sample.image_id]
        hit = next(((other, match) for other in kept
                    if (match := duplicate(fp, fingerprints[other.image_id], near_hamming)) is not None), None)
        if hit:
            other, (reason, distance) = hit
            excluded.append(ExcludedCandidate(image_id=sample.image_id, reason="candidate_" + reason,
                                             reference_image_id=other.image_id, hamming_distance=distance))
        else:
            kept.append(sample)
    return kept
