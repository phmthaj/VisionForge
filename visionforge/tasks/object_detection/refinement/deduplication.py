"""Fail closed when reviewed images duplicate supervised data or each other."""

from ..mining.selector import duplicate, fingerprint


def verify_new_images(dataset, pool, samples, threshold):
    protected = [(s, fingerprint(dataset.root_dir, s)) for s in dataset.samples
                 if s.split in ("train", "val", "test")]
    if not any(s.split in ("val", "test") for s, _ in protected):
        raise ValueError("Reference dataset requires validation or test images")
    accepted = []
    for sample in samples:
        current = fingerprint(pool.root_dir, sample)
        for other, previous in protected + accepted:
            match = duplicate(current, previous, threshold)
            if match:
                raise ValueError(f"Candidate {sample.image_id} is {match[0]} of {other.image_id} ({other.split})")
        accepted.append((sample, current))
    return {s.image_id: fp for s, fp in accepted}
