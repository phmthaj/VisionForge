"""Report class distribution and select training samples for targeted augmentation."""

from collections import Counter


def class_counts(samples):
    return dict(sorted(Counter(a.class_id for s in samples if s.split == "train" for a in s.annotations).items()))


def target_samples(samples, target_class_ids):
    targets = set(target_class_ids)
    return tuple(s for s in samples if s.split == "train" and s.is_labeled
                 and (not targets or any(a.class_id in targets for a in s.annotations)))
