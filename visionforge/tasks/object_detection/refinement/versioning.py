"""Materialize a new standalone dataset version with a provenance manifest."""

import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from ..data.schemas import DetectionDataset, ImageSample
from ..data.validator import validate_dataset
from ..mining.selector import duplicate, fingerprint
from .augmentation import augment
from .balancing import class_counts, target_samples
from .schemas import RefinementResult


def _filename(prefix, image_id, suffix):
    return f"{prefix}_{hashlib.sha256(image_id.encode()).hexdigest()[:24]}{suffix}"


def create_version(dataset, pool, reviewed, fingerprints, reviews, config, output_dir):
    output = Path(output_dir).expanduser().resolve()
    if config.dataset_id == dataset.dataset_id:
        raise ValueError("New dataset ID must differ from its parent")
    if not dataset.get_split("train") or not dataset.get_split("val"):
        raise ValueError("A training and validation split are required")
    baseline = tuple(s for s in dataset.samples if s.split in ("train", "val", "test"))
    if any(not s.is_labeled for s in baseline):
        raise ValueError("Supervised baseline images must be labeled")
    new_samples, manifest = [], []
    ids = {s.image_id for s in baseline}
    if len(ids) != len(baseline):
        raise ValueError("Duplicate baseline image IDs")
    for _, _, sample in reviewed:
        if sample.image_id in ids:
            raise ValueError(f"Refined image ID collision: {sample.image_id}")
        ids.add(sample.image_id)
    unknown = (set(config.augmentation.target_class_ids) | set(config.augmentation.target_min_class_counts)) - {c.class_id for c in dataset.classes}
    if unknown:
        raise ValueError("Augmentation references unknown class IDs")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    try:
        images_dir = output / "images"
        images_dir.mkdir()

        def copy_sample(sample, source_dataset, prefix, provenance, expected_sha256=None):
            fp = fingerprint(source_dataset.root_dir, sample)
            if expected_sha256 is not None and fp.sha256 != expected_sha256:
                raise ValueError(f"Candidate changed since review: {sample.image_id}")
            destination = images_dir / _filename(prefix, sample.image_id, fp.path.suffix.lower() or ".img")
            if destination.exists():
                raise ValueError("Materialized image filename collision")
            shutil.copyfile(fp.path, destination)
            relative = str(destination.relative_to(output))
            copied = ImageSample(image_id=sample.image_id, file_path=relative, width=sample.width,
                                 height=sample.height, split=sample.split, is_labeled=sample.is_labeled,
                                 annotations=sample.annotations)
            copied_fp = fingerprint(output, copied)
            if copied_fp.sha256 != fp.sha256:
                raise ValueError(f"Image changed while being copied: {sample.image_id}")
            new_samples.append(copied)
            manifest.append({"image_id": copied.image_id, "file_path": relative, "split": copied.split,
                             "source_dataset_id": source_dataset.dataset_id, "source_image_id": provenance["source_image_id"],
                             "source_sha256": fp.sha256, "output_sha256": copied_fp.sha256,
                             **{k: v for k, v in provenance.items() if k != "source_image_id"}})

        for sample in baseline:
            copy_sample(sample, dataset, "base", {"source_image_id": sample.image_id, "operation": "copy"})
        for original, review, sample in reviewed:
            if fingerprint(pool.root_dir, original).sha256 != fingerprints[original.image_id].sha256:
                raise ValueError(f"Candidate changed after deduplication: {original.image_id}")
            if fingerprints[original.image_id].sha256 != review.image_sha256:
                raise ValueError(f"Candidate changed since review: {original.image_id}")
            from .schemas import AutomaticDecision
            provenance = {"source_image_id": original.image_id}
            if isinstance(review, AutomaticDecision):
                provenance.update(operation="auto_validated_copy", policy_version=review.policy_version)
            else:
                provenance.update(operation="reviewed_copy", reviewer=review.reviewer)
            copy_sample(sample, pool, "candidate", provenance, expected_sha256=review.image_sha256)

        count = 0
        current_counts = class_counts(new_samples)
        held_out = [(sample, fingerprint(output, sample)) for sample in new_samples if sample.split in ("val", "test")]
        for sample in target_samples(tuple(new_samples), config.augmentation.target_class_ids):
            if not config.augmentation.operations or count >= config.augmentation.max_augmented_images:
                break
            desired = config.augmentation.target_min_class_counts
            if desired and not any(a.class_id in desired and current_counts.get(a.class_id, 0) < desired[a.class_id] for a in sample.annotations):
                continue
            with Image.open(output / sample.file_path) as source:
                image = source.convert("RGB")
            for operation in config.augmentation.operations:
                if count >= config.augmentation.max_augmented_images:
                    break
                if desired and not any(a.class_id in desired and current_counts.get(a.class_id, 0) < desired[a.class_id] for a in sample.annotations):
                    break
                augmented_id = f"aug:{operation}:{sample.image_id}"
                if augmented_id in ids:
                    raise ValueError(f"Augmented image ID collision: {augmented_id}")
                ids.add(augmented_id)
                transformed, annotations = augment(image, sample.annotations, operation, config.augmentation)
                dest = images_dir / _filename("aug", augmented_id, ".png")
                if dest.exists():
                    raise ValueError("Augmented image filename collision")
                transformed.save(dest, format="PNG")
                aug_sample = ImageSample(image_id=augmented_id, file_path=str(dest.relative_to(output)),
                                         width=sample.width, height=sample.height, split="train", annotations=annotations)
                aug_fingerprint = fingerprint(output, aug_sample)
                for held_sample, held_fp in held_out:
                    if duplicate(aug_fingerprint, held_fp, config.near_duplicate_hamming):
                        raise ValueError(f"Augmented image {augmented_id} may duplicate held-out image {held_sample.image_id}")
                new_samples.append(aug_sample)
                for annotation in annotations:
                    current_counts[annotation.class_id] = current_counts.get(annotation.class_id, 0) + 1
                manifest.append({"image_id": augmented_id, "file_path": aug_sample.file_path, "split": "train",
                                 "source_dataset_id": config.dataset_id, "source_image_id": sample.image_id,
                                 "operation": operation, "output_sha256": aug_fingerprint.sha256})
                count += 1

        version = DetectionDataset(dataset_id=config.dataset_id, name=f"{dataset.name} refined",
                                   root_dir=str(output), source_format="canonical", classes=dataset.classes,
                                   samples=tuple(new_samples))
        validation = validate_dataset(version)
        if not validation.is_valid:
            raise ValueError(f"Refined dataset validation failed: {validation.to_summary()}")
        canonical_path, manifest_path = output / "canonical_dataset.json", output / "manifest.json"
        canonical_path.write_text(version.model_dump_json(indent=2) + "\n", encoding="utf-8")
        manifest_path.write_text(json.dumps({"parent_dataset_id": dataset.dataset_id, "pool_dataset_id": pool.dataset_id,
                                             "config": config.model_dump(mode="json"), "images": manifest,
                                             "validation": validation.to_summary()}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result = RefinementResult(dataset_id=config.dataset_id, parent_dataset_id=dataset.dataset_id,
                                  pool_dataset_id=pool.dataset_id, version_dir=str(output),
                                  canonical_path=str(canonical_path), manifest_path=str(manifest_path),
                                  added_images=len(reviewed), augmented_images=count,
                                  rejected_images=sum(r.verdict == "rejected" for r in reviews),
                                  class_counts_before=class_counts(baseline), class_counts_after=class_counts(new_samples),
                                  limitations=("Candidate annotations are human reviewed or automatically validated according to the recorded policy.",
                                               "Near-duplicate detection is heuristic and does not guarantee absence of leakage.",
                                               "Pool/unassigned samples are not included in this supervised version.",
                                               "Augmentation benefit requires retraining and held-out evaluation."))
        (output / "refinement_result.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return result
    except Exception:
        shutil.rmtree(output)
        raise
