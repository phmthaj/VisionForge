"""Conservative agreement checks for explicitly trusted pool annotations."""

import hashlib
import json
from pathlib import Path

from visionforge.tasks.object_detection.analysis.matcher import match_image
from visionforge.tasks.object_detection.mining.selector import fingerprint
from visionforge.tasks.object_detection.refinement.schemas import AutomaticDecision


from visionforge.tasks.object_detection.data.fingerprints import annotation_hash


def validate_candidates(dataset, pool, mining, predictions, mode, confidence, iou):
    if mode not in ("hybrid", "autonomous"):
        raise ValueError("Automatic validation requires hybrid or autonomous mode")
    if mining.dataset_id != dataset.dataset_id or mining.pool_dataset_id != pool.dataset_id:
        raise ValueError("Mining datasets do not match")
    if Path(mining.pool_root_dir).resolve() != Path(pool.root_dir).resolve() or Path(mining.reference_root_dir).resolve() != Path(dataset.root_dir).resolve():
        raise ValueError("Mining dataset roots do not match")
    names = {c.class_id: c.name for c in dataset.classes}
    if names != {c.class_id: c.name for c in pool.classes}:
        raise ValueError("Class mappings do not match")
    samples = {s.image_id: s for s in pool.samples}
    images = {p.image_id: p for p in predictions.images}
    if len(images) != len(predictions.images) or predictions.dataset_id != pool.dataset_id:
        raise ValueError("Invalid prediction image IDs or dataset")
    ids = [c.image_id for c in mining.selected]
    if len(ids) != len(set(ids)) or set(ids) != set(images):
        raise ValueError("Predictions must cover selected candidates exactly once")
    entries = []
    for candidate in mining.selected:
        sample = samples[candidate.image_id]
        prediction = images[candidate.image_id]
        if (sample.file_path, sample.split, sample.is_labeled) != (candidate.file_path, candidate.split, candidate.is_labeled):
            raise ValueError("Candidate changed since mining")
        if (prediction.file_path, prediction.width, prediction.height) != (sample.file_path, sample.width, sample.height):
            raise ValueError("Prediction image metadata mismatch")
        fp = fingerprint(pool.root_dir, sample)
        if not candidate.image_sha256 or not candidate.annotations_sha256:
            raise ValueError("Mining record lacks candidate fingerprints; re-run mining")
        if fp.sha256 != candidate.image_sha256 or annotation_hash(sample) != candidate.annotations_sha256:
            raise ValueError("Candidate image or annotation changed since mining")
        reasons = []
        if not sample.is_labeled:
            reasons.append("unlabeled")
        elif not sample.annotations:
            reasons.append("background_not_independently_confirmed")
        elif any(a.ignore or a.iscrowd for a in sample.annotations):
            reasons.append("unsupported_annotation_flags")
        if any(p.class_id not in names for p in prediction.predictions):
            raise ValueError("Unknown prediction class")
        if any(p.confidence < confidence for p in prediction.predictions):
            reasons.append("low_confidence_detection")
        if sample.is_labeled and sample.annotations:
            gaps = match_image(sample, prediction, names, confidence_threshold=0.0, iou_threshold=iou)
            if any(g.outcome != "tp" for g in gaps):
                reasons.append("model_annotation_disagreement")
        if prediction.dropped_degenerate_predictions:
            reasons.append("invalid_model_boxes")
        decision = "approved" if not reasons else "needs_review" if mode == "hybrid" else "rejected"
        entries.append({"image_id": sample.image_id, "image_sha256": fp.sha256,
                        "annotations_sha256": annotation_hash(sample), "decision": decision,
                        "reasons": reasons, "annotations": [a.model_dump(mode="json") for a in sample.annotations]})
    return {"policy_version": "model_agreement_v1", "mode": mode, "confidence": confidence,
            "iou": iou, "prediction_floor": predictions.config.confidence_threshold, "dataset_id": dataset.dataset_id, "pool_dataset_id": pool.dataset_id,
            "entries": entries, "limitation": "Model agreement does not establish annotation correctness or completeness."}


def automatic_decisions(report, pool):
    samples = {s.image_id: s for s in pool.samples}
    decisions = []
    for entry in report["entries"]:
        if entry["decision"] == "needs_review":
            continue
        sample = samples[entry["image_id"]]
        if fingerprint(pool.root_dir, sample).sha256 != entry["image_sha256"] or annotation_hash(sample) != entry["annotations_sha256"]:
            raise ValueError("Pool image or annotation changed after automatic validation")
        decisions.append(AutomaticDecision(image_id=entry["image_id"], image_sha256=entry["image_sha256"],
                          annotations_sha256=entry["annotations_sha256"], verdict=entry["decision"],
                          annotations=entry["annotations"], policy_version=report.get("policy_version", "model_agreement_v1")))
    return tuple(decisions)


def validate_trusted_candidates(dataset, pool, mining, mode):
    """Accept structurally valid trusted annotations, never score them using the trainee."""
    from visionforge.tasks.object_detection.mining.selector import duplicate
    if mode not in ('hybrid', 'autonomous'):
        raise ValueError('Automatic validation requires hybrid or autonomous mode')
    if mining.dataset_id != dataset.dataset_id or mining.pool_dataset_id != pool.dataset_id:
        raise ValueError('Mining dataset IDs do not match')
    if Path(mining.pool_root_dir).resolve() != Path(pool.root_dir).resolve() or Path(mining.reference_root_dir).resolve() != Path(dataset.root_dir).resolve():
        raise ValueError('Mining dataset roots do not match')
    if {c.class_id: c.name for c in dataset.classes} != {c.class_id: c.name for c in pool.classes}:
        raise ValueError('Class mappings do not match')
    samples = {s.image_id: s for s in pool.samples}
    ids = [c.image_id for c in mining.selected]
    if len(ids) != len(set(ids)) or any(i not in samples for i in ids):
        raise ValueError('Invalid or duplicate candidate IDs')
    originals = [samples[i] for i in ids]
    protected = [(s, fingerprint(dataset.root_dir, s)) for s in dataset.samples if s.split in ('train', 'val', 'test')]
    if not any(s.split in ('val', 'test') for s, _ in protected):
        raise ValueError('Validation or test references are required')
    accepted = []
    fingerprints = {s.image_id: fingerprint(pool.root_dir, s) for s in originals}
    entries = []
    for candidate in mining.selected:
        sample = samples[candidate.image_id]
        if sample.split not in ('pool', 'unassigned') or (sample.file_path, sample.split, sample.is_labeled) != (candidate.file_path, candidate.split, candidate.is_labeled):
            raise ValueError('Candidate changed since mining')
        image_hash = fingerprints[sample.image_id].sha256
        labels_hash = annotation_hash(sample)
        if not candidate.image_sha256 or not candidate.annotations_sha256 or image_hash != candidate.image_sha256 or labels_hash != candidate.annotations_sha256:
            raise ValueError('Candidate image or annotation changed since mining')
        reasons = []
        if not sample.is_labeled:
            reasons.append('unlabeled_requires_pseudo_labeling')
        elif not sample.annotations:
            reasons.append('background_not_independently_confirmed')
        elif any(a.ignore or a.iscrowd for a in sample.annotations):
            reasons.append('unsupported_annotation_flags')
        hit = next((duplicate(fingerprints[sample.image_id], fp, mining.config.near_duplicate_hamming)
                    for _, fp in protected + accepted
                    if duplicate(fingerprints[sample.image_id], fp, mining.config.near_duplicate_hamming)), None)
        if hit:
            reasons.append(hit[0])
        verdict = 'approved' if not reasons else 'needs_review' if mode == 'hybrid' and not hit else 'rejected'
        if verdict == 'approved':
            accepted.append((sample, fingerprints[sample.image_id]))
        entries.append({'image_id': sample.image_id, 'image_sha256': image_hash,
                        'annotations_sha256': labels_hash, 'decision': verdict, 'reasons': reasons,
                        'annotations': [a.model_dump(mode='json') for a in sample.annotations]})
    return {'policy_version': 'trusted_ground_truth_v1', 'mode': mode, 'dataset_id': dataset.dataset_id,
            'pool_dataset_id': pool.dataset_id, 'entries': entries,
            'limitation': 'Trusted annotations are structurally checked; correctness is not independently established.'}
