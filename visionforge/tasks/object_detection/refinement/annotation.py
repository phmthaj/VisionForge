"""Create review proposals; predictions are never treated as approved labels."""

from ..data.schemas import Annotation


def propose_annotations(pool, mining_result, predictions, confidence_threshold=0.25):
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be within [0, 1]")
    if predictions.dataset_id != pool.dataset_id or mining_result.pool_dataset_id != pool.dataset_id:
        raise ValueError("Prediction or mining dataset does not match pool")
    if confidence_threshold < predictions.config.confidence_threshold:
        raise ValueError("Proposal threshold is below the saved prediction floor")
    images = {image.image_id: image for image in predictions.images}
    selected = {candidate.image_id for candidate in mining_result.selected}
    samples = {sample.image_id: sample for sample in pool.samples}
    proposals = []
    for image_id in sorted(selected):
        if image_id not in images or image_id not in samples:
            raise ValueError(f"Missing prediction or candidate: {image_id}")
        image, sample = images[image_id], samples[image_id]
        if (image.file_path, image.width, image.height) != (sample.file_path, sample.width, sample.height):
            raise ValueError(f"Prediction metadata mismatch: {image_id}")
        valid_ids = {c.class_id for c in pool.classes}
        if any(pred.class_id not in valid_ids for pred in image.predictions):
            raise ValueError(f"Unknown predicted class: {image_id}")
        proposals.append({"image_id": image_id, "status": "requires_review", "annotations": [
            {"annotation": Annotation(class_id=p.class_id, bbox=p.bbox).model_dump(mode="json"), "confidence": p.confidence}
            for p in image.predictions if p.confidence >= confidence_threshold]})
    return proposals
