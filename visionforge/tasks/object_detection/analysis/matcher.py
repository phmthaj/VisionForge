"""Confidence-ordered, class-aware, one-to-one IoU matching."""

from ..data.schemas import ImageSample
from ..models.evaluator import compute_iou
from ..models.schemas import ImagePrediction
from .schemas import BoxGap


def match_image(sample: ImageSample, predictions: ImagePrediction,
                class_names: dict[int, str], confidence_threshold: float = 0.25,
                iou_threshold: float = 0.5) -> tuple[BoxGap, ...]:
    """Return one TP/FP per selected detection and one FN per unmatched GT.

    Indexes point to the original annotation and prediction arrays. Equal
    scores retain input order; equal IoUs retain ground-truth order.
    """
    remaining = set(range(len(sample.annotations)))
    result = []
    selected = sorted(enumerate(predictions.predictions),
                      key=lambda item: -item[1].confidence)
    for pi, prediction in selected:
        if prediction.confidence < confidence_threshold:
            continue
        candidates = [(compute_iou(prediction.bbox, sample.annotations[i].bbox), i)
                      for i in sorted(remaining)
                      if sample.annotations[i].class_id == prediction.class_id]
        best_iou, gi = max(candidates, key=lambda item: item[0], default=(0.0, None))
        matched = gi is not None and best_iou >= iou_threshold
        if matched:
            remaining.remove(gi)
        result.append(BoxGap(
            image_id=sample.image_id, class_id=prediction.class_id,
            class_name=class_names[prediction.class_id], outcome="tp" if matched else "fp",
            prediction_index=pi, ground_truth_index=gi if matched else None,
            prediction_bbox=prediction.bbox,
            ground_truth_bbox=sample.annotations[gi].bbox if matched else None,
            confidence=prediction.confidence, iou=best_iou if candidates else None,
        ))
    for gi in sorted(remaining):
        annotation = sample.annotations[gi]
        result.append(BoxGap(image_id=sample.image_id, class_id=annotation.class_id,
                             class_name=class_names[annotation.class_id], outcome="fn",
                             ground_truth_index=gi, ground_truth_bbox=annotation.bbox))
    return tuple(result)
