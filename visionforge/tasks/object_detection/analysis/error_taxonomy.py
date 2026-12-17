"""Deterministic IoU-based hypotheses for operating-point errors."""

from ..models.evaluator import compute_iou
from .schemas import ErrorDiagnosis


def diagnose_image(sample, predictions, gaps, confidence_threshold, iou_threshold, min_iou):
    """Classify FP once; pair each FN at most once; low confidence overlaps FN.

    Priority: duplicate on a matched GT, classification, localization,
    combined, background. Within a category choose highest IoU. These are
    geometric hypotheses, not ground-truth causes of model errors.
    """
    tp_gt = {b.ground_truth_index for b in gaps if b.outcome == "tp"}
    fn_gt = {b.ground_truth_index for b in gaps if b.outcome == "fn"}
    available = set(fn_gt)
    out = []
    for gap in (b for b in gaps if b.outcome == "fp"):
        p = predictions.predictions[gap.prediction_index]
        overlaps = [(compute_iou(p.bbox, a.bbox), i) for i, a in enumerate(sample.annotations)]
        duplicates = [(v, i) for v, i in overlaps if i in tp_gt and
                      sample.annotations[i].class_id == p.class_id and v >= iou_threshold]
        if duplicates:
            value, gi = max(duplicates, key=lambda x: (x[0], -x[1]))
            kind = "duplicate"
        else:
            candidates = []
            for value, i in overlaps:
                if i not in available or value < min_iou:
                    continue
                same = sample.annotations[i].class_id == p.class_id
                if not same and value >= iou_threshold:
                    rank, kind = 0, "classification"
                elif same and value < iou_threshold:
                    rank, kind = 1, "localization"
                elif not same and value < iou_threshold:
                    rank, kind = 2, "combined"
                else:
                    continue
                candidates.append((rank, -value, i, kind))
            if candidates:
                _, negative_iou, gi, kind = min(candidates)
                value = -negative_iou
                available.remove(gi)
            else:
                kind, gi, value = "background", None, None
        out.append(ErrorDiagnosis(image_id=sample.image_id, error_type=kind,
                                  prediction_index=gap.prediction_index, ground_truth_index=gi,
                                  predicted_class_id=p.class_id,
                                  ground_truth_class_id=sample.annotations[gi].class_id if gi is not None else None,
                                  confidence=p.confidence, iou=value,
                                  explanation=("Unmatched FP not explained by the configured IoU rules; "
                                               "not proof that the prediction lies on background")
                                  if kind == "background" else None))
    # Report low-confidence detections only for GT still missed at the
    # operating threshold; predictions already stored below the floor cannot be recovered.
    low_conf_matches = {}
    low_conf_candidates = sorted(
        ((-p.confidence, -compute_iou(p.bbox, sample.annotations[gi].bbox), pi, gi)
         for gi in fn_gt for pi, p in enumerate(predictions.predictions)
         if p.confidence < confidence_threshold
         and p.class_id == sample.annotations[gi].class_id
         and compute_iou(p.bbox, sample.annotations[gi].bbox) >= iou_threshold)
    )
    used_low_predictions = set()
    for neg_confidence, neg_iou, pi, gi in low_conf_candidates:
        if gi not in low_conf_matches and pi not in used_low_predictions:
            low_conf_matches[gi] = (-neg_confidence, -neg_iou, pi)
            used_low_predictions.add(pi)
    for gi in sorted(fn_gt):
        annotation = sample.annotations[gi]
        if gi in low_conf_matches:
            confidence, iou, pi = low_conf_matches[gi]
            out.append(ErrorDiagnosis(image_id=sample.image_id, error_type="low_confidence",
                                      prediction_index=pi, ground_truth_index=gi,
                                      predicted_class_id=annotation.class_id,
                                      ground_truth_class_id=annotation.class_id,
                                      confidence=confidence, iou=iou, overlapping_diagnosis=True))
        if gi in available:
            out.append(ErrorDiagnosis(image_id=sample.image_id, error_type="missed_detection",
                                      ground_truth_index=gi, ground_truth_class_id=annotation.class_id))
    return tuple(out)
