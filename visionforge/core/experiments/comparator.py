"""Compare metrics only when evaluation provenance is explicitly compatible."""

from .schemas import Comparison


def compare_evaluations(left_run_id, right_run_id, left_metrics, right_metrics, left_context, right_context):
    reasons = []
    fields = ("evaluation_set_fingerprint", "class_mapping_fingerprint", "metric_protocol",
              "confidence_threshold", "iou_threshold", "image_count")
    if left_context is None or right_context is None:
        reasons.append("Evaluation context missing")
    else:
        for field in fields:
            left, right = getattr(left_context, field), getattr(right_context, field)
            if left is None or right is None:
                reasons.append(f"Missing {field}")
            elif left != right:
                reasons.append(f"Different {field}")
        if left_context.parameters is None or right_context.parameters is None:
            reasons.append("Missing evaluation parameters")
        elif left_context.parameters != right_context.parameters:
            reasons.append("Different evaluation parameters")
    metrics = {}
    for name in sorted(set(left_metrics) | set(right_metrics)):
        left, right = left_metrics.get(name), right_metrics.get(name)
        metrics[name] = {"left": left, "right": right,
                         "delta": right - left if not reasons and left is not None and right is not None else None}
    return Comparison(left_run_id=left_run_id, right_run_id=right_run_id,
                      comparable=not reasons, reasons=tuple(reasons), metrics=metrics)
