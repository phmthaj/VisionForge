"""Class-agnostic one-to-one detection confusion matrix."""

from ..models.evaluator import compute_iou


def analyze_confusion(samples, image_index, class_names, confidence_threshold, iou_threshold):
    """Rows are true classes, columns predicted classes; None means background.

    Candidates are sorted by IoU descending, then original GT/prediction index,
    and greedily paired without regard to class. Counts intentionally need not
    equal the class-aware V1 TP/FP/FN totals.
    """
    ids = sorted(class_names)
    labels = [{"class_id": i, "name": class_names[i]} for i in ids] + [{"class_id": None, "name": "background"}]
    pos = {cid: i for i, cid in enumerate(ids)}
    bg = len(ids)
    matrix = [[0] * (bg + 1) for _ in range(bg + 1)]
    for sample in samples:
        predictions = image_index[sample.image_id].predictions
        selected = [(i, p) for i, p in enumerate(predictions) if p.confidence >= confidence_threshold]
        pairs = sorted(((-iou, gi, pi) for gi, a in enumerate(sample.annotations)
                        for pi, p in selected if (iou := compute_iou(a.bbox, p.bbox)) >= iou_threshold))
        matched_gt, matched_pred = set(), set()
        for _, gi, pi in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi); matched_pred.add(pi)
            matrix[pos[sample.annotations[gi].class_id]][pos[predictions[pi].class_id]] += 1
        for gi, annotation in enumerate(sample.annotations):
            if gi not in matched_gt:
                matrix[pos[annotation.class_id]][bg] += 1
        for pi, p in selected:
            if pi not in matched_pred:
                matrix[bg][pos[p.class_id]] += 1
    return {"labels": labels, "matrix": matrix, "matching": "class-agnostic descending IoU; rows ground truth, columns prediction"}
