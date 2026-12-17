"""Analyze stored canonical predictions without loading a model."""

import json
from collections import Counter
from pathlib import Path

from ..data.schemas import DetectionDataset
from ..models.schemas import PredictionResult
from .matcher import match_image
from .schemas import ClassMetrics, GapAnalysisConfig, GapReport, ImageMetrics


def _ap50(boxes, gt_count):
    """101-point interpolated AP over confidence-ranked TP/FP detections."""
    if not gt_count:
        return None
    detections = sorted((b for b in boxes if b.outcome != "fn"),
                        key=lambda b: -b.confidence)
    tp = fp = 0
    points = []
    for box in detections:
        tp += box.outcome == "tp"
        fp += box.outcome == "fp"
        points.append((tp / gt_count, tp / (tp + fp)))
    # COCO uses numpy.linspace(0, 1, 101), whose interior values
    # are calculated as i * 0.01 (not i / 100 in binary floating point).
    return sum(max((p for r, p in points if r >= i * 0.01), default=0.0)
               for i in range(101)) / 101


def _counts_metrics(boxes):
    counts = Counter(box.outcome for box in boxes)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return tp, fp, fn, precision, recall, f1


class GapAnalyzer:
    """Analyze one dataset split and optionally write four JSON artifacts."""

    def __init__(self, config: GapAnalysisConfig | None = None):
        self.config = config or GapAnalysisConfig()

    def analyze(self, dataset: DetectionDataset, predictions: PredictionResult,
                output_dir: str | Path | None = None) -> GapReport:
        config = self.config
        if dataset.dataset_id != predictions.dataset_id:
            raise ValueError("Prediction dataset ID does not match dataset")
        samples = sorted(dataset.get_split(config.split), key=lambda s: s.image_id)
        if not samples:
            raise ValueError("Analysis split is empty")
        image_ids = [image.image_id for image in predictions.images]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("Duplicate prediction image IDs")
        image_index = {image.image_id: image for image in predictions.images}
        if set(image_index) != {sample.image_id for sample in samples}:
            raise ValueError("Prediction image IDs do not match analysis split")
        names = {item.class_id: item.name for item in dataset.classes}
        override_ids = (set(config.kpi.per_class_ap50) | set(config.kpi.per_class_precision)
                        | set(config.kpi.per_class_recall))
        if override_ids - set(names):
            raise ValueError("KPI override references an unknown class ID")
        if config.confidence_threshold < predictions.config.confidence_threshold:
            raise ValueError("Analysis confidence is below the stored prediction threshold")
        if predictions.config.confidence_threshold > config.max_ap_confidence_floor:
            raise ValueError(
                "AP50 requires stored predictions with confidence floor <= "
                f"{config.max_ap_confidence_floor}; got {predictions.config.confidence_threshold}. "
                "Regenerate predictions at a lower threshold."
            )
        if predictions.config.max_detections < 100:
            raise ValueError("AP50 requires inference max_detections of at least 100")
        for sample in samples:
            image = image_index[sample.image_id]
            if not sample.is_labeled:
                raise ValueError(f"Unlabeled image: {sample.image_id}")
            if (image.width, image.height, image.file_path) != (sample.width, sample.height, sample.file_path):
                raise ValueError(f"Prediction image metadata mismatch: {sample.image_id}")
            if any(a.ignore or a.iscrowd for a in sample.annotations):
                raise ValueError(f"Ignored or crowd annotations are unsupported: {sample.image_id}")
            if len(image.predictions) > predictions.config.max_detections:
                raise ValueError(f"Prediction count exceeds inference limit: {sample.image_id}")
            if any(p.class_id not in names for p in image.predictions):
                raise ValueError(f"Unknown predicted class: {sample.image_id}")
            if any(p.confidence < predictions.config.confidence_threshold for p in image.predictions):
                raise ValueError(f"Prediction below declared inference threshold: {sample.image_id}")

        all_operating, all_ap, images = [], [], []

        def class_metrics(cid, operating, ap_boxes):
            op = [b for b in operating if b.class_id == cid]
            ap = [b for b in ap_boxes if b.class_id == cid]
            tp, fp, fn, precision, recall, f1 = _counts_metrics(op)
            gt = sum(b.outcome in ("tp", "fn") for b in op)
            ap50 = _ap50(ap, gt)
            target = config.kpi.per_class_ap50.get(cid, config.kpi.default_ap50)
            precision_target = config.kpi.per_class_precision.get(cid, config.kpi.default_precision)
            recall_target = config.kpi.per_class_recall.get(cid, config.kpi.default_recall)
            return ClassMetrics(class_id=cid, class_name=names[cid], ground_truth_count=gt,
                                prediction_count=tp + fp, tp=tp, fp=fp, fn=fn,
                                precision=precision, recall=recall, f1=f1, ap50=ap50,
                                kpi_ap50=target, meets_kpi=ap50 >= target if ap50 is not None else None,
                                kpi_precision=precision_target, kpi_recall=recall_target,
                                meets_precision_kpi=precision >= precision_target if precision is not None and precision_target is not None else None,
                                meets_recall_kpi=recall >= recall_target if recall is not None and recall_target is not None else None)

        for sample in samples:
            prediction = image_index[sample.image_id]
            operating = match_image(sample, prediction, names, config.confidence_threshold, config.match_iou_threshold)
            # COCO maxDets=100 is applied independently for each image/class.
            top = []
            for cid in sorted(names):
                top.extend(sorted((p for p in prediction.predictions if p.class_id == cid),
                                  key=lambda p: -p.confidence)[:100])
            ap_image = prediction.model_copy(update={"predictions": tuple(top)})
            ap_boxes = match_image(sample, ap_image, names, 0.0, 0.5)
            all_operating.extend(operating)
            all_ap.extend(ap_boxes)
            present = sorted({b.class_id for b in operating} | {b.class_id for b in ap_boxes})
            classes = tuple(class_metrics(cid, operating, ap_boxes) for cid in present)
            values = [m.ap50 for m in classes if m.ap50 is not None]
            tp, fp, fn, precision, recall, f1 = _counts_metrics(operating)
            reasons = [f"class {m.class_id} AP50 {m.ap50:.4f} below KPI {m.kpi_ap50:.4f}"
                       for m in classes if m.meets_kpi is False]
            deficits = [m.kpi_ap50 - m.ap50 for m in classes if m.meets_kpi is False]
            for m in classes:
                for label, value, target, meets in (
                    ("precision", m.precision, m.kpi_precision, m.meets_precision_kpi),
                    ("recall", m.recall, m.kpi_recall, m.meets_recall_kpi),
                ):
                    if meets is False:
                        reasons.append(f"class {m.class_id} {label} {value:.4f} below KPI {target:.4f}")
                        deficits.append(target - value)
            if any(m.ground_truth_count == 0 and m.fp for m in classes):
                reasons.append("false positive for a class absent from the image")
                # There is no AP/recall KPI for a class without GT. Give such
                # images the maximum score so background FPs remain actionable.
                deficits.append(1.0)
            images.append(ImageMetrics(image_id=sample.image_id, file_path=sample.file_path,
                                       ap50=sum(values) / len(values) if values else None,
                                       tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1,
                                       classes=classes, weak=bool(reasons), weak_reasons=tuple(reasons),
                                       weak_score=max(deficits, default=0.0)))

        tp, fp, fn, *_ = _counts_metrics(all_operating)
        report = GapReport(dataset_id=dataset.dataset_id, model_artifact_id=predictions.model_artifact_id,
                           config=config, prediction_confidence_floor=predictions.config.confidence_threshold,
                           ap_protocol="IoU 0.50, class-aware, 101-point interpolation, max 100 detections per image/class; limited to saved predictions",
                           num_images=len(images), num_weak_images=sum(i.weak for i in images),
                           tp=tp, fp=fp, fn=fn,
                           classes=tuple(class_metrics(cid, all_operating, all_ap) for cid in sorted(names)),
                           box_gaps=tuple(all_operating), image_metrics=tuple(images))
        if output_dir is not None:
            self._write(report, output_dir)
        return report

    @staticmethod
    def _write(report: GapReport, output_dir: str | Path) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=False)
        artifacts = {
            "box_gaps.json": [x.model_dump(mode="json") for x in report.box_gaps],
            "image_metrics.json": [x.model_dump(mode="json") for x in report.image_metrics],
            "weak_images.json": [x.model_dump(mode="json") for x in sorted(
                (image for image in report.image_metrics if image.weak),
                key=lambda image: (-image.weak_score, image.image_id))],
            "gap_report.json": report.model_dump(mode="json", exclude={"box_gaps", "image_metrics"}),
        }
        for name, value in artifacts.items():
            (path / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def analyze_gaps(dataset: DetectionDataset, predictions: PredictionResult,
                 config: GapAnalysisConfig | None = None,
                 output_dir: str | Path | None = None) -> GapReport:
    return GapAnalyzer(config).analyze(dataset, predictions, output_dir)
