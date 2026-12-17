"""Orchestrate V2 analyses on canonical datasets and stored predictions."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from .confusion_analyzer import analyze_confusion
from .error_taxonomy import diagnose_image
from .gap_analyzer import GapAnalyzer
from .image_quality import analyze_image_quality
from .scale_analyzer import analyze_scale
from .schemas import DiagnosticConfig, DiagnosticReport, GapAnalysisConfig
from .semantic_analyzer import analyze_semantics


def analyze_diagnostics(dataset, predictions, gap_config: GapAnalysisConfig | None = None,
                        config: DiagnosticConfig | None = None, output_dir: str | Path | None = None,
                        semantic_backend=None) -> DiagnosticReport:
    """Run V1 validation and V2 diagnostics; optionally write a fresh output directory."""
    gap_config = gap_config or GapAnalysisConfig()
    config = config or DiagnosticConfig()
    if config.min_diagnostic_iou >= gap_config.match_iou_threshold:
        raise ValueError("min_diagnostic_iou must be below the operating IoU threshold")
    gap_report = GapAnalyzer(gap_config).analyze(dataset, predictions)
    samples = sorted(dataset.get_split(gap_config.split), key=lambda s: s.image_id)
    prediction_index = {image.image_id: image for image in predictions.images}
    names = {item.class_id: item.name for item in dataset.classes}
    by_image = defaultdict(list)
    for box in gap_report.box_gaps:
        by_image[box.image_id].append(box)
    diagnoses = tuple(d for sample in samples for d in diagnose_image(
        sample, prediction_index[sample.image_id], by_image[sample.image_id],
        gap_config.confidence_threshold, gap_config.match_iou_threshold, config.min_diagnostic_iou))
    counts = Counter(d.error_type for d in diagnoses)
    kinds = ("localization", "classification", "duplicate", "background", "missed_detection", "low_confidence", "combined")
    weak_ids = {image.image_id for image in gap_report.image_metrics if image.weak}
    hypotheses = analyze_semantics(samples, weak_ids, diagnoses, semantic_backend) if semantic_backend is not None else ()
    actions = {
        "localization": "Inspect annotation quality and compare training recipes.",
        "classification": "Mine and inspect examples distinguishing confused classes.",
        "duplicate": "Inspect postprocessing, confidence and NMS settings where applicable.",
        "background": "Inspect unexplained false positives; consider hard-negative mining only when background is confirmed.",
        "missed_detection": "Inspect missed objects and consider targeted data mining.",
        "low_confidence": "Inspect confidence calibration and training examples.",
        "combined": "Inspect annotations and examples with class and localization errors.",
    }
    size_analysis = analyze_scale(samples, gap_report.box_gaps)
    quality = analyze_image_quality(dataset, samples, gap_report.image_metrics, config) if config.analyze_image_quality else None
    candidates = [{"evidence": kind, "suggestion": action} for kind, action in actions.items() if counts[kind]]
    small = size_analysis["absolute_pixels"].get("small")
    if small and small["ground_truth_count"] >= 5 and small["recall"] < .7:
        candidates.append({"evidence": "small object recall below 0.7, at least 5 objects",
                           "suggestion": "Compare tiling, crops or higher resolution in a controlled experiment."})
    if quality:
        brightness = quality["groups"]["brightness"]["buckets"]
        dark, other = brightness.get("below"), brightness.get("at_or_above")
        if dark and other and dark["tp"] + dark["fn"] >= 5 and other["tp"] + other["fn"] >= 5 and dark["recall"] < other["recall"]:
            candidates.append({"evidence": "lower recall in darker images, at least 5 objects per group",
                               "suggestion": "Inspect dark examples and evaluate photometric augmentation."})
    report = DiagnosticReport(
        dataset_id=dataset.dataset_id, model_artifact_id=predictions.model_artifact_id,
        config=config, operating_confidence=gap_config.confidence_threshold,
        operating_iou=gap_config.match_iou_threshold,
        prediction_confidence_floor=predictions.config.confidence_threshold,
        error_counts={kind: counts[kind] for kind in kinds}, diagnostics=diagnoses,
        size_analysis=size_analysis,
        confusion_matrix=analyze_confusion(samples, prediction_index, names, gap_config.confidence_threshold, gap_config.match_iou_threshold),
        image_quality=quality,
        semantic_status="completed" if semantic_backend is not None else "not_configured",
        semantic_hypotheses=hypotheses,
        candidate_actions=tuple(candidates),
        interpretation=("Taxonomy labels are IoU-based hypotheses; classification/localization/combined pair an FP with an FN.",
                        "Background means an unexplained false positive under the configured matching rules; it does not establish that the prediction is on background.",
                        "Low-confidence diagnoses overlap FN and must not be added to FP/FN totals; predictions below the saved floor are unavailable.",
                        "Confusion matrix uses independent class-agnostic matching and may not agree with class-aware V1 counts.",
                        "Image quality comparisons and semantic tags are descriptive hypotheses, not causal findings."))
    if output_dir is not None:
        # V1 artifacts remain available alongside the V2 structured report.
        GapAnalyzer._write(gap_report, output_dir)
        path = Path(output_dir) / "diagnostic_report.json"
        path.write_text(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report
