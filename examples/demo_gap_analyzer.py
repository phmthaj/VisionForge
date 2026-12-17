"""Analyze saved predictions; no checkpoint or model inference required."""

import argparse
from pathlib import Path

from visionforge.tasks.object_detection.analysis import DiagnosticConfig, GapAnalysisConfig, KPIConfig, analyze_gaps, analyze_diagnostics
from visionforge.tasks.object_detection.data import load_dataset
from visionforge.tasks.object_detection.models import PredictionResult


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Dataset YAML")
    parser.add_argument("--predictions", required=True, help="Saved canonical predictions.json")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--kpi", type=float, default=0.70)
    parser.add_argument("--class-kpi", action="append", default=[], metavar="ID=AP50")
    parser.add_argument("--precision-kpi", type=float)
    parser.add_argument("--recall-kpi", type=float)
    parser.add_argument("--class-precision-kpi", action="append", default=[], metavar="ID=PRECISION")
    parser.add_argument("--class-recall-kpi", action="append", default=[], metavar="ID=RECALL")
    parser.add_argument("--max-ap-confidence-floor", type=float, default=0.001)
    parser.add_argument("--brightness-threshold", type=float, default=85.0)
    parser.add_argument("--sharpness-threshold", type=float, default=100.0)
    parser.add_argument("--diagnostics", action="store_true", help="Run V2 error, scale, confusion and image quality analysis")
    args = parser.parse_args()
    def parse_overrides(items, option):
        overrides = {}
        for item in items:
            try:
                class_id, target = item.split("=", 1)
                class_id = int(class_id)
                if class_id in overrides:
                    raise ValueError("duplicate class ID")
                overrides[class_id] = float(target)
            except ValueError as exc:
                parser.error(f"invalid {option} {item!r}: {exc}")
        return overrides
    dataset = load_dataset(args.data)
    predictions = PredictionResult.model_validate_json(Path(args.predictions).read_text(encoding="utf-8"))
    config = GapAnalysisConfig(split=args.split, confidence_threshold=args.confidence,
                               max_ap_confidence_floor=args.max_ap_confidence_floor,
                               kpi=KPIConfig(default_ap50=args.kpi,
                                             per_class_ap50=parse_overrides(args.class_kpi, "--class-kpi"),
                                             default_precision=args.precision_kpi, default_recall=args.recall_kpi,
                                             per_class_precision=parse_overrides(args.class_precision_kpi, "--class-precision-kpi"),
                                             per_class_recall=parse_overrides(args.class_recall_kpi, "--class-recall-kpi")))
    if args.diagnostics:
        report = analyze_diagnostics(dataset, predictions, config, output_dir=args.output,
                                     config=DiagnosticConfig(brightness_threshold=args.brightness_threshold,
                                                             sharpness_threshold=args.sharpness_threshold))
        print("Diagnostic counts:", report.error_counts)
        print("Semantic backend:", report.semantic_status)
    else:
        report = analyze_gaps(dataset, predictions, config, args.output)
        print(f"Images: {report.num_images}; weak: {report.num_weak_images}; "
              f"TP/FP/FN: {report.tp}/{report.fp}/{report.fn}")
    print(f"Results: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
