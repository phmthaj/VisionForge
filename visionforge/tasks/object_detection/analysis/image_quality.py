"""Image properties and descriptive recall comparisons, not causal claims."""

from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageStat

from ..models.evaluator import compute_iou
from .schemas import DiagnosticConfig


def _image_pixels(path):
    with Image.open(path) as image:
        gray = image.convert("L")
        # Fixed upper dimension bounds cost; blur is measured at this resolution.
        gray.thumbnail((512, 512))
        width, height = gray.size
        stats = ImageStat.Stat(gray)
        pixels = list(gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata())
    total = total_sq = count = 0
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            i = y * width + x
            value = pixels[i - width] + pixels[i + width] + pixels[i - 1] + pixels[i + 1] - 4 * pixels[i]
            total += value; total_sq += value * value; count += 1
    variance = max(0.0, total_sq / count - (total / count) ** 2) if count else None
    return stats.mean[0], stats.stddev[0], variance


def analyze_image_quality(dataset, samples, image_metrics, config: DiagnosticConfig | None = None):
    config = config or DiagnosticConfig()
    metrics = {m.image_id: m for m in image_metrics}
    records = []
    for sample in samples:
        path = Path(sample.file_path)
        path = path if path.is_absolute() else Path(dataset.root_dir) / path
        brightness, contrast, blur = _image_pixels(path)
        annotations = sample.annotations
        overlaps = [compute_iou(a.bbox, b.bbox) for i, a in enumerate(annotations) for b in annotations[i + 1:]]
        areas = [a.bbox.area for a in annotations]
        aspects = [a.bbox.width / a.bbox.height for a in annotations]
        m = metrics[sample.image_id]
        records.append({"image_id": sample.image_id, "mean_luminance": brightness,
                        "intensity_stddev": contrast, "laplacian_variance": blur,
                        "object_count": len(annotations), "max_gt_iou": max(overlaps, default=0.0),
                        "mean_box_area": sum(areas) / len(areas) if areas else None,
                        "mean_relative_box_area": sum(areas) / len(areas) / (sample.width * sample.height) if areas else None,
                        "mean_box_aspect_ratio": sum(aspects) / len(aspects) if aspects else None,
                        "image_aspect_ratio": sample.width / sample.height,
                        "tp": m.tp, "fn": m.fn})
    groups = {}
    # Thresholds are explicitly descriptive defaults, not universal definitions.
    rules = {"brightness": ("mean_luminance", config.brightness_threshold),
             "contrast": ("intensity_stddev", config.contrast_threshold),
             "sharpness": ("laplacian_variance", config.sharpness_threshold),
             "object_density": ("object_count", config.object_density_threshold),
             "gt_overlap": ("max_gt_iou", config.gt_overlap_threshold),
             "image_aspect_ratio": ("image_aspect_ratio", config.image_aspect_ratio_threshold),
             "mean_box_aspect_ratio": ("mean_box_aspect_ratio", config.box_aspect_ratio_threshold),
             "mean_relative_box_area": ("mean_relative_box_area", config.relative_box_area_threshold)}
    for name, (key, threshold) in rules.items():
        buckets = defaultdict(lambda: {"images": 0, "tp": 0, "fn": 0})
        for record in records:
            value = record[key]
            bucket = "unknown" if value is None else "below" if value < threshold else "at_or_above"
            item = buckets[bucket]; item["images"] += 1; item["tp"] += record["tp"]; item["fn"] += record["fn"]
        for item in buckets.values():
            total = item["tp"] + item["fn"]
            item["recall"] = item["tp"] / total if total else None
        groups[name] = {"threshold": threshold, "buckets": dict(buckets)}
    return {"records": records, "groups": groups,
            "notes": "Luminance and contrast from grayscale 0-255; Laplacian variance after resize to at most 512 pixels. Group recall is descriptive, not causal."}
