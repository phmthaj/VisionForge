"""Prepare review templates or create a reviewed canonical dataset version."""

import argparse
import json
from pathlib import Path

from visionforge.tasks.object_detection.data import export_dataset, load_dataset
from visionforge.tasks.object_detection.data.schemas import DetectionDataset
from visionforge.tasks.object_detection.mining.schemas import MiningResult
from visionforge.tasks.object_detection.mining.selector import fingerprint
from visionforge.tasks.object_detection.refinement import AnnotationReview, AugmentationConfig, RefinementConfig, refine_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--mining", required=True, help="mining_result.json")
    parser.add_argument("--pool-unlabeled-yolo", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--review-template", help="Create a new review JSON file for manual editing")
    mode.add_argument("--reviews", help="Reviewed JSON file")
    parser.add_argument("--output", help="New dataset version directory")
    parser.add_argument("--dataset-id", help="New dataset identifier")
    parser.add_argument("--export-yolo", help="Optionally export the reviewed version to a new YOLO dataset directory")
    parser.add_argument("--augment", action="append", default=[],
                        choices=("brightness", "contrast", "gamma", "gaussian_blur", "horizontal_flip", "scale_down"))
    parser.add_argument("--target-class", type=int, action="append", default=[])
    parser.add_argument("--max-augmented", type=int, default=100)
    args = parser.parse_args()
    dataset = load_dataset(args.data)
    pool = load_dataset(args.pool, **({"missing_label_policy": "unlabeled"} if args.pool_unlabeled_yolo else {}))
    mining = MiningResult.model_validate_json(Path(args.mining).read_text(encoding="utf-8"))
    if mining.dataset_id != dataset.dataset_id or mining.pool_dataset_id != pool.dataset_id:
        raise ValueError("Mining result dataset IDs do not match")
    if Path(mining.pool_root_dir).resolve() != Path(pool.root_dir).resolve() or Path(mining.reference_root_dir).resolve() != Path(dataset.root_dir).resolve():
        raise ValueError("Mining result dataset roots do not match")
    if args.review_template:
        samples = {sample.image_id: sample for sample in pool.samples}
        templates = []
        for candidate in mining.selected:
            sample = samples[candidate.image_id]
            if sample.split not in ("pool", "unassigned") or sample.file_path != candidate.file_path or sample.split != candidate.split:
                raise ValueError(f"Invalid candidate: {candidate.image_id}")
            templates.append({"image_id": sample.image_id, "image_sha256": fingerprint(pool.root_dir, sample).sha256,
                              "reviewer": "", "verdict": "rejected", "confirmed_background": False,
                              "annotations": [a.model_dump(mode="json") for a in sample.annotations]})
        with Path(args.review_template).open("x", encoding="utf-8") as file:
            json.dump(templates, file, indent=2, ensure_ascii=False)
            file.write("\n")
        print("Review template created; inspect each image, enter reviewer and approve or reject it.")
        return
    if not args.output or not args.dataset_id:
        parser.error("--reviews requires --output and --dataset-id")
    reviews = tuple(AnnotationReview.model_validate(value) for value in json.loads(Path(args.reviews).read_text(encoding="utf-8")))
    config = RefinementConfig(dataset_id=args.dataset_id, augmentation=AugmentationConfig(
        operations=tuple(args.augment), target_class_ids=tuple(args.target_class), max_augmented_images=args.max_augmented))
    result = refine_dataset(dataset, pool, mining, reviews, config, args.output)
    print(result.model_dump_json(indent=2))
    if args.export_yolo:
        version = DetectionDataset.model_validate_json(Path(result.canonical_path).read_text(encoding="utf-8"))
        exported = export_dataset(version, args.export_yolo, "yolo")
        print("YOLO dataset YAML:", exported.config_path)


if __name__ == "__main__":
    main()
