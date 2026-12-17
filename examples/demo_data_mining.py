"""Retrieve review candidates from saved Gap Analyzer artifacts.

Install visionforge[mining] first. CLIP weights are downloaded on first use.
The pool YAML must describe pool images; held-out images are never selected.
"""

import argparse
import json
from pathlib import Path

from visionforge.tasks.object_detection.analysis import GapReport
from visionforge.tasks.object_detection.data import load_dataset
from visionforge.tasks.object_detection.mining import CLIPImageEmbedder, MiningConfig, mine_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Reference dataset YAML, including validation/test")
    parser.add_argument("--pool", required=True, help="Candidate dataset YAML")
    parser.add_argument("--gap-dir", required=True, help="Directory containing gap_report, image_metrics and box_gaps JSON")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--max-queries", type=int, default=20)
    parser.add_argument("--query-mode", choices=("image", "object"), default="image")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--pool-unlabeled-yolo", action="store_true", help="Missing YOLO labels in pool mean unlabeled images")
    args = parser.parse_args()
    dataset = load_dataset(args.data)
    pool = load_dataset(args.pool, **({"missing_label_policy": "unlabeled"} if args.pool_unlabeled_yolo else {}))
    folder = Path(args.gap_dir)
    data = json.loads((folder / "gap_report.json").read_text(encoding="utf-8"))
    data["image_metrics"] = json.loads((folder / "image_metrics.json").read_text(encoding="utf-8"))
    data["box_gaps"] = json.loads((folder / "box_gaps.json").read_text(encoding="utf-8"))
    report = GapReport.model_validate(data)
    result = mine_candidates(dataset, pool, report, CLIPImageEmbedder(args.model, args.device),
                             MiningConfig(budget=args.budget, max_queries=args.max_queries, query_mode=args.query_mode), args.output)
    print(f"Queries: {len(result.queries)}; candidates: {result.candidate_count}; "
          f"selected for review: {len(result.selected)}; excluded: {len(result.excluded)}")
    print(f"Result: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
