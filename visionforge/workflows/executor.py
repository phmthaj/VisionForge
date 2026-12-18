"""Object detection service adapter for the controlled workflow."""

import json
import hashlib
from pathlib import Path
import yaml

from visionforge.core.experiments import EvaluationContext, fingerprint_file, fingerprint_json
from visionforge.tasks.object_detection.analysis import GapAnalysisConfig, GapReport, KPIConfig, analyze_gaps
from visionforge.tasks.object_detection.data import ExportConfig, export_dataset, load_dataset, validate_dataset
from visionforge.tasks.object_detection.data.exporter import ExportReport
from visionforge.tasks.object_detection.data.schemas import DetectionDataset
from visionforge.tasks.object_detection.mining import CLIPImageEmbedder, MiningConfig, mine_candidates
from visionforge.tasks.object_detection.mining.schemas import MiningResult
from visionforge.tasks.object_detection.models import (EvaluationConfig, ModelArtifact, ModelRegistry,
                                                        PredictionResult, TrainingConfig, InferenceConfig, register_detection_models)
from visionforge.tasks.object_detection.refinement import AnnotationReview, AugmentationConfig, RefinementConfig, refine_dataset


def load_canonical(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        return DetectionDataset.model_validate_json(path.read_text(encoding="utf-8"))
    return load_dataset(path)


def load_pool(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        return load_canonical(path)
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    options = {"missing_label_policy": "unlabeled"} if isinstance(config, dict) and config.get("format") == "yolo" else {}
    return load_dataset(path, **options)


def dataset_fingerprint(dataset, splits=("train", "val")):
    """Hash actual image bytes and ground truth, not merely dataset IDs."""
    samples = []
    for sample in sorted((s for s in dataset.samples if s.split in splits), key=lambda s: s.image_id):
        path = Path(sample.file_path)
        path = path if path.is_absolute() else Path(dataset.root_dir) / path
        samples.append({"image_id": sample.image_id, "split": sample.split, "width": sample.width,
                        "height": sample.height, "is_labeled": sample.is_labeled,
                        "annotations": [a.model_dump(mode="json") for a in sample.annotations],
                        "image_sha256": fingerprint_file(path)})
    return fingerprint_json({"classes": [c.model_dump(mode="json") for c in dataset.classes], "samples": samples})


def export_fingerprint(export_report_path):
    report = ExportReport.model_validate_json(Path(export_report_path).read_text(encoding="utf-8"))
    root = Path(report.output_dir)
    files = [{"path": str(path.relative_to(root)), "sha256": fingerprint_file(path)}
             for path in sorted(root.rglob("*")) if path.is_file() and not path.name.endswith(".cache")]
    return fingerprint_json({"report_sha256": fingerprint_file(export_report_path), "files": files})


class DetectionExecutor:
    def __init__(self, embedder=None):
        self.embedder = embedder

    @staticmethod
    def _adapter(state):
        registry = ModelRegistry(); register_detection_models(registry)
        adapter = registry.get_adapter(state.config.model_name)
        actual = "yolo" if adapter.spec.architecture == "YOLO11" else "rtdetr" if adapter.spec.architecture == "RT-DETR" else "unknown"
        if state.config.model_family.lower().replace("-", "") != actual:
            raise ValueError("Model family does not match the registered model")
        return adapter

    def prepare(self, state, work_dir):
        dataset = load_canonical(state.dataset_path)
        if dataset.dataset_id != state.dataset_id:
            raise ValueError("Dataset ID differs from workflow state")
        report = validate_dataset(dataset)
        if not report.is_valid:
            raise ValueError(f"Dataset validation failed: {report.to_summary()}")
        if not dataset.get_split("train") or not dataset.get_split("val"):
            raise ValueError("Training and validation splits are required")
        digest = dataset_fingerprint(dataset)
        prepared = work_dir / "dataset.json"
        prepared.write_text(dataset.model_dump_json(indent=2) + "\n", encoding="utf-8")
        exported = export_dataset(dataset, work_dir / "export", self._adapter(state).spec.dataset_format,
                                  ExportConfig(splits=("train", "val"), image_mode="copy"))
        if exported.dropped_annotations:
            raise ValueError("Dataset export dropped annotations")
        export_path = work_dir / "export_report.json"
        export_path.write_text(exported.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return {"prepared_dataset_path": str(prepared), "export_report_path": str(export_path),
                "validated_fingerprint": digest, "export_fingerprint": export_fingerprint(export_path),
                "artifacts": [("dataset", prepared), ("export_report", export_path)]}

    def _validated_dataset(self, state):
        if not state.prepared_dataset_path or not state.validated_fingerprint:
            raise ValueError("Dataset has not been validated")
        dataset = load_canonical(state.prepared_dataset_path)
        if dataset.dataset_id != state.dataset_id or dataset_fingerprint(dataset) != state.validated_fingerprint:
            raise ValueError("Validated dataset changed since preparation")
        return dataset

    def train(self, state, work_dir):
        dataset = self._validated_dataset(state)
        if not state.export_report_path or not state.export_fingerprint or export_fingerprint(state.export_report_path) != state.export_fingerprint:
            raise ValueError("Prepared dataset export changed since validation")
        export = ExportReport.model_validate_json(Path(state.export_report_path).read_text(encoding="utf-8"))
        values = dict(state.config.training)
        values["epochs"] = state.config.baseline_epochs if state.round == 0 else state.plan.epochs
        if state.round:
            if not state.model_artifact_path:
                raise ValueError("Fine-tuning requires a previous model artifact")
            previous = ModelArtifact.model_validate_json(Path(state.model_artifact_path).read_text(encoding="utf-8"))
            values.update({"use_pretrained_weights": False, "initial_checkpoint": previous.checkpoint_path})
        cfg = TrainingConfig.model_validate(values)
        result = self._adapter(state).train(dataset, export, cfg, state.experiment_id, work_dir / "training")
        if dataset_fingerprint(dataset) != state.validated_fingerprint or export_fingerprint(state.export_report_path) != state.export_fingerprint:
            raise ValueError("Dataset or export changed during training; checkpoint will not be registered")
        artifact_path = work_dir / "training" / "model_artifact.json"
        return {"model_artifact_path": str(artifact_path),
                "artifacts": [("model_artifact", artifact_path), ("checkpoint", Path(result.best_model.checkpoint_path)),
                              ("training_result", work_dir / "training" / "training_result.json")]}

    def evaluate(self, state, work_dir):
        dataset = self._validated_dataset(state)
        if not state.model_artifact_path:
            raise ValueError("Evaluation requires a checkpoint artifact")
        artifact = ModelArtifact.model_validate_json(Path(state.model_artifact_path).read_text(encoding="utf-8"))
        if not Path(artifact.checkpoint_path).is_file():
            raise ValueError("Evaluation checkpoint is missing")
        cfg = EvaluationConfig.model_validate({**state.config.evaluation, "split": "val"})
        if cfg.prediction_confidence_threshold > .001:
            raise ValueError("Evaluation predictions need confidence <= 0.001 for gap analysis")
        before = dataset_fingerprint(dataset, ("val",))
        result = self._adapter(state).evaluate(artifact, dataset, cfg, work_dir / "evaluation")
        if dataset_fingerprint(dataset, ("val",)) != before:
            raise ValueError("Validation dataset changed during evaluation")
        context = EvaluationContext(evaluation_set_fingerprint=before,
                                    class_mapping_fingerprint=fingerprint_json([c.model_dump(mode="json") for c in dataset.classes]),
                                    metric_protocol=result.metric_protocol, confidence_threshold=cfg.operating_confidence_threshold,
                                    iou_threshold=cfg.operating_iou_threshold, image_count=result.evaluated_images,
                                    parameters={"config": cfg.model_dump(mode="json"), "evaluator": result.evaluator_name,
                                                "version": result.evaluator_version})
        path = work_dir / "evaluation" / "metrics" / "evaluation_result.json"
        return {"metrics": result.metrics.model_dump(mode="json"), "context": context,
                "evaluation_result_path": str(path), "predictions_path": result.predictions_path,
                "artifacts": [("evaluation", path), ("predictions", Path(result.predictions_path))]}

    def analyze(self, state, work_dir, predictions_path, objectives):
        dataset = self._validated_dataset(state)
        predictions = PredictionResult.model_validate_json(Path(predictions_path).read_text(encoding="utf-8"))
        config = EvaluationConfig.model_validate({**state.config.evaluation, "split": "val"})
        gap_dir = work_dir / "gap"
        targets = {}
        for objective in objectives:
            if objective.metric in ("map50", "precision", "recall") and objective.operator in (">=", ">"):
                if not 0 <= objective.target <= 1:
                    raise ValueError("Detection KPI thresholds must be within [0, 1]")
                targets[objective.metric] = max(targets.get(objective.metric, 0.0), objective.target)
        kpi = KPIConfig(default_ap50=targets.get("map50", .7), default_precision=targets.get("precision"),
                        default_recall=targets.get("recall"))
        report = analyze_gaps(dataset, predictions, GapAnalysisConfig(split="val", confidence_threshold=config.operating_confidence_threshold,
                                                                       match_iou_threshold=config.operating_iou_threshold, kpi=kpi), gap_dir)
        return {"gap_dir": str(gap_dir), "artifacts": [("gap_report", gap_dir / "gap_report.json"),
                                                       ("weak_images", gap_dir / "weak_images.json")]}

    def mine(self, state, work_dir):
        dataset = self._validated_dataset(state)
        pool = load_pool(state.config.pool_path)
        folder = Path(state.gap_dir)
        data = json.loads((folder / "gap_report.json").read_text(encoding="utf-8"))
        data["image_metrics"] = json.loads((folder / "image_metrics.json").read_text(encoding="utf-8"))
        data["box_gaps"] = json.loads((folder / "box_gaps.json").read_text(encoding="utf-8"))
        gap = GapReport.model_validate(data)
        if set(state.plan.target_class_ids) - {c.class_id for c in dataset.classes}:
            raise ValueError("Plan references an unknown class")
        if state.plan.target_class_ids:
            target_ids = set(state.plan.target_class_ids)
            filtered = tuple(m.model_copy(update={"weak": m.weak and any(
                c.class_id in target_ids and (c.fp or c.fn or c.meets_kpi is False) for c in m.classes)})
                for m in gap.image_metrics)
            gap = gap.model_copy(update={"image_metrics": filtered,
                                         "box_gaps": tuple(b for b in gap.box_gaps if b.class_id in target_ids)})
        result = mine_candidates(dataset, pool, gap, self.embedder or CLIPImageEmbedder(),
                                 MiningConfig(budget=state.plan.mining_budget), work_dir / "mining")
        if not result.selected:
            raise ValueError("Mining found no candidates for review")
        path = work_dir / "mining" / "mining_result.json"
        return {"mining_result_path": str(path), "artifacts": [("mining_result", path)]}

    def validate_candidates(self, state, work_dir):
        from .auto_validation import validate_candidates
        dataset = self._validated_dataset(state)
        pool = load_pool(state.config.pool_path)
        mining = MiningResult.model_validate_json(Path(state.mining_result_path).read_text(encoding="utf-8"))
        selected = {c.image_id for c in mining.selected}
        samples = tuple(s.model_copy(update={"split": "pool"}) for s in pool.samples if s.image_id in selected)
        if len(samples) != len(selected) or not samples:
            raise ValueError("Mining candidates missing from pool")
        prediction_pool = pool.model_copy(update={"samples": samples})
        artifact = ModelArtifact.model_validate_json(Path(state.model_artifact_path).read_text(encoding="utf-8"))
        cfg = InferenceConfig(confidence_threshold=min(0.05, state.config.auto_confidence),
                              device=state.config.training.get("device", "auto"))
        predictions = self._adapter(state).predict(artifact, prediction_pool, "pool", cfg, work_dir / "predictions")
        report = validate_candidates(dataset, pool, mining, predictions, state.config.review_mode,
                                     state.config.auto_confidence, state.config.auto_iou)
        path = work_dir / "auto_validation_report.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"auto_validation_path": str(path), "auto_validation_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "artifacts": [("auto_validation_report", path)]}

    def refine(self, state, work_dir):
        dataset = self._validated_dataset(state)
        pool = load_pool(state.config.pool_path)
        mining = MiningResult.model_validate_json(Path(state.mining_result_path).read_text(encoding="utf-8"))
        reviews = ()
        if state.auto_validation_path:
            from .auto_validation import automatic_decisions
            raw = Path(state.auto_validation_path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != state.auto_validation_sha256:
                raise ValueError("Automatic validation report changed")
            report = json.loads(raw)
            reviews = automatic_decisions(report, pool)
        if state.reviews_path:
            raw_reviews = Path(state.reviews_path).read_bytes()
            if hashlib.sha256(raw_reviews).hexdigest() != state.reviews_sha256:
                raise ValueError("Review file changed after submission")
            reviews += tuple(AnnotationReview.model_validate(item) for item in json.loads(raw_reviews))
        cfg = RefinementConfig(dataset_id=f"{dataset.dataset_id}_round_{state.round + 1}_{state.workflow_id[-8:]}",
                               augmentation=AugmentationConfig(operations=state.plan.augmentation,
                                                               target_class_ids=state.plan.target_class_ids,
                                                               max_augmented_images=state.plan.max_augmented_images))
        result = refine_dataset(dataset, pool, mining, reviews, cfg, work_dir / "version")
        if not result.added_images and not result.augmented_images:
            raise ValueError("Refinement produced no training changes")
        return {"dataset_path": result.canonical_path, "dataset_id": result.dataset_id,
                "artifacts": [("refinement_manifest", Path(result.manifest_path)), ("dataset_version", Path(result.canonical_path))]}
