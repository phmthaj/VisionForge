"""Prepare deterministic train/pool partitions for VisionForge workflows."""

import hashlib
import json
import math
import tempfile
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from visionforge.core.experiments.fingerprint import fingerprint_file
from .loader import load_dataset
from .schemas import DetectionDataset
from .validator import validate_dataset


class DatasetPreparationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    dataset_path: str = Field(min_length=1, description="Dataset YAML, canonical JSON, or directory containing one YAML")
    dataset_format: Literal["yolo", "coco", "voc"] | None = None
    pool_fraction: float = Field(default=0.2, ge=0, lt=1)
    seed: int = 42


class DatasetPreparationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    preparation_id: str
    dataset_path: str
    pool_path: str | None
    manifest_path: str
    validation_report_path: str
    train_count: int
    pool_count: int
    validation_count: int
    test_count: int
    validation_warning_count: int = 0
    warnings: tuple[str, ...] = ()


def _source_path(raw):
    path = Path(raw).expanduser().resolve(strict=True)
    if path.is_dir():
        candidates = sorted({*path.glob('*.yaml'), *path.glob('*.yml')})
        if len(candidates) != 1:
            raise ValueError('Dataset directory must contain exactly one YAML; supply the config path explicitly')
        path = candidates[0]
    if not path.is_file():
        raise ValueError('Dataset path must be a file or a dataset directory')
    return path


def _load_source(config):
    source = _source_path(config.dataset_path)
    if source.suffix.lower() == '.json':
        if config.dataset_format is not None:
            raise ValueError('dataset_format is not applicable to canonical JSON')
        return source, DetectionDataset.model_validate_json(source.read_text(encoding='utf-8'))
    if source.suffix.lower() not in ('.yaml', '.yml'):
        raise ValueError('Expected a YAML config or VisionForge canonical JSON')
    payload = yaml.safe_load(source.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError('Dataset YAML must contain a mapping')
    format_name = config.dataset_format or payload.get('format')
    if not format_name and 'names' in payload and 'train' in payload and 'val' in payload:
        format_name = 'yolo'
    if format_name not in ('yolo', 'coco', 'voc'):
        raise ValueError('Provide dataset_format for this dataset YAML')
    raw_root = payload.get('path', '.')
    if not isinstance(raw_root, str):
        raise ValueError('Dataset path in YAML must be a string')
    root = Path(raw_root).expanduser()
    if not root.is_absolute():
        root = source.parent / root
        # Ultralytics downloadable YAMLs often name their own directory.
        if not root.exists() and Path(raw_root).name == source.parent.name and len(Path(raw_root).parts) == 1:
            root = source.parent
    payload['path'] = str(root.resolve(strict=True))
    payload['format'] = format_name
    # A temporary normalized YAML avoids changing the user's source configuration.
    with tempfile.TemporaryDirectory(prefix='visionforge-dataset-') as temp:
        normalized = Path(temp) / 'data.yaml'
        normalized.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
        dataset = load_dataset(normalized, dataset_format=format_name)
    return source, dataset


def prepare_dataset(config, output_root):
    """Validate, split and persist canonical references without modifying input files."""
    config = DatasetPreparationConfig.model_validate(config)
    source, dataset = _load_source(config)
    train, val = dataset.get_split('train'), dataset.get_split('val')
    if not train or not val:
        raise ValueError('The source dataset requires non-empty train and validation splits')
    if any(not sample.is_labeled for sample in (*train, *val)):
        raise ValueError('Training and validation samples must be labeled')
    if dataset.get_split('pool') or dataset.get_split('unassigned'):
        raise ValueError('Source contains pool or unassigned samples; supply a supervised train/validation dataset')
    report = validate_dataset(dataset)
    if not report.is_valid:
        raise ValueError(f'Dataset validation failed: {report.to_summary()}')

    # Identical image bytes always stay together so a duplicate cannot be split
    # between training and the pool. Hash each file once for the split manifest.
    groups = defaultdict(list)
    for sample in train:
        path = Path(sample.file_path)
        path = path if path.is_absolute() else Path(dataset.root_dir) / path
        groups[fingerprint_file(path)].append(sample)
    ranked = sorted(groups, key=lambda digest: hashlib.sha256(f'{config.seed}:{digest}'.encode()).hexdigest())
    target = math.floor(len(train) * config.pool_fraction)
    if config.pool_fraction and (target < 1 or len(groups) < 2):
        raise ValueError('Not enough distinct training images to create a non-empty pool')
    selected, count = set(), 0
    remaining_classes = Counter(a.class_id for sample in train for a in sample.annotations)
    for digest in ranked:
        if count >= target or len(selected) == len(groups) - 1:
            break
        group_classes = Counter(a.class_id for sample in groups[digest] for a in sample.annotations)
        if any(remaining_classes[class_id] <= amount for class_id, amount in group_classes.items()):
            continue
        selected.add(digest)
        remaining_classes.subtract(group_classes)
        count += len(groups[digest])
    pool_ids = {s.image_id for digest in selected for s in groups[digest]}
    if config.pool_fraction and not pool_ids:
        raise ValueError('Unable to produce a non-empty pool')
    baseline_samples = tuple(s for s in dataset.samples if s.image_id not in pool_ids)
    pool_samples = tuple(s.model_copy(update={'split': 'pool'}) for s in train if s.image_id in pool_ids)
    preparation_id = 'prep_' + uuid.uuid4().hex
    baseline = DetectionDataset.model_validate({**dataset.model_dump(mode='json'), 'dataset_id': preparation_id + '_baseline',
                                                'samples': baseline_samples})
    pool = (DetectionDataset.model_validate({**dataset.model_dump(mode='json'), 'dataset_id': preparation_id + '_pool',
                                             'samples': pool_samples}) if pool_samples else None)
    train_classes = Counter(a.class_id for sample in baseline.get_split('train') for a in sample.annotations)
    missing = [c.name for c in dataset.classes if c.class_id not in train_classes]
    warnings = ['Datasets reference original image files; do not change or remove them during a workflow.',
                'Duplicate detection is based on exact file bytes; visually similar images can still cross splits.']
    if missing:
        warnings.append('Classes without train annotations: ' + ', '.join(missing))
    if count < target:
        warnings.append('Pool is smaller than requested to preserve training class coverage and duplicate groups.')
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / preparation_id
    folder.mkdir(exist_ok=False)
    try:
        baseline_path = folder / 'dataset.json'
        pool_path = folder / 'pool.json'
        report_path = folder / 'validation_report.json'
        manifest_path = folder / 'manifest.json'
        baseline_path.write_text(baseline.model_dump_json(indent=2) + '\n', encoding='utf-8')
        if pool:
            pool_path.write_text(pool.model_dump_json(indent=2) + '\n', encoding='utf-8')
        report_path.write_text(report.model_dump_json(indent=2) + '\n', encoding='utf-8')
        manifest = {'preparation_id': preparation_id, 'source_config': str(source),
                    'source_config_sha256': fingerprint_file(source), 'source_dataset_id': dataset.dataset_id,
                    'source_root': dataset.root_dir, 'split_algorithm': 'sha256(seed:image_sha256)',
                    'seed': config.seed, 'requested_pool_fraction': config.pool_fraction,
                    'train_count': len(train)-len(pool_ids), 'pool_count': len(pool_ids),
                    'validation_count': len(val), 'test_count': len(dataset.get_split('test')),
                    'pool_image_ids': sorted(pool_ids), 'warnings': warnings}
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    except Exception:
        import shutil
        shutil.rmtree(folder)
        raise
    return DatasetPreparationResult(preparation_id=preparation_id, dataset_path=str(baseline_path),
        pool_path=str(pool_path) if pool else None, manifest_path=str(manifest_path),
        validation_report_path=str(report_path), train_count=len(train)-len(pool_ids), pool_count=len(pool_ids),
        validation_count=len(val), test_count=len(dataset.get_split('test')),
        validation_warning_count=report.num_warnings, warnings=tuple(warnings))
