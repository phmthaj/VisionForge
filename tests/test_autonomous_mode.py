import json
import runpy
from pathlib import Path

import pytest

from visionforge.tasks.object_detection.data.schemas import Annotation, BoundingBox
from visionforge.tasks.object_detection.mining import MiningConfig, mine_candidates
from visionforge.tasks.object_detection.models.schemas import DetectionPrediction, ImagePrediction, InferenceConfig, PredictionResult
from visionforge.tasks.object_detection.refinement import AnnotationReview, RefinementConfig, refine_dataset
from visionforge.workflows import WorkflowConfig
from visionforge.workflows.auto_validation import automatic_decisions, validate_candidates


def fixture(tmp_path, second_unlabeled=False):
    helpers = runpy.run_path(str(Path(__file__).with_name('test_data_mining.py')))
    dataset, pool, gap = helpers['create_fixture'](tmp_path)
    annotation = Annotation(class_id=0, bbox=BoundingBox(xmin=1, ymin=1, xmax=16, ymax=16))
    samples = tuple(s.model_copy(update={'is_labeled': True, 'annotations': (annotation,)})
                    if s.image_id in ('pool1', 'pool2', 'duplicate') and not (second_unlabeled and s.image_id == 'pool2') else s
                    for s in pool.samples)
    pool = pool.model_copy(update={'samples': samples})
    mining = mine_candidates(dataset, pool, gap, helpers['TestEmbedder'](), MiningConfig(budget=2))
    image_index = {s.image_id: s for s in pool.samples}
    images = tuple(ImagePrediction(image_id=c.image_id, file_path=c.file_path, width=32, height=32,
                   predictions=(DetectionPrediction(class_id=0, bbox=annotation.bbox,
                                confidence=.95 if i == 0 else .3),)) for i, c in enumerate(mining.selected))
    predictions = PredictionResult(dataset_id='pool', model_artifact_id='m', images=images,
                                   config=InferenceConfig(confidence_threshold=.05), inference_time_seconds=0)
    return dataset, pool, mining, predictions, image_index


def test_hybrid_validates_and_human_reviews_only_uncertain(tmp_path):
    dataset, pool, mining, predictions, samples = fixture(tmp_path)
    report = validate_candidates(dataset, pool, mining, predictions, 'hybrid', .8, .5)
    assert [e['decision'] for e in report['entries']] == ['approved', 'needs_review']
    automatic = automatic_decisions(report, pool)
    uncertain = report['entries'][1]
    human = AnnotationReview(image_id=uncertain['image_id'], image_sha256=uncertain['image_sha256'],
                             reviewer='person', verdict='approved', annotations=samples[uncertain['image_id']].annotations)
    result = refine_dataset(dataset, pool, mining, automatic + (human,), RefinementConfig(dataset_id='v2'), tmp_path / 'v2')
    manifest = json.loads(Path(result.manifest_path).read_text())
    operations = {item['operation'] for item in manifest['images']}
    assert {'auto_validated_copy', 'reviewed_copy'} <= operations
    assert result.added_images == 2


def test_autonomous_rejects_uncertain_and_changed_pool(tmp_path):
    dataset, pool, mining, predictions, _ = fixture(tmp_path)
    report = validate_candidates(dataset, pool, mining, predictions, 'autonomous', .8, .5)
    assert [e['decision'] for e in report['entries']] == ['approved', 'rejected']
    decisions = automatic_decisions(report, pool)
    result = refine_dataset(dataset, pool, mining, decisions, RefinementConfig(dataset_id='v2'), tmp_path / 'v2')
    assert result.added_images == 1 and result.rejected_images == 1
    sample = pool.samples[0]
    changed = sample.model_copy(update={'annotations': ()})
    tampered = pool.model_copy(update={'samples': (changed,) + pool.samples[1:]})
    if sample.image_id in {entry['image_id'] for entry in report['entries']}:
        with pytest.raises(ValueError, match='changed'):
            automatic_decisions(report, tampered)


def test_unlabeled_and_missing_predictions_never_auto_approved(tmp_path):
    dataset, pool, mining, predictions, _ = fixture(tmp_path, second_unlabeled=True)
    result = validate_candidates(dataset, pool, mining, predictions, 'hybrid', .8, .5)
    for candidate, entry in zip(mining.selected, result['entries']):
        if not candidate.is_labeled:
            assert entry['decision'] == 'needs_review'
    with pytest.raises(ValueError, match='cover selected'):
        validate_candidates(dataset, pool, mining, predictions.model_copy(update={'images': predictions.images[:1]}), 'hybrid', .8, .5)


def test_modes_require_explicit_trust_for_refinement():
    assert WorkflowConfig(dataset_path='data').review_mode == 'manual'
    with pytest.raises(ValueError, match='trusted labeled pool'):
        WorkflowConfig(dataset_path='data', pool_path='pool', review_mode='hybrid')
    assert WorkflowConfig(dataset_path='data', max_rounds=0, review_mode='autonomous').review_mode == 'autonomous'


def test_hybrid_workflow_stops_only_for_uncertain_review(tmp_path):
    helpers = runpy.run_path(str(Path(__file__).with_name('test_deft_workflow.py')))
    workflow, existing, pool = helpers['setup'](tmp_path)
    annotation = Annotation(class_id=0, bbox=BoundingBox(xmin=1, ymin=1, xmax=16, ymax=16))
    pool = pool.model_copy(update={'samples': tuple(
        s.model_copy(update={'is_labeled': True, 'annotations': (annotation,)}) if s.image_id in ('pool1', 'duplicate') else s
        for s in pool.samples)})
    Path(existing.config.pool_path).write_text(pool.model_dump_json())
    workflow.executor.pool = pool
    from visionforge.workflows.executor import DetectionExecutor
    from visionforge.workflows import RefinementPlan
    from visionforge.core.experiments import Objective

    class Adapter:
        def predict(self, artifact, dataset, split, config, output_dir):
            images = tuple(ImagePrediction(image_id=s.image_id, file_path=s.file_path, width=s.width, height=s.height,
                           predictions=(DetectionPrediction(class_id=0, bbox=annotation.bbox,
                                        confidence=.95 if i == 0 else .3),))
                           for i, s in enumerate(dataset.get_split(split)))
            return PredictionResult(dataset_id=dataset.dataset_id, model_artifact_id='m', images=images,
                                    config=config, inference_time_seconds=0)

    executor = DetectionExecutor()
    executor._validated_dataset = lambda state: __import__('visionforge.workflows.executor', fromlist=['load_canonical']).load_canonical(state.dataset_path)
    executor._adapter = lambda state: Adapter()
    workflow.executor.validate_candidates = executor.validate_candidates
    cfg = existing.config.model_copy(update={'review_mode': 'hybrid', 'trusted_labeled_pool': True})
    state = workflow.create(cfg, name='hybrid', objectives=[Objective(metric='map50', operator='>=', target=.7)])
    state = workflow.run_until_blocked(state.workflow_id)
    assert state.stage == 'planning'
    workflow.submit_plan(state.workflow_id, RefinementPlan(mining_budget=2, epochs=1))
    state = workflow.run_until_blocked(state.workflow_id)
    assert state.stage == 'awaiting_review'
    report = json.loads(Path(state.auto_validation_path).read_text())
    assert sorted(e['decision'] for e in report['entries']) == ['approved', 'needs_review']
    template = workflow.create_review_template(state.workflow_id, tmp_path / 'hybrid-review.json')
    rows = json.loads(template.read_text())
    assert len(rows) == 1 and rows[0]['image_id'] == next(e['image_id'] for e in report['entries'] if e['decision'] == 'needs_review')
    rows[0].update(reviewer='human', verdict='approved', annotations=[annotation.model_dump(mode='json')])
    template.write_text(json.dumps(rows))
    state = workflow.submit_reviews(state.workflow_id, template)
    assert state.stage == 'refining'
    state = workflow.run_until_blocked(state.workflow_id)
    assert state.stage == 'completed'


def test_trusted_ground_truth_accepted_without_model_agreement(tmp_path):
    from visionforge.workflows.auto_validation import validate_trusted_candidates
    dataset, pool, mining, predictions, _ = fixture(tmp_path)
    report = validate_trusted_candidates(dataset, pool, mining, 'autonomous')
    assert all(e['decision'] == 'approved' for e in report['entries'])
    assert report['policy_version'] == 'trusted_ground_truth_v1'
    result = refine_dataset(dataset, pool, mining, automatic_decisions(report, pool),
                            RefinementConfig(dataset_id='v2'), tmp_path / 'trusted-v2')
    assert result.added_images == len(mining.selected)


def test_trusted_validation_unlabeled_never_becomes_background(tmp_path):
    from visionforge.workflows.auto_validation import validate_trusted_candidates
    dataset, pool, mining, _, _ = fixture(tmp_path, second_unlabeled=True)
    report = validate_trusted_candidates(dataset, pool, mining, 'autonomous')
    for candidate, entry in zip(mining.selected, report['entries']):
        if not candidate.is_labeled:
            assert entry['decision'] == 'rejected'
            assert 'unlabeled_requires_pseudo_labeling' in entry['reasons']


def test_duplicate_candidate_rejected_without_discarding_valid_ones(tmp_path):
    from visionforge.workflows.auto_validation import validate_trusted_candidates
    from visionforge.tasks.object_detection.data.fingerprints import annotation_hash
    from visionforge.tasks.object_detection.mining.selector import fingerprint
    dataset, pool, mining, _, _ = fixture(tmp_path)
    # Supply a second candidate with identical image bytes, as if an upstream
    # mining snapshot contained a duplicate. Validation must still keep valid rows.
    first = mining.selected[0]
    original = next(s for s in pool.samples if s.image_id == first.image_id)
    duplicate = original.model_copy(update={'image_id': 'extra-duplicate'})
    pool = pool.model_copy(update={'samples': pool.samples + (duplicate,)})
    extra = first.model_copy(update={'image_id': duplicate.image_id,
                                    'image_sha256': fingerprint(pool.root_dir, duplicate).sha256,
                                    'annotations_sha256': annotation_hash(duplicate)})
    mining = mining.model_copy(update={'selected': mining.selected + (extra,)})
    report = validate_trusted_candidates(dataset, pool, mining, 'hybrid')
    assert report['entries'][0]['decision'] == 'approved'
    assert report['entries'][-1]['decision'] == 'rejected'
    assert 'exact_duplicate' in report['entries'][-1]['reasons']
