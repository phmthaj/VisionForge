import json
import random
from pathlib import Path

import pytest
import yaml
from PIL import Image

from visionforge.tasks.object_detection.data.preparation import prepare_dataset
from visionforge.tasks.object_detection.data.schemas import DetectionDataset


def make_dataset(tmp_path):
    root = tmp_path / 'kitti'
    for split, count in (('train', 5), ('val', 2), ('test', 1)):
        (root / 'images' / split).mkdir(parents=True)
        (root / 'labels' / split).mkdir(parents=True)
        for index in range(count):
            rng = random.Random(f'{split}:{index}')
            image = Image.new('RGB', (32, 32))
            image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(1024)])
            image.save(root / 'images' / split / f'{split}{index}.png')
            (root / 'labels' / split / f'{split}{index}.txt').write_text('0 0.5 0.5 0.4 0.4\n')
    config = {'path': 'kitti', 'train': 'images/train', 'val': 'images/val', 'test': 'images/test', 'names': {0: 'cat'}}
    (root / 'kitti.yaml').write_text(yaml.safe_dump(config))
    return root


def test_split_is_reproducible_and_preserves_validation_and_test(tmp_path):
    root = make_dataset(tmp_path)
    args = {'dataset_path': str(root), 'pool_fraction': .4, 'seed': 42}
    first = prepare_dataset(args, tmp_path / 'artifacts')
    second = prepare_dataset(args, tmp_path / 'artifacts')
    dataset = DetectionDataset.model_validate_json(Path(first.dataset_path).read_text())
    pool = DetectionDataset.model_validate_json(Path(first.pool_path).read_text())
    second_pool = DetectionDataset.model_validate_json(Path(second.pool_path).read_text())
    assert (first.train_count, first.pool_count, first.validation_count, first.test_count) == (3, 2, 2, 1)
    assert {s.image_id for s in pool.samples} == {s.image_id for s in second_pool.samples}
    assert not ({s.image_id for s in pool.samples} & {s.image_id for s in dataset.samples})
    assert all(s.split == 'pool' for s in pool.samples)
    assert Path(dataset.root_dir) == root.resolve()
    assert len(dataset.get_split('val')) == 2 and len(dataset.get_split('test')) == 1
    manifest = json.loads(Path(first.manifest_path).read_text())
    assert manifest['seed'] == 42 and manifest['source_config_sha256']
    assert 'format' not in yaml.safe_load((root / 'kitti.yaml').read_text())


def test_zero_pool_and_missing_labels_fail_closed(tmp_path):
    root = make_dataset(tmp_path)
    result = prepare_dataset({'dataset_path': str(root), 'pool_fraction': 0}, tmp_path / 'out')
    assert result.pool_path is None and result.train_count == 5
    (root / 'labels/train/train0.txt').unlink()
    with pytest.raises(FileNotFoundError):
        prepare_dataset({'dataset_path': str(root)}, tmp_path / 'out')


def test_duplicate_images_stay_in_same_partition(tmp_path):
    root = make_dataset(tmp_path)
    image = root / 'images/train/train0.png'
    (root / 'images/train/train1.png').write_bytes(image.read_bytes())
    result = prepare_dataset({'dataset_path': str(root), 'pool_fraction': .4}, tmp_path / 'out')
    dataset = DetectionDataset.model_validate_json(Path(result.dataset_path).read_text())
    pool = DetectionDataset.model_validate_json(Path(result.pool_path).read_text())
    baseline_paths = {Path(s.file_path).stem for s in dataset.get_split('train')}
    pool_paths = {Path(s.file_path).stem for s in pool.samples}
    assert ({'train0', 'train1'} <= baseline_paths or {'train0', 'train1'} <= pool_paths)


def test_validation_rejects_cross_split_duplicates(tmp_path):
    root = make_dataset(tmp_path)
    (root / 'images/val/val0.png').write_bytes((root / 'images/train/train0.png').read_bytes())
    with pytest.raises(ValueError, match='validation failed'):
        prepare_dataset({'dataset_path': str(root)}, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_partition_preserves_rare_class_in_training(tmp_path):
    root = make_dataset(tmp_path)
    config_path = root / 'kitti.yaml'
    config = yaml.safe_load(config_path.read_text())
    config['names'][1] = 'rare'
    config_path.write_text(yaml.safe_dump(config))
    (root / 'labels/train/train0.txt').write_text('1 0.5 0.5 0.4 0.4\n')
    result = prepare_dataset({'dataset_path': str(root), 'pool_fraction': .8}, tmp_path / 'out')
    dataset = DetectionDataset.model_validate_json(Path(result.dataset_path).read_text())
    assert any(a.class_id == 1 for sample in dataset.get_split('train') for a in sample.annotations)


def test_background_preparation_uses_job_interface(tmp_path):
    import time
    from visionforge.agent.tools import WorkflowTools
    root = make_dataset(tmp_path)
    service = WorkflowTools(tmp_path / 'db.sqlite')
    submitted = service.submit_dataset_preparation({'dataset_path': str(root), 'pool_fraction': .4})
    job_id = submitted['job_id']
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = service.wait_for_job(job_id, 1)
        if status['job']['status'] not in ('queued', 'running', 'cancelling'):
            break
    assert status['job']['status'] == 'completed', service.get_job_logs(job_id)
    result = service.get_job_result(job_id)
    assert result['train_count'] == 3 and result['pool_count'] == 2
    assert Path(result['dataset_path']).exists()


def test_background_inspection_reports_statistics(tmp_path):
    import time
    from visionforge.agent.tools import WorkflowTools
    root = make_dataset(tmp_path)
    service = WorkflowTools(tmp_path / 'db.sqlite')
    job_id = service.submit_dataset_inspection({'dataset_path': str(root)})['job_id']
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = service.wait_for_job(job_id, 1)
        if status['job']['status'] not in ('queued', 'running', 'cancelling'):
            break
    assert status['job']['status'] == 'completed', service.get_job_logs(job_id)
    result = service.get_job_result(job_id)
    assert result['splits']['train'] == 5 and result['validation']['is_valid']
    assert result['classes'][0]['annotations'] == 8


def test_prepare_and_run_job_creates_workflow_without_agent_intervention(tmp_path, monkeypatch):
    from visionforge.core.jobs import JobManager
    from visionforge.core.jobs import worker, planner
    root = make_dataset(tmp_path)
    manager = JobManager(tmp_path / 'db.sqlite')
    monkeypatch.setattr(planner, 'run_with_planner', lambda workflow, wid, _: workflow.get(wid))
    def launch(job):
        with manager.jobs.store.transaction() as db:
            db.execute('INSERT INTO jobs(id,workflow_id,status,payload) VALUES(?,?,?,?)',
                       (job.job_id, job.workflow_id, job.status, job.model_dump_json()))
        worker.run(manager.database_path, job.job_id)
        return manager.jobs.get(job.job_id)
    monkeypatch.setattr(manager, '_launch', launch)
    job = manager.submit_experiment({'dataset_path': str(root), 'pool_fraction': .4}, 'test',
        {'model_name': 'yolo11n', 'max_rounds': 1, 'review_mode': 'autonomous', 'trusted_labeled_pool': True},
        [{'metric': 'map50', 'operator': '>=', 'target': .7}])
    assert job.status == 'completed' and job.workflow_id.startswith('wf_')
    result = manager.get_job_result(job.job_id)
    assert result['state']['workflow_id'] == job.workflow_id and result['preparation']['pool_count'] == 2
    assert manager.jobs.list(job.workflow_id)[0].job_id == job.job_id
