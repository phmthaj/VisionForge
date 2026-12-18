"""Discover installed model and hardware capabilities without training."""
from visionforge.tasks.object_detection.models import ModelRegistry, register_detection_models


def get_system_capabilities():
    registry = ModelRegistry()
    register_detection_models(registry)
    devices, cuda, cuda_version, error = [], False, None, None
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda
        if cuda:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append({'device': f'cuda:{index}', 'name': props.name,
                                'vram_bytes': props.total_memory})
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    return {'cuda_available': cuda, 'cuda_version': cuda_version, 'gpus': devices,
            'hardware_error': error, 'supported_tasks': ['object_detection'],
            'supported_models': [s.model_id for s in registry.list_models()],
            'supported_formats': ['yolo', 'coco', 'voc', 'canonical']}
