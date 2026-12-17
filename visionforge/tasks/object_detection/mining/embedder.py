"""Lazy Hugging Face CLIP adapter and crop extraction."""

import math
from pathlib import Path

from PIL import Image
from .base import ImageEmbedder


def load_image(root_dir, sample, bbox=None):
    path = Path(sample.file_path).expanduser()
    path = (path if path.is_absolute() else Path(root_dir) / path).resolve()
    with Image.open(path) as source:
        if source.size != (sample.width, sample.height):
            raise ValueError(f"Image dimensions do not match dataset: {sample.image_id}")
        image = source.convert("RGB")
    if bbox is not None:
        if bbox.xmax > sample.width or bbox.ymax > sample.height:
            raise ValueError(f"Query crop exceeds image bounds: {sample.image_id}")
        image = image.crop((math.floor(bbox.xmin), math.floor(bbox.ymin),
                            math.ceil(bbox.xmax), math.ceil(bbox.ymax)))
    return image


class CLIPImageEmbedder(ImageEmbedder):
    def __init__(self, model_id="openai/clip-vit-base-patch32", device="auto", batch_size=8):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._model_id, self.device, self.batch_size = model_id, device, batch_size
        self._model = self._processor = self._torch = None

    @property
    def model_id(self):
        return self._model_id

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, CLIPModel
        except ImportError as exc:
            raise RuntimeError("CLIP backend requires: pip install 'visionforge[mining]'") from exc
        device = ("cuda:0" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        processor = AutoProcessor.from_pretrained(self.model_id)
        model = CLIPModel.from_pretrained(self.model_id).to(device).eval()
        self._torch, self._processor, self._model, self.device = torch, processor, model, device

    def embed(self, images):
        if not images:
            return []
        self._load()
        result = []
        with self._torch.inference_mode():
            for offset in range(0, len(images), self.batch_size):
                inputs = self._processor(images=images[offset:offset + self.batch_size], return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                features = self._model.get_image_features(**inputs)
                if not self._torch.is_tensor(features):
                    features = features.pooler_output
                result.extend(features.float().cpu().tolist())
        return result
