"""Embedding backend contract; implementations load models lazily."""

from abc import ABC, abstractmethod
from PIL import Image


class ImageEmbedder(ABC):
    @property
    @abstractmethod
    def model_id(self) -> str:
        pass

    @abstractmethod
    def embed(self, images: list[Image.Image]) -> list[list[float]]:
        """Embed RGB images in input order; all vectors must share a dimension."""
        pass
