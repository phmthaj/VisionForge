"""Deterministic image transformations with explicit box geometry."""

from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from ..data.schemas import Annotation, BoundingBox


def augment(image, annotations, operation, config):
    if operation == "brightness":
        return ImageEnhance.Brightness(image).enhance(config.brightness_factor), annotations
    if operation == "contrast":
        return ImageEnhance.Contrast(image).enhance(config.contrast_factor), annotations
    if operation == "gamma":
        table = [round(255 * (i / 255) ** config.gamma) for i in range(256)]
        return image.convert("RGB").point(table * 3), annotations
    if operation == "gaussian_blur":
        return image.filter(ImageFilter.GaussianBlur(config.blur_radius)), annotations
    if operation == "horizontal_flip":
        width = image.width
        flipped = tuple(Annotation(class_id=a.class_id, iscrowd=a.iscrowd, ignore=a.ignore,
                                   bbox=BoundingBox(xmin=width - a.bbox.xmax, ymin=a.bbox.ymin,
                                                    xmax=width - a.bbox.xmin, ymax=a.bbox.ymax))
                        for a in annotations)
        return ImageOps.mirror(image), flipped
    if operation == "scale_down":
        new_width = max(1, round(image.width * config.scale_factor))
        new_height = max(1, round(image.height * config.scale_factor))
        left, top = (image.width - new_width) // 2, (image.height - new_height) // 2
        scaled_image = Image.new("RGB", image.size, (114, 114, 114))
        scaled_image.paste(image.convert("RGB").resize((new_width, new_height), Image.Resampling.LANCZOS), (left, top))
        sx, sy = new_width / image.width, new_height / image.height
        scaled = tuple(Annotation(class_id=a.class_id, iscrowd=a.iscrowd, ignore=a.ignore,
                                  bbox=BoundingBox(xmin=a.bbox.xmin * sx + left, ymin=a.bbox.ymin * sy + top,
                                                   xmax=a.bbox.xmax * sx + left, ymax=a.bbox.ymax * sy + top))
                       for a in annotations)
        return scaled_image, scaled
    raise ValueError(f"Unsupported augmentation: {operation}")
