
"""
VisionForge - Bounding Box Coordinate Converter
================================================

Purpose
-------
Convert bounding boxes between external annotation formats
and VisionForge's canonical bounding box representation.

Canonical format
----------------
Absolute XYXY coordinates in pixels:

    (xmin, ymin, xmax, ymax)

Coordinates use zero-based continuous image boundaries.

Supported formats
-----------------
- YOLO: normalized center-based CXCYWH.
- COCO: absolute top-left-based XYWH.
- Pascal VOC: traditionally 1-based inclusive XYXY.
- VisionForge: absolute continuous XYXY.

Design principles
-----------------
- Keep coordinate conversion independent of dataset loading.
- Reject invalid coordinates instead of silently fixing them.
- Allow only negligible floating-point boundary errors.
- Never modify the original annotation.
- Use the canonical BoundingBox schema for validation.

This module does not read files, load images, train models,
or perform data augmentation.
"""

import math

from .schemas import BoundingBox


# Numerical tolerance for normalized coordinates.
# Numerical tolerance for floating-point operations.
EPSILON = 1e-9

# Boundary tolerance for rounded YOLO annotations.
YOLO_BOUNDARY_TOLERANCE = 1e-6

# ==========================================================
# 1. Shared Validation Utilities
# ==========================================================

def _validate_image_dimensions(
    image_width: int,
    image_height: int,
) -> None:
    """
    Ensure that image dimensions are positive integers.
    """

    if (
        type(image_width) is not int
        or type(image_height) is not int
    ):
        raise ValueError(
            "Image dimensions must be integers"
        )

    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            "Image dimensions must be positive"
        )


def _validate_finite_coordinates(
    coordinates: tuple[float, ...],
) -> None:
    """
    Reject NaN, infinity, and non-numeric coordinates.

    Invalid numerical values may otherwise propagate
    through geometry calculations and model training.
    """

    for value in coordinates:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                "Bounding box coordinates must be "
                "finite numbers"
            )


def _validate_box_bounds(
    bbox: BoundingBox,
    image_width: int,
    image_height: int,
) -> None:
    """
    Ensure that a canonical box lies inside the image.
    """

    _validate_image_dimensions(
        image_width,
        image_height,
    )

    _validate_finite_coordinates(
        (
            bbox.xmin,
            bbox.ymin,
            bbox.xmax,
            bbox.ymax,
        )
    )

    if (
        bbox.xmin < 0
        or bbox.ymin < 0
        or bbox.xmax > image_width
        or bbox.ymax > image_height
    ):
        raise ValueError(
            "Bounding box exceeds image boundaries"
        )

    if (
        bbox.xmax <= bbox.xmin
        or bbox.ymax <= bbox.ymin
    ):
        raise ValueError(
            "Bounding box must have positive area"
        )


# ==========================================================
# 2. YOLO -> Canonical
# ==========================================================

def yolo_to_xyxy(
    cx: float,
    cy: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> BoundingBox:
    """
    Convert normalized YOLO coordinates into absolute
    XYXY pixel coordinates.

    Small boundary deviations caused by rounded source
    annotations are accepted and clipped.

    Invalid coordinates, non-positive dimensions,
    significant boundary violations, and degenerate
    bounding boxes are rejected.
    """

    # Validate image dimensions.
    _validate_image_dimensions(
        image_width,
        image_height,
    )

    # Reject NaN, infinity and invalid numeric types.
    _validate_finite_coordinates(
        (cx, cy, width, height)
    )

    # Validate normalized center coordinates.
    if not 0.0 <= cx <= 1.0:
        raise ValueError(
            "YOLO center_x must be within [0, 1]"
        )

    if not 0.0 <= cy <= 1.0:
        raise ValueError(
            "YOLO center_y must be within [0, 1]"
        )

    # Validate normalized box dimensions.
    if not 0.0 < width <= 1.0:
        raise ValueError(
            "YOLO width must be within (0, 1]"
        )

    if not 0.0 < height <= 1.0:
        raise ValueError(
            "YOLO height must be within (0, 1]"
        )

    # Convert center-based coordinates into
    # normalized corner coordinates.
    xmin = cx - width / 2.0
    ymin = cy - height / 2.0
    xmax = cx + width / 2.0
    ymax = cy + height / 2.0

    # Measure the largest boundary violation.
    overflow = max(
        0.0,
        -xmin,
        -ymin,
        xmax - 1.0,
        ymax - 1.0,
    )

    # Reject significant boundary violations.
    if overflow > YOLO_BOUNDARY_TOLERANCE + EPSILON:
        raise ValueError(
            "YOLO bounding box exceeds image boundaries: "
            f"overflow={overflow:.10g}, "
            f"tolerance={YOLO_BOUNDARY_TOLERANCE}"
        )

    # Clip minor boundary deviations.
    xmin = max(0.0, min(1.0, xmin))
    ymin = max(0.0, min(1.0, ymin))
    xmax = max(0.0, min(1.0, xmax))
    ymax = max(0.0, min(1.0, ymax))

    # Reject degenerate boxes after clipping.
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(
            "YOLO bounding box has no valid area "
            "after boundary clipping"
        )

    # Convert normalized coordinates to absolute pixels.
    return BoundingBox(
        xmin=xmin * image_width,
        ymin=ymin * image_height,
        xmax=xmax * image_width,
        ymax=ymax * image_height,
    )


# ==========================================================
# 3. Canonical -> YOLO
# ==========================================================

def xyxy_to_yolo(
    bbox: BoundingBox,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """
    Convert canonical XYXY into normalized YOLO CXCYWH.

    This function is used when exporting canonical
    annotations for a YOLO training backend.

    Returns
    -------
    tuple
        (center_x, center_y, width, height)
        normalized to the interval [0, 1].
    """

    # Validate the canonical box before conversion.
    _validate_box_bounds(
        bbox,
        image_width,
        image_height,
    )

    # Calculate box dimensions in pixels.
    width = bbox.xmax - bbox.xmin
    height = bbox.ymax - bbox.ymin

    # Calculate the box center in pixels.
    cx = (bbox.xmin + bbox.xmax) / 2
    cy = (bbox.ymin + bbox.ymax) / 2

    # Normalize coordinates using image dimensions.
    return (
        cx / image_width,
        cy / image_height,
        width / image_width,
        height / image_height,
    )


# ==========================================================
# 4. COCO -> Canonical
# ==========================================================

def coco_to_xyxy(
    x: float,
    y: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> BoundingBox:
    """
    Convert absolute COCO XYWH into canonical XYXY.

    COCO uses the top-left corner of the bounding box
    followed by its width and height.

    Example
    -------
    COCO:
        (192, 96, 256, 288)

    Canonical:
        (192, 96, 448, 384)
    """

    # Step 1: Validate input values.
    _validate_image_dimensions(
        image_width,
        image_height,
    )

    _validate_finite_coordinates(
        (x, y, width, height)
    )

    if x < 0 or y < 0:
        raise ValueError(
            "COCO coordinates must be non-negative"
        )

    if width <= 0 or height <= 0:
        raise ValueError(
            "Bounding box dimensions must be positive"
        )

    # Step 2: Calculate the bottom-right corner.
    bbox = BoundingBox(
        xmin=x,
        ymin=y,
        xmax=x + width,
        ymax=y + height,
    )

    # Step 3: Validate image boundaries.
    _validate_box_bounds(
        bbox,
        image_width,
        image_height,
    )

    return bbox


# ==========================================================
# 5. Canonical -> COCO
# ==========================================================

def xyxy_to_coco(
    bbox: BoundingBox,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """
    Convert canonical XYXY into absolute COCO XYWH.

    Returns
    -------
    tuple
        (xmin, ymin, width, height)
    """

    _validate_box_bounds(
        bbox,
        image_width,
        image_height,
    )

    return (
        bbox.xmin,
        bbox.ymin,
        bbox.xmax - bbox.xmin,
        bbox.ymax - bbox.ymin,
    )


# ==========================================================
# 6. Pascal VOC -> Canonical
# ==========================================================

def voc_to_xyxy(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    image_width: int,
    image_height: int,
    one_based: bool = True,
) -> BoundingBox:
    """
    Convert Pascal VOC coordinates into canonical XYXY.

    Traditional VOC annotations use 1-based inclusive
    pixel coordinates.

    VisionForge uses zero-based continuous boundaries.

    Example
    -------
    Traditional VOC:
        (1, 1, 640, 480)

    Canonical:
        (0, 0, 640, 480)

    Set one_based=False only when the source dataset
    already uses zero-based continuous XYXY coordinates.
    """

    # Step 1: Validate input values.
    _validate_image_dimensions(
        image_width,
        image_height,
    )

    _validate_finite_coordinates(
        (xmin, ymin, xmax, ymax)
    )

    if type(one_based) is not bool:
        raise ValueError(
            "one_based must be a boolean"
        )

    # Step 2: Convert traditional VOC coordinates.
    if one_based:

        # Traditional VOC coordinates represent integer
        # pixel indices rather than fractional boundaries.
        if not all(
            float(value).is_integer()
            for value in (xmin, ymin, xmax, ymax)
        ):
            raise ValueError(
                "Traditional VOC coordinates must "
                "be integer-valued"
            )

        if xmin < 1 or ymin < 1:
            raise ValueError(
                "Traditional VOC coordinates start at 1"
            )

        if xmax < xmin or ymax < ymin:
            raise ValueError(
                "Invalid VOC bounding box geometry"
            )

        # Shift only the minimum coordinates.
        # The inclusive maximum pixel becomes the
        # exclusive right or bottom image boundary.
        xmin -= 1
        ymin -= 1

    # Step 3: Construct the canonical bounding box.
    bbox = BoundingBox(
        xmin=xmin,
        ymin=ymin,
        xmax=xmax,
        ymax=ymax,
    )

    _validate_box_bounds(
        bbox,
        image_width,
        image_height,
    )

    return bbox


# ==========================================================
# 7. Canonical -> Pascal VOC
# ==========================================================

def xyxy_to_voc(
    bbox: BoundingBox,
    image_width: int,
    image_height: int,
    one_based: bool = True,
) -> tuple[float, float, float, float]:
    """
    Convert canonical XYXY into Pascal VOC coordinates.

    Traditional VOC requires integer pixel indices.

    Fractional canonical boundaries are rounded outward
    to preserve the spatial coverage of the original box.

    This conversion may therefore be lossy.
    """

    _validate_box_bounds(
        bbox,
        image_width,
        image_height,
    )

    if type(one_based) is not bool:
        raise ValueError(
            "one_based must be a boolean"
        )

    # For zero-based continuous VOC-style datasets,
    # no coordinate conversion is necessary.
    if not one_based:
        return (
            bbox.xmin,
            bbox.ymin,
            bbox.xmax,
            bbox.ymax,
        )

    # Round outward to cover every intersected pixel.
    return (
        math.floor(bbox.xmin) + 1,
        math.floor(bbox.ymin) + 1,
        math.ceil(bbox.xmax),
        math.ceil(bbox.ymax),
    )
