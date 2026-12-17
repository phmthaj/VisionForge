"""Configuration and serializable results for detection gap analysis."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..data.schemas import BoundingBox


class AnalysisModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class KPIConfig(AnalysisModel):
    default_ap50: float = Field(default=0.70, ge=0, le=1)
    per_class_ap50: dict[int, float] = Field(default_factory=dict)
    default_precision: float | None = Field(default=None, ge=0, le=1)
    default_recall: float | None = Field(default=None, ge=0, le=1)
    per_class_precision: dict[int, float] = Field(default_factory=dict)
    per_class_recall: dict[int, float] = Field(default_factory=dict)

    @field_validator("per_class_ap50", "per_class_precision", "per_class_recall")
    @classmethod
    def valid_class_kpis(cls, values):
        if any(class_id < 0 or not 0 <= value <= 1 for class_id, value in values.items()):
            raise ValueError("Class IDs must be nonnegative and KPI values within [0, 1]")
        return values


class GapAnalysisConfig(AnalysisModel):
    split: Literal["train", "val", "test"] = "val"
    confidence_threshold: float = Field(default=0.25, ge=0, le=1)
    match_iou_threshold: float = Field(default=0.5, gt=0, le=1)
    max_ap_confidence_floor: float = Field(default=0.001, ge=0, le=0.01)
    kpi: KPIConfig = Field(default_factory=KPIConfig)


class BoxGap(AnalysisModel):
    image_id: str
    class_id: int
    class_name: str
    outcome: Literal["tp", "fp", "fn"]
    prediction_index: int | None = None
    ground_truth_index: int | None = None
    prediction_bbox: BoundingBox | None = None
    ground_truth_bbox: BoundingBox | None = None
    confidence: float | None = None
    iou: float | None = None


class ClassMetrics(AnalysisModel):
    class_id: int
    class_name: str
    ground_truth_count: int
    prediction_count: int
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    ap50: float | None
    kpi_ap50: float
    meets_kpi: bool | None
    kpi_precision: float | None = None
    kpi_recall: float | None = None
    meets_precision_kpi: bool | None = None
    meets_recall_kpi: bool | None = None


class ImageMetrics(AnalysisModel):
    image_id: str
    file_path: str
    ap50: float | None
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    classes: tuple[ClassMetrics, ...]
    weak: bool
    weak_reasons: tuple[str, ...]
    weak_score: float = Field(default=0, ge=0, le=1)


class GapReport(AnalysisModel):
    dataset_id: str
    model_artifact_id: str
    config: GapAnalysisConfig
    prediction_confidence_floor: float
    ap_protocol: str
    weak_score_protocol: str = ("Maximum absolute deficit across defined per-class AP50, precision and recall KPIs; "
                                "an operating false positive for a class absent from the image scores 1.0. "
                                "Undefined metrics do not contribute. Ties sort by image ID.")
    num_images: int
    num_weak_images: int
    tp: int
    fp: int
    fn: int
    classes: tuple[ClassMetrics, ...]
    box_gaps: tuple[BoxGap, ...]
    image_metrics: tuple[ImageMetrics, ...]


class DiagnosticConfig(AnalysisModel):
    """Additional diagnostic settings; these do not change V1 matching."""

    min_diagnostic_iou: float = Field(default=0.1, gt=0, lt=1)
    analyze_image_quality: bool = True
    brightness_threshold: float = Field(default=85.0, ge=0, le=255)
    contrast_threshold: float = Field(default=30.0, ge=0, le=255)
    sharpness_threshold: float = Field(default=100.0, ge=0)
    object_density_threshold: float = Field(default=5.0, ge=0)
    gt_overlap_threshold: float = Field(default=0.1, ge=0, le=1)
    image_aspect_ratio_threshold: float = Field(default=1.0, gt=0)
    box_aspect_ratio_threshold: float = Field(default=1.0, gt=0)
    relative_box_area_threshold: float = Field(default=0.01, ge=0, le=1)


class ErrorDiagnosis(AnalysisModel):
    image_id: str
    error_type: Literal["localization", "classification", "duplicate", "background",
                        "missed_detection", "low_confidence", "combined"]
    prediction_index: int | None = None
    ground_truth_index: int | None = None
    predicted_class_id: int | None = None
    ground_truth_class_id: int | None = None
    confidence: float | None = None
    iou: float | None = None
    overlapping_diagnosis: bool = False
    explanation: str | None = None


class SemanticHypothesis(AnalysisModel):
    image_id: str
    ground_truth_index: int | None = None
    class_id: int | None = None
    error_type: Literal["localization", "classification", "duplicate", "background",
                        "missed_detection", "low_confidence", "combined"] | None = None
    semantic_tags: tuple[str, ...] = ()
    description: str


class DiagnosticReport(AnalysisModel):
    dataset_id: str
    model_artifact_id: str
    config: DiagnosticConfig
    operating_confidence: float
    operating_iou: float
    prediction_confidence_floor: float
    error_counts: dict[str, int]
    diagnostics: tuple[ErrorDiagnosis, ...]
    size_analysis: dict
    confusion_matrix: dict
    image_quality: dict | None
    semantic_status: Literal["not_configured", "completed"]
    semantic_hypotheses: tuple[SemanticHypothesis, ...] = ()
    candidate_actions: tuple[dict[str, str], ...] = ()
    interpretation: tuple[str, ...]
