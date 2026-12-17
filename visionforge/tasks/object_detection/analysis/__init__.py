"""Detection gap analysis on saved canonical predictions."""

from .gap_analyzer import GapAnalyzer, analyze_gaps
from .matcher import match_image
from .schemas import BoxGap, ClassMetrics, GapAnalysisConfig, GapReport, ImageMetrics, KPIConfig
from .schemas import DiagnosticConfig, DiagnosticReport, ErrorDiagnosis, SemanticHypothesis
from .diagnostic_report import analyze_diagnostics
from .semantic_analyzer import SemanticBackend

__all__ = ["GapAnalyzer", "analyze_gaps", "match_image", "BoxGap", "ClassMetrics",
           "GapAnalysisConfig", "GapReport", "ImageMetrics", "KPIConfig"]

__all__ += ["DiagnosticConfig", "DiagnosticReport", "ErrorDiagnosis", "SemanticHypothesis",
            "SemanticBackend", "analyze_diagnostics"]
