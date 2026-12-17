"""Optional semantic backend contract; hypotheses are not verified facts."""

from typing import Protocol

from ..data.schemas import ImageSample
from .schemas import ErrorDiagnosis, SemanticHypothesis


class SemanticBackend(Protocol):
    def analyze(self, sample: ImageSample, diagnoses: tuple[ErrorDiagnosis, ...]) -> tuple[SemanticHypothesis, ...]:
        """Analyze one weak image and return structured, uncertain hypotheses."""
        ...


def analyze_semantics(samples, weak_ids, diagnoses, backend: SemanticBackend):
    hypotheses = []
    for sample in samples:
        if sample.image_id not in weak_ids:
            continue
        relevant = tuple(d for d in diagnoses if d.image_id == sample.image_id)
        for value in backend.analyze(sample, relevant):
            hypothesis = SemanticHypothesis.model_validate(value)
            if hypothesis.image_id != sample.image_id:
                raise ValueError("Semantic backend returned a different image ID")
            if hypothesis.ground_truth_index is not None and not 0 <= hypothesis.ground_truth_index < len(sample.annotations):
                raise ValueError("Semantic backend returned an invalid ground truth index")
            if hypothesis.ground_truth_index is not None and hypothesis.class_id is not None and sample.annotations[hypothesis.ground_truth_index].class_id != hypothesis.class_id:
                raise ValueError("Semantic hypothesis class does not match its ground truth")
            hypotheses.append(hypothesis)
    return tuple(hypotheses)
