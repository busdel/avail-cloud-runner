from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import numpy as np


@dataclass
class ModalityDiagnostic:
    modality: str
    n_available: int
    auc: float
    reliability: float


@dataclass
class DiagnosticResult:
    n: int
    modalities: List[str]
    per_modality: List[ModalityDiagnostic]
    dispersion: float
    complete_cases: int
    missing_fraction: Dict[str, float]
    class_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d["per_modality"] = [asdict(x) for x in self.per_modality]
        return d


@dataclass
class Recommendation:
    strategy: str
    threshold: float
    dispersion: float
    reason: str
    confidence: str
    warnings: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)
