from typing import Optional
from .schemas import DiagnosticResult, Recommendation


def recommend(diag: DiagnosticResult, tau: float = 0.10, min_n: int = 50) -> Recommendation:
    if len(diag.modalities) == 0:
        return Recommendation(
            strategy="insufficient_data",
            threshold=tau,
            dispersion=diag.dispersion,
            reason="No modalities are available.",
            confidence="low",
            warnings=["Collect at least one modality before fusion."],
        )

    if len(diag.modalities) == 1:
        return Recommendation(
            strategy="single_modality",
            threshold=tau,
            dispersion=diag.dispersion,
            reason="Only one modality is available; fusion is not applicable.",
            confidence="high",
            warnings=["No missing-modality fusion can be evaluated."],
        )

    if diag.n < min_n:
        return Recommendation(
            strategy="simple_mean",
            threshold=tau,
            dispersion=diag.dispersion,
            reason="Sample size is small; equal weighting is the safer default.",
            confidence="low",
            warnings=["Validate on a larger cohort before using RWAF."],
        )

    if diag.dispersion >= tau:
        return Recommendation(
            strategy="rwaf",
            threshold=tau,
            dispersion=diag.dispersion,
            reason="One modality dominates; reliability-weighted fusion is appropriate.",
            confidence="moderate",
            warnings=["Validate the selected rule on an external cohort."],
        )

    return Recommendation(
        strategy="simple_mean",
        threshold=tau,
        dispersion=diag.dispersion,
        reason="Modalities are balanced/complementary; equal weighting is appropriate.",
        confidence="moderate",
        warnings=["Do not interpret this as evidence that missingness itself is informative."],
    )
