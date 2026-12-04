from typing import Any, Dict
from ..diagnostics import diagnose, diagnose_from_tables
from ..recommend import recommend


def diagnose_path_tool(base_path: str, labels_path: str, min_n: int = 20) -> Dict[str, Any]:
    return diagnose_from_tables(base_path, labels_path, min_n=min_n).to_dict()


def recommend_tool(diag_dict: Dict[str, Any], tau: float = 0.10) -> Dict[str, Any]:
    from ..schemas import DiagnosticResult, ModalityDiagnostic
    diag = DiagnosticResult(
        n=diag_dict["n"],
        modalities=diag_dict["modalities"],
        per_modality=[ModalityDiagnostic(**x) for x in diag_dict["per_modality"]],
        dispersion=diag_dict["dispersion"],
        complete_cases=diag_dict["complete_cases"],
        missing_fraction=diag_dict["missing_fraction"],
        class_counts=diag_dict.get("class_counts", {}),
    )
    return recommend(diag, tau=tau).to_dict()


def explain_tool(recommendation: Dict[str, Any]) -> str:
    return (
        f"Strategy: {recommendation['strategy']}. "
        f"Dispersion: {recommendation['dispersion']:.3f}. "
        f"Reason: {recommendation['reason']}"
    )


advisor_tools = [diagnose_path_tool, recommend_tool, explain_tool]
