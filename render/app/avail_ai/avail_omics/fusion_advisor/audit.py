import numpy as np


def zero_fill_warning(P: np.ndarray, A: np.ndarray) -> bool:
    P = np.asarray(P, dtype=float)
    A = np.asarray(A, dtype=bool)
    return bool(np.any((~A) & (np.abs(P).sum(axis=2) == 0)))


def all_absent_count(A: np.ndarray) -> int:
    A = np.asarray(A, dtype=bool)
    return int((~A.any(axis=1)).sum())


def denominator_warning(strategy: str) -> str:
    if strategy in {"simple_mean", "rwaf"}:
        return "Weights are normalized over available modalities; zero-filled vectors are not counted."
    return "Check the fusion denominator before interpreting results."
