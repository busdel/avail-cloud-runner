from pathlib import Path
from typing import Iterable, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .schemas import DiagnosticResult, ModalityDiagnostic


def _macro_auc(y: np.ndarray, P: np.ndarray) -> float:
    P = np.nan_to_num(np.asarray(P, dtype=float))
    aucs = []
    for c in range(P.shape[1]):
        yc = (y == c).astype(int)
        if len(np.unique(yc)) == 2:
            aucs.append(roc_auc_score(yc, P[:, c]))
    return float(np.mean(aucs)) if aucs else 0.5


def _load_base(base_path: Path):
    df = pd.read_csv(base_path, sep="\t")
    required = {"patient", "modality"}
    if not required.issubset(df.columns):
        raise ValueError(f"base table must contain columns {required}")
    pcols = sorted([c for c in df.columns if c.startswith("p_")], key=lambda x: int(x.split("_")[1]))
    if not pcols:
        raise ValueError("base table must contain p_0, p_1, ... columns")
    ids = sorted(df["patient"].astype(str).unique())
    mods = sorted(df["modality"].astype(str).unique())
    K = len(pcols)
    P = np.zeros((len(ids), len(mods), K), dtype=float)
    A = np.zeros((len(ids), len(mods)), dtype=bool)
    id_index = {x: i for i, x in enumerate(ids)}
    mod_index = {x: i for i, x in enumerate(mods)}
    for _, row in df.iterrows():
        i = id_index[str(row["patient"])]
        m = mod_index[str(row["modality"])]
        P[i, m] = [float(row[c]) for c in pcols]
        A[i, m] = True
    return ids, mods, P, A


def _load_labels(labels_path: Path):
    df = pd.read_csv(labels_path, sep="\t")
    if "patient" not in df.columns or "y" not in df.columns:
        raise ValueError("labels table must contain patient and y columns")
    return {str(r.patient): int(r.y) for _, r in df.iterrows()}


def load_base_tables(base_path: str, labels_path: str):
    ids, mods, P, A = _load_base(Path(base_path))
    labels = _load_labels(Path(labels_path))
    missing = [i for i in ids if i not in labels]
    if missing:
        raise ValueError(f"missing labels for {len(missing)} patients")
    y = np.array([labels[i] for i in ids])
    return ids, mods, P, A, y


def diagnose_from_tables(base_path: str, labels_path: str, min_n: int = 20) -> DiagnosticResult:
    ids, mods, P, A = _load_base(Path(base_path))
    labels = _load_labels(Path(labels_path))
    missing = [i for i in ids if i not in labels]
    if missing:
        raise ValueError(f"missing labels for {len(missing)} patients")
    extra = [i for i in labels if i not in ids]
    if extra:
        all_ids = sorted(set(ids) | set(extra))
        P2 = np.zeros((len(all_ids), P.shape[1], P.shape[2]), dtype=float)
        A2 = np.zeros((len(all_ids), A.shape[1]), dtype=bool)
        old_index = {pid: i for i, pid in enumerate(ids)}
        for new_i, pid in enumerate(all_ids):
            if pid in old_index:
                P2[new_i] = P[old_index[pid]]
                A2[new_i] = A[old_index[pid]]
        ids, P, A = all_ids, P2, A2
    y = np.array([labels[i] for i in ids])
    return diagnose(P, A, y, mods, min_n=min_n)


def diagnose(P: np.ndarray, A: np.ndarray, y: np.ndarray, modalities: Iterable[str], min_n: int = 20) -> DiagnosticResult:
    P = np.asarray(P, dtype=float)
    A = np.asarray(A, dtype=bool)
    y = np.asarray(y)
    if P.ndim != 3 or A.ndim != 2:
        raise ValueError("P must be [n, M, K] and A must be [n, M]")
    if P.shape[0] != A.shape[0] or len(y) != A.shape[0]:
        raise ValueError("P, A and y must have the same number of participants")
    modalities = list(modalities)
    if len(modalities) != A.shape[1]:
        raise ValueError("modalities length must match A.shape[1]")

    per = []
    for m, name in enumerate(modalities):
        idx = np.where(A[:, m])[0]
        if len(idx) < min_n or len(np.unique(y[idx])) < 2:
            auc = 0.5
        else:
            auc = _macro_auc(y[idx], P[idx, m])
        per.append(ModalityDiagnostic(
            modality=name,
            n_available=int(len(idx)),
            auc=float(auc),
            reliability=float(max(auc - 0.5, 0.0)),
        ))

    reliabilities = np.array([x.reliability for x in per], dtype=float)
    dispersion = float(np.max(reliabilities) - np.median(reliabilities)) if len(reliabilities) else 0.0
    complete_cases = int(np.all(A, axis=1).sum())
    missing_fraction = {name: float(1.0 - A[:, m].mean()) for m, name in enumerate(modalities)}
    class_counts = {str(int(c)): int((y == c).sum()) for c in sorted(np.unique(y))}
    return DiagnosticResult(
        n=int(len(y)),
        modalities=modalities,
        per_modality=per,
        dispersion=dispersion,
        complete_cases=complete_cases,
        missing_fraction=missing_fraction,
        class_counts=class_counts,
    )
