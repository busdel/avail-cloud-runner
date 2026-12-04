import numpy as np


def _uniform(K: int) -> np.ndarray:
    return np.full(K, 1.0 / K, dtype=float)


def simple_mean(P: np.ndarray, A: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    A = np.asarray(A, dtype=bool)
    n, M, K = P.shape
    out = np.zeros((n, K), dtype=float)
    for i in range(n):
        av = np.where(A[i])[0]
        out[i] = P[i, av].mean(axis=0) if len(av) else _uniform(K)
    return out


def rwaf_mean(P: np.ndarray, A: np.ndarray, reliability: np.ndarray, beta: float = 2.0, epsilon: float = 0.3) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    A = np.asarray(A, dtype=bool)
    r = np.asarray(reliability, dtype=float)
    M = P.shape[1]
    if np.all(r <= 0):
        u = np.ones(M, dtype=float)
    else:
        u = np.exp(beta * r)
    w = (1.0 - epsilon) * u / u.sum() + epsilon / M
    w = w / w.sum()
    n, _, K = P.shape
    out = np.zeros((n, K), dtype=float)
    for i in range(n):
        av = np.where(A[i])[0]
        if len(av) == 0:
            out[i] = _uniform(K)
        else:
            ww = w[av] / w[av].sum()
            out[i] = np.sum(P[i, av] * ww[:, None], axis=0)
    return out


def run_fusion(P: np.ndarray, A: np.ndarray, reliability: np.ndarray, strategy: str, beta: float = 2.0, epsilon: float = 0.3) -> np.ndarray:
    if strategy == "simple_mean":
        return simple_mean(P, A)
    if strategy == "rwaf":
        return rwaf_mean(P, A, reliability, beta=beta, epsilon=epsilon)
    raise ValueError(f"Unknown strategy: {strategy}")
