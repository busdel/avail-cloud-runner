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

def tune_rwaf_inner_cv(P, A, y, seed=42):
    """Tune beta and epsilon by stratified 5-fold CV with fold-internal reliability."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    from .diagnostics import _macro_auc

    def reliability_train(tr):
        rel = []
        for m in range(P.shape[1]):
            idx = tr[A[tr, m]]
            if len(idx) < 20 or len(np.unique(y[idx])) < 2:
                # A modality with insufficient labelled observations has no
                # estimable reliability; assign the minimum, not the maximum.
                rel.append(0.0)
            else:
                rel.append(max(_macro_auc(y[idx], P[idx, m]) - 0.5, 0.0))
        return np.asarray(rel, dtype=float)

    best = (-1.0, 2.0, 0.3)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for beta in [0, 1, 2, 5, 10, 20]:
        for eps in [0, 0.1, 0.3, 0.5]:
            aucs = []
            for tr, va in skf.split(np.zeros(len(y)), y):
                rel = reliability_train(tr)
                pred = rwaf_mean(P[va], A[va], rel, beta=beta, epsilon=eps)
                aucs.append(_macro_auc(y[va], pred))
            score = float(np.mean(aucs))
            if score > best[0]:
                best = (score, float(beta), float(eps))
    return best


def run_fold_internal(P, A, y, ids, modalities, strategy="auto", tau=0.10,
                      beta=2.0, epsilon=0.3, inner_cv=False, n_folds=5,
                      seed=42):
    """Out-of-fold fusion with reliability and rule selection learned on each training fold.

    Returns (predictions, fold_info). Each fold computes modality reliabilities
    and, when strategy='auto', the rule selection from the training fold only.
    The held-out fold never contributes to reliability or threshold decisions.
    """
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    from .diagnostics import diagnose
    from .recommend import recommend

    P = np.asarray(P, dtype=float)
    A = np.asarray(A, dtype=bool)
    y = np.asarray(y)
    if P.ndim != 3 or A.ndim != 2:
        raise ValueError("P must be [n, M, K] and A must be [n, M]")
    if P.shape[0] != A.shape[0] or len(y) != A.shape[0]:
        raise ValueError("P, A and y must have the same number of participants")
    if n_folds < 2 or n_folds > len(y):
        raise ValueError("n_folds must be between 2 and the number of participants")

    pred = np.zeros((len(y), P.shape[2]), dtype=float)
    fold_info = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
        diag = diagnose(P[tr], A[tr], y[tr], modalities)
        rec = recommend(diag, tau=tau)
        chosen = rec.strategy if strategy == "auto" else strategy
        if chosen not in {"simple_mean", "rwaf"}:
            chosen = "simple_mean"
        rel = np.asarray([x.reliability for x in diag.per_modality], dtype=float)
        b, e = float(beta), float(epsilon)
        if inner_cv:
            _, b, e = tune_rwaf_inner_cv(P[tr], A[tr], y[tr], seed=seed)
        pred[te] = run_fusion(P[te], A[te], rel, chosen, beta=b, epsilon=e)
        fold_info.append({
            "fold": fold,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "strategy": chosen,
            "dispersion": float(diag.dispersion),
            "beta": float(b),
            "epsilon": float(e),
        })
    return pred, fold_info

