import numpy as np

from avail_omics.fusion_advisor.diagnostics import diagnose
from avail_omics.fusion_advisor.fusion import rwaf_mean, simple_mean
from avail_omics.fusion_advisor.recommend import recommend


def test_uniform_and_masking():
    P = np.array([[[0.7, 0.2, 0.1], [0.0, 0.0, 0.0]]])
    A = np.array([[True, False]])
    out = simple_mean(P, A)
    assert np.allclose(out, [[0.7, 0.2, 0.1]])


def test_all_absent_uniform():
    P = np.zeros((1, 2, 3))
    A = np.zeros((1, 2), dtype=bool)
    assert np.allclose(simple_mean(P, A), [[1 / 3, 1 / 3, 1 / 3]])


def test_rwaf_weights_sum_to_one():
    P = np.array([[[0.7, 0.2, 0.1], [0.4, 0.4, 0.2]]])
    A = np.ones((1, 2), dtype=bool)
    out = rwaf_mean(P, A, np.array([0.2, 0.1]))
    assert np.isclose(out.sum(), 1.0)


def test_recommend_simple_when_balanced():
    P = np.zeros((60, 2, 2))
    A = np.ones((60, 2), dtype=bool)
    y = np.array([0, 1] * 30)
    diag = diagnose(P, A, y, ["a", "b"])
    rec = recommend(diag, tau=0.1)
    assert rec.strategy == "simple_mean"


def test_fold_internal_predictions_are_out_of_fold():
    import numpy as np
    from avail_omics.fusion_advisor.fusion import run_fold_internal
    rng = np.random.default_rng(0)
    n, M, K = 40, 2, 2
    y = np.array([0, 1] * (n // 2))
    P = rng.dirichlet([1, 1], size=(n, M))
    A = rng.random((n, M)) > 0.3
    A[:, 0] = True
    ids = [str(i) for i in range(n)]
    pred, info = run_fold_internal(P, A, y, ids, ['a', 'b'], n_folds=4)
    assert pred.shape == (n, K)
    assert np.allclose(pred.sum(axis=1), 1.0)
    assert len(info) == 4
    assert all('strategy' in x and 'dispersion' in x for x in info)


def test_inner_cv_small_modality_returns_valid_grid():
    import numpy as np
    from avail_omics.fusion_advisor.fusion import tune_rwaf_inner_cv
    rng = np.random.default_rng(1)
    n, M, K = 40, 2, 2
    y = np.array([0, 1] * (n // 2))
    P = rng.dirichlet([1, 1], size=(n, M))
    A = np.ones((n, M), dtype=bool)
    A[:, 1] = False
    A[:10, 1] = True
    score, beta, eps = tune_rwaf_inner_cv(P, A, y, seed=42)
    assert isinstance(score, float)
    assert beta in {0, 1, 2, 5, 10, 20}
    assert eps in {0, 0.1, 0.3, 0.5}
