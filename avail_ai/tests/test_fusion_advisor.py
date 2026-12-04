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
