import math

import pytest

from dgqe.evaluation.metrics import query_metric
from dgqe.evaluation.robustness import robustness_index, win_tie_loss
from dgqe.evaluation.significance import holm_correction, paired_randomization_test

RANK = {"a": 5.0, "b": 4.0, "c": 3.0, "d": 2.0}
RELS = {"b": 1, "d": 1, "z": 1}


def test_metrics_known_values():
    assert query_metric("mrr@10", RANK, RELS) == pytest.approx(0.5)
    assert query_metric("recall@2", RANK, RELS) == pytest.approx(1 / 3)
    assert query_metric("p@4", RANK, RELS) == pytest.approx(0.5)
    assert query_metric("map", RANK, RELS) == pytest.approx((1 / 2 + 2 / 4) / 3)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert query_metric("ndcg@10", RANK, RELS) == pytest.approx(dcg / idcg)


def test_robustness():
    sys, base = {"1": 0.5, "2": 0.2, "3": 0.3}, {"1": 0.4, "2": 0.3, "3": 0.3}
    assert win_tie_loss(sys, base) == (1, 1, 1)
    assert robustness_index(sys, base) == 0.0


def test_randomization_test():
    a = {str(i): 0.5 for i in range(30)}
    assert paired_randomization_test(a, a) == 1.0
    b = {str(i): 0.3 for i in range(30)}
    assert paired_randomization_test(a, b, n_resamples=2000) < 0.01


def test_holm():
    adj = holm_correction({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj == {"x": pytest.approx(0.03), "z": pytest.approx(0.06), "y": pytest.approx(0.06)}
