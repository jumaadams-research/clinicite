import math

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from clinicite.evaluation.agreement import (
    agreement_report,
    cohen_kappa,
    gwet_ac1,
    landis_koch,
    pabak,
)


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_kappa_matches_sklearn(weights):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 200)
    b = np.where(rng.random(200) < 0.7, a, rng.integers(0, 3, 200))
    assert math.isclose(cohen_kappa(list(a), list(b), [0, 1, 2], weights),
                        cohen_kappa_score(a, b, labels=[0, 1, 2], weights=weights), abs_tol=1e-10)


def test_kappa_paradox_is_exposed():
    # 95% raw agreement on a rare event, yet kappa is low; AC1 stays high.
    a = [False] * 95 + [True] * 3 + [False] * 2
    b = [False] * 95 + [False] * 3 + [True] * 2
    k = cohen_kappa(a, b, [False, True])
    assert k < 0 and gwet_ac1(a, b, [False, True]) > 0.9
    rep = agreement_report(a, b, labels=[False, True], n_boot=200)
    assert rep["percent_agreement"] == 0.95 and rep["prevalence_index"] > 0.9


def test_ac1_textbook_value():
    # Gwet (2008) 2x2 example: n11=118, n12=5, n21=2, n22=0  → AC1 ≈ 0.94
    a = [1] * 118 + [1] * 5 + [2] * 2
    b = [1] * 118 + [2] * 5 + [1] * 2
    assert math.isclose(gwet_ac1(a, b), 0.9408, abs_tol=1e-3)


def test_degenerate_and_helpers():
    assert math.isnan(cohen_kappa(["x"] * 5, ["x"] * 5))
    assert pabak([1, 1, 0, 0], [1, 1, 0, 1]) == 0.5
    assert landis_koch(0.85) == "almost perfect" and landis_koch(0.5) == "moderate"


def test_cluster_bootstrap_runs():
    a = ["s", "u", "s", "s", "p", "u"] * 10
    b = ["s", "u", "u", "s", "p", "u"] * 10
    rep = agreement_report(a, b, groups=[i // 3 for i in range(60)], n_boot=300)
    lo, hi = rep["kappa_ci95"]
    assert lo <= rep["kappa"] <= hi
