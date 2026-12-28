"""Tests for statistical inference, ranking metrics, bootstrap CIs, Sobol sensitivity, and benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from thymora.calibration import run_benchmark_suite
from thymora.statistics import (
    average_precision_score,
    benjamini_hochberg,
    beta_binomial_expansion_pvalue,
    bootstrap_ci,
    differential_clonal_abundance,
    fisher_exact_two_sided,
    ndcg_at_k,
    roc_auc_score,
    roc_curve_points,
    sobol_and_morris_sensitivity,
    spearman_correlation,
    brier_score,
)
from thymora.types import TCRRecord


def test_fisher_exact_and_benjamini_hochberg() -> None:
    # Symmetric balanced table yields p = 1.0
    assert fisher_exact_two_sided(5, 5, 5, 5) == pytest.approx(1.0, abs=1e-6)
    # Strongly enriched table yields tiny p-value
    assert fisher_exact_two_sided(10, 0, 0, 10) < 1e-4

    raw = [0.001, 0.01, 0.02, 0.50, 0.80]
    qs = benjamini_hochberg(raw)
    assert all(0.0 <= q <= 1.0 for q in qs)
    assert all(q >= p - 1e-12 for q, p in zip(qs, raw))
    assert qs == sorted(qs)


def test_beta_binomial_and_differential_expansion(
    sample_repertoires: tuple[list[TCRRecord], list[TCRRecord]]
) -> None:
    p_same = beta_binomial_expansion_pvalue(20, 1000, 21, 1000)
    p_exp = beta_binomial_expansion_pvalue(5, 1000, 90, 1000)
    assert p_same > 0.5
    assert p_exp < 1e-4

    pre, post = sample_repertoires
    diff = differential_clonal_abundance(pre, post, fdr_alpha=0.05, min_log2_fc=1.0)
    assert len(diff) >= len(pre)
    assert any(d.expanded for d in diff)


def test_ranking_and_calibration_metrics() -> None:
    yt = np.array([0, 0, 1, 1])
    ys = np.array([0.1, 0.3, 0.7, 0.9])
    assert roc_auc_score(yt, ys) == pytest.approx(1.0)
    assert roc_auc_score(yt, -ys) == pytest.approx(0.0)
    assert average_precision_score(yt, ys) == pytest.approx(1.0)
    fpr, tpr = roc_curve_points(yt, ys, n_points=10)
    assert fpr.shape == (10,) and tpr.shape == (10,)

    rel = np.array([3.0, 2.0, 1.0, 0.0])
    assert ndcg_at_k(rel, np.array([0.9, 0.7, 0.4, 0.1]), k=4) == pytest.approx(1.0)
    assert spearman_correlation(np.array([1, 2, 3, 4]), np.array([2, 4, 6, 8])) == pytest.approx(1.0)
    assert brier_score(yt, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(0.0)

    point, lo, hi = bootstrap_ci(np.arange(1, 21, dtype=float), n_boot=200, seed=5)
    assert lo <= point <= hi


def test_sobol_and_morris_identify_dominant_parameter() -> None:
    # Linear additive test model: f(x) = 10*x0 + 2*x1 + 0.05*x2 on [0, 1]^3
    def _lin(vec: np.ndarray) -> float:
        return float(10.0 * vec[0] + 2.0 * vec[1] + 0.05 * vec[2])

    rep = sobol_and_morris_sensitivity(
        _lin, [("x0", 0.0, 1.0), ("x1", 0.0, 1.0), ("x2", 0.0, 1.0)],
        n_sobol=96, n_morris_trajectories=10, seed=42,
    )
    assert rep.sobol_st["x0"] > rep.sobol_st["x1"] > rep.sobol_st["x2"]
    assert rep.sobol_st["x0"] > 0.85
    assert rep.morris_mu_star["x0"] > rep.morris_mu_star["x1"] > rep.morris_mu_star["x2"]
    for name in ("x0", "x1", "x2"):
        assert rep.sobol_st[name] >= rep.sobol_s1[name] - 1e-9


def test_full_benchmark_suite_passes_all_invariants() -> None:
    report = run_benchmark_suite(seed=42, quick=True)
    assert all(report.invariants_passed.values()), f"Failed invariants: {report.invariants_passed}"
    assert report.mhc_ensemble_roc_auc >= 0.80
    assert report.neural_grad_max_rel_err < 1e-5
    assert report.vdj_dp_exact_rel_err < 1e-10
