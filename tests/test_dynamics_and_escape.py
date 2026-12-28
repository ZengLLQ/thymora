"""Tests for coupled tumor-immune ODE (RKF45), SDE (Euler-Maruyama), Jacobian, and Gillespie SSA."""

from __future__ import annotations

import numpy as np
import pytest

from thymora.dynamics import (
    ImmunotherapyParams,
    classify_stability,
    default_combination_regimen,
    default_initial_state,
    jacobian_finite_difference,
    simulate_gillespie_escape,
    solve_rkf45_scalar_decay,
    solve_tumor_immune_ode,
    solve_tumor_immune_sde,
)


def test_rkf45_scalar_decay_matches_exact_analytical_solution() -> None:
    y_c, exact = solve_rkf45_scalar_decay(0.35, 100.0, 10.0, rtol=1e-3)
    y_f, _ = solve_rkf45_scalar_decay(0.35, 100.0, 10.0, rtol=1e-7)
    assert abs(y_f - exact) / exact < 1e-6
    assert abs(y_f - exact) < abs(y_c - exact)


def test_ode_combination_therapy_controls_sensitive_tumor_and_preserves_positivity() -> None:
    params = ImmunotherapyParams()
    untreated = solve_tumor_immune_ode(params, t_end=110.0, doses=[])
    combo = solve_tumor_immune_ode(params, t_end=110.0, doses=default_combination_regimen())
    assert untreated.conservation_max_drift == 0.0
    assert combo.conservation_max_drift == 0.0
    assert np.all(combo.states >= 0.0)
    assert np.all(np.isfinite(combo.states))
    # Combination therapy must sharply reduce tumor burden nadir relative to untreated
    assert combo.nadir_total_tumor < untreated.final_tumor * 0.25


def test_b2m_escape_outgrowth_under_high_escape_rate() -> None:
    p_esc = ImmunotherapyParams(escape_mutation_rate=2.0e-3, kill_sens=3.0e-7, r_escape=0.11)
    y0 = default_initial_state()
    y0[2] = 5.0e4
    res = solve_tumor_immune_ode(p_esc, y0=y0, t_end=120.0, doses=default_combination_regimen())
    assert res.escape_fraction_final > 0.50
    assert res.stability_regime == "antigen_loss_escape"


def test_jacobian_and_stability_classification() -> None:
    p = ImmunotherapyParams()
    y = default_initial_state()
    jac = jacobian_finite_difference(y, p)
    assert jac.shape == (9, 9)
    assert np.all(np.isfinite(jac))
    max_real, regime = classify_stability(np.array([10.0, 0.0, 0.0, 1e5, 1e4, 0.1, 0.1, 0.0, 0.0]), p)
    assert np.isfinite(max_real)
    assert regime == "immune_elimination"


def test_sde_reproducibility_and_noise_variance() -> None:
    p = ImmunotherapyParams()
    doses = default_combination_regimen()
    s1 = solve_tumor_immune_sde(p, t_end=60.0, dt=0.1, doses=doses, noise_sigma=0.05, seed=7)
    s2 = solve_tumor_immune_sde(p, t_end=60.0, dt=0.1, doses=doses, noise_sigma=0.05, seed=7)
    s3 = solve_tumor_immune_sde(p, t_end=60.0, dt=0.1, doses=doses, noise_sigma=0.05, seed=8)
    assert np.allclose(s1.states, s2.states)
    assert not np.allclose(s1.states, s3.states)
    assert np.all(s1.states >= 0.0)


def test_gillespie_ssa_discrete_counts_and_extinction() -> None:
    # Strong CTL kill with zero mutation drives deterministic extinction
    ext = simulate_gillespie_escape(
        ts0=30, te0=0, tb0=0, ctl0=400, death_sens=0.005, mut_se=0.0, mut_eb=0.0, t_max=50.0, seed=3
    )
    assert ext.states.dtype == np.int64
    assert np.all(ext.states >= 0)
    assert ext.extinct
    assert ext.extinction_time is not None and ext.extinction_time > 0.0

    # Normal stochastic regime runs cleanly and records discrete jumps
    run = simulate_gillespie_escape(seed=42)
    assert run.n_events > 20
    assert run.states.shape[1] == 4
    assert pytest.approx(float(run.times[0]), abs=1e-12) == 0.0
