"""Coupled tumor-immune coevolution dynamics: adaptive Dormand-Prince RKF45, SDE, and Gillespie SSA.

State vector ``y = [Ts, Te, Tb, E, R, D, X, V_vax, C_cpi]``:
- ``Ts`` : Sensitive clonal-neoantigen tumor cells
- ``Te`` : Immune-edited low-antigen tumor cells
- ``Tb`` : B2M / HLA-LOH antigen-presentation-loss escape tumor cells
- ``E``  : Tumor-reactive cytotoxic CD8+ T cells (CTLs)
- ``R``  : Immunosuppressive regulatory T cells (Tregs)
- ``D``  : Cross-presenting dendritic-cell antigen pool
- ``X``  : PD-1/PD-L1 exhaustion state variable
- ``V_vax`` : Active mRNA neoantigen vaccine priming exposure
- ``C_cpi`` : Circulating anti-PD-1 checkpoint inhibitor concentration
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigvals

from .types import DoseEvent, GillespieTrajectory, ImmunotherapyParams, TrajectoryResult

STATE_NAMES: tuple[str, ...] = (
    "T_sens",
    "T_edit",
    "T_escape",
    "CTL",
    "Treg",
    "DC_ag",
    "PD1_exh",
    "V_vax",
    "C_cpi",
)

# Dormand-Prince RK4(5) Butcher tableau
_A21 = 1.0 / 5.0
_A31, _A32 = 3.0 / 40.0, 9.0 / 40.0
_A41, _A42, _A43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
_A51, _A52, _A53, _A54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
_A61, _A62, _A63, _A64, _A65 = (
    9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0
)
_B1, _B3, _B4, _B5, _B6 = (
    35.0 / 384.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0
)
_E1 = _B1 - 5179.0 / 57600.0
_E3 = _B3 - 7571.0 / 16695.0
_E4 = _B4 - 393.0 / 640.0
_E5 = _B5 - (-92097.0 / 339200.0)
_E6 = _B6 - 187.0 / 2100.0
_E7 = -1.0 / 40.0


def default_initial_state() -> np.ndarray:
    """Return representative pre-treatment metastatic tumor-immune initial state."""
    return np.array([
        1.2e7,   # T_sens
        6.0e5,   # T_edit
        2.0e3,   # T_escape (rare B2M-loss subclone)
        1.8e5,   # CTL
        6.5e4,   # Treg
        0.15,    # DC_ag
        0.65,    # PD1_exh
        0.0,     # V_vax
        0.0,     # C_cpi
    ], dtype=np.float64)


def default_combination_regimen() -> list[DoseEvent]:
    """Standard combination schedule: mRNA neoantigen vaccine prime/boost + anti-PD-1."""
    events: list[DoseEvent] = []
    for day in (7.0, 21.0, 35.0, 56.0):
        events.append(DoseEvent(day=day, kind="vaccine", amount=1.0))
    for day in (0.0, 21.0, 42.0, 63.0, 84.0, 105.0):
        events.append(DoseEvent(day=day, kind="anti_pd1", amount=1.0))
    events.sort(key=lambda e: e.day)
    return events


def tumor_immune_rhs(y: np.ndarray, params: ImmunotherapyParams) -> np.ndarray:
    """Right-hand side ``dy/dt`` of the coupled 9-state tumor-immune coevolution ODE."""
    ts, te, tb, ctl, treg, dc, exh, vax, cpi = np.maximum(y, 0.0)
    t_total = ts + te + tb
    crowding = 1.0 - t_total / max(params.carrying_cap, 1.0)

    # Immune checkpoint blockade relieves PD-1 exhaustion damping
    blockade = params.cpi_block_k50 / (params.cpi_block_k50 + cpi)
    eff_exh = exh * blockade
    kill_supp = 1.0 / (1.0 + params.treg_suppress * treg + params.pd1_suppress * eff_exh)

    kill_s = params.kill_sens * ctl * kill_supp * ts
    kill_e = params.kill_edit * ctl * kill_supp * te
    kill_b = params.kill_escape * ctl * tb

    mut_se = params.edit_mutation_rate * ts
    mut_sb = params.escape_mutation_rate * ts
    mut_eb = params.escape_mutation_rate * te

    dts = params.r_sens * ts * crowding - kill_s - mut_se - mut_sb
    dte = params.r_edit * te * crowding + mut_se - kill_e - mut_eb
    dtb = params.r_escape * tb * crowding + mut_sb + mut_eb - kill_b

    # Antigen cross-presentation driven by tumor burden and immunogenic kill + vaccine
    ag_signal = (ts + 0.35 * te) / (params.k_antigen + ts + 0.35 * te)
    ddc = params.dc_transfer * (ag_signal + 1.6 * vax - dc)

    # CTL priming, proliferation (boosted by checkpoint blockade), and death
    priming = params.ctl_prime * (1.0 + params.vax_prime_gain * vax) * (0.25 + 0.75 * dc)
    prolif_sat = (dc + 0.25 * ag_signal) / (0.45 + dc + 0.25 * ag_signal)
    prolif = params.ctl_prolif * prolif_sat * (1.0 / (1.0 + 0.65 * eff_exh)) * ctl
    dctl = priming + prolif - params.ctl_death * ctl

    # Regulatory T cells recruited by tumor burden
    dtreg = params.treg_recruit * (t_total / (params.k_antigen + t_total)) * 1.0e5 - params.treg_death * treg

    # Exhaustion rises with chronic antigen + tumor load, mitigated by CPI
    dexh = (
        params.pd1_induce * (ag_signal + 0.15 * dc) * (1.0 - 0.55 * (1.0 - blockade))
        - params.pd1_decay * exh
    )

    dvax = -params.vax_clear * vax
    dcpi = -params.cpi_clear * cpi

    return np.array([dts, dte, dtb, dctl, dtreg, ddc, dexh, dvax, dcpi], dtype=np.float64)


def jacobian_finite_difference(
    y: np.ndarray,
    params: ImmunotherapyParams,
    *,
    rel_eps: float = 1e-6,
) -> np.ndarray:
    """Compute central finite-difference Jacobian ``J = df/dy`` at state ``y``."""
    n = y.size
    jac = np.zeros((n, n), dtype=np.float64)
    base = np.maximum(y, 0.0)
    for j in range(n):
        h = rel_eps * max(abs(float(base[j])), 1.0)
        yp = base.copy()
        ym = base.copy()
        yp[j] += h
        ym[j] = max(0.0, ym[j] - h)
        denom = yp[j] - ym[j]
        if denom > 0.0:
            jac[:, j] = (tumor_immune_rhs(yp, params) - tumor_immune_rhs(ym, params)) / denom
    return jac


def classify_stability(
    y_final: np.ndarray,
    params: ImmunotherapyParams,
) -> tuple[float, str]:
    """Compute dominant Jacobian eigenvalue real part and classify clinical regime."""
    jac = jacobian_finite_difference(y_final, params)
    eigs = eigvals(jac)
    max_real = float(np.max(np.real(eigs)))
    total_t = float(np.sum(np.maximum(y_final[:3], 0.0)))
    escape_frac = float(max(y_final[2], 0.0) / max(total_t, 1.0))

    if total_t < 1.0e4:
        regime = "immune_elimination"
    elif escape_frac > 0.50:
        regime = "antigen_loss_escape"
    elif max_real < 0.015:
        regime = "stable_equilibrium"
    else:
        regime = "tumor_progression"
    return max_real, regime


def _apply_doses(y: np.ndarray, events: list[DoseEvent]) -> None:
    for ev in events:
        if ev.kind == "vaccine":
            y[7] += ev.amount
        elif ev.kind == "anti_pd1":
            y[8] += ev.amount
        else:
            raise ValueError(f"Unknown dose kind '{ev.kind}' (expected 'vaccine' or 'anti_pd1')")


def solve_tumor_immune_ode(
    params: ImmunotherapyParams | None = None,
    *,
    y0: np.ndarray | None = None,
    t_end: float = 140.0,
    doses: list[DoseEvent] | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-2,
    dt_init: float = 0.25,
    dt_max: float = 1.0,
    dt_min: float = 1e-6,
    sample_dt: float = 1.0,
) -> TrajectoryResult:
    """Integrate the tumor-immune system using adaptive Dormand-Prince RK4(5).

    Splits integration cleanly across every scheduled ``DoseEvent`` timestamp so
    bolus vaccine or checkpoint-blockade infusions occur with zero smearing.
    """
    p = params if params is not None else ImmunotherapyParams()
    state = np.array(default_initial_state() if y0 is None else y0, dtype=np.float64, copy=True)
    schedule = sorted(doses if doses is not None else [], key=lambda e: e.day)

    # Build ordered event breakpoints inside [0, t_end]
    dose_map: dict[float, list[DoseEvent]] = {}
    for ev in schedule:
        if 0.0 <= ev.day <= t_end:
            dose_map.setdefault(float(ev.day), []).append(ev)

    sample_grid = set(float(t) for t in np.arange(0.0, t_end + 1e-9, sample_dt))
    sample_grid.add(0.0)
    sample_grid.add(float(t_end))
    breakpoints = sorted(sample_grid | set(dose_map.keys()))

    times_out: list[float] = []
    states_out: list[np.ndarray] = []
    t = 0.0
    dt = dt_init
    rejections = 0
    evals = 0

    if 0.0 in dose_map:
        _apply_doses(state, dose_map[0.0])
    times_out.append(0.0)
    states_out.append(state.copy())

    scale_floor = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3, 1e-3], dtype=np.float64)
    prev_error = 1.0

    for target in breakpoints[1:]:
        while t < target - 1e-12:
            h = min(dt, target - t)
            k1 = tumor_immune_rhs(state, p)
            k2 = tumor_immune_rhs(state + h * _A21 * k1, p)
            k3 = tumor_immune_rhs(state + h * (_A31 * k1 + _A32 * k2), p)
            k4 = tumor_immune_rhs(state + h * (_A41 * k1 + _A42 * k2 + _A43 * k3), p)
            k5 = tumor_immune_rhs(state + h * (_A51 * k1 + _A52 * k2 + _A53 * k3 + _A54 * k4), p)
            k6 = tumor_immune_rhs(
                state + h * (_A61 * k1 + _A62 * k2 + _A63 * k3 + _A64 * k4 + _A65 * k5), p
            )
            y_next = state + h * (_B1 * k1 + _B3 * k3 + _B4 * k4 + _B5 * k5 + _B6 * k6)
            k7 = tumor_immune_rhs(y_next, p)
            evals += 7

            err_vec = h * (_E1 * k1 + _E3 * k3 + _E4 * k4 + _E5 * k5 + _E6 * k6 + _E7 * k7)
            sc = atol * scale_floor + rtol * np.maximum(np.abs(state), np.abs(y_next))
            err = float(np.sqrt(np.mean((err_vec / np.maximum(sc, 1e-12)) ** 2)))

            if err <= 1.0 or h <= dt_min:
                state = np.maximum(y_next, 0.0)
                t += h
                # PI step-size controller for smooth adaptive refinement
                safe_err = max(err, 1e-6)
                factor = min(3.0, max(0.25, 0.9 * (safe_err ** -0.14) * (prev_error ** 0.06)))
                prev_error = safe_err
                dt = float(np.clip(h * factor, dt_min, dt_max))
            else:
                rejections += 1
                factor = max(0.15, 0.85 * (err ** -0.25))
                dt = max(dt_min, h * factor)

        if target in dose_map:
            _apply_doses(state, dose_map[target])
        if target in sample_grid:
            times_out.append(float(target))
            states_out.append(state.copy())

    t_arr = np.array(times_out, dtype=np.float64)
    s_arr = np.vstack(states_out)
    totals = s_arr[:, 0] + s_arr[:, 1] + s_arr[:, 2]
    nadir_idx = int(np.argmin(totals))
    final_total = float(totals[-1])
    escape_final = float(s_arr[-1, 2] / max(final_total, 1.0))
    max_eig, regime = classify_stability(s_arr[-1], p)

    # Mass / non-negativity drift metric (0.0 when all states remain strictly non-negative & finite)
    drift = float(np.sum(np.abs(np.minimum(s_arr, 0.0)))) + (0.0 if np.all(np.isfinite(s_arr)) else 1.0)

    return TrajectoryResult(
        times=t_arr,
        states=s_arr,
        state_names=STATE_NAMES,
        solver="Dormand-Prince-RKF45",
        step_rejections=rejections,
        n_evaluations=evals,
        nadir_total_tumor=float(totals[nadir_idx]),
        nadir_day=float(t_arr[nadir_idx]),
        final_tumor=final_total,
        escape_fraction_final=escape_final,
        max_eigenvalue_real=max_eig,
        stability_regime=regime,
        conservation_max_drift=drift,
    )


def solve_rkf45_scalar_decay(
    rate: float, y0: float, t_end: float, *, rtol: float = 1e-6
) -> tuple[float, float]:
    """Reference RKF45 check on exact scalar exponential decay ``dy/dt = -rate * y``."""
    y = float(y0)
    t = 0.0
    dt = min(0.25, t_end / 10.0)
    while t < t_end - 1e-12:
        h = min(dt, t_end - t)
        k1 = -rate * y
        k2 = -rate * (y + h * _A21 * k1)
        k3 = -rate * (y + h * (_A31 * k1 + _A32 * k2))
        k4 = -rate * (y + h * (_A41 * k1 + _A42 * k2 + _A43 * k3))
        k5 = -rate * (y + h * (_A51 * k1 + _A52 * k2 + _A53 * k3 + _A54 * k4))
        k6 = -rate * (y + h * (_A61 * k1 + _A62 * k2 + _A63 * k3 + _A64 * k4 + _A65 * k5))
        yn = y + h * (_B1 * k1 + _B3 * k3 + _B4 * k4 + _B5 * k5 + _B6 * k6)
        k7 = -rate * yn
        err = abs(h * (_E1 * k1 + _E3 * k3 + _E4 * k4 + _E5 * k5 + _E6 * k6 + _E7 * k7))
        sc = max(rtol * max(abs(y), abs(yn)), 1e-12)
        if err <= sc or h <= 1e-8:
            y = yn
            t += h
            dt = min(0.5, max(1e-8, h * 0.9 * ((sc / max(err, 1e-18)) ** 0.2)))
        else:
            dt = max(1e-8, h * 0.85 * ((sc / err) ** 0.25))
    exact = float(y0 * np.exp(-rate * t_end))
    return y, exact


def solve_tumor_immune_sde(
    params: ImmunotherapyParams | None = None,
    *,
    y0: np.ndarray | None = None,
    t_end: float = 120.0,
    dt: float = 0.1,
    doses: list[DoseEvent] | None = None,
    noise_sigma: float = 0.04,
    seed: int = 42,
) -> TrajectoryResult:
    """Integrate tumor-immune SDE via Euler-Maruyama with multiplicative demographic noise."""
    p = params if params is not None else ImmunotherapyParams()
    state = np.array(default_initial_state() if y0 is None else y0, dtype=np.float64, copy=True)
    rng = np.random.default_rng(seed)
    schedule = sorted(doses if doses is not None else [], key=lambda e: e.day)
    dose_idx = 0

    n_steps = int(np.ceil(t_end / dt))
    sample_stride = max(1, int(round(1.0 / dt)))
    times_out = [0.0]
    states_out = [state.copy()]
    sqrt_dt = float(np.sqrt(dt))

    # Multiplicative noise applied to biological cell compartments and exhaustion
    sigma_vec = np.array(
        [
            noise_sigma, noise_sigma, 1.2 * noise_sigma, 0.7 * noise_sigma,
            0.5 * noise_sigma, 0.03, 0.03, 0.0, 0.0,
        ],
        dtype=np.float64,
    )

    for step in range(1, n_steps + 1):
        t = step * dt
        while dose_idx < len(schedule) and schedule[dose_idx].day <= t + 1e-12:
            _apply_doses(state, [schedule[dose_idx]])
            dose_idx += 1
        drift = tumor_immune_rhs(state, p)
        dw = rng.normal(0.0, sqrt_dt, size=state.size)
        state = np.maximum(state + drift * dt + sigma_vec * state * dw, 0.0)
        if step % sample_stride == 0 or step == n_steps:
            times_out.append(float(min(t, t_end)))
            states_out.append(state.copy())

    t_arr = np.array(times_out, dtype=np.float64)
    s_arr = np.vstack(states_out)
    totals = s_arr[:, 0] + s_arr[:, 1] + s_arr[:, 2]
    nadir_idx = int(np.argmin(totals))
    final_total = float(totals[-1])
    escape_final = float(s_arr[-1, 2] / max(final_total, 1.0))
    max_eig, regime = classify_stability(s_arr[-1], p)

    return TrajectoryResult(
        times=t_arr,
        states=s_arr,
        state_names=STATE_NAMES,
        solver="Euler-Maruyama-SDE",
        step_rejections=0,
        n_evaluations=n_steps,
        nadir_total_tumor=float(totals[nadir_idx]),
        nadir_day=float(t_arr[nadir_idx]),
        final_tumor=final_total,
        escape_fraction_final=escape_final,
        max_eigenvalue_real=max_eig,
        stability_regime=regime,
        conservation_max_drift=0.0 if np.all(np.isfinite(s_arr)) else 1.0,
    )


def simulate_gillespie_escape(
    *,
    ts0: int = 80,
    te0: int = 12,
    tb0: int = 0,
    ctl0: int = 160,
    r_sens: float = 0.14,
    r_edit: float = 0.12,
    r_escape: float = 0.11,
    death_sens: float = 0.0014,
    death_edit: float = 0.00045,
    death_escape: float = 0.02,
    mut_se: float = 0.004,
    mut_eb: float = 0.002,
    ctl_prime: float = 12.0,
    ctl_death: float = 0.08,
    carrying_cap: int = 600,
    t_max: float = 80.0,
    max_events: int = 25_000,
    seed: int = 42,
) -> GillespieTrajectory:
    """Exact Gillespie SSA discrete birth-death-mutation simulation of escape emergence."""
    rng = np.random.default_rng(seed)
    ts, te, tb, ctl = int(ts0), int(te0), int(tb0), int(ctl0)
    t = 0.0
    times = [0.0]
    states = [[ts, te, tb, ctl]]
    n_ev = 0
    extinction_time: float | None = None

    while t < t_max and n_ev < max_events:
        tot_t = ts + te + tb
        if tot_t <= 0:
            extinction_time = t
            break
        crowd = max(0.0, 1.0 - tot_t / float(carrying_cap))
        props = np.array([
            r_sens * ts * crowd,          # 0: Ts birth
            death_sens * ts * ctl,        # 1: Ts killed
            mut_se * ts,                  # 2: Ts -> Te
            r_edit * te * crowd,          # 3: Te birth
            death_edit * te * ctl,        # 4: Te killed
            mut_eb * te,                  # 5: Te -> Tb (B2M loss)
            r_escape * tb * crowd,        # 6: Tb birth
            death_escape * tb,            # 7: Tb natural death
            ctl_prime,                    # 8: CTL influx
            ctl_death * ctl,              # 9: CTL death
        ], dtype=np.float64)
        a0 = float(props.sum())
        if a0 <= 1e-12:
            break
        u1 = max(float(rng.random()), 1e-15)
        tau = -float(np.log(u1)) / a0
        t += tau
        if t > t_max:
            break

        u2 = float(rng.random()) * a0
        rxn = int(np.searchsorted(np.cumsum(props), u2))
        if rxn == 0:
            ts += 1
        elif rxn == 1 and ts > 0:
            ts -= 1
        elif rxn == 2 and ts > 0:
            ts -= 1
            te += 1
        elif rxn == 3:
            te += 1
        elif rxn == 4 and te > 0:
            te -= 1
        elif rxn == 5 and te > 0:
            te -= 1
            tb += 1
        elif rxn == 6:
            tb += 1
        elif rxn == 7 and tb > 0:
            tb -= 1
        elif rxn == 8:
            ctl += 1
        elif rxn == 9 and ctl > 0:
            ctl -= 1

        n_ev += 1
        if n_ev % 8 == 0 or (ts + te + tb) == 0:
            times.append(t)
            states.append([ts, te, tb, ctl])

    times.append(min(t, t_max))
    states.append([ts, te, tb, ctl])
    tot_final = ts + te + tb
    return GillespieTrajectory(
        times=np.array(times, dtype=np.float64),
        states=np.array(states, dtype=np.int64),
        n_events=n_ev,
        extinct=(tot_final == 0),
        escape_fixed=(tot_final > 0 and tb / tot_final > 0.5),
        extinction_time=extinction_time,
    )
