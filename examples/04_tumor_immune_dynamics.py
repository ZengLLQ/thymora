"""Example 4: Tumor-immune coevolution ODE/SDE/Gillespie dynamics and Sobol sensitivity."""

from __future__ import annotations

import numpy as np

from thymora.dynamics import (
    ImmunotherapyParams,
    default_combination_regimen,
    simulate_gillespie_escape,
    solve_rkf45_scalar_decay,
    solve_tumor_immune_ode,
    solve_tumor_immune_sde,
)
from thymora.statistics import sobol_and_morris_sensitivity
from thymora.viz import render_horizontal_bars, render_trajectory_plot


def main() -> None:
    params = ImmunotherapyParams()
    doses = default_combination_regimen()
    untreated = solve_tumor_immune_ode(params, t_end=130.0, doses=[])
    combo = solve_tumor_immune_ode(params, t_end=130.0, doses=doses)
    sde = solve_tumor_immune_sde(params, t_end=130.0, dt=0.1, doses=doses, seed=23)
    ssa = simulate_gillespie_escape(seed=23)

    y_num, y_exact = solve_rkf45_scalar_decay(0.35, 100.0, 10.0, rtol=1e-6)
    rel_err = abs(y_num - y_exact) / y_exact

    print("=== Thymora Example 4: Tumor-Immune Coevolution & Sensitivity ===")
    print(f"RKF45 exact decay check rel error : {rel_err:.2e}")
    print(f"Untreated ODE final tumor         : {untreated.final_tumor:.2e} ({untreated.stability_regime})")
    print(f"Combo Tx  ODE nadir / final tumor : {combo.nadir_total_tumor:.2e} (d{combo.nadir_day:.0f}) / "
          f"{combo.final_tumor:.2e} ({combo.stability_regime})")
    print(f"Combo Tx  escape fraction (B2M)   : {combo.escape_fraction_final:.3f} | "
          f"max Re(eig)={combo.max_eigenvalue_real:+.4f}")
    print(f"Combo Tx  SDE final tumor         : {sde.final_tumor:.2e}")
    print(f"Gillespie SSA discrete simulation : {ssa.n_events} events | extinct={ssa.extinct} | "
          f"escape_fixed={ssa.escape_fixed}")
    print("")
    print(render_trajectory_plot(combo))

    bounds = [
        ("kill_sens", 8e-8, 3.2e-7),
        ("vax_prime_gain", 1.5, 6.0),
        ("pd1_suppress", 0.7, 2.6),
        ("escape_mutation_rate", 5e-6, 6e-5),
    ]

    def _objective(vec: np.ndarray) -> float:
        p = ImmunotherapyParams(
            kill_sens=float(vec[0]),
            vax_prime_gain=float(vec[1]),
            pd1_suppress=float(vec[2]),
            escape_mutation_rate=float(vec[3]),
        )
        res = solve_tumor_immune_ode(p, t_end=90.0, doses=doses, sample_dt=5.0)
        return float(np.log10(max(res.final_tumor, 1.0)))

    sens = sobol_and_morris_sensitivity(_objective, bounds, n_sobol=24, n_morris_trajectories=8, seed=23)
    print("")
    items = sorted(sens.sobol_st.items(), key=lambda kv: kv[1], reverse=True)
    print(render_horizontal_bars(items, title="Global Sobol Total-Order Sensitivity (S_Ti)"))


if __name__ == "__main__":
    main()
