"""High-level patient pipeline orchestration and executive ASCII/JSON report builders."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from .calibration import (
    DEFAULT_PATIENT_ALLELES,
    generate_affinity_maturation_lineage,
    generate_pre_post_repertoires,
    generate_synthetic_immunopeptidome,
    generate_synthetic_mutations,
)
from .dynamics import (
    ImmunotherapyParams,
    default_combination_regimen,
    simulate_gillespie_escape,
    solve_tumor_immune_ode,
    solve_tumor_immune_sde,
)
from .lineage import build_clonal_lineage_tree
from .mhc_binding import MHCBindingPredictor, gibbs_deconvolve_immunopeptidome
from .recognition import prioritize_neoantigens
from .recombination import compute_diversity_metrics, morisita_horn_overlap, vj_usage_matrix
from .statistics import differential_clonal_abundance
from .types import BenchmarkReport
from .vaccine import optimize_vaccine_cassette
from .viz import (
    assert_ascii_only,
    render_heatmap,
    render_horizontal_bars,
    render_lineage_tree,
    render_motif_logo,
    render_trajectory_plot,
    render_vaccine_cassette_map,
)


def run_patient_pipeline(
    *,
    patient_id: str = "SYNTH-MEL-01",
    alleles: list[str] | None = None,
    n_mutations: int = 18,
    n_clonotypes: int = 40,
    n_epitopes: int = 6,
    seed: int = 42,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute the full end-to-end immunogenomics, vaccine design, and therapy-dynamics pipeline."""
    al = alleles or list(DEFAULT_PATIENT_ALLELES[:6])
    n_train = 110 if quick else 200
    epochs = 14 if quick else 24

    pre_rep, post_rep = generate_pre_post_repertoires(n_clonotypes=n_clonotypes, seed=seed)
    div_pre = compute_diversity_metrics(pre_rep)
    div_post = compute_diversity_metrics(post_rep)
    overlap_mh = morisita_horn_overlap(pre_rep, post_rep)
    diff_exp = differential_clonal_abundance(pre_rep, post_rep)
    n_expanded = sum(1 for d in diff_exp if d.expanded)

    gl, members = generate_affinity_maturation_lineage(seed=seed)
    lineage = build_clonal_lineage_tree(gl, members)

    eluted, true_lbls, dec_alleles = generate_synthetic_immunopeptidome(
        al[:4], n_peptides=75 if quick else 130, seed=seed
    )
    deconv = gibbs_deconvolve_immunopeptidome(
        eluted, dec_alleles, n_iterations=30 if quick else 60, burn_in=12 if quick else 22,
        true_labels=true_lbls, seed=seed,
    )

    mhc = MHCBindingPredictor(alleles=al, seed=seed, train_samples_per_allele=n_train, neural_epochs=epochs)
    mutations = generate_synthetic_mutations(n_mutations=n_mutations, patient_alleles=al, seed=seed)
    ranked = prioritize_neoantigens(mutations, al, predictor=mhc, repertoire=post_rep)
    cassette = optimize_vaccine_cassette(
        ranked, mutations, al, predictor=mhc, n_epitopes=n_epitopes, sa_steps=70 if quick else 150, seed=seed
    )

    params = ImmunotherapyParams()
    doses = default_combination_regimen()
    ode_untreated = solve_tumor_immune_ode(params, t_end=110.0, doses=[])
    ode_combo = solve_tumor_immune_ode(params, t_end=110.0, doses=doses)
    sde_combo = solve_tumor_immune_sde(params, t_end=110.0, dt=0.1, doses=doses, seed=seed)
    ssa = simulate_gillespie_escape(seed=seed)

    # Pure ASCII executive dossier
    v_labels, j_labels, vj_mat = vj_usage_matrix(post_rep)
    top_neo_bars = [(f"{s.candidate.gene}:{s.candidate.mut_peptide}", s.priority_score) for s in ranked[:6]]
    top_contact = ranked[0].contact
    first_allele = dec_alleles[0]

    sections = [
        "=" * 74,
        f"THYMORA IMMUNOGENOMICS DOSSIER | PATIENT: {patient_id} | SEED: {seed}",
        "=" * 74,
        f"HLA-I Genotype : {', '.join(al)}",
        f"Repertoire Pre : {div_pre.n_clonotypes} clones, H={div_pre.shannon_entropy_bits:.2f} bits, "
        f"clonality={div_pre.clonality:.3f}, Chao1={div_pre.chao1_richness:.1f}",
        f"Repertoire Post: {div_post.n_clonotypes} clones, H={div_post.shannon_entropy_bits:.2f} bits, "
        f"Morisita-Horn={overlap_mh:.3f}, expanded(FDR<=0.05)={n_expanded}",
        f"Deconvolution  : ARI={deconv.purity_ari or 0.0:.3f}, "
        f"mean_posterior_H={deconv.mean_posterior_entropy:.3f} bits",
        f"Top Neoantigen : {ranked[0].candidate.gene} {ranked[0].candidate.mut_peptide} "
        f"({ranked[0].best_allele}, Kd={ranked[0].mut_binding.kd_nm:.1f} nM, "
        f"DAI={ranked[0].dai_log2:+.2f}, score={ranked[0].priority_score:.2f})",
        f"ODE Untreated  : final_tumor={ode_untreated.final_tumor:.2e} ({ode_untreated.stability_regime})",
        f"ODE Combo Tx   : nadir={ode_combo.nadir_total_tumor:.2e} (day {ode_combo.nadir_day:.0f}), "
        f"final={ode_combo.final_tumor:.2e}, escape_frac={ode_combo.escape_fraction_final:.3f} "
        f"({ode_combo.stability_regime})",
        f"SDE Combo Tx   : final={sde_combo.final_tumor:.2e}, Gillespie events={ssa.n_events}, "
        f"extinct={ssa.extinct}",
        "",
        render_horizontal_bars(top_neo_bars, title="Top Prioritized Neoantigens (Luksza Fitness)"),
        "",
        render_motif_logo(
            first_allele, deconv.pwms[first_allele], deconv.information_content_bits[first_allele]
        ),
        "",
        render_lineage_tree(lineage),
        "",
        render_heatmap(
            top_contact.contact_matrix,
            [f"T{i + 1}" for i in range(top_contact.contact_matrix.shape[0])],
            [f"P{j + 1}" for j in range(top_contact.contact_matrix.shape[1])],
            title=(
                f"TCR-pMHC Contact Energy (kcal/mol): {top_contact.cdr3_aa} vs "
                f"{top_contact.peptide} (dG={top_contact.dg_total_kcal:.2f})"
            ),
            invert=True,
        ),
        "",
        render_heatmap(
            vj_mat[:8, :8],
            [v.replace("TRBV", "V").replace("*01", "") for v in v_labels[:8]],
            [j.replace("TRBJ", "J").replace("*01", "") for j in j_labels[:8]],
            title="Post-Therapy V-J Gene Usage Frequency Matrix (top 8x8)",
        ),
        "",
        render_vaccine_cassette_map(cassette),
        "",
        render_trajectory_plot(ode_combo),
    ]
    ascii_report = assert_ascii_only("\n".join(sections))

    summary_json: dict[str, Any] = {
        "schema_version": "0.1.0",
        "patient_id": patient_id,
        "seed": seed,
        "alleles": al,
        "repertoire": {
            "pre": asdict(div_pre),
            "post": asdict(div_post),
            "morisita_horn_overlap": overlap_mh,
            "n_expanded_fdr_05": n_expanded,
        },
        "lineage": {
            "parsimony_cost": lineage.parsimony_cost,
            "shm_hotspot_ratio": lineage.shm_hotspot_ratio,
            "baseline_sigma_map": lineage.baseline_sigma_map,
            "baseline_ci_95": [lineage.baseline_ci_low, lineage.baseline_ci_high],
            "selection_call": lineage.selection_call,
        },
        "deconvolution": {
            "alleles": dec_alleles,
            "purity_ari": deconv.purity_ari,
            "mean_posterior_entropy": deconv.mean_posterior_entropy,
            "cluster_sizes": deconv.cluster_sizes,
        },
        "top_neoantigens": [
            {
                "rank": s.rank,
                "candidate_id": s.candidate.candidate_id,
                "gene": s.candidate.gene,
                "mut_peptide": s.candidate.mut_peptide,
                "wt_peptide": s.candidate.wt_peptide,
                "allele": s.best_allele,
                "kd_mut_nm": s.mut_binding.kd_nm,
                "kd_wt_nm": s.wt_binding.kd_nm,
                "dai_log2": s.dai_log2,
                "p_processing": s.mut_processing.p_processing,
                "foreignness": s.contact.foreignness,
                "tcr_dg_kcal": s.contact.dg_total_kcal,
                "priority_score": s.priority_score,
            }
            for s in ranked[:10]
        ],
        "vaccine_cassette": {
            "epitope_order": cassette.epitope_order,
            "linkers": cassette.linkers,
            "protein_length_aa": len(cassette.protein_sequence),
            "mrna_length_nt": len(cassette.mrna_sequence),
            "gc_content": cassette.gc_content,
            "cai_score": cassette.cai_score,
            "hla_coverage_entropy": cassette.hla_coverage_entropy,
            "total_junction_risk": cassette.total_junction_risk,
            "unoptimized_junction_risk": cassette.unoptimized_junction_risk,
            "junction_reduction_pct": cassette.junction_reduction_pct,
            "warnings": cassette.warnings,
        },
        "dynamics": {
            "untreated_final_tumor": ode_untreated.final_tumor,
            "untreated_regime": ode_untreated.stability_regime,
            "combo_nadir_tumor": ode_combo.nadir_total_tumor,
            "combo_nadir_day": ode_combo.nadir_day,
            "combo_final_tumor": ode_combo.final_tumor,
            "combo_escape_fraction": ode_combo.escape_fraction_final,
            "combo_max_eigenvalue_real": ode_combo.max_eigenvalue_real,
            "combo_regime": ode_combo.stability_regime,
            "sde_final_tumor": sde_combo.final_tumor,
            "gillespie_events": ssa.n_events,
            "gillespie_extinct": ssa.extinct,
            "gillespie_escape_fixed": ssa.escape_fixed,
        },
    }
    return {"summary": summary_json, "ascii_report": ascii_report}


def format_benchmark_report(report: BenchmarkReport) -> str:
    """Format a ``BenchmarkReport`` as a pure 7-bit ASCII engineering summary."""
    lines = [
        "=" * 70,
        "THYMORA VALIDATION & BENCHMARK SUITE",
        "=" * 70,
        f"MHC SMM ROC-AUC            : {report.mhc_smm_roc_auc:.4f}",
        f"MHC Neural-SMM ROC-AUC     : {report.mhc_ensemble_roc_auc:.4f}",
        f"MHC dG Spearman rho        : {report.mhc_spearman_rho:.4f}",
        f"MHC Brier Score            : {report.mhc_brier_score:.4f}",
        f"Neural Grad Max Rel Error  : {report.neural_grad_max_rel_err:.2e}",
        f"Gibbs Deconv ARI           : {report.deconv_ari:.4f}",
        f"Gibbs Entropy Drop (bits)  : {report.deconv_entropy_drop:.4f}",
        f"Proteasome+TAP ROC-AUC     : {report.processing_roc_auc:.4f}",
        f"VDJ Exact DP Rel Error     : {report.vdj_dp_exact_rel_err:.2e}",
        f"RKF45 Error Reduction Dec. : {report.ode_convergence_order:.2f}",
        f"Vaccine Junction Reduction : {report.vaccine_junction_reduction_pct:.1f}%",
        f"Top Sobol Parameter        : {report.sensitivity_top_param}",
        "",
        "Invariant Checks:",
    ]
    for name, ok in report.invariants_passed.items():
        tag = "PASS" if ok else "FAIL"
        lines.append(f"  [{tag}] {name}")
    sobol_st = report.extra.get("sobol_st", {})
    if sobol_st:
        lines.append("")
        items = sorted(sobol_st.items(), key=lambda kv: kv[1], reverse=True)
        lines.append(render_horizontal_bars(items, title="Global Sobol Total-Order Sensitivity (S_Ti)"))
    return assert_ascii_only("\n".join(lines))


def _ensure_finite_dict(obj: Any) -> Any:
    if isinstance(obj, float):
        return 0.0 if (np.isnan(obj) or np.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _ensure_finite_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_ensure_finite_dict(v) for v in obj]
    return obj
