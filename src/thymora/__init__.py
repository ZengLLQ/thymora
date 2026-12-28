"""Thymora: adaptive immune repertoire biophysics and neoantigen vaccine optimization."""

from .alignment import (
    AlignmentResult,
    assign_vj_germline,
    needleman_wunsch_affine,
    pairwise_tcrdist_matrix,
    smith_waterman_affine,
    tcrdist,
)
from .calibration import (
    DEFAULT_PATIENT_ALLELES,
    generate_pre_post_repertoires,
    generate_synthetic_immunopeptidome,
    generate_synthetic_mutations,
    run_benchmark_suite,
)
from .dynamics import (
    default_combination_regimen,
    default_initial_state,
    simulate_gillespie_escape,
    solve_tumor_immune_ode,
    solve_tumor_immune_sde,
)
from .lineage import (
    baseline_selection_posterior,
    build_clonal_lineage_tree,
    cluster_clonotypes,
    edmonds_arborescence,
    neighbor_joining_tree,
    shm_hotspot_enrichment,
)
from .mhc_binding import (
    MHCBindingPredictor,
    SMMModel,
    adjusted_rand_index,
    delta_g_to_kd_nm,
    gibbs_deconvolve_immunopeptidome,
    kd_nm_to_delta_g,
)
from .neural import BilinearAffinityNet, verify_gradients
from .processing import (
    differential_agretopicity_index,
    score_antigen_processing,
    tap_binding_free_energy,
)
from .recognition import (
    compute_foreignness_score,
    compute_self_similarity,
    luksza_neoantigen_fitness,
    prioritize_neoantigens,
    score_tcr_pmhc_contact,
)
from .recombination import (
    VDJModel,
    compute_diversity_metrics,
    jaccard_overlap,
    morisita_horn_overlap,
    vj_usage_matrix,
)
from .reporting import format_benchmark_report, run_patient_pipeline
from .statistics import (
    average_precision_score,
    benjamini_hochberg,
    beta_binomial_expansion_pvalue,
    bootstrap_ci,
    differential_clonal_abundance,
    fisher_exact_two_sided,
    ndcg_at_k,
    roc_auc_score,
    sobol_and_morris_sensitivity,
)
from .vaccine import optimize_vaccine_cassette, scan_junction_risks, select_vaccine_epitopes

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AlignmentResult",
    "BilinearAffinityNet",
    "DEFAULT_PATIENT_ALLELES",
    "MHCBindingPredictor",
    "SMMModel",
    "VDJModel",
    "adjusted_rand_index",
    "assign_vj_germline",
    "average_precision_score",
    "baseline_selection_posterior",
    "benjamini_hochberg",
    "beta_binomial_expansion_pvalue",
    "bootstrap_ci",
    "build_clonal_lineage_tree",
    "cluster_clonotypes",
    "compute_diversity_metrics",
    "compute_foreignness_score",
    "compute_self_similarity",
    "default_combination_regimen",
    "default_initial_state",
    "delta_g_to_kd_nm",
    "differential_agretopicity_index",
    "differential_clonal_abundance",
    "edmonds_arborescence",
    "fisher_exact_two_sided",
    "format_benchmark_report",
    "generate_pre_post_repertoires",
    "generate_synthetic_immunopeptidome",
    "generate_synthetic_mutations",
    "gibbs_deconvolve_immunopeptidome",
    "jaccard_overlap",
    "kd_nm_to_delta_g",
    "luksza_neoantigen_fitness",
    "morisita_horn_overlap",
    "ndcg_at_k",
    "needleman_wunsch_affine",
    "neighbor_joining_tree",
    "optimize_vaccine_cassette",
    "pairwise_tcrdist_matrix",
    "prioritize_neoantigens",
    "roc_auc_score",
    "run_benchmark_suite",
    "run_patient_pipeline",
    "scan_junction_risks",
    "score_antigen_processing",
    "score_tcr_pmhc_contact",
    "select_vaccine_epitopes",
    "shm_hotspot_enrichment",
    "simulate_gillespie_escape",
    "smith_waterman_affine",
    "sobol_and_morris_sensitivity",
    "solve_tumor_immune_ode",
    "solve_tumor_immune_sde",
    "tap_binding_free_energy",
    "tcrdist",
    "verify_gradients",
    "vj_usage_matrix",
]
