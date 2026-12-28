"""Typed data models and validation helpers for Thymora.

All records passed between subsystems use immutable or validated dataclasses
with explicit biological and physical units documented in field comments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .constants import AMINO_ACIDS, HLA_ALLELE_SPECS, NUCLEOTIDES


class ThymoraValidationError(ValueError):
    """Raised when biological sequences, alleles, or parameters violate domain invariants."""


def validate_aa_sequence(
    seq: str, *, min_len: int = 1, max_len: int | None = None, name: str = "sequence"
) -> str:
    """Validate and uppercase a canonical 20-amino-acid sequence.

    Parameters
    ----------
    seq : str
        Input amino-acid sequence.
    min_len : int
        Minimum permitted sequence length.
    max_len : int | None
        Optional maximum permitted sequence length.
    name : str
        Field label included in error messages.

    Returns
    -------
    str
        Validated uppercase sequence.
    """
    cleaned = seq.strip().upper()
    if len(cleaned) < min_len:
        raise ThymoraValidationError(f"{name} must have length >= {min_len}, got {len(cleaned)}")
    if max_len is not None and len(cleaned) > max_len:
        raise ThymoraValidationError(f"{name} must have length <= {max_len}, got {len(cleaned)}")
    invalid = set(cleaned) - set(AMINO_ACIDS)
    if invalid:
        raise ThymoraValidationError(f"{name} contains non-canonical amino acids: {sorted(invalid)}")
    return cleaned


def validate_nt_sequence(seq: str, *, min_len: int = 1, name: str = "nucleotide_sequence") -> str:
    """Validate and uppercase a canonical DNA sequence (``ACGT``)."""
    cleaned = seq.strip().upper()
    if len(cleaned) < min_len:
        raise ThymoraValidationError(f"{name} must have length >= {min_len}, got {len(cleaned)}")
    invalid = set(cleaned) - set(NUCLEOTIDES)
    if invalid:
        raise ThymoraValidationError(f"{name} contains non-ACGT bases: {sorted(invalid)}")
    return cleaned


def validate_hla_allele(allele: str) -> str:
    """Validate an HLA Class I allele against the built-in pocket specification table."""
    cleaned = allele.strip()
    if cleaned not in HLA_ALLELE_SPECS:
        supported = ", ".join(sorted(HLA_ALLELE_SPECS))
        raise ThymoraValidationError(f"Unsupported HLA allele '{cleaned}'. Supported: {supported}")
    return cleaned


@dataclass(frozen=True)
class TCRRecord:
    """Single TCR-beta repertoire observation (AIRR-compatible)."""

    clonotype_id: str
    cdr3_nt: str
    cdr3_aa: str
    v_gene: str
    j_gene: str
    d_gene: str = "TRBD1*01"
    count: int = 1
    frequency: float = 0.0
    productive: bool = True
    pgen_nt: float = 0.0
    pgen_aa: float = 0.0
    cdr1_aa: str = ""
    cdr2_aa: str = ""


@dataclass(frozen=True)
class DiversityMetrics:
    """Adaptive immune repertoire diversity and richness summary."""

    n_reads: int
    n_clonotypes: int
    shannon_entropy_bits: float
    pielou_evenness: float
    gini_simpson: float
    inverse_simpson: float
    clonality: float
    hill_numbers: dict[str, float]
    chao1_richness: float
    top_10_fraction: float


@dataclass
class LineageNode:
    """Node in a reconstructed clonal lineage or phylogenetic tree."""

    node_id: str
    sequence: str
    parent_id: str | None = None
    children: list[str] = field(default_factory=list)
    branch_length: float = 0.0
    count: int = 0
    is_germline: bool = False
    is_inferred: bool = False
    n_replacement: int = 0
    n_silent: int = 0


@dataclass
class LineageTree:
    """Rooted clonal lineage graph with selection and SHM motif statistics."""

    root_id: str
    nodes: dict[str, LineageNode]
    total_branch_length: float
    parsimony_cost: int
    shm_hotspot_ratio: float
    baseline_sigma_map: float
    baseline_ci_low: float
    baseline_ci_high: float
    selection_call: str


@dataclass(frozen=True)
class SomaticMutation:
    """Tumor somatic missense mutation driving candidate neoantigen generation."""

    mutation_id: str
    gene: str
    aa_position: int
    wt_aa: str
    mut_aa: str
    wt_protein: str
    ccf: float  # Cancer cell fraction in (0, 1]
    tpm: float  # RNA expression in transcripts per million
    is_driver: bool = False
    b2m_loss_fraction: float = 0.0  # Fraction of clone harboring antigen-presentation defect


@dataclass(frozen=True)
class PeptideCandidate:
    """Matched mutant and wild-type MHC-I peptide candidate extracted around a mutation."""

    candidate_id: str
    mutation_id: str
    gene: str
    mut_peptide: str
    wt_peptide: str
    n_flank: str
    c_flank: str
    wt_n_flank: str
    wt_c_flank: str
    length: int
    mut_pos_in_peptide: int
    ccf: float
    tpm: float
    is_driver: bool = False


@dataclass(frozen=True)
class ProcessingScore:
    """Proteasomal cleavage and TAP1/TAP2 transport efficiency metrics."""

    p_cleave_n: float
    p_cleave_c: float
    p_internal_survive: float
    p_cleave_total: float
    tap_dg_kcal: float
    p_tap: float
    p_processing: float
    ifn_gamma_ratio: float


@dataclass(frozen=True)
class BindingPrediction:
    """Thermodynamic MHC Class I binding affinity prediction."""

    peptide: str
    allele: str
    delta_g_kcal: float
    kd_nm: float
    percentile_rank: float
    binding_prob: float
    binder_class: str  # "strong_binder", "weak_binder", or "non_binder"
    smm_dg_kcal: float
    neural_dg_kcal: float


@dataclass
class DeconvolutionResult:
    """Collapsed-Gibbs immunopeptidome motif deconvolution output."""

    peptides: list[str]
    alleles: list[str]
    assignments: list[int]  # 0..K-1 allele index, or K for contaminant/trash
    posteriors: np.ndarray  # shape (N, K+1)
    log_likelihood_trace: list[float]
    information_content_bits: dict[str, list[float]]
    pwms: dict[str, np.ndarray]  # shape (motif_len, 20)
    mean_posterior_entropy: float
    cluster_sizes: dict[str, int]
    purity_ari: float | None = None


@dataclass(frozen=True)
class ContactAnalysis:
    """TCR CDR3beta-pMHC contact thermodynamics and immunogenicity decomposition."""

    peptide: str
    cdr3_aa: str
    best_offset: int
    dg_mj_kbt: float
    dg_electrostatic_kcal: float
    dg_hydrophobic_kcal: float
    entropy_penalty_kcal: float
    dg_total_kcal: float
    contact_matrix: np.ndarray  # shape (len(cdr3_aa), len(exposed_pep))
    foreignness: float
    self_similarity: float
    closest_foreign_source: str
    closest_self_gene: str


@dataclass(frozen=True)
class NeoantigenScore:
    """Integrated clone-weighted neoantigen presentation and immunogenicity score."""

    candidate: PeptideCandidate
    best_allele: str
    mut_processing: ProcessingScore
    wt_processing: ProcessingScore
    mut_binding: BindingPrediction
    wt_binding: BindingPrediction
    dai_log2: float  # Differential agretopicity index log2(Kd_wt / Kd_mut)
    contact: ContactAnalysis
    luksza_fitness: float
    priority_score: float
    rank: int = 0
    best_cdr3: str = ""
    presentation_prob: float = 0.0
    allele_affinities: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DoseEvent:
    """Scheduled therapeutic administration event."""

    day: float
    kind: str  # "vaccine" or "anti_pd1"
    amount: float  # normalized dose units


@dataclass(frozen=True)
class ImmunotherapyParams:
    """Biophysical parameters for coupled tumor-immune coevolution ODE/SDE/SSA."""

    r_sens: float = 0.095        # Sensitive tumor net growth rate (1/day)
    r_edit: float = 0.088        # Immune-edited low-antigen clone growth rate (1/day)
    r_escape: float = 0.082      # B2M/HLA-LOH escape clone growth rate (1/day)
    carrying_cap: float = 1.0e9  # Tumor carrying capacity (cells)
    kill_sens: float = 1.8e-7    # CTL killing rate on sensitive clone (1/(cell*day))
    kill_edit: float = 4.5e-8    # CTL killing rate on edited clone (1/(cell*day))
    kill_escape: float = 1.5e-9  # Residual NK/bystander kill on B2M-loss clone
    ctl_prime: float = 2.4e4     # Baseline DC cross-priming CTL influx (cells/day)
    ctl_prolif: float = 0.34     # Antigen-driven CTL expansion rate (1/day)
    ctl_death: float = 0.09      # CTL turnover rate (1/day)
    k_antigen: float = 2.5e7     # Half-saturation antigen burden (cells)
    treg_recruit: float = 0.045  # Tumor-driven Treg recruitment rate (1/day)
    treg_death: float = 0.11     # Treg turnover rate (1/day)
    treg_suppress: float = 2.8e-6  # Treg suppression strength on CTL killing (1/cell)
    pd1_induce: float = 0.18     # Checkpoint exhaustion induction rate (1/day)
    pd1_decay: float = 0.08      # Exhaustion recovery rate (1/day)
    pd1_suppress: float = 1.65   # Exhaustion damping coefficient
    cpi_block_k50: float = 0.35  # Anti-PD-1 half-maximal blockade concentration
    cpi_clear: float = 0.055     # Anti-PD-1 clearance rate (1/day, t1/2 ~12.6 d)
    vax_clear: float = 0.24      # mRNA vaccine antigen decay rate (1/day)
    vax_prime_gain: float = 3.8  # Vaccine priming multiplier
    edit_mutation_rate: float = 1.5e-4   # Conversion sens -> edited per day
    escape_mutation_rate: float = 2.5e-5  # Conversion sens/edit -> B2M-loss per day
    dc_transfer: float = 0.40    # Antigen presentation decay/turnover (1/day)


@dataclass
class TrajectoryResult:
    """Output trajectory from adaptive ODE or stochastic SDE simulation."""

    times: np.ndarray
    states: np.ndarray  # shape (n_steps, 8): [Ts, Te, Tb, E, R, D, X, V_vax, C_cpi] -> 9 cols
    state_names: tuple[str, ...]
    solver: str
    step_rejections: int
    n_evaluations: int
    nadir_total_tumor: float
    nadir_day: float
    final_tumor: float
    escape_fraction_final: float
    max_eigenvalue_real: float
    stability_regime: str
    conservation_max_drift: float


@dataclass
class GillespieTrajectory:
    """Exact discrete stochastic jump trajectory for small-population escape."""

    times: np.ndarray
    states: np.ndarray  # columns: [Ts, Te, Tb, E]
    n_events: int
    extinct: bool
    escape_fixed: bool
    extinction_time: float | None


@dataclass(frozen=True)
class JunctionalRisk:
    """Potential off-target junctional binder spanning a linker between two epitopes."""

    left_epitope_id: str
    right_epitope_id: str
    linker: str
    peptide: str
    allele: str
    kd_nm: float
    risk_score: float


@dataclass
class VaccineCassette:
    """Optimized tandem-minigene mRNA neoantigen vaccine construct."""

    epitope_order: list[str]
    minigenes: list[str]
    linkers: list[str]
    protein_sequence: str
    mrna_sequence: str
    gc_content: float
    cai_score: float
    total_priority_score: float
    hla_coverage_entropy: float
    hla_allele_counts: dict[str, int]
    junctional_risks: list[JunctionalRisk]
    total_junction_risk: float
    unoptimized_junction_risk: float
    junction_reduction_pct: float
    warnings: list[str]


@dataclass(frozen=True)
class DifferentialAbundanceResult:
    """Pre- vs post-therapy clonotype differential expansion statistical test."""

    clonotype_id: str
    count_pre: int
    count_post: int
    freq_pre: float
    freq_post: float
    log2_fc: float
    fisher_p: float
    beta_binom_p: float
    q_value_bh: float
    expanded: bool


@dataclass
class SensitivityReport:
    """Global variance-based Sobol and Morris sensitivity analysis results."""

    parameter_names: list[str]
    sobol_s1: dict[str, float]
    sobol_st: dict[str, float]
    morris_mu_star: dict[str, float]
    morris_sigma: dict[str, float]
    baseline_output: float
    n_samples: int


@dataclass
class BenchmarkReport:
    """Comprehensive synthetic validation and numerical-verification report."""

    mhc_smm_roc_auc: float
    mhc_ensemble_roc_auc: float
    mhc_spearman_rho: float
    mhc_brier_score: float
    neural_grad_max_rel_err: float
    deconv_ari: float
    deconv_entropy_drop: float
    processing_roc_auc: float
    vdj_dp_exact_rel_err: float
    ode_convergence_order: float
    vaccine_junction_reduction_pct: float
    sensitivity_top_param: str
    invariants_passed: dict[str, bool]
    extra: dict[str, Any] = field(default_factory=dict)
