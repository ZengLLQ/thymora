"""Tests for TCR-pMHC contact thermodynamics, foreignness, neoantigen ranking, and vaccine SA."""

from __future__ import annotations

import numpy as np

from thymora.constants import MIYAZAWA_JERNIGAN
from thymora.mhc_binding import MHCBindingPredictor
from thymora.recognition import (
    compute_foreignness_score,
    compute_self_similarity,
    debye_huckel_energy_kcal,
    luksza_neoantigen_fitness,
    prioritize_neoantigens,
    score_tcr_pmhc_contact,
)
from thymora.types import SomaticMutation
from thymora.vaccine import optimize_vaccine_cassette, scan_junction_risks, select_vaccine_epitopes


def test_miyazawa_jernigan_symmetry_and_debye_huckel_physics() -> None:
    assert np.allclose(MIYAZAWA_JERNIGAN, MIYAZAWA_JERNIGAN.T)
    # Opposite charges attract (< 0); like charges repel (> 0) and decay with distance
    u_attr = debye_huckel_energy_kcal(1.0, -1.0, 0.55)
    u_rep_near = debye_huckel_energy_kcal(1.0, 1.0, 0.55)
    u_rep_far = debye_huckel_energy_kcal(1.0, 1.0, 1.25)
    assert u_attr < 0.0
    assert u_rep_near > u_rep_far > 0.0
    assert u_attr == -u_rep_near


def test_tcr_contact_threading_and_foreignness_discrimination() -> None:
    c = score_tcr_pmhc_contact("GILGFVFTL", "CASSIRSSYEQYF")
    assert c.contact_matrix.shape[0] > 0 and c.contact_matrix.shape[1] > 0
    assert np.isfinite(c.dg_total_kcal)
    assert c.entropy_penalty_kcal > 0.0

    # Exact known viral epitope scores much higher foreignness than random self peptide
    r_viral, src = compute_foreignness_score("GILGFVFTL")
    r_self, _ = compute_foreignness_score("QQQPPPGGE")
    assert r_viral > 0.85 and src == "Influenza-M1"
    assert r_viral > r_self

    sim_self, gene = compute_self_similarity("ALGGLLAAV")
    assert sim_self > 0.95 and gene == "ACTB"


def test_luksza_fitness_monotonicity_and_ranking(
    sample_mutations: list[SomaticMutation],
    test_alleles: list[str],
    shared_mhc_predictor: MHCBindingPredictor,
) -> None:
    f_high = luksza_neoantigen_fitness(
        ccf=0.95, tpm=100.0, p_processing=0.8, kd_mut_nm=15.0, kd_wt_nm=1500.0,
        foreignness=0.9, self_similarity=0.1, tcr_dg_kcal=-2.5,
    )
    f_low = luksza_neoantigen_fitness(
        ccf=0.15, tpm=2.0, p_processing=0.2, kd_mut_nm=1500.0, kd_wt_nm=1500.0,
        foreignness=0.1, self_similarity=0.9, tcr_dg_kcal=1.5,
    )
    assert f_high > f_low * 5.0

    ranked = prioritize_neoantigens(sample_mutations, test_alleles, predictor=shared_mhc_predictor)
    assert len(ranked) == len(sample_mutations)
    scores = [s.priority_score for s in ranked]
    assert scores == sorted(scores, reverse=True)
    assert [s.rank for s in ranked] == list(range(1, len(ranked) + 1))


def test_vaccine_selection_junction_scan_and_optimization(
    sample_mutations: list[SomaticMutation],
    test_alleles: list[str],
    shared_mhc_predictor: MHCBindingPredictor,
) -> None:
    ranked = prioritize_neoantigens(sample_mutations, test_alleles, predictor=shared_mhc_predictor)
    selected = select_vaccine_epitopes(ranked, test_alleles, n_epitopes=6)
    assert len(selected) == 6

    risks, total = scan_junction_risks(
        "E1", "AAAAAAAAAALV", "E2", "VVVVVAAAAAAA", "", test_alleles, shared_mhc_predictor
    )
    assert total >= 0.0
    assert all(r.kd_nm < 500.0 for r in risks)

    cassette = optimize_vaccine_cassette(
        ranked, sample_mutations, test_alleles, predictor=shared_mhc_predictor,
        n_epitopes=6, sa_steps=90, seed=42,
    )
    assert len(cassette.epitope_order) == 6
    assert len(cassette.linkers) == 5
    assert len(cassette.mrna_sequence) == 3 * len(cassette.protein_sequence)
    assert 0.0 < cassette.gc_content < 1.0
    assert 0.99 <= cassette.cai_score <= 1.0
    assert cassette.total_junction_risk <= cassette.unoptimized_junction_risk + 1e-9
    assert 0.0 <= cassette.hla_coverage_entropy <= 1.01
