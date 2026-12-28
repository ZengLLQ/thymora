"""Tests for sequence biochemistry, translation, affine alignment, and TCRdist metrics."""

from __future__ import annotations

import numpy as np
import pytest

from thymora.alignment import (
    assign_vj_germline,
    cdr_loop_distance,
    needleman_wunsch_affine,
    pairwise_tcrdist_matrix,
    smith_waterman_affine,
    tcrdist,
)
from thymora.constants import BLOSUM62, TRBJ_GERMLINE, TRBV_GERMLINE
from thymora.sequences import (
    apply_missense_mutation,
    atchley_encode_peptide,
    build_minigene_27mer,
    codon_adaptation_index,
    extract_kmers,
    extract_mutation_candidates,
    gc_content,
    gravy_hydropathy,
    is_productive_cdr3_nt,
    isoelectric_point,
    max_homopolymer_run,
    molecular_weight_da,
    net_charge_at_ph,
    one_hot_encode_peptide,
    reverse_complement,
    reverse_translate_optimal,
    translate_dna,
)
from thymora.types import SomaticMutation, TCRRecord, ThymoraValidationError, validate_aa_sequence


def test_reverse_complement_and_translation() -> None:
    dna = "TGTGCCAGCAGCTTA"
    assert reverse_complement(reverse_complement(dna)) == dna
    aa = translate_dna(dna)
    assert aa == "CASSL"
    assert is_productive_cdr3_nt("TGTGCCAGCAGCTTAGGGACAGGGGGCTACGAGCAGTACTTC")
    assert not is_productive_cdr3_nt("TGTGCCTAAGCT")  # too short + stop


def test_validate_aa_rejects_invalid_chars() -> None:
    with pytest.raises(ThymoraValidationError):
        validate_aa_sequence("ACDEFX")


def test_physicochemical_profiles_and_pi_root() -> None:
    pep = "KRDEHFLVW"
    pi = isoelectric_point(pep)
    assert 0.0 < pi < 14.0
    assert abs(net_charge_at_ph(pep, pi)) < 5e-3
    assert net_charge_at_ph("KKKKK", 7.4) > 4.0
    assert net_charge_at_ph("DDDDD", 7.4) < -4.0
    assert gravy_hydropathy("IIIILLLLV") > gravy_hydropathy("RRKKDDEE")
    assert molecular_weight_da("GG") > 100.0
    assert one_hot_encode_peptide("GILGFVFTL").shape == (9 * 20,)
    assert atchley_encode_peptide("GILGFVFTL").shape == (9, 5)


def test_codon_optimization_and_kmers() -> None:
    prot = "GILGFVFTL"
    mrna = reverse_translate_optimal(prot)
    assert translate_dna(mrna) == prot
    assert 0.0 < gc_content(mrna) < 1.0
    assert pytest.approx(codon_adaptation_index(mrna), abs=1e-6) == 1.0
    assert extract_kmers("ABCDEF", 3) == ["ABC", "BCD", "CDE", "DEF"]
    assert max_homopolymer_run("ACGGGTTAAAA") == 4


def test_mutation_application_and_candidate_extraction() -> None:
    wt = "A" * 15 + "D" + "L" * 15
    mut = SomaticMutation("M1", "TP53", 15, "D", "F", wt, 0.9, 50.0, is_driver=True)
    mut_prot = apply_missense_mutation(mut)
    assert mut_prot[15] == "F"
    assert len(build_minigene_27mer(mut)) == 27
    cands = extract_mutation_candidates(mut, lengths=(9, 10))
    assert len(cands) == 9 + 10
    assert all(c.mut_peptide != c.wt_peptide for c in cands)
    assert all(c.mut_peptide[c.mut_pos_in_peptide] == "F" for c in cands)


def test_blosum62_symmetry_and_affine_alignments() -> None:
    assert np.allclose(BLOSUM62, BLOSUM62.T)
    nw_id = needleman_wunsch_affine("GILGFVFTL", "GILGFVFTL")
    assert nw_id.identities == 9
    assert nw_id.gaps == 0
    assert nw_id.score == sum(BLOSUM62[i, i] for i in [5, 7, 9, 5, 4, 17, 4, 16, 9])

    sw = smith_waterman_affine("AAAAAGILGFVFTLGGGG", "YYYYGILGFVFTLWWWW")
    assert sw.query_aligned == "GILGFVFTL"
    assert sw.target_aligned == "GILGFVFTL"
    assert sw.score > 40.0

    # Affine gap should prefer single 3-aa gap over three isolated 1-aa gaps
    nw_gap = needleman_wunsch_affine("ACDEFGHIKLMN", "ACDFGHIKLMN")
    assert nw_gap.gaps == 1


def test_vj_germline_assignment_recovers_template() -> None:
    v_name, v_nt, _, _, _ = TRBV_GERMLINE[3]
    j_name, j_nt, _ = TRBJ_GERMLINE[2]
    seq = v_nt + "GGGC" + j_nt
    pv, pj, _, _, score = assign_vj_germline(seq)
    assert pv == v_name
    assert pj == j_name
    assert score > 40.0


def test_tcrdist_metric_invariants(sample_repertoires: tuple[list[TCRRecord], list[TCRRecord]]) -> None:
    _, post = sample_repertoires
    subset = post[:10]
    mat = pairwise_tcrdist_matrix(subset)
    assert mat.shape == (10, 10)
    assert np.allclose(np.diag(mat), 0.0)
    assert np.allclose(mat, mat.T)
    assert np.all(mat >= 0.0)
    assert tcrdist(subset[0], subset[0]) == 0.0
    assert cdr_loop_distance("CASSLAPF", "CASSLLAPF") > 0.0
