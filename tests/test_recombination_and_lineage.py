"""Tests for exact V(D)J P_gen DP, diversity invariants, lineage trees, and BASELINe selection."""

from __future__ import annotations

import numpy as np
import pytest

from thymora.calibration import _brute_force_short_pgen, generate_affinity_maturation_lineage
from thymora.constants import TRBD_GERMLINE, TRBJ_GERMLINE, TRBV_GERMLINE
from thymora.lineage import (
    baseline_selection_posterior,
    build_clonal_lineage_tree,
    cluster_clonotypes,
    edmonds_arborescence,
    neighbor_joining_tree,
    shm_hotspot_enrichment,
)
from thymora.recombination import (
    VDJModel,
    compute_diversity_metrics,
    jaccard_overlap,
    morisita_horn_overlap,
    vj_usage_matrix,
)
from thymora.types import TCRRecord


def test_vdj_exact_dp_matches_brute_force_enumeration() -> None:
    tiny = VDJModel(
        v_genes=TRBV_GERMLINE[:2],
        d_genes=TRBD_GERMLINE[:1],
        j_genes=TRBJ_GERMLINE[:2],
        del_v_probs=np.array([0.4, 0.35, 0.25]),
        del_d5_probs=np.array([0.5, 0.5]),
        del_d3_probs=np.array([0.5, 0.5]),
        del_j_probs=np.array([0.4, 0.35, 0.25]),
        ins_vd_probs=np.array([0.45, 0.35, 0.20]),
        ins_dj_probs=np.array([0.45, 0.35, 0.20]),
    )
    rng = np.random.default_rng(101)
    checked = 0
    for _ in range(8):
        ev = tiny.sample_event(rng, productive_only=False)
        p_dp = tiny.pgen_nucleotide_exact(ev.cdr3_nt)
        p_bf = _brute_force_short_pgen(tiny, ev.cdr3_nt)
        assert p_bf > 0.0
        assert p_dp == pytest.approx(p_bf, rel=1e-10)
        checked += 1
    assert checked == 8


def test_vdj_amino_acid_pgen_dominates_nucleotide_pgen() -> None:
    tiny = VDJModel(
        v_genes=TRBV_GERMLINE[:1],
        d_genes=TRBD_GERMLINE[:1],
        j_genes=TRBJ_GERMLINE[:1],
        del_v_probs=np.array([0.5, 0.5]),
        del_d5_probs=np.array([0.5, 0.5]),
        del_d3_probs=np.array([0.5, 0.5]),
        del_j_probs=np.array([0.5, 0.5]),
        ins_vd_probs=np.array([0.5, 0.3, 0.2]),
        ins_dj_probs=np.array([0.5, 0.3, 0.2]),
    )
    rng = np.random.default_rng(7)
    ev = tiny.sample_event(rng, productive_only=True)
    p_nt = tiny.pgen_nucleotide_exact(ev.cdr3_nt, v_gene=ev.v_gene, j_gene=ev.j_gene)
    p_aa = tiny.pgen_amino_acid_exact(ev.cdr3_aa, v_gene=ev.v_gene, j_gene=ev.j_gene)
    assert p_nt > 0.0
    assert p_aa >= p_nt * (1.0 - 1e-9)


def test_diversity_hill_monotonicity_and_overlap_bounds(
    sample_repertoires: tuple[list[TCRRecord], list[TCRRecord]]
) -> None:
    pre, post = sample_repertoires
    d = compute_diversity_metrics(post)
    h = d.hill_numbers
    assert h["q=0"] >= h["q=0.5"] - 1e-9
    assert h["q=0.5"] >= h["q=1"] - 1e-9
    assert h["q=1"] >= h["q=2"] - 1e-9
    assert h["q=2"] >= h["q=inf"] - 1e-9
    assert 0.0 <= d.pielou_evenness <= 1.0
    assert d.chao1_richness >= d.n_clonotypes
    assert 0.0 <= morisita_horn_overlap(pre, post) <= 1.0
    assert morisita_horn_overlap(pre, pre) == pytest.approx(1.0, abs=1e-9)
    assert jaccard_overlap(pre, pre) == pytest.approx(1.0, abs=1e-9)

    v_lbls, j_lbls, mat = vj_usage_matrix(post)
    assert mat.shape == (len(v_lbls), len(j_lbls))
    assert mat.sum() == pytest.approx(1.0, abs=1e-9)


def test_edmonds_arborescence_resolves_cycle_optimally() -> None:
    nodes = ["R", "A", "B", "C"]
    edges = {
        ("R", "A"): 10.0,
        ("R", "B"): 12.0,
        ("A", "B"): 1.0,
        ("B", "C"): 1.0,
        ("C", "A"): 1.0,  # forms A->B->C->A cycle
    }
    parents = edmonds_arborescence(nodes, edges, "R")
    assert set(parents.keys()) == {"A", "B", "C"}
    total_cost = sum(edges[(u, v)] for v, u in parents.items())
    assert total_cost == pytest.approx(12.0)


def test_neighbor_joining_and_clonal_clustering(
    sample_repertoires: tuple[list[TCRRecord], list[TCRRecord]]
) -> None:
    _, post = sample_repertoires
    clusters = cluster_clonotypes(post, radius=30.0)
    assert sum(len(c) for c in clusters) == len(post)
    dmat = np.array([
        [0.0, 2.0, 5.0, 6.0],
        [2.0, 0.0, 5.0, 6.0],
        [5.0, 5.0, 0.0, 3.0],
        [6.0, 6.0, 3.0, 0.0],
    ])
    adj, root = neighbor_joining_tree(["A", "B", "C", "D"], dmat)
    assert root in adj
    assert len(adj) == 6  # 4 leaves + 2 internal nodes


def test_lineage_tree_shm_and_baseline_selection() -> None:
    gl, members = generate_affinity_maturation_lineage(seed=42)
    tree = build_clonal_lineage_tree(gl, members)
    assert tree.root_id == "GERMLINE"
    assert tree.total_branch_length >= 0.0
    assert tree.parsimony_cost >= 0
    assert tree.shm_hotspot_ratio > 0.0

    # Strongly elevated replacement counts call positive selection
    sig_pos, lo_pos, _, call_pos = baseline_selection_posterior(28, 2, 0.65)
    assert sig_pos > 0.5 and lo_pos > 0.0 and call_pos == "positive_selection"

    # Strongly elevated silent counts call purifying selection
    sig_neg, _, hi_neg, call_neg = baseline_selection_posterior(3, 25, 0.72)
    assert sig_neg < -0.5 and hi_neg < 0.0 and call_neg == "purifying_selection"

    # Hotspot mutator produces ratio > 1
    mut_seq = list("AAGCTTTTGGCTAAA")
    mut_seq[2] = "T"  # mutates inside AGCT hotspot
    ratio = shm_hotspot_enrichment("AAGCTTTTGGCTAAA", ["".join(mut_seq)])
    assert ratio > 1.0
