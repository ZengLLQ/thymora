"""Tests for antigen processing, neural backprop, SMM/MHC binding, and Gibbs deconvolution."""

from __future__ import annotations

import numpy as np
import pytest

from thymora.calibration import generate_synthetic_immunopeptidome
from thymora.mhc_binding import (
    MHCBindingPredictor,
    SMMModel,
    adjusted_rand_index,
    canonicalize_to_9mer,
    delta_g_to_kd_nm,
    gibbs_deconvolve_immunopeptidome,
    kd_nm_to_delta_g,
    sample_allele_peptides,
)
from thymora.neural import BilinearAffinityNet, gelu, gelu_grad, verify_gradients
from thymora.processing import (
    cleavage_probability,
    differential_agretopicity_index,
    score_antigen_processing,
    tap_binding_free_energy,
)


def test_proteasome_20s_vs_i20s_and_tap_ordering() -> None:
    # Acidic P1 (D/E) is disfavored by immunoproteasome relative to constitutive 20S
    p_20s_asp = cleavage_probability("AAD", "ALA", ifn_gamma_ratio=0.0)
    p_i20s_asp = cleavage_probability("AAD", "ALA", ifn_gamma_ratio=1.0)
    assert p_i20s_asp < p_20s_asp

    # Aromatic/hydrophobic P1 (F/L) is enhanced by immunoproteasome
    p_20s_phe = cleavage_probability("AAF", "ALA", ifn_gamma_ratio=0.0)
    p_i20s_phe = cleavage_probability("AAF", "ALA", ifn_gamma_ratio=1.0)
    assert p_i20s_phe > p_20s_phe

    # TAP prefers basic/hydrophobic N1-N3 and C-omega over acidic/Pro-P2 peptides
    assert tap_binding_free_energy("RFLAAAAL") < tap_binding_free_energy("DPDAAAAD")
    good = score_antigen_processing("RLAAAAAAF", "ALA", "ALA", ifn_gamma_ratio=0.8)
    bad = score_antigen_processing("DPAAAAAAD", "GGG", "PPP", ifn_gamma_ratio=0.8)
    assert good.p_processing > bad.p_processing
    assert 0.0 < good.p_internal_survive <= 1.0
    assert differential_agretopicity_index(50.0, 400.0) == pytest.approx(3.0, abs=1e-6)


def test_boltzmann_kd_delta_g_roundtrip() -> None:
    for kd in (1.5, 50.0, 500.0, 10_000.0):
        dg = kd_nm_to_delta_g(kd)
        assert delta_g_to_kd_nm(dg) == pytest.approx(kd, rel=1e-6)


def test_canonicalize_to_9mer_handles_lengths_8_to_11() -> None:
    assert len(canonicalize_to_9mer("GILGFVFT")) == 9
    assert canonicalize_to_9mer("GILGFVFTL") == "GILGFVFTL"
    assert len(canonicalize_to_9mer("ELAGIGILTV")) == 9
    assert len(canonicalize_to_9mer("YSEHPTFTSQY")) == 9


def test_gelu_and_bilinear_network_exact_gradients() -> None:
    x = np.linspace(-3.0, 3.0, 11)
    eps = 1e-6
    num = (gelu(x + eps) - gelu(x - eps)) / (2.0 * eps)
    assert np.allclose(gelu_grad(x), num, atol=1e-6)

    rng = np.random.default_rng(12)
    net = BilinearAffinityNet(10, 8, hidden_dim=6, embed_dim=4, seed=12)
    xp = rng.normal(0.0, 1.0, (5, 10))
    xh = rng.normal(0.0, 1.0, (5, 8))
    y = rng.normal(0.0, 1.0, 5)
    max_rel = verify_gradients(net, xp, xh, y, eps=1e-5, l2_reg=1e-3)
    assert max_rel < 1e-5


def test_smm_and_ensemble_mhc_binding_accuracy(shared_mhc_predictor: MHCBindingPredictor) -> None:
    # Canonical strong HLA-A*02:01 binder (P2=L, P9=V) vs double-acidic non-binder
    strong = shared_mhc_predictor.predict("NLVPMVATV", "HLA-A*02:01")
    weak_bad = shared_mhc_predictor.predict("NDVPMVATD", "HLA-A*02:01")
    assert strong.kd_nm < 120.0
    assert weak_bad.kd_nm > 1000.0
    assert strong.delta_g_kcal < weak_bad.delta_g_kcal
    assert strong.binding_prob > weak_bad.binding_prob

    # Direct SMM fit reduces MAE on held-out allele peptides
    rng = np.random.default_rng(5)
    peps, y = sample_allele_peptides("HLA-B*07:02", 120, rng=rng)
    smm = SMMModel("HLA-B*07:02", l2_lambda=2.0)
    smm.fit(peps[:90], y[:90])
    preds = np.array([smm.predict_dg(p) for p in peps[90:]])
    corr = float(np.corrcoef(preds, y[90:])[0, 1])
    assert corr > 0.85


def test_gibbs_immunopeptidome_deconvolution_recovers_motifs() -> None:
    alleles = ["HLA-A*02:01", "HLA-A*01:01", "HLA-A*03:01", "HLA-B*07:02"]
    peps, true_lbls, al = generate_synthetic_immunopeptidome(
        alleles, n_peptides=120, contaminant_fraction=0.10, seed=42
    )
    res = gibbs_deconvolve_immunopeptidome(
        peps, al, n_iterations=50, burn_in=20, true_labels=true_lbls, seed=42
    )
    assert res.posteriors.shape == (len(peps), len(al) + 1)
    assert np.allclose(res.posteriors.sum(axis=1), 1.0, atol=1e-6)
    assert res.purity_ari is not None and res.purity_ari >= 0.45
    assert adjusted_rand_index([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(1.0)
    # Anchor P2/P9 information content must exceed random uniform baseline
    ic_a02 = res.information_content_bits["HLA-A*02:01"]
    assert ic_a02[1] > 0.6 or ic_a02[8] > 0.6
