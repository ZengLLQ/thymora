"""Tests for FASTA/AIRR/CSV/JSON I/O round-trips and strict 7-bit ASCII visualization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from thymora.calibration import generate_affinity_maturation_lineage
from thymora.dynamics import default_combination_regimen, solve_tumor_immune_ode
from thymora.io_formats import (
    is_biopython_available,
    read_airr_tsv,
    read_fasta,
    read_json_report,
    read_mutations_csv,
    to_biopython_seqrecord,
    write_airr_tsv,
    write_fasta,
    write_json_report,
    write_mutations_csv,
)
from thymora.lineage import build_clonal_lineage_tree
from thymora.mhc_binding import MHCBindingPredictor, build_allele_prior_pssm, pwm_information_content
from thymora.recognition import prioritize_neoantigens
from thymora.types import SomaticMutation, TCRRecord
from thymora.vaccine import optimize_vaccine_cassette
from thymora.viz import (
    assert_ascii_only,
    render_heatmap,
    render_horizontal_bars,
    render_lineage_tree,
    render_motif_logo,
    render_roc_curve,
    render_trajectory_plot,
    render_vaccine_cassette_map,
)


def test_fasta_airr_csv_and_json_roundtrips(
    tmp_path: Path,
    sample_repertoires: tuple[list[TCRRecord], list[TCRRecord]],
    sample_mutations: list[SomaticMutation],
) -> None:
    fa_path = write_fasta([("SEQ1", "GILGFVFTL" * 10), ("SEQ2", "NLVPMVATV")], tmp_path / "test.fasta")
    fa_back = read_fasta(fa_path)
    assert fa_back == [("SEQ1", "GILGFVFTL" * 10), ("SEQ2", "NLVPMVATV")]

    _, post = sample_repertoires
    tsv_path = write_airr_tsv(post[:5], tmp_path / "rep.tsv")
    rep_back = read_airr_tsv(tsv_path)
    assert len(rep_back) == 5
    assert rep_back[0].cdr3_aa == post[0].cdr3_aa
    assert rep_back[0].count == post[0].count

    csv_path = write_mutations_csv(sample_mutations[:4], tmp_path / "muts.csv")
    muts_back = read_mutations_csv(csv_path)
    assert len(muts_back) == 4
    assert muts_back[0].mutation_id == sample_mutations[0].mutation_id
    assert muts_back[0].wt_protein == sample_mutations[0].wt_protein

    j_path = write_json_report({"a": 1, "b": [2.5, 3.0]}, tmp_path / "rep.json")
    assert read_json_report(j_path) == {"a": 1, "b": [2.5, 3.0]}

    if not is_biopython_available():
        with pytest.raises(ImportError):
            to_biopython_seqrecord("S1", "ACDEF")


def test_all_visualizers_emit_strict_7bit_ascii(
    sample_mutations: list[SomaticMutation],
    test_alleles: list[str],
    shared_mhc_predictor: MHCBindingPredictor,
) -> None:
    bars = render_horizontal_bars([("A", 1.2), ("B", 0.5)], title="Bars")
    pwm = build_allele_prior_pssm("HLA-A*02:01")
    logo = render_motif_logo("HLA-A*02:01", pwm, pwm_information_content(pwm))
    heat = render_heatmap(np.array([[-1.2, 0.4], [0.2, -2.1]]), ["R1", "R2"], ["C1", "C2"], invert=True)
    gl, members = generate_affinity_maturation_lineage(seed=42)
    tree = render_lineage_tree(build_clonal_lineage_tree(gl, members))
    traj = render_trajectory_plot(solve_tumor_immune_ode(t_end=40.0, doses=default_combination_regimen()))
    roc = render_roc_curve(np.linspace(0, 1, 10), np.linspace(0, 1, 10) ** 0.5, 0.85)
    ranked = prioritize_neoantigens(sample_mutations[:6], test_alleles, predictor=shared_mhc_predictor)
    cass = optimize_vaccine_cassette(
        ranked, sample_mutations[:6], test_alleles, predictor=shared_mhc_predictor, n_epitopes=4, sa_steps=20
    )
    vax = render_vaccine_cassette_map(cass)

    for block in (bars, logo, heat, tree, traj, roc, vax):
        assert len(block) > 10
        assert_ascii_only(block)
        assert all(ord(ch) < 128 for ch in block)

    with pytest.raises(ValueError):
        assert_ascii_only("bad unicode: \u2502")
