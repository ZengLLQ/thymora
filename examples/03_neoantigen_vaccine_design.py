"""Example 3: Full somatic missense-to-mRNA neoantigen vaccine cassette optimization."""

from __future__ import annotations

from thymora.calibration import DEFAULT_PATIENT_ALLELES, generate_synthetic_mutations
from thymora.mhc_binding import MHCBindingPredictor
from thymora.neural import BilinearAffinityNet, verify_gradients
from thymora.recognition import prioritize_neoantigens
from thymora.vaccine import optimize_vaccine_cassette
from thymora.viz import render_heatmap, render_horizontal_bars, render_vaccine_cassette_map
import numpy as np


def main() -> None:
    alleles = list(DEFAULT_PATIENT_ALLELES[:6])
    rng = np.random.default_rng(19)
    net_check = BilinearAffinityNet(8, 6, hidden_dim=5, embed_dim=4, seed=19)
    grad_err = verify_gradients(
        net_check, rng.normal(size=(3, 8)), rng.normal(size=(3, 6)), rng.normal(size=3)
    )

    mhc = MHCBindingPredictor(alleles=alleles, seed=19, train_samples_per_allele=160, neural_epochs=20)
    mutations = generate_synthetic_mutations(n_mutations=18, patient_alleles=alleles, seed=19)
    ranked = prioritize_neoantigens(mutations, alleles, predictor=mhc)
    cassette = optimize_vaccine_cassette(
        ranked, mutations, alleles, predictor=mhc, n_epitopes=6, sa_steps=140, seed=19
    )

    print("=== Thymora Example 3: Neoantigen Prioritization & mRNA Vaccine Design ===")
    print(f"Neural backprop max relative gradient error: {grad_err:.2e}")
    print(f"Mutations scored: {len(mutations)} | Ranked lead epitopes: {len(ranked)}")
    print("")
    bars = [(f"{s.candidate.gene}:{s.candidate.mut_peptide}", s.priority_score) for s in ranked[:8]]
    print(render_horizontal_bars(bars, title="Top 8 Neoantigen Priority Scores (Luksza Fitness)"))

    lead = ranked[0]
    print(
        f"\nLead Epitope: {lead.candidate.gene} {lead.candidate.mut_peptide} "
        f"(WT: {lead.candidate.wt_peptide})"
    )
    print(f"  Allele={lead.best_allele} | Kd_mut={lead.mut_binding.kd_nm:.1f} nM | "
          f"Kd_wt={lead.wt_binding.kd_nm:.1f} nM | DAI={lead.dai_log2:+.2f}")
    print(
        f"  P_proc={lead.mut_processing.p_processing:.3f} | "
        f"TAP dG={lead.mut_processing.tap_dg_kcal:.2f} kcal/mol | "
        f"Foreignness={lead.contact.foreignness:.3f} ({lead.contact.closest_foreign_source})"
    )
    print("")
    print(render_heatmap(
        lead.contact.contact_matrix,
        [f"T{i + 1}" for i in range(lead.contact.contact_matrix.shape[0])],
        [f"P{j + 1}" for j in range(lead.contact.contact_matrix.shape[1])],
        title=f"TCR-pMHC Contact Energy (dG={lead.contact.dg_total_kcal:.2f} kcal/mol)",
        invert=True,
    ))
    print("")
    print(render_vaccine_cassette_map(cassette))
    print(f"HLA allele distribution: {cassette.hla_allele_counts}")
    if cassette.warnings:
        print("Manufacturing warnings:", "; ".join(cassette.warnings))


if __name__ == "__main__":
    main()
