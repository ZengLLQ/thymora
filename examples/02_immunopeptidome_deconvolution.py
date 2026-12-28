"""Example 2: Collapsed-Gibbs unsupervised HLA-I immunopeptidome motif deconvolution."""

from __future__ import annotations

from thymora.calibration import DEFAULT_PATIENT_ALLELES, generate_synthetic_immunopeptidome
from thymora.mhc_binding import gibbs_deconvolve_immunopeptidome
from thymora.viz import render_horizontal_bars, render_motif_logo


def main() -> None:
    alleles = list(DEFAULT_PATIENT_ALLELES[:4])
    peptides, true_labels, _ = generate_synthetic_immunopeptidome(
        alleles, n_peptides=140, contaminant_fraction=0.12, seed=11
    )
    res = gibbs_deconvolve_immunopeptidome(
        peptides,
        alleles,
        n_iterations=65,
        burn_in=25,
        true_labels=true_labels,
        seed=11,
    )

    print("=== Thymora Example 2: HLA-I Immunopeptidome Deconvolution ===")
    print(f"Peptides deconvolved : {len(peptides)}")
    print(f"Alleles              : {', '.join(alleles)}")
    print(f"Purity ARI           : {res.purity_ari:.4f}")
    print(f"Mean posterior H     : {res.mean_posterior_entropy:.3f} bits")
    print(f"LL start -> end      : {res.log_likelihood_trace[0]:.1f} -> {res.log_likelihood_trace[-1]:.1f}")

    items = [(k, float(v)) for k, v in res.cluster_sizes.items()]
    print("")
    print(render_horizontal_bars(items, title="Recovered Cluster Sizes", value_fmt="{:.0f}"))

    for allele in alleles[:2]:
        print("")
        print(render_motif_logo(allele, res.pwms[allele], res.information_content_bits[allele]))


if __name__ == "__main__":
    main()
