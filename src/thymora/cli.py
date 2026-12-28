"""Command-line interface for Thymora (``thymora`` / ``python -m thymora.cli``).

Subcommands
-----------
- ``demo``       : Run complete synthetic patient immunogenomics & vaccine pipeline
- ``repertoire`` : V(D)J P_gen, diversity spectrum, clonal lineage, and FDR expansion
- ``deconvolve`` : Collapsed-Gibbs immunopeptidome motif deconvolution into HLA alleles
- ``prioritize`` : Proteasome + TAP + MHC + TCR contact neoantigen prioritization
- ``vaccine``    : Simulated-annealing tandem-minigene mRNA cassette design
- ``simulate``   : Coupled tumor-immune ODE/SDE/Gillespie immunotherapy simulation
- ``benchmark``  : Full numerical, statistical, gradient, and conservation validation
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Any

from .calibration import (
    DEFAULT_PATIENT_ALLELES,
    generate_affinity_maturation_lineage,
    generate_pre_post_repertoires,
    generate_synthetic_immunopeptidome,
    generate_synthetic_mutations,
    run_benchmark_suite,
)
from .dynamics import (
    ImmunotherapyParams,
    default_combination_regimen,
    simulate_gillespie_escape,
    solve_tumor_immune_ode,
    solve_tumor_immune_sde,
)
from .io_formats import read_airr_tsv, read_mutations_csv, write_json_report
from .lineage import build_clonal_lineage_tree, cluster_clonotypes
from .mhc_binding import MHCBindingPredictor, gibbs_deconvolve_immunopeptidome
from .recognition import prioritize_neoantigens
from .recombination import compute_diversity_metrics, morisita_horn_overlap, vj_usage_matrix
from .reporting import format_benchmark_report, run_patient_pipeline
from .statistics import differential_clonal_abundance
from .vaccine import optimize_vaccine_cassette
from .viz import (
    render_heatmap,
    render_horizontal_bars,
    render_lineage_tree,
    render_motif_logo,
    render_trajectory_plot,
    render_vaccine_cassette_map,
)


def _cmd_demo(args: argparse.Namespace) -> dict[str, Any]:
    res = run_patient_pipeline(
        patient_id=args.patient_id,
        n_mutations=args.n_mutations,
        n_clonotypes=args.n_clones,
        n_epitopes=args.n_epitopes,
        seed=args.seed,
        quick=args.quick,
    )
    if not args.no_ascii:
        print(res["ascii_report"])
    return dict(res["summary"])


def _cmd_repertoire(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_tsv:
        pre = read_airr_tsv(args.input_tsv)
        post = pre
    else:
        pre, post = generate_pre_post_repertoires(n_clonotypes=args.n_clones, seed=args.seed)
    div_pre = compute_diversity_metrics(pre)
    div_post = compute_diversity_metrics(post)
    clusters = cluster_clonotypes(post, radius=args.radius)
    diff = differential_clonal_abundance(pre, post)
    overlap = morisita_horn_overlap(pre, post)
    gl, members = generate_affinity_maturation_lineage(seed=args.seed)
    lineage = build_clonal_lineage_tree(gl, members)

    if not args.no_ascii:
        print(
            f"Repertoire Analysis | pre={div_pre.n_clonotypes} clones "
            f"| post={div_post.n_clonotypes} clones"
        )
        print(f"Shannon (post)={div_post.shannon_entropy_bits:.3f} bits | Clonality={div_post.clonality:.3f} "
              f"| Chao1={div_post.chao1_richness:.1f} | Morisita-Horn={overlap:.3f}")
        print(f"Clusters (TCRdist<={args.radius:.0f}): {len(clusters)} | "
              f"Expanded clones (FDR<=0.05): {sum(1 for d in diff if d.expanded)}")
        v_lbls, j_lbls, mat = vj_usage_matrix(post)
        print("")
        print(render_heatmap(
            mat[:8, :8],
            [v.replace("TRBV", "V").replace("*01", "") for v in v_lbls[:8]],
            [j.replace("TRBJ", "J").replace("*01", "") for j in j_lbls[:8]],
            title="V-J Usage Matrix (top 8x8)",
        ))
        print("")
        print(render_lineage_tree(lineage))

    return {
        "diversity_pre": asdict(div_pre),
        "diversity_post": asdict(div_post),
        "morisita_horn_overlap": overlap,
        "n_clusters": len(clusters),
        "n_expanded": sum(1 for d in diff if d.expanded),
        "lineage_selection_call": lineage.selection_call,
        "baseline_sigma_map": lineage.baseline_sigma_map,
    }


def _cmd_deconvolve(args: argparse.Namespace) -> dict[str, Any]:
    alleles = [a.strip() for a in args.alleles.split(",") if a.strip()]
    peptides, true_lbls, al = generate_synthetic_immunopeptidome(
        alleles, n_peptides=args.n_peptides, seed=args.seed
    )
    res = gibbs_deconvolve_immunopeptidome(
        peptides, al, n_iterations=args.iterations, burn_in=max(5, args.iterations // 3),
        true_labels=true_lbls, seed=args.seed,
    )
    if not args.no_ascii:
        print(f"Collapsed-Gibbs Deconvolution | N={len(peptides)} | K={len(al)} alleles + trash")
        print(
            f"ARI={res.purity_ari or 0.0:.4f} "
            f"| mean_posterior_entropy={res.mean_posterior_entropy:.3f} bits"
        )
        print(f"Cluster sizes: {res.cluster_sizes}")
        for allele in al[:2]:
            print("")
            print(render_motif_logo(allele, res.pwms[allele], res.information_content_bits[allele]))

    return {
        "alleles": al,
        "n_peptides": len(peptides),
        "purity_ari": res.purity_ari,
        "mean_posterior_entropy": res.mean_posterior_entropy,
        "cluster_sizes": res.cluster_sizes,
    }


def _cmd_prioritize(args: argparse.Namespace) -> dict[str, Any]:
    alleles = [a.strip() for a in args.alleles.split(",") if a.strip()]
    if args.input_csv:
        muts = read_mutations_csv(args.input_csv)
    else:
        muts = generate_synthetic_mutations(args.n_mutations, patient_alleles=alleles, seed=args.seed)
    mhc = MHCBindingPredictor(alleles=alleles, seed=args.seed, train_samples_per_allele=150, neural_epochs=18)
    ranked = prioritize_neoantigens(muts, alleles, predictor=mhc, ifn_gamma_ratio=args.ifn_gamma)

    if not args.no_ascii:
        bars = [(f"{s.candidate.gene}:{s.candidate.mut_peptide}", s.priority_score) for s in ranked[:10]]
        print(render_horizontal_bars(bars, title="Top 10 Ranked Neoantigen Candidates"))
        print("")
        print("Rank  Gene     Peptide     Allele       Kd(nM)    DAI   P_proc  Foreign  Score")
        print("-" * 79)
        for s in ranked[:10]:
            print(
                f"{s.rank:>4d}  {s.candidate.gene:<7s}  {s.candidate.mut_peptide:<10s}  "
                f"{s.best_allele:<11s}  {s.mut_binding.kd_nm:>7.1f}  {s.dai_log2:>+5.2f}  "
                f"{s.mut_processing.p_processing:>6.3f}  {s.contact.foreignness:>7.3f}  "
                f"{s.priority_score:>6.2f}"
            )

    return {
        "alleles": alleles,
        "n_candidates": len(ranked),
        "top_candidates": [
            {
                "rank": s.rank,
                "gene": s.candidate.gene,
                "mut_peptide": s.candidate.mut_peptide,
                "allele": s.best_allele,
                "kd_nm": s.mut_binding.kd_nm,
                "dai_log2": s.dai_log2,
                "p_processing": s.mut_processing.p_processing,
                "foreignness": s.contact.foreignness,
                "priority_score": s.priority_score,
            }
            for s in ranked[:15]
        ],
    }


def _cmd_vaccine(args: argparse.Namespace) -> dict[str, Any]:
    alleles = [a.strip() for a in args.alleles.split(",") if a.strip()]
    muts = generate_synthetic_mutations(args.n_mutations, patient_alleles=alleles, seed=args.seed)
    mhc = MHCBindingPredictor(alleles=alleles, seed=args.seed, train_samples_per_allele=150, neural_epochs=18)
    ranked = prioritize_neoantigens(muts, alleles, predictor=mhc)
    cassette = optimize_vaccine_cassette(
        ranked, muts, alleles, predictor=mhc, n_epitopes=args.n_epitopes,
        sa_steps=args.sa_steps, seed=args.seed,
    )
    if not args.no_ascii:
        print(render_vaccine_cassette_map(cassette))
        print(f"HLA allele counts: {cassette.hla_allele_counts}")
        if cassette.warnings:
            print("Warnings:")
            for w in cassette.warnings:
                print(f"  - {w}")
    return {
        "epitope_order": cassette.epitope_order,
        "linkers": cassette.linkers,
        "gc_content": cassette.gc_content,
        "cai_score": cassette.cai_score,
        "hla_coverage_entropy": cassette.hla_coverage_entropy,
        "total_junction_risk": cassette.total_junction_risk,
        "unoptimized_junction_risk": cassette.unoptimized_junction_risk,
        "junction_reduction_pct": cassette.junction_reduction_pct,
        "warnings": cassette.warnings,
    }


def _cmd_simulate(args: argparse.Namespace) -> dict[str, Any]:
    params = ImmunotherapyParams()
    doses = [] if args.untreated else default_combination_regimen()
    ode = solve_tumor_immune_ode(params, t_end=args.days, doses=doses)
    payload: dict[str, Any] = {
        "solver": ode.solver,
        "days": args.days,
        "untreated": args.untreated,
        "nadir_total_tumor": ode.nadir_total_tumor,
        "nadir_day": ode.nadir_day,
        "final_tumor": ode.final_tumor,
        "escape_fraction_final": ode.escape_fraction_final,
        "max_eigenvalue_real": ode.max_eigenvalue_real,
        "stability_regime": ode.stability_regime,
    }
    if not args.no_ascii:
        print(render_trajectory_plot(ode))
        print(
            f"Summary: nadir={ode.nadir_total_tumor:.2e} (day {ode.nadir_day:.0f}) | "
            f"final={ode.final_tumor:.2e} | escape={ode.escape_fraction_final:.3f} | "
            f"max_Re(eig)={ode.max_eigenvalue_real:+.4f} | evals={ode.n_evaluations}"
        )
    if args.with_sde:
        sde = solve_tumor_immune_sde(params, t_end=args.days, dt=0.1, doses=doses, seed=args.seed)
        ssa = simulate_gillespie_escape(seed=args.seed)
        payload["sde_final_tumor"] = sde.final_tumor
        payload["gillespie_events"] = ssa.n_events
        payload["gillespie_extinct"] = ssa.extinct
        if not args.no_ascii:
            print(
                f"SDE final tumor={sde.final_tumor:.2e} | "
                f"Gillespie events={ssa.n_events} extinct={ssa.extinct}"
            )
    return payload


def _cmd_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    report = run_benchmark_suite(seed=args.seed, quick=args.quick)
    if not args.no_ascii:
        print(format_benchmark_report(report))
    return asdict(report)


def build_parser() -> argparse.ArgumentParser:
    """Build top-level ``argparse`` parser for Thymora."""
    parser = argparse.ArgumentParser(
        prog="thymora",
        description=(
            "Adaptive immune repertoire biophysics, neoantigen presentation, "
            "vaccine design, and tumor-immune coevolution CLI."
        ),
    )
    default_alleles = ",".join(DEFAULT_PATIENT_ALLELES[:4])
    sub = parser.add_subparsers(dest="command", required=True)

    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
        p.add_argument("--output-json", type=str, default="", help="Optional path to save JSON report")
        p.add_argument("--no-ascii", action="store_true", help="Suppress ASCII terminal visualization")

    p_demo = sub.add_parser("demo", help="Run full synthetic patient immunogenomics pipeline")
    _common(p_demo)
    p_demo.add_argument("--patient-id", type=str, default="SYNTH-MEL-01")
    p_demo.add_argument("--n-mutations", type=int, default=16)
    p_demo.add_argument("--n-clones", type=int, default=35)
    p_demo.add_argument("--n-epitopes", type=int, default=6)
    p_demo.add_argument("--quick", action="store_true")
    p_demo.set_defaults(func=_cmd_demo)

    p_rep = sub.add_parser("repertoire", help="V(D)J P_gen, diversity, lineage, and expansion FDR")
    _common(p_rep)
    p_rep.add_argument("--input-tsv", type=str, default="", help="Optional AIRR-seq TSV input")
    p_rep.add_argument("--n-clones", type=int, default=45)
    p_rep.add_argument("--radius", type=float, default=28.0)
    p_rep.set_defaults(func=_cmd_repertoire)

    p_dec = sub.add_parser("deconvolve", help="Collapsed-Gibbs HLA-I immunopeptidome deconvolution")
    _common(p_dec)
    p_dec.add_argument("--alleles", type=str, default=default_alleles)
    p_dec.add_argument("--n-peptides", type=int, default=120)
    p_dec.add_argument("--iterations", type=int, default=55)
    p_dec.set_defaults(func=_cmd_deconvolve)

    p_pri = sub.add_parser("prioritize", help="Score and rank somatic neoantigen candidates")
    _common(p_pri)
    p_pri.add_argument("--alleles", type=str, default=default_alleles)
    p_pri.add_argument("--input-csv", type=str, default="", help="Optional somatic mutations CSV")
    p_pri.add_argument("--n-mutations", type=int, default=18)
    p_pri.add_argument("--ifn-gamma", type=float, default=0.65)
    p_pri.set_defaults(func=_cmd_prioritize)

    p_vac = sub.add_parser("vaccine", help="Design junction-minimized tandem-minigene mRNA vaccine")
    _common(p_vac)
    p_vac.add_argument("--alleles", type=str, default=default_alleles)
    p_vac.add_argument("--n-mutations", type=int, default=16)
    p_vac.add_argument("--n-epitopes", type=int, default=6)
    p_vac.add_argument("--sa-steps", type=int, default=120)
    p_vac.set_defaults(func=_cmd_vaccine)

    p_sim = sub.add_parser("simulate", help="Simulate tumor-immune coevolution under therapy")
    _common(p_sim)
    p_sim.add_argument("--days", type=float, default=120.0)
    p_sim.add_argument("--untreated", action="store_true")
    p_sim.add_argument("--with-sde", action="store_true")
    p_sim.set_defaults(func=_cmd_simulate)

    p_ben = sub.add_parser("benchmark", help="Run full validation and sensitivity benchmark suite")
    _common(p_ben)
    p_ben.add_argument("--quick", action="store_true")
    p_ben.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning exit status code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    if args.output_json:
        write_json_report(result, args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
