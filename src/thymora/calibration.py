"""Synthetic patient cohort generation, numerical verification, and full benchmark suite."""

from __future__ import annotations

import numpy as np

from .constants import AMINO_ACIDS, HLA_ALLELE_SPECS, N_AA, TRBD_GERMLINE, TRBJ_GERMLINE, TRBV_GERMLINE
from .dynamics import (
    ImmunotherapyParams,
    default_combination_regimen,
    solve_rkf45_scalar_decay,
    solve_tumor_immune_ode,
)
from .mhc_binding import (
    MHCBindingPredictor,
    build_allele_prior_pssm,
    delta_g_to_kd_nm,
    gibbs_deconvolve_immunopeptidome,
    sample_allele_peptides,
)
from .neural import BilinearAffinityNet, verify_gradients
from .processing import score_antigen_processing
from .recognition import prioritize_neoantigens
from .recombination import VDJModel
from .statistics import (
    brier_score,
    roc_auc_score,
    sobol_and_morris_sensitivity,
    spearman_correlation,
)
from .types import BenchmarkReport, SomaticMutation, TCRRecord
from .vaccine import optimize_vaccine_cassette

DEFAULT_PATIENT_ALLELES: tuple[str, ...] = (
    "HLA-A*02:01",
    "HLA-A*01:01",
    "HLA-A*03:01",
    "HLA-B*07:02",
    "HLA-B*44:02",
    "HLA-C*07:02",
)

_CANCER_GENES: tuple[str, ...] = (
    "TP53", "KRAS", "PIK3CA", "EGFR", "BRAF", "ERBB2", "ALK", "MET",
    "PTEN", "SMAD4", "APC", "CTNNB1", "IDH1", "ARID1A", "NRAS", "CDK12",
    "FBXW7", "RB1", "NF1", "NOTCH1", "KMT2D", "RNF43", "STK11", "KEAP1",
)


def generate_synthetic_mutations(
    n_mutations: int = 18,
    *,
    patient_alleles: list[str] | None = None,
    seed: int = 42,
) -> list[SomaticMutation]:
    """Generate realistic tumor missense mutations with embedded anchor-gain neoantigens."""
    rng = np.random.default_rng(seed)
    alleles = patient_alleles or list(DEFAULT_PATIENT_ALLELES)
    mutations: list[SomaticMutation] = []

    for i in range(n_mutations):
        gene = _CANCER_GENES[i % len(_CANCER_GENES)]
        prot_len = 55
        chars = [AMINO_ACIDS[int(rng.integers(0, N_AA))] for _ in range(prot_len)]
        mut_pos = 27
        target_allele = alleles[i % len(alleles)]
        spec = HLA_ALLELE_SPECS[target_allele]
        anchors = spec["anchors"]
        assert isinstance(anchors, dict)

        # Plant a realistic flanking context around position 27 and choose an anchor-creating substitution
        # on roughly 65% of mutations so benchmarks span strong, weak, and non-binding variants.
        if i % 3 != 2:
            c_anchor_dict = anchors.get(-1, {"L": -2.0})
            best_c = min(c_anchor_dict, key=c_anchor_dict.get)  # type: ignore[arg-type]
            p2_dict = anchors.get(1, {"L": -2.0})
            best_p2 = min(p2_dict, key=p2_dict.get)  # type: ignore[arg-type]
            chars[mut_pos - 1] = best_p2
            chars[mut_pos + 6] = best_c
            # Plant favorable proteasomal C-flank cleavage residue
            chars[mut_pos + 7] = "A"
            wt_aa = "D" if chars[mut_pos] == "L" else chars[mut_pos]
            chars[mut_pos] = wt_aa
            mut_aa = "F" if wt_aa != "F" else "L"
        else:
            wt_aa = chars[mut_pos]
            mut_aa = AMINO_ACIDS[(AMINO_ACIDS.index(wt_aa) + 5) % N_AA]

        ccf = float(np.clip(rng.beta(4.5, 2.0) if i < n_mutations // 2 else rng.beta(2.0, 3.0), 0.15, 1.0))
        tpm = float(np.clip(rng.lognormal(3.4, 0.9), 1.5, 450.0))
        is_driver = i < max(2, n_mutations // 6)
        b2m_loss = float(0.45 if i == n_mutations - 1 else 0.0)

        mutations.append(
            SomaticMutation(
                mutation_id=f"MUT_{gene}_{i + 1:02d}",
                gene=gene,
                aa_position=mut_pos,
                wt_aa=wt_aa,
                mut_aa=mut_aa,
                wt_protein="".join(chars),
                ccf=ccf,
                tpm=tpm,
                is_driver=is_driver,
                b2m_loss_fraction=b2m_loss,
            )
        )
    return mutations


def generate_synthetic_immunopeptidome(
    alleles: list[str] | None = None,
    *,
    n_peptides: int = 150,
    contaminant_fraction: float = 0.12,
    seed: int = 42,
) -> tuple[list[str], list[int], list[str]]:
    """Generate an unlabelled eluted HLA-I peptide mixture with ground-truth allele indices."""
    rng = np.random.default_rng(seed)
    al = alleles or list(DEFAULT_PATIENT_ALLELES[:4])
    k = len(al)
    pssms = [build_allele_prior_pssm(a) for a in al]

    peptides: list[str] = []
    true_labels: list[int] = []
    for i in range(n_peptides):
        if rng.random() < contaminant_fraction:
            length = int(rng.choice([8, 9, 10]))
            pep = "".join(AMINO_ACIDS[int(rng.integers(0, N_AA))] for _ in range(length))
            peptides.append(pep)
            true_labels.append(k)
        else:
            ki = i % k
            core = "".join(AMINO_ACIDS[int(rng.choice(N_AA, p=pssms[ki][p]))] for p in range(9))
            peptides.append(core)
            true_labels.append(ki)
    perm = rng.permutation(len(peptides))
    peptides = [peptides[i] for i in perm]
    true_labels = [true_labels[i] for i in perm]
    return peptides, true_labels, al


def generate_pre_post_repertoires(
    *,
    n_clonotypes: int = 45,
    seed: int = 42,
) -> tuple[list[TCRRecord], list[TCRRecord]]:
    """Generate paired pre- and post-immunotherapy TCR-beta repertoires with clonal expansion."""
    rng = np.random.default_rng(seed)
    model = VDJModel()
    pre = model.sample_repertoire(n_clonotypes, total_reads=2500, rng=rng, compute_pgen=True)
    # Build post-therapy counts with strong expansion in 5 tumor-reactive clones
    post: list[TCRRecord] = []
    expanded_idx = set(range(1, min(6, len(pre))))
    raw_counts = []
    for i, rec in enumerate(pre):
        mult = float(rng.uniform(4.5, 9.5)) if i in expanded_idx else float(rng.uniform(0.65, 1.35))
        raw_counts.append(max(1, int(round(rec.count * mult))))
    total_post = sum(raw_counts)
    for rec, cnt in zip(pre, raw_counts):
        post.append(
            TCRRecord(
                clonotype_id=rec.clonotype_id,
                cdr3_nt=rec.cdr3_nt,
                cdr3_aa=rec.cdr3_aa,
                v_gene=rec.v_gene,
                j_gene=rec.j_gene,
                d_gene=rec.d_gene,
                count=cnt,
                frequency=cnt / float(total_post),
                productive=True,
                pgen_nt=rec.pgen_nt,
                pgen_aa=rec.pgen_aa,
                cdr1_aa=rec.cdr1_aa,
                cdr2_aa=rec.cdr2_aa,
            )
        )
    post.sort(key=lambda r: r.count, reverse=True)
    return pre, post


def generate_affinity_maturation_lineage(
    *,
    seed: int = 42,
    n_clones: int = 7,
) -> tuple[str, dict[str, tuple[str, int]]]:
    """Generate a synthetic antigen-driven clonal lineage rooted at a germline CDR3."""
    rng = np.random.default_rng(seed)
    # Use a realistic germline-derived sequence with WRCY/RGYW hotspots
    gl = "TGTGCCAGCAGCTTAGGGACAGGGGGCTACGAGCAGTACTTC"
    members: dict[str, tuple[str, int]] = {"CLN_ROOT_LIKE": (gl, 8)}
    cur = list(gl)
    # Prefer nonsynonymous CDR3-apex substitutions mimicking positive selection
    mut_positions = [15, 16, 18, 19, 21, 22, 24, 25, 27, 28]
    for i in range(1, n_clones):
        pos = mut_positions[(i - 1) % len(mut_positions)]
        alts = [b for b in "ACGT" if b != cur[pos]]
        cur[pos] = alts[int(rng.integers(0, len(alts)))]
        members[f"CLN_SUB_{i:02d}"] = ("".join(cur), int(rng.integers(12, 95)))
    return gl, members


def _brute_force_short_pgen(model: VDJModel, cdr3_nt: str) -> float:
    """Independent brute-force scenario enumerator used strictly to verify exact DP."""
    total = 0.0
    for vi, (_, v_nt, _, _, vp) in enumerate(model.v_genes):
        v_p = vp / sum(g[4] for g in model.v_genes)
        for dv in range(min(len(model.del_v_probs), len(v_nt) - 2)):
            v_sub = v_nt[: len(v_nt) - dv]
            if not cdr3_nt.startswith(v_sub):
                continue
            for ji, (_, j_nt, jp) in enumerate(model.j_genes):
                j_p = jp / sum(g[2] for g in model.j_genes)
                for dj in range(min(len(model.del_j_probs), len(j_nt) - 2)):
                    j_sub = j_nt[dj:]
                    if not cdr3_nt.endswith(j_sub) or len(v_sub) + len(j_sub) > len(cdr3_nt):
                        continue
                    mid = cdr3_nt[len(v_sub): len(cdr3_nt) - len(j_sub)]
                    for di, (_, d_nt, dp) in enumerate(model.d_genes):
                        d_p = dp / sum(g[2] for g in model.d_genes)
                        for d5 in range(len(model.del_d5_probs)):
                            for d3 in range(len(model.del_d3_probs)):
                                d_sub = "" if d5 + d3 >= len(d_nt) else d_nt[d5: len(d_nt) - d3]
                                for l1 in range(len(model.ins_vd_probs)):
                                    for l2 in range(len(model.ins_dj_probs)):
                                        if l1 + len(d_sub) + l2 != len(mid):
                                            continue
                                        n1 = mid[:l1]
                                        if d_sub and mid[l1: l1 + len(d_sub)] != d_sub:
                                            continue
                                        n2 = mid[l1 + len(d_sub):]
                                        prev_dj = d_sub[-1] if d_sub else (n1[-1] if n1 else v_sub[-1])
                                        lp1 = model._log_markov_prob(
                                            n1, model._log_init_vd, model._log_markov_vd, v_sub[-1]
                                        )
                                        lp2 = model._log_markov_prob(
                                            n2, model._log_init_dj, model._log_markov_dj, prev_dj
                                        )
                                        p = (
                                            v_p * j_p * d_p
                                            * float(model.del_v_probs[dv] * model.del_j_probs[dj])
                                            * float(model.del_d5_probs[d5] * model.del_d3_probs[d3])
                                            * float(model.ins_vd_probs[l1] * model.ins_dj_probs[l2])
                                            * float(np.exp(lp1 + lp2))
                                        )
                                        total += p
    return float(total)


def run_benchmark_suite(*, seed: int = 42, quick: bool = False) -> BenchmarkReport:
    """Execute full numerical, statistical, and conservation validation suite across all subsystems."""
    rng = np.random.default_rng(seed)
    alleles = list(DEFAULT_PATIENT_ALLELES[:4])
    n_train = 140 if quick else 220
    epochs = 16 if quick else 26

    # 1. MHC SMM + Neural ensemble benchmark on held-out synthetic epitopes
    mhc = MHCBindingPredictor(
        alleles=alleles, seed=seed, train_samples_per_allele=n_train, neural_epochs=epochs
    )
    y_true_bin: list[int] = []
    y_smm_score: list[float] = []
    y_ens_score: list[float] = []
    y_ens_prob: list[float] = []
    y_true_dg: list[float] = []
    y_ens_dg: list[float] = []

    for allele in alleles:
        test_peps, test_dg = sample_allele_peptides(allele, 50 if quick else 80, rng=rng)
        for pep, dg_t in zip(test_peps, test_dg):
            pred = mhc.predict(pep, allele)
            kd_t = delta_g_to_kd_nm(float(dg_t))
            y_true_bin.append(1 if kd_t <= 500.0 else 0)
            y_smm_score.append(-pred.smm_dg_kcal)
            y_ens_score.append(-pred.delta_g_kcal)
            y_ens_prob.append(pred.binding_prob)
            y_true_dg.append(float(dg_t))
            y_ens_dg.append(pred.delta_g_kcal)

    yt = np.array(y_true_bin, dtype=np.int64)
    smm_auc = roc_auc_score(yt, np.array(y_smm_score))
    ens_auc = roc_auc_score(yt, np.array(y_ens_score))
    rho = spearman_correlation(np.array(y_true_dg), np.array(y_ens_dg))
    brier = brier_score(yt, np.array(y_ens_prob))

    # 2. Pure-NumPy neural analytical vs finite-difference gradient check
    tiny_net = BilinearAffinityNet(8, 6, hidden_dim=5, embed_dim=4, seed=seed)
    xp_t = rng.normal(0.0, 1.0, (4, 8))
    xh_t = rng.normal(0.0, 1.0, (4, 6))
    y_t = rng.normal(0.0, 1.0, 4)
    grad_err = verify_gradients(tiny_net, xp_t, xh_t, y_t, eps=1e-6, l2_reg=1e-3)

    # 3. Collapsed-Gibbs immunopeptidome deconvolution
    peps, true_lbls, dec_alleles = generate_synthetic_immunopeptidome(
        alleles, n_peptides=80 if quick else 130, seed=seed
    )
    deconv = gibbs_deconvolve_immunopeptidome(
        peps, dec_alleles, n_iterations=35 if quick else 65, burn_in=15 if quick else 25,
        true_labels=true_lbls, seed=seed,
    )
    max_ent = float(np.log2(len(dec_alleles) + 1))
    ent_drop = max_ent - deconv.mean_posterior_entropy

    # 4. Proteasome + TAP cleavage enrichment check
    proc_y: list[int] = []
    proc_sc: list[float] = []
    for _ in range(40):
        # Favorable C-term (L/F/Y) & N/C flank (A/S) + basic/hydrophobic TAP peptide
        good_pep = "KL" + "".join(AMINO_ACIDS[int(rng.integers(0, N_AA))] for _ in range(6)) + "L"
        bad_pep = "DP" + "".join(AMINO_ACIDS[int(rng.integers(0, N_AA))] for _ in range(6)) + "D"
        proc_y.extend([1, 0])
        proc_sc.append(score_antigen_processing(good_pep, "ALA", "ALA").p_processing)
        proc_sc.append(score_antigen_processing(bad_pep, "GGG", "PPP").p_processing)
    proc_auc = roc_auc_score(np.array(proc_y), np.array(proc_sc))

    # 5. Exact V(D)J DP vs independent brute-force enumeration check
    tiny_model = VDJModel(
        v_genes=TRBV_GERMLINE[:2],
        d_genes=TRBD_GERMLINE[:1],
        j_genes=TRBJ_GERMLINE[:2],
        del_v_probs=np.array([0.4, 0.35, 0.25]),
        del_d5_probs=np.array([0.5, 0.5]),
        del_d3_probs=np.array([0.5, 0.5]),
        del_j_probs=np.array([0.4, 0.35, 0.25]),
        ins_vd_probs=np.array([0.5, 0.3, 0.2]),
        ins_dj_probs=np.array([0.5, 0.3, 0.2]),
    )
    ev = tiny_model.sample_event(np.random.default_rng(seed), productive_only=False)
    p_dp = tiny_model.pgen_nucleotide_exact(ev.cdr3_nt)
    p_bf = _brute_force_short_pgen(tiny_model, ev.cdr3_nt)
    vdj_err = abs(p_dp - p_bf) / max(p_bf, 1e-18)

    # 6. Dormand-Prince RKF45 error scaling vs exact analytical decay
    y_coarse, y_exact = solve_rkf45_scalar_decay(0.35, 100.0, 10.0, rtol=1e-3)
    y_fine, _ = solve_rkf45_scalar_decay(0.35, 100.0, 10.0, rtol=1e-7)
    err_c = max(abs(y_coarse - y_exact), 1e-15)
    err_f = max(abs(y_fine - y_exact), 1e-15)
    # Effective order estimate across 4 decades of tolerance tightening
    ode_order = float(np.log10(err_c / err_f))

    # 7. Vaccine junctional neo-epitope reduction benchmark
    muts = generate_synthetic_mutations(14 if quick else 18, patient_alleles=alleles, seed=seed)
    ranked = prioritize_neoantigens(muts, alleles, predictor=mhc)
    cassette = optimize_vaccine_cassette(
        ranked, muts, alleles, predictor=mhc, n_epitopes=6, sa_steps=70 if quick else 140, seed=seed
    )

    # 8. Tumor-immune Sobol sensitivity (4 key immunotherapy parameters)
    base_doses = default_combination_regimen()
    sens_bounds = [
        ("kill_sens", 8e-8, 3.2e-7),
        ("vax_prime_gain", 1.5, 6.0),
        ("pd1_suppress", 0.7, 2.6),
        ("escape_mutation_rate", 5e-6, 6e-5),
    ]

    def _tumor_metric(vec: np.ndarray) -> float:
        p = ImmunotherapyParams(
            kill_sens=float(vec[0]),
            vax_prime_gain=float(vec[1]),
            pd1_suppress=float(vec[2]),
            escape_mutation_rate=float(vec[3]),
        )
        traj = solve_tumor_immune_ode(p, t_end=90.0, doses=base_doses, sample_dt=5.0)
        return float(np.log10(max(traj.final_tumor, 1.0)))

    sens = sobol_and_morris_sensitivity(
        _tumor_metric, sens_bounds, n_sobol=16 if quick else 32, n_morris_trajectories=6, seed=seed
    )
    top_param = max(sens.sobol_st, key=sens.sobol_st.get)  # type: ignore[arg-type]

    # Verify conservation & non-negativity of ODE trajectory
    ode_res = solve_tumor_immune_ode(t_end=100.0, doses=base_doses)
    invariants = {
        "neural_grad_exact": grad_err < 1e-5,
        "vdj_dp_matches_brute_force": vdj_err < 1e-10,
        "mhc_auc_above_0.80": ens_auc >= 0.80,
        "deconv_ari_positive": (deconv.purity_ari or 0.0) >= 0.45,
        "processing_auc_above_0.80": proc_auc >= 0.80,
        "ode_nonnegative_finite": ode_res.conservation_max_drift == 0.0,
        "vaccine_junction_nonworse": (
            cassette.total_junction_risk <= cassette.unoptimized_junction_risk + 1e-9
        ),
    }

    return BenchmarkReport(
        mhc_smm_roc_auc=smm_auc,
        mhc_ensemble_roc_auc=ens_auc,
        mhc_spearman_rho=rho,
        mhc_brier_score=brier,
        neural_grad_max_rel_err=grad_err,
        deconv_ari=float(deconv.purity_ari or 0.0),
        deconv_entropy_drop=ent_drop,
        processing_roc_auc=proc_auc,
        vdj_dp_exact_rel_err=vdj_err,
        ode_convergence_order=ode_order,
        vaccine_junction_reduction_pct=cassette.junction_reduction_pct,
        sensitivity_top_param=top_param,
        invariants_passed=invariants,
        extra={
            "sobol_st": sens.sobol_st,
            "sobol_s1": sens.sobol_s1,
            "morris_mu_star": sens.morris_mu_star,
            "ode_final_tumor": ode_res.final_tumor,
            "ode_regime": ode_res.stability_regime,
        },
    )
