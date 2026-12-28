"""TCR-pMHC contact thermodynamics, foreignness homology, and neoantigen prioritization.

Models:
- Betancourt-Thirumalai solvent-referenced Miyazawa-Jernigan contact energies
  between TCR CDR3beta central loops and solvent-exposed peptide residues.
- Debye-Huckel screened electrostatic Coulomb coupling at physiological salt.
- Hydrophobic buried surface area solvation gain minus loop conformational entropy.
- IEDB/Luksza-style foreign pathogen homology Boltzmann probability ``R_i`` and
  central-tolerance self-proteome similarity ``P_self``.
- Clone-weighted neoantigen quality integration across mutations and patient HLA alleles.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

from .alignment import smith_waterman_affine
from .constants import (
    AA_ASA_NM2,
    AA_CHARGE_PH74,
    AA_TO_INDEX,
    BJERRUM_LENGTH_WATER_NM,
    DEBYE_LENGTH_PHYSIOL_NM,
    FOREIGN_EPITOPE_PANEL,
    HYDROPHOBIC_BURIAL_KCAL_NM2,
    KYTE_DOOLITTLE,
    MIYAZAWA_JERNIGAN,
    RT_PHYSIOLOGICAL_KCAL,
    SELF_PROTEOME_PANEL,
)
from .mhc_binding import MHCBindingPredictor
from .processing import differential_agretopicity_index, score_candidate_processing_pair
from .sequences import extract_mutation_candidates
from .types import (
    ContactAnalysis,
    NeoantigenScore,
    SomaticMutation,
    TCRRecord,
    validate_aa_sequence,
)


def extract_tcr_exposed_core(peptide: str) -> str:
    """Return solvent-exposed peptide residues facing the TCR (excluding P2 and P-omega)."""
    seq = validate_aa_sequence(peptide, min_len=6, name="peptide")
    if len(seq) <= 4:
        return seq
    # Mask P2 (index 1) and C-terminal anchor (index -1); trim P1 softly to emphasize P3..P-omega-1
    return seq[2:-1]


def trim_cdr3_apex(cdr3_aa: str) -> str:
    """Trim conserved terminal anchors C104/F118 (and flanks) to isolate the CDR3 apex."""
    seq = validate_aa_sequence(cdr3_aa, min_len=4, name="cdr3_aa")
    if len(seq) >= 10:
        return seq[2:-2]
    if len(seq) >= 6:
        return seq[1:-1]
    return seq


def debye_huckel_energy_kcal(
    q_a: float,
    q_b: float,
    distance_nm: float = 0.55,
    *,
    debye_length_nm: float = DEBYE_LENGTH_PHYSIOL_NM,
) -> float:
    """Screened electrostatic interaction energy in kcal/mol at physiological ionic strength."""
    r = max(distance_nm, 0.25)
    screen = float(np.exp(-r / max(debye_length_nm, 0.05)))
    u_kbt = (q_a * q_b * BJERRUM_LENGTH_WATER_NM / r) * screen
    return float(u_kbt * RT_PHYSIOLOGICAL_KCAL)


@lru_cache(maxsize=4096)
def compute_foreignness_score(
    peptide: str,
    *,
    slope_k: float = 0.34,
    midpoint_a: float = 24.0,
) -> tuple[float, str]:
    """Compute Boltzmann probability ``R_i`` of homology to known foreign pathogen epitopes."""
    seq = validate_aa_sequence(peptide, min_len=6, name="peptide")
    log_terms: list[float] = []
    best_src = "none"
    best_score = -1.0
    for ref_pep, source in FOREIGN_EPITOPE_PANEL:
        aln = smith_waterman_affine(seq, ref_pep, gap_open=-10.0, gap_extend=-1.0)
        log_terms.append(slope_k * (aln.score - midpoint_a))
        if aln.score > best_score:
            best_score = aln.score
            best_src = source
    log_z = float(logsumexp(np.array(log_terms, dtype=np.float64)))
    # R = Z / (1 + Z) evaluated stably
    if log_z >= 0.0:
        r_prob = 1.0 / (1.0 + float(np.exp(-min(log_z, 60.0))))
    else:
        ez = float(np.exp(max(log_z, -60.0)))
        r_prob = ez / (1.0 + ez)
    return float(r_prob), best_src


@lru_cache(maxsize=4096)
def compute_self_similarity(peptide: str) -> tuple[float, str]:
    """Compute normalized maximum alignment similarity against self-proteome background."""
    seq = validate_aa_sequence(peptide, min_len=6, name="peptide")
    self_aln = smith_waterman_affine(seq, seq, gap_open=-10.0, gap_extend=-1.0).score
    denom = max(self_aln, 1.0)
    best_sim = 0.0
    best_gene = "none"
    for ref_pep, gene in SELF_PROTEOME_PANEL:
        aln = smith_waterman_affine(seq, ref_pep, gap_open=-10.0, gap_extend=-1.0)
        sim = float(np.clip(aln.score / denom, 0.0, 1.0))
        if sim > best_sim:
            best_sim = sim
            best_gene = gene
    return best_sim, best_gene


def score_tcr_pmhc_contact(
    peptide: str,
    cdr3_aa: str,
    *,
    debye_length_nm: float = DEBYE_LENGTH_PHYSIOL_NM,
) -> ContactAnalysis:
    """Thread TCR CDR3beta apex across solvent-exposed peptide core and decompose ``dG``.

    Evaluates:
    - Miyazawa-Jernigan contact matrix ``(len(apex), len(exposed))``
    - Screened Debye-Huckel electrostatics across aligned and flanking diagonal pairs
    - Hydrophobic buried surface area solvation gain
    - Conformational loop entropy penalty scaled by CDR3 apex length
    """
    exposed = extract_tcr_exposed_core(peptide)
    apex = trim_cdr3_apex(cdr3_aa)
    la, lp = len(apex), len(exposed)

    contact_mat = np.zeros((la, lp), dtype=np.float64)
    for i, ra in enumerate(apex):
        ia = AA_TO_INDEX[ra]
        qa = AA_CHARGE_PH74[ra]
        for j, rp in enumerate(exposed):
            ip = AA_TO_INDEX[rp]
            qp = AA_CHARGE_PH74[rp]
            e_mj_kcal = float(MIYAZAWA_JERNIGAN[ia, ip]) * 0.45 * RT_PHYSIOLOGICAL_KCAL
            e_el_kcal = debye_huckel_energy_kcal(qa, qp, 0.58, debye_length_nm=debye_length_nm)
            contact_mat[i, j] = e_mj_kcal + e_el_kcal

    # Slide shorter sequence across longer sequence to maximize favorable (most negative) energy
    n_shifts = abs(la - lp) + 1
    best_offset = 0
    best_total = float("inf")
    best_mj_kbt = 0.0
    best_elec = 0.0
    best_hyd = 0.0
    entropy_pen = float(0.18 * la)  # kcal/mol entropic cost of ordering CDR3 loop

    for off in range(n_shifts):
        mj_kbt = 0.0
        elec = 0.0
        buried_nm2 = 0.0
        overlap = min(la, lp)
        for step in range(overlap):
            i = step + off if la >= lp else step
            j = step if la >= lp else step + off
            ra, rp = apex[i], exposed[j]
            mj_kbt += float(MIYAZAWA_JERNIGAN[AA_TO_INDEX[ra], AA_TO_INDEX[rp]])
            elec += debye_huckel_energy_kcal(
                AA_CHARGE_PH74[ra], AA_CHARGE_PH74[rp], 0.55, debye_length_nm=debye_length_nm
            )
            # Flanking diagonal electrostatic coupling
            if j + 1 < lp:
                elec += 0.35 * debye_huckel_energy_kcal(
                    AA_CHARGE_PH74[ra], AA_CHARGE_PH74[exposed[j + 1]], 0.85, debye_length_nm=debye_length_nm
                )
            # Hydrophobic burial gain only for nonpolar residue pairs
            if KYTE_DOOLITTLE[ra] > 0.0 and KYTE_DOOLITTLE[rp] > 0.0:
                buried_nm2 += 0.22 * min(AA_ASA_NM2[ra], AA_ASA_NM2[rp])

        e_mj_total = 0.45 * mj_kbt * RT_PHYSIOLOGICAL_KCAL
        e_hyd = HYDROPHOBIC_BURIAL_KCAL_NM2 * buried_nm2 * 0.35
        dg_tot = e_mj_total + elec + e_hyd + entropy_pen
        if dg_tot < best_total:
            best_total = dg_tot
            best_offset = off
            best_mj_kbt = mj_kbt
            best_elec = elec
            best_hyd = e_hyd

    foreignness, f_src = compute_foreignness_score(peptide)
    self_sim, s_gene = compute_self_similarity(peptide)

    return ContactAnalysis(
        peptide=peptide,
        cdr3_aa=cdr3_aa,
        best_offset=best_offset,
        dg_mj_kbt=float(best_mj_kbt),
        dg_electrostatic_kcal=float(best_elec),
        dg_hydrophobic_kcal=float(best_hyd),
        entropy_penalty_kcal=entropy_pen,
        dg_total_kcal=float(best_total),
        contact_matrix=contact_mat,
        foreignness=foreignness,
        self_similarity=self_sim,
        closest_foreign_source=f_src,
        closest_self_gene=s_gene,
    )


def luksza_neoantigen_fitness(
    *,
    ccf: float,
    tpm: float,
    p_processing: float,
    kd_mut_nm: float,
    kd_wt_nm: float,
    foreignness: float,
    self_similarity: float,
    tcr_dg_kcal: float,
) -> float:
    """Compute clone-weighted Luksza-inspired neoantigen immunogenic fitness score.

    Integrates clonal prevalence (CCF), log-scaled RNA abundance, antigen
    processing, Boltzmann binding amplitude ratio ``Kd_wt / Kd_mut`` (DAI),
    microbial foreignness ``R_i``, self-tolerance attenuation, and TCR contact
    complementarity. Higher positive values indicate superior vaccine targets.
    """
    ccf_w = float(np.clip(ccf, 0.01, 1.0))
    expr_w = float(np.clip(np.log2(1.0 + max(tpm, 0.0)) / 8.0, 0.05, 1.5))
    amplitude = float(np.clip(np.sqrt(max(kd_wt_nm, 0.1) / max(kd_mut_nm, 0.1)), 0.25, 15.0))
    bind_factor = float(1.0 / (1.0 + (kd_mut_nm / 180.0)))
    tcr_factor = float(1.0 / (1.0 + np.exp((tcr_dg_kcal + 0.8) / 1.4)))
    non_self = float(np.clip(1.0 - 0.65 * self_similarity, 0.15, 1.0))
    score = ccf_w * expr_w * p_processing * bind_factor * (0.65 + 0.35 * np.log1p(amplitude))
    score *= (0.45 + 0.55 * foreignness) * non_self * (0.50 + 0.50 * tcr_factor)
    return float(score * 100.0)


def prioritize_neoantigens(
    mutations: list[SomaticMutation],
    alleles: list[str],
    *,
    predictor: MHCBindingPredictor | None = None,
    repertoire: list[TCRRecord] | None = None,
    lengths: tuple[int, ...] = (8, 9, 10, 11),
    ifn_gamma_ratio: float = 0.65,
    top_k_per_mutation: int = 1,
) -> list[NeoantigenScore]:
    """Score, integrate, and rank somatic neoantigen candidates across patient HLA alleles."""
    if not mutations:
        return []
    mhc = predictor if predictor is not None else MHCBindingPredictor(alleles=alleles, seed=42)
    tcr_pool = [r.cdr3_aa for r in (repertoire[:25] if repertoire else [])]
    if not tcr_pool:
        tcr_pool = ["CASSLAPGATNEKLFF", "CASSIRSSYEQYF", "CASSPGQGTEAFF", "CASSQETQYF"]

    all_scores: list[NeoantigenScore] = []
    for mut in mutations:
        candidates = extract_mutation_candidates(mut, lengths=lengths)
        mut_scored: list[NeoantigenScore] = []
        for cand in candidates:
            mut_proc, wt_proc = score_candidate_processing_pair(cand, ifn_gamma_ratio=ifn_gamma_ratio)
            best_mut_bind, allele_aff = mhc.predict_best_allele(cand.mut_peptide, alleles)
            wt_bind = mhc.predict(cand.wt_peptide, best_mut_bind.allele)
            dai = differential_agretopicity_index(best_mut_bind.kd_nm, wt_bind.kd_nm)

            # Screen top TCR repertoire clonotypes for most favorable contact free energy
            best_contact: ContactAnalysis | None = None
            best_cdr3 = tcr_pool[0]
            for cdr3 in tcr_pool:
                c = score_tcr_pmhc_contact(cand.mut_peptide, cdr3)
                if best_contact is None or c.dg_total_kcal < best_contact.dg_total_kcal:
                    best_contact = c
                    best_cdr3 = cdr3
            assert best_contact is not None

            pres_prob = float(np.clip(mut_proc.p_processing * best_mut_bind.binding_prob, 0.0, 1.0))
            fitness = luksza_neoantigen_fitness(
                ccf=cand.ccf,
                tpm=cand.tpm,
                p_processing=mut_proc.p_processing,
                kd_mut_nm=best_mut_bind.kd_nm,
                kd_wt_nm=wt_bind.kd_nm,
                foreignness=best_contact.foreignness,
                self_similarity=best_contact.self_similarity,
                tcr_dg_kcal=best_contact.dg_total_kcal,
            )
            driver_bonus = 1.15 if cand.is_driver else 1.0
            escape_penalty = float(np.clip(1.0 - 0.55 * mut.b2m_loss_fraction, 0.25, 1.0))
            priority = float(fitness * driver_bonus * escape_penalty)

            mut_scored.append(
                NeoantigenScore(
                    candidate=cand,
                    best_allele=best_mut_bind.allele,
                    mut_processing=mut_proc,
                    wt_processing=wt_proc,
                    mut_binding=best_mut_bind,
                    wt_binding=wt_bind,
                    dai_log2=dai,
                    contact=best_contact,
                    luksza_fitness=fitness,
                    priority_score=priority,
                    rank=0,
                    best_cdr3=best_cdr3,
                    presentation_prob=pres_prob,
                    allele_affinities=allele_aff,
                )
            )
        mut_scored.sort(key=lambda s: s.priority_score, reverse=True)
        all_scores.extend(mut_scored[: max(1, top_k_per_mutation)])

    all_scores.sort(key=lambda s: s.priority_score, reverse=True)
    ranked: list[NeoantigenScore] = []
    for idx, item in enumerate(all_scores, start=1):
        ranked.append(
            NeoantigenScore(
                candidate=item.candidate,
                best_allele=item.best_allele,
                mut_processing=item.mut_processing,
                wt_processing=item.wt_processing,
                mut_binding=item.mut_binding,
                wt_binding=item.wt_binding,
                dai_log2=item.dai_log2,
                contact=item.contact,
                luksza_fitness=item.luksza_fitness,
                priority_score=item.priority_score,
                rank=idx,
                best_cdr3=item.best_cdr3,
                presentation_prob=item.presentation_prob,
                allele_affinities=item.allele_affinities,
            )
        )
    return ranked
