"""Intracellular antigen processing: 20S/i20S proteasomal cleavage and TAP1/TAP2 transport.

Models the sequential MHC Class I antigen-processing cascade:
1. Proteasomal cleavage at the N-terminal flank (``n_flank[-1] | pep[0]``) and
   C-terminal scissile bond (``pep[-1] | c_flank[0]``), blended smoothly
   between constitutive 20S and IFN-gamma-induced immunoproteasome (i20S).
2. Survival probability against premature internal cleavage across bonds
   ``pep[j] | pep[j+1]``.
3. TAP1/TAP2 peptide transporter binding free energy ``dG_TAP`` (kcal/mol)
   over N1-N3 and C-omega residues plus peptide-length modulation.
"""

from __future__ import annotations

import numpy as np

from .constants import (
    PROTEASOME_20S_P1,
    PROTEASOME_I20S_P1,
    PROTEASOME_P1_PRIME,
    PROTEASOME_P2,
    PROTEASOME_P3,
    RT_PHYSIOLOGICAL_KCAL,
    TAP_DG_CMEGA,
    TAP_DG_N1,
    TAP_DG_N2,
    TAP_DG_N3,
)
from .types import PeptideCandidate, ProcessingScore, validate_aa_sequence


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = float(np.exp(-min(x, 60.0)))
        return 1.0 / (1.0 + z)
    z = float(np.exp(max(x, -60.0)))
    return z / (1.0 + z)


def cleavage_log_odds(
    left_context: str,
    right_context: str,
    *,
    ifn_gamma_ratio: float = 0.5,
) -> float:
    """Compute blended 20S/i20S proteasomal cleavage log-odds at ``left | right``.

    Parameters
    ----------
    left_context : str
        Residues immediately N-terminal to the scissile bond (``...P3 P2 P1``).
    right_context : str
        Residues immediately C-terminal to the scissile bond (``P1' P2'...``).
    ifn_gamma_ratio : float
        Immunoproteasome fraction in ``[0, 1]`` (0 = pure 20S, 1 = pure i20S).
    """
    gamma = float(np.clip(ifn_gamma_ratio, 0.0, 1.0))
    if not left_context or not right_context:
        return 0.6  # Protein termini require no endoproteolytic cut
    p1 = left_context[-1]
    p1_20s = PROTEASOME_20S_P1.get(p1, 0.0)
    p1_i20s = PROTEASOME_I20S_P1.get(p1, 0.0)
    score = (1.0 - gamma) * p1_20s + gamma * p1_i20s
    score += PROTEASOME_P1_PRIME.get(right_context[0], 0.0)
    if len(left_context) >= 2:
        score += 0.55 * PROTEASOME_P2.get(left_context[-2], 0.0)
    if len(left_context) >= 3:
        score += 0.30 * PROTEASOME_P3.get(left_context[-3], 0.0)
    return float(score)


def cleavage_probability(
    left_context: str,
    right_context: str,
    *,
    ifn_gamma_ratio: float = 0.5,
    bias: float = -0.15,
    scale: float = 1.25,
) -> float:
    """Map proteasomal cleavage log-odds to calibrated bond-cut probability in ``(0, 1)``."""
    lo = cleavage_log_odds(left_context, right_context, ifn_gamma_ratio=ifn_gamma_ratio)
    return _sigmoid(scale * (lo + bias))


def tap_binding_free_energy(peptide: str) -> float:
    """Estimate TAP1/TAP2 binding free energy ``dG_TAP`` in kcal/mol (lower = tighter).

    Models dominant N-terminal (P1-P3) and C-terminal (P-omega) side-chain
    contributions with a length penalty outside 9-10 aa.
    """
    seq = validate_aa_sequence(peptide, min_len=6, name="peptide")
    dg = (
        TAP_DG_N1[seq[0]]
        + TAP_DG_N2[seq[1]]
        + TAP_DG_N3[seq[2]]
        + TAP_DG_CMEGA[seq[-1]]
    )
    # Length selectivity: optimal around 9-10 residues (mild penalty for longer/shorter)
    length_penalty = 0.0
    if len(seq) == 8:
        length_penalty = 0.25
    elif len(seq) == 11:
        length_penalty = 0.18
    elif len(seq) > 11:
        length_penalty = 0.35 * (len(seq) - 10)
    elif len(seq) < 8:
        length_penalty = 0.55 * (8 - len(seq))
    return float(dg + length_penalty)


def tap_transport_probability(peptide: str, *, dg_midpoint: float = 0.45) -> float:
    """Convert ``dG_TAP`` into ER lumen translocation probability via Boltzmann sigmoid."""
    dg = tap_binding_free_energy(peptide)
    return _sigmoid(-(dg - dg_midpoint) / (1.8 * RT_PHYSIOLOGICAL_KCAL))


def score_antigen_processing(
    peptide: str,
    n_flank: str = "",
    c_flank: str = "",
    *,
    ifn_gamma_ratio: float = 0.65,
) -> ProcessingScore:
    """Score full proteasomal liberation, internal survival, and TAP transport efficiency."""
    seq = validate_aa_sequence(peptide, min_len=6, name="peptide")
    nf = n_flank.strip().upper()
    cf = c_flank.strip().upper()

    if nf:
        p_n = cleavage_probability(nf, seq, ifn_gamma_ratio=ifn_gamma_ratio, bias=0.25)
    else:
        p_n = 0.92  # Natural N-terminus

    if cf:
        p_c = cleavage_probability(seq, cf, ifn_gamma_ratio=ifn_gamma_ratio, bias=0.35)
    else:
        p_c = 0.95  # Natural C-terminus

    # Internal premature cleavage survival probability (damped per-bond hazard)
    full_seq = nf + seq + cf
    n_off = len(nf)
    log_survive = 0.0
    for j in range(1, len(seq)):
        left = full_seq[max(0, n_off + j - 3): n_off + j]
        right = full_seq[n_off + j: min(len(full_seq), n_off + j + 2)]
        p_cut = cleavage_probability(left, right, ifn_gamma_ratio=ifn_gamma_ratio, bias=-0.75, scale=0.95)
        # Attenuate internal hazard because trimming/protection shields internal core bonds
        hazard = float(np.clip(0.18 * p_cut, 0.0, 0.45))
        log_survive += float(np.log(max(1.0 - hazard, 1e-6)))
    p_survive = float(np.exp(log_survive))

    p_cleave_total = float(np.clip(p_n * p_c * p_survive, 1e-6, 1.0))
    tap_dg = tap_binding_free_energy(seq)
    p_tap = float(np.clip(tap_transport_probability(seq), 1e-6, 1.0))
    p_proc = float(np.clip(p_cleave_total * p_tap, 1e-6, 1.0))

    return ProcessingScore(
        p_cleave_n=float(p_n),
        p_cleave_c=float(p_c),
        p_internal_survive=p_survive,
        p_cleave_total=p_cleave_total,
        tap_dg_kcal=tap_dg,
        p_tap=p_tap,
        p_processing=p_proc,
        ifn_gamma_ratio=float(np.clip(ifn_gamma_ratio, 0.0, 1.0)),
    )


def score_candidate_processing_pair(
    candidate: PeptideCandidate,
    *,
    ifn_gamma_ratio: float = 0.65,
) -> tuple[ProcessingScore, ProcessingScore]:
    """Compute matched mutant and wild-type processing scores for a candidate neoantigen."""
    mut_proc = score_antigen_processing(
        candidate.mut_peptide,
        candidate.n_flank,
        candidate.c_flank,
        ifn_gamma_ratio=ifn_gamma_ratio,
    )
    wt_proc = score_antigen_processing(
        candidate.wt_peptide,
        candidate.wt_n_flank,
        candidate.wt_c_flank,
        ifn_gamma_ratio=ifn_gamma_ratio,
    )
    return mut_proc, wt_proc


def differential_agretopicity_index(kd_mut_nm: float, kd_wt_nm: float) -> float:
    """Compute log2 Differential Agretopicity Index: ``log2(Kd_wt / Kd_mut)``.

    Positive values indicate the mutant peptide binds MHC more tightly than
    its wild-type counterpart (stronger neo-epitope presentation advantage).
    """
    return float(np.log2(max(kd_wt_nm, 1e-6) / max(kd_mut_nm, 1e-6)))
