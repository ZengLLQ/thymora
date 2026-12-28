"""Sequence manipulation, translation, physicochemical profiling, and peptide generation."""

from __future__ import annotations

import numpy as np

from .constants import (
    AA_ASA_NM2,
    AA_CHARGE_PH74,
    AA_MOLECULAR_WEIGHT,
    AA_TO_INDEX,
    AMINO_ACIDS,
    ATCHLEY_FACTORS,
    CODON_TABLE,
    HUMAN_CODON_USAGE,
    KYTE_DOOLITTLE,
    N_AA,
    OPTIMAL_HUMAN_CODON,
    PKA_CTERM,
    PKA_NTERM,
    PKA_SIDECHAIN_ACID,
    PKA_SIDECHAIN_BASE,
    WATER_MASS_DA,
)
from .types import PeptideCandidate, SomaticMutation, validate_aa_sequence, validate_nt_sequence

_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def reverse_complement(nt_seq: str) -> str:
    """Return the DNA reverse complement of ``nt_seq``."""
    cleaned = validate_nt_sequence(nt_seq)
    return cleaned.translate(_COMPLEMENT)[::-1]


def translate_dna(nt_seq: str, *, frame: int = 0, allow_stop: bool = False) -> str:
    """Translate a DNA sequence starting at reading frame 0, 1, or 2.

    Parameters
    ----------
    nt_seq : str
        Canonical ACGT DNA sequence.
    frame : int
        Reading-frame offset in ``{0, 1, 2}``.
    allow_stop : bool
        If False, stop codons are translated to ``*`` without raising; if True,
        internal stops remain ``*`` (kept explicit for productivity checks).
    """
    if frame not in (0, 1, 2):
        raise ValueError(f"frame must be 0, 1, or 2, got {frame}")
    cleaned = validate_nt_sequence(nt_seq)
    aa_chars: list[str] = []
    for idx in range(frame, len(cleaned) - 2, 3):
        codon = cleaned[idx: idx + 3]
        aa = CODON_TABLE.get(codon, "*")
        if aa == "*" and not allow_stop and idx + 3 < len(cleaned) - 2:
            aa_chars.append("*")
        else:
            aa_chars.append(aa)
    return "".join(aa_chars)


def is_productive_cdr3_nt(cdr3_nt: str) -> bool:
    """Check whether a CDR3 nucleotide sequence is in-frame, stop-free, and C..F/W anchored."""
    if len(cdr3_nt) < 18 or len(cdr3_nt) % 3 != 0:
        return False
    aa = translate_dna(cdr3_nt, allow_stop=True)
    if "*" in aa or len(aa) < 6:
        return False
    return aa[0] == "C" and aa[-1] in ("F", "W")


def one_hot_encode_peptide(peptide: str) -> np.ndarray:
    """Encode an amino-acid sequence as a flattened ``(L * 20,)`` float64 one-hot array."""
    seq = validate_aa_sequence(peptide)
    mat = np.zeros((len(seq), N_AA), dtype=np.float64)
    for i, aa in enumerate(seq):
        mat[i, AA_TO_INDEX[aa]] = 1.0
    return mat.reshape(-1)


def atchley_encode_peptide(peptide: str) -> np.ndarray:
    """Encode an amino-acid sequence as an ``(L, 5)`` Atchley physicochemical tensor."""
    seq = validate_aa_sequence(peptide)
    indices = [AA_TO_INDEX[aa] for aa in seq]
    return ATCHLEY_FACTORS[indices].copy()


def encode_sequence_features(peptide: str, target_len: int = 11) -> np.ndarray:
    """Return fixed-width ``(target_len, 7)`` tensor (5 Atchley + charge + hydropathy)."""
    seq = validate_aa_sequence(peptide, max_len=target_len)
    out = np.zeros((target_len, 7), dtype=np.float64)
    for i, aa in enumerate(seq):
        out[i, :5] = ATCHLEY_FACTORS[AA_TO_INDEX[aa]]
        out[i, 5] = AA_CHARGE_PH74[aa]
        out[i, 6] = KYTE_DOOLITTLE[aa] / 4.5
    return out


def molecular_weight_da(peptide: str) -> float:
    """Compute average molecular weight of a linear polypeptide in Daltons."""
    seq = validate_aa_sequence(peptide)
    return WATER_MASS_DA + sum(AA_MOLECULAR_WEIGHT[aa] for aa in seq)


def gravy_hydropathy(peptide: str) -> float:
    """Compute Kyte-Doolittle Grand Average of Hydropathy (GRAVY)."""
    seq = validate_aa_sequence(peptide)
    return float(sum(KYTE_DOOLITTLE[aa] for aa in seq) / len(seq))


def accessible_surface_area_nm2(peptide: str) -> float:
    """Estimate total unfolded accessible surface area (nm^2) using Gly-X-Gly proxies."""
    seq = validate_aa_sequence(peptide)
    return float(sum(AA_ASA_NM2[aa] for aa in seq))


def net_charge_at_ph(peptide: str, ph: float = 7.4) -> float:
    """Compute exact Henderson-Hasselbalch polypeptide net charge at a given pH."""
    if not (0.0 <= ph <= 14.0):
        raise ValueError(f"pH must lie in [0, 14], got {ph}")
    seq = validate_aa_sequence(peptide)
    charge = 1.0 / (1.0 + 10.0 ** (ph - PKA_NTERM))
    charge -= 1.0 / (1.0 + 10.0 ** (PKA_CTERM - ph))
    for aa in seq:
        if aa in PKA_SIDECHAIN_BASE:
            charge += 1.0 / (1.0 + 10.0 ** (ph - PKA_SIDECHAIN_BASE[aa]))
        elif aa in PKA_SIDECHAIN_ACID:
            charge -= 1.0 / (1.0 + 10.0 ** (PKA_SIDECHAIN_ACID[aa] - ph))
    return float(charge)


def isoelectric_point(peptide: str, tol: float = 1e-4, max_iter: int = 80) -> float:
    """Solve ``net_charge_at_ph(peptide, pI) == 0`` via monotonic bisection."""
    low, high = 0.0, 14.0
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        q = net_charge_at_ph(peptide, mid)
        if abs(q) <= tol:
            return mid
        if q > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def extract_kmers(sequence: str, k: int) -> list[str]:
    """Return all contiguous ``k``-mers from ``sequence``."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(sequence) < k:
        return []
    return [sequence[i: i + k] for i in range(len(sequence) - k + 1)]


def apply_missense_mutation(mutation: SomaticMutation) -> str:
    """Apply a validated 0-based missense substitution to ``mutation.wt_protein``."""
    wt_prot = validate_aa_sequence(mutation.wt_protein, name="wt_protein")
    pos = mutation.aa_position
    if not (0 <= pos < len(wt_prot)):
        raise ValueError(
            f"Mutation {mutation.mutation_id} position {pos} out of bounds for length {len(wt_prot)}"
        )
    wt_aa = mutation.wt_aa.upper()
    mut_aa = mutation.mut_aa.upper()
    if wt_prot[pos] != wt_aa:
        raise ValueError(
            f"Mutation {mutation.mutation_id}: expected {wt_aa} at pos {pos}, found {wt_prot[pos]}"
        )
    if mut_aa not in AMINO_ACIDS:
        raise ValueError(f"Invalid mutant amino acid '{mut_aa}'")
    return wt_prot[:pos] + mut_aa + wt_prot[pos + 1:]


def extract_mutation_candidates(
    mutation: SomaticMutation,
    lengths: tuple[int, ...] = (8, 9, 10, 11),
    flank_len: int = 6,
) -> list[PeptideCandidate]:
    """Enumerate all mutant/WT peptide pairs overlapping a somatic missense site."""
    wt_prot = validate_aa_sequence(mutation.wt_protein, name="wt_protein")
    mut_prot = apply_missense_mutation(mutation)
    pos = mutation.aa_position
    n_prot = len(wt_prot)
    candidates: list[PeptideCandidate] = []
    for k in lengths:
        start_min = max(0, pos - k + 1)
        start_max = min(pos, n_prot - k)
        for start in range(start_min, start_max + 1):
            end = start + k
            n_flank_start = max(0, start - flank_len)
            c_flank_end = min(n_prot, end + flank_len)
            mut_pep = mut_prot[start:end]
            wt_pep = wt_prot[start:end]
            cid = f"{mutation.mutation_id}_L{k}_P{pos - start}"
            candidates.append(
                PeptideCandidate(
                    candidate_id=cid,
                    mutation_id=mutation.mutation_id,
                    gene=mutation.gene,
                    mut_peptide=mut_pep,
                    wt_peptide=wt_pep,
                    n_flank=mut_prot[n_flank_start:start],
                    c_flank=mut_prot[end:c_flank_end],
                    wt_n_flank=wt_prot[n_flank_start:start],
                    wt_c_flank=wt_prot[end:c_flank_end],
                    length=k,
                    mut_pos_in_peptide=pos - start,
                    ccf=mutation.ccf,
                    tpm=mutation.tpm,
                    is_driver=mutation.is_driver,
                )
            )
    return candidates


def build_minigene_27mer(mutation: SomaticMutation, flank: int = 13) -> str:
    """Construct a centered mutant minigene (default 27-mer: 13 N-flank + mut + 13 C-flank)."""
    mut_prot = apply_missense_mutation(mutation)
    pos = mutation.aa_position
    start = max(0, pos - flank)
    end = min(len(mut_prot), pos + flank + 1)
    return mut_prot[start:end]


def reverse_translate_optimal(protein_seq: str) -> str:
    """Reverse-translate a protein sequence using preferred human codons (for mRNA design)."""
    seq = validate_aa_sequence(protein_seq)
    return "".join(OPTIMAL_HUMAN_CODON[aa] for aa in seq)


def gc_content(nt_seq: str) -> float:
    """Return fraction of G/C nucleotides in a DNA/mRNA coding sequence."""
    cleaned = validate_nt_sequence(nt_seq)
    return float((cleaned.count("G") + cleaned.count("C")) / len(cleaned))


def codon_adaptation_index(nt_seq: str) -> float:
    """Compute human Codon Adaptation Index (geometric mean of normalized RSCU)."""
    cleaned = validate_nt_sequence(nt_seq)
    if len(cleaned) % 3 != 0:
        raise ValueError("Coding sequence length must be a multiple of 3 for CAI")
    log_sum = 0.0
    n_codons = 0
    for i in range(0, len(cleaned), 3):
        codon = cleaned[i: i + 3]
        aa = CODON_TABLE[codon]
        if aa == "*":
            break
        max_w = HUMAN_CODON_USAGE[OPTIMAL_HUMAN_CODON[aa]]
        w = HUMAN_CODON_USAGE[codon] / max_w
        log_sum += float(np.log(max(w, 1e-6)))
        n_codons += 1
    if n_codons == 0:
        return 0.0
    return float(np.exp(log_sum / n_codons))


def max_homopolymer_run(seq: str) -> int:
    """Return the longest contiguous identical character run in ``seq``."""
    if not seq:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def hamming_distance(a: str, b: str) -> int:
    """Compute Hamming distance between equal-length sequences."""
    if len(a) != len(b):
        raise ValueError(f"Sequences must share length for Hamming distance ({len(a)} vs {len(b)})")
    return sum(1 for x, y in zip(a, b) if x != y)
