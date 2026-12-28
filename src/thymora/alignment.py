"""Affine-gap dynamic programming alignments and TCRdist repertoire distance metrics.

Implements Gotoh's three-state affine-gap Smith-Waterman (local) and
Needleman-Wunsch (global) aligners over BLOSUM62 or custom substitution
matrices, DNA semi-global germline anchoring, and the weighted multi-loop
TCRdist biochemical distance metric across CDR1, CDR2, and CDR3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import AA_TO_INDEX, BLOSUM62, TRBJ_GERMLINE, TRBV_GERMLINE
from .types import TCRRecord, validate_aa_sequence, validate_nt_sequence

_NEG_INF = -1.0e12

_TRBV_CDR_MAP: dict[str, tuple[str, str, str]] = {
    name: (nt_end, cdr1, cdr2) for name, nt_end, cdr1, cdr2, _ in TRBV_GERMLINE
}
_TRBJ_MAP: dict[str, str] = {name: nt_start for name, nt_start, _ in TRBJ_GERMLINE}


@dataclass(frozen=True)
class AlignmentResult:
    """Result returned by local or global affine-gap dynamic programming."""

    query_aligned: str
    target_aligned: str
    score: float
    query_start: int
    query_end: int
    target_start: int
    target_end: int
    identities: int
    gaps: int


def needleman_wunsch_affine(
    seq_a: str,
    seq_b: str,
    *,
    matrix: np.ndarray = BLOSUM62,
    gap_open: float = -11.0,
    gap_extend: float = -1.0,
) -> AlignmentResult:
    """Global Gotoh affine-gap alignment of two protein sequences.

    Gap of length ``k >= 1`` receives penalty ``gap_open + (k - 1) * gap_extend``.
    Uses three DP matrices: ``M`` (match/mismatch), ``Ix`` (gap in B), ``Iy`` (gap in A).
    """
    a = validate_aa_sequence(seq_a, name="seq_a")
    b = validate_aa_sequence(seq_b, name="seq_b")
    m, n = len(a), len(b)

    mat_m = np.full((m + 1, n + 1), _NEG_INF, dtype=np.float64)
    mat_x = np.full((m + 1, n + 1), _NEG_INF, dtype=np.float64)
    mat_y = np.full((m + 1, n + 1), _NEG_INF, dtype=np.float64)
    tr_m = np.zeros((m + 1, n + 1), dtype=np.int8)
    tr_x = np.zeros((m + 1, n + 1), dtype=np.int8)
    tr_y = np.zeros((m + 1, n + 1), dtype=np.int8)

    mat_m[0, 0] = 0.0
    for i in range(1, m + 1):
        mat_x[i, 0] = gap_open + (i - 1) * gap_extend
        tr_x[i, 0] = 1 if i > 1 else 0
    for j in range(1, n + 1):
        mat_y[0, j] = gap_open + (j - 1) * gap_extend
        tr_y[0, j] = 2 if j > 1 else 0

    idx_a = [AA_TO_INDEX[ch] for ch in a]
    idx_b = [AA_TO_INDEX[ch] for ch in b]

    for i in range(1, m + 1):
        ai = idx_a[i - 1]
        for j in range(1, n + 1):
            bj = idx_b[j - 1]
            sub = float(matrix[ai, bj])

            cand_m = (mat_m[i - 1, j - 1], mat_x[i - 1, j - 1], mat_y[i - 1, j - 1])
            best_m = int(np.argmax(cand_m))
            mat_m[i, j] = cand_m[best_m] + sub
            tr_m[i, j] = best_m

            open_x = mat_m[i - 1, j] + gap_open
            ext_x = mat_x[i - 1, j] + gap_extend
            if ext_x >= open_x:
                mat_x[i, j] = ext_x
                tr_x[i, j] = 1
            else:
                mat_x[i, j] = open_x
                tr_x[i, j] = 0

            open_y = mat_m[i, j - 1] + gap_open
            ext_y = mat_y[i, j - 1] + gap_extend
            if ext_y >= open_y:
                mat_y[i, j] = ext_y
                tr_y[i, j] = 2
            else:
                mat_y[i, j] = open_y
                tr_y[i, j] = 0

    end_scores = (mat_m[m, n], mat_x[m, n], mat_y[m, n])
    state = int(np.argmax(end_scores))
    score = float(end_scores[state])

    qa: list[str] = []
    tb: list[str] = []
    i, j = m, n
    while i > 0 or j > 0:
        if state == 0:
            prev = int(tr_m[i, j])
            qa.append(a[i - 1])
            tb.append(b[j - 1])
            i -= 1
            j -= 1
            state = prev
        elif state == 1:
            prev = int(tr_x[i, j])
            qa.append(a[i - 1])
            tb.append("-")
            i -= 1
            state = prev
        else:
            prev = int(tr_y[i, j])
            qa.append("-")
            tb.append(b[j - 1])
            j -= 1
            state = prev

    qa.reverse()
    tb.reverse()
    q_aln = "".join(qa)
    t_aln = "".join(tb)
    identities = sum(1 for x, y in zip(q_aln, t_aln) if x == y and x != "-")
    gaps = q_aln.count("-") + t_aln.count("-")
    return AlignmentResult(q_aln, t_aln, score, 0, m, 0, n, identities, gaps)


def smith_waterman_affine(
    seq_a: str,
    seq_b: str,
    *,
    matrix: np.ndarray = BLOSUM62,
    gap_open: float = -11.0,
    gap_extend: float = -1.0,
) -> AlignmentResult:
    """Local Gotoh affine-gap Smith-Waterman alignment with deterministic traceback."""
    a = validate_aa_sequence(seq_a, name="seq_a")
    b = validate_aa_sequence(seq_b, name="seq_b")
    m, n = len(a), len(b)

    mat_m = np.zeros((m + 1, n + 1), dtype=np.float64)
    mat_x = np.full((m + 1, n + 1), _NEG_INF, dtype=np.float64)
    mat_y = np.full((m + 1, n + 1), _NEG_INF, dtype=np.float64)
    tr_m = np.full((m + 1, n + 1), -1, dtype=np.int8)
    tr_x = np.zeros((m + 1, n + 1), dtype=np.int8)
    tr_y = np.zeros((m + 1, n + 1), dtype=np.int8)

    best_score = 0.0
    best_pos = (0, 0, 0)
    idx_a = [AA_TO_INDEX[ch] for ch in a]
    idx_b = [AA_TO_INDEX[ch] for ch in b]

    for i in range(1, m + 1):
        ai = idx_a[i - 1]
        for j in range(1, n + 1):
            bj = idx_b[j - 1]
            sub = float(matrix[ai, bj])

            c0 = mat_m[i - 1, j - 1] + sub
            c1 = mat_x[i - 1, j - 1] + sub
            c2 = mat_y[i - 1, j - 1] + sub
            if c0 >= c1 and c0 >= c2 and c0 > 0.0:
                mat_m[i, j] = c0
                tr_m[i, j] = 0
            elif c1 >= c2 and c1 > 0.0:
                mat_m[i, j] = c1
                tr_m[i, j] = 1
            elif c2 > 0.0:
                mat_m[i, j] = c2
                tr_m[i, j] = 2
            else:
                mat_m[i, j] = 0.0
                tr_m[i, j] = -1

            open_x = mat_m[i - 1, j] + gap_open
            ext_x = mat_x[i - 1, j] + gap_extend
            if ext_x >= open_x:
                mat_x[i, j] = ext_x
                tr_x[i, j] = 1
            else:
                mat_x[i, j] = open_x
                tr_x[i, j] = 0

            open_y = mat_m[i, j - 1] + gap_open
            ext_y = mat_y[i, j - 1] + gap_extend
            if ext_y >= open_y:
                mat_y[i, j] = ext_y
                tr_y[i, j] = 2
            else:
                mat_y[i, j] = open_y
                tr_y[i, j] = 0

            if mat_m[i, j] > best_score:
                best_score = float(mat_m[i, j])
                best_pos = (i, j, 0)

    end_i, end_j, state = best_pos
    if best_score <= 0.0:
        return AlignmentResult("", "", 0.0, 0, 0, 0, 0, 0, 0)

    qa: list[str] = []
    tb: list[str] = []
    i, j = end_i, end_j
    while i > 0 or j > 0:
        if state == 0:
            if mat_m[i, j] <= 0.0 or tr_m[i, j] == -1:
                break
            prev = int(tr_m[i, j])
            qa.append(a[i - 1])
            tb.append(b[j - 1])
            i -= 1
            j -= 1
            state = prev
        elif state == 1:
            prev = int(tr_x[i, j])
            qa.append(a[i - 1])
            tb.append("-")
            i -= 1
            state = prev
        else:
            prev = int(tr_y[i, j])
            qa.append("-")
            tb.append(b[j - 1])
            j -= 1
            state = prev

    qa.reverse()
    tb.reverse()
    q_aln = "".join(qa)
    t_aln = "".join(tb)
    identities = sum(1 for x, y in zip(q_aln, t_aln) if x == y and x != "-")
    gaps = q_aln.count("-") + t_aln.count("-")
    return AlignmentResult(q_aln, t_aln, best_score, i, end_i, j, end_j, identities, gaps)


def align_dna_overlap_score(
    read_nt: str,
    germline_nt: str,
    *,
    match: float = 2.0,
    mismatch: float = -3.0,
    gap: float = -4.0,
    anchor_side: str = "left",
) -> tuple[float, int]:
    """Compute semi-global DNA match score for V-gene (5' anchor) or J-gene (3' anchor).

    Returns ``(best_score, trimmed_germline_bases)``.
    """
    r = validate_nt_sequence(read_nt, name="read_nt")
    g = validate_nt_sequence(germline_nt, name="germline_nt")
    m, n = len(r), len(g)
    dp = np.zeros((m + 1, n + 1), dtype=np.float64)
    if anchor_side == "left":
        for i in range(1, m + 1):
            dp[i, 0] = i * gap
        for j in range(1, n + 1):
            dp[0, j] = j * gap
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                sub = match if r[i - 1] == g[j - 1] else mismatch
                dp[i, j] = max(dp[i - 1, j - 1] + sub, dp[i - 1, j] + gap, dp[i, j - 1] + gap)
        # Allow trimming on germline 3' end and unaligned read suffix
        best = _NEG_INF
        best_j = n
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if dp[i, j] > best:
                    best = float(dp[i, j])
                    best_j = j
        return best, n - best_j
    elif anchor_side == "right":
        rr = r[::-1]
        gr = g[::-1]
        score, trimmed = align_dna_overlap_score(
            rr, gr, match=match, mismatch=mismatch, gap=gap, anchor_side="left"
        )
        return score, trimmed
    else:
        raise ValueError(f"anchor_side must be 'left' or 'right', got {anchor_side!r}")


def assign_vj_germline(cdr3_nt: str) -> tuple[str, str, int, int, float]:
    """Assign closest human TRBV/TRBJ germline pair to a CDR3 nucleotide sequence."""
    seq = validate_nt_sequence(cdr3_nt, min_len=9, name="cdr3_nt")
    best_v, best_v_score, best_v_trim = TRBV_GERMLINE[0][0], _NEG_INF, 0
    for v_name, v_nt, _, _, _ in TRBV_GERMLINE:
        sc, trim = align_dna_overlap_score(seq[: min(len(seq), len(v_nt) + 4)], v_nt, anchor_side="left")
        if sc > best_v_score:
            best_v, best_v_score, best_v_trim = v_name, sc, trim

    best_j, best_j_score, best_j_trim = TRBJ_GERMLINE[0][0], _NEG_INF, 0
    for j_name, j_nt, _ in TRBJ_GERMLINE:
        sc, trim = align_dna_overlap_score(seq[max(0, len(seq) - len(j_nt) - 4):], j_nt, anchor_side="right")
        if sc > best_j_score:
            best_j, best_j_score, best_j_trim = j_name, sc, trim

    return best_v, best_j, best_v_trim, best_j_trim, float(best_v_score + best_j_score)


def _blosum_pair_distance(aa_x: str, aa_y: str) -> float:
    """TCRdist-style single-residue substitution penalty bounded to [0, 4]."""
    if aa_x == aa_y:
        return 0.0
    score = float(BLOSUM62[AA_TO_INDEX[aa_x], AA_TO_INDEX[aa_y]])
    return float(min(4.0, max(1.0, 4.0 - score)))


def cdr_loop_distance(loop_a: str, loop_b: str, *, gap_penalty: float = 4.0, weight: float = 1.0) -> float:
    """Compute TCRdist-style central-split biochemical distance between two CDR loops.

    Equal-length loops are compared position-by-position; unequal-length loops
    split around their midpoint to insert gaps inside the hypervariable apex.
    """
    a = validate_aa_sequence(loop_a, name="loop_a")
    b = validate_aa_sequence(loop_b, name="loop_b")
    la, lb = len(a), len(b)
    if la == lb:
        raw = sum(_blosum_pair_distance(x, y) for x, y in zip(a, b))
        return float(weight * raw)
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    n_gaps = lb - la
    # Try symmetric center-anchored gap insertion offsets near midpoint
    min_dist = float("inf")
    half = la // 2
    for split in range(max(0, half - 1), min(la, half + 2)):
        left = a[:split]
        right = a[split:]
        d = sum(_blosum_pair_distance(x, y) for x, y in zip(left, b[:split]))
        d += n_gaps * gap_penalty
        d += sum(_blosum_pair_distance(x, y) for x, y in zip(right, b[lb - len(right):]))
        if d < min_dist:
            min_dist = d
    return float(weight * min_dist)


def tcrdist(tcr_a: TCRRecord, tcr_b: TCRRecord) -> float:
    """Compute weighted multi-loop TCRdist between two TCR-beta records.

    Following Dash et al. (2017) Nature 547:89-93, CDR3 carries 3x weight and
    a gap penalty of 8 per inserted position (before loop weight), while CDR1
    and CDR2 use germline-mapped sequences with weight 1x.
    """
    cdr1_a = tcr_a.cdr1_aa or _TRBV_CDR_MAP.get(tcr_a.v_gene, ("", "SGHRS", "YFSETQ"))[1]
    cdr2_a = tcr_a.cdr2_aa or _TRBV_CDR_MAP.get(tcr_a.v_gene, ("", "SGHRS", "YFSETQ"))[2]
    cdr1_b = tcr_b.cdr1_aa or _TRBV_CDR_MAP.get(tcr_b.v_gene, ("", "SGHRS", "YFSETQ"))[1]
    cdr2_b = tcr_b.cdr2_aa or _TRBV_CDR_MAP.get(tcr_b.v_gene, ("", "SGHRS", "YFSETQ"))[2]

    d1 = cdr_loop_distance(cdr1_a, cdr1_b, gap_penalty=4.0, weight=1.0)
    d2 = cdr_loop_distance(cdr2_a, cdr2_b, gap_penalty=4.0, weight=1.0)
    # Trim conserved terminal anchors C104 and F118 if present
    c3a = tcr_a.cdr3_aa[1:-1] if len(tcr_a.cdr3_aa) > 4 else tcr_a.cdr3_aa
    c3b = tcr_b.cdr3_aa[1:-1] if len(tcr_b.cdr3_aa) > 4 else tcr_b.cdr3_aa
    d3 = cdr_loop_distance(c3a, c3b, gap_penalty=8.0, weight=3.0)
    return float(d1 + d2 + d3)


def pairwise_tcrdist_matrix(records: list[TCRRecord]) -> np.ndarray:
    """Compute the symmetric zero-diagonal pairwise TCRdist matrix ``(N, N)``."""
    n = len(records)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = tcrdist(records[i], records[j])
            mat[i, j] = d
            mat[j, i] = d
    return mat
