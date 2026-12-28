"""V(D)J recombination generative model, exact P_gen DP, and repertoire diversity.

Implements an IGoR/OLGA-inspired probabilistic Bayesian model of human TCR-beta
rearrangement with:
- Exact log-space marginalization ``P_gen(cdr3_nt)`` across all valid
  ``(V, D, J, del_V, del_D5, del_D3, del_J)`` alignment scenarios and TdT
  dinucleotide Markov N-insertion trajectories.
- Codon-level exact dynamic programming ``P_gen(cdr3_aa)`` summing over all
  synonymous codon paths that produce a target CDR3 amino-acid sequence.
- Repertoire sampling (Zipf/power-law expansion) and diversity metrics:
  Shannon entropy, Pielou evenness, Gini-Simpson, inverse Simpson, Hill numbers
  ``^q D``, Chao1 richness, Morisita-Horn, Jaccard overlap, and V-J usage matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .constants import (
    AA_TO_CODONS,
    NT_TO_INDEX,
    N_INSERT_INIT_DJ,
    N_INSERT_INIT_VD,
    N_INSERT_MARKOV_DJ,
    N_INSERT_MARKOV_VD,
    TRBD_GERMLINE,
    TRBJ_GERMLINE,
    TRBV_GERMLINE,
    VDJ_DEL_D3_PROBS,
    VDJ_DEL_D5_PROBS,
    VDJ_DEL_J_PROBS,
    VDJ_DEL_V_PROBS,
    VDJ_INS_DJ_PROBS,
    VDJ_INS_VD_PROBS,
)
from .sequences import is_productive_cdr3_nt, translate_dna
from .types import DiversityMetrics, TCRRecord, validate_aa_sequence, validate_nt_sequence

_LOG_EPS = -300.0


def _safe_log(arr: np.ndarray) -> np.ndarray:
    """Elementwise natural log clamped safely away from ``-inf``."""
    return np.asarray(np.log(np.clip(arr, 1e-30, 1.0)), dtype=np.float64)


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    total = float(np.sum(probs))
    if total <= 0.0:
        raise ValueError("Probability vector must have positive sum")
    return np.asarray(probs / total, dtype=np.float64)


@dataclass(frozen=True)
class RecombinationEvent:
    """Single realized V(D)J recombination scenario."""

    v_gene: str
    d_gene: str
    j_gene: str
    del_v: int
    del_d5: int
    del_d3: int
    del_j: int
    n_vd: str
    n_dj: str
    cdr3_nt: str
    cdr3_aa: str
    productive: bool


class VDJModel:
    """Generative probabilistic model for human TCR-beta CDR3 rearrangements.

    Parameters
    ----------
    v_genes, d_genes, j_genes : tuple
        Curated germline gene definitions with 3'/5' flanking nucleotide templates
        and marginal prior probabilities.
    """

    def __init__(
        self,
        v_genes: tuple[tuple[str, str, str, str, float], ...] = TRBV_GERMLINE,
        d_genes: tuple[tuple[str, str, float], ...] = TRBD_GERMLINE,
        j_genes: tuple[tuple[str, str, float], ...] = TRBJ_GERMLINE,
        del_v_probs: np.ndarray = VDJ_DEL_V_PROBS,
        del_d5_probs: np.ndarray = VDJ_DEL_D5_PROBS,
        del_d3_probs: np.ndarray = VDJ_DEL_D3_PROBS,
        del_j_probs: np.ndarray = VDJ_DEL_J_PROBS,
        ins_vd_probs: np.ndarray = VDJ_INS_VD_PROBS,
        ins_dj_probs: np.ndarray = VDJ_INS_DJ_PROBS,
        markov_vd: np.ndarray = N_INSERT_MARKOV_VD,
        markov_dj: np.ndarray = N_INSERT_MARKOV_DJ,
        init_vd: np.ndarray = N_INSERT_INIT_VD,
        init_dj: np.ndarray = N_INSERT_INIT_DJ,
    ) -> None:
        self.v_genes = v_genes
        self.d_genes = d_genes
        self.j_genes = j_genes

        self.v_probs = _normalize_probs(np.array([g[4] for g in v_genes], dtype=np.float64))
        self.d_probs = _normalize_probs(np.array([g[2] for g in d_genes], dtype=np.float64))
        self.j_probs = _normalize_probs(np.array([g[2] for g in j_genes], dtype=np.float64))

        self.del_v_probs = _normalize_probs(np.asarray(del_v_probs, dtype=np.float64))
        self.del_d5_probs = _normalize_probs(np.asarray(del_d5_probs, dtype=np.float64))
        self.del_d3_probs = _normalize_probs(np.asarray(del_d3_probs, dtype=np.float64))
        self.del_j_probs = _normalize_probs(np.asarray(del_j_probs, dtype=np.float64))
        self.ins_vd_probs = _normalize_probs(np.asarray(ins_vd_probs, dtype=np.float64))
        self.ins_dj_probs = _normalize_probs(np.asarray(ins_dj_probs, dtype=np.float64))

        self.markov_vd = np.asarray(markov_vd, dtype=np.float64)
        self.markov_dj = np.asarray(markov_dj, dtype=np.float64)
        self.init_vd = _normalize_probs(np.asarray(init_vd, dtype=np.float64))
        self.init_dj = _normalize_probs(np.asarray(init_dj, dtype=np.float64))

        self._log_v = _safe_log(self.v_probs)
        self._log_d = _safe_log(self.d_probs)
        self._log_j = _safe_log(self.j_probs)
        self._log_del_v = _safe_log(self.del_v_probs)
        self._log_del_d5 = _safe_log(self.del_d5_probs)
        self._log_del_d3 = _safe_log(self.del_d3_probs)
        self._log_del_j = _safe_log(self.del_j_probs)
        self._log_ins_vd = _safe_log(self.ins_vd_probs)
        self._log_ins_dj = _safe_log(self.ins_dj_probs)
        self._log_markov_vd = _safe_log(self.markov_vd)
        self._log_markov_dj = _safe_log(self.markov_dj)
        self._log_init_vd = _safe_log(self.init_vd)
        self._log_init_dj = _safe_log(self.init_dj)

        self._v_index = {g[0]: i for i, g in enumerate(v_genes)}
        self._j_index = {g[0]: i for i, g in enumerate(j_genes)}

    def _sample_markov_seq(
        self,
        length: int,
        init_probs: np.ndarray,
        trans: np.ndarray,
        prev_nt: str,
        rng: np.random.Generator,
    ) -> str:
        """Sample a TdT dinucleotide Markov N-insertion segment of specified length."""
        if length <= 0:
            return ""
        alphabet = "ACGT"
        chars: list[str] = []
        if prev_nt in NT_TO_INDEX:
            p = trans[NT_TO_INDEX[prev_nt]]
        else:
            p = init_probs
        first = int(rng.choice(4, p=p / p.sum()))
        chars.append(alphabet[first])
        cur = first
        for _ in range(length - 1):
            row = trans[cur]
            cur = int(rng.choice(4, p=row / row.sum()))
            chars.append(alphabet[cur])
        return "".join(chars)

    def _log_markov_prob(
        self,
        seg: str,
        log_init: np.ndarray,
        log_trans: np.ndarray,
        prev_nt: str | None = None,
    ) -> float:
        """Exact log-probability of an N-insertion nucleotide segment."""
        if not seg:
            return 0.0
        idx0 = NT_TO_INDEX[seg[0]]
        if prev_nt is not None and prev_nt in NT_TO_INDEX:
            lp = float(log_trans[NT_TO_INDEX[prev_nt], idx0])
        else:
            lp = float(log_init[idx0])
        prev = idx0
        for ch in seg[1:]:
            cur = NT_TO_INDEX[ch]
            lp += float(log_trans[prev, cur])
            prev = cur
        return lp

    def sample_event(self, rng: np.random.Generator, *, productive_only: bool = True) -> RecombinationEvent:
        """Draw one TCR-beta rearrangement event from the joint generative distribution."""
        for _ in range(500):
            vi = int(rng.choice(len(self.v_genes), p=self.v_probs))
            di = int(rng.choice(len(self.d_genes), p=self.d_probs))
            ji = int(rng.choice(len(self.j_genes), p=self.j_probs))

            v_name, v_nt, _, _, _ = self.v_genes[vi]
            d_name, d_nt, _ = self.d_genes[di]
            j_name, j_nt, _ = self.j_genes[ji]

            del_v = int(rng.choice(len(self.del_v_probs), p=self.del_v_probs))
            del_d5 = int(rng.choice(len(self.del_d5_probs), p=self.del_d5_probs))
            del_d3 = int(rng.choice(len(self.del_d3_probs), p=self.del_d3_probs))
            del_j = int(rng.choice(len(self.del_j_probs), p=self.del_j_probs))

            # Clamp deletions to preserve C104 anchor and F118 anchor on V and J
            v_trimmed = v_nt[: max(3, len(v_nt) - del_v)]
            j_trimmed = j_nt[min(len(j_nt) - 3, del_j):]
            if del_d5 + del_d3 >= len(d_nt):
                d_trimmed = ""
            else:
                d_trimmed = d_nt[del_d5: len(d_nt) - del_d3]

            len_vd = int(rng.choice(len(self.ins_vd_probs), p=self.ins_vd_probs))
            len_dj = int(rng.choice(len(self.ins_dj_probs), p=self.ins_dj_probs))

            n_vd = self._sample_markov_seq(len_vd, self.init_vd, self.markov_vd, v_trimmed[-1], rng)
            prev_dj = d_trimmed[-1] if d_trimmed else (n_vd[-1] if n_vd else v_trimmed[-1])
            n_dj = self._sample_markov_seq(len_dj, self.init_dj, self.markov_dj, prev_dj, rng)

            # For productive simulation, optionally enforce in-frame adjustment only by rejection
            cdr3_nt = v_trimmed + n_vd + d_trimmed + n_dj + j_trimmed
            prod = is_productive_cdr3_nt(cdr3_nt)
            if not productive_only or prod:
                aa = translate_dna(cdr3_nt, allow_stop=True) if len(cdr3_nt) % 3 == 0 else ""
                return RecombinationEvent(
                    v_gene=v_name,
                    d_gene=d_name,
                    j_gene=j_name,
                    del_v=del_v,
                    del_d5=del_d5,
                    del_d3=del_d3,
                    del_j=del_j,
                    n_vd=n_vd,
                    n_dj=n_dj,
                    cdr3_nt=cdr3_nt,
                    cdr3_aa=aa,
                    productive=prod,
                )
        raise RuntimeError("Failed to draw a productive TCR rearrangement within 500 attempts")

    def pgen_nucleotide_exact(
        self,
        cdr3_nt: str,
        *,
        v_gene: str | None = None,
        j_gene: str | None = None,
    ) -> float:
        """Compute exact marginalized generation probability ``P_gen(cdr3_nt)``.

        Sums in log-space over every valid scenario
        ``(V, D, J, del_V, del_D5, del_D3, del_J)`` consistent with ``cdr3_nt``
        and multiplies exact dinucleotide Markov probabilities for the
        resulting N1 (V-D) and N2 (D-J) segments.
        """
        seq = validate_nt_sequence(cdr3_nt, min_len=6, name="cdr3_nt")
        n = len(seq)
        max_ins_vd = len(self.ins_vd_probs) - 1
        max_ins_dj = len(self.ins_dj_probs) - 1

        v_indices = (
            [self._v_index[v_gene]]
            if v_gene is not None and v_gene in self._v_index
            else list(range(len(self.v_genes)))
        )
        j_indices = (
            [self._j_index[j_gene]]
            if j_gene is not None and j_gene in self._j_index
            else list(range(len(self.j_genes)))
        )

        log_terms: list[float] = []
        for vi in v_indices:
            _, v_nt, _, _, _ = self.v_genes[vi]
            lv = float(self._log_v[vi])
            for dv in range(min(len(self.del_v_probs), len(v_nt) - 2)):
                v_len = len(v_nt) - dv
                if v_len > n or seq[:v_len] != v_nt[:v_len]:
                    continue
                ldv = float(self._log_del_v[dv])
                v_end_base = v_nt[v_len - 1]
                for ji in j_indices:
                    _, j_nt, _ = self.j_genes[ji]
                    lj = float(self._log_j[ji])
                    for dj in range(min(len(self.del_j_probs), len(j_nt) - 2)):
                        j_sub = j_nt[dj:]
                        j_len = len(j_sub)
                        j_start = n - j_len
                        if j_start < v_len or seq[j_start:] != j_sub:
                            continue
                        ldj = float(self._log_del_j[dj])
                        mid_len = j_start - v_len

                        for di in range(len(self.d_genes)):
                            _, d_nt, _ = self.d_genes[di]
                            ld = float(self._log_d[di])
                            d_full_len = len(d_nt)
                            for d5 in range(len(self.del_d5_probs)):
                                for d3 in range(len(self.del_d3_probs)):
                                    ld_del = float(self._log_del_d5[d5] + self._log_del_d3[d3])
                                    if d5 + d3 >= d_full_len:
                                        # Entire D deleted: split mid_len between N1 and N2
                                        lo_l1 = max(0, mid_len - max_ins_dj)
                                        hi_l1 = min(mid_len, max_ins_vd) + 1
                                        for len1 in range(lo_l1, hi_l1):
                                            len2 = mid_len - len1
                                            if len2 > max_ins_dj:
                                                continue
                                            n1 = seq[v_len: v_len + len1]
                                            n2 = seq[v_len + len1: j_start]
                                            prev2 = n1[-1] if n1 else v_end_base
                                            lp_n1 = self._log_markov_prob(
                                                n1, self._log_init_vd, self._log_markov_vd, v_end_base
                                            )
                                            lp_n2 = self._log_markov_prob(
                                                n2, self._log_init_dj, self._log_markov_dj, prev2
                                            )
                                            lp = (
                                                lv + ldv + lj + ldj + ld + ld_del
                                                + float(self._log_ins_vd[len1] + self._log_ins_dj[len2])
                                                + lp_n1 + lp_n2
                                            )
                                            log_terms.append(lp)
                                    else:
                                        d_sub = d_nt[d5: d_full_len - d3]
                                        d_len = len(d_sub)
                                        if d_len > mid_len:
                                            continue
                                        max_offset = mid_len - d_len
                                        lo_off = max(0, max_offset - max_ins_dj)
                                        hi_off = min(max_offset, max_ins_vd)
                                        for len1 in range(lo_off, hi_off + 1):
                                            d_start = v_len + len1
                                            if seq[d_start: d_start + d_len] != d_sub:
                                                continue
                                            len2 = mid_len - len1 - d_len
                                            n1 = seq[v_len:d_start]
                                            n2 = seq[d_start + d_len:j_start]
                                            lp_n1 = self._log_markov_prob(
                                                n1, self._log_init_vd, self._log_markov_vd, v_end_base
                                            )
                                            lp_n2 = self._log_markov_prob(
                                                n2, self._log_init_dj, self._log_markov_dj, d_sub[-1]
                                            )
                                            lp = (
                                                lv + ldv + lj + ldj + ld + ld_del
                                                + float(self._log_ins_vd[len1] + self._log_ins_dj[len2])
                                                + lp_n1 + lp_n2
                                            )
                                            log_terms.append(lp)

        if not log_terms:
            return 0.0
        return float(np.exp(logsumexp(np.array(log_terms, dtype=np.float64))))

    def pgen_amino_acid_exact(
        self,
        cdr3_aa: str,
        *,
        v_gene: str | None = None,
        j_gene: str | None = None,
    ) -> float:
        """Compute exact codon-marginalized generation probability ``P_gen(cdr3_aa)``.

        Constructs codon-level allowed-nucleotide constraints across the CDR3
        amino-acid sequence and runs a 4-state Markov dynamic program over the
        untemplated N1 and N2 junctions for every compatible ``(V, D, J)``
        germline alignment. Guarantees ``P_gen(aa) >= P_gen(nt)`` for every
        encoding nucleotide sequence ``nt`` of ``aa``.
        """
        aa = validate_aa_sequence(cdr3_aa, min_len=4, name="cdr3_aa")
        n_nt = len(aa) * 3
        max_ins_vd = len(self.ins_vd_probs) - 1
        max_ins_dj = len(self.ins_dj_probs) - 1

        # Precompute codon lists per position
        codon_sets: list[list[str]] = [AA_TO_CODONS[ch] for ch in aa]

        def _codon_match_log_prob(
            fixed_nt: dict[int, str],
            start: int,
            end: int,
            log_trans: np.ndarray,
            prev_base: str,
        ) -> float:
            """Exact Markov sum over all synonymous codons filling [start, end)."""
            if end <= start:
                return 0.0
            first_c = start // 3
            last_c = (end - 1) // 3
            state = np.full(4, -np.inf, dtype=np.float64)
            state[NT_TO_INDEX[prev_base]] = 0.0
            for c_idx in range(first_c, last_c + 1):
                c_start = c_idx * 3
                new_state = np.full(4, -np.inf, dtype=np.float64)
                for codon in codon_sets[c_idx]:
                    # Verify fixed germline nucleotides inside this codon
                    ok = True
                    for local_k in range(3):
                        pos = c_start + local_k
                        if pos in fixed_nt and fixed_nt[pos] != codon[local_k]:
                            ok = False
                            break
                    if not ok:
                        continue
                    # Advance Markov chain over bases strictly inside [start, end)
                    lo = max(start, c_start)
                    hi = min(end, c_start + 3)
                    cur_vec = state.copy()
                    for pos in range(lo, hi):
                        bi = NT_TO_INDEX[codon[pos - c_start]]
                        step_val = float(logsumexp(cur_vec + log_trans[:, bi]))
                        cur_vec[:] = -np.inf
                        cur_vec[bi] = step_val
                    new_state = np.logaddexp(new_state, cur_vec)
                state = new_state
            total = float(logsumexp(state))
            return total if np.isfinite(total) else _LOG_EPS

        def _segment_compatible(fixed_nt: dict[int, str], start: int, sub: str) -> bool:
            """Check whether germline substring ``sub`` at ``start`` admits >=1 valid codon."""
            first_c = start // 3
            last_c = (start + len(sub) - 1) // 3
            for c_idx in range(first_c, last_c + 1):
                c_start = c_idx * 3
                found = False
                for codon in codon_sets[c_idx]:
                    ok = True
                    for lk in range(3):
                        pos = c_start + lk
                        if pos in fixed_nt and fixed_nt[pos] != codon[lk]:
                            ok = False
                            break
                        if start <= pos < start + len(sub) and sub[pos - start] != codon[lk]:
                            ok = False
                            break
                    if ok:
                        found = True
                        break
                if not found:
                    return False
            return True

        v_indices = (
            [self._v_index[v_gene]]
            if v_gene is not None and v_gene in self._v_index
            else list(range(len(self.v_genes)))
        )
        j_indices = (
            [self._j_index[j_gene]]
            if j_gene is not None and j_gene in self._j_index
            else list(range(len(self.j_genes)))
        )

        log_terms: list[float] = []
        for vi in v_indices:
            _, v_nt, _, _, _ = self.v_genes[vi]
            lv = float(self._log_v[vi])
            for dv in range(min(len(self.del_v_probs), len(v_nt) - 2)):
                v_len = len(v_nt) - dv
                if v_len > n_nt:
                    continue
                v_sub = v_nt[:v_len]
                if not _segment_compatible({}, 0, v_sub):
                    continue
                ldv = float(self._log_del_v[dv])
                v_fixed = {k: v_sub[k] for k in range(v_len)}

                for ji in j_indices:
                    _, j_nt, _ = self.j_genes[ji]
                    lj = float(self._log_j[ji])
                    for dj in range(min(len(self.del_j_probs), len(j_nt) - 2)):
                        j_sub = j_nt[dj:]
                        j_len = len(j_sub)
                        j_start = n_nt - j_len
                        if j_start < v_len:
                            continue
                        if not _segment_compatible(v_fixed, j_start, j_sub):
                            continue
                        ldj = float(self._log_del_j[dj])
                        vj_fixed = dict(v_fixed)
                        for k, ch in enumerate(j_sub):
                            vj_fixed[j_start + k] = ch
                        mid_len = j_start - v_len

                        # Verify codons strictly inside V or J (outside junction) have valid count = 1
                        for di in range(len(self.d_genes)):
                            _, d_nt, _ = self.d_genes[di]
                            ld = float(self._log_d[di])
                            d_full = len(d_nt)
                            for d5 in range(len(self.del_d5_probs)):
                                for d3 in range(len(self.del_d3_probs)):
                                    ld_del = float(self._log_del_d5[d5] + self._log_del_d3[d3])
                                    if d5 + d3 >= d_full:
                                        lo_l1 = max(0, mid_len - max_ins_dj)
                                        hi_l1 = min(mid_len, max_ins_vd) + 1
                                        for len1 in range(lo_l1, hi_l1):
                                            len2 = mid_len - len1
                                            if len2 > max_ins_dj:
                                                continue
                                            # Joint DP over [v_len, j_start) switching at v_len + len1
                                            split = v_len + len1
                                            lp_mid = self._joint_n1_n2_codon_dp(
                                                vj_fixed, codon_sets, v_len, split, j_start, v_sub[-1]
                                            )
                                            if lp_mid <= _LOG_EPS + 1.0:
                                                continue
                                            log_terms.append(
                                                lv + ldv + lj + ldj + ld + ld_del
                                                + float(self._log_ins_vd[len1] + self._log_ins_dj[len2])
                                                + lp_mid
                                            )
                                    else:
                                        d_sub = d_nt[d5: d_full - d3]
                                        d_len = len(d_sub)
                                        if d_len > mid_len:
                                            continue
                                        max_off = mid_len - d_len
                                        lo_off = max(0, max_off - max_ins_dj)
                                        hi_off = min(max_off, max_ins_vd) + 1
                                        for len1 in range(lo_off, hi_off):
                                            d_start = v_len + len1
                                            if not _segment_compatible(vj_fixed, d_start, d_sub):
                                                continue
                                            len2 = mid_len - len1 - d_len
                                            all_fixed = dict(vj_fixed)
                                            for k, ch in enumerate(d_sub):
                                                all_fixed[d_start + k] = ch
                                            lp1 = _codon_match_log_prob(
                                                all_fixed, v_len, d_start,
                                                self._log_markov_vd, v_sub[-1],
                                            )
                                            lp2 = _codon_match_log_prob(
                                                all_fixed, d_start + d_len, j_start,
                                                self._log_markov_dj, d_sub[-1],
                                            )
                                            if lp1 <= _LOG_EPS + 1.0 or lp2 <= _LOG_EPS + 1.0:
                                                continue
                                            log_terms.append(
                                                lv + ldv + lj + ldj + ld + ld_del
                                                + float(self._log_ins_vd[len1] + self._log_ins_dj[len2])
                                                + lp1 + lp2
                                            )

        if not log_terms:
            return 0.0
        return float(np.exp(logsumexp(np.array(log_terms, dtype=np.float64))))

    def _joint_n1_n2_codon_dp(
        self,
        fixed_nt: dict[int, str],
        codon_sets: list[list[str]],
        start: int,
        split: int,
        end: int,
        prev_base: str,
    ) -> float:
        """Exact codon-level Markov DP when D is fully deleted and N1 abuts N2 at ``split``."""
        if end <= start:
            return 0.0
        first_c = start // 3
        last_c = (end - 1) // 3
        state = np.full(4, -np.inf, dtype=np.float64)
        state[NT_TO_INDEX[prev_base]] = 0.0
        for c_idx in range(first_c, last_c + 1):
            c_start = c_idx * 3
            new_state = np.full(4, -np.inf, dtype=np.float64)
            for codon in codon_sets[c_idx]:
                ok = True
                for lk in range(3):
                    pos = c_start + lk
                    if pos in fixed_nt and fixed_nt[pos] != codon[lk]:
                        ok = False
                        break
                if not ok:
                    continue
                lo = max(start, c_start)
                hi = min(end, c_start + 3)
                cur_vec = state.copy()
                for pos in range(lo, hi):
                    bi = NT_TO_INDEX[codon[pos - c_start]]
                    mat = self._log_markov_vd if pos < split else self._log_markov_dj
                    step_val = float(logsumexp(cur_vec + mat[:, bi]))
                    cur_vec[:] = -np.inf
                    cur_vec[bi] = step_val
                new_state = np.logaddexp(new_state, cur_vec)
            state = new_state
        total = float(logsumexp(state))
        return total if np.isfinite(total) else _LOG_EPS

    def sample_repertoire(
        self,
        n_clonotypes: int,
        *,
        total_reads: int = 5000,
        zipf_exponent: float = 1.05,
        rng: np.random.Generator | None = None,
        compute_pgen: bool = True,
    ) -> list[TCRRecord]:
        """Generate a synthetic productive TCR-beta repertoire with power-law clonal expansion."""
        gen = rng if rng is not None else np.random.default_rng(42)
        seen_nt: dict[str, RecombinationEvent] = {}
        attempts = 0
        while len(seen_nt) < n_clonotypes and attempts < n_clonotypes * 30:
            ev = self.sample_event(gen, productive_only=True)
            attempts += 1
            if ev.cdr3_nt not in seen_nt:
                seen_nt[ev.cdr3_nt] = ev

        events = list(seen_nt.values())
        k = len(events)
        ranks = np.arange(1, k + 1, dtype=np.float64)
        weights = ranks ** (-zipf_exponent)
        weights /= weights.sum()
        counts = gen.multinomial(max(k, total_reads - k), weights) + 1
        total = int(counts.sum())

        v_cdr_lookup = {name: (c1, c2) for name, _, c1, c2, _ in self.v_genes}
        records: list[TCRRecord] = []
        for idx, (ev, cnt) in enumerate(zip(events, counts)):
            c1, c2 = v_cdr_lookup.get(ev.v_gene, ("SGHRS", "YFSETQ"))
            p_nt = (
                self.pgen_nucleotide_exact(ev.cdr3_nt, v_gene=ev.v_gene, j_gene=ev.j_gene)
                if compute_pgen
                else 0.0
            )
            records.append(
                TCRRecord(
                    clonotype_id=f"CLN{idx + 1:04d}",
                    cdr3_nt=ev.cdr3_nt,
                    cdr3_aa=ev.cdr3_aa,
                    v_gene=ev.v_gene,
                    j_gene=ev.j_gene,
                    d_gene=ev.d_gene,
                    count=int(cnt),
                    frequency=float(cnt / total),
                    productive=True,
                    pgen_nt=p_nt,
                    pgen_aa=0.0,
                    cdr1_aa=c1,
                    cdr2_aa=c2,
                )
            )
        records.sort(key=lambda r: r.count, reverse=True)
        return records


def compute_diversity_metrics(records: list[TCRRecord]) -> DiversityMetrics:
    """Compute Shannon, Pielou, Simpson, Hill spectrum, and Chao1 diversity metrics.

    Invariant: Hill numbers satisfy ``^0 D >= ^0.5 D >= ^1 D >= ^2 D >= ^inf D``.
    """
    counts = np.array([r.count for r in records if r.count > 0], dtype=np.float64)
    if counts.size == 0:
        raise ValueError("Repertoire must contain at least one clonotype with positive count")
    n_reads = int(counts.sum())
    n_clonotypes = int(counts.size)
    probs = counts / counts.sum()

    shannon_nats = float(-np.sum(probs * np.log(np.clip(probs, 1e-30, 1.0))))
    shannon_bits = float(shannon_nats / np.log(2.0))
    max_bits = float(np.log2(n_clonotypes)) if n_clonotypes > 1 else 1.0
    pielou = float(shannon_bits / max_bits) if n_clonotypes > 1 else 1.0
    clonality = float(1.0 - pielou)
    sum_p2 = float(np.sum(probs ** 2))
    gini_simpson = float(1.0 - sum_p2)
    inv_simpson = float(1.0 / max(sum_p2, 1e-30))
    p_max = float(np.max(probs))

    hill_0 = float(n_clonotypes)
    hill_05 = float((np.sum(probs ** 0.5)) ** 2)
    hill_1 = float(np.exp(shannon_nats))
    hill_2 = inv_simpson
    hill_inf = float(1.0 / max(p_max, 1e-30))

    f1 = int(np.sum(counts == 1))
    f2 = int(np.sum(counts == 2))
    if f2 > 0:
        chao1 = float(n_clonotypes + (f1 * f1) / (2.0 * f2))
    else:
        chao1 = float(n_clonotypes + (f1 * (f1 - 1)) / 2.0)

    sorted_p = np.sort(probs)[::-1]
    top_10 = float(np.sum(sorted_p[: min(10, sorted_p.size)]))

    return DiversityMetrics(
        n_reads=n_reads,
        n_clonotypes=n_clonotypes,
        shannon_entropy_bits=shannon_bits,
        pielou_evenness=pielou,
        gini_simpson=gini_simpson,
        inverse_simpson=inv_simpson,
        clonality=clonality,
        hill_numbers={
            "q=0": hill_0,
            "q=0.5": hill_05,
            "q=1": hill_1,
            "q=2": hill_2,
            "q=inf": hill_inf,
        },
        chao1_richness=chao1,
        top_10_fraction=top_10,
    )


def morisita_horn_overlap(rep_a: list[TCRRecord], rep_b: list[TCRRecord]) -> float:
    """Compute Morisita-Horn abundance-weighted clonal overlap in ``[0, 1]``."""
    map_a: dict[str, int] = {}
    map_b: dict[str, int] = {}
    for r in rep_a:
        map_a[r.cdr3_aa] = map_a.get(r.cdr3_aa, 0) + r.count
    for r in rep_b:
        map_b[r.cdr3_aa] = map_b.get(r.cdr3_aa, 0) + r.count
    na = float(sum(map_a.values()))
    nb = float(sum(map_b.values()))
    if na <= 0 or nb <= 0:
        return 0.0
    shared = set(map_a) & set(map_b)
    num = 2.0 * sum((map_a[k] / na) * (map_b[k] / nb) for k in shared)
    da = sum((v / na) ** 2 for v in map_a.values())
    db = sum((v / nb) ** 2 for v in map_b.values())
    return float(num / max(da + db, 1e-30))


def jaccard_overlap(rep_a: list[TCRRecord], rep_b: list[TCRRecord]) -> float:
    """Compute unweighted clonotype Jaccard similarity in ``[0, 1]``."""
    set_a = {r.cdr3_aa for r in rep_a}
    set_b = {r.cdr3_aa for r in rep_b}
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def vj_usage_matrix(
    records: list[TCRRecord],
) -> tuple[list[str], list[str], np.ndarray]:
    """Compute normalized V-gene x J-gene abundance matrix across a repertoire."""
    v_labels = [g[0] for g in TRBV_GERMLINE]
    j_labels = [g[0] for g in TRBJ_GERMLINE]
    v_idx = {v: i for i, v in enumerate(v_labels)}
    j_idx = {j: i for i, j in enumerate(j_labels)}
    mat = np.zeros((len(v_labels), len(j_labels)), dtype=np.float64)
    for r in records:
        if r.v_gene in v_idx and r.j_gene in j_idx:
            mat[v_idx[r.v_gene], j_idx[r.j_gene]] += float(max(r.count, 1))
    total = float(mat.sum())
    if total > 0.0:
        mat /= total
    return v_labels, j_labels, mat
