"""Personalized tandem-minigene mRNA neoantigen vaccine cassette optimization.

Designs ordered poly-epitope mRNA constructs:
1. Submodular greedy + simulated-annealing epitope subset selection balancing
   aggregate Luksza immunogenicity, HLA allele Shannon coverage entropy (to
   hedge against single-allele LOH escape), and gene diversity.
2. Junctional neo-epitope scanner across every linker boundary for all patient
   HLA Class I alleles to prevent decoy/autoimmune cross-presentation.
3. Simulated-annealing + 2-opt epitope permutation and linker choice minimizing
   total junctional binding burden.
4. Human-codon-optimized mRNA synthesis diagnostics: GC content, Codon Adaptation
   Index (CAI), homopolymer runs, and hydrophobic aggregation alerts.
"""

from __future__ import annotations

import numpy as np

from .constants import VACCINE_LINKERS
from .mhc_binding import MHCBindingPredictor
from .sequences import (
    build_minigene_27mer,
    codon_adaptation_index,
    gc_content,
    gravy_hydropathy,
    max_homopolymer_run,
    reverse_translate_optimal,
)
from .types import JunctionalRisk, NeoantigenScore, SomaticMutation, VaccineCassette


def _allele_coverage_entropy(selected: list[NeoantigenScore], n_alleles: int) -> tuple[float, dict[str, int]]:
    counts: dict[str, int] = {}
    for s in selected:
        counts[s.best_allele] = counts.get(s.best_allele, 0) + 1
    total = float(sum(counts.values()))
    if total <= 0.0 or n_alleles <= 1:
        return 0.0, counts
    probs = np.array([v / total for v in counts.values()], dtype=np.float64)
    ent = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
    return ent / float(np.log2(n_alleles)), counts


def select_vaccine_epitopes(
    ranked_scores: list[NeoantigenScore],
    alleles: list[str],
    *,
    n_epitopes: int = 8,
    diversity_weight: float = 12.0,
) -> list[NeoantigenScore]:
    """Select an immunogenic, HLA-diverse subset via lazy-like greedy submodular gain."""
    if not ranked_scores:
        return []
    k = min(n_epitopes, len(ranked_scores))
    remaining = list(ranked_scores)
    selected: list[NeoantigenScore] = []
    seen_genes: set[str] = set()
    n_alleles = max(len(alleles), 1)

    for _ in range(k):
        best_idx = 0
        best_gain = -1.0e12
        cur_ent, _ = _allele_coverage_entropy(selected, n_alleles)
        for idx, cand in enumerate(remaining):
            trial = selected + [cand]
            new_ent, _ = _allele_coverage_entropy(trial, n_alleles)
            gene_bonus = 3.5 if cand.candidate.gene not in seen_genes else 0.0
            gain = cand.priority_score + diversity_weight * (new_ent - cur_ent) + gene_bonus
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        seen_genes.add(chosen.candidate.gene)
    return selected


def scan_junction_risks(
    left_id: str,
    left_minigene: str,
    right_id: str,
    right_minigene: str,
    linker: str,
    alleles: list[str],
    predictor: MHCBindingPredictor,
    *,
    kd_threshold_nm: float = 500.0,
    lengths: tuple[int, ...] = (8, 9, 10),
    cache: dict[tuple[str, str], float] | None = None,
) -> tuple[list[JunctionalRisk], float]:
    """Scan all synthetic peptides spanning a junction ``left | linker | right``.

    Only peptides containing at least one residue outside a single native
    minigene (i.e., crossing a linker or fusion seam) are scored as spurious
    junctional risks.
    """
    seam = left_minigene[-10:] + linker + right_minigene[:10]
    left_end = min(10, len(left_minigene))
    right_start = left_end + len(linker)
    risks: list[JunctionalRisk] = []
    total_risk = 0.0

    for k in lengths:
        for start in range(0, len(seam) - k + 1):
            end = start + k
            # Must cross out of left minigene or into right minigene across the seam
            pure_left = end <= left_end
            pure_right = start >= right_start
            if pure_left or pure_right:
                continue
            pep = seam[start:end]
            for allele in alleles:
                key = (pep, allele)
                if cache is not None and key in cache:
                    kd = cache[key]
                else:
                    kd = predictor.predict(pep, allele).kd_nm
                    if cache is not None:
                        cache[key] = kd
                if kd < kd_threshold_nm:
                    # Continuous penalty rises steeply below 50 nM
                    r_val = float(np.clip(np.log10(kd_threshold_nm / max(kd, 1.0)), 0.0, 3.0))
                    total_risk += r_val
                    risks.append(
                        JunctionalRisk(
                            left_epitope_id=left_id,
                            right_epitope_id=right_id,
                            linker=linker,
                            peptide=pep,
                            allele=allele,
                            kd_nm=kd,
                            risk_score=r_val,
                        )
                    )
    return risks, float(total_risk)


def _evaluate_junction_pair_cache(
    order: list[int],
    linker_choices: list[str],
    ids: list[str],
    minigenes: list[str],
    alleles: list[str],
    predictor: MHCBindingPredictor,
    pair_cache: dict[tuple[int, int, str], tuple[list[JunctionalRisk], float]],
    pep_cache: dict[tuple[str, str], float],
) -> float:
    total = 0.0
    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        lk = linker_choices[i]
        key = (a, b, lk)
        if key not in pair_cache:
            pair_cache[key] = scan_junction_risks(
                ids[a], minigenes[a], ids[b], minigenes[b], lk, alleles, predictor, cache=pep_cache
            )
        total += pair_cache[key][1]
    return float(total)


def optimize_vaccine_cassette(
    ranked_scores: list[NeoantigenScore],
    mutations: list[SomaticMutation],
    alleles: list[str],
    *,
    predictor: MHCBindingPredictor | None = None,
    n_epitopes: int = 8,
    candidate_linkers: tuple[str, ...] = ("GGSGGS", "GPGPG", "AAY", "NONE"),
    sa_steps: int = 180,
    seed: int = 42,
) -> VaccineCassette:
    """Construct and optimize a junction-minimized tandem-minigene mRNA vaccine cassette.

    Uses simulated annealing with swap, 2-opt segment reversal, and linker
    mutation moves over pre-cached junctional risk matrices.
    """
    if not ranked_scores:
        raise ValueError("ranked_scores must contain at least one candidate neoantigen")
    mhc = predictor if predictor is not None else MHCBindingPredictor(alleles=alleles, seed=seed)
    mut_map = {m.mutation_id: m for m in mutations}
    selected = select_vaccine_epitopes(ranked_scores, alleles, n_epitopes=n_epitopes)

    ids = [s.candidate.candidate_id for s in selected]
    minigenes = [
        build_minigene_27mer(mut_map[s.candidate.mutation_id])
        if s.candidate.mutation_id in mut_map
        else (s.candidate.n_flank + s.candidate.mut_peptide + s.candidate.c_flank)
        for s in selected
    ]
    n = len(selected)
    resolved_linkers = [VACCINE_LINKERS.get(lk, lk) for lk in candidate_linkers]
    pair_cache: dict[tuple[int, int, str], tuple[list[JunctionalRisk], float]] = {}
    pep_cache: dict[tuple[str, str], float] = {}

    # Unoptimized baseline: input priority order with direct fusion (or first linker)
    base_order = list(range(n))
    if "" in resolved_linkers:
        base_linkers = [""] * max(0, n - 1)
    else:
        base_linkers = [resolved_linkers[0]] * max(0, n - 1)
    unopt_risk = _evaluate_junction_pair_cache(
        base_order, base_linkers, ids, minigenes, alleles, mhc, pair_cache, pep_cache
    )

    rng = np.random.default_rng(seed)
    cur_order = list(base_order)
    cur_linkers = [resolved_linkers[0] for _ in range(max(0, n - 1))]
    cur_cost = _evaluate_junction_pair_cache(
        cur_order, cur_linkers, ids, minigenes, alleles, mhc, pair_cache, pep_cache
    )
    best_order = list(cur_order)
    best_linkers = list(cur_linkers)
    best_cost = cur_cost

    if n > 1:
        t_start = max(1.5, 0.35 * max(unopt_risk, 1.0))
        t_end = 0.04
        for step in range(sa_steps):
            frac = step / max(sa_steps - 1, 1)
            temp = t_start * ((t_end / t_start) ** frac)
            cand_order = list(cur_order)
            cand_linkers = list(cur_linkers)

            move = float(rng.random())
            if move < 0.42:
                pair = rng.choice(n, size=2, replace=False)
                a_idx, b_idx = int(pair[0]), int(pair[1])
                cand_order[a_idx], cand_order[b_idx] = cand_order[b_idx], cand_order[a_idx]
            elif move < 0.72:
                a_idx, b_idx = sorted(int(v) for v in rng.choice(n, size=2, replace=False))
                cand_order[a_idx: b_idx + 1] = reversed(cand_order[a_idx: b_idx + 1])
            else:
                pos = int(rng.integers(0, n - 1))
                cand_linkers[pos] = resolved_linkers[int(rng.integers(0, len(resolved_linkers)))]

            cand_cost = _evaluate_junction_pair_cache(
                cand_order, cand_linkers, ids, minigenes, alleles, mhc, pair_cache, pep_cache
            )
            delta = cand_cost - cur_cost
            if delta <= 0.0 or float(rng.random()) < float(np.exp(-delta / max(temp, 1e-6))):
                cur_order = cand_order
                cur_linkers = cand_linkers
                cur_cost = cand_cost
                if cand_cost < best_cost:
                    best_order = list(cand_order)
                    best_linkers = list(cand_linkers)
                    best_cost = cand_cost

        # Deterministic 2-opt polishing pass for local optimality
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    trial = best_order[:i] + list(reversed(best_order[i: j + 1])) + best_order[j + 1:]
                    t_cost = _evaluate_junction_pair_cache(
                        trial, best_linkers, ids, minigenes, alleles, mhc, pair_cache, pep_cache
                    )
                    if t_cost < best_cost - 1e-9:
                        best_order = trial
                        best_cost = t_cost
                        improved = True

    final_ids = [ids[idx] for idx in best_order]
    final_minigenes = [minigenes[idx] for idx in best_order]
    final_risks: list[JunctionalRisk] = []
    for i in range(n - 1):
        r_list, _ = pair_cache[(best_order[i], best_order[i + 1], best_linkers[i])]
        final_risks.extend(r_list)
    final_risks.sort(key=lambda r: r.risk_score, reverse=True)

    pieces: list[str] = []
    for i in range(n):
        pieces.append(final_minigenes[i])
        if i < n - 1:
            pieces.append(best_linkers[i])
    protein_seq = "".join(pieces)
    mrna_seq = reverse_translate_optimal(protein_seq)
    gc = gc_content(mrna_seq)
    cai = codon_adaptation_index(mrna_seq)
    homopoly = max_homopolymer_run(mrna_seq)
    hydro = gravy_hydropathy(protein_seq)

    warnings: list[str] = []
    if not (0.45 <= gc <= 0.68):
        warnings.append(f"GC content {gc:.3f} outside preferred manufacturing window [0.45, 0.68]")
    if homopoly >= 7:
        warnings.append(f"Homopolymer nucleotide run of length {homopoly} detected")
    if hydro > 0.6:
        warnings.append(f"Elevated hydrophobic GRAVY index ({hydro:.2f}) may impair solubility")
    if any(r.kd_nm <= 50.0 for r in final_risks):
        n_strong = sum(1 for r in final_risks if r.kd_nm <= 50.0)
        warnings.append(f"{n_strong} residual strong-binding junctional neo-epitope(s) remain")

    ent, counts = _allele_coverage_entropy(selected, max(len(alleles), 1))
    total_priority = float(sum(s.priority_score for s in selected))
    reduction_pct = (
        float(100.0 * (unopt_risk - best_cost) / unopt_risk) if unopt_risk > 1e-9 else 0.0
    )

    return VaccineCassette(
        epitope_order=final_ids,
        minigenes=final_minigenes,
        linkers=best_linkers,
        protein_sequence=protein_seq,
        mrna_sequence=mrna_seq,
        gc_content=gc,
        cai_score=cai,
        total_priority_score=total_priority,
        hla_coverage_entropy=ent,
        hla_allele_counts=counts,
        junctional_risks=final_risks,
        total_junction_risk=best_cost,
        unoptimized_junction_risk=unopt_risk,
        junction_reduction_pct=reduction_pct,
        warnings=warnings,
    )
