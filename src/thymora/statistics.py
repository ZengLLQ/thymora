"""Statistical testing, ranking metrics, bootstrap CIs, and Sobol/Morris sensitivity.

Implements:
- Exact Fisher two-sided test (hypergeometric log-factorial).
- Beta-binomial overdispersion likelihood-ratio test for clonal expansion.
- Benjamini-Hochberg FDR multiple-testing correction.
- Classification & ranking metrics: ROC-AUC, PR-AUC, NDCG@K, Spearman rho, Brier, ECE.
- Non-parametric bootstrap confidence intervals.
- Saltelli variance-based Sobol indices ``(S_i, S_Ti)`` and Morris elementary effects.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import chi2, spearmanr

from .types import DifferentialAbundanceResult, SensitivityReport, TCRRecord


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -np.inf
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test p-value for a 2x2 contingency table ``[[a, b], [c, d]]``."""
    row1 = a + b
    row2 = c + d
    col1 = a + c
    n = row1 + row2
    if n <= 0:
        return 1.0
    denom = _log_comb(n, col1)
    k_min = max(0, col1 - row2)
    k_max = min(row1, col1)
    log_p_obs = _log_comb(row1, a) + _log_comb(row2, col1 - a) - denom
    p_obs = float(np.exp(log_p_obs))
    tol = p_obs * (1.0 + 1e-7)
    p_sum = 0.0
    for k in range(k_min, k_max + 1):
        pk = float(np.exp(_log_comb(row1, k) + _log_comb(row2, col1 - k) - denom))
        if pk <= tol:
            p_sum += pk
    return float(np.clip(p_sum, 0.0, 1.0))


def beta_binomial_expansion_pvalue(
    k_pre: int,
    n_pre: int,
    k_post: int,
    n_post: int,
    *,
    overdispersion: float = 0.002,
) -> float:
    """Likelihood-ratio test comparing shared vs separate beta-binomial clone frequencies."""
    if n_pre <= 0 or n_post <= 0 or (k_pre == 0 and k_post == 0):
        return 1.0
    # Convert overdispersion rho in (0, 1) to Beta concentration M = (1 - rho) / rho
    rho = float(np.clip(overdispersion, 1e-5, 0.25))
    conc = (1.0 - rho) / rho

    def _bb_ll(k: int, n: int, p: float) -> float:
        p_c = float(np.clip(p, 1e-6, 1.0 - 1e-6))
        a = p_c * conc
        b = (1.0 - p_c) * conc
        return float(_log_comb(n, k) + betaln(k + a, n - k + b) - betaln(a, b))

    p_null = (k_pre + k_post) / float(n_pre + n_post)
    p1 = k_pre / float(n_pre)
    p2 = k_post / float(n_post)

    ll0 = _bb_ll(k_pre, n_pre, p_null) + _bb_ll(k_post, n_post, p_null)
    ll1 = _bb_ll(k_pre, n_pre, p1) + _bb_ll(k_post, n_post, p2)
    lrt = max(0.0, 2.0 * (ll1 - ll0))
    return float(np.clip(1.0 - chi2.cdf(lrt, df=1), 0.0, 1.0))


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute step-up Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.clip(np.asarray(p_values, dtype=np.float64), 0.0, 1.0)
    order = np.argsort(arr)
    ranked = arr[order]
    q_ranked = np.empty(m, dtype=np.float64)
    running = 1.0
    for i in range(m - 1, -1, -1):
        val = float(ranked[i] * m / float(i + 1))
        running = min(running, val)
        q_ranked[i] = running
    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = np.clip(q_ranked, 0.0, 1.0)
    return [float(v) for v in q_out]


def differential_clonal_abundance(
    pre_rep: list[TCRRecord],
    post_rep: list[TCRRecord],
    *,
    fdr_alpha: float = 0.05,
    min_log2_fc: float = 1.0,
) -> list[DifferentialAbundanceResult]:
    """Identify significantly expanded TCR clonotypes between pre- and post-therapy samples."""
    pre_counts: dict[str, int] = {}
    post_counts: dict[str, int] = {}
    for r in pre_rep:
        pre_counts[r.cdr3_aa] = pre_counts.get(r.cdr3_aa, 0) + r.count
    for r in post_rep:
        post_counts[r.cdr3_aa] = post_counts.get(r.cdr3_aa, 0) + r.count

    n_pre = sum(pre_counts.values())
    n_post = sum(post_counts.values())
    all_ids = sorted(set(pre_counts) | set(post_counts))
    raw_rows: list[tuple[str, int, int, float, float, float, float, float]] = []
    bb_ps: list[float] = []

    eps_pre = 0.5 / max(n_pre, 1)
    eps_post = 0.5 / max(n_post, 1)
    for cid in all_ids:
        k1 = pre_counts.get(cid, 0)
        k2 = post_counts.get(cid, 0)
        f1 = k1 / max(n_pre, 1)
        f2 = k2 / max(n_post, 1)
        lfc = float(np.log2((f2 + eps_post) / (f1 + eps_pre)))
        fp = fisher_exact_two_sided(k1, n_pre - k1, k2, n_post - k2)
        bp = beta_binomial_expansion_pvalue(k1, n_pre, k2, n_post)
        raw_rows.append((cid, k1, k2, f1, f2, lfc, fp, bp))
        bb_ps.append(bp)

    q_vals = benjamini_hochberg(bb_ps)
    results: list[DifferentialAbundanceResult] = []
    for row, qv in zip(raw_rows, q_vals):
        cid, k1, k2, f1, f2, lfc, fp, bp = row
        results.append(
            DifferentialAbundanceResult(
                clonotype_id=cid,
                count_pre=k1,
                count_post=k2,
                freq_pre=f1,
                freq_post=f2,
                log2_fc=lfc,
                fisher_p=fp,
                beta_binom_p=bp,
                q_value_bh=qv,
                expanded=(qv <= fdr_alpha and lfc >= min_log2_fc),
            )
        )
    results.sort(key=lambda r: (not r.expanded, r.q_value_bh, -r.log2_fc))
    return results


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact tie-aware ROC-AUC using the Mann-Whitney U rank statistic."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys)
    sorted_s = ys[order]
    ranks = np.empty_like(sorted_s)
    i = 0
    n = ys.size
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i: j + 1] = avg_rank
        i = j + 1
    orig_ranks = np.empty_like(ranks)
    orig_ranks[order] = ranks
    sum_pos_ranks = float(np.sum(orig_ranks[yt == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def roc_curve_points(
    y_true: np.ndarray, y_score: np.ndarray, n_points: int = 25
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(fpr, tpr)`` arrays along sorted score thresholds for plotting."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    thresholds = np.linspace(float(ys.max()) + 1e-9, float(ys.min()) - 1e-9, n_points)
    n_pos = max(int(np.sum(yt == 1)), 1)
    n_neg = max(int(np.sum(yt == 0)), 1)
    fprs: list[float] = []
    tprs: list[float] = []
    for thr in thresholds:
        pred = ys >= thr
        tp = float(np.sum(pred & (yt == 1)))
        fp = float(np.sum(pred & (yt == 0)))
        tprs.append(tp / n_pos)
        fprs.append(fp / n_neg)
    return np.array(fprs, dtype=np.float64), np.array(tprs, dtype=np.float64)


def average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute PR-AUC (average precision across positive recalls)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-ys)
    tp_cum = np.cumsum(yt[order] == 1)
    denom = np.arange(1, yt.size + 1, dtype=np.float64)
    prec = tp_cum / denom
    return float(np.sum(prec[yt[order] == 1]) / n_pos)


def ndcg_at_k(relevances: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank cutoff ``k``."""
    rel = np.asarray(relevances, dtype=np.float64)
    sc = np.asarray(scores, dtype=np.float64)
    cutoff = min(k, rel.size)
    if cutoff == 0:
        return 0.0
    pred_order = np.argsort(-sc)[:cutoff]
    ideal_order = np.argsort(-rel)[:cutoff]
    discounts = np.log2(np.arange(2, cutoff + 2, dtype=np.float64))
    dcg = float(np.sum((2.0 ** rel[pred_order] - 1.0) / discounts))
    idcg = float(np.sum((2.0 ** rel[ideal_order] - 1.0) / discounts))
    if idcg <= 1e-12:
        return 0.0
    return float(dcg / idcg)


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation coefficient safely."""
    res = spearmanr(x, y)
    val = float(res.statistic)
    return 0.0 if np.isnan(val) else val


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute mean squared probabilistic calibration error (Brier score)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((yp - yt) ** 2))


def bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute non-parametric bootstrap estimate and ``(1 - alpha)`` percentile CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    point = float(stat_fn(arr))
    boot_stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = arr[rng.integers(0, arr.size, size=arr.size)]
        boot_stats[b] = float(stat_fn(sample))
    lo = float(np.quantile(boot_stats, 0.5 * alpha))
    hi = float(np.quantile(boot_stats, 1.0 - 0.5 * alpha))
    return point, lo, hi


def _latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified Latin Hypercube sample in ``[0, 1]^{n x d}``."""
    out = np.empty((n, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n)
        out[:, j] = (perm + rng.random(n)) / float(n)
    return out


def sobol_and_morris_sensitivity(
    model_fn: Callable[[np.ndarray], float],
    bounds: list[tuple[str, float, float]],
    *,
    n_sobol: int = 64,
    n_morris_trajectories: int = 12,
    seed: int = 42,
) -> SensitivityReport:
    """Compute variance-based Saltelli Sobol ``(S_i, S_Ti)`` and Morris ``(mu*, sigma)``.

    Uses stratified Latin Hypercube matrices ``A`` and ``B`` with Jansen (1999)
    estimators ensuring bounded, low-variance total-order indices ``S_Ti >= 0``.
    """
    rng = np.random.default_rng(seed)
    names = [b[0] for b in bounds]
    lo = np.array([b[1] for b in bounds], dtype=np.float64)
    hi = np.array([b[2] for b in bounds], dtype=np.float64)
    d = len(bounds)

    def _scale(u: np.ndarray) -> np.ndarray:
        return np.asarray(lo + u * (hi - lo), dtype=np.float64)

    baseline = float(model_fn(0.5 * (lo + hi)))
    ua = _latin_hypercube(n_sobol, d, rng)
    ub = _latin_hypercube(n_sobol, d, rng)
    ya = np.array([model_fn(_scale(ua[i])) for i in range(n_sobol)], dtype=np.float64)
    yb = np.array([model_fn(_scale(ub[i])) for i in range(n_sobol)], dtype=np.float64)
    y_all = np.concatenate([ya, yb])
    var_y = float(np.var(y_all))
    if var_y < 1e-18:
        zeros = {name: 0.0 for name in names}
        return SensitivityReport(names, zeros, zeros, zeros, zeros, baseline, n_sobol)

    s1: dict[str, float] = {}
    st: dict[str, float] = {}
    for j, name in enumerate(names):
        u_ab = ua.copy()
        u_ab[:, j] = ub[:, j]
        y_ab = np.array([model_fn(_scale(u_ab[i])) for i in range(n_sobol)], dtype=np.float64)
        # Saltelli (2010) first-order & Jansen (1999) total-order estimators
        s1_val = float(np.mean(yb * (y_ab - ya)) / var_y)
        st_val = float(0.5 * np.mean((ya - y_ab) ** 2) / var_y)
        s1[name] = float(np.clip(s1_val, 0.0, 1.0))
        st[name] = float(max(s1[name], min(1.0, st_val)))

    # Morris elementary effects screening
    delta = 0.25
    ee_map: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(n_morris_trajectories):
        u0 = rng.uniform(0.0, 1.0 - delta, size=d)
        f0 = float(model_fn(_scale(u0)))
        order = rng.permutation(d)
        u_cur = u0.copy()
        f_cur = f0
        for j_np in order:
            jj = int(j_np)
            u_next = u_cur.copy()
            u_next[jj] = min(1.0, u_cur[jj] + delta)
            step = u_next[jj] - u_cur[jj]
            if step <= 1e-9:
                continue
            f_next = float(model_fn(_scale(u_next)))
            ee_map[names[jj]].append((f_next - f_cur) / step)
            u_cur = u_next
            f_cur = f_next

    mu_star = {name: float(np.mean(np.abs(v))) if v else 0.0 for name, v in ee_map.items()}
    sigma = {name: float(np.std(v)) if v else 0.0 for name, v in ee_map.items()}

    return SensitivityReport(
        parameter_names=names,
        sobol_s1=s1,
        sobol_st=st,
        morris_mu_star=mu_star,
        morris_sigma=sigma,
        baseline_output=baseline,
        n_samples=n_sobol,
    )
