"""MHC Class I binding thermodynamics (SMM + bilinear neural) and Gibbs motif deconvolution.

Combines:
1. Biophysical allele-specific anchor energy matrices (kcal/mol) mapped to
   exact Boltzmann dissociation constants ``Kd = 1e9 * exp(dG / RT)`` (nM).
2. Ridge-regularized Stabilized Matrix Method (SMM) PSSM regression solved in
   closed form via ``scipy.linalg.solve``.
3. Pan-allele pure-NumPy ``BilinearAffinityNet`` ensemble predictor trained on
   peptide physicochemical features paired with HLA contact-pocket pseudo-sequences.
4. Collapsed Dirichlet-multinomial Gibbs sampler for unsupervised
   immunopeptidome ligandome deconvolution into patient HLA-I alleles + trash cluster.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.special import gammaln, logsumexp

from .constants import (
    AA_TO_INDEX,
    AMINO_ACIDS,
    HLA_ALLELE_SPECS,
    N_AA,
    RT_PHYSIOLOGICAL_KCAL,
)
from .neural import BilinearAffinityNet
from .sequences import encode_sequence_features, one_hot_encode_peptide
from .types import BindingPrediction, DeconvolutionResult, validate_aa_sequence, validate_hla_allele

_MOTIF_LEN = 9
_MAX_PEP_LEN = 11
_KD_CAP_NM = 500_000.0
_BASE_DG_SHIFT = -1.15  # Calibrates optimal anchor binders to ~5-50 nM physiological scale


def delta_g_to_kd_nm(delta_g_kcal: float) -> float:
    """Convert binding free energy ``dG`` (kcal/mol, 1 M standard state) to ``Kd`` in nM."""
    exponent = float(np.clip(delta_g_kcal / RT_PHYSIOLOGICAL_KCAL, -30.0, 20.0))
    return float(min(_KD_CAP_NM, max(0.05, 1.0e9 * np.exp(exponent))))


def kd_nm_to_delta_g(kd_nm: float) -> float:
    """Convert dissociation constant ``Kd`` (nM) to binding free energy ``dG`` (kcal/mol)."""
    molar = max(kd_nm, 0.05) * 1.0e-9
    return float(RT_PHYSIOLOGICAL_KCAL * np.log(molar))


def canonicalize_to_9mer(peptide: str) -> str:
    """Project an 8-11mer MHC-I peptide onto a canonical 9-mer anchor register.

    Preserves P1-P3 (N-terminal B-pocket anchors) and C-terminal P-omega-1, P-omega
    (F-pocket anchor), compressing or padding the solvent-exposed central bulge.
    """
    seq = validate_aa_sequence(peptide, min_len=8, max_len=11, name="peptide")
    n = len(seq)
    if n == 9:
        return seq
    if n == 8:
        return seq[:4] + "G" + seq[4:]
    if n == 10:
        return seq[:4] + seq[5:]
    # n == 11: drop two innermost bulge residues
    return seq[:4] + seq[6:]


def biophysical_prior_dg(peptide: str, allele: str) -> float:
    """Evaluate baseline biophysical anchor energy ``dG`` (kcal/mol) for peptide-HLA pair."""
    valid_allele = validate_hla_allele(allele)
    core = canonicalize_to_9mer(peptide)
    spec = HLA_ALLELE_SPECS[valid_allele]
    anchors = spec["anchors"]
    assert isinstance(anchors, dict)
    dg = float(spec["background_bias"]) + _BASE_DG_SHIFT  # type: ignore[arg-type]

    for pos, table in anchors.items():
        if pos == 0:
            # Mild cumulative preference across central positions P4-P7
            for mid in range(3, 7):
                dg += float(table.get(core[mid], 0.0))
        else:
            p_idx = pos if pos >= 0 else _MOTIF_LEN + pos
            dg += float(table.get(core[p_idx], 0.0))

    # Mild entropic length penalty for non-9mer peptides
    raw_len = len(peptide.strip())
    if raw_len == 8:
        dg += 0.35
    elif raw_len == 10:
        dg += 0.20
    elif raw_len == 11:
        dg += 0.55
    return float(dg)


def build_allele_prior_pssm(allele: str) -> np.ndarray:
    """Construct a ``(9, 20)`` Dirichlet-normalized amino-acid probability motif per allele."""
    valid_allele = validate_hla_allele(allele)
    spec = HLA_ALLELE_SPECS[valid_allele]
    anchors = spec["anchors"]
    assert isinstance(anchors, dict)
    energy = np.zeros((_MOTIF_LEN, N_AA), dtype=np.float64)
    for pos, table in anchors.items():
        if pos == 0:
            continue
        p_idx = pos if pos >= 0 else _MOTIF_LEN + pos
        for aa, val in table.items():
            energy[p_idx, AA_TO_INDEX[aa]] = float(val)
    # Boltzmann distribution over amino acids at each pocket position
    logits = -energy / (1.15 * RT_PHYSIOLOGICAL_KCAL)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def sample_allele_peptides(
    allele: str,
    n_peptides: int,
    *,
    binder_fraction: float = 0.55,
    rng: np.random.Generator | None = None,
) -> tuple[list[str], np.ndarray]:
    """Generate synthetic peptide-``dG`` data grounded in an allele's anchor motif."""
    gen = rng if rng is not None else np.random.default_rng(42)
    valid_allele = validate_hla_allele(allele)
    pssm = build_allele_prior_pssm(valid_allele)
    peptides: list[str] = []
    dgs: list[float] = []
    n_bind = int(round(n_peptides * binder_fraction))
    for i in range(n_peptides):
        length = int(gen.choice([8, 9, 9, 9, 10, 11]))
        if i < n_bind:
            core = "".join(AMINO_ACIDS[int(gen.choice(N_AA, p=pssm[p]))] for p in range(_MOTIF_LEN))
            if length == 8:
                pep = core[:4] + core[5:]
            elif length == 9:
                pep = core
            elif length == 10:
                pep = core[:5] + AMINO_ACIDS[int(gen.integers(0, N_AA))] + core[5:]
            else:
                ins = "".join(AMINO_ACIDS[int(gen.integers(0, N_AA))] for _ in range(2))
                pep = core[:5] + ins + core[5:]
        else:
            pep = "".join(AMINO_ACIDS[int(gen.integers(0, N_AA))] for _ in range(length))
        true_dg = biophysical_prior_dg(pep, valid_allele)
        # Small non-additive cooperative pair coupling (mimicking pocket cross-talk)
        if pep[0] in ("K", "R") and pep[-1] in ("Y", "F", "L"):
            true_dg -= 0.45
        if len(pep) >= 6 and pep[2] in ("D", "E") and pep[4] in ("K", "R"):
            true_dg -= 0.35
        noisy_dg = true_dg + float(gen.normal(0.0, 0.38))
        peptides.append(pep)
        dgs.append(noisy_dg)
    return peptides, np.array(dgs, dtype=np.float64)


class SMMModel:
    """Ridge-regularized Stabilized Matrix Method (SMM) for single-allele ``dG`` regression."""

    def __init__(self, allele: str, *, l2_lambda: float = 2.5) -> None:
        self.allele = validate_hla_allele(allele)
        self.l2_lambda = l2_lambda
        self.weights: np.ndarray = np.zeros(_MOTIF_LEN * N_AA, dtype=np.float64)
        self.bias: float = 0.0
        self.fitted: bool = False

    def fit(self, peptides: list[str], target_dg: np.ndarray) -> None:
        """Fit closed-form ridge regression residuals over canonicalized 9-mer one-hot matrix."""
        x = np.vstack([one_hot_encode_peptide(canonicalize_to_9mer(p)) for p in peptides])
        y = np.asarray(target_dg, dtype=np.float64)
        prior_y = np.array([biophysical_prior_dg(p, self.allele) for p in peptides], dtype=np.float64)
        resid = y - prior_y
        self.bias = float(np.mean(resid))
        centered = resid - self.bias
        d = x.shape[1]
        a = x.T @ x + self.l2_lambda * np.eye(d, dtype=np.float64)
        b = x.T @ centered
        self.weights = solve(a, b, assume_a="pos")
        self.fitted = True

    def predict_dg(self, peptide: str) -> float:
        """Predict binding free energy ``dG`` (kcal/mol) combining anchor prior and SMM residual."""
        prior = biophysical_prior_dg(peptide, self.allele)
        if not self.fitted:
            return prior
        x = one_hot_encode_peptide(canonicalize_to_9mer(peptide))
        return float(prior + self.bias + x @ self.weights)


class MHCBindingPredictor:
    """Ensemble pan-allele predictor uniting SMM regression and ``BilinearAffinityNet``.

    Automatically trains calibrated per-allele SMM matrices and a shared neural
    bilinear interaction model on synthetic pocket-grounded training sets when
    no external binding data are supplied.
    """

    def __init__(
        self,
        alleles: list[str] | None = None,
        *,
        seed: int = 42,
        train_samples_per_allele: int = 220,
        neural_epochs: int = 26,
        ensemble_alpha: float = 0.55,
    ) -> None:
        self.alleles = [validate_hla_allele(a) for a in (alleles or list(HLA_ALLELE_SPECS))]
        self.ensemble_alpha = float(np.clip(ensemble_alpha, 0.0, 1.0))
        self.smm_models: dict[str, SMMModel] = {}
        self._hla_feat_cache: dict[str, np.ndarray] = {}
        self._background_dgs: dict[str, np.ndarray] = {}

        for a in self.alleles:
            pseudo = str(HLA_ALLELE_SPECS[a]["pseudo_seq"])
            self._hla_feat_cache[a] = encode_sequence_features(pseudo, target_len=12).reshape(-1)

        pep_dim = _MAX_PEP_LEN * 7
        hla_dim = 12 * 7
        self.net = BilinearAffinityNet(pep_dim, hla_dim, hidden_dim=28, embed_dim=14, seed=seed)
        self.training_loss: list[float] = []

        self._fit_default_ensemble(seed=seed, n_per_allele=train_samples_per_allele, epochs=neural_epochs)

    def _fit_default_ensemble(self, *, seed: int, n_per_allele: int, epochs: int) -> None:
        rng = np.random.default_rng(seed)
        all_xp: list[np.ndarray] = []
        all_xh: list[np.ndarray] = []
        all_resid: list[float] = []

        for allele in self.alleles:
            peps, y_dg = sample_allele_peptides(allele, n_per_allele, rng=rng)
            smm = SMMModel(allele, l2_lambda=3.0)
            smm.fit(peps, y_dg)
            self.smm_models[allele] = smm

            hf = self._hla_feat_cache[allele]
            for pep, y_val in zip(peps, y_dg):
                all_xp.append(encode_sequence_features(pep, target_len=_MAX_PEP_LEN).reshape(-1))
                all_xh.append(hf)
                all_resid.append(float(y_val - biophysical_prior_dg(pep, allele)))

            # Calibrate percentile-rank background against 300 random natural 9-mers
            bg_peps = [
                "".join(AMINO_ACIDS[int(rng.integers(0, N_AA))] for _ in range(_MOTIF_LEN))
                for _ in range(300)
            ]
            self._background_dgs[allele] = np.sort(
                np.array([smm.predict_dg(bp) for bp in bg_peps], dtype=np.float64)
            )

        x_pep = np.vstack(all_xp)
        x_hla = np.vstack(all_xh)
        y_res = np.array(all_resid, dtype=np.float64)
        self.training_loss = self.net.fit(
            x_pep, x_hla, y_res, epochs=epochs, batch_size=64, lr=3.5e-3, seed=seed
        )

    def predict(self, peptide: str, allele: str) -> BindingPrediction:
        """Predict MHC-I affinity, ``Kd`` (nM), percentile rank, and binder classification."""
        pep = validate_aa_sequence(peptide, min_len=8, max_len=11, name="peptide")
        valid_allele = validate_hla_allele(allele)
        prior = biophysical_prior_dg(pep, valid_allele)
        smm_dg = self.smm_models[valid_allele].predict_dg(pep) if valid_allele in self.smm_models else prior

        xp = encode_sequence_features(pep, target_len=_MAX_PEP_LEN).reshape(1, -1)
        pseudo = str(HLA_ALLELE_SPECS[valid_allele]["pseudo_seq"])
        xh = self._hla_feat_cache.get(
            valid_allele, encode_sequence_features(pseudo, target_len=12).reshape(-1)
        ).reshape(1, -1)
        neural_resid = float(self.net.predict(xp, xh)[0])
        neural_dg = prior + neural_resid

        ens_dg = float(self.ensemble_alpha * smm_dg + (1.0 - self.ensemble_alpha) * neural_dg)
        kd_nm = delta_g_to_kd_nm(ens_dg)

        bg = self._background_dgs.get(valid_allele)
        if bg is not None and bg.size > 0:
            pct_rank = float(100.0 * (np.searchsorted(bg, ens_dg) + 0.5) / (bg.size + 1.0))
        else:
            pct_rank = float(100.0 * (1.0 / (1.0 + np.exp(-(ens_dg + 7.2) / 1.2))))

        # Smooth logistic probability around 500 nM binding threshold (dG ~ -8.93 kcal/mol)
        binding_prob = float(1.0 / (1.0 + np.exp((ens_dg - (-8.93)) / 0.85)))
        if kd_nm <= 50.0:
            cls = "strong_binder"
        elif kd_nm <= 500.0:
            cls = "weak_binder"
        else:
            cls = "non_binder"

        return BindingPrediction(
            peptide=pep,
            allele=valid_allele,
            delta_g_kcal=ens_dg,
            kd_nm=kd_nm,
            percentile_rank=float(np.clip(pct_rank, 0.01, 99.99)),
            binding_prob=binding_prob,
            binder_class=cls,
            smm_dg_kcal=smm_dg,
            neural_dg_kcal=neural_dg,
        )

    def predict_best_allele(
        self, peptide: str, alleles: list[str]
    ) -> tuple[BindingPrediction, dict[str, float]]:
        """Evaluate peptide across all patient HLA alleles and return tightest binder."""
        preds = [self.predict(peptide, a) for a in alleles]
        affinities = {p.allele: p.kd_nm for p in preds}
        best = min(preds, key=lambda p: p.kd_nm)
        return best, affinities


def adjusted_rand_index(labels_true: list[int], labels_pred: list[int]) -> float:
    """Compute Hubert-Arabie Adjusted Rand Index in ``[-1, 1]`` for cluster agreement."""
    n = len(labels_true)
    if n < 2 or n != len(labels_pred):
        return 0.0
    classes = {c: i for i, c in enumerate(sorted(set(labels_true)))}
    clusters = {k: i for i, k in enumerate(sorted(set(labels_pred)))}
    cont = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    for t, p in zip(labels_true, labels_pred):
        cont[classes[t], clusters[p]] += 1

    def _comb2(x: np.ndarray | int) -> np.ndarray | float:
        return x * (x - 1) / 2.0

    sum_comb_c = float(np.sum(_comb2(cont)))
    sum_a = float(np.sum(_comb2(cont.sum(axis=1))))
    sum_b = float(np.sum(_comb2(cont.sum(axis=0))))
    total = float(_comb2(n))
    if total <= 0.0:
        return 0.0
    expected = (sum_a * sum_b) / total
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb_c - expected) < 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def pwm_information_content(pwm: np.ndarray) -> list[float]:
    """Compute position-wise Shannon information content (bits, max ``log2(20)``)."""
    max_bits = float(np.log2(N_AA))
    bits: list[float] = []
    for pos in range(pwm.shape[0]):
        row = np.clip(pwm[pos], 1e-12, 1.0)
        row = row / row.sum()
        ent = float(-np.sum(row * np.log2(row)))
        bits.append(float(max(0.0, max_bits - ent)))
    return bits


def gibbs_deconvolve_immunopeptidome(
    peptides: list[str],
    alleles: list[str],
    *,
    n_iterations: int = 80,
    burn_in: int = 30,
    alpha_prior: float = 0.25,
    prior_strength: float = 2.0,
    use_allele_priors: bool = True,
    trash_log_prob: float | None = None,
    true_labels: list[int] | None = None,
    seed: int = 42,
) -> DeconvolutionResult:
    """Deconvolve an unlabelled MS immunopeptidome into ``K`` HLA-I allele motifs + trash.

    Implements a collapsed Dirichlet-multinomial Gibbs sampler over canonicalized
    9-mer cores. Optional weak pseudocount priors anchor each cluster to its
    named HLA allele supertype without forcing ambiguous contaminant peptides.
    """
    if not peptides:
        raise ValueError("peptides list must be non-empty")
    valid_alleles = [validate_hla_allele(a) for a in alleles]
    k = len(valid_alleles)
    n = len(peptides)
    rng = np.random.default_rng(seed)

    cores = [canonicalize_to_9mer(p) for p in peptides]
    seq_idx = np.array([[AA_TO_INDEX[ch] for ch in c] for c in cores], dtype=np.int64)

    # Position-specific Dirichlet pseudocount tensors (K, 9, 20)
    base_pseudo = np.full((k, _MOTIF_LEN, N_AA), alpha_prior, dtype=np.float64)
    if use_allele_priors:
        for ki, allele in enumerate(valid_alleles):
            pssm = build_allele_prior_pssm(allele)
            base_pseudo[ki] += prior_strength * N_AA * pssm
    pseudo_sum = base_pseudo.sum(axis=2)  # (K, 9)

    # Uniform background log-likelihood for contaminant / trash cluster (index K)
    bg_log_prob = (
        float(_MOTIF_LEN * np.log(1.0 / N_AA)) if trash_log_prob is None else float(trash_log_prob)
    )

    counts = np.zeros((k, _MOTIF_LEN, N_AA), dtype=np.float64)
    cluster_n = np.zeros(k + 1, dtype=np.int64)
    assign = rng.integers(0, k + 1, size=n)

    for i in range(n):
        c = int(assign[i])
        cluster_n[c] += 1
        if c < k:
            for pos in range(_MOTIF_LEN):
                counts[c, pos, seq_idx[i, pos]] += 1.0

    pos_arange = np.arange(_MOTIF_LEN)
    gamma_dir = 1.0  # symmetric cluster mixing Dirichlet parameter
    post_accum = np.zeros((n, k + 1), dtype=np.float64)
    ll_trace: list[float] = []

    def _total_marginal_ll() -> float:
        ll = 0.0
        for ki in range(k):
            for pos in range(_MOTIF_LEN):
                tot = counts[ki, pos].sum() + pseudo_sum[ki, pos]
                ll += float(gammaln(pseudo_sum[ki, pos]) - gammaln(tot))
                ll += float(
                    np.sum(
                        gammaln(counts[ki, pos] + base_pseudo[ki, pos])
                        - gammaln(base_pseudo[ki, pos])
                    )
                )
        ll += float(cluster_n[k] * bg_log_prob)
        return ll

    for it in range(n_iterations):
        order = rng.permutation(n)
        for i_np in order:
            i = int(i_np)
            old_c = int(assign[i])
            cluster_n[old_c] -= 1
            aas = seq_idx[i]
            if old_c < k:
                counts[old_c, pos_arange, aas] -= 1.0

            log_p = np.empty(k + 1, dtype=np.float64)
            for ki in range(k):
                num = counts[ki, pos_arange, aas] + base_pseudo[ki, pos_arange, aas]
                den = cluster_n[ki] + pseudo_sum[ki]
                log_p[ki] = float(np.log(cluster_n[ki] + gamma_dir) + np.sum(np.log(num / den)))
            log_p[k] = float(np.log(cluster_n[k] + 0.5 * gamma_dir) + bg_log_prob)

            log_p -= float(logsumexp(log_p))
            probs = np.exp(log_p)
            new_c = int(rng.choice(k + 1, p=probs / probs.sum()))

            assign[i] = new_c
            cluster_n[new_c] += 1
            if new_c < k:
                counts[new_c, pos_arange, aas] += 1.0

            if it >= burn_in:
                post_accum[i] += probs

        ll_trace.append(_total_marginal_ll())

    denom = max(1, n_iterations - burn_in)
    posteriors = post_accum / float(denom)
    final_assign = [int(np.argmax(posteriors[i])) for i in range(n)]

    # Rebuild final PWMs and information content from posterior hard assignments
    pwms: dict[str, np.ndarray] = {}
    info_bits: dict[str, list[float]] = {}
    cluster_sizes: dict[str, int] = {}
    for ki, allele in enumerate(valid_alleles):
        mat = np.full((_MOTIF_LEN, N_AA), 0.1, dtype=np.float64)
        cnt_k = 0
        for i, a_idx in enumerate(final_assign):
            if a_idx == ki:
                cnt_k += 1
                for pos in range(_MOTIF_LEN):
                    mat[pos, seq_idx[i, pos]] += 1.0
        mat /= mat.sum(axis=1, keepdims=True)
        pwms[allele] = mat
        info_bits[allele] = pwm_information_content(mat)
        cluster_sizes[allele] = cnt_k
    cluster_sizes["contaminant"] = sum(1 for a_idx in final_assign if a_idx == k)

    eps = 1e-12
    entropies = -np.sum(np.clip(posteriors, eps, 1.0) * np.log2(np.clip(posteriors, eps, 1.0)), axis=1)
    mean_ent = float(np.mean(entropies))
    ari = adjusted_rand_index(true_labels, final_assign) if true_labels is not None else None

    return DeconvolutionResult(
        peptides=list(peptides),
        alleles=valid_alleles,
        assignments=final_assign,
        posteriors=posteriors,
        log_likelihood_trace=ll_trace,
        information_content_bits=info_bits,
        pwms=pwms,
        mean_posterior_entropy=mean_ent,
        cluster_sizes=cluster_sizes,
        purity_ari=ari,
    )
