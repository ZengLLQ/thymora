"""Pure-NumPy bilinear interaction neural network with analytical backpropagation.

Implements a pan-allele peptide-MHC binding free-energy encoder without any
external deep-learning runtime dependency:
- Peptide tower: ``Linear -> GELU -> Linear``
- HLA pseudo-sequence tower: ``Linear -> GELU -> Linear``
- Interaction head: Hadamard/bilinear dot product + residual linear readout
- Optimizer: AdamW with bias correction, decoupled weight decay, and gradient clipping
- Verification: central finite-difference gradient checker for all parameter tensors
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

_INV_SQRT2 = 1.0 / np.sqrt(2.0)
_INV_SQRT2PI = 1.0 / np.sqrt(2.0 * np.pi)


def is_torch_available() -> bool:
    """Check whether optional PyTorch acceleration is installed."""
    try:
        import importlib.util
        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit activation ``x * Phi(x)``."""
    out = 0.5 * x * (1.0 + erf(x * _INV_SQRT2))
    return np.asarray(out, dtype=np.float64)


def gelu_grad(x: np.ndarray) -> np.ndarray:
    """Exact derivative of GELU: ``Phi(x) + x * phi(x)``."""
    cdf = 0.5 * (1.0 + erf(x * _INV_SQRT2))
    pdf = _INV_SQRT2PI * np.exp(-0.5 * np.clip(x * x, 0.0, 120.0))
    return np.asarray(cdf + x * pdf, dtype=np.float64)


class BilinearAffinityNet:
    """Pan-allele bilinear neural encoder predicting peptide-MHC ``dG`` (kcal/mol).

    Parameters
    ----------
    pep_dim : int
        Flattened peptide physicochemical feature dimension.
    hla_dim : int
        Flattened HLA binding-pocket pseudo-sequence feature dimension.
    hidden_dim : int
        Hidden layer width for both encoders.
    embed_dim : int
        Shared latent embedding width for bilinear interaction.
    seed : int
        Deterministic PRNG seed for Xavier/He parameter initialization.
    """

    def __init__(
        self,
        pep_dim: int,
        hla_dim: int,
        *,
        hidden_dim: int = 32,
        embed_dim: int = 16,
        seed: int = 42,
    ) -> None:
        self.pep_dim = pep_dim
        self.hla_dim = hla_dim
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim

        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "wp1": rng.normal(0.0, np.sqrt(2.0 / (pep_dim + hidden_dim)), (pep_dim, hidden_dim)),
            "bp1": np.zeros(hidden_dim, dtype=np.float64),
            "wp2": rng.normal(0.0, np.sqrt(2.0 / (hidden_dim + embed_dim)), (hidden_dim, embed_dim)),
            "bp2": np.zeros(embed_dim, dtype=np.float64),
            "wh1": rng.normal(0.0, np.sqrt(2.0 / (hla_dim + hidden_dim)), (hla_dim, hidden_dim)),
            "bh1": np.zeros(hidden_dim, dtype=np.float64),
            "wh2": rng.normal(0.0, np.sqrt(2.0 / (hidden_dim + embed_dim)), (hidden_dim, embed_dim)),
            "bh2": np.zeros(embed_dim, dtype=np.float64),
            "w_bi": rng.normal(0.0, 0.15, embed_dim),
            "w_skip": rng.normal(0.0, 0.05, pep_dim),
            "b_out": np.array([0.0], dtype=np.float64),
        }
        # AdamW moments
        self._m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step: int = 0

    def forward_with_cache(
        self, x_pep: np.ndarray, x_hla: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Forward pass returning predictions ``(B,)`` and activation cache for backprop."""
        p = self.params
        zp1 = x_pep @ p["wp1"] + p["bp1"]
        hp1 = gelu(zp1)
        ep = hp1 @ p["wp2"] + p["bp2"]

        zh1 = x_hla @ p["wh1"] + p["bh1"]
        hh1 = gelu(zh1)
        eh = hh1 @ p["wh2"] + p["bh2"]

        inter = ep * eh
        pred = inter @ p["w_bi"] + x_pep @ p["w_skip"] + p["b_out"][0]
        cache = {
            "x_pep": x_pep, "x_hla": x_hla,
            "zp1": zp1, "hp1": hp1, "ep": ep,
            "zh1": zh1, "hh1": hh1, "eh": eh,
            "inter": inter,
        }
        return pred, cache

    def predict(self, x_pep: np.ndarray, x_hla: np.ndarray) -> np.ndarray:
        """Predict binding free-energy residuals for batch ``(x_pep, x_hla)``."""
        pred, _ = self.forward_with_cache(x_pep, x_hla)
        return pred

    def mse_loss_and_grads(
        self,
        x_pep: np.ndarray,
        x_hla: np.ndarray,
        y_true: np.ndarray,
        *,
        l2_reg: float = 0.0,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Compute MSE loss (plus optional L2 penalty) and exact analytical gradients."""
        pred, c = self.forward_with_cache(x_pep, x_hla)
        n = float(x_pep.shape[0])
        err = pred - y_true
        mse = 0.5 * float(np.mean(err * err))
        reg = 0.0
        if l2_reg > 0.0:
            for k, val in self.params.items():
                if k.startswith("w"):
                    reg += 0.5 * l2_reg * float(np.sum(val * val))
        loss = mse + reg

        d_pred = err / n  # (B,)
        p = self.params
        grads: dict[str, np.ndarray] = {}

        grads["b_out"] = np.array([float(np.sum(d_pred))], dtype=np.float64)
        grads["w_skip"] = x_pep.T @ d_pred + l2_reg * p["w_skip"]
        grads["w_bi"] = c["inter"].T @ d_pred + l2_reg * p["w_bi"]

        d_inter = d_pred[:, None] * p["w_bi"][None, :]
        d_ep = d_inter * c["eh"]
        d_eh = d_inter * c["ep"]

        grads["bp2"] = np.sum(d_ep, axis=0)
        grads["wp2"] = c["hp1"].T @ d_ep + l2_reg * p["wp2"]
        d_hp1 = d_ep @ p["wp2"].T
        d_zp1 = d_hp1 * gelu_grad(c["zp1"])
        grads["bp1"] = np.sum(d_zp1, axis=0)
        grads["wp1"] = x_pep.T @ d_zp1 + l2_reg * p["wp1"]

        grads["bh2"] = np.sum(d_eh, axis=0)
        grads["wh2"] = c["hh1"].T @ d_eh + l2_reg * p["wh2"]
        d_hh1 = d_eh @ p["wh2"].T
        d_zh1 = d_hh1 * gelu_grad(c["zh1"])
        grads["bh1"] = np.sum(d_zh1, axis=0)
        grads["wh1"] = x_hla.T @ d_zh1 + l2_reg * p["wh1"]

        return loss, grads

    def _adamw_step(
        self,
        grads: dict[str, np.ndarray],
        *,
        lr: float,
        weight_decay: float,
        grad_clip: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self._step += 1
        total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
        scale = min(1.0, grad_clip / max(total_norm, 1e-12))
        bc1 = 1.0 - beta1 ** self._step
        bc2 = 1.0 - beta2 ** self._step

        for k, param in self.params.items():
            g = grads[k] * scale
            if k.startswith("w") and weight_decay > 0.0:
                param *= (1.0 - lr * weight_decay)
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g * g)
            m_hat = self._m[k] / bc1
            v_hat = self._v[k] / bc2
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(
        self,
        x_pep: np.ndarray,
        x_hla: np.ndarray,
        y_true: np.ndarray,
        *,
        epochs: int = 35,
        batch_size: int = 64,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        grad_clip: float = 5.0,
        seed: int = 42,
    ) -> list[float]:
        """Train network with mini-batch AdamW and cosine learning-rate annealing."""
        rng = np.random.default_rng(seed)
        n = x_pep.shape[0]
        history: list[float] = []
        for ep in range(epochs):
            perm = rng.permutation(n)
            cos_lr = lr * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(epochs, 1))))
            eff_lr = max(cos_lr, 0.05 * lr)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start: start + batch_size]
                loss, grads = self.mse_loss_and_grads(x_pep[idx], x_hla[idx], y_true[idx])
                self._adamw_step(grads, lr=eff_lr, weight_decay=weight_decay, grad_clip=grad_clip)
                ep_loss += loss
                n_batches += 1
            history.append(ep_loss / max(n_batches, 1))
        return history


def verify_gradients(
    net: BilinearAffinityNet,
    x_pep: np.ndarray,
    x_hla: np.ndarray,
    y_true: np.ndarray,
    *,
    eps: float = 1e-5,
    l2_reg: float = 1e-3,
) -> float:
    """Compare analytical backpropagation against central finite differences.

    Returns the maximum relative gradient error across all parameter entries.
    """
    _, ana_grads = net.mse_loss_and_grads(x_pep, x_hla, y_true, l2_reg=l2_reg)
    max_rel = 0.0
    for k, param in net.params.items():
        for idx in np.ndindex(param.shape):
            orig = float(param[idx])
            param[idx] = orig + eps
            l_plus, _ = net.mse_loss_and_grads(x_pep, x_hla, y_true, l2_reg=l2_reg)
            param[idx] = orig - eps
            l_minus, _ = net.mse_loss_and_grads(x_pep, x_hla, y_true, l2_reg=l2_reg)
            param[idx] = orig

            num_g = (l_plus - l_minus) / (2.0 * eps)
            ana_g = float(ana_grads[k][idx])
            denom = max(abs(num_g), abs(ana_g), 1e-6)
            rel = abs(num_g - ana_g) / denom
            if rel > max_rel:
                max_rel = rel
    return float(max_rel)
