"""Local Action Geometry, Signed Jacobian Alignment, and Tuned-Lens Analysis.

Environment-agnostic mechanistic analysis primitives supporting Reacher (d_a=2),
OGBench Cube (d_a=5), Push-T (d_a=2), and any action-conditioned JEPA world model:

* Matched finite-scale Gram discrepancy ``D_G``, top-1 / top-k principal angles,
  condition numbers ``kappa``, absolute gain ratio ``S_model / S_env``.
* Calibration references (Isotropic, Haar orthogonal rotation, derangement shuffle)
  and episode-cluster bootstrap 95% confidence intervals (seed 42, 2,000 draws).
* Held-out directional response WAPE (centered, one-sided, oracle gain, and
  non-oracle calibration-split gain rescaling).
* **Signed Jacobian Alignment** (``cos_signed`` and per-eigenvector ``c_k``),
  closing the sign-blindness gap of ``G = J^T J``.
* **Cross-scale Gram change** across encoder/predictor depths (``1e-3 -> 1e-2``).
* **AffineTunedLens**: ridge-regularized affine readout fit strictly on disjoint
  calibration episodes as a basis-alignment control for Logit-Lens.
* **CounterfactualBank**: typed loader for shared ``artifacts/banks/*_anchors_v1.npz``
  files (Reacher, Cube, Push-T).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Core Gram & Signed-Jacobian Metrics
# ---------------------------------------------------------------------------


def compute_gram_metrics(
    J_env: np.ndarray,
    J_model: np.ndarray,
    top_k: int = 2,
) -> Dict[str, Any]:
    """Compute local action-geometry and signed Jacobian metrics for one anchor.

    Args:
        J_env: Environment finite-difference Jacobian ``(D_env, d_a)``.
        J_model: Model (or intermediate-layer) Jacobian ``(D_mod, d_a)``.
            ``D_mod`` may differ from ``D_env`` for raw hidden-state Gram comparisons;
            signed Jacobian alignment is computed whenever ``D_mod == D_env``.
        top_k: Subspace dimension for principal-angle check when ``d_a > top_k``
            (e.g., ``top_k=2`` for 5-D Cube).
    """
    J_env = np.asarray(J_env, dtype=np.float64)
    J_model = np.asarray(J_model, dtype=np.float64)
    d_a = J_env.shape[1]
    if J_model.shape[1] != d_a:
        raise ValueError(
            f"Action dimension mismatch: J_env has {d_a}, J_model has {J_model.shape[1]}"
        )

    G_env = J_env.T @ J_env
    G_mod = J_model.T @ J_model
    tr_e = float(np.trace(G_env))
    tr_m = float(np.trace(G_mod))
    if not (np.isfinite(tr_e) and tr_e > 0.0 and np.isfinite(tr_m) and tr_m > 0.0):
        raise ValueError(f"Invalid Gram trace: tr_env={tr_e}, tr_model={tr_m}")

    Ge = G_env / tr_e
    Gm = G_mod / tr_m
    dg = float(np.linalg.norm(Gm - Ge, ord="fro"))
    gain_ratio = float(np.sqrt(tr_m / tr_e))

    ev_e, vec_e = np.linalg.eigh(G_env)
    ev_m, vec_m = np.linalg.eigh(G_mod)
    # Sort descending
    ev_e, vec_e = ev_e[::-1], vec_e[:, ::-1]
    ev_m, vec_m = ev_m[::-1], vec_m[:, ::-1]

    floor_thresh_e = max(1e-6 * float(ev_e[0]), 1e-12)
    floor_thresh_m = max(1e-6 * float(ev_m[0]), 1e-12)
    k_env = float(ev_e[0]) / max(float(ev_e[-1]), floor_thresh_e)
    k_mod = float(ev_m[0]) / max(float(ev_m[-1]), floor_thresh_m)

    dot1 = float(np.clip(abs(np.dot(vec_e[:, 0], vec_m[:, 0])), 0.0, 1.0))
    theta1_deg = float(np.degrees(np.arccos(dot1)))

    topk_max_angle_deg: Optional[float] = None
    if 1 < top_k < d_a:
        sv = np.linalg.svd(vec_e[:, :top_k].T @ vec_m[:, :top_k], compute_uv=False)
        sv = np.clip(sv, 0.0, 1.0)
        topk_max_angle_deg = float(np.degrees(np.arccos(float(np.min(sv)))))

    gap1_e = float((ev_e[0] - ev_e[1]) / tr_e) if d_a >= 2 else 1.0
    gap1_m = float((ev_m[0] - ev_m[1]) / tr_m) if d_a >= 2 else 1.0

    # Signed Jacobian alignment (only well-defined in a shared output space D_mod == D_env)
    cos_signed: Optional[float] = None
    c_k_signed: Optional[List[float]] = None
    if J_env.shape[0] == J_model.shape[0]:
        ne = float(np.linalg.norm(J_env, ord="fro"))
        nm = float(np.linalg.norm(J_model, ord="fro"))
        cos_signed = float(np.trace(J_model.T @ J_env) / (ne * nm + 1e-30))
        c_k_signed = []
        for k in range(d_a):
            vk = vec_e[:, k]
            je_v = J_env @ vk
            jm_v = J_model @ vk
            denom = float(np.linalg.norm(je_v) * np.linalg.norm(jm_v))
            ck = float(np.dot(jm_v, je_v) / denom) if denom > 1e-30 else float("nan")
            c_k_signed.append(ck)

    return {
        "D_G": dg,
        "theta1_deg": theta1_deg,
        "topk_max_angle_deg": topk_max_angle_deg,
        "kappa_env": k_env,
        "kappa_model": k_mod,
        "floor_env": bool(ev_e[-1] < floor_thresh_e),
        "floor_model": bool(ev_m[-1] < floor_thresh_m),
        "gap1_env": gap1_e,
        "gap1_model": gap1_m,
        "gain_ratio": gain_ratio,
        "tr_env": tr_e,
        "tr_model": tr_m,
        "cos_signed": cos_signed,
        "c_k_signed": c_k_signed,
        "c1_signed": c_k_signed[0] if c_k_signed is not None else None,
    }


def compute_wape(G: np.ndarray, U: np.ndarray, r_actual: np.ndarray) -> float:
    """Centered held-out directional response WAPE = sum(|r_hat - r|) / sum(r)."""
    denom = float(np.sum(r_actual))
    if not (np.isfinite(denom) and denom > 0.0):
        return float("nan")
    quad = np.einsum("ji,ik,jk->j", U, G, U)
    r_hat = np.sqrt(np.maximum(quad, 0.0))
    return float(np.sum(np.abs(r_hat - r_actual)) / denom)


def compute_one_sided_wape(
    G: np.ndarray,
    U: np.ndarray,
    r_plus: np.ndarray,
    r_minus: np.ndarray,
) -> float:
    """One-sided held-out WAPE over all 2*M endpoints (+/- u_j vs baseline 0)."""
    r_all = np.concatenate([r_plus, r_minus], axis=0)
    denom = float(np.sum(r_all))
    if not (np.isfinite(denom) and denom > 0.0):
        return float("nan")
    quad = np.einsum("ji,ik,jk->j", U, G, U)
    r_hat = np.sqrt(np.maximum(quad, 0.0))
    r_hat_all = np.concatenate([r_hat, r_hat], axis=0)
    return float(np.sum(np.abs(r_hat_all - r_all)) / denom)


def cross_scale_gram_change(
    G_small: np.ndarray,
    G_large: np.ndarray,
) -> Dict[str, Any]:
    """Cross-scale normalized Gram change ||G_tilde(small) - G_tilde(large)||_F and top-1 rotation.

    Args:
        G_small, G_large: Arrays of shape ``(N, d_a, d_a)``.
    """
    G_small = np.asarray(G_small, dtype=np.float64)
    G_large = np.asarray(G_large, dtype=np.float64)
    gs = G_small / np.trace(G_small, axis1=1, axis2=2)[:, None, None]
    gl = G_large / np.trace(G_large, axis1=1, axis2=2)[:, None, None]
    delta_g = np.linalg.norm(gs - gl, ord="fro", axis=(1, 2))

    n = G_small.shape[0]
    rot_deg = np.empty(n, dtype=np.float64)
    for i in range(n):
        _, vs = np.linalg.eigh(G_small[i])
        _, vl = np.linalg.eigh(G_large[i])
        dot = float(np.clip(abs(np.dot(vs[:, -1], vl[:, -1])), 0.0, 1.0))
        rot_deg[i] = float(np.degrees(np.arccos(dot)))

    return {
        "delta_g": delta_g,
        "rot_deg": rot_deg,
        "gram_change_median": float(np.median(delta_g)),
        "gram_change_iqr": [float(np.percentile(delta_g, 25)), float(np.percentile(delta_g, 75))],
        "top1_rot_median_deg": float(np.median(rot_deg)),
        "top1_rot_iqr_deg": [float(np.percentile(rot_deg, 25)), float(np.percentile(rot_deg, 75))],
    }


def compute_calibration_references(
    G_envs: np.ndarray,
    G_mods: np.ndarray,
    n_draws: int = 1000,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Compute Isotropic, Haar Rotation, and Derangement Shuffle null discrepancies."""
    n, d, _ = G_envs.shape
    Ge = G_envs / np.trace(G_envs, axis1=1, axis2=2)[:, None, None]
    Gm = G_mods / np.trace(G_mods, axis1=1, axis2=2)[:, None, None]
    eye_d = np.eye(d, dtype=np.float64) / d

    d_iso = np.linalg.norm(Ge - eye_d[None, :, :], ord="fro", axis=(1, 2))

    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_draws, d, d))
    Q, R = np.linalg.qr(Z)
    signs = np.sign(np.diagonal(R, axis1=1, axis2=2))
    signs[signs == 0] = 1.0
    Q = Q * signs[:, None, :]

    d_rot = np.empty(n, dtype=np.float64)
    for i in range(n):
        rot_G = np.einsum("kji,jl,klm->kim", Q, Ge[i], Q)
        diffs = np.linalg.norm(Ge[i][None, :, :] - rot_G, ord="fro", axis=(1, 2))
        d_rot[i] = float(np.median(diffs))

    d_shuf = np.empty(n, dtype=np.float64)
    perms = np.empty((n_draws, n), dtype=np.int64)
    idx_base = np.arange(n)
    for k in range(n_draws):
        p = rng.permutation(n)
        fixed = np.where(p == idx_base)[0]
        while len(fixed) > 0:
            if len(fixed) == 1:
                j = (fixed[0] + 1) % n
                p[fixed[0]], p[j] = p[j], p[fixed[0]]
            else:
                p[fixed] = np.roll(p[fixed], 1)
            fixed = np.where(p == idx_base)[0]
        perms[k] = p
    for i in range(n):
        diffs = np.linalg.norm(Gm[i][None, :, :] - Ge[perms[:, i]], ord="fro", axis=(1, 2))
        d_shuf[i] = float(np.median(diffs))

    return {"D_iso": d_iso, "D_rot": d_rot, "D_shuffle": d_shuf}


def episode_cluster_bootstrap_ci(
    values: np.ndarray,
    episode_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Median and 95% CI via episode-cluster bootstrap (exact parity with 2610.31716)."""
    values = np.asarray(values, dtype=np.float64)
    episode_ids = np.asarray(episode_ids)
    med = float(np.nanmedian(values))
    uniq_eps = np.unique(episode_ids)
    n_ep = len(uniq_eps)
    rng = np.random.default_rng(seed)

    # Fast vectorized path when each episode has exactly one anchor (e.g., Reacher N=458)
    if n_ep == len(episode_ids):
        order = np.argsort(episode_ids)
        vals_ordered = values[order]
        chosen = rng.integers(0, n_ep, size=(n_boot, n_ep))
        boot_meds = np.nanmedian(vals_ordered[chosen], axis=1)
    else:
        ep_to_idx = [np.where(episode_ids == ep)[0] for ep in uniq_eps]
        boot_meds = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            chosen = rng.integers(0, n_ep, size=n_ep)
            idx = np.concatenate([ep_to_idx[e] for e in chosen])
            boot_meds[b] = float(np.nanmedian(values[idx]))
    lo, hi = np.nanpercentile(boot_meds, [2.5, 97.5])
    return med, float(lo), float(hi)


def split_episodes_train_test(
    episode_ids: np.ndarray,
    train_frac: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly episode-disjoint train/test boolean masks (prevents calibration leakage)."""
    uniq = np.unique(episode_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_train = max(1, int(round(len(uniq) * train_frac)))
    train_eps = set(perm[:n_train].tolist())
    train_mask = np.array([ep in train_eps for ep in episode_ids], dtype=bool)
    return train_mask, ~train_mask


# ---------------------------------------------------------------------------
# Affine Tuned-Lens (Basis-Alignment Control for Logit-Lens)
# ---------------------------------------------------------------------------


class AffineTunedLens:
    """Lightweight ridge-regularized affine readout ``W @ h + b -> z_target``.

    Fits strictly on a disjoint calibration split of episodes. For Jacobians
    ``J_raw = d(h)/du``, the intercept ``b`` cancels identically so
    ``J_tuned = W @ J_raw``.
    """

    def __init__(self, ridge_alpha: float = 1e-2) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.weight: Optional[np.ndarray] = None  # (D_out, D_in)
        self.bias: Optional[np.ndarray] = None  # (D_out,)

    def fit(self, H_train: np.ndarray, Z_train: np.ndarray) -> "AffineTunedLens":
        """Fit ``H_train (N, D_in) -> Z_train (N, D_out)`` via closed-form ridge regression."""
        H = np.asarray(H_train, dtype=np.float64)
        Z = np.asarray(Z_train, dtype=np.float64)
        h_mean = H.mean(axis=0, keepdims=True)
        z_mean = Z.mean(axis=0, keepdims=True)
        Hc = H - h_mean
        Zc = Z - z_mean
        d_in = H.shape[1]
        gram = Hc.T @ Hc + self.ridge_alpha * H.shape[0] * np.eye(d_in, dtype=np.float64)
        W_T = np.linalg.solve(gram, Hc.T @ Zc)  # (D_in, D_out)
        self.weight = W_T.T  # (D_out, D_in)
        self.bias = (z_mean - h_mean @ W_T).reshape(-1)
        return self

    def transform(self, H: np.ndarray) -> np.ndarray:
        assert self.weight is not None and self.bias is not None, "Call fit() first."
        H = np.asarray(H, dtype=np.float64)
        return H @ self.weight.T + self.bias

    def transform_jacobian(self, J_raw: np.ndarray) -> np.ndarray:
        """Transform raw hidden Jacobian ``(..., D_in, d_a)`` -> ``(..., D_out, d_a)``."""
        assert self.weight is not None, "Call fit() first."
        return np.einsum("oi,...ia->...oa", self.weight, np.asarray(J_raw, dtype=np.float64))


# ---------------------------------------------------------------------------
# Batch Summary Utility
# ---------------------------------------------------------------------------


def summarize_jacobian_bank(
    J_env_batch: np.ndarray,
    J_mod_batch: np.ndarray,
    episode_ids: np.ndarray,
    U_heldout: Optional[np.ndarray] = None,
    r_actual: Optional[np.ndarray] = None,
    top_k: int = 2,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate median + 95% episode-cluster bootstrap CI metrics over N anchors."""
    n = J_env_batch.shape[0]
    metrics = [compute_gram_metrics(J_env_batch[i], J_mod_batch[i], top_k=top_k) for i in range(n)]

    dgs = np.array([m["D_G"] for m in metrics], dtype=np.float64)
    ths = np.array([m["theta1_deg"] for m in metrics], dtype=np.float64)
    ke = np.array([m["kappa_env"] for m in metrics], dtype=np.float64)
    km = np.array([m["kappa_model"] for m in metrics], dtype=np.float64)
    gains = np.array([m["gain_ratio"] for m in metrics], dtype=np.float64)

    dg_m, dg_lo, dg_hi = episode_cluster_bootstrap_ci(dgs, episode_ids, n_boot=n_boot, seed=seed)
    th_m, th_lo, th_hi = episode_cluster_bootstrap_ci(ths, episode_ids, n_boot=n_boot, seed=seed)
    g_m, g_lo, g_hi = episode_cluster_bootstrap_ci(gains, episode_ids, n_boot=n_boot, seed=seed)

    out: Dict[str, Any] = {
        "n_anchors": n,
        "D_G_median": dg_m,
        "D_G_ci95": [dg_lo, dg_hi],
        "theta1_median_deg": th_m,
        "theta1_ci95_deg": [th_lo, th_hi],
        "kappa_env_median": float(np.median(ke)),
        "kappa_model_median": float(np.median(km)),
        "gain_ratio_median": g_m,
        "gain_ratio_ci95": [g_lo, g_hi],
    }

    if metrics[0]["topk_max_angle_deg"] is not None:
        tk = np.array([m["topk_max_angle_deg"] for m in metrics], dtype=np.float64)
        tk_m, tk_lo, tk_hi = episode_cluster_bootstrap_ci(tk, episode_ids, n_boot=n_boot, seed=seed)
        out["topk_angle_median_deg"] = tk_m
        out["topk_angle_ci95_deg"] = [tk_lo, tk_hi]

    if metrics[0]["cos_signed"] is not None:
        cs = np.array([m["cos_signed"] for m in metrics], dtype=np.float64)
        c1 = np.array([m["c1_signed"] for m in metrics], dtype=np.float64)
        cs_m, cs_lo, cs_hi = episode_cluster_bootstrap_ci(cs, episode_ids, n_boot=n_boot, seed=seed)
        c1_m, c1_lo, c1_hi = episode_cluster_bootstrap_ci(c1, episode_ids, n_boot=n_boot, seed=seed)
        out["cos_signed_median"] = cs_m
        out["cos_signed_ci95"] = [cs_lo, cs_hi]
        out["c1_signed_median"] = c1_m
        out["c1_signed_ci95"] = [c1_lo, c1_hi]

    if U_heldout is not None and r_actual is not None:
        w_mod = np.empty(n, dtype=np.float64)
        w_ora = np.empty(n, dtype=np.float64)
        for i in range(n):
            Ge = J_env_batch[i].T @ J_env_batch[i]
            Gm = J_mod_batch[i].T @ J_mod_batch[i]
            w_mod[i] = compute_wape(Gm, U_heldout[i], r_actual[i])
            w_ora[i] = compute_wape(Gm * (np.trace(Ge) / np.trace(Gm)), U_heldout[i], r_actual[i])
        wm_m, wm_lo, wm_hi = episode_cluster_bootstrap_ci(
            w_mod * 100.0, episode_ids, n_boot=n_boot, seed=seed
        )
        wo_m, wo_lo, wo_hi = episode_cluster_bootstrap_ci(
            w_ora * 100.0, episode_ids, n_boot=n_boot, seed=seed
        )
        out["wape_model_pct"] = wm_m
        out["wape_model_ci95_pct"] = [wm_lo, wm_hi]
        out["wape_oracle_pct"] = wo_m
        out["wape_oracle_ci95_pct"] = [wo_lo, wo_hi]

    return out


# ---------------------------------------------------------------------------
# Counterfactual Bank Loader (Reacher / Cube / Push-T)
# ---------------------------------------------------------------------------


@dataclass
class CounterfactualBank:
    """Shared on-disk counterfactual anchor bank (``artifacts/banks/<env>_anchors_v1.npz``)."""

    path: Path
    episode_ids: np.ndarray
    sample_ids: np.ndarray
    start_steps: np.ndarray
    context_imgs: np.ndarray  # (N, 3, H, W, 3) uint8
    context_embs: np.ndarray  # (N, 3, D) float64
    qpos10: np.ndarray  # (N, nq)
    qvel10: np.ndarray  # (N, nv)
    ctx_actions: np.ndarray  # (N, 10, d_a)
    base_actions: np.ndarray  # (N, 5, d_a)
    a_mean: np.ndarray  # (d_a,)
    D_std: np.ndarray  # (d_a,)
    eps_grid: np.ndarray  # (E,)
    v_heldout: np.ndarray  # (N, M, d_a)
    J_env_emb: np.ndarray  # (E, N, D, d_a)
    J_mod_emb: np.ndarray  # (E, N, D, d_a)
    G_env_emb: np.ndarray  # (E, N, d_a, d_a)
    G_mod_emb: np.ndarray  # (E, N, d_a, d_a)
    G_env_pose: np.ndarray  # (E, N, d_a, d_a)
    G_env_posevel: np.ndarray  # (E, N, d_a, d_a)
    G_env_pix: np.ndarray  # (E, N, d_a, d_a)
    r_emb_centered: np.ndarray  # (E, N, M)
    r_emb_plus: np.ndarray  # (E, N, M)
    r_emb_minus: np.ndarray  # (E, N, M)

    @property
    def n_anchors(self) -> int:
        return int(self.context_embs.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.D_std.shape[0])

    @property
    def embed_dim(self) -> int:
        return int(self.context_embs.shape[-1])

    def h_vec(self, eps: float, a_min: float = -1.0, a_max: float = 1.0) -> np.ndarray:
        """Finite-difference step size in normalized action coordinates."""
        return eps * (a_max - a_min) / (2.0 * self.D_std)

    def normalized_base_sequence(self, idx: int) -> np.ndarray:
        """Return unperturbed ``(3, 5 * d_a)`` normalized action block sequence for anchor ``idx``."""
        hist = ((self.ctx_actions[idx] - self.a_mean[None, :]) / self.D_std[None, :]).reshape(
            2, 5 * self.action_dim
        )
        base = ((self.base_actions[idx] - self.a_mean[None, :]) / self.D_std[None, :]).reshape(
            1, 5 * self.action_dim
        )
        return np.concatenate([hist, base], axis=0)

    def perturbed_sequences_for_scale(
        self,
        idx: int,
        eps: float,
        a_min: float = -1.0,
        a_max: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(a_seqs, h_vec)`` for ``2 * d_a`` coordinate perturbations ``(+h_i, -h_i)``.

        ``a_seqs`` has shape ``(2 * d_a, 3, 5 * d_a)`` ready for batched LeWM predictor input.
        """
        h_v = self.h_vec(eps, a_min=a_min, a_max=a_max)
        base_seq = self.normalized_base_sequence(idx)  # (3, 5 * d_a)
        base_5xd = base_seq[2].reshape(5, self.action_dim)

        seqs = []
        for dim_i in range(self.action_dim):
            for sign in (+1.0, -1.0):
                pert_5xd = base_5xd.copy()
                pert_5xd[:, dim_i] += sign * h_v[dim_i]
                seq = base_seq.copy()
                seq[2] = pert_5xd.reshape(-1)
                seqs.append(seq)
        return np.stack(seqs, axis=0), h_v

    def heldout_u_matrix(
        self, idx: int, eps: float, a_min: float = -1.0, a_max: float = 1.0
    ) -> np.ndarray:
        """Return ``(M, d_a)`` held-out perturbation vectors ``u_j = diag(h) v_j``."""
        h_v = self.h_vec(eps, a_min=a_min, a_max=a_max)
        return self.v_heldout[idx] * h_v[None, :]


def load_counterfactual_bank(path: Union[str, Path]) -> CounterfactualBank:
    """Load a saved ``*_anchors_v1.npz`` counterfactual bank (Reacher, Cube, Push-T)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Counterfactual bank not found: {p}")
    d = np.load(p)
    return CounterfactualBank(
        path=p,
        episode_ids=d["episode_ids"],
        sample_ids=d["sample_ids"],
        start_steps=d["start_steps"],
        context_imgs=d["context_imgs"],
        context_embs=d["context_embs"],
        qpos10=d["qpos10"],
        qvel10=d["qvel10"],
        ctx_actions=d["ctx_actions"],
        base_actions=d["base_actions"],
        a_mean=d["a_mean"],
        D_std=d["D_std"],
        eps_grid=d["eps_grid"],
        v_heldout=d["v_heldout"],
        J_env_emb=d["J_env_emb"],
        J_mod_emb=d["J_mod_emb"],
        G_env_emb=d["G_env_emb"],
        G_mod_emb=d["G_mod_emb"],
        G_env_pose=d["G_env_pose"],
        G_env_posevel=d["G_env_posevel"],
        G_env_pix=d["G_env_pix"],
        r_emb_centered=d["r_emb_centered"],
        r_emb_plus=d["r_emb_plus"],
        r_emb_minus=d["r_emb_minus"],
    )


__all__ = [
    "AffineTunedLens",
    "CounterfactualBank",
    "compute_calibration_references",
    "compute_gram_metrics",
    "compute_one_sided_wape",
    "compute_wape",
    "cross_scale_gram_change",
    "episode_cluster_bootstrap_ci",
    "load_counterfactual_bank",
    "split_episodes_train_test",
    "summarize_jacobian_bank",
]
