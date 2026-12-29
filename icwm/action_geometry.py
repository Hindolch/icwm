"""Local Action Geometry, Signed Jacobian Alignment, and Tuned-Lens Analysis.

Environment-agnostic mechanistic analysis primitives supporting Reacher (d_a=2),
OGBench Cube (d_a=5), Push-T (d_a=2), and any action-conditioned JEPA world model:

* Matched finite-scale Gram discrepancy ``D_G``, top-1 / top-k principal angles,
  condition numbers ``kappa``, absolute gain ratio ``S_model / S_env``.
* Exact Appendix D.1 (arXiv:2610.31716) MuJoCo physical-pose and pose+velocity
  metrics supporting mixed translational (0.1 m) and rotational (1 rad) DOFs.
* Calibration references (Isotropic, Haar orthogonal rotation, derangement shuffle),
  two-way single-measure absolute-agreement ICC / Spearman repeatability checks,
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
# Reference Targets from Vasilev & Nayak (arXiv:2610.31716, Tables 1-6 & App. C/D)
# ---------------------------------------------------------------------------

REACHER_2610_TARGETS: Dict[str, Any] = {
    "n_anchors": 458,
    "action_dim": 2,
    "scales": {
        "0.001": {
            "D_G": 0.465,
            "D_G_ci95": [0.423, 0.500],
            "D_G_iqr": [0.270, 0.708],
            "theta1_deg": 36.03,
            "theta1_iqr_deg": [18.04, 53.85],
            "kappa_env": 4.49,
            "kappa_model": 4.50,
            "gain_ratio_approx": 0.80,
            "paired_model_minus_shuffle": -0.047,
            "paired_model_minus_shuffle_ci95": [-0.071, -0.014],
            "wape_env_pct": 17.0,
            "wape_iso_pct": 26.2,
            "wape_model_pct": 33.2,
            "wape_onesided_env_pct": 32.0,
        },
        "0.003": {"D_G": 0.308, "theta1_deg": 20.70, "wape_model_pct": 20.6},
        "0.01": {"D_G": 0.141, "theta1_deg": 8.89, "wape_model_pct": 10.3},
    },
    "table6_cross_scale": {
        "phys_pose_gram_change": 9.3e-7,
        "pixels_gram_change": 0.113,
        "env_emb_gram_change": 0.433,
        "model_emb_top1_rot_deg": 0.01,
    },
    "replay_gates": {
        "max_ctx_pix_diff": 0,
        "max_branch_pix_diff": 0,
        "max_qpos_diff": 1e-12,
        "max_qvel_diff": 1e-12,
    },
}

CUBE_2610_TARGETS: Dict[str, Any] = {
    "n_anchors": 500,
    "action_dim": 5,
    "scales": {
        "0.001": {
            "D_G": 0.508,
            "D_G_ci95": [0.487, 0.529],
            "D_G_iqr": [0.397, 0.633],
            "theta1_deg": 41.52,
            "theta1_iqr_deg": [25.03, 66.09],
            "top2_angle_deg": 40.27,
            "top2_iqr_deg": [27.13, 58.12],
            "gap1_ge_01_n": 449,
            "gap1_ge_01_theta1_deg": 41.09,
            "gap2_ge_01_n": 302,
            "gap2_ge_01_top2_deg": 34.66,
            "kappa_env": 2840.0,
            "kappa_model": 10700.0,
            "kappa_env_floor_pct": 32.4,
            "kappa_model_floor_pct": 0.0,
            "gain_ratio_approx": 0.50,
            "paired_model_minus_shuffle": -0.059,
            "paired_model_minus_shuffle_ci95": [-0.074, -0.029],
            "wape_env_pct": 28.0,
            "wape_iso_pct": 38.2,
            "wape_model_pct": 56.4,
            "wape_oracle_pct": 32.3,
            "wape_onesided_env_pct": 43.0,
            "wape_pose_pct_lt": 0.04,
            "wape_pix_pct": 14.83,
        },
        "0.01": {
            "D_G": 0.271,
            "theta1_deg": 20.96,
        },
    },
    "table6_cross_scale": {
        "phys_pose_gram_change": 0.027,
        "phys_posevel_gram_change": 0.0266,
        "pixels_gram_change": 0.0808,
        "env_emb_gram_change": 0.4853,
        "env_emb_top1_rot_deg": 38.99,
        "model_emb_top1_rot_deg": 0.01,
    },
    "repeatability": {
        "n_repeat_anchors": 50,
        "n_repeats": 3,
        "repeat_icc": 1.0,
        "cross_scale_icc": 0.220,
        "cross_scale_spearman_range": [0.220, 0.432],
    },
    "replay_gates": {
        "max_ctx_pix_diff": 1,  # Appendix D.4: intermittent 1-level RGB tolerance
        "max_branch_pix_diff": 1,
        "max_qpos_diff": 1e-12,
        "max_qvel_diff": 1e-12,
        "max_response_rel_diff": 0.01,  # Appendix D.4: 1% response consistency gate
    },
}


# ---------------------------------------------------------------------------
# Appendix D.1 Physical-Pose & Pose+Velocity Metrics (Reacher & Cube)
# ---------------------------------------------------------------------------


def compute_physical_pose_scales(
    mj_model: Any,
    trans_scale_m: float = 0.1,
    rot_scale_rad: float = 1.0,
) -> np.ndarray:
    """Return per-DOF divisor vector of length ``mj_model.nv`` (arXiv:2610.31716 App. D.1).

    Translational DOFs (slide joints, plus the 3 linear tangent DOFs of a free joint)
    are divided by ``0.1 m``; rotational DOFs (hinge, ball, and the 3 angular tangent
    DOFs of a free joint) are divided by ``1 rad``.
    """
    import mujoco

    nv = int(mj_model.nv)
    scales = np.ones(nv, dtype=np.float64) * rot_scale_rad
    for j in range(int(mj_model.njnt)):
        jtype = int(mj_model.jnt_type[j])
        dof_adr = int(mj_model.jnt_dofadr[j])
        if dof_adr < 0:
            continue
        if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
            scales[dof_adr] = trans_scale_m
        elif jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            scales[dof_adr : dof_adr + 3] = trans_scale_m
            scales[dof_adr + 3 : dof_adr + 6] = rot_scale_rad
        elif jtype in (int(mujoco.mjtJoint.mjJNT_BALL), int(mujoco.mjtJoint.mjJNT_HINGE)):
            n_dof = 3 if jtype == int(mujoco.mjtJoint.mjJNT_BALL) else 1
            scales[dof_adr : dof_adr + n_dof] = rot_scale_rad
    return scales


def phys_pose_tangent(
    mj_model: Any,
    qpos_ref: np.ndarray,
    qpos_pert: np.ndarray,
    dof_scales: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Appendix D.1 physical-pose tangent vector ``dq / (scales * sqrt(nv))``."""
    import mujoco

    nv = int(mj_model.nv)
    if dof_scales is None:
        dof_scales = compute_physical_pose_scales(mj_model)
    dq = np.zeros(nv, dtype=np.float64)
    mujoco.mj_differentiatePos(mj_model, dq, 1.0, qpos_ref, qpos_pert)
    return (dq / dof_scales) / np.sqrt(nv)


def phys_pose_vel_vec(
    mj_model: Any,
    qpos_ref: np.ndarray,
    qvel_ref: np.ndarray,
    qpos_pert: np.ndarray,
    qvel_pert: np.ndarray,
    horizon_sec: float,
    dof_scales: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Appendix D.1 supplemental pose+velocity vector."""
    nv = int(mj_model.nv)
    if dof_scales is None:
        dof_scales = compute_physical_pose_scales(mj_model)
    p_vec = phys_pose_tangent(mj_model, qpos_ref, qpos_pert, dof_scales=dof_scales)
    dv = np.asarray(qvel_pert, dtype=np.float64) - np.asarray(qvel_ref, dtype=np.float64)
    v_vec = (float(horizon_sec) * (dv / dof_scales)) / np.sqrt(nv)
    return np.concatenate([p_vec, v_vec], axis=0) / np.sqrt(2.0)


def pixels_metric_vec(im_hwc: np.ndarray) -> np.ndarray:
    """Appendix D.1 pixel metric: flattened RGB divided by ``255 * sqrt(N_RGB)``."""
    flat = np.asarray(im_hwc, dtype=np.float64).reshape(-1)
    return flat / (255.0 * np.sqrt(flat.size))


# ---------------------------------------------------------------------------
# Core Gram & Signed-Jacobian Metrics
# ---------------------------------------------------------------------------


def compute_gram_metrics(
    J_env: np.ndarray,
    J_model: np.ndarray,
    top_k: int = 2,
    floor_rel: float = 1e-6,
    floor_abs: float = 1e-12,
) -> Dict[str, Any]:
    """Compute local action-geometry and signed Jacobian metrics for one anchor.

    Args:
        J_env: Environment finite-difference Jacobian ``(D_env, d_a)``.
        J_model: Model (or intermediate-layer) Jacobian ``(D_mod, d_a)``.
            ``D_mod`` may differ from ``D_env`` for raw hidden-state Gram comparisons;
            signed Jacobian alignment is computed whenever ``D_mod == D_env``.
        top_k: Subspace dimension for principal-angle check when ``d_a > top_k``
            (e.g., ``top_k=2`` for 5-D Cube).
        floor_rel: Relative eigenvalue floor for condition number ``kappa``
            (default ``1e-6``; pass ``1e-8`` for Appendix C floor-sensitivity checks).
        floor_abs: Absolute eigenvalue floor for condition number ``kappa``
            (default ``1e-12``).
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

    floor_thresh_e = max(floor_rel * float(ev_e[0]), floor_abs)
    floor_thresh_m = max(floor_rel * float(ev_m[0]), floor_abs)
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
    gap2_e = float((ev_e[1] - ev_e[2]) / tr_e) if d_a >= 3 else 0.0
    gap2_m = float((ev_m[1] - ev_m[2]) / tr_m) if d_a >= 3 else 0.0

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
        "gap2_env": gap2_e,
        "gap2_model": gap2_m,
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


def compute_icc_2way_single_abs(matrix: np.ndarray) -> float:
    """Two-way single-measure absolute-agreement ICC(2,1) / ICC(A,1) (arXiv:2610.31716 App. A.4).

    Args:
        matrix: Array of shape ``(n_targets, k_raters)`` (e.g., ``(50, 3)`` for 3 repeats
            or ``(50, 3)`` across 3 perturbation scales).
    """
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return float("nan")
    n, k = x.shape
    grand = float(np.mean(x))
    row_mean = np.mean(x, axis=1, keepdims=True)
    col_mean = np.mean(x, axis=0, keepdims=True)
    msr = float(k * np.sum((row_mean - grand) ** 2) / (n - 1))
    msc = float(n * np.sum((col_mean - grand) ** 2) / (k - 1))
    sse = float(np.sum((x - row_mean - col_mean + grand) ** 2))
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + (k / n) * (msc - mse)
    if abs(denom) <= 1e-30:
        return 1.0 if (msr <= 1e-30 and msc <= 1e-30 and mse <= 1e-30) else float("nan")
    return float((msr - mse) / denom)


def _rankdata_avg(v: np.ndarray) -> np.ndarray:
    """Assign 1-based average ranks for ties (no scipy dependency required)."""
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=np.float64)
    sv = v[order]
    i = 0
    while i < len(sv):
        j = i + 1
        while j < len(sv) and sv[j] == sv[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def compute_spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation with average tie handling (arXiv:2610.31716 App. A.4)."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < 2:
        return float("nan")
    rx = _rankdata_avg(xa[mask])
    ry = _rankdata_avg(ya[mask])
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-30:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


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
    if len(uniq) < 2:
        raise ValueError(f"Need at least 2 unique episodes to split train/test, got {len(uniq)}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_train = min(len(uniq) - 1, max(1, int(round(len(uniq) * train_frac))))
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
    fe = np.array([m["floor_env"] for m in metrics], dtype=np.float64)
    fm = np.array([m["floor_model"] for m in metrics], dtype=np.float64)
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
        "kappa_env_floor_pct": float(np.mean(fe) * 100.0),
        "kappa_model_floor_pct": float(np.mean(fm) * 100.0),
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
        d_a = J_env_batch.shape[2]
        out["c_k_signed_medians"] = [
            float(np.nanmedian([m["c_k_signed"][k] for m in metrics])) for k in range(d_a)
        ]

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

    @property
    def n_heldout(self) -> int:
        return int(self.v_heldout.shape[1])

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
    "CUBE_2610_TARGETS",
    "CounterfactualBank",
    "REACHER_2610_TARGETS",
    "compute_calibration_references",
    "compute_gram_metrics",
    "compute_icc_2way_single_abs",
    "compute_one_sided_wape",
    "compute_physical_pose_scales",
    "compute_spearman_corr",
    "compute_wape",
    "cross_scale_gram_change",
    "episode_cluster_bootstrap_ci",
    "load_counterfactual_bank",
    "phys_pose_tangent",
    "phys_pose_vel_vec",
    "pixels_metric_vec",
    "split_episodes_train_test",
    "summarize_jacobian_bank",
]
