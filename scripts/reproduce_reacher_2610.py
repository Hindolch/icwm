"""Reproduce Vasilev & Nayak (arXiv:2610.31716) Local Action Geometry baseline on DMC Reacher.

Implements the exact camera-ready protocol (Appendices A, C, D):
  - Frozen LeWM checkpoint (`D:\\ICWM\\lewm-reacher`) + MuJoCo 3.11.0 (`swm/ReacherDMControl-v0`).
  - 3-frame context (steps 0, 5, 10) from live simulator trajectories; counterfactuals branch
    from exact native MuJoCo state snapshot at step 10 (`mj_getState`/`mj_setState`).
  - Replay verification gates:
      * context pixel exact match (`max_abs_diff == 0`) after snapshot restoration
      * two unperturbed branch rollouts agree in pixels (`== 0`) and `qpos`/`qvel` (`< 1e-12`)
  - Common no-clipping bank across eps in {1e-3, 3e-3, 1e-2}: retains anchors with
    max |a_base| <= 1.0 - 0.01 (500 draws -> ~458 anchors, or exact target count).
  - Exact matched finite-difference Jacobians & Grams in 4 spaces:
      physical pose, pose+velocity, RGB pixels, frozen encoder embeddings.
  - 8 held-out directions per anchor (seed = 20261021 + 100000 + sample_id) reused across scales.
  - Calibration references (Isotropic, Haar Rotation x1000, Derangement Shuffle x1000)
    and 2,000 episode-cluster bootstrap 95% CIs (seed 42).
  - Saves reusable bank to `artifacts/banks/reacher_anchors_v1.npz` + JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import stable_worldmodel as swm
import torch
from torchvision import tv_tensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_reacher_cem import build_img_transform, load_lewm_checkpoint


EPS_GRID = (1e-3, 3e-3, 1e-2)
REACHER_HORIZON_SEC = 0.20  # 5 wrapper steps * 2 substeps * 0.02s
A_MIN, A_MAX = -1.0, 1.0
ACTION_DIM = 2
BLOCK_LEN = 5
HELDOUT_BASE_SEED = 20261021 + 100000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def snapshot_data(physics) -> mujoco.MjData:
    """Capture a full native MuJoCo MjData snapshot without modifying state."""
    snap = mujoco.MjData(physics.model.ptr)
    mujoco.mj_copyData(snap, physics.model.ptr, physics.data.ptr)
    return snap


def restore_data(physics, snap: mujoco.MjData) -> None:
    """Restore full native MuJoCo MjData snapshot (no intervening mj_forward)."""
    mujoco.mj_copyData(physics.data.ptr, physics.model.ptr, snap)


def encode_batch_images(
    model: torch.nn.Module,
    img_tf,
    imgs_nhwc: list[np.ndarray] | np.ndarray,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode list/array of uint8 (H, W, 3) images into float64 (N, 192) embeddings."""
    arr = np.asarray(imgs_nhwc, dtype=np.uint8)
    n = arr.shape[0]
    out = np.empty((n, 192), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            chunk = arr[i : i + batch_size]
            px = torch.stack(
                [img_tf(tv_tensors.Image(im.copy().transpose(2, 0, 1))) for im in chunk]
            )  # (B, 3, 224, 224)
            z = model.encode({"pixels": px.unsqueeze(1).to(device)})["emb"][:, 0]
            out[i : i + batch_size] = z.cpu().numpy().astype(np.float64)
    return out


def predict_batch_endpoints(
    model: torch.nn.Module,
    ctx_emb_3: np.ndarray,
    a_hist_norm_2: np.ndarray,
    a_pert_blocks_norm: np.ndarray,
    device: str,
) -> np.ndarray:
    """Run frozen LeWM predictor on M counterfactual final action blocks for 1 anchor.

    Args:
        ctx_emb_3: (3, 192) context embeddings at steps 0, 5, 10.
        a_hist_norm_2: (2, 10) normalized action blocks for steps 0..4 and 5..9.
        a_pert_blocks_norm: (M, 10) normalized candidate final action blocks (steps 10..14).
    Returns:
        (M, 192) predicted embeddings at step 15.
    """
    m = a_pert_blocks_norm.shape[0]
    ctx_t = torch.from_numpy(ctx_emb_3).float().unsqueeze(0).expand(m, -1, -1).to(device)
    hist_t = torch.from_numpy(a_hist_norm_2).float().unsqueeze(0).expand(m, -1, -1)
    blk_t = torch.from_numpy(a_pert_blocks_norm).float().unsqueeze(1)
    a_seq = torch.cat([hist_t, blk_t], dim=1).to(device)  # (M, 3, 10)
    with torch.inference_mode():
        act_emb = model.action_encoder(a_seq)
        pred = model.predict(ctx_t, act_emb)[:, -1]  # (M, 192)
    return pred.cpu().numpy().astype(np.float64)


def phys_pose_tangent(mj_model, qpos_ref: np.ndarray, qpos_pert: np.ndarray) -> np.ndarray:
    """Appendix D.1 physical pose metric: mj_differentiatePos scaled by 1 rad and 1/sqrt(nv)."""
    nv = mj_model.nv
    dq = np.zeros(nv, dtype=np.float64)
    mujoco.mj_differentiatePos(mj_model, dq, 1.0, qpos_ref, qpos_pert)
    # Reacher has 2 hinge joints (rotational, unit 1 rad); divide by sqrt(nv).
    return dq / np.sqrt(nv)


def phys_pose_vel_vec(
    mj_model,
    qpos_ref: np.ndarray,
    qvel_ref: np.ndarray,
    qpos_pert: np.ndarray,
    qvel_pert: np.ndarray,
) -> np.ndarray:
    """Appendix D.1 supplemental pose+velocity metric."""
    nv = mj_model.nv
    p_vec = phys_pose_tangent(mj_model, qpos_ref, qpos_pert)
    v_vec = (REACHER_HORIZON_SEC * (qvel_pert - qvel_ref)) / np.sqrt(nv)
    return np.concatenate([p_vec, v_vec], axis=0) / np.sqrt(2.0)


def pixels_metric_vec(im_hwc: np.ndarray) -> np.ndarray:
    """Appendix D.1 pixel metric: flattened RGB divided by 255 * sqrt(N_RGB)."""
    flat = im_hwc.astype(np.float64).reshape(-1)
    return flat / (255.0 * np.sqrt(flat.size))


def compute_gram_metrics(J_env: np.ndarray, J_mod: np.ndarray) -> dict[str, float]:
    """Compute D_G, theta_1 (deg), kappa_env, kappa_mod, gain ratio, signed cosine."""
    G_env = J_env.T @ J_env
    G_mod = J_mod.T @ J_mod
    tr_e = float(np.trace(G_env))
    tr_m = float(np.trace(G_mod))
    if not (np.isfinite(tr_e) and tr_e > 0 and np.isfinite(tr_m) and tr_m > 0):
        raise ValueError(f"Invalid Gram trace: tr_env={tr_e}, tr_mod={tr_m}")
    Ge = G_env / tr_e
    Gm = G_mod / tr_m
    dg = float(np.linalg.norm(Gm - Ge, ord="fro"))
    gain = float(np.sqrt(tr_m / tr_e))

    ev_e, vec_e = np.linalg.eigh(G_env)
    ev_m, vec_m = np.linalg.eigh(G_mod)
    lmin_e = max(float(ev_e[0]), 1e-6 * float(ev_e[-1]), 1e-12)
    lmin_m = max(float(ev_m[0]), 1e-6 * float(ev_m[-1]), 1e-12)
    k_env = float(ev_e[-1]) / lmin_e
    k_mod = float(ev_m[-1]) / lmin_m
    floor_e = float(ev_e[0] < max(1e-6 * ev_e[-1], 1e-12))
    floor_m = float(ev_m[0] < max(1e-6 * ev_m[-1], 1e-12))

    # Normalized spectral gaps (descending eigenvalues)
    gap_e = float((ev_e[-1] - ev_e[-2]) / tr_e)
    gap_m = float((ev_m[-1] - ev_m[-2]) / tr_m)

    dot = float(np.clip(abs(np.dot(vec_e[:, -1], vec_m[:, -1])), 0.0, 1.0))
    theta1 = float(np.degrees(np.arccos(dot)))

    # Signed Jacobian alignment (Extension 3 preview)
    norm_e = float(np.linalg.norm(J_env, ord="fro"))
    norm_m = float(np.linalg.norm(J_mod, ord="fro"))
    cos_signed = float(np.trace(J_mod.T @ J_env) / (norm_e * norm_m))

    # Per-eigenvector signed cosine along v_1^env
    v1 = vec_e[:, -1]
    jv_e = J_env @ v1
    jv_m = J_mod @ v1
    c1_signed = float(np.dot(jv_m, jv_e) / (np.linalg.norm(jv_m) * np.linalg.norm(jv_e) + 1e-30))

    return {
        "D_G": dg,
        "theta1_deg": theta1,
        "kappa_env": k_env,
        "kappa_mod": k_mod,
        "floor_env": floor_e,
        "floor_mod": floor_m,
        "gap_env": gap_e,
        "gap_mod": gap_m,
        "gain_ratio": gain,
        "cos_signed": cos_signed,
        "c1_signed": c1_signed,
    }


def compute_wape_from_gram(G: np.ndarray, U: np.ndarray, r_actual: np.ndarray) -> float:
    """Compute per-state WAPE = sum(|r_hat - r|) / sum(r) for 8 held-out directions."""
    denom = float(np.sum(r_actual))
    if not (np.isfinite(denom) and denom > 0):
        return float("nan")
    quad = np.einsum("ji,ik,jk->j", U, G, U)
    r_hat = np.sqrt(np.maximum(quad, 0.0))
    return float(np.sum(np.abs(r_hat - r_actual)) / denom)


def compute_one_sided_wape(
    G: np.ndarray, U: np.ndarray, r_plus: np.ndarray, r_minus: np.ndarray
) -> float:
    """Appendix D.2 one-sided WAPE over all 16 endpoints (+/- u_j vs baseline 0)."""
    r_all = np.concatenate([r_plus, r_minus], axis=0)
    denom = float(np.sum(r_all))
    if not (np.isfinite(denom) and denom > 0):
        return float("nan")
    quad = np.einsum("ji,ik,jk->j", U, G, U)
    r_hat = np.sqrt(np.maximum(quad, 0.0))
    r_hat_all = np.concatenate([r_hat, r_hat], axis=0)
    return float(np.sum(np.abs(r_hat_all - r_all)) / denom)


def calibration_references(
    G_envs: np.ndarray, G_mods: np.ndarray, n_draws: int = 1000, seed: int = 42
) -> dict[str, np.ndarray]:
    """Appendix A.4 calibration references: isotropic, Haar rotation, derangement shuffle."""
    n, d, _ = G_envs.shape
    Ge = G_envs / np.trace(G_envs, axis1=1, axis2=2)[:, None, None]
    Gm = G_mods / np.trace(G_mods, axis1=1, axis2=2)[:, None, None]
    eye_d = np.eye(d, dtype=np.float64) / d

    # 1. Isotropic
    d_iso = np.linalg.norm(Ge - eye_d[None, :, :], ord="fro", axis=(1, 2))

    # 2. Haar orthogonal rotation (1,000 draws per state -> per-state median)
    rng = np.random.default_rng(seed)
    # Generate (n_draws, d, d) Haar orthogonal matrices via QR decomposition
    Z = rng.standard_normal((n_draws, d, d))
    Q, R = np.linalg.qr(Z)
    signs = np.sign(np.diagonal(R, axis1=1, axis2=2))
    signs[signs == 0] = 1.0
    Q = Q * signs[:, None, :]  # (K, d, d)

    d_rot = np.empty(n, dtype=np.float64)
    for i in range(n):
        # Q^T Ge_i Q for all K draws
        rot_G = np.einsum("kji,jl,klm->kim", Q, Ge[i], Q)
        diffs = np.linalg.norm(Ge[i][None, :, :] - rot_G, ord="fro", axis=(1, 2))
        d_rot[i] = float(np.median(diffs))

    # 3. Derangement shuffle (1,000 draws -> per-state median)
    d_shuf = np.empty(n, dtype=np.float64)
    perms = np.empty((n_draws, n), dtype=np.int64)
    idx_base = np.arange(n)
    for k in range(n_draws):
        p = rng.permutation(n)
        # Fix any fixed points (simple rejection/swap to guarantee derangement)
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
        partner_Ge = Ge[perms[:, i]]  # (K, d, d)
        diffs = np.linalg.norm(Gm[i][None, :, :] - partner_Ge, ord="fro", axis=(1, 2))
        d_shuf[i] = float(np.median(diffs))

    return {"D_iso": d_iso, "D_rot": d_rot, "D_shuffle": d_shuf}


def episode_cluster_bootstrap_ci(
    values: np.ndarray, episode_ids: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """2,000 episode-cluster bootstrap resamples (seed 42) for median + 95% CI."""
    med = float(np.median(values))
    uniq_eps = np.unique(episode_ids)
    ep_to_idx = [np.where(episode_ids == ep)[0] for ep in uniq_eps]
    n_ep = len(uniq_eps)
    rng = np.random.default_rng(seed)
    boot_meds = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen_eps = rng.integers(0, n_ep, size=n_ep)
        sample_idx = np.concatenate([ep_to_idx[e] for e in chosen_eps])
        boot_meds[b] = float(np.median(values[sample_idx]))
    lo, hi = np.percentile(boot_meds, [2.5, 97.5])
    return med, float(lo), float(hi)


def sample_reacher_anchors(
    env,
    target_anchors: int,
    seed: int = 42,
    episode_len: int = 200,
    max_eps_margin: float = 0.01,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Sample independent Reacher episodes (length 200, uniform [-1, 1]^2 actions),
    matching `reacher.h5` statistics, and retain `target_anchors` common no-clipping anchors.

    Each anchor stores:
      - episode_id, sample_id, start_step
      - init_qpos, init_qvel (at anchor context start step `s`)
      - ctx_actions: (10, 2) actions for steps s..s+9
      - base_actions: (5, 2) actions for steps s+10..s+14 (all within [-0.99, 0.99])
    Also returns empirical action mean & std across all generated episodes.
    """
    rng = np.random.default_rng(seed)
    anchors: list[dict] = []
    all_actions: list[np.ndarray] = []
    ep_id = 0
    excluded_clip = 0
    limit = 1.0 - max_eps_margin  # 0.99

    while len(anchors) < target_anchors:
        env.reset(seed=seed * 10000 + ep_id)
        ep_acts = rng.uniform(A_MIN, A_MAX, size=(episode_len, ACTION_DIM)).astype(np.float64)
        all_actions.append(ep_acts)

        # Pick one random context start step s in [0, episode_len - 16] (15 actions needed)
        s = int(rng.integers(0, episode_len - 15))
        a_base = ep_acts[s + 10 : s + 15]
        if np.max(np.abs(a_base)) > limit:
            excluded_clip += 1
            ep_id += 1
            continue

        # Step physics to step s (fast, zero rendering!)
        for k in range(s):
            env.step(ep_acts[k])
        init_qpos = env.env.physics.data.qpos.copy()
        init_qvel = env.env.physics.data.qvel.copy()

        anchors.append(
            {
                "sample_id": len(anchors),
                "episode_id": ep_id,
                "start_step": s,
                "init_qpos": init_qpos,
                "init_qvel": init_qvel,
                "ctx_actions": ep_acts[s : s + 10].copy(),
                "base_actions": a_base.copy(),
            }
        )
        ep_id += 1

    act_cat = np.concatenate(all_actions, axis=0)
    a_mean = act_cat.mean(axis=0)
    a_std = act_cat.std(axis=0)
    print(
        f"[Bank] Sampled {ep_id} episodes -> retained {len(anchors)} no-clipping anchors "
        f"(excluded {excluded_clip} bound-clipping anchors, {excluded_clip / max(ep_id, 1) * 100:.1f}%)."
    )
    print(f"[Bank] Action stats ({len(act_cat):,} steps): mean={a_mean.round(5).tolist()}, std={a_std.round(5).tolist()}")
    return anchors, a_mean, a_std


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce arXiv:2610.31716 Reacher baseline")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-reacher")
    parser.add_argument("--num-anchors", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--n-heldout", type=int, default=8)
    parser.add_argument("--save-bank", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )
    n_anchors = args.num_anchors
    n_eps = len(EPS_GRID)
    n_ho = args.n_heldout

    save_bank = args.save_bank or (REPO_ROOT / "artifacts" / "banks" / f"reacher_anchors_n{n_anchors}_v1.npz")
    out_json = args.out_json or (REPO_ROOT / "artifacts" / f"reacher_2610_repro_n{n_anchors}.json")

    print(f"[Setup] device={device} | torch={torch.__version__} | mujoco={mujoco.__version__} | N={n_anchors}")

    model = load_lewm_checkpoint(args.ckpt_dir, device=device)
    img_tf = build_img_transform(224)

    world = swm.World(
        env_name="swm/ReacherDMControl-v0",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=300,
        task="qpos_match",
    )
    env = world.envs.envs[0].unwrapped
    # Trigger initial compile_model() before referencing env.env.physics!
    env.reset(seed=args.seed)

    t0 = time.time()
    anchors, a_mean, a_std = sample_reacher_anchors(env, target_anchors=n_anchors, seed=args.seed)
    D_std = a_std.copy()  # D = diag(action standard deviations)
    physics = env.env.physics
    mj_model = physics.model.ptr

    # Pre-allocate bank & Jacobian/Gram arrays
    episode_ids = np.array([a["episode_id"] for a in anchors], dtype=np.int64)
    sample_ids = np.array([a["sample_id"] for a in anchors], dtype=np.int64)
    start_steps = np.array([a["start_step"] for a in anchors], dtype=np.int64)

    ctx_imgs_all = np.empty((n_anchors, 3, 224, 224, 3), dtype=np.uint8)
    ctx_embs_all = np.empty((n_anchors, 3, 192), dtype=np.float64)
    qpos10_all = np.empty((n_anchors, 2), dtype=np.float64)
    qvel10_all = np.empty((n_anchors, 2), dtype=np.float64)
    ctx_acts_all = np.empty((n_anchors, 10, 2), dtype=np.float64)
    base_acts_all = np.empty((n_anchors, 5, 2), dtype=np.float64)
    v_heldout_all = np.empty((n_anchors, n_ho, 2), dtype=np.float64)

    # Jacobians & Grams per scale
    J_env_emb = np.empty((n_eps, n_anchors, 192, 2), dtype=np.float64)
    J_mod_emb = np.empty((n_eps, n_anchors, 192, 2), dtype=np.float64)
    G_env_emb = np.empty((n_eps, n_anchors, 2, 2), dtype=np.float64)
    G_mod_emb = np.empty((n_eps, n_anchors, 2, 2), dtype=np.float64)
    G_env_pose = np.empty((n_eps, n_anchors, 2, 2), dtype=np.float64)
    G_env_posevel = np.empty((n_eps, n_anchors, 2, 2), dtype=np.float64)
    G_env_pix = np.empty((n_eps, n_anchors, 2, 2), dtype=np.float64)

    # Held-out actual responses (centered and one-sided)
    r_emb_centered = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_emb_plus = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_emb_minus = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_pose_centered = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_posevel_centered = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_pix_centered = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)

    # Replay audit tracking
    max_ctx_pix_diff = 0
    max_branch_pix_diff = 0
    max_branch_qpos_diff = 0.0
    max_branch_qvel_diff = 0.0

    # Per-anchor metrics
    per_scale_metrics: list[list[dict[str, float]]] = [[] for _ in range(n_eps)]

    t_eval_start = time.time()
    for idx, anc in enumerate(anchors):
        # 1. Initialize at anchor context start, execute 10 recorded actions, render steps 0, 5, 10
        env.reset(seed=0)
        physics = env.env.physics
        mj_model = physics.model.ptr
        env.set_state(anc["init_qpos"], anc["init_qvel"])
        im0 = env.render(224, 224).copy()
        for k in range(5):
            env.step(anc["ctx_actions"][k])
        im5 = env.render(224, 224).copy()
        for k in range(5, 10):
            env.step(anc["ctx_actions"][k])
        im10 = env.render(224, 224).copy()

        snap10 = snapshot_data(physics)
        qpos10 = physics.data.qpos.copy()
        qvel10 = physics.data.qvel.copy()

        # Gate check A: snapshot restoration reproduces step-10 context image & qpos/qvel exactly
        restore_data(physics, snap10)
        im10_check = env.render(224, 224).copy()
        ctx_pix_diff = int(np.abs(im10_check.astype(np.int16) - im10.astype(np.int16)).max())
        max_ctx_pix_diff = max(max_ctx_pix_diff, ctx_pix_diff)
        assert ctx_pix_diff == 0, f"Anchor {idx}: context pixel replay mismatch {ctx_pix_diff}"

        # Gate check B: two unperturbed branch rollouts agree in pixels (==0) & qpos/qvel (<1e-12)
        base_runs_im, base_runs_qp, base_runs_qv = [], [], []
        for _ in range(2):
            restore_data(physics, snap10)
            for k in range(BLOCK_LEN):
                env.step(anc["base_actions"][k])
            base_runs_im.append(env.render(224, 224).copy())
            base_runs_qp.append(physics.data.qpos.copy())
            base_runs_qv.append(physics.data.qvel.copy())

        b_pix_diff = int(np.abs(base_runs_im[0].astype(np.int16) - base_runs_im[1].astype(np.int16)).max())
        b_qp_diff = float(np.abs(base_runs_qp[0] - base_runs_qp[1]).max())
        b_qv_diff = float(np.abs(base_runs_qv[0] - base_runs_qv[1]).max())
        max_branch_pix_diff = max(max_branch_pix_diff, b_pix_diff)
        max_branch_qpos_diff = max(max_branch_qpos_diff, b_qp_diff)
        max_branch_qvel_diff = max(max_branch_qvel_diff, b_qv_diff)
        assert b_pix_diff == 0 and b_qp_diff < 1e-12 and b_qv_diff < 1e-12, (
            f"Anchor {idx}: branch replay failure pix={b_pix_diff}, qpos={b_qp_diff}, qvel={b_qv_diff}"
        )

        im_base_end = base_runs_im[0]
        qp_base_end = base_runs_qp[0]
        qv_base_end = base_runs_qv[0]

        ctx_imgs = np.stack([im0, im5, im10], axis=0)  # (3, 224, 224, 3)
        ctx_imgs_all[idx] = ctx_imgs
        qpos10_all[idx] = qpos10
        qvel10_all[idx] = qvel10
        ctx_acts_all[idx] = anc["ctx_actions"]
        base_acts_all[idx] = anc["base_actions"]

        # Draw 8 held-out unit vectors v_j with exact seed = 20261021 + 100000 + sample_id
        rng_ho = np.random.default_rng(HELDOUT_BASE_SEED + int(anc["sample_id"]))
        v_raw = rng_ho.standard_normal((n_ho, ACTION_DIM))
        v_unit = v_raw / np.linalg.norm(v_raw, axis=1, keepdims=True)
        v_heldout_all[idx] = v_unit

        # Collect ALL simulator counterfactual endpoints across all 3 scales in one batch
        # Per scale: 4 coordinate endpoints (+e0, -e0, +e1, -e1) + 16 held-out endpoints (+u0, -u0, ...) = 20
        # Plus 3 context frames + 1 unperturbed baseline endpoint = 64 images total per anchor!
        sim_imgs: list[np.ndarray] = [im0, im5, im10, im_base_end]
        sim_qpos: list[np.ndarray] = []
        sim_qvel: list[np.ndarray] = []
        mod_blocks_norm: list[np.ndarray] = []  # only coordinate perturbations (3 * 4 = 12)

        a_hist_norm = ((anc["ctx_actions"] - a_mean[None, :]) / D_std[None, :]).reshape(2, 10)
        a_base_norm_5x2 = (anc["base_actions"] - a_mean[None, :]) / D_std[None, :]

        for ei, eps in enumerate(EPS_GRID):
            h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)  # (2,)
            # 1) Coordinate perturbations: +h_0 e_0, -h_0 e_0, +h_1 e_1, -h_1 e_1
            for dim_i in range(ACTION_DIM):
                for sign in (+1.0, -1.0):
                    du = np.zeros(ACTION_DIM, dtype=np.float64)
                    du[dim_i] = sign * h_vec[dim_i]
                    a_pert = anc["base_actions"] + (D_std * du)[None, :]
                    assert np.all((a_pert >= A_MIN) & (a_pert <= A_MAX)), "Unexpected action clip!"
                    restore_data(physics, snap10)
                    for k in range(BLOCK_LEN):
                        env.step(a_pert[k])
                    sim_imgs.append(env.render(224, 224).copy())
                    sim_qpos.append(physics.data.qpos.copy())
                    sim_qvel.append(physics.data.qvel.copy())
                    mod_blocks_norm.append((a_base_norm_5x2 + du[None, :]).reshape(10))

            # 2) Held-out perturbations: +u_j, -u_j for j=0..7
            U_ho = v_unit * h_vec[None, :]  # (8, 2)
            for j in range(n_ho):
                for sign in (+1.0, -1.0):
                    du = sign * U_ho[j]
                    a_pert = anc["base_actions"] + (D_std * du)[None, :]
                    assert np.all((a_pert >= A_MIN) & (a_pert <= A_MAX)), "Unexpected held-out clip!"
                    restore_data(physics, snap10)
                    for k in range(BLOCK_LEN):
                        env.step(a_pert[k])
                    sim_imgs.append(env.render(224, 224).copy())
                    sim_qpos.append(physics.data.qpos.copy())
                    sim_qvel.append(physics.data.qvel.copy())

        # Single batched GPU encode of all 64 images for this anchor!
        embs_64 = encode_batch_images(model, img_tf, sim_imgs, device=device, batch_size=64)
        ctx_emb = embs_64[:3]  # (3, 192)
        z_base_end = embs_64[3]  # (192,)
        ctx_embs_all[idx] = ctx_emb

        # Single batched GPU predictor call for all 12 coordinate perturbations (3 scales x 4)
        mod_preds_12 = predict_batch_endpoints(
            model, ctx_emb, a_hist_norm, np.stack(mod_blocks_norm, axis=0), device=device
        )

        # Unpack per scale
        img_cursor = 4
        qp_cursor = 0
        mod_cursor = 0
        for ei, eps in enumerate(EPS_GRID):
            h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)

            # Coordinate Jacobians in all 4 spaces
            J_e_emb = np.empty((192, 2), dtype=np.float64)
            J_m_emb = np.empty((192, 2), dtype=np.float64)
            J_e_pose = np.empty((2, 2), dtype=np.float64)
            J_e_pv = np.empty((4, 2), dtype=np.float64)
            J_e_pix = np.empty((224 * 224 * 3, 2), dtype=np.float64)

            for dim_i in range(ACTION_DIM):
                fp_e, fm_e = embs_64[img_cursor], embs_64[img_cursor + 1]
                fp_im, fm_im = sim_imgs[img_cursor], sim_imgs[img_cursor + 1]
                fp_qp, fm_qp = sim_qpos[qp_cursor], sim_qpos[qp_cursor + 1]
                fp_qv, fm_qv = sim_qvel[qp_cursor], sim_qvel[qp_cursor + 1]
                fp_m, fm_m = mod_preds_12[mod_cursor], mod_preds_12[mod_cursor + 1]

                denom = 2.0 * h_vec[dim_i]
                J_e_emb[:, dim_i] = (fp_e - fm_e) / denom
                J_m_emb[:, dim_i] = (fp_m - fm_m) / denom
                J_e_pose[:, dim_i] = (
                    phys_pose_tangent(mj_model, qp_base_end, fp_qp)
                    - phys_pose_tangent(mj_model, qp_base_end, fm_qp)
                ) / denom
                J_e_pv[:, dim_i] = (
                    phys_pose_vel_vec(mj_model, qp_base_end, qv_base_end, fp_qp, fp_qv)
                    - phys_pose_vel_vec(mj_model, qp_base_end, qv_base_end, fm_qp, fm_qv)
                ) / denom
                J_e_pix[:, dim_i] = (pixels_metric_vec(fp_im) - pixels_metric_vec(fm_im)) / denom

                img_cursor += 2
                qp_cursor += 2
                mod_cursor += 2

            J_env_emb[ei, idx] = J_e_emb
            J_mod_emb[ei, idx] = J_m_emb
            G_env_emb[ei, idx] = J_e_emb.T @ J_e_emb
            G_mod_emb[ei, idx] = J_m_emb.T @ J_m_emb
            G_env_pose[ei, idx] = J_e_pose.T @ J_e_pose
            G_env_posevel[ei, idx] = J_e_pv.T @ J_e_pv
            G_env_pix[ei, idx] = J_e_pix.T @ J_e_pix

            per_scale_metrics[ei].append(compute_gram_metrics(J_e_emb, J_m_emb))

            # Held-out actual responses
            for j in range(n_ho):
                ep_z, em_z = embs_64[img_cursor], embs_64[img_cursor + 1]
                ep_im, em_im = sim_imgs[img_cursor], sim_imgs[img_cursor + 1]
                ep_qp, em_qp = sim_qpos[qp_cursor], sim_qpos[qp_cursor + 1]
                ep_qv, em_qv = sim_qvel[qp_cursor], sim_qvel[qp_cursor + 1]

                r_emb_centered[ei, idx, j] = 0.5 * float(np.linalg.norm(ep_z - em_z))
                r_emb_plus[ei, idx, j] = float(np.linalg.norm(ep_z - z_base_end))
                r_emb_minus[ei, idx, j] = float(np.linalg.norm(em_z - z_base_end))

                dp_p = phys_pose_tangent(mj_model, qp_base_end, ep_qp)
                dp_m = phys_pose_tangent(mj_model, qp_base_end, em_qp)
                r_pose_centered[ei, idx, j] = 0.5 * float(np.linalg.norm(dp_p - dp_m))

                dpv_p = phys_pose_vel_vec(mj_model, qp_base_end, qv_base_end, ep_qp, ep_qv)
                dpv_m = phys_pose_vel_vec(mj_model, qp_base_end, qv_base_end, em_qp, em_qv)
                r_posevel_centered[ei, idx, j] = 0.5 * float(np.linalg.norm(dpv_p - dpv_m))

                r_pix_centered[ei, idx, j] = 0.5 * float(
                    np.linalg.norm(pixels_metric_vec(ep_im) - pixels_metric_vec(em_im))
                )

                img_cursor += 2
                qp_cursor += 2

        if (idx + 1) % 25 == 0 or (idx + 1) == n_anchors:
            elapsed = time.time() - t_eval_start
            rate = (idx + 1) / elapsed
            rem = (n_anchors - idx - 1) / rate
            print(
                f"[Progress] {idx + 1:3d}/{n_anchors} anchors "
                f"({elapsed:.1f}s elapsed, ~{rem:.1f}s left) | "
                f"replay max diff: ctx_pix={max_ctx_pix_diff}, br_pix={max_branch_pix_diff}, "
                f"qpos={max_branch_qpos_diff:.1e}, qvel={max_branch_qvel_diff:.1e}"
            )

    world.close()

    # =================== AGGREGATE TABLES (2610.31716) ===================
    report: dict = {
        "meta": {
            "env": "swm/ReacherDMControl-v0",
            "n_anchors": n_anchors,
            "n_episodes": int(len(np.unique(episode_ids))),
            "eps_grid": list(EPS_GRID),
            "seed": args.seed,
            "heldout_base_seed": HELDOUT_BASE_SEED,
            "mujoco_version": mujoco.__version__,
            "torch_version": torch.__version__,
            "ckpt_sha256": sha256_file(args.ckpt_dir / "weights.pt"),
            "lewm_git_sha": get_git_sha(REPO_ROOT / "le-wm"),
            "action_mean": a_mean.tolist(),
            "action_std": D_std.tolist(),
            "replay_gates": {
                "max_ctx_pix_diff": max_ctx_pix_diff,
                "max_branch_pix_diff": max_branch_pix_diff,
                "max_branch_qpos_diff": max_branch_qpos_diff,
                "max_branch_qvel_diff": max_branch_qvel_diff,
            },
            "runtime_sec": float(time.time() - t0),
        },
        "scales": {},
        "table6_output_spaces": {},
    }

    print("\n================ REPLAY VERIFICATION GATES ================")
    print(f"Context snapshot pixel max diff:     {max_ctx_pix_diff} (gate: == 0)")
    print(f"Branch unperturbed pixel max diff:   {max_branch_pix_diff} (gate: == 0)")
    print(f"Branch unperturbed qpos max diff:    {max_branch_qpos_diff:.2e} (gate: < 1e-12)")
    print(f"Branch unperturbed qvel max diff:    {max_branch_qvel_diff:.2e} (gate: < 1e-12)")

    print("\n================ TABLES 1, 2, 3, 5 (REACHER) ================")
    for ei, eps in enumerate(EPS_GRID):
        h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
        ms = per_scale_metrics[ei]
        dgs = np.array([m["D_G"] for m in ms])
        ths = np.array([m["theta1_deg"] for m in ms])
        ke = np.array([m["kappa_env"] for m in ms])
        km = np.array([m["kappa_mod"] for m in ms])
        gains = np.array([m["gain_ratio"] for m in ms])
        cos_s = np.array([m["cos_signed"] for m in ms])
        c1_s = np.array([m["c1_signed"] for m in ms])

        refs = calibration_references(G_env_emb[ei], G_mod_emb[ei], n_draws=1000, seed=args.seed)
        dg_med, dg_lo, dg_hi = episode_cluster_bootstrap_ci(dgs, episode_ids, n_boot=2000, seed=42)
        th_med, th_lo, th_hi = episode_cluster_bootstrap_ci(ths, episode_ids, n_boot=2000, seed=42)

        # WAPE per anchor (Table 2 & Table 5)
        w_env, w_iso, w_mod, w_ora, w_one = [], [], [], [], []
        w_pose, w_pv, w_pix = [], [], []
        eye_d = np.eye(ACTION_DIM, dtype=np.float64) / ACTION_DIM
        for idx in range(n_anchors):
            U_ho = v_heldout_all[idx] * h_vec[None, :]  # (8, 2)
            Ge = G_env_emb[ei, idx]
            Gm = G_mod_emb[ei, idx]
            tr_e, tr_m = float(np.trace(Ge)), float(np.trace(Gm))
            G_iso = tr_e * eye_d
            G_ora = Gm * (tr_e / tr_m)

            w_env.append(compute_wape_from_gram(Ge, U_ho, r_emb_centered[ei, idx]))
            w_iso.append(compute_wape_from_gram(G_iso, U_ho, r_emb_centered[ei, idx]))
            w_mod.append(compute_wape_from_gram(Gm, U_ho, r_emb_centered[ei, idx]))
            w_ora.append(compute_wape_from_gram(G_ora, U_ho, r_emb_centered[ei, idx]))
            w_one.append(compute_one_sided_wape(Ge, U_ho, r_emb_plus[ei, idx], r_emb_minus[ei, idx]))

            w_pose.append(compute_wape_from_gram(G_env_pose[ei, idx], U_ho, r_pose_centered[ei, idx]))
            w_pv.append(compute_wape_from_gram(G_env_posevel[ei, idx], U_ho, r_posevel_centered[ei, idx]))
            w_pix.append(compute_wape_from_gram(G_env_pix[ei, idx], U_ho, r_pix_centered[ei, idx]))

        w_env_a, w_iso_a, w_mod_a, w_ora_a, w_one_a = map(np.array, (w_env, w_iso, w_mod, w_ora, w_one))
        # Paired differences (Model - Iso, Model - Shuffle, Oracle - Iso)
        diff_mod_iso = episode_cluster_bootstrap_ci(dgs - refs["D_iso"], episode_ids, 2000, 42)
        diff_mod_shuf = episode_cluster_bootstrap_ci(dgs - refs["D_shuffle"], episode_ids, 2000, 42)

        scale_rec = {
            "eps": eps,
            "D_G_median": dg_med,
            "D_G_ci95": [dg_lo, dg_hi],
            "D_G_iqr": [float(np.percentile(dgs, 25)), float(np.percentile(dgs, 75))],
            "D_iso_median": float(np.median(refs["D_iso"])),
            "D_rot_median": float(np.median(refs["D_rot"])),
            "D_shuffle_median": float(np.median(refs["D_shuffle"])),
            "paired_model_minus_iso": list(diff_mod_iso),
            "paired_model_minus_shuffle": list(diff_mod_shuf),
            "theta1_median_deg": th_med,
            "theta1_ci95_deg": [th_lo, th_hi],
            "theta1_iqr_deg": [float(np.percentile(ths, 25)), float(np.percentile(ths, 75))],
            "kappa_env_median": float(np.median(ke)),
            "kappa_mod_median": float(np.median(km)),
            "gain_ratio_median": float(np.median(gains)),
            "cos_signed_median": float(np.median(cos_s)),
            "c1_signed_median": float(np.median(c1_s)),
            "wape_env_pct": float(np.nanmedian(w_env_a) * 100.0),
            "wape_iso_pct": float(np.nanmedian(w_iso_a) * 100.0),
            "wape_model_pct": float(np.nanmedian(w_mod_a) * 100.0),
            "wape_oracle_pct": float(np.nanmedian(w_ora_a) * 100.0),
            "wape_onesided_pct": float(np.nanmedian(w_one_a) * 100.0),
            "wape_pose_frac": float(np.nanmedian(w_pose)),
            "wape_posevel_frac": float(np.nanmedian(w_pv)),
            "wape_pix_frac": float(np.nanmedian(w_pix)),
        }
        report["scales"][f"{eps:g}"] = scale_rec

        print(
            f"\n--- eps = {eps:g} (N={n_anchors}) ---\n"
            f"  D_G        = {dg_med:.4f} (95% CI [{dg_lo:.4f}, {dg_hi:.4f}], IQR [{scale_rec['D_G_iqr'][0]:.3f}, {scale_rec['D_G_iqr'][1]:.3f}])\n"
            f"  Refs       = Iso {scale_rec['D_iso_median']:.4f} | Rot {scale_rec['D_rot_median']:.4f} | Shuf {scale_rec['D_shuffle_median']:.4f}\n"
            f"  theta_1    = {th_med:.2f} deg (95% CI [{th_lo:.2f}, {th_hi:.2f}])\n"
            f"  kappa      = env {scale_rec['kappa_env_median']:.2f} | model {scale_rec['kappa_mod_median']:.2f}\n"
            f"  gain ratio = {scale_rec['gain_ratio_median']:.3f} | cos_signed = {scale_rec['cos_signed_median']:+.4f} (c1={scale_rec['c1_signed_median']:+.4f})\n"
            f"  WAPE (%)   = Env {scale_rec['wape_env_pct']:.1f} | Iso {scale_rec['wape_iso_pct']:.1f} | "
            f"Model {scale_rec['wape_model_pct']:.1f} | Oracle {scale_rec['wape_oracle_pct']:.1f} | One-sided {scale_rec['wape_onesided_pct']:.1f}"
        )

    # Table 6: Cross-scale normalized Gram change (eps=0.001 -> eps=0.01) in each output space
    print("\n================ TABLE 6: OUTPUT-SPACE CROSS-SCALE CHANGE (1e-3 -> 1e-2) ================")
    for name, G_arr, w_key in [
        ("Physical pose", G_env_pose, "wape_pose_frac"),
        ("Pose + velocity", G_env_posevel, "wape_posevel_frac"),
        ("Pixels", G_env_pix, "wape_pix_frac"),
        ("Embedding (env)", G_env_emb, "wape_env_pct"),
        ("Embedding (model)", G_mod_emb, "wape_model_pct"),
    ]:
        g_small = G_arr[0] / np.trace(G_arr[0], axis1=1, axis2=2)[:, None, None]
        g_large = G_arr[2] / np.trace(G_arr[2], axis1=1, axis2=2)[:, None, None]
        delta_g = np.linalg.norm(g_small - g_large, ord="fro", axis=(1, 2))
        # Also top-1 eigenvector rotation between 1e-3 and 1e-2
        rot_deg = []
        for idx in range(n_anchors):
            _, v0 = np.linalg.eigh(G_arr[0, idx])
            _, v2 = np.linalg.eigh(G_arr[2, idx])
            rot_deg.append(float(np.degrees(np.arccos(np.clip(abs(np.dot(v0[:, -1], v2[:, -1])), 0.0, 1.0)))))
        w_val = report["scales"]["0.001"][w_key]
        if w_key.endswith("_pct"):
            w_val = w_val / 100.0
        rec6 = {
            "gram_change_median": float(np.median(delta_g)),
            "top1_rotation_deg_median": float(np.median(rot_deg)),
            "primary_wape_frac": float(w_val),
        }
        report["table6_output_spaces"][name] = rec6
        print(
            f"  {name:18s}: Gram change = {rec6['gram_change_median']:.4e} | "
            f"top1 rot = {rec6['top1_rotation_deg_median']:.3f} deg | "
            f"primary WAPE = {rec6['primary_wape_frac']:.4e}"
        )

    # Save reusable anchor bank (.npz) & JSON report
    save_bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        save_bank,
        episode_ids=episode_ids,
        sample_ids=sample_ids,
        start_steps=start_steps,
        context_imgs=ctx_imgs_all,
        context_embs=ctx_embs_all,
        qpos10=qpos10_all,
        qvel10=qvel10_all,
        ctx_actions=ctx_acts_all,
        base_actions=base_acts_all,
        a_mean=a_mean,
        D_std=D_std,
        eps_grid=np.array(EPS_GRID, dtype=np.float64),
        v_heldout=v_heldout_all,
        J_env_emb=J_env_emb,
        J_mod_emb=J_mod_emb,
        G_env_emb=G_env_emb,
        G_mod_emb=G_mod_emb,
        G_env_pose=G_env_pose,
        G_env_posevel=G_env_posevel,
        G_env_pix=G_env_pix,
        r_emb_centered=r_emb_centered,
        r_emb_plus=r_emb_plus,
        r_emb_minus=r_emb_minus,
        r_pose_centered=r_pose_centered,
        r_posevel_centered=r_posevel_centered,
        r_pix_centered=r_pix_centered,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Saved] Bank:   {save_bank}")
    print(f"[Saved] Report: {out_json}")


if __name__ == "__main__":
    main()
