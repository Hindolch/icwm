"""Adapt the arXiv:2610.31716 Local Action Geometry protocol to Push-T (swm/PushT-v1).

Push-T is NOT in arXiv:2610.31716 (no external Gram/WAPE targets). This script builds
a fully CounterfactualBank-compatible anchor bank and evaluates all local action-geometry
metrics BOTH overall AND stratified by exact physics contact:
  - Free-Space (`n_contacts_branch == 0` across the 5 base steps)
  - Contact (`n_contacts_branch > 0` across the 5 base steps)
  - Also records `is_contact_branch_flip` (contact-onset anchors across +/- h_i e_i).

Verified swm/PushT-v1 specifics:
  - Fresh-space `pymunk` replay (`env.reset(seed=0)`, `with_target=True`, zero block vel,
    `_set_state(init_state)`, live 10-step context + 5-step branch) eliminates Chipmunk2D
    warm-start arbiter drift and achieves `state_diff == 0.0`, `pix_diff == 0`.
  - 5-d physical pose `[agent_x, agent_y, block_x, block_y, block_angle]` scaled by
    `0.1 * 512 = 51.2 px` (translational) and `1.0 rad` (wrapped via `atan2(sin, cos)`),
    normalized by `1 / sqrt(5)`.
  - 5-d velocity `[agent_vx, agent_vy, block_vx, block_vy, block_omega]` with
    `horizon_sec = 0.50 s` (5 wrapper steps / 10 Hz).
  - Draws a stratified reserve pool and cleanly skips/logs any zero-trace quantization
    anchor (`tr(G_env_emb) <= 1e-6`, `tr(G_env_pix) <= 1e-12`, or `tr(G_mod_emb) <= 1e-12`)
    so the final bank contains exactly N valid, nonzero-trace anchors.

Supports:
  - Full mode (default): N=500 (balanced Free-Space/Contact if --stratify), 1000 nulls,
    2000 boot, 50x3 repeatability.
  - --quick: N=30, 100 nulls, 200 boot, 6x3 repeatability.
  - --smoke: N=6 synthetic fallback anchors, 20 nulls, 50 boot, 2x3 repeatability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pymunk
import stable_worldmodel as swm
import torch
from torchvision import tv_tensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_reacher_cem import build_img_transform, load_lewm_checkpoint
from icwm.action_geometry import (
    compute_calibration_references,
    compute_gram_metrics,
    compute_icc_2way_single_abs,
    compute_one_sided_wape,
    compute_spearman_corr,
    compute_wape,
    episode_cluster_bootstrap_ci,
    pixels_metric_vec,
)

EPS_GRID = (3e-3, 1e-2, 3e-2)
PUSHT_WINDOW_SIZE = 512.0
PUSHT_TRANS_SCALE_PX = 0.1 * PUSHT_WINDOW_SIZE  # 51.2 px (analog of Cube 0.1 m)
PUSHT_ROT_SCALE_RAD = 1.0
PUSHT_DOF_SCALES = np.array(
    [
        PUSHT_TRANS_SCALE_PX,
        PUSHT_TRANS_SCALE_PX,
        PUSHT_TRANS_SCALE_PX,
        PUSHT_TRANS_SCALE_PX,
        PUSHT_ROT_SCALE_RAD,
    ],
    dtype=np.float64,
)
PUSHT_HORIZON_SEC = 0.50  # 5 wrapper steps / 10 Hz
A_MIN, A_MAX = -1.0, 1.0
ACTION_DIM = 2
BLOCK_LEN = 5
HELDOUT_BASE_SEED = 20261021 + 200000  # disjoint from Cube (+0) and Reacher (+100000)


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


def wrap_angle_rad(dtheta: np.ndarray | float) -> np.ndarray | float:
    return np.arctan2(np.sin(dtheta), np.cos(dtheta))


def pusht_pose_diff_vec(
    pose_ref: np.ndarray,
    pose_pert: np.ndarray,
    dof_scales: np.ndarray = PUSHT_DOF_SCALES,
) -> np.ndarray:
    """5-d Push-T pose displacement scaled by 51.2 px / 1.0 rad (wrapped) and 1/sqrt(5)."""
    d = np.asarray(pose_pert, dtype=np.float64) - np.asarray(pose_ref, dtype=np.float64)
    d[4] = wrap_angle_rad(d[4])
    return (d / dof_scales) / np.sqrt(5.0)


def pusht_pose_vel_diff_vec(
    pose_ref: np.ndarray,
    vel_ref: np.ndarray,
    pose_pert: np.ndarray,
    vel_pert: np.ndarray,
    horizon_sec: float = PUSHT_HORIZON_SEC,
    dof_scales: np.ndarray = PUSHT_DOF_SCALES,
) -> np.ndarray:
    """10-d Push-T pose+velocity vector (Appendix D.1 analog)."""
    p_vec = pusht_pose_diff_vec(pose_ref, pose_pert, dof_scales=dof_scales)
    dv = np.asarray(vel_pert, dtype=np.float64) - np.asarray(vel_ref, dtype=np.float64)
    v_vec = (float(horizon_sec) * (dv / dof_scales)) / np.sqrt(5.0)
    return np.concatenate([p_vec, v_vec], axis=0) / np.sqrt(2.0)


def get_pusht_pose_vel(env_u: Any) -> tuple[np.ndarray, np.ndarray]:
    pose = np.array(
        [
            float(env_u.agent.position[0]),
            float(env_u.agent.position[1]),
            float(env_u.block.position[0]),
            float(env_u.block.position[1]),
            float(env_u.block.angle % (2.0 * np.pi)),
        ],
        dtype=np.float64,
    )
    vel = np.array(
        [
            float(env_u.agent.velocity[0]),
            float(env_u.agent.velocity[1]),
            float(env_u.block.velocity[0]),
            float(env_u.block.velocity[1]),
            float(env_u.block.angular_velocity),
        ],
        dtype=np.float64,
    )
    return pose, vel


def reset_pusht_to_init(
    env: Any, env_u: Any, init_state: np.ndarray, with_target: bool = True
) -> None:
    """Create a fresh pymunk space (zero stale arbiters) and initialize via `_set_state`."""
    env.reset(seed=0)
    env_u.with_target = with_target
    env_u.block.velocity = (0.0, 0.0)
    env_u.block.angular_velocity = 0.0
    env_u._set_state(np.asarray(init_state, dtype=np.float64))
    env_u.latest_action = None


def replay_pusht_branch(
    env: Any,
    env_u: Any,
    init_state: np.ndarray,
    ctx_actions: np.ndarray,
    branch_actions: np.ndarray | None,
    render_ctx: bool = False,
    render_end: bool = True,
    with_target: bool = True,
) -> dict[str, Any]:
    """Deterministically replay 10 context steps + optional 5 branch steps from fresh space."""
    reset_pusht_to_init(env, env_u, init_state, with_target=with_target)
    ctx_imgs: list[np.ndarray] = []
    if render_ctx:
        ctx_imgs.append(np.asarray(env_u.render(), dtype=np.uint8).copy())
    for k in range(5):
        env_u.step(np.asarray(ctx_actions[k], dtype=np.float32))
    if render_ctx:
        ctx_imgs.append(np.asarray(env_u.render(), dtype=np.uint8).copy())
    for k in range(5, 10):
        env_u.step(np.asarray(ctx_actions[k], dtype=np.float32))
    if render_ctx:
        ctx_imgs.append(np.asarray(env_u.render(), dtype=np.uint8).copy())

    pose10, vel10 = get_pusht_pose_vel(env_u)
    obs10_state = np.array(
        [pose10[0], pose10[1], pose10[2], pose10[3], pose10[4], vel10[0], vel10[1]],
        dtype=np.float64,
    )
    out: dict[str, Any] = {
        "pose10": pose10,
        "vel10": vel10,
        "obs10_state": obs10_state,
        "ctx_imgs": ctx_imgs,
    }
    if branch_actions is None:
        return out

    n_contacts_total = 0
    for k in range(BLOCK_LEN):
        env_u.step(np.asarray(branch_actions[k], dtype=np.float32))
        n_contacts_total += int(env_u.n_contact_points)
    pose_end, vel_end = get_pusht_pose_vel(env_u)
    out.update(
        {
            "pose_end": pose_end,
            "vel_end": vel_end,
            "n_contacts_branch": n_contacts_total,
            "im_end": (
                np.asarray(env_u.render(), dtype=np.uint8).copy() if render_end else None
            ),
        }
    )
    return out


def encode_batch_images(
    model: torch.nn.Module,
    img_tf: Any,
    imgs_nhwc: list[np.ndarray] | np.ndarray,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    arr = np.asarray(imgs_nhwc, dtype=np.uint8)
    n = arr.shape[0]
    out = np.empty((n, 192), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            chunk = arr[i : i + batch_size]
            px = torch.stack(
                [img_tf(tv_tensors.Image(im.copy().transpose(2, 0, 1))) for im in chunk]
            )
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
    m = a_pert_blocks_norm.shape[0]
    ctx_t = torch.from_numpy(ctx_emb_3).float().unsqueeze(0).expand(m, -1, -1).to(device)
    hist_t = torch.from_numpy(a_hist_norm_2).float().unsqueeze(0).expand(m, -1, -1)
    blk_t = torch.from_numpy(a_pert_blocks_norm).float().unsqueeze(1)
    a_seq = torch.cat([hist_t, blk_t], dim=1).to(device)
    with torch.inference_mode():
        act_emb = model.action_encoder(a_seq)
        pred = model.predict(ctx_t, act_emb)[:, -1]
    return pred.cpu().numpy().astype(np.float64)


def sample_pusht_anchors_from_h5(
    dataset_path: Path,
    target_anchors: int,
    seed: int = 42,
    max_eps_margin: float = float(max(EPS_GRID)),
    stratify: bool = True,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    limit = 1.0 - max_eps_margin - 1e-6

    with h5py.File(str(dataset_path), "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        all_actions = f["action"][:]
        all_states = f["state"][:]
        valid_acts = all_actions[~np.isnan(all_actions).any(axis=1)]
        a_mean = valid_acts.mean(axis=0).astype(np.float64)
        a_std = valid_acts.std(axis=0).astype(np.float64)

        cand_contact: list[tuple[int, int]] = []
        cand_free: list[tuple[int, int]] = []
        excluded_clip = 0
        excluded_nan = 0

        for ep_idx, length in enumerate(ep_len):
            L = int(length)
            g_ep = int(ep_off[ep_idx])
            if L < 16:
                continue
            acts_ep = all_actions[g_ep : g_ep + L]
            st_ep = all_states[g_ep : g_ep + L]
            for s in range(L - 15):
                a15 = acts_ep[s : s + 15]
                if np.isnan(a15).any():
                    excluded_nan += 1
                    continue
                if np.max(np.abs(a15[10:15])) > limit:
                    excluded_clip += 1
                    continue
                dpos = float(np.linalg.norm(st_ep[s + 15, 2:4] - st_ep[s + 10, 2:4]))
                dang = float(abs(wrap_angle_rad(st_ep[s + 15, 4] - st_ep[s + 10, 4])))
                if dpos > 0.5 or dang > 0.005:
                    cand_contact.append((ep_idx, s))
                else:
                    cand_free.append((ep_idx, s))

        total_elig = len(cand_contact) + len(cand_free)
        nat_contact_frac = float(len(cand_contact) / max(total_elig, 1))
        print(
            f"[Bank] Eligible windows={total_elig:,} "
            f"(approx contact={len(cand_contact):,} [{nat_contact_frac * 100:.1f}%], "
            f"free={len(cand_free):,}; excluded clip={excluded_clip:,}, nan={excluded_nan:,})"
        )
        if total_elig < target_anchors:
            raise RuntimeError(f"Only {total_elig} eligible anchors < target={target_anchors}")

        if stratify:
            n_c_tgt = min(len(cand_contact), target_anchors // 2)
            n_f_tgt = min(len(cand_free), target_anchors - n_c_tgt)
            if n_c_tgt + n_f_tgt < target_anchors:
                extra_c = min(len(cand_contact) - n_c_tgt, target_anchors - n_c_tgt - n_f_tgt)
                n_c_tgt += extra_c
            c_idx = rng.choice(len(cand_contact), size=n_c_tgt, replace=False) if n_c_tgt > 0 else []
            f_idx = rng.choice(len(cand_free), size=n_f_tgt, replace=False) if n_f_tgt > 0 else []
            chosen = [cand_contact[int(i)] for i in c_idx] + [cand_free[int(i)] for i in f_idx]
            rng.shuffle(chosen)
            print(f"[Bank] Stratified pool: {n_c_tgt} contact-cand + {n_f_tgt} free-cand = {len(chosen)}")
        else:
            all_cands = cand_contact + cand_free
            sel = rng.choice(len(all_cands), size=target_anchors, replace=False)
            chosen = [all_cands[int(i)] for i in sel]
            print(f"[Bank] Uniform pool: {len(chosen)} anchors")

        anchors: list[dict[str, Any]] = []
        for sample_id, (ep_idx, s) in enumerate(chosen):
            g0 = int(ep_off[ep_idx] + s)
            acts_15 = np.asarray(all_actions[g0 : g0 + 15], dtype=np.float64)
            anchors.append(
                {
                    "sample_id": sample_id,
                    "episode_id": int(ep_idx),
                    "start_step": int(s),
                    "init_state": np.asarray(all_states[g0], dtype=np.float64),
                    "arch_state10": np.asarray(all_states[g0 + 10], dtype=np.float64),
                    "ctx_actions": acts_15[:10].copy(),
                    "base_actions": acts_15[10:15].copy(),
                }
            )

    print(
        f"[Bank] Action stats ({len(valid_acts):,} steps): "
        f"mean={a_mean.round(5).tolist()}, std={a_std.round(5).tolist()}"
    )
    return anchors, a_mean, a_std, nat_contact_frac


def sample_pusht_anchors_fallback(
    env: Any,
    env_u: Any,
    target_anchors: int,
    seed: int = 42,
    episode_len: int = 40,
    max_eps_margin: float = float(max(EPS_GRID)),
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, float]:
    print("[Bank] Using synthetic random Push-T rollouts (smoke/fallback mode).")
    rng = np.random.default_rng(seed)
    anchors: list[dict[str, Any]] = []
    all_acts: list[np.ndarray] = []
    ep_id = 0
    limit = 1.0 - max_eps_margin - 1e-6
    while len(anchors) < target_anchors:
        env.reset(seed=seed * 10000 + ep_id)
        env_u.with_target = True
        ep_acts = rng.uniform(A_MIN, A_MAX, size=(episode_len, ACTION_DIM)).astype(np.float64)
        all_acts.append(ep_acts)
        s = int(rng.integers(0, episode_len - 15))
        a_base = ep_acts[s + 10 : s + 15]
        if np.max(np.abs(a_base)) > limit:
            ep_id += 1
            continue
        for k in range(s):
            env_u.step(ep_acts[k].astype(np.float32))
        st_s = env_u._get_obs().copy()
        for k in range(s, s + 10):
            env_u.step(ep_acts[k].astype(np.float32))
        st_10 = env_u._get_obs().copy()
        anchors.append(
            {
                "sample_id": len(anchors),
                "episode_id": ep_id,
                "start_step": s,
                "init_state": st_s,
                "arch_state10": st_10,
                "ctx_actions": ep_acts[s : s + 10].copy(),
                "base_actions": a_base.copy(),
            }
        )
        ep_id += 1
    act_cat = np.concatenate(all_acts, axis=0)
    return anchors, act_cat.mean(axis=0), act_cat.std(axis=0), float("nan")


def _summarize_regime(
    mask: np.ndarray,
    episode_ids: np.ndarray,
    D_std: np.ndarray,
    v_heldout_all: np.ndarray,
    G_env_emb: np.ndarray,
    G_mod_emb: np.ndarray,
    G_env_pose: np.ndarray,
    G_env_posevel: np.ndarray,
    G_env_pix: np.ndarray,
    r_emb_centered: np.ndarray,
    r_emb_plus: np.ndarray,
    r_emb_minus: np.ndarray,
    r_pose_centered: np.ndarray,
    r_posevel_centered: np.ndarray,
    r_pix_centered: np.ndarray,
    per_scale_metrics: list[list[dict[str, Any]]],
    per_scale_metrics_1e8: list[list[dict[str, Any]]],
    n_cal_draws: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    idxs = np.where(mask)[0]
    n_sub = len(idxs)
    if n_sub < 3:
        return {"n_anchors": int(n_sub), "skipped": True}

    ep_sub = episode_ids[idxs]
    eye_d = np.eye(ACTION_DIM, dtype=np.float64) / ACTION_DIM
    scales_out: dict[str, Any] = {}

    for ei, eps in enumerate(EPS_GRID):
        h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
        ms = [per_scale_metrics[ei][int(i)] for i in idxs]
        ms8 = [per_scale_metrics_1e8[ei][int(i)] for i in idxs]
        dgs = np.array([m["D_G"] for m in ms])
        ths = np.array([m["theta1_deg"] for m in ms])
        ke = np.array([m["kappa_env"] for m in ms])
        km = np.array([m["kappa_model"] for m in ms])
        fe = np.array([m["floor_env"] for m in ms], dtype=np.float64)
        fm = np.array([m["floor_model"] for m in ms], dtype=np.float64)
        gains = np.array([m["gain_ratio"] for m in ms])
        cos_s = np.array([m["cos_signed"] for m in ms])
        c1_s = np.array([m["c1_signed"] for m in ms])

        refs = compute_calibration_references(
            G_env_emb[ei, idxs], G_mod_emb[ei, idxs], n_draws=n_cal_draws, seed=seed
        )
        dg_med, dg_lo, dg_hi = episode_cluster_bootstrap_ci(dgs, ep_sub, n_boot, 42)
        th_med, th_lo, th_hi = episode_cluster_bootstrap_ci(ths, ep_sub, n_boot, 42)

        w_env, w_iso, w_mod, w_ora, w_one = [], [], [], [], []
        w_pose, w_pv, w_pix = [], [], []
        for idx in idxs:
            U_ho = v_heldout_all[idx] * h_vec[None, :]
            Ge = G_env_emb[ei, idx]
            Gm = G_mod_emb[ei, idx]
            tr_e, tr_m = float(np.trace(Ge)), float(np.trace(Gm))
            w_env.append(compute_wape(Ge, U_ho, r_emb_centered[ei, idx]))
            w_iso.append(compute_wape(tr_e * eye_d, U_ho, r_emb_centered[ei, idx]))
            w_mod.append(compute_wape(Gm, U_ho, r_emb_centered[ei, idx]))
            w_ora.append(compute_wape(Gm * (tr_e / tr_m), U_ho, r_emb_centered[ei, idx]))
            w_one.append(compute_one_sided_wape(Ge, U_ho, r_emb_plus[ei, idx], r_emb_minus[ei, idx]))
            w_pose.append(compute_wape(G_env_pose[ei, idx], U_ho, r_pose_centered[ei, idx]))
            w_pv.append(compute_wape(G_env_posevel[ei, idx], U_ho, r_posevel_centered[ei, idx]))
            w_pix.append(compute_wape(G_env_pix[ei, idx], U_ho, r_pix_centered[ei, idx]))

        diff_mod_iso = episode_cluster_bootstrap_ci(dgs - refs["D_iso"], ep_sub, n_boot, 42)
        diff_mod_shuf = episode_cluster_bootstrap_ci(dgs - refs["D_shuffle"], ep_sub, n_boot, 42)

        scales_out[f"{eps:g}"] = {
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
            "kappa_env_floor_pct": float(np.mean(fe) * 100.0),
            "kappa_mod_floor_pct": float(np.mean(fm) * 100.0),
            "kappa_floor_1e8": {
                "kappa_env_median": float(np.median([m["kappa_env"] for m in ms8])),
                "kappa_mod_median": float(np.median([m["kappa_model"] for m in ms8])),
            },
            "gain_ratio_median": float(np.median(gains)),
            "cos_signed_median": float(np.median(cos_s)),
            "c1_signed_median": float(np.median(c1_s)),
            "c_k_signed_medians": [
                float(np.nanmedian([m["c_k_signed"][k] for m in ms])) for k in range(ACTION_DIM)
            ],
            "wape_env_pct": float(np.nanmedian(w_env) * 100.0),
            "wape_iso_pct": float(np.nanmedian(w_iso) * 100.0),
            "wape_model_pct": float(np.nanmedian(w_mod) * 100.0),
            "wape_oracle_pct": float(np.nanmedian(w_ora) * 100.0),
            "wape_onesided_pct": float(np.nanmedian(w_one) * 100.0),
            "wape_pose_frac": float(np.nanmedian(w_pose)),
            "wape_posevel_frac": float(np.nanmedian(w_pv)),
            "wape_pix_frac": float(np.nanmedian(w_pix)),
        }

    table6_out: dict[str, Any] = {}
    for name, G_arr, w_key in [
        ("Physical pose", G_env_pose, "wape_pose_frac"),
        ("Pose + velocity", G_env_posevel, "wape_posevel_frac"),
        ("Pixels", G_env_pix, "wape_pix_frac"),
        ("Embedding (env)", G_env_emb, "wape_env_pct"),
        ("Embedding (model)", G_mod_emb, "wape_model_pct"),
    ]:
        g_s = G_arr[0, idxs]
        g_l = G_arr[2, idxs]
        tr_s = np.trace(g_s, axis1=1, axis2=2)
        tr_l = np.trace(g_l, axis1=1, axis2=2)
        ok = (tr_s > 1e-18) & (tr_l > 1e-18)
        if int(ok.sum()) < 2:
            table6_out[name] = {
                "n_valid": int(ok.sum()),
                "gram_change_median": float("nan"),
                "top1_rotation_deg_median": float("nan"),
                "primary_wape_frac": float("nan"),
            }
            continue
        gs_n = g_s[ok] / tr_s[ok, None, None]
        gl_n = g_l[ok] / tr_l[ok, None, None]
        delta_g = np.linalg.norm(gs_n - gl_n, ord="fro", axis=(1, 2))
        rot_deg = [
            float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            abs(np.dot(np.linalg.eigh(gs_n[j])[1][:, -1], np.linalg.eigh(gl_n[j])[1][:, -1])),
                            0.0,
                            1.0,
                        )
                    )
                )
            )
            for j in range(gs_n.shape[0])
        ]
        w_val = scales_out[f"{EPS_GRID[0]:g}"][w_key]
        if w_key.endswith("_pct"):
            w_val /= 100.0
        table6_out[name] = {
            "n_valid": int(ok.sum()),
            "gram_change_median": float(np.median(delta_g)),
            "top1_rotation_deg_median": float(np.median(rot_deg)),
            "primary_wape_frac": float(w_val),
        }

    return {
        "n_anchors": int(n_sub),
        "n_episodes": int(len(np.unique(ep_sub))),
        "skipped": False,
        "scales": scales_out,
        "table6_output_spaces": table6_out,
    }


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Push-T Local Action Geometry & Counterfactual Bank Builder")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-pusht")
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--num-anchors", type=int, default=None)
    parser.add_argument("--no-stratify", action="store_true", help="Sample uniformly instead of 50/50 contact/free")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--n-heldout", type=int, default=None)
    parser.add_argument("--n-cal-draws", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--n-repeat-anchors", type=int, default=None)
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--skip-repeatability", action="store_true")
    parser.add_argument("--save-bank", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    mode_name = "smoke" if args.smoke else ("quick" if args.quick else "full")
    if args.smoke:
        n_anchors = args.num_anchors or 6
        n_ho = args.n_heldout or 4
        n_cal_draws = args.n_cal_draws or 20
        n_boot = args.n_boot or 50
        n_rep_anc = 0 if args.skip_repeatability else (args.n_repeat_anchors if args.n_repeat_anchors is not None else 2)
        save_bank = args.save_bank or (REPO_ROOT / "artifacts" / "banks" / "smoke_pusht_anchors_v1.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "smoke_pusht_repro.json")
        dataset_path = args.dataset_path
    elif args.quick:
        n_anchors = args.num_anchors or 30
        n_ho = args.n_heldout or 8
        n_cal_draws = args.n_cal_draws or 100
        n_boot = args.n_boot or 200
        n_rep_anc = 0 if args.skip_repeatability else (args.n_repeat_anchors if args.n_repeat_anchors is not None else 6)
        save_bank = args.save_bank or (REPO_ROOT / "artifacts" / "banks" / "quick_pusht_anchors_v1.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "quick_pusht_repro.json")
        dataset_path = args.dataset_path or (REPO_ROOT / "artifacts" / "datasets" / "pusht_expert_states.h5")
    else:
        n_anchors = args.num_anchors or 500
        n_ho = args.n_heldout or 8
        n_cal_draws = args.n_cal_draws or 1000
        n_boot = args.n_boot or 2000
        n_rep_anc = 0 if args.skip_repeatability else (args.n_repeat_anchors if args.n_repeat_anchors is not None else 50)
        save_bank = args.save_bank or (REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / f"pusht_repro_n{n_anchors}.json")
        dataset_path = args.dataset_path or (REPO_ROOT / "artifacts" / "datasets" / "pusht_expert_states.h5")

    n_rep_anc = min(n_rep_anc, n_anchors)
    n_repeats = max(2, args.n_repeats)
    reserve = max(10, n_anchors // 4)
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )
    n_eps = len(EPS_GRID)

    print(
        f"[Setup:{mode_name}] device={device} | torch={torch.__version__} | "
        f"pymunk={pymunk.version} | N={n_anchors} (pool={n_anchors + reserve}) | "
        f"eps={list(EPS_GRID)} | rep_check={n_rep_anc}x{n_repeats}"
    )
    model = load_lewm_checkpoint(args.ckpt_dir, device=device)
    img_tf = build_img_transform(224)

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=300,
    )
    env = world.envs.envs[0]
    env_u = env.unwrapped
    env.reset(seed=args.seed)
    env_u.with_target = True

    t0 = time.time()
    if (not args.smoke) and dataset_path is not None and dataset_path.exists():
        pool, a_mean, a_std, nat_contact_frac = sample_pusht_anchors_from_h5(
            dataset_path,
            target_anchors=n_anchors + reserve,
            seed=args.seed,
            stratify=(not args.no_stratify),
        )
    else:
        if not args.smoke:
            print(f"[Bank] WARNING: Dataset not found at {dataset_path}; falling back to synthetic rollouts!")
        pool, a_mean, a_std, nat_contact_frac = sample_pusht_anchors_fallback(
            env, env_u, target_anchors=n_anchors + reserve, seed=args.seed, episode_len=30 if args.smoke else 100
        )
    D_std = a_std.copy()

    episode_ids = np.empty(n_anchors, dtype=np.int64)
    sample_ids = np.empty(n_anchors, dtype=np.int64)
    start_steps = np.empty(n_anchors, dtype=np.int64)

    init_states_all = np.empty((n_anchors, 7), dtype=np.float64)
    ctx_imgs_all = np.empty((n_anchors, 3, 224, 224, 3), dtype=np.uint8)
    ctx_embs_all = np.empty((n_anchors, 3, 192), dtype=np.float64)
    qpos10_all = np.empty((n_anchors, 5), dtype=np.float64)
    qvel10_all = np.empty((n_anchors, 5), dtype=np.float64)
    ctx_acts_all = np.empty((n_anchors, 10, ACTION_DIM), dtype=np.float64)
    base_acts_all = np.empty((n_anchors, 5, ACTION_DIM), dtype=np.float64)
    v_heldout_all = np.empty((n_anchors, n_ho, ACTION_DIM), dtype=np.float64)

    # Exact physics contact annotations
    n_contacts_base_all = np.zeros(n_anchors, dtype=np.int64)
    is_contact_base_all = np.zeros(n_anchors, dtype=bool)
    block_disp_pos_all = np.zeros(n_anchors, dtype=np.float64)
    block_disp_ang_all = np.zeros(n_anchors, dtype=np.float64)
    is_contact_any_coord = np.zeros((n_eps, n_anchors), dtype=bool)
    is_contact_branch_flip = np.zeros((n_eps, n_anchors), dtype=bool)

    J_env_emb = np.empty((n_eps, n_anchors, 192, ACTION_DIM), dtype=np.float64)
    J_mod_emb = np.empty((n_eps, n_anchors, 192, ACTION_DIM), dtype=np.float64)
    G_env_emb = np.empty((n_eps, n_anchors, ACTION_DIM, ACTION_DIM), dtype=np.float64)
    G_mod_emb = np.empty((n_eps, n_anchors, ACTION_DIM, ACTION_DIM), dtype=np.float64)
    G_env_pose = np.empty((n_eps, n_anchors, ACTION_DIM, ACTION_DIM), dtype=np.float64)
    G_env_posevel = np.empty((n_eps, n_anchors, ACTION_DIM, ACTION_DIM), dtype=np.float64)
    G_env_pix = np.empty((n_eps, n_anchors, ACTION_DIM, ACTION_DIM), dtype=np.float64)

    r_emb_centered = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_emb_plus = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_emb_minus = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_pose_centered = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_posevel_centered = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)
    r_pix_centered = np.empty((n_eps, n_anchors, n_ho), dtype=np.float64)

    rep_dg = np.empty((n_eps, n_rep_anc, n_repeats), dtype=np.float64) if n_rep_anc > 0 else None

    max_ctx_pix_diff = 0
    max_branch_pix_diff = 0
    max_branch_pose_diff = 0.0
    max_branch_vel_diff = 0.0
    max_resp_rel_emb = 0.0
    drift_state10 = np.empty(n_anchors, dtype=np.float64)
    excluded_zero_trace: list[dict[str, Any]] = []

    per_scale_metrics: list[list[dict[str, Any]]] = [[] for _ in range(n_eps)]
    per_scale_metrics_1e8: list[list[dict[str, Any]]] = [[] for _ in range(n_eps)]
    log_every = 1 if n_anchors <= 30 else 25
    t_eval_start = time.time()

    acc = 0
    for pool_idx, anc in enumerate(pool):
        if acc >= n_anchors:
            break

        init_st = anc["init_state"]
        ctx_a = anc["ctx_actions"]
        base_a = anc["base_actions"]

        # Context replay + exact verification
        r_ctx = replay_pusht_branch(env, env_u, init_st, ctx_a, None, render_ctx=True)
        r_ctx_chk = replay_pusht_branch(env, env_u, init_st, ctx_a, None, render_ctx=True)
        ctx_pix_diff = int(
            np.abs(r_ctx_chk["ctx_imgs"][2].astype(np.int16) - r_ctx["ctx_imgs"][2].astype(np.int16)).max()
        )
        max_ctx_pix_diff = max(max_ctx_pix_diff, ctx_pix_diff)
        assert ctx_pix_diff == 0, f"Pool {pool_idx}: context pixel replay mismatch {ctx_pix_diff}"

        cur_drift = float(np.max(np.abs(r_ctx["obs10_state"] - anc["arch_state10"])))
        pose10, vel10 = r_ctx["pose10"], r_ctx["vel10"]
        im0, im5, im10 = r_ctx["ctx_imgs"]

        # Two unperturbed baseline branches verifying exact determinism (even mid-contact)
        b0 = replay_pusht_branch(env, env_u, init_st, ctx_a, base_a, render_end=True)
        b1 = replay_pusht_branch(env, env_u, init_st, ctx_a, base_a, render_end=True)
        b_pix_diff = int(np.abs(b0["im_end"].astype(np.int16) - b1["im_end"].astype(np.int16)).max())
        b_pose_diff = float(np.max(np.abs(b0["pose_end"] - b1["pose_end"])))
        b_vel_diff = float(np.max(np.abs(b0["vel_end"] - b1["vel_end"])))
        max_branch_pix_diff = max(max_branch_pix_diff, b_pix_diff)
        max_branch_pose_diff = max(max_branch_pose_diff, b_pose_diff)
        max_branch_vel_diff = max(max_branch_vel_diff, b_vel_diff)
        assert b_pix_diff == 0 and b_pose_diff < 1e-12 and b_vel_diff < 1e-12, (
            f"Pool {pool_idx}: branch replay failure pix={b_pix_diff}, pose={b_pose_diff}, vel={b_vel_diff}"
        )

        pose_base_end, vel_base_end = b0["pose_end"], b0["vel_end"]
        im_base_end, im_base_end_rep = b0["im_end"], b1["im_end"]

        rng_ho = np.random.default_rng(HELDOUT_BASE_SEED + int(anc["sample_id"]))
        v_raw = rng_ho.standard_normal((n_ho, ACTION_DIM))
        v_unit = v_raw / np.linalg.norm(v_raw, axis=1, keepdims=True)

        sim_imgs: list[np.ndarray] = [im0, im5, im10, im_base_end, im_base_end_rep]
        sim_poses: list[np.ndarray] = []
        sim_vels: list[np.ndarray] = []
        mod_blocks_norm: list[np.ndarray] = []
        any_coord_c: list[bool] = []
        flip_coord_c: list[bool] = []

        a_hist_norm = ((ctx_a - a_mean[None, :]) / D_std[None, :]).reshape(2, 5 * ACTION_DIM)
        a_base_norm_5xd = (base_a - a_mean[None, :]) / D_std[None, :]

        for eps in EPS_GRID:
            h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
            coord_contacts: list[bool] = []
            for dim_i in range(ACTION_DIM):
                for sign in (+1.0, -1.0):
                    du = np.zeros(ACTION_DIM, dtype=np.float64)
                    du[dim_i] = sign * h_vec[dim_i]
                    a_pert = base_a + (D_std * du)[None, :]
                    assert np.all((a_pert >= A_MIN) & (a_pert <= A_MAX)), "Unexpected Push-T action clip!"
                    br = replay_pusht_branch(env, env_u, init_st, ctx_a, a_pert, render_end=True)
                    sim_imgs.append(br["im_end"])
                    sim_poses.append(br["pose_end"])
                    sim_vels.append(br["vel_end"])
                    coord_contacts.append(bool(br["n_contacts_branch"] > 0))
                    mod_blocks_norm.append((a_base_norm_5xd + du[None, :]).reshape(5 * ACTION_DIM))
            any_coord_c.append(any(coord_contacts))
            flip_coord_c.append(any(coord_contacts) and not all(coord_contacts))

            U_ho = v_unit * h_vec[None, :]
            for j in range(n_ho):
                for sign in (+1.0, -1.0):
                    du = sign * U_ho[j]
                    a_pert = base_a + (D_std * du)[None, :]
                    assert np.all((a_pert >= A_MIN) & (a_pert <= A_MAX)), "Unexpected held-out clip!"
                    br = replay_pusht_branch(env, env_u, init_st, ctx_a, a_pert, render_end=True)
                    sim_imgs.append(br["im_end"])
                    sim_poses.append(br["pose_end"])
                    sim_vels.append(br["vel_end"])

        embs = encode_batch_images(model, img_tf, sim_imgs, device=device, batch_size=64)
        ctx_emb = embs[:3]
        z_base_end, z_base_end_rep = embs[3], embs[4]

        rep_rel_emb = float(
            np.linalg.norm(z_base_end - z_base_end_rep) / max(float(np.linalg.norm(z_base_end)), 1e-12)
        )
        max_resp_rel_emb = max(max_resp_rel_emb, rep_rel_emb)
        assert rep_rel_emb < 0.01

        mod_preds = predict_batch_endpoints(
            model, ctx_emb, a_hist_norm, np.stack(mod_blocks_norm, axis=0), device=device
        )

        # Build per-scale Jacobians in temp buffers and verify non-degenerate traces first
        img_cursor, p_cursor, mod_cursor = 5, 0, 0
        pix_dim = 224 * 224 * 3
        tmp_scales: list[dict[str, Any]] = []
        tr_e_by_eps: list[float] = []
        tr_m_by_eps: list[float] = []
        tr_p_by_eps: list[float] = []
        max_pix_diff_by_eps: list[int] = []

        for ei, eps in enumerate(EPS_GRID):
            h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
            J_e_emb = np.empty((192, ACTION_DIM), dtype=np.float64)
            J_m_emb = np.empty((192, ACTION_DIM), dtype=np.float64)
            J_e_pose = np.empty((5, ACTION_DIM), dtype=np.float64)
            J_e_pv = np.empty((10, ACTION_DIM), dtype=np.float64)
            J_e_pix = np.empty((pix_dim, ACTION_DIM), dtype=np.float64)
            max_cpd = 0

            for dim_i in range(ACTION_DIM):
                fp_e, fm_e = embs[img_cursor], embs[img_cursor + 1]
                fp_im, fm_im = sim_imgs[img_cursor], sim_imgs[img_cursor + 1]
                fp_p, fm_p = sim_poses[p_cursor], sim_poses[p_cursor + 1]
                fp_v, fm_v = sim_vels[p_cursor], sim_vels[p_cursor + 1]
                fp_m, fm_m = mod_preds[mod_cursor], mod_preds[mod_cursor + 1]

                max_cpd = max(
                    max_cpd,
                    int(np.abs(fp_im.astype(np.int16) - fm_im.astype(np.int16)).max()),
                )
                denom = 2.0 * h_vec[dim_i]
                J_e_emb[:, dim_i] = (fp_e - fm_e) / denom
                J_m_emb[:, dim_i] = (fp_m - fm_m) / denom
                J_e_pose[:, dim_i] = (
                    pusht_pose_diff_vec(pose_base_end, fp_p) - pusht_pose_diff_vec(pose_base_end, fm_p)
                ) / denom
                J_e_pv[:, dim_i] = (
                    pusht_pose_vel_diff_vec(pose_base_end, vel_base_end, fp_p, fp_v)
                    - pusht_pose_vel_diff_vec(pose_base_end, vel_base_end, fm_p, fm_v)
                ) / denom
                J_e_pix[:, dim_i] = (pixels_metric_vec(fp_im) - pixels_metric_vec(fm_im)) / denom

                img_cursor += 2
                p_cursor += 2
                mod_cursor += 2

            G_e_emb = J_e_emb.T @ J_e_emb
            G_m_emb = J_m_emb.T @ J_m_emb
            G_e_pix = J_e_pix.T @ J_e_pix
            tr_e_by_eps.append(float(np.trace(G_e_emb)))
            tr_m_by_eps.append(float(np.trace(G_m_emb)))
            tr_p_by_eps.append(float(np.trace(G_e_pix)))
            max_pix_diff_by_eps.append(max_cpd)

            re_c = np.empty(n_ho, dtype=np.float64)
            re_p = np.empty(n_ho, dtype=np.float64)
            re_m = np.empty(n_ho, dtype=np.float64)
            rp_c = np.empty(n_ho, dtype=np.float64)
            rpv_c = np.empty(n_ho, dtype=np.float64)
            rpix_c = np.empty(n_ho, dtype=np.float64)

            for j in range(n_ho):
                ep_z, em_z = embs[img_cursor], embs[img_cursor + 1]
                ep_im, em_im = sim_imgs[img_cursor], sim_imgs[img_cursor + 1]
                ep_p, em_p = sim_poses[p_cursor], sim_poses[p_cursor + 1]
                ep_v, em_v = sim_vels[p_cursor], sim_vels[p_cursor + 1]

                re_c[j] = 0.5 * float(np.linalg.norm(ep_z - em_z))
                re_p[j] = float(np.linalg.norm(ep_z - z_base_end))
                re_m[j] = float(np.linalg.norm(em_z - z_base_end))
                rp_c[j] = 0.5 * float(
                    np.linalg.norm(
                        pusht_pose_diff_vec(pose_base_end, ep_p) - pusht_pose_diff_vec(pose_base_end, em_p)
                    )
                )
                rpv_c[j] = 0.5 * float(
                    np.linalg.norm(
                        pusht_pose_vel_diff_vec(pose_base_end, vel_base_end, ep_p, ep_v)
                        - pusht_pose_vel_diff_vec(pose_base_end, vel_base_end, em_p, em_v)
                    )
                )
                rpix_c[j] = 0.5 * float(
                    np.linalg.norm(pixels_metric_vec(ep_im) - pixels_metric_vec(em_im))
                )
                img_cursor += 2
                p_cursor += 2

            tmp_scales.append(
                {
                    "J_e_emb": J_e_emb,
                    "J_m_emb": J_m_emb,
                    "G_e_emb": G_e_emb,
                    "G_m_emb": G_m_emb,
                    "G_e_pose": J_e_pose.T @ J_e_pose,
                    "G_e_pv": J_e_pv.T @ J_e_pv,
                    "G_e_pix": G_e_pix,
                    "re_c": re_c,
                    "re_p": re_p,
                    "re_m": re_m,
                    "rp_c": rp_c,
                    "rpv_c": rpv_c,
                    "rpix_c": rpix_c,
                }
            )

        if (
            min(tr_e_by_eps) <= 1e-6
            or min(tr_m_by_eps) <= 1e-12
            or min(tr_p_by_eps) <= 1e-12
        ):
            rec_skip = {
                "pool_idx": int(pool_idx),
                "episode_id": int(anc["episode_id"]),
                "start_step": int(anc["start_step"]),
                "is_contact_base": bool(b0["n_contacts_branch"] > 0),
                "n_contacts_branch": int(b0["n_contacts_branch"]),
                "tr_env_emb_by_eps": tr_e_by_eps,
                "tr_mod_emb_by_eps": tr_m_by_eps,
                "tr_env_pix_by_eps": tr_p_by_eps,
                "max_coord_pix_diff_by_eps": max_pix_diff_by_eps,
            }
            excluded_zero_trace.append(rec_skip)
            print(
                f"  [Skip zero-trace #{len(excluded_zero_trace)}] ep={anc['episode_id']} s={anc['start_step']} "
                f"contact={rec_skip['is_contact_base']} pix_diff={max_pix_diff_by_eps} "
                f"tr_emb={[round(v, 4) for v in tr_e_by_eps]}"
            )
            continue

        # Commit accepted anchor at index `acc`
        episode_ids[acc] = int(anc["episode_id"])
        sample_ids[acc] = int(anc["sample_id"])
        start_steps[acc] = int(anc["start_step"])
        drift_state10[acc] = cur_drift

        n_contacts_base_all[acc] = int(b0["n_contacts_branch"])
        is_contact_base_all[acc] = bool(b0["n_contacts_branch"] > 0)
        block_disp_pos_all[acc] = float(np.linalg.norm(pose_base_end[2:4] - pose10[2:4]))
        block_disp_ang_all[acc] = float(abs(wrap_angle_rad(pose_base_end[4] - pose10[4])))

        init_states_all[acc] = init_st
        ctx_imgs_all[acc] = np.stack([im0, im5, im10], axis=0)
        ctx_embs_all[acc] = ctx_emb
        qpos10_all[acc] = pose10
        qvel10_all[acc] = vel10
        ctx_acts_all[acc] = ctx_a
        base_acts_all[acc] = base_a
        v_heldout_all[acc] = v_unit

        for ei in range(n_eps):
            ts = tmp_scales[ei]
            is_contact_any_coord[ei, acc] = any_coord_c[ei]
            is_contact_branch_flip[ei, acc] = flip_coord_c[ei]
            J_env_emb[ei, acc] = ts["J_e_emb"]
            J_mod_emb[ei, acc] = ts["J_m_emb"]
            G_env_emb[ei, acc] = ts["G_e_emb"]
            G_mod_emb[ei, acc] = ts["G_m_emb"]
            G_env_pose[ei, acc] = ts["G_e_pose"]
            G_env_posevel[ei, acc] = ts["G_e_pv"]
            G_env_pix[ei, acc] = ts["G_e_pix"]
            r_emb_centered[ei, acc] = ts["re_c"]
            r_emb_plus[ei, acc] = ts["re_p"]
            r_emb_minus[ei, acc] = ts["re_m"]
            r_pose_centered[ei, acc] = ts["rp_c"]
            r_posevel_centered[ei, acc] = ts["rpv_c"]
            r_pix_centered[ei, acc] = ts["rpix_c"]

            m_std = compute_gram_metrics(ts["J_e_emb"], ts["J_m_emb"], top_k=2, floor_rel=1e-6)
            m_1e8 = compute_gram_metrics(ts["J_e_emb"], ts["J_m_emb"], top_k=2, floor_rel=1e-8)
            per_scale_metrics[ei].append(m_std)
            per_scale_metrics_1e8[ei].append(m_1e8)
            if rep_dg is not None and acc < n_rep_anc:
                rep_dg[ei, acc, 0] = m_std["D_G"]

        if rep_dg is not None and acc < n_rep_anc:
            for rep_i in range(1, n_repeats):
                rep_imgs: list[np.ndarray] = []
                for eps in EPS_GRID:
                    h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
                    for dim_i in range(ACTION_DIM):
                        for sign in (+1.0, -1.0):
                            du = np.zeros(ACTION_DIM, dtype=np.float64)
                            du[dim_i] = sign * h_vec[dim_i]
                            a_pert = base_a + (D_std * du)[None, :]
                            br = replay_pusht_branch(env, env_u, init_st, ctx_a, a_pert, render_end=True)
                            rep_imgs.append(br["im_end"])
                rep_embs = encode_batch_images(model, img_tf, rep_imgs, device=device, batch_size=64)
                for ei, eps in enumerate(EPS_GRID):
                    h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
                    sub = rep_embs[2 * ACTION_DIM * ei : 2 * ACTION_DIM * (ei + 1)]
                    J_e_rep = np.column_stack(
                        [(sub[2 * d] - sub[2 * d + 1]) / (2.0 * h_vec[d]) for d in range(ACTION_DIM)]
                    )
                    rep_dg[ei, acc, rep_i] = compute_gram_metrics(J_e_rep, J_mod_emb[ei, acc], top_k=2)["D_G"]

        acc += 1
        if acc % log_every == 0 or acc == n_anchors:
            elapsed = time.time() - t_eval_start
            rate = acc / max(elapsed, 1e-6)
            rem = (n_anchors - acc) / max(rate, 1e-6)
            print(
                f"[Progress] {acc:3d}/{n_anchors} anchors "
                f"({elapsed:.1f}s elapsed, ~{rem:.1f}s left) | "
                f"contact={int(is_contact_base_all[:acc].sum())}/{acc} | "
                f"skip0={len(excluded_zero_trace)} | "
                f"ctx_pix={max_ctx_pix_diff}, br_pix={max_branch_pix_diff}, "
                f"pose={max_branch_pose_diff:.1e}, vel={max_branch_vel_diff:.1e}"
            )

    world.close()
    assert acc == n_anchors, (
        f"Exhausted pool ({len(pool)}) with only {acc}/{n_anchors} valid anchors "
        f"({len(excluded_zero_trace)} skipped zero-trace)."
    )

    repeatability: dict[str, Any] = {"enabled": rep_dg is not None}
    if rep_dg is not None:
        dg_all_scales = np.column_stack(
            [[per_scale_metrics[ei][i]["D_G"] for i in range(n_anchors)] for ei in range(n_eps)]
        )
        repeatability.update(
            {
                "n_repeat_anchors": n_rep_anc,
                "n_repeats": n_repeats,
                "repeat_icc_by_scale": {
                    f"{eps:g}": compute_icc_2way_single_abs(rep_dg[ei])
                    for ei, eps in enumerate(EPS_GRID)
                },
                "cross_scale_icc_D_G": compute_icc_2way_single_abs(dg_all_scales),
                "cross_scale_spearman_D_G": {
                    "1e-3_vs_3e-3": compute_spearman_corr(dg_all_scales[:, 0], dg_all_scales[:, 1]),
                    "1e-3_vs_1e-2": compute_spearman_corr(dg_all_scales[:, 0], dg_all_scales[:, 2]),
                    "3e-3_vs_1e-2": compute_spearman_corr(dg_all_scales[:, 1], dg_all_scales[:, 2]),
                },
            }
        )

    all_mask = np.ones(n_anchors, dtype=bool)
    free_mask = ~is_contact_base_all
    cont_mask = is_contact_base_all

    overall_res = _summarize_regime(
        all_mask, episode_ids, D_std, v_heldout_all,
        G_env_emb, G_mod_emb, G_env_pose, G_env_posevel, G_env_pix,
        r_emb_centered, r_emb_plus, r_emb_minus,
        r_pose_centered, r_posevel_centered, r_pix_centered,
        per_scale_metrics, per_scale_metrics_1e8, n_cal_draws, n_boot, args.seed,
    )
    free_res = _summarize_regime(
        free_mask, episode_ids, D_std, v_heldout_all,
        G_env_emb, G_mod_emb, G_env_pose, G_env_posevel, G_env_pix,
        r_emb_centered, r_emb_plus, r_emb_minus,
        r_pose_centered, r_posevel_centered, r_pix_centered,
        per_scale_metrics, per_scale_metrics_1e8, n_cal_draws, n_boot, args.seed,
    )
    cont_res = _summarize_regime(
        cont_mask, episode_ids, D_std, v_heldout_all,
        G_env_emb, G_mod_emb, G_env_pose, G_env_posevel, G_env_pix,
        r_emb_centered, r_emb_plus, r_emb_minus,
        r_pose_centered, r_posevel_centered, r_pix_centered,
        per_scale_metrics, per_scale_metrics_1e8, n_cal_draws, n_boot, args.seed,
    )

    report: dict[str, Any] = {
        "meta": {
            "mode": mode_name,
            "env": "swm/PushT-v1",
            "n_anchors": n_anchors,
            "n_episodes": int(len(np.unique(episode_ids))),
            "n_contact_base": int(cont_mask.sum()),
            "n_free_space_base": int(free_mask.sum()),
            "n_excluded_zero_trace": len(excluded_zero_trace),
            "excluded_zero_trace": excluded_zero_trace,
            "n_contact_branch_flip_by_scale": {
                f"{eps:g}": int(is_contact_branch_flip[ei].sum()) for ei, eps in enumerate(EPS_GRID)
            },
            "natural_dataset_contact_frac_5step": nat_contact_frac,
            "stratified": not args.no_stratify,
            "action_dim": ACTION_DIM,
            "dof_scales_px_rad": PUSHT_DOF_SCALES.tolist(),
            "horizon_sec": PUSHT_HORIZON_SEC,
            "with_target": True,
            "eps_grid": list(EPS_GRID),
            "seed": args.seed,
            "heldout_base_seed": HELDOUT_BASE_SEED,
            "pymunk_version": pymunk.version,
            "torch_version": torch.__version__,
            "ckpt_sha256": sha256_file(args.ckpt_dir / "weights.pt"),
            "lewm_git_sha": get_git_sha(REPO_ROOT / "le-wm"),
            "action_mean": a_mean.tolist(),
            "action_std": D_std.tolist(),
            "replay_gates": {
                "max_ctx_pix_diff": max_ctx_pix_diff,
                "max_branch_pix_diff": max_branch_pix_diff,
                "max_branch_qpos_diff": max_branch_pose_diff,
                "max_branch_qvel_diff": max_branch_vel_diff,
                "max_resp_rel_diff": max_resp_rel_emb,
                "median_arch_state10_drift": float(np.median(drift_state10)),
                "max_arch_state10_drift": float(np.max(drift_state10)),
            },
            "runtime_sec": float(time.time() - t0),
        },
        "repeatability": repeatability,
        "scales": overall_res["scales"],
        "table6_output_spaces": overall_res["table6_output_spaces"],
        "regimes": {
            "free_space": free_res,
            "contact": cont_res,
        },
    }

    save_bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        save_bank,
        episode_ids=episode_ids,
        sample_ids=sample_ids,
        start_steps=start_steps,
        init_state=init_states_all,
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
        n_contacts_base=n_contacts_base_all,
        is_contact_base=is_contact_base_all,
        block_disp_pos=block_disp_pos_all,
        block_disp_ang=block_disp_ang_all,
        is_contact_any_coord=is_contact_any_coord,
        is_contact_branch_flip=is_contact_branch_flip,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ PUSHT LOCAL ACTION GEOMETRY SUMMARY ================")
    for label, res in [("OVERALL", overall_res), ("FREE-SPACE", free_res), ("CONTACT", cont_res)]:
        if res.get("skipped"):
            print(f"[{label}] skipped (n={res['n_anchors']})")
            continue
        s13 = res["scales"][f"{EPS_GRID[0]:g}"]
        s12 = res["scales"][f"{EPS_GRID[2]:g}"]
        print(
            f"[{label:10s} n={res['n_anchors']:3d}] "
            f"eps={EPS_GRID[0]:g}: D_G={s13['D_G_median']:.3f}, th1={s13['theta1_median_deg']:.1f}°, "
            f"k_e={s13['kappa_env_median']:.1f}, k_m={s13['kappa_mod_median']:.1f}, "
            f"gain={s13['gain_ratio_median']:.3f}, cos={s13['cos_signed_median']:+.3f}, "
            f"WAPE={s13['wape_model_pct']:.1f}% (ora {s13['wape_oracle_pct']:.1f}%) | "
            f"eps={EPS_GRID[2]:g}: D_G={s12['D_G_median']:.3f}, th1={s12['theta1_median_deg']:.1f}°"
        )
    print(f"[Zero-trace audit] skipped={len(excluded_zero_trace)} / {acc + len(excluded_zero_trace)} evaluated")
    if repeatability["enabled"]:
        print(f"[Repeatability] repeat_ICC={repeatability['repeat_icc_by_scale']} | cs_ICC={repeatability['cross_scale_icc_D_G']:.3f}")
    print(f"[Saved] Bank:   {save_bank}")
    print(f"[Saved] Report: {out_json}")


if __name__ == "__main__":
    main()
