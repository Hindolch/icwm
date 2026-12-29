"""Reproduce Vasilev & Nayak (arXiv:2610.31716) Local Action Geometry baseline on OGBench Cube.

Implements the camera-ready protocol (Appendices A, C, D):
  - Frozen LeWM checkpoint (`./lewm-cube`) + MuJoCo 3.11.0 + OGBench 1.2.1 (`swm/OGBCube-v0`).
  - Live replay from archived step-`s` starts, executing 10 recorded actions, rendering
    fresh context frames at steps 0, 5, 10, and branching from the live step-10 state.
  - Restores BOTH native `mujoco.MjData` (`mj_copyData`) AND mutable wrapper state without
    an intervening `mj_forward` call in `restore_cube_state`; calls `mj_forward` inside
    `render_cube_rgb` so rendered kinematics match `qpos10` across downstream scripts.
  - Saves `mocap_pos10`, `mocap_quat10`, and `ctrl10` in the `.npz` bank because
    `swm/OGBCube-v0`'s `reset()` drops `seed`.
  - Appendix D.1 mixed-DOF physical pose (0.1 m translational / 1 rad rotational) and
    pose+velocity (`horizon = 0.25 s`).
  - Appendix D.4 replay gates (`qpos`/`qvel < 1e-12`, `<= 1` RGB level, 1% response gate
    reported against BOTH full embedding norm and strict coordinate centered-response norm).
  - Appendix A.4 / C repeatability check: 3 repeats per scale on first 50 eligible anchors
    (two-way single-measure absolute-agreement ICC + cross-scale Spearman correlations).
  - Appendix C spectral-gap subsets (`gap1 >= 0.1`, `gap2 >= 0.1`) & `floor_rel = 1e-8`
    condition-number sensitivity check.

Supports:
  - Full mode (default): N=500, 1,000 nulls, 2,000 boot, 50-anchor × 3 repeatability.
  - --quick: N=30, 100 nulls, 200 boot, 6-anchor × 3 repeatability.
  - --smoke: N=6 synthetic fallback anchors, 20 nulls, 50 boot, 2-anchor × 3 repeatability.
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
import mujoco
import numpy as np
import stable_worldmodel as swm
import torch
from torchvision import tv_tensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_reacher_cem import build_img_transform, load_lewm_checkpoint
from icwm.action_geometry import (
    CUBE_2610_TARGETS,
    compute_calibration_references,
    compute_gram_metrics,
    compute_icc_2way_single_abs,
    compute_one_sided_wape,
    compute_physical_pose_scales,
    compute_spearman_corr,
    compute_wape,
    episode_cluster_bootstrap_ci,
    phys_pose_tangent,
    phys_pose_vel_vec,
    pixels_metric_vec,
)

EPS_GRID = (1e-3, 3e-3, 1e-2)
CUBE_HORIZON_SEC = 0.25
A_MIN, A_MAX = -1.0, 1.0
ACTION_DIM = 5
BLOCK_LEN = 5
HELDOUT_BASE_SEED = 20261021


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


def get_mujoco_handles(env_unwrapped: Any) -> tuple[Any, Any]:
    candidates = [env_unwrapped]
    for attr in ("env", "_env", "unwrapped"):
        if hasattr(env_unwrapped, attr):
            candidates.append(getattr(env_unwrapped, attr))
        if hasattr(env_unwrapped, "env") and hasattr(env_unwrapped.env, attr):
            candidates.append(getattr(env_unwrapped.env, attr))

    for obj in candidates:
        if hasattr(obj, "physics") and hasattr(obj.physics, "model"):
            return obj.physics.model.ptr, obj.physics.data.ptr
        if hasattr(obj, "model") and hasattr(obj, "data"):
            m, d = obj.model, obj.data
            if hasattr(m, "ptr"):
                m = m.ptr
            if hasattr(d, "ptr"):
                d = d.ptr
            if isinstance(m, mujoco.MjModel) and isinstance(d, mujoco.MjData):
                return m, d
    raise RuntimeError(f"Could not locate MuJoCo MjModel/MjData on {type(env_unwrapped)}")


def hide_target_markers(env_unwrapped: Any) -> None:
    """Hide OGBench Cube translucent target marker visually (matches lewm-cube training)."""
    if hasattr(env_unwrapped, "_cube_target_geom_ids_list") and hasattr(env_unwrapped, "_model"):
        for gids in env_unwrapped._cube_target_geom_ids_list:
            for gid in gids:
                env_unwrapped._model.geom(gid).rgba[3] = 0.0


def render_cube_rgb(env_unwrapped: Any, size: int = 224) -> np.ndarray:
    mj_model, mj_data = get_mujoco_handles(env_unwrapped)
    hide_target_markers(env_unwrapped)
    mujoco.mj_forward(mj_model, mj_data)
    try:
        out = env_unwrapped.render(size, size)
    except TypeError:
        out = env_unwrapped.render()
    if isinstance(out, dict):
        for k in ("front_pixels", "pixels", "rgb"):
            if k in out:
                out = out[k]
                break
    arr = np.asarray(out, dtype=np.uint8)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.shape[0] in (1, 3) and arr.shape[-1] != 3:
        arr = arr.transpose(1, 2, 0)
    return arr.copy()


def set_cube_state(env_unwrapped: Any, qpos: np.ndarray, qvel: np.ndarray) -> None:
    if hasattr(env_unwrapped, "set_state"):
        try:
            env_unwrapped.set_state(qpos=qpos, qvel=qvel)
            return
        except TypeError:
            try:
                env_unwrapped.set_state(qpos, qvel)
                return
            except TypeError:
                pass
    mj_model, mj_data = get_mujoco_handles(env_unwrapped)
    mj_data.qpos[:] = qpos
    mj_data.qvel[:] = qvel
    mujoco.mj_forward(mj_model, mj_data)


_WRAPPER_MUTABLE_KEYS = (
    "_elapsed_steps",
    "elapsed_steps",
    "step_count",
    "_step_count",
    "cur_step",
    "_cur_step",
    "_prev_q",
    "prev_q",
    "last_action",
)


def snapshot_cube_state(env: Any, env_unwrapped: Any, mj_model: Any, mj_data: Any) -> dict[str, Any]:
    snap = mujoco.MjData(mj_model)
    mujoco.mj_copyData(snap, mj_model, mj_data)
    wrapper_state = {}
    for target in (env, env_unwrapped):
        t_dict = {}
        for k in _WRAPPER_MUTABLE_KEYS:
            if hasattr(target, k):
                v = getattr(target, k)
                t_dict[k] = v.copy() if isinstance(v, np.ndarray) else v
        wrapper_state[id(target)] = (target, t_dict)
    return {"mj_data": snap, "wrapper_state": wrapper_state}


def restore_cube_state(mj_model: Any, mj_data: Any, snapshot: dict[str, Any]) -> None:
    mujoco.mj_copyData(mj_data, mj_model, snapshot["mj_data"])
    for target, t_dict in snapshot["wrapper_state"].values():
        for k, v in t_dict.items():
            setattr(target, k, v.copy() if isinstance(v, np.ndarray) else v)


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
            px = torch.stack([img_tf(tv_tensors.Image(im.copy().transpose(2, 0, 1))) for im in chunk])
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


def sample_cube_anchors_from_h5(
    dataset_path: Path,
    target_anchors: int,
    seed: int = 42,
    max_eps_margin: float = 0.01,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    limit = 1.0 - max_eps_margin

    with h5py.File(str(dataset_path), "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        all_actions = f["action"][:]
        valid_acts = all_actions[~np.isnan(all_actions).any(axis=1)]
        a_mean = valid_acts.mean(axis=0).astype(np.float64)
        a_std = valid_acts.std(axis=0).astype(np.float64)

        assert "qpos" in f and "qvel" in f, f"Expected qpos & qvel in {dataset_path}"

        candidates: list[tuple[int, int]] = []
        for ep_idx, length in enumerate(ep_len):
            max_s = int(length) - 16
            for s in range(max(0, max_s + 1)):
                candidates.append((ep_idx, s))

        perm = rng.permutation(len(candidates))
        anchors: list[dict[str, Any]] = []
        excluded_clip = 0
        excluded_nan = 0

        for cand_idx in perm:
            if len(anchors) >= target_anchors:
                break
            ep_idx, s = candidates[int(cand_idx)]
            g0 = int(ep_off[ep_idx] + s)
            acts_15 = np.asarray(all_actions[g0 : g0 + 15], dtype=np.float64)
            if acts_15.shape != (15, ACTION_DIM) or np.isnan(acts_15).any():
                excluded_nan += 1
                continue
            a_base = acts_15[10:15]
            if np.max(np.abs(a_base)) > limit:
                excluded_clip += 1
                continue

            anchors.append(
                {
                    "sample_id": len(anchors),
                    "episode_id": int(ep_idx),
                    "start_step": int(s),
                    "init_qpos": np.asarray(f["qpos"][g0], dtype=np.float64),
                    "init_qvel": np.asarray(f["qvel"][g0], dtype=np.float64),
                    "arch_qpos10": np.asarray(f["qpos"][g0 + 10], dtype=np.float64),
                    "arch_qvel10": np.asarray(f["qvel"][g0 + 10], dtype=np.float64),
                    "ctx_actions": acts_15[:10].copy(),
                    "base_actions": a_base.copy(),
                }
            )

    print(
        f"[Bank] Sampled from {dataset_path.name}: retained {len(anchors)}/{target_anchors} anchors "
        f"(excluded clip={excluded_clip}, nan={excluded_nan})"
    )
    print(f"[Bank] Action stats ({len(valid_acts):,} steps): mean={a_mean.round(5).tolist()}, std={a_std.round(5).tolist()}")
    if len(anchors) < target_anchors:
        raise RuntimeError(f"Only found {len(anchors)} eligible anchors < target={target_anchors}")
    return anchors, a_mean, a_std


def sample_cube_anchors_fallback(
    env: Any,
    env_unwrapped: Any,
    target_anchors: int,
    seed: int = 42,
    episode_len: int = 40,
    max_eps_margin: float = 0.01,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    print("[Bank] Using synthetic random simulator rollouts (smoke/fallback mode).")
    rng = np.random.default_rng(seed)
    _, mj_data = get_mujoco_handles(env_unwrapped)
    anchors: list[dict[str, Any]] = []
    all_acts: list[np.ndarray] = []
    ep_id = 0
    limit = 1.0 - max_eps_margin

    while len(anchors) < target_anchors:
        env.reset(seed=seed * 10000 + ep_id)
        ep_acts = rng.uniform(A_MIN, A_MAX, size=(episode_len, ACTION_DIM)).astype(np.float64)
        all_acts.append(ep_acts)
        s = int(rng.integers(0, episode_len - 15))
        a_base = ep_acts[s + 10 : s + 15]
        if np.max(np.abs(a_base)) > limit:
            ep_id += 1
            continue
        for k in range(s):
            env_unwrapped.step(ep_acts[k])
        qp_s = mj_data.qpos.copy()
        qv_s = mj_data.qvel.copy()
        for k in range(s, s + 10):
            env_unwrapped.step(ep_acts[k])
        anchors.append(
            {
                "sample_id": len(anchors),
                "episode_id": ep_id,
                "start_step": s,
                "init_qpos": qp_s,
                "init_qvel": qv_s,
                "arch_qpos10": mj_data.qpos.copy(),
                "arch_qvel10": mj_data.qvel.copy(),
                "ctx_actions": ep_acts[s : s + 10].copy(),
                "base_actions": a_base.copy(),
            }
        )
        ep_id += 1

    act_cat = np.concatenate(all_acts, axis=0)
    return anchors, act_cat.mean(axis=0), act_cat.std(axis=0)


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce arXiv:2610.31716 OGBench Cube baseline")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-cube")
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--num-anchors", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--n-heldout", type=int, default=None)
    parser.add_argument("--n-cal-draws", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--n-repeat-anchors", type=int, default=None)
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--skip-repeatability", action="store_true")
    parser.add_argument(
        "--strict-d4-resp-gate",
        action="store_true",
        help="Abort if baseline replay diff exceeds 1% of the centered coordinate-response norm (App. D.4).",
    )
    parser.add_argument("--save-bank", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Fast synthetic smoke test (6 fallback anchors)")
    mode.add_argument("--quick", action="store_true", help="Fast subsample test on real dataset (30 anchors)")
    args = parser.parse_args()

    np.random.seed(args.seed)
    mode_name = "smoke" if args.smoke else ("quick" if args.quick else "full")
    if args.smoke:
        n_anchors = args.num_anchors or 6
        n_ho = args.n_heldout or 4
        n_cal_draws = args.n_cal_draws or 20
        n_boot = args.n_boot or 50
        n_rep_anc = 0 if args.skip_repeatability else (args.n_repeat_anchors if args.n_repeat_anchors is not None else 2)
        save_bank = args.save_bank or (REPO_ROOT / "artifacts" / "banks" / "smoke_cube_anchors_v1.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "smoke_cube_2610_repro.json")
        dataset_path = args.dataset_path
    elif args.quick:
        n_anchors = args.num_anchors or 30
        n_ho = args.n_heldout or 8
        n_cal_draws = args.n_cal_draws or 100
        n_boot = args.n_boot or 200
        n_rep_anc = 0 if args.skip_repeatability else (args.n_repeat_anchors if args.n_repeat_anchors is not None else 6)
        save_bank = args.save_bank or (REPO_ROOT / "artifacts" / "banks" / "quick_cube_anchors_v1.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "quick_cube_2610_repro.json")
        default_ds = REPO_ROOT / "artifacts" / "datasets" / "cube_single_expert_states.h5"
        if not default_ds.exists():
            default_ds = REPO_ROOT / "artifacts" / "datasets" / "cube_single_expert.h5"
        dataset_path = args.dataset_path or default_ds
    else:
        n_anchors = args.num_anchors or 500
        n_ho = args.n_heldout or 8
        n_cal_draws = args.n_cal_draws or 1000
        n_boot = args.n_boot or 2000
        n_rep_anc = 0 if args.skip_repeatability else (args.n_repeat_anchors if args.n_repeat_anchors is not None else 50)
        save_bank = args.save_bank or (REPO_ROOT / "artifacts" / "banks" / "cube_anchors_v1.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / f"cube_2610_repro_n{n_anchors}.json")
        default_ds = REPO_ROOT / "artifacts" / "datasets" / "cube_single_expert_states.h5"
        if not default_ds.exists():
            default_ds = REPO_ROOT / "artifacts" / "datasets" / "cube_single_expert.h5"
        dataset_path = args.dataset_path or default_ds

    n_rep_anc = min(n_rep_anc, n_anchors)
    n_repeats = max(2, args.n_repeats)

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )
    n_eps = len(EPS_GRID)

    print(
        f"[Setup:{mode_name}] device={device} | torch={torch.__version__} | "
        f"mujoco={mujoco.__version__} | N={n_anchors} | rep_check={n_rep_anc}x{n_repeats}"
    )
    model = load_lewm_checkpoint(args.ckpt_dir, device=device)
    img_tf = build_img_transform(224)

    world = swm.World(
        env_name="swm/OGBCube-v0",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=300,
        env_type="single",
    )
    env = world.envs.envs[0]
    env_unwrapped = env.unwrapped
    env.reset(seed=args.seed)
    mj_model, _ = get_mujoco_handles(env_unwrapped)
    dof_scales = compute_physical_pose_scales(mj_model, trans_scale_m=0.1, rot_scale_rad=1.0)
    nq, nv = int(mj_model.nq), int(mj_model.nv)
    nmocap, nu = int(mj_model.nmocap), int(mj_model.nu)
    print(f"[Env] Cube MuJoCo nq={nq}, nv={nv}, nmocap={nmocap}, nu={nu}, dof_scales={np.round(dof_scales, 3).tolist()}")

    t0 = time.time()
    if (not args.smoke) and dataset_path is not None and dataset_path.exists():
        anchors, a_mean, a_std = sample_cube_anchors_from_h5(
            dataset_path, target_anchors=n_anchors, seed=args.seed
        )
    else:
        if not args.smoke:
            print(f"[Bank] WARNING: Dataset not found at {dataset_path}; falling back to synthetic rollouts!")
        anchors, a_mean, a_std = sample_cube_anchors_fallback(
            env, env_unwrapped, target_anchors=n_anchors, seed=args.seed, episode_len=30 if args.smoke else 100
        )
    D_std = a_std.copy()

    episode_ids = np.array([a["episode_id"] for a in anchors], dtype=np.int64)
    sample_ids = np.array([a["sample_id"] for a in anchors], dtype=np.int64)
    start_steps = np.array([a["start_step"] for a in anchors], dtype=np.int64)

    ctx_imgs_all = np.empty((n_anchors, 3, 224, 224, 3), dtype=np.uint8)
    ctx_embs_all = np.empty((n_anchors, 3, 192), dtype=np.float64)
    qpos10_all = np.empty((n_anchors, nq), dtype=np.float64)
    qvel10_all = np.empty((n_anchors, nv), dtype=np.float64)
    mocap_pos10_all = np.empty((n_anchors, nmocap, 3), dtype=np.float64)
    mocap_quat10_all = np.empty((n_anchors, nmocap, 4), dtype=np.float64)
    ctrl10_all = np.empty((n_anchors, nu), dtype=np.float64)
    ctx_acts_all = np.empty((n_anchors, 10, ACTION_DIM), dtype=np.float64)
    base_acts_all = np.empty((n_anchors, 5, ACTION_DIM), dtype=np.float64)
    v_heldout_all = np.empty((n_anchors, n_ho, ACTION_DIM), dtype=np.float64)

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

    # Repeatability D_G storage: (E, n_rep_anc, n_repeats)
    rep_dg = np.empty((n_eps, n_rep_anc, n_repeats), dtype=np.float64) if n_rep_anc > 0 else None

    max_ctx_pix_diff = 0
    max_branch_pix_diff = 0
    max_branch_qpos_diff = 0.0
    max_branch_qvel_diff = 0.0
    max_resp_rel_emb = 0.0
    max_resp_rel_coord = np.zeros(n_eps, dtype=np.float64)
    n_exceed_d4_resp = np.zeros(n_eps, dtype=np.int64)
    drift_qpos10 = np.empty(n_anchors, dtype=np.float64)
    drift_qvel10 = np.empty(n_anchors, dtype=np.float64)

    per_scale_metrics: list[list[dict[str, Any]]] = [[] for _ in range(n_eps)]
    per_scale_metrics_1e8: list[list[dict[str, Any]]] = [[] for _ in range(n_eps)]
    log_every = 1 if n_anchors <= 30 else 25
    t_eval_start = time.time()

    for idx, anc in enumerate(anchors):
        np.random.seed(0)
        env.reset(seed=0)
        mj_model, mj_data = get_mujoco_handles(env_unwrapped)
        set_cube_state(env_unwrapped, anc["init_qpos"], anc["init_qvel"])
        im0 = render_cube_rgb(env_unwrapped, 224)
        for k in range(5):
            env_unwrapped.step(anc["ctx_actions"][k])
        im5 = render_cube_rgb(env_unwrapped, 224)
        for k in range(5, 10):
            env_unwrapped.step(anc["ctx_actions"][k])
        im10 = render_cube_rgb(env_unwrapped, 224)

        qpos10 = mj_data.qpos.copy()
        qvel10 = mj_data.qvel.copy()
        drift_qpos10[idx] = float(np.max(np.abs(qpos10 - anc["arch_qpos10"])))
        drift_qvel10[idx] = float(np.max(np.abs(qvel10 - anc["arch_qvel10"])))

        snap10 = snapshot_cube_state(env, env_unwrapped, mj_model, mj_data)

        restore_cube_state(mj_model, mj_data, snap10)
        im10_check = render_cube_rgb(env_unwrapped, 224)
        ctx_pix_diff = int(np.abs(im10_check.astype(np.int16) - im10.astype(np.int16)).max())
        max_ctx_pix_diff = max(max_ctx_pix_diff, ctx_pix_diff)
        assert ctx_pix_diff <= 1, f"Anchor {idx}: context pixel replay mismatch {ctx_pix_diff} > 1"

        base_runs_im, base_runs_qp, base_runs_qv = [], [], []
        for _ in range(2):
            restore_cube_state(mj_model, mj_data, snap10)
            for k in range(BLOCK_LEN):
                env_unwrapped.step(anc["base_actions"][k])
            base_runs_im.append(render_cube_rgb(env_unwrapped, 224))
            base_runs_qp.append(mj_data.qpos.copy())
            base_runs_qv.append(mj_data.qvel.copy())

        b_pix_diff = int(np.abs(base_runs_im[0].astype(np.int16) - base_runs_im[1].astype(np.int16)).max())
        b_qp_diff = float(np.abs(base_runs_qp[0] - base_runs_qp[1]).max())
        b_qv_diff = float(np.abs(base_runs_qv[0] - base_runs_qv[1]).max())
        max_branch_pix_diff = max(max_branch_pix_diff, b_pix_diff)
        max_branch_qpos_diff = max(max_branch_qpos_diff, b_qp_diff)
        max_branch_qvel_diff = max(max_branch_qvel_diff, b_qv_diff)
        assert b_pix_diff <= 1 and b_qp_diff < 1e-12 and b_qv_diff < 1e-12, (
            f"Anchor {idx}: branch replay failure pix={b_pix_diff}, qpos={b_qp_diff}, qvel={b_qv_diff}"
        )

        im_base_end = base_runs_im[0]
        im_base_end_rep = base_runs_im[1]
        qp_base_end = base_runs_qp[0]
        qv_base_end = base_runs_qv[0]

        ctx_imgs = np.stack([im0, im5, im10], axis=0)
        ctx_imgs_all[idx] = ctx_imgs
        qpos10_all[idx] = qpos10
        qvel10_all[idx] = qvel10
        mocap_pos10_all[idx] = mj_data.mocap_pos.copy() if nmocap > 0 else np.empty((0, 3))
        mocap_quat10_all[idx] = mj_data.mocap_quat.copy() if nmocap > 0 else np.empty((0, 4))
        ctrl10_all[idx] = mj_data.ctrl.copy() if nu > 0 else np.empty((0,))
        ctx_acts_all[idx] = anc["ctx_actions"]
        base_acts_all[idx] = anc["base_actions"]

        rng_ho = np.random.default_rng(HELDOUT_BASE_SEED + int(anc["sample_id"]))
        v_raw = rng_ho.standard_normal((n_ho, ACTION_DIM))
        v_unit = v_raw / np.linalg.norm(v_raw, axis=1, keepdims=True)
        v_heldout_all[idx] = v_unit

        sim_imgs: list[np.ndarray] = [im0, im5, im10, im_base_end, im_base_end_rep]
        sim_qpos: list[np.ndarray] = []
        sim_qvel: list[np.ndarray] = []
        mod_blocks_norm: list[np.ndarray] = []

        a_hist_norm = ((anc["ctx_actions"] - a_mean[None, :]) / D_std[None, :]).reshape(2, 5 * ACTION_DIM)
        a_base_norm_5xd = (anc["base_actions"] - a_mean[None, :]) / D_std[None, :]

        for eps in EPS_GRID:
            h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
            for dim_i in range(ACTION_DIM):
                for sign in (+1.0, -1.0):
                    du = np.zeros(ACTION_DIM, dtype=np.float64)
                    du[dim_i] = sign * h_vec[dim_i]
                    a_pert = anc["base_actions"] + (D_std * du)[None, :]
                    assert np.all((a_pert >= A_MIN) & (a_pert <= A_MAX)), "Unexpected Cube action clip!"
                    restore_cube_state(mj_model, mj_data, snap10)
                    for k in range(BLOCK_LEN):
                        env_unwrapped.step(a_pert[k])
                    sim_imgs.append(render_cube_rgb(env_unwrapped, 224))
                    sim_qpos.append(mj_data.qpos.copy())
                    sim_qvel.append(mj_data.qvel.copy())
                    mod_blocks_norm.append((a_base_norm_5xd + du[None, :]).reshape(5 * ACTION_DIM))

            U_ho = v_unit * h_vec[None, :]
            for j in range(n_ho):
                for sign in (+1.0, -1.0):
                    du = sign * U_ho[j]
                    a_pert = anc["base_actions"] + (D_std * du)[None, :]
                    assert np.all((a_pert >= A_MIN) & (a_pert <= A_MAX)), "Unexpected Cube held-out clip!"
                    restore_cube_state(mj_model, mj_data, snap10)
                    for k in range(BLOCK_LEN):
                        env_unwrapped.step(a_pert[k])
                    sim_imgs.append(render_cube_rgb(env_unwrapped, 224))
                    sim_qpos.append(mj_data.qpos.copy())
                    sim_qvel.append(mj_data.qvel.copy())

        embs = encode_batch_images(model, img_tf, sim_imgs, device=device, batch_size=64)
        ctx_emb = embs[:3]
        z_base_end = embs[3]
        z_base_end_rep = embs[4]
        ctx_embs_all[idx] = ctx_emb

        base_rep_diff_norm = float(np.linalg.norm(z_base_end - z_base_end_rep))
        rep_rel_emb = base_rep_diff_norm / max(float(np.linalg.norm(z_base_end)), 1e-12)
        max_resp_rel_emb = max(max_resp_rel_emb, rep_rel_emb)
        assert rep_rel_emb < 0.01, f"Anchor {idx}: response repeat rel diff (vs emb) {rep_rel_emb:.4f} >= 0.01"

        mod_preds_30 = predict_batch_endpoints(
            model, ctx_emb, a_hist_norm, np.stack(mod_blocks_norm, axis=0), device=device
        )

        img_cursor = 5
        qp_cursor = 0
        mod_cursor = 0
        pix_dim = 224 * 224 * 3

        for ei, eps in enumerate(EPS_GRID):
            h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
            J_e_emb = np.empty((192, ACTION_DIM), dtype=np.float64)
            J_m_emb = np.empty((192, ACTION_DIM), dtype=np.float64)
            J_e_pose = np.empty((nv, ACTION_DIM), dtype=np.float64)
            J_e_pv = np.empty((2 * nv, ACTION_DIM), dtype=np.float64)
            J_e_pix = np.empty((pix_dim, ACTION_DIM), dtype=np.float64)
            coord_resp_norms = np.empty(ACTION_DIM, dtype=np.float64)

            for dim_i in range(ACTION_DIM):
                fp_e, fm_e = embs[img_cursor], embs[img_cursor + 1]
                fp_im, fm_im = sim_imgs[img_cursor], sim_imgs[img_cursor + 1]
                fp_qp, fm_qp = sim_qpos[qp_cursor], sim_qpos[qp_cursor + 1]
                fp_qv, fm_qv = sim_qvel[qp_cursor], sim_qvel[qp_cursor + 1]
                fp_m, fm_m = mod_preds_30[mod_cursor], mod_preds_30[mod_cursor + 1]

                coord_resp_norms[dim_i] = 0.5 * float(np.linalg.norm(fp_e - fm_e))
                denom = 2.0 * h_vec[dim_i]
                J_e_emb[:, dim_i] = (fp_e - fm_e) / denom
                J_m_emb[:, dim_i] = (fp_m - fm_m) / denom
                J_e_pose[:, dim_i] = (
                    phys_pose_tangent(mj_model, qp_base_end, fp_qp, dof_scales=dof_scales)
                    - phys_pose_tangent(mj_model, qp_base_end, fm_qp, dof_scales=dof_scales)
                ) / denom
                J_e_pv[:, dim_i] = (
                    phys_pose_vel_vec(
                        mj_model, qp_base_end, qv_base_end, fp_qp, fp_qv, CUBE_HORIZON_SEC, dof_scales
                    )
                    - phys_pose_vel_vec(
                        mj_model, qp_base_end, qv_base_end, fm_qp, fm_qv, CUBE_HORIZON_SEC, dof_scales
                    )
                ) / denom
                J_e_pix[:, dim_i] = (pixels_metric_vec(fp_im) - pixels_metric_vec(fm_im)) / denom

                img_cursor += 2
                qp_cursor += 2
                mod_cursor += 2

            # Strict Appendix D.4 denominator: baseline replay diff / median coordinate centered-response norm
            med_coord_resp = float(np.median(coord_resp_norms))
            rel_coord = base_rep_diff_norm / max(med_coord_resp, 1e-12)
            max_resp_rel_coord[ei] = max(max_resp_rel_coord[ei], rel_coord)
            if rel_coord > 0.01:
                n_exceed_d4_resp[ei] += 1
                if args.strict_d4_resp_gate:
                    raise AssertionError(
                        f"Anchor {idx} (eps={eps:g}): strict App. D.4 replay diff {rel_coord:.4f} > 0.01"
                    )

            J_env_emb[ei, idx] = J_e_emb
            J_mod_emb[ei, idx] = J_m_emb
            G_env_emb[ei, idx] = J_e_emb.T @ J_e_emb
            G_mod_emb[ei, idx] = J_m_emb.T @ J_m_emb
            G_env_pose[ei, idx] = J_e_pose.T @ J_e_pose
            G_env_posevel[ei, idx] = J_e_pv.T @ J_e_pv
            G_env_pix[ei, idx] = J_e_pix.T @ J_e_pix

            m_std = compute_gram_metrics(J_e_emb, J_m_emb, top_k=2, floor_rel=1e-6)
            m_1e8 = compute_gram_metrics(J_e_emb, J_m_emb, top_k=2, floor_rel=1e-8)
            per_scale_metrics[ei].append(m_std)
            per_scale_metrics_1e8[ei].append(m_1e8)
            if rep_dg is not None and idx < n_rep_anc:
                rep_dg[ei, idx, 0] = m_std["D_G"]

            for j in range(n_ho):
                ep_z, em_z = embs[img_cursor], embs[img_cursor + 1]
                ep_im, em_im = sim_imgs[img_cursor], sim_imgs[img_cursor + 1]
                ep_qp, em_qp = sim_qpos[qp_cursor], sim_qpos[qp_cursor + 1]
                ep_qv, em_qv = sim_qvel[qp_cursor], sim_qvel[qp_cursor + 1]

                r_emb_centered[ei, idx, j] = 0.5 * float(np.linalg.norm(ep_z - em_z))
                r_emb_plus[ei, idx, j] = float(np.linalg.norm(ep_z - z_base_end))
                r_emb_minus[ei, idx, j] = float(np.linalg.norm(em_z - z_base_end))

                dp_p = phys_pose_tangent(mj_model, qp_base_end, ep_qp, dof_scales=dof_scales)
                dp_m = phys_pose_tangent(mj_model, qp_base_end, em_qp, dof_scales=dof_scales)
                r_pose_centered[ei, idx, j] = 0.5 * float(np.linalg.norm(dp_p - dp_m))

                dpv_p = phys_pose_vel_vec(
                    mj_model, qp_base_end, qv_base_end, ep_qp, ep_qv, CUBE_HORIZON_SEC, dof_scales
                )
                dpv_m = phys_pose_vel_vec(
                    mj_model, qp_base_end, qv_base_end, em_qp, em_qv, CUBE_HORIZON_SEC, dof_scales
                )
                r_posevel_centered[ei, idx, j] = 0.5 * float(np.linalg.norm(dpv_p - dpv_m))

                r_pix_centered[ei, idx, j] = 0.5 * float(
                    np.linalg.norm(pixels_metric_vec(ep_im) - pixels_metric_vec(em_im))
                )

                img_cursor += 2
                qp_cursor += 2

        # Appendix A.4 / C repeatability check: (n_repeats - 1) extra live reruns per scale
        if rep_dg is not None and idx < n_rep_anc:
            for rep_i in range(1, n_repeats):
                rep_imgs: list[np.ndarray] = []
                for eps in EPS_GRID:
                    h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
                    for dim_i in range(ACTION_DIM):
                        for sign in (+1.0, -1.0):
                            du = np.zeros(ACTION_DIM, dtype=np.float64)
                            du[dim_i] = sign * h_vec[dim_i]
                            a_pert = anc["base_actions"] + (D_std * du)[None, :]
                            restore_cube_state(mj_model, mj_data, snap10)
                            for k in range(BLOCK_LEN):
                                env_unwrapped.step(a_pert[k])
                            rep_imgs.append(render_cube_rgb(env_unwrapped, 224))
                rep_embs = encode_batch_images(model, img_tf, rep_imgs, device=device, batch_size=64)
                for ei, eps in enumerate(EPS_GRID):
                    h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
                    sub = rep_embs[2 * ACTION_DIM * ei : 2 * ACTION_DIM * (ei + 1)]
                    J_e_rep = np.empty((192, ACTION_DIM), dtype=np.float64)
                    for dim_i in range(ACTION_DIM):
                        J_e_rep[:, dim_i] = (sub[2 * dim_i] - sub[2 * dim_i + 1]) / (2.0 * h_vec[dim_i])
                    rep_dg[ei, idx, rep_i] = compute_gram_metrics(J_e_rep, J_mod_emb[ei, idx], top_k=2)["D_G"]

        if (idx + 1) % log_every == 0 or (idx + 1) == n_anchors:
            elapsed = time.time() - t_eval_start
            rate = (idx + 1) / max(elapsed, 1e-6)
            rem = (n_anchors - idx - 1) / max(rate, 1e-6)
            print(
                f"[Progress] {idx + 1:3d}/{n_anchors} anchors "
                f"({elapsed:.1f}s elapsed, ~{rem:.1f}s left) | "
                f"ctx_pix={max_ctx_pix_diff}, br_pix={max_branch_pix_diff}, "
                f"qpos={max_branch_qpos_diff:.1e}, resp_emb={max_resp_rel_emb:.2e}, "
                f"resp_coord@1e-3={max_resp_rel_coord[0]:.2e}"
            )

    world.close()

    # =================== REPEATABILITY AUDIT (App. A.4 / C) ===================
    repeatability: dict[str, Any] = {"enabled": rep_dg is not None}
    if rep_dg is not None:
        dg_all_scales = np.column_stack(
            [[per_scale_metrics[ei][i]["D_G"] for i in range(n_anchors)] for ei in range(n_eps)]
        )  # (N, 3)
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

    report: dict[str, Any] = {
        "meta": {
            "mode": mode_name,
            "env": "swm/OGBCube-v0",
            "env_type": "single",
            "n_anchors": n_anchors,
            "n_episodes": int(len(np.unique(episode_ids))),
            "action_dim": ACTION_DIM,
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
                "max_resp_rel_diff": max_resp_rel_emb,
                "max_resp_rel_vs_coord_resp": {
                    f"{eps:g}": float(max_resp_rel_coord[ei]) for ei, eps in enumerate(EPS_GRID)
                },
                "n_exceed_1pct_coord_resp_gate": {
                    f"{eps:g}": int(n_exceed_d4_resp[ei]) for ei, eps in enumerate(EPS_GRID)
                },
                "median_arch_qpos_drift": float(np.median(drift_qpos10)),
                "max_arch_qpos_drift": float(np.max(drift_qpos10)),
                "median_arch_qvel_drift": float(np.median(drift_qvel10)),
                "max_arch_qvel_drift": float(np.max(drift_qvel10)),
            },
            "runtime_sec": float(time.time() - t0),
        },
        "repeatability": repeatability,
        "scales": {},
        "table6_output_spaces": {},
    }

    eye_d = np.eye(ACTION_DIM, dtype=np.float64) / ACTION_DIM
    for ei, eps in enumerate(EPS_GRID):
        h_vec = eps * (A_MAX - A_MIN) / (2.0 * D_std)
        ms = per_scale_metrics[ei]
        ms8 = per_scale_metrics_1e8[ei]
        dgs = np.array([m["D_G"] for m in ms])
        ths = np.array([m["theta1_deg"] for m in ms])
        tk2 = np.array([m["topk_max_angle_deg"] for m in ms])
        g1e = np.array([m["gap1_env"] for m in ms])
        g2e = np.array([m["gap2_env"] for m in ms])
        ke = np.array([m["kappa_env"] for m in ms])
        km = np.array([m["kappa_model"] for m in ms])
        fe = np.array([m["floor_env"] for m in ms], dtype=np.float64)
        fm = np.array([m["floor_model"] for m in ms], dtype=np.float64)
        gains = np.array([m["gain_ratio"] for m in ms])
        cos_s = np.array([m["cos_signed"] for m in ms])
        c1_s = np.array([m["c1_signed"] for m in ms])

        refs = compute_calibration_references(G_env_emb[ei], G_mod_emb[ei], n_draws=n_cal_draws, seed=args.seed)
        dg_med, dg_lo, dg_hi = episode_cluster_bootstrap_ci(dgs, episode_ids, n_boot, 42)
        th_med, th_lo, th_hi = episode_cluster_bootstrap_ci(ths, episode_ids, n_boot, 42)
        tk_med, tk_lo, tk_hi = episode_cluster_bootstrap_ci(tk2, episode_ids, n_boot, 42)

        # Spectral-gap subset summaries (arXiv:2610.31716 App. C)
        mask_g1 = g1e >= 0.1
        mask_g2 = g2e >= 0.1

        w_env, w_iso, w_mod, w_ora, w_one = [], [], [], [], []
        w_pose, w_pv, w_pix = [], [], []
        for idx in range(n_anchors):
            U_ho = v_heldout_all[idx] * h_vec[None, :]
            Ge = G_env_emb[ei, idx]
            Gm = G_mod_emb[ei, idx]
            tr_e, tr_m = float(np.trace(Ge)), float(np.trace(Gm))
            G_iso = tr_e * eye_d
            G_ora = Gm * (tr_e / tr_m)

            w_env.append(compute_wape(Ge, U_ho, r_emb_centered[ei, idx]))
            w_iso.append(compute_wape(G_iso, U_ho, r_emb_centered[ei, idx]))
            w_mod.append(compute_wape(Gm, U_ho, r_emb_centered[ei, idx]))
            w_ora.append(compute_wape(G_ora, U_ho, r_emb_centered[ei, idx]))
            w_one.append(compute_one_sided_wape(Ge, U_ho, r_emb_plus[ei, idx], r_emb_minus[ei, idx]))

            w_pose.append(compute_wape(G_env_pose[ei, idx], U_ho, r_pose_centered[ei, idx]))
            w_pv.append(compute_wape(G_env_posevel[ei, idx], U_ho, r_posevel_centered[ei, idx]))
            w_pix.append(compute_wape(G_env_pix[ei, idx], U_ho, r_pix_centered[ei, idx]))

        w_env_a, w_iso_a, w_mod_a, w_ora_a, w_one_a = map(np.array, (w_env, w_iso, w_mod, w_ora, w_one))
        diff_mod_iso = episode_cluster_bootstrap_ci(dgs - refs["D_iso"], episode_ids, n_boot, 42)
        diff_mod_shuf = episode_cluster_bootstrap_ci(dgs - refs["D_shuffle"], episode_ids, n_boot, 42)

        report["scales"][f"{eps:g}"] = {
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
            "topk_angle_median_deg": tk_med,
            "topk_angle_ci95_deg": [tk_lo, tk_hi],
            "topk_angle_iqr_deg": [float(np.percentile(tk2, 25)), float(np.percentile(tk2, 75))],
            "gap1_ge_01": {
                "n": int(mask_g1.sum()),
                "theta1_median_deg": float(np.median(ths[mask_g1])) if mask_g1.any() else None,
                "D_G_median": float(np.median(dgs[mask_g1])) if mask_g1.any() else None,
            },
            "gap2_ge_01": {
                "n": int(mask_g2.sum()),
                "topk_angle_median_deg": float(np.median(tk2[mask_g2])) if mask_g2.any() else None,
            },
            "kappa_env_median": float(np.median(ke)),
            "kappa_mod_median": float(np.median(km)),
            "kappa_env_floor_pct": float(np.mean(fe) * 100.0),
            "kappa_mod_floor_pct": float(np.mean(fm) * 100.0),
            "kappa_floor_1e8": {
                "kappa_env_median": float(np.median([m["kappa_env"] for m in ms8])),
                "kappa_mod_median": float(np.median([m["kappa_model"] for m in ms8])),
                "kappa_env_floor_pct": float(np.mean([m["floor_env"] for m in ms8]) * 100.0),
                "kappa_mod_floor_pct": float(np.mean([m["floor_model"] for m in ms8]) * 100.0),
            },
            "gain_ratio_median": float(np.median(gains)),
            "cos_signed_median": float(np.median(cos_s)),
            "c1_signed_median": float(np.median(c1_s)),
            "c_k_signed_medians": [
                float(np.nanmedian([m["c_k_signed"][k] for m in ms])) for k in range(ACTION_DIM)
            ],
            "wape_env_pct": float(np.nanmedian(w_env_a) * 100.0),
            "wape_iso_pct": float(np.nanmedian(w_iso_a) * 100.0),
            "wape_model_pct": float(np.nanmedian(w_mod_a) * 100.0),
            "wape_oracle_pct": float(np.nanmedian(w_ora_a) * 100.0),
            "wape_onesided_pct": float(np.nanmedian(w_one_a) * 100.0),
            "wape_pose_frac": float(np.nanmedian(w_pose)),
            "wape_posevel_frac": float(np.nanmedian(w_pv)),
            "wape_pix_frac": float(np.nanmedian(w_pix)),
        }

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
        rot_deg = [
            float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            abs(np.dot(np.linalg.eigh(G_arr[0, idx])[1][:, -1], np.linalg.eigh(G_arr[2, idx])[1][:, -1])),
                            0.0,
                            1.0,
                        )
                    )
                )
            )
            for idx in range(n_anchors)
        ]
        w_val = report["scales"]["0.001"][w_key]
        if w_key.endswith("_pct"):
            w_val = w_val / 100.0
        report["table6_output_spaces"][name] = {
            "gram_change_median": float(np.median(delta_g)),
            "top1_rotation_deg_median": float(np.median(rot_deg)),
            "primary_wape_frac": float(w_val),
        }

    t13 = CUBE_2610_TARGETS["scales"]["0.001"]
    s13 = report["scales"]["0.001"]
    print(
        f"\n[{mode_name} summary @ eps=1e-3, N={n_anchors}] "
        f"D_G={s13['D_G_median']:.3f} (ref {t13['D_G']}), "
        f"th1={s13['theta1_median_deg']:.2f}° (ref {t13['theta1_deg']}°), "
        f"top2={s13['topk_angle_median_deg']:.2f}° (ref {t13['top2_angle_deg']}°), "
        f"WAPE={s13['wape_model_pct']:.1f}% (ref {t13['wape_model_pct']}%)"
    )
    print(
        f"[Spectral gaps @ 1e-3] gap1>=0.1: n={s13['gap1_ge_01']['n']}, th1={s13['gap1_ge_01']['theta1_median_deg']} | "
        f"gap2>=0.1: n={s13['gap2_ge_01']['n']}, top2={s13['gap2_ge_01']['topk_angle_median_deg']}"
    )
    print(
        f"[D.4 resp gate @ 1e-3] vs ||z||={max_resp_rel_emb:.2e} | "
        f"vs coord-resp={max_resp_rel_coord[0]:.2e} (exceed 1%: {int(n_exceed_d4_resp[0])}/{n_anchors})"
    )
    if repeatability["enabled"]:
        print(
            f"[Repeatability] repeat_ICC={repeatability['repeat_icc_by_scale']} | "
            f"cross_scale_ICC={repeatability['cross_scale_icc_D_G']:.3f} | "
            f"Spearman={repeatability['cross_scale_spearman_D_G']}"
        )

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
        mocap_pos10=mocap_pos10_all,
        mocap_quat10=mocap_quat10_all,
        ctrl10=ctrl10_all,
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
    print(f"[Saved] Bank:   {save_bank}")
    print(f"[Saved] Report: {out_json}")


if __name__ == "__main__":
    main()
