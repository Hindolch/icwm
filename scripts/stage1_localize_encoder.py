"""Stage 1 / Extension 1: Encoder-Depth Scale-Curvature Localization on Reacher.

Traces cross-scale Gram fragility (1e-3 -> 1e-2) through every stage of the frozen
LeWM ViT-tiny encoder across all 458 Reacher anchors:
  physical pose -> pose+vel -> RGB pixels -> enc.patch_embed (patches)
  -> enc.blocks.{0..11} (CLS & patches) -> enc.norm (CLS & patches) -> enc.proj (SIGReg)

Also runs two zero-retraining diagnostics from RESEARCH.md Section 2.2:
  1. Model-vs-Encoder-Stage alignment: D_G(G_model, G_enc[stage]) across depth.
  2. Sub-pixel Gaussian smoothing check (sigma in {0.5, 1.0, 2.0} px) testing whether
     high-frequency pixel/patch-boundary noise drives the 1e-3 scale jump.

Outputs:
  - D:\ICWM\artifacts\caches\reacher_enc_layers.npz
  - D:\ICWM\artifacts\reacher_stage1_encoder.json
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
import torch.nn.functional as F
from torchvision import tv_tensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_reacher_cem import build_img_transform

from icwm.action_geometry import (
    compute_gram_metrics,
    cross_scale_gram_change,
    episode_cluster_bootstrap_ci,
    load_counterfactual_bank,
)
from icwm.wml_support import (
    add_checkpoint_trust_argument,
    worldmodellens_git_sha,
)
from world_model_lens.backends import LeWMAdapter

BLOCK_LEN = 5
ACTION_DIM = 2
A_MIN, A_MAX = -1.0, 1.0


def preprocess_hwc_batch(imgs_hwc: np.ndarray, img_tf) -> torch.Tensor:
    """Convert (B, H, W, 3) uint8 -> (B, 3, 224, 224) normalized float32 tensor."""
    t_list = []
    for im in imgs_hwc:
        t_list.append(img_tf(tv_tensors.Image(im.copy().transpose(2, 0, 1))))
    return torch.stack(t_list, dim=0)


def gaussian_blur_batch(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian blur on (B, C, H, W) tensor with reflect padding."""
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    out = F.conv2d(out, kx, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode="reflect")
    out = F.conv2d(out, ky, groups=c)
    return out


def snapshot_data(physics) -> mujoco.MjData:
    snap = mujoco.MjData(physics.model.ptr)
    mujoco.mj_copyData(snap, physics.model.ptr, physics.data.ptr)
    return snap


def restore_data(physics, snap: mujoco.MjData) -> None:
    mujoco.mj_copyData(physics.data.ptr, physics.model.ptr, snap)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def gram_from_endpoints(
    y_plus: np.ndarray, y_minus: np.ndarray, h_v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute finite-diff Jacobian (D, d_a) and Gram (d_a, d_a) from endpoints (d_a, D)."""
    # y_plus, y_minus: (d_a, D) float64
    J = ((y_plus - y_minus) / (2.0 * h_v[:, None])).T  # (D, d_a)
    G = J.T @ J
    return J, G


def summarize_stage(
    name: str,
    G_stage: np.ndarray,  # (E, N, 2, 2)
    G_model: np.ndarray,  # (E, N, 2, 2)
    G_env_final: np.ndarray,  # (E, N, 2, 2)
    episode_ids: np.ndarray,
    eps_grid: np.ndarray,
) -> dict:
    """Compute cross-scale Gram change (1e-3 -> 1e-2), per-scale kappa, and alignment to model/final."""
    cs_13_12 = cross_scale_gram_change(G_stage[0], G_stage[2])
    cs_13_33 = cross_scale_gram_change(G_stage[0], G_stage[1])
    cs_33_12 = cross_scale_gram_change(G_stage[1], G_stage[2])

    dg_cs_med, dg_cs_lo, dg_cs_hi = episode_cluster_bootstrap_ci(
        cs_13_12["delta_g"], episode_ids, n_boot=2000, seed=42
    )
    rot_cs_med, rot_cs_lo, rot_cs_hi = episode_cluster_bootstrap_ci(
        cs_13_12["rot_deg"], episode_ids, n_boot=2000, seed=42
    )

    per_eps = {}
    for e_idx, eps in enumerate(eps_grid):
        Ge = G_stage[e_idx]
        Gm = G_model[e_idx]
        Gf = G_env_final[e_idx]
        n = Ge.shape[0]
        kappas = np.empty(n, dtype=np.float64)
        dg_vs_mod = np.empty(n, dtype=np.float64)
        th_vs_mod = np.empty(n, dtype=np.float64)
        dg_vs_fin = np.empty(n, dtype=np.float64)
        th_vs_fin = np.empty(n, dtype=np.float64)
        traces = np.trace(Ge, axis1=1, axis2=2)

        for i in range(n):
            ev, vec = np.linalg.eigh(Ge[i])
            kappas[i] = float(ev[-1]) / max(float(ev[0]), 1e-6 * float(ev[-1]), 1e-12)
            gn = Ge[i] / traces[i]

            gmn = Gm[i] / float(np.trace(Gm[i]))
            dg_vs_mod[i] = float(np.linalg.norm(gmn - gn, ord="fro"))
            _, vm = np.linalg.eigh(Gm[i])
            th_vs_mod[i] = float(
                np.degrees(np.arccos(np.clip(abs(np.dot(vec[:, -1], vm[:, -1])), 0.0, 1.0)))
            )

            gfn = Gf[i] / float(np.trace(Gf[i]))
            dg_vs_fin[i] = float(np.linalg.norm(gfn - gn, ord="fro"))
            _, vf = np.linalg.eigh(Gf[i])
            th_vs_fin[i] = float(
                np.degrees(np.arccos(np.clip(abs(np.dot(vec[:, -1], vf[:, -1])), 0.0, 1.0)))
            )

        dgm_m, dgm_lo, dgm_hi = episode_cluster_bootstrap_ci(dg_vs_mod, episode_ids, 2000, 42)
        thm_m, thm_lo, thm_hi = episode_cluster_bootstrap_ci(th_vs_mod, episode_ids, 2000, 42)
        per_eps[f"{eps:g}"] = {
            "kappa_median": float(np.median(kappas)),
            "trace_median": float(np.median(traces)),
            "D_G_vs_model_median": dgm_m,
            "D_G_vs_model_ci95": [dgm_lo, dgm_hi],
            "theta1_vs_model_median_deg": thm_m,
            "theta1_vs_model_ci95_deg": [thm_lo, thm_hi],
            "D_G_vs_enc_proj_median": float(np.median(dg_vs_fin)),
            "theta1_vs_enc_proj_median_deg": float(np.median(th_vs_fin)),
        }

    return {
        "stage": name,
        "cross_scale_1e3_to_1e2": {
            "gram_change_median": dg_cs_med,
            "gram_change_ci95": [dg_cs_lo, dg_cs_hi],
            "gram_change_iqr": cs_13_12["gram_change_iqr"],
            "top1_rot_median_deg": rot_cs_med,
            "top1_rot_ci95_deg": [rot_cs_lo, rot_cs_hi],
            "top1_rot_iqr_deg": cs_13_12["top1_rot_iqr_deg"],
        },
        "cross_scale_1e3_to_3e3_median": cs_13_33["gram_change_median"],
        "cross_scale_3e3_to_1e2_median": cs_33_12["gram_change_median"],
        "per_eps": per_eps,
    }


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 / Extension 1: Encoder-depth localization")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-reacher")
    parser.add_argument(
        "--bank", type=Path, default=REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz"
    )
    parser.add_argument(
        "--out-npz", type=Path, default=REPO_ROOT / "artifacts" / "caches" / "reacher_enc_layers.npz"
    )
    parser.add_argument(
        "--out-json", type=Path, default=REPO_ROOT / "artifacts" / "reacher_stage1_encoder.json"
    )
    parser.add_argument("--limit", type=int, default=0, help="0 = all anchors")
    parser.add_argument("--device", type=str, default="auto")
    add_checkpoint_trust_argument(parser)
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    bank = load_counterfactual_bank(args.bank)
    n_anchors = bank.n_anchors if args.limit <= 0 else min(args.limit, bank.n_anchors)
    eps_grid = bank.eps_grid
    n_eps = len(eps_grid)

    adapter = LeWMAdapter.from_checkpoint(args.ckpt_dir, device=device, freeze=True, trust_config=args.trust_config)
    img_tf = build_img_transform(224)

    # All 15 encoder hooks: enc.patch_embed, enc.blocks.0..11, enc.norm, enc.proj
    enc_hooks = adapter.encoder_hook_names
    cls_stages = [h for h in enc_hooks if h != "enc.patch_embed"]  # 14 stages (CLS has signal)
    patch_stages = [h for h in enc_hooks if h != "enc.proj"]  # 14 stages (256 patch tokens)
    blur_sigmas = [0.5, 1.0, 2.0]

    print(
        f"[Ext1] device={device} | N={n_anchors} | eps={eps_grid.tolist()} | "
        f"cls_stages={len(cls_stages)} | patch_stages={len(patch_stages)} | blurs={blur_sigmas}"
    )

    # Set up Reacher env cleanly (matching reproduce_reacher_2610.py)
    world = swm.World(
        env_name="swm/ReacherDMControl-v0",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=300,
        task="qpos_match",
    )
    env = world.envs.envs[0].unwrapped
    env.reset(seed=0)
    physics = env.env.physics

    # Allocate storage
    J_cls = np.empty((len(cls_stages), n_eps, n_anchors, 192, ACTION_DIM), dtype=np.float64)
    G_cls = np.empty((len(cls_stages), n_eps, n_anchors, ACTION_DIM, ACTION_DIM), dtype=np.float64)
    G_patch = np.empty((len(patch_stages), n_eps, n_anchors, ACTION_DIM, ACTION_DIM), dtype=np.float64)
    G_blur = np.empty((len(blur_sigmas), n_eps, n_anchors, ACTION_DIM, ACTION_DIM), dtype=np.float64)
    J_blur = np.empty((len(blur_sigmas), n_eps, n_anchors, 192, ACTION_DIM), dtype=np.float64)

    max_ctx_pix_diff = 0
    max_proj_gram_diff = 0.0
    t0 = time.time()

    for idx in range(n_anchors):
        env.reset(seed=0)
        physics = env.env.physics
        env.set_state(bank.qpos10[idx], bank.qvel10[idx])
        im10 = env.render(224, 224).copy()
        ctx_diff = int(np.abs(im10.astype(np.int16) - bank.context_imgs[idx, 2].astype(np.int16)).max())
        max_ctx_pix_diff = max(max_ctx_pix_diff, ctx_diff)
        assert ctx_diff == 0, f"Anchor {idx}: step-10 pixel replay mismatch {ctx_diff}"

        snap10 = snapshot_data(physics)
        a_base = bank.base_actions[idx]  # (5, 2)

        # Render all 3 scales x 2 dims x 2 signs = 12 perturbed end frames
        pert_imgs = []
        h_vecs = []
        for eps in eps_grid:
            h_v = bank.h_vec(float(eps), A_MIN, A_MAX)
            h_vecs.append(h_v)
            for dim_i in range(ACTION_DIM):
                delta = bank.D_std[dim_i] * h_v[dim_i]
                for sign in (+1.0, -1.0):
                    restore_data(physics, snap10)
                    a_pert = a_base.copy()
                    a_pert[:, dim_i] += sign * delta
                    for k in range(BLOCK_LEN):
                        env.step(a_pert[k])
                    pert_imgs.append(env.render(224, 224).copy())

        imgs_t = preprocess_hwc_batch(np.stack(pert_imgs, axis=0), img_tf).to(device)  # (12, 3, 224, 224)

        # Single GPU pass capturing full tokens (CLS + 256 patches) at all 15 encoder stages
        _, cache_full = adapter.encode_with_cache(imgs_t, hook_names=enc_hooks, cls_only=False)

        # Extract CLS Jacobians & Grams (14 stages: enc.blocks.0..11, enc.norm, enc.proj)
        for s_idx, hname in enumerate(cls_stages):
            t_act = cache_full[hname]
            if hname == "enc.proj":
                arr = t_act.double().cpu().numpy()  # (12, 192)
            else:
                arr = t_act[:, 0, :].double().cpu().numpy()  # CLS token (12, 192)
            for e_idx in range(n_eps):
                sub = arr[4 * e_idx : 4 * (e_idx + 1)]  # (+0, -0, +1, -1)
                y_plus = sub[[0, 2]]
                y_minus = sub[[1, 3]]
                J, G = gram_from_endpoints(y_plus, y_minus, h_vecs[e_idx])
                J_cls[s_idx, e_idx, idx] = J
                G_cls[s_idx, e_idx, idx] = G

        # Parity audit: enc.proj must match bank.J_env_emb
        proj_idx = cls_stages.index("enc.proj")
        dg_chk = compute_gram_metrics(bank.J_env_emb[0, idx], J_cls[proj_idx, 0, idx])["D_G"]
        max_proj_gram_diff = max(max_proj_gram_diff, dg_chk)
        assert dg_chk < 1e-3, f"Anchor {idx}: enc.proj parity mismatch DG_diff={dg_chk:.2e}"

        # Extract patch-token Grams directly on GPU (avoids copying 49152-d arrays per stage)
        for p_idx, hname in enumerate(patch_stages):
            # Exclude CLS token (index 0); flatten 256*192 patches per image
            p_flat = cache_full[hname][:, 1:, :].reshape(12, -1).double()  # (12, 49152)
            for e_idx in range(n_eps):
                hv = torch.from_numpy(h_vecs[e_idx]).to(device=device, dtype=torch.float64)
                sub = p_flat[4 * e_idx : 4 * (e_idx + 1)]
                J_t = torch.stack(
                    [(sub[0] - sub[1]) / (2.0 * hv[0]), (sub[2] - sub[3]) / (2.0 * hv[1])], dim=1
                )  # (49152, 2)
                G_t = (J_t.T @ J_t).cpu().numpy()
                G_patch[p_idx, e_idx, idx] = G_t

        # Sub-pixel smoothing diagnostic on rendered images -> enc.proj
        with torch.inference_mode():
            for b_idx, sigma in enumerate(blur_sigmas):
                blurred = gaussian_blur_batch(imgs_t, sigma=sigma)
                emb_b, _ = adapter.encode(blurred)
                arr_b = emb_b.double().cpu().numpy()
                for e_idx in range(n_eps):
                    sub = arr_b[4 * e_idx : 4 * (e_idx + 1)]
                    J_b, G_b = gram_from_endpoints(sub[[0, 2]], sub[[1, 3]], h_vecs[e_idx])
                    J_blur[b_idx, e_idx, idx] = J_b
                    G_blur[b_idx, e_idx, idx] = G_b

        if (idx + 1) % 50 == 0 or (idx + 1) == n_anchors:
            el = time.time() - t0
            rate = (idx + 1) / max(el, 1e-6)
            eta = (n_anchors - idx - 1) / max(rate, 1e-6)
            print(
                f"  [{idx + 1:3d}/{n_anchors}] {el:5.1f}s ({rate:.2f} anc/s, ETA {eta:.0f}s) | "
                f"max_pix_diff={max_ctx_pix_diff} | max_proj_DG_diff={max_proj_gram_diff:.2e}"
            )

    world.close()

    ep_ids = bank.episode_ids[:n_anchors]
    G_mod = bank.G_mod_emb[:, :n_anchors]
    G_fin = bank.G_env_emb[:, :n_anchors]

    # Summarize all stages: pose, pose+vel, pixels, patch-token depth, CLS depth, blurred enc.proj
    pre_stages = [
        ("phys.pose", bank.G_env_pose[:, :n_anchors]),
        ("phys.posevel", bank.G_env_posevel[:, :n_anchors]),
        ("rgb.pixels", bank.G_env_pix[:, :n_anchors]),
    ]
    summary_pre = [summarize_stage(nm, G, G_mod, G_fin, ep_ids, eps_grid) for nm, G in pre_stages]
    summary_patch = [
        summarize_stage(f"{hname} [patches]", G_patch[i], G_mod, G_fin, ep_ids, eps_grid)
        for i, hname in enumerate(patch_stages)
    ]
    summary_cls = [
        summarize_stage(
            hname if hname == "enc.proj" else f"{hname} [CLS]",
            G_cls[i],
            G_mod,
            G_fin,
            ep_ids,
            eps_grid,
        )
        for i, hname in enumerate(cls_stages)
    ]
    summary_blur = [
        summarize_stage(f"blur(sigma={sig:g})->enc.proj", G_blur[i], G_mod, G_fin, ep_ids, eps_grid)
        for i, sig in enumerate(blur_sigmas)
    ]

    # Save .npz cache
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        cls_stage_names=np.array(cls_stages),
        patch_stage_names=np.array(patch_stages),
        blur_sigmas=np.array(blur_sigmas, dtype=np.float64),
        eps_grid=eps_grid,
        episode_ids=ep_ids,
        J_cls=J_cls,
        G_cls=G_cls,
        G_patch=G_patch,
        J_blur=J_blur,
        G_blur=G_blur,
    )

    report = {
        "provenance": {
            "script": "scripts/stage1_localize_encoder.py",
            "worldmodellens_git_sha": worldmodellens_git_sha(),
            "ckpt_dir": str(args.ckpt_dir),
            "ckpt_weights_sha256": file_sha256(args.ckpt_dir / "weights.pt"),
            "bank_path": str(args.bank),
            "mujoco_version": mujoco.__version__,
            "torch_version": torch.__version__,
            "n_anchors": n_anchors,
            "max_ctx_pix_diff": max_ctx_pix_diff,
            "max_proj_gram_diff": max_proj_gram_diff,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "pre_encoder": summary_pre,
        "patch_tokens": summary_patch,
        "cls_tokens": summary_cls,
        "blur_diagnostic": summary_blur,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Pretty console table
    print("\n" + "=" * 108)
    print("EXTENSION 1 — ENCODER-DEPTH SCALE-CURVATURE LOCALIZATION (Reacher, N=%d)" % n_anchors)
    print("=" * 108)
    hdr = f"{'Stage':<28} | {'dG(1e-3->1e-2)':>15} | {'Rot(deg)':>9} | {'k(1e-3)':>8} | {'k(1e-2)':>8} | {'DG_vs_Mod(1e-3)':>15} | {'DG_vs_Mod(1e-2)':>15}"
    print(hdr)
    print("-" * len(hdr))
    for grp_name, grp in [
        ("--- Physical / Pixel ---", summary_pre),
        ("--- Patch Tokens (256x192) ---", summary_patch),
        ("--- CLS Token -> SIGReg Proj (192-d) ---", summary_cls),
        ("--- Sub-Pixel Blur Diagnostic ---", summary_blur),
    ]:
        print(grp_name)
        for row in grp:
            cs = row["cross_scale_1e3_to_1e2"]
            p13 = row["per_eps"]["0.001"]
            p12 = row["per_eps"]["0.01"]
            print(
                f"{row['stage']:<28} | {cs['gram_change_median']:15.4f} | "
                f"{cs['top1_rot_median_deg']:9.2f} | {p13['kappa_median']:8.2f} | {p12['kappa_median']:8.2f} | "
                f"{p13['D_G_vs_model_median']:15.4f} | {p12['D_G_vs_model_median']:15.4f}"
            )
    print(f"\nSaved cache -> {args.out_npz}")
    print(f"Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
