"""Stage 2 / Extension 1: Encoder-Depth Scale-Curvature Localization on OGBench Cube.

Traces cross-scale Gram fragility (1e-3 -> 1e-2) through every stage of the frozen
LeWM ViT-tiny encoder across Cube anchors (d_a = 5):
  physical pose -> pose+vel -> RGB pixels -> enc.patch_embed (patches)
  -> enc.blocks.{0..11} (CLS & patches) -> enc.norm (CLS & patches) -> enc.proj (SIGReg)

Also runs two zero-retraining diagnostics from RESEARCH_PROGRAM.md Section 2.2:
  1. Model-vs-Encoder-Stage alignment: D_G(G_model, G_enc[stage]) and Top-2 principal
     angle across depth.
  2. Sub-pixel Gaussian smoothing check (sigma in {0.5, 1.0, 2.0} px) testing whether
     high-frequency pixel/patch-boundary noise drives the 1e-3 scale jump.

Supports --smoke (6 anchors), --quick (30 anchors), and full mode (500 anchors).

Requires `mocap_pos10`, `mocap_quat10`, `ctrl10` saved by `reproduce_cube_2610.py`
(and `mj_forward` inside `render_cube_rgb`) because `swm/OGBCube-v0`'s `reset()` drops `seed`.

Outputs:
  - artifacts/caches/[smoke_|quick_]cube_enc_layers.npz
  - artifacts/[smoke_|quick_]cube_stage2_encoder.json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_reacher_cem import build_img_transform
from reproduce_cube_2610 import (
    get_mujoco_handles,
    render_cube_rgb,
    restore_cube_state,
    snapshot_cube_state,
)
from stage1_localize_encoder import (
    gaussian_blur_batch,
    gram_from_endpoints,
    preprocess_hwc_batch,
)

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
A_MIN, A_MAX = -1.0, 1.0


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


def _top2_principal_angle_deg(G_a: np.ndarray, G_b: np.ndarray, top_k: int = 2) -> float:
    """Principal angle (deg) between top-k eigenspaces of two symmetric PSD Gram matrices."""
    _, va = np.linalg.eigh(G_a)
    _, vb = np.linalg.eigh(G_b)
    va = va[:, ::-1]
    vb = vb[:, ::-1]
    sv = np.linalg.svd(va[:, :top_k].T @ vb[:, :top_k], compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    return float(np.degrees(np.arccos(float(np.min(sv)))))


def summarize_cube_stage(
    name: str,
    G_stage: np.ndarray,  # (E, N, d_a, d_a)
    G_model: np.ndarray,  # (E, N, d_a, d_a)
    G_env_final: np.ndarray,  # (E, N, d_a, d_a)
    episode_ids: np.ndarray,
    eps_grid: np.ndarray,
    top_k: int = 2,
    n_boot: int = 2000,
) -> dict:
    """Cross-scale Gram change, per-scale kappa, and top-1 / top-k alignment vs model & final."""
    cs_13_12 = cross_scale_gram_change(G_stage[0], G_stage[2])
    cs_13_33 = cross_scale_gram_change(G_stage[0], G_stage[1])
    cs_33_12 = cross_scale_gram_change(G_stage[1], G_stage[2])

    dg_cs_med, dg_cs_lo, dg_cs_hi = episode_cluster_bootstrap_ci(
        cs_13_12["delta_g"], episode_ids, n_boot=n_boot, seed=42
    )
    rot_cs_med, rot_cs_lo, rot_cs_hi = episode_cluster_bootstrap_ci(
        cs_13_12["rot_deg"], episode_ids, n_boot=n_boot, seed=42
    )

    d_a = G_stage.shape[-1]
    per_eps = {}
    for e_idx, eps in enumerate(eps_grid):
        Ge = G_stage[e_idx]
        Gm = G_model[e_idx]
        Gf = G_env_final[e_idx]
        n = Ge.shape[0]
        kappas = np.empty(n, dtype=np.float64)
        dg_vs_mod = np.empty(n, dtype=np.float64)
        th_vs_mod = np.empty(n, dtype=np.float64)
        tk_vs_mod = np.full(n, np.nan, dtype=np.float64)
        dg_vs_fin = np.empty(n, dtype=np.float64)
        th_vs_fin = np.empty(n, dtype=np.float64)
        tk_vs_fin = np.full(n, np.nan, dtype=np.float64)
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

            if 1 < top_k < d_a:
                tk_vs_mod[i] = _top2_principal_angle_deg(Ge[i], Gm[i], top_k=top_k)
                tk_vs_fin[i] = _top2_principal_angle_deg(Ge[i], Gf[i], top_k=top_k)

        dgm_m, dgm_lo, dgm_hi = episode_cluster_bootstrap_ci(dg_vs_mod, episode_ids, n_boot, 42)
        thm_m, thm_lo, thm_hi = episode_cluster_bootstrap_ci(th_vs_mod, episode_ids, n_boot, 42)
        rec = {
            "kappa_median": float(np.median(kappas)),
            "trace_median": float(np.median(traces)),
            "D_G_vs_model_median": dgm_m,
            "D_G_vs_model_ci95": [dgm_lo, dgm_hi],
            "theta1_vs_model_median_deg": thm_m,
            "theta1_vs_model_ci95_deg": [thm_lo, thm_hi],
            "D_G_vs_enc_proj_median": float(np.median(dg_vs_fin)),
            "theta1_vs_enc_proj_median_deg": float(np.median(th_vs_fin)),
        }
        if 1 < top_k < d_a:
            tkm_m, tkm_lo, tkm_hi = episode_cluster_bootstrap_ci(tk_vs_mod, episode_ids, n_boot, 42)
            rec["topk_angle_vs_model_median_deg"] = tkm_m
            rec["topk_angle_vs_model_ci95_deg"] = [tkm_lo, tkm_hi]
            rec["topk_angle_vs_enc_proj_median_deg"] = float(np.nanmedian(tk_vs_fin))
        per_eps[f"{eps:g}"] = rec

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
    parser = argparse.ArgumentParser(description="Stage 2 / Extension 1: Cube encoder-depth localization")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-cube")
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--out-npz", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="0 = all anchors")
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    add_checkpoint_trust_argument(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    mode_name = "smoke" if args.smoke else ("quick" if args.quick else "full")
    if args.smoke:
        bank_path = args.bank or (REPO_ROOT / "artifacts" / "banks" / "smoke_cube_anchors_v1.npz")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "smoke_cube_enc_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "smoke_cube_stage2_encoder.json")
        limit = args.limit or 6
        n_boot = args.n_boot or 50
    elif args.quick:
        q_bank = REPO_ROOT / "artifacts" / "banks" / "quick_cube_anchors_v1.npz"
        f_bank = REPO_ROOT / "artifacts" / "banks" / "cube_anchors_v1.npz"
        bank_path = args.bank or (q_bank if q_bank.exists() else f_bank)
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "quick_cube_enc_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "quick_cube_stage2_encoder.json")
        limit = args.limit or 30
        n_boot = args.n_boot or 200
    else:
        bank_path = args.bank or (REPO_ROOT / "artifacts" / "banks" / "cube_anchors_v1.npz")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "cube_enc_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "cube_stage2_encoder.json")
        limit = args.limit
        n_boot = args.n_boot or 2000

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    bank = load_counterfactual_bank(bank_path)
    with np.load(bank_path) as raw_bank:
        mocap_pos10 = raw_bank["mocap_pos10"]
        mocap_quat10 = raw_bank["mocap_quat10"]
        ctrl10 = raw_bank["ctrl10"]

    n_anchors = bank.n_anchors if limit <= 0 else min(limit, bank.n_anchors)
    eps_grid = bank.eps_grid
    n_eps = len(eps_grid)
    d_a = bank.action_dim
    d_emb = bank.embed_dim
    per_eps_imgs = 2 * d_a
    total_pert_imgs = n_eps * per_eps_imgs

    adapter = LeWMAdapter.from_checkpoint(args.ckpt_dir, device=device, freeze=True, trust_config=args.trust_config)
    img_tf = build_img_transform(224)

    enc_hooks = adapter.encoder_hook_names
    cls_stages = [h for h in enc_hooks if h != "enc.patch_embed"]
    patch_stages = [h for h in enc_hooks if h != "enc.proj"]
    blur_sigmas = [0.5, 1.0] if args.smoke else [0.5, 1.0, 2.0]

    print(
        f"[Cube Ext1:{mode_name}] device={device} | N={n_anchors} | d_a={d_a} | "
        f"cls_stages={len(cls_stages)} | patch_stages={len(patch_stages)} | blurs={blur_sigmas}"
    )

    world = swm.World(
        env_name="swm/OGBCube-v0",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=300,
        env_type="single",
    )
    env = world.envs.envs[0]
    env_unwrapped = env.unwrapped
    env.reset(seed=0)

    J_cls = np.empty((len(cls_stages), n_eps, n_anchors, d_emb, d_a), dtype=np.float64)
    G_cls = np.empty((len(cls_stages), n_eps, n_anchors, d_a, d_a), dtype=np.float64)
    G_patch = np.empty((len(patch_stages), n_eps, n_anchors, d_a, d_a), dtype=np.float64)
    G_blur = np.empty((len(blur_sigmas), n_eps, n_anchors, d_a, d_a), dtype=np.float64)
    J_blur = np.empty((len(blur_sigmas), n_eps, n_anchors, d_emb, d_a), dtype=np.float64)

    max_ctx_pix_diff = 0
    max_proj_gram_diff = 0.0
    max_proj_gram_diff_1e3 = 0.0
    proj_dg_1e2_list: list[float] = []
    proj_dg_1e3_list: list[float] = []
    proj_outliers_5e2: list[dict[str, float | int]] = []
    log_every = 1 if n_anchors <= 30 else 25
    t0 = time.time()

    for idx in range(n_anchors):
        env.reset(seed=0)
        mj_model, mj_data = get_mujoco_handles(env_unwrapped)

        # Restore exact physical + visual mocap/actuator state at step 10
        mj_data.qpos[:] = bank.qpos10[idx]
        mj_data.qvel[:] = bank.qvel10[idx]
        if mocap_pos10.shape[1] > 0:
            mj_data.mocap_pos[:] = mocap_pos10[idx]
            mj_data.mocap_quat[:] = mocap_quat10[idx]
        if ctrl10.shape[1] > 0:
            mj_data.ctrl[:] = ctrl10[idx]
        mujoco.mj_forward(mj_model, mj_data)

        im10 = render_cube_rgb(env_unwrapped, 224)
        diff = np.abs(im10.astype(np.int16) - bank.context_imgs[idx, 2].astype(np.int16))
        ctx_diff = int(diff.max())
        max_ctx_pix_diff = max(max_ctx_pix_diff, ctx_diff)
        assert ctx_diff <= 1, (
            f"Anchor {idx}: step-10 pixel replay mismatch max={ctx_diff} "
            f"(px>1={(diff.max(-1) > 1).sum()}, px>10={(diff.max(-1) > 10).sum()})"
        )

        snap10 = snapshot_cube_state(env, env_unwrapped, mj_model, mj_data)
        a_base = bank.base_actions[idx]

        pert_imgs = []
        h_vecs = []
        for eps in eps_grid:
            h_v = bank.h_vec(float(eps), A_MIN, A_MAX)
            h_vecs.append(h_v)
            for dim_i in range(d_a):
                delta = bank.D_std[dim_i] * h_v[dim_i]
                for sign in (+1.0, -1.0):
                    restore_cube_state(mj_model, mj_data, snap10)
                    a_pert = a_base.copy()
                    a_pert[:, dim_i] += sign * delta
                    for k in range(BLOCK_LEN):
                        env_unwrapped.step(a_pert[k])
                    pert_imgs.append(render_cube_rgb(env_unwrapped, 224))

        imgs_t = preprocess_hwc_batch(np.stack(pert_imgs, axis=0), img_tf).to(device)
        _, cache_full = adapter.encode_with_cache(imgs_t, hook_names=enc_hooks, cls_only=False)

        for s_idx, hname in enumerate(cls_stages):
            t_act = cache_full[hname]
            arr = (t_act if hname == "enc.proj" else t_act[:, 0, :]).double().cpu().numpy()
            for e_idx in range(n_eps):
                sub = arr[per_eps_imgs * e_idx : per_eps_imgs * (e_idx + 1)]
                J, G = gram_from_endpoints(sub[0::2], sub[1::2], h_vecs[e_idx])
                J_cls[s_idx, e_idx, idx] = J
                G_cls[s_idx, e_idx, idx] = G

        # Parity audit: track outliers from 1-level EGL rounding instead of aborting mid-run
        proj_idx = cls_stages.index("enc.proj")
        dg_chk_1e3 = compute_gram_metrics(bank.J_env_emb[0, idx], J_cls[proj_idx, 0, idx], top_k=2)["D_G"]
        dg_chk = compute_gram_metrics(bank.J_env_emb[2, idx], J_cls[proj_idx, 2, idx], top_k=2)["D_G"]
        max_proj_gram_diff_1e3 = max(max_proj_gram_diff_1e3, dg_chk_1e3)
        max_proj_gram_diff = max(max_proj_gram_diff, dg_chk)
        proj_dg_1e2_list.append(float(dg_chk))
        proj_dg_1e3_list.append(float(dg_chk_1e3))
        if dg_chk >= 5e-2:
            proj_outliers_5e2.append(
                {"anchor_idx": int(idx), "dg_1e2": float(dg_chk), "dg_1e3": float(dg_chk_1e3)}
            )
            print(
                f"  [WARN] Anchor {idx}: enc.proj EGL rounding outlier "
                f"@1e-2 DG_diff={dg_chk:.2e} (@1e-3={dg_chk_1e3:.2e})"
            )

        for p_idx, hname in enumerate(patch_stages):
            p_flat = cache_full[hname][:, 1:, :].reshape(total_pert_imgs, -1).double()
            for e_idx in range(n_eps):
                hv = torch.from_numpy(h_vecs[e_idx]).to(device=device, dtype=torch.float64)
                sub = p_flat[per_eps_imgs * e_idx : per_eps_imgs * (e_idx + 1)]
                J_t = torch.stack(
                    [(sub[2 * d] - sub[2 * d + 1]) / (2.0 * hv[d]) for d in range(d_a)], dim=1
                )
                G_patch[p_idx, e_idx, idx] = (J_t.T @ J_t).cpu().numpy()

        with torch.inference_mode():
            for b_idx, sigma in enumerate(blur_sigmas):
                blurred = gaussian_blur_batch(imgs_t, sigma=sigma)
                emb_b, _ = adapter.encode(blurred)
                arr_b = emb_b.double().cpu().numpy()
                for e_idx in range(n_eps):
                    sub = arr_b[per_eps_imgs * e_idx : per_eps_imgs * (e_idx + 1)]
                    J_b, G_b = gram_from_endpoints(sub[0::2], sub[1::2], h_vecs[e_idx])
                    J_blur[b_idx, e_idx, idx] = J_b
                    G_blur[b_idx, e_idx, idx] = G_b

        if (idx + 1) % log_every == 0 or (idx + 1) == n_anchors:
            el = time.time() - t0
            rate = (idx + 1) / max(el, 1e-6)
            eta = (n_anchors - idx - 1) / max(rate, 1e-6)
            print(
                f"  [{idx + 1:3d}/{n_anchors}] {el:5.1f}s ({rate:.2f} anc/s, ETA {eta:.0f}s) | "
                f"max_pix_diff={max_ctx_pix_diff} | proj_DG@1e-2={max_proj_gram_diff:.2e} "
                f"(@1e-3={max_proj_gram_diff_1e3:.2e}, outliers={len(proj_outliers_5e2)})"
            )

    world.close()

    # Global parity audit gate (tolerates rare 1-level EGL rounding outliers, catches real drift)
    med_proj_dg_1e2 = float(np.median(proj_dg_1e2_list))
    p95_proj_dg_1e2 = float(np.percentile(proj_dg_1e2_list, 95))
    med_proj_dg_1e3 = float(np.median(proj_dg_1e3_list))
    n_outliers_5e2 = len(proj_outliers_5e2)
    max_allowed_outliers = max(5, int(0.02 * n_anchors))
    print(
        f"[Parity Audit] enc.proj DG@1e-2: median={med_proj_dg_1e2:.2e}, "
        f"p95={p95_proj_dg_1e2:.2e}, max={max_proj_gram_diff:.2e}, "
        f"n>=5e-2: {n_outliers_5e2}/{n_anchors} (limit {max_allowed_outliers}) | "
        f"DG@1e-3: median={med_proj_dg_1e3:.2e}"
    )
    assert med_proj_dg_1e2 < 1e-2 and n_outliers_5e2 <= max_allowed_outliers, (
        f"Systematic enc.proj parity failure: median={med_proj_dg_1e2:.2e}, "
        f"outliers={n_outliers_5e2}/{n_anchors}"
    )

    ep_ids = bank.episode_ids[:n_anchors]
    G_mod = bank.G_mod_emb[:, :n_anchors]
    G_fin = bank.G_env_emb[:, :n_anchors]

    pre_stages = [
        ("phys.pose", bank.G_env_pose[:, :n_anchors]),
        ("phys.posevel", bank.G_env_posevel[:, :n_anchors]),
        ("rgb.pixels", bank.G_env_pix[:, :n_anchors]),
    ]
    summary_pre = [
        summarize_cube_stage(nm, G, G_mod, G_fin, ep_ids, eps_grid, top_k=2, n_boot=n_boot)
        for nm, G in pre_stages
    ]
    summary_patch = [
        summarize_cube_stage(
            f"{hname} [patches]", G_patch[i], G_mod, G_fin, ep_ids, eps_grid, top_k=2, n_boot=n_boot
        )
        for i, hname in enumerate(patch_stages)
    ]
    summary_cls = [
        summarize_cube_stage(
            hname if hname == "enc.proj" else f"{hname} [CLS]",
            G_cls[i],
            G_mod,
            G_fin,
            ep_ids,
            eps_grid,
            top_k=2,
            n_boot=n_boot,
        )
        for i, hname in enumerate(cls_stages)
    ]
    summary_blur = [
        summarize_cube_stage(
            f"blur(sigma={sig:g})->enc.proj",
            G_blur[i],
            G_mod,
            G_fin,
            ep_ids,
            eps_grid,
            top_k=2,
            n_boot=n_boot,
        )
        for i, sig in enumerate(blur_sigmas)
    ]

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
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
            "mode": mode_name,
            "script": "scripts/stage2_localize_encoder_cube.py",
            "worldmodellens_git_sha": worldmodellens_git_sha(),
            "ckpt_dir": str(args.ckpt_dir),
            "ckpt_weights_sha256": file_sha256(args.ckpt_dir / "weights.pt"),
            "bank_path": str(bank_path),
            "mujoco_version": mujoco.__version__,
            "torch_version": torch.__version__,
            "n_anchors": n_anchors,
            "action_dim": d_a,
            "max_ctx_pix_diff": max_ctx_pix_diff,
            "max_proj_gram_diff_1e2": max_proj_gram_diff,
            "max_proj_gram_diff_1e3": max_proj_gram_diff_1e3,
            "median_proj_gram_diff_1e2": med_proj_dg_1e2,
            "p95_proj_gram_diff_1e2": p95_proj_dg_1e2,
            "median_proj_gram_diff_1e3": med_proj_dg_1e3,
            "n_proj_outliers_5e2": n_outliers_5e2,
            "proj_outliers_5e2": proj_outliers_5e2,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "pre_encoder": summary_pre,
        "patch_tokens": summary_patch,
        "cls_tokens": summary_cls,
        "blur_diagnostic": summary_blur,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Pretty console table (mirrors stage1_localize_encoder.py + top-2 angle)
    print("\n" + "=" * 124)
    print(f"STAGE 2 / EXTENSION 1 — ENCODER-DEPTH SCALE-CURVATURE LOCALIZATION (Cube, N={n_anchors}, mode={mode_name})")
    print("=" * 124)
    hdr = (
        f"{'Stage':<28} | {'dG(1e-3->1e-2)':>14} | {'Rot(deg)':>8} | {'k(1e-3)':>8} | "
        f"{'k(1e-2)':>8} | {'DG_Mod(1e-3)':>12} | {'DG_Mod(1e-2)':>12} | {'Top2(1e-2)':>10}"
    )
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
            tk2_str = (
                f"{p12['topk_angle_vs_model_median_deg']:10.2f}"
                if "topk_angle_vs_model_median_deg" in p12
                else f"{'n/a':>10}"
            )
            print(
                f"{row['stage']:<28} | {cs['gram_change_median']:14.4f} | "
                f"{cs['top1_rot_median_deg']:8.2f} | {p13['kappa_median']:8.1f} | {p12['kappa_median']:8.1f} | "
                f"{p13['D_G_vs_model_median']:12.4f} | {p12['D_G_vs_model_median']:12.4f} | {tk2_str}"
            )
    print(f"\nSaved cache -> {out_npz}")
    print(f"Saved report -> {out_json}")


if __name__ == "__main__":
    main()