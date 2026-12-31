"""Stage 2 / Extension 1: Encoder-Depth Scale-Curvature Localization on Push-T.

Traces cross-scale Gram fragility (1e-3 -> 1e-2) through every stage of the frozen
LeWM ViT-tiny encoder across Push-T anchors (d_a = 2), stratified into Free-Space
and Contact regimes:
  physical pose -> pose+vel -> RGB pixels -> enc.patch_embed (patches)
  -> enc.blocks.{0..11} (CLS & patches) -> enc.norm (CLS & patches) -> enc.proj (SIGReg)
  + sub-pixel Gaussian blur diagnostic (sigma in {0.5, 1.0, 2.0} px).

Uses fresh-space `pymunk` replay from `init_state` saved by `reproduce_pusht.py`
for bit-exact `0.0` drift and `0` pixel diff even mid-contact.

Outputs:
  - artifacts/caches/[smoke_|quick_]pusht_enc_layers.npz
  - artifacts/[smoke_|quick_]pusht_stage2_encoder.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pymunk
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from torchvision import tv_tensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_reacher_cem import build_img_transform
from reproduce_pusht import get_git_sha, replay_pusht_branch, sha256_file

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

A_MIN, A_MAX = -1.0, 1.0


def preprocess_hwc_batch(imgs_hwc: np.ndarray, img_tf) -> torch.Tensor:
    return torch.stack(
        [img_tf(tv_tensors.Image(im.copy().transpose(2, 0, 1))) for im in imgs_hwc],
        dim=0,
    )


def gaussian_blur_batch(x: torch.Tensor, sigma: float) -> torch.Tensor:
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


def gram_from_endpoints(
    y_plus: np.ndarray, y_minus: np.ndarray, h_v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    J = ((y_plus - y_minus) / (2.0 * h_v[:, None])).T
    return J, J.T @ J


def summarize_pusht_stage(
    name: str,
    G_stage: np.ndarray,
    G_model: np.ndarray,
    G_env_final: np.ndarray,
    episode_ids: np.ndarray,
    eps_grid: np.ndarray,
    mask: np.ndarray | None = None,
    n_boot: int = 2000,
) -> dict:
    if mask is None:
        mask = np.ones(G_stage.shape[1], dtype=bool)
    idxs = np.where(mask)[0]
    if len(idxs) < 3:
        return {"stage": name, "n_anchors": int(len(idxs)), "skipped": True}

    ep_sub = episode_ids[idxs]
    Gs = G_stage[:, idxs]
    Gm_all = G_model[:, idxs]
    Gf_all = G_env_final[:, idxs]

    tr0 = np.trace(Gs[0], axis1=1, axis2=2)
    tr2 = np.trace(Gs[2], axis1=1, axis2=2)
    ok_cs = (tr0 > 1e-18) & (tr2 > 1e-18)
    if int(ok_cs.sum()) < 2:
        cs_block = {
            "gram_change_median": float("nan"),
            "gram_change_ci95": [float("nan"), float("nan")],
            "gram_change_iqr": [float("nan"), float("nan")],
            "top1_rot_median_deg": float("nan"),
            "top1_rot_ci95_deg": [float("nan"), float("nan")],
            "top1_rot_iqr_deg": [float("nan"), float("nan")],
        }
        cs_13_33_med = float("nan")
        cs_33_12_med = float("nan")
    else:
        cs_13_12 = cross_scale_gram_change(Gs[0, ok_cs], Gs[2, ok_cs])
        dg_m, dg_lo, dg_hi = episode_cluster_bootstrap_ci(
            cs_13_12["delta_g"], ep_sub[ok_cs], n_boot=n_boot, seed=42
        )
        rt_m, rt_lo, rt_hi = episode_cluster_bootstrap_ci(
            cs_13_12["rot_deg"], ep_sub[ok_cs], n_boot=n_boot, seed=42
        )
        cs_block = {
            "gram_change_median": dg_m,
            "gram_change_ci95": [dg_lo, dg_hi],
            "gram_change_iqr": cs_13_12["gram_change_iqr"],
            "top1_rot_median_deg": rt_m,
            "top1_rot_ci95_deg": [rt_lo, rt_hi],
            "top1_rot_iqr_deg": cs_13_12["top1_rot_iqr_deg"],
        }
        tr1 = np.trace(Gs[1], axis1=1, axis2=2)
        ok_13_33 = (tr0 > 1e-18) & (tr1 > 1e-18)
        ok_33_12 = (tr1 > 1e-18) & (tr2 > 1e-18)
        cs_13_33_med = (
            cross_scale_gram_change(Gs[0, ok_13_33], Gs[1, ok_13_33])["gram_change_median"]
            if int(ok_13_33.sum()) >= 2
            else float("nan")
        )
        cs_33_12_med = (
            cross_scale_gram_change(Gs[1, ok_33_12], Gs[2, ok_33_12])["gram_change_median"]
            if int(ok_33_12.sum()) >= 2
            else float("nan")
        )

    per_eps = {}
    for e_idx, eps in enumerate(eps_grid):
        Ge = Gs[e_idx]
        Gm = Gm_all[e_idx]
        Gf = Gf_all[e_idx]
        n = Ge.shape[0]
        traces = np.trace(Ge, axis1=1, axis2=2)
        ok = traces > 1e-18
        if int(ok.sum()) < 2:
            per_eps[f"{eps:g}"] = {
                "kappa_median": float("nan"),
                "trace_median": float(np.median(traces)),
                "D_G_vs_model_median": float("nan"),
                "D_G_vs_model_ci95": [float("nan"), float("nan")],
                "theta1_vs_model_median_deg": float("nan"),
                "theta1_vs_model_ci95_deg": [float("nan"), float("nan")],
                "D_G_vs_enc_proj_median": float("nan"),
                "theta1_vs_enc_proj_median_deg": float("nan"),
            }
            continue
        kappas = []
        dg_vs_mod, th_vs_mod = [], []
        dg_vs_fin, th_vs_fin = [], []
        ep_ok = ep_sub[ok]
        for i in np.where(ok)[0]:
            ev, vec = np.linalg.eigh(Ge[i])
            kappas.append(float(ev[-1]) / max(float(ev[0]), 1e-6 * float(ev[-1]), 1e-12))
            gn = Ge[i] / traces[i]

            gmn = Gm[i] / float(np.trace(Gm[i]))
            dg_vs_mod.append(float(np.linalg.norm(gmn - gn, ord="fro")))
            _, vm = np.linalg.eigh(Gm[i])
            th_vs_mod.append(
                float(np.degrees(np.arccos(np.clip(abs(np.dot(vec[:, -1], vm[:, -1])), 0.0, 1.0))))
            )

            gfn = Gf[i] / float(np.trace(Gf[i]))
            dg_vs_fin.append(float(np.linalg.norm(gfn - gn, ord="fro")))
            _, vf = np.linalg.eigh(Gf[i])
            th_vs_fin.append(
                float(np.degrees(np.arccos(np.clip(abs(np.dot(vec[:, -1], vf[:, -1])), 0.0, 1.0))))
            )

        dgm_m, dgm_lo, dgm_hi = episode_cluster_bootstrap_ci(np.array(dg_vs_mod), ep_ok, n_boot, 42)
        thm_m, thm_lo, thm_hi = episode_cluster_bootstrap_ci(np.array(th_vs_mod), ep_ok, n_boot, 42)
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
        "n_anchors": int(len(idxs)),
        "skipped": False,
        "cross_scale_1e3_to_1e2": cs_block,
        "cross_scale_1e3_to_3e3_median": cs_13_33_med,
        "cross_scale_3e3_to_1e2_median": cs_33_12_med,
        "per_eps": per_eps,
    }


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 / Extension 1: Push-T encoder-depth localization")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-pusht")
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
        bank_path = args.bank or (REPO_ROOT / "artifacts" / "banks" / "smoke_pusht_anchors_v1.npz")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "smoke_pusht_enc_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "smoke_pusht_stage2_encoder.json")
        limit = args.limit or 6
        n_boot = args.n_boot or 50
    elif args.quick:
        q_bank = REPO_ROOT / "artifacts" / "banks" / "quick_pusht_anchors_v1.npz"
        f_bank = REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz"
        bank_path = args.bank or (q_bank if q_bank.exists() else f_bank)
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "quick_pusht_enc_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "quick_pusht_stage2_encoder.json")
        limit = args.limit or 30
        n_boot = args.n_boot or 200
    else:
        bank_path = args.bank or (REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "pusht_enc_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "pusht_stage2_encoder.json")
        limit = args.limit
        n_boot = args.n_boot or 2000

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    bank = load_counterfactual_bank(bank_path)
    with np.load(bank_path) as raw_bank:
        init_states = raw_bank["init_state"]
        is_contact_base = raw_bank["is_contact_base"].astype(bool)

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
        f"[Push-T Ext1:{mode_name}] device={device} | N={n_anchors} | d_a={d_a} | "
        f"contact={int(is_contact_base[:n_anchors].sum())}/{n_anchors} | blurs={blur_sigmas}"
    )

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=300,
    )
    env = world.envs.envs[0]
    env_u = env.unwrapped
    env.reset(seed=0)
    env_u.with_target = True

    J_cls = np.empty((len(cls_stages), n_eps, n_anchors, d_emb, d_a), dtype=np.float64)
    G_cls = np.empty((len(cls_stages), n_eps, n_anchors, d_a, d_a), dtype=np.float64)
    G_patch = np.empty((len(patch_stages), n_eps, n_anchors, d_a, d_a), dtype=np.float64)
    G_blur = np.empty((len(blur_sigmas), n_eps, n_anchors, d_a, d_a), dtype=np.float64)
    J_blur = np.empty((len(blur_sigmas), n_eps, n_anchors, d_emb, d_a), dtype=np.float64)

    max_ctx_pix_diff = 0
    max_proj_gram_diff_1e2 = 0.0
    max_proj_gram_diff_1e3 = 0.0
    proj_dg_1e2_list: list[float] = []
    proj_dg_1e3_list: list[float] = []
    proj_outliers_5e2: list[dict[str, float | int]] = []
    log_every = 1 if n_anchors <= 30 else 25
    t0 = time.time()

    for idx in range(n_anchors):
        init_st = init_states[idx]
        ctx_a = bank.ctx_actions[idx]
        a_base = bank.base_actions[idx]

        r_ctx = replay_pusht_branch(env, env_u, init_st, ctx_a, None, render_ctx=True)
        im10 = r_ctx["ctx_imgs"][2]
        ctx_diff = int(np.abs(im10.astype(np.int16) - bank.context_imgs[idx, 2].astype(np.int16)).max())
        max_ctx_pix_diff = max(max_ctx_pix_diff, ctx_diff)
        assert ctx_diff == 0, f"Anchor {idx}: step-10 pixel replay mismatch {ctx_diff}"

        pert_imgs = []
        h_vecs = []
        for eps in eps_grid:
            h_v = bank.h_vec(float(eps), A_MIN, A_MAX)
            h_vecs.append(h_v)
            for dim_i in range(d_a):
                delta = bank.D_std[dim_i] * h_v[dim_i]
                for sign in (+1.0, -1.0):
                    a_pert = a_base.copy()
                    a_pert[:, dim_i] += sign * delta
                    br = replay_pusht_branch(env, env_u, init_st, ctx_a, a_pert, render_end=True)
                    pert_imgs.append(br["im_end"])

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

        proj_idx = cls_stages.index("enc.proj")
        dg_1e3 = compute_gram_metrics(bank.J_env_emb[0, idx], J_cls[proj_idx, 0, idx], top_k=2)["D_G"]
        dg_1e2 = compute_gram_metrics(bank.J_env_emb[2, idx], J_cls[proj_idx, 2, idx], top_k=2)["D_G"]
        max_proj_gram_diff_1e3 = max(max_proj_gram_diff_1e3, dg_1e3)
        max_proj_gram_diff_1e2 = max(max_proj_gram_diff_1e2, dg_1e2)
        proj_dg_1e3_list.append(float(dg_1e3))
        proj_dg_1e2_list.append(float(dg_1e2))
        if dg_1e2 >= 5e-2:
            proj_outliers_5e2.append(
                {"anchor_idx": int(idx), "dg_1e2": float(dg_1e2), "dg_1e3": float(dg_1e3)}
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
                f"max_pix_diff={max_ctx_pix_diff} | proj_DG@1e-2={max_proj_gram_diff_1e2:.2e} "
                f"(outliers={len(proj_outliers_5e2)})"
            )

    world.close()

    med_proj_dg_1e2 = float(np.median(proj_dg_1e2_list))
    max_allowed_outliers = max(5, int(0.02 * n_anchors))
    print(
        f"[Parity Audit] enc.proj DG@1e-2: median={med_proj_dg_1e2:.2e}, "
        f"max={max_proj_gram_diff_1e2:.2e}, outliers={len(proj_outliers_5e2)}/{n_anchors}"
    )
    assert med_proj_dg_1e2 < 1e-2 and len(proj_outliers_5e2) <= max_allowed_outliers, (
        f"Systematic enc.proj parity failure: median={med_proj_dg_1e2:.2e}, "
        f"outliers={len(proj_outliers_5e2)}/{n_anchors}"
    )

    ep_ids = bank.episode_ids[:n_anchors]
    G_mod = bank.G_mod_emb[:, :n_anchors]
    G_fin = bank.G_env_emb[:, :n_anchors]
    c_mask = is_contact_base[:n_anchors]
    f_mask = ~c_mask

    def _build_groups(mask: np.ndarray | None) -> dict:
        pre_stages = [
            ("phys.pose", bank.G_env_pose[:, :n_anchors]),
            ("phys.posevel", bank.G_env_posevel[:, :n_anchors]),
            ("rgb.pixels", bank.G_env_pix[:, :n_anchors]),
        ]
        return {
            "pre_encoder": [
                summarize_pusht_stage(nm, G, G_mod, G_fin, ep_ids, eps_grid, mask=mask, n_boot=n_boot)
                for nm, G in pre_stages
            ],
            "patch_tokens": [
                summarize_pusht_stage(
                    f"{hname} [patches]", G_patch[i], G_mod, G_fin, ep_ids, eps_grid, mask=mask, n_boot=n_boot
                )
                for i, hname in enumerate(patch_stages)
            ],
            "cls_tokens": [
                summarize_pusht_stage(
                    hname if hname == "enc.proj" else f"{hname} [CLS]",
                    G_cls[i], G_mod, G_fin, ep_ids, eps_grid, mask=mask, n_boot=n_boot,
                )
                for i, hname in enumerate(cls_stages)
            ],
            "blur_diagnostic": [
                summarize_pusht_stage(
                    f"blur(sigma={sig:g})->enc.proj",
                    G_blur[i], G_mod, G_fin, ep_ids, eps_grid, mask=mask, n_boot=n_boot,
                )
                for i, sig in enumerate(blur_sigmas)
            ],
        }

    overall_groups = _build_groups(None)
    free_groups = _build_groups(f_mask)
    cont_groups = _build_groups(c_mask)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        cls_stage_names=np.array(cls_stages),
        patch_stage_names=np.array(patch_stages),
        blur_sigmas=np.array(blur_sigmas, dtype=np.float64),
        eps_grid=eps_grid,
        episode_ids=ep_ids,
        is_contact_base=c_mask,
        J_cls=J_cls,
        G_cls=G_cls,
        G_patch=G_patch,
        J_blur=J_blur,
        G_blur=G_blur,
    )

    report = {
        "provenance": {
            "mode": mode_name,
            "script": "scripts/stage2_localize_encoder_pusht.py",
            "worldmodellens_git_sha": worldmodellens_git_sha(),
            "ckpt_dir": str(args.ckpt_dir),
            "ckpt_weights_sha256": sha256_file(args.ckpt_dir / "weights.pt"),
            "bank_path": str(bank_path),
            "pymunk_version": pymunk.version,
            "torch_version": torch.__version__,
            "n_anchors": n_anchors,
            "n_contact_base": int(c_mask.sum()),
            "n_free_space_base": int(f_mask.sum()),
            "action_dim": d_a,
            "max_ctx_pix_diff": max_ctx_pix_diff,
            "max_proj_gram_diff_1e2": max_proj_gram_diff_1e2,
            "max_proj_gram_diff_1e3": max_proj_gram_diff_1e3,
            "median_proj_gram_diff_1e2": med_proj_dg_1e2,
            "median_proj_gram_diff_1e3": float(np.median(proj_dg_1e3_list)),
            "n_proj_outliers_5e2": len(proj_outliers_5e2),
            "proj_outliers_5e2": proj_outliers_5e2,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        **overall_groups,
        "regimes": {
            "free_space": free_groups,
            "contact": cont_groups,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 112)
    print(f"STAGE 2 / EXT 1 — ENCODER-DEPTH LOCALIZATION (Push-T, N={n_anchors}, mode={mode_name})")
    print("=" * 112)
    hdr = f"{'Stage':<28} | {'dG(sm->lg)':>14} | {'Rot(deg)':>8} | {'k(sm)':>8} | {'k(lg)':>8} | {'DG_Mod(sm)':>12} | {'DG_Mod(lg)':>12}"
    print(hdr)
    print("-" * len(hdr))
    for grp_name, grp in [
        ("--- Physical / Pixel ---", overall_groups["pre_encoder"]),
        ("--- Patch Tokens (256x192) ---", overall_groups["patch_tokens"]),
        ("--- CLS -> SIGReg Proj (192-d) ---", overall_groups["cls_tokens"]),
        ("--- Sub-Pixel Blur Diagnostic ---", overall_groups["blur_diagnostic"]),
    ]:
        print(grp_name)
        for row in grp:
            cs = row["cross_scale_1e3_to_1e2"]
            p13 = row["per_eps"][f"{eps_grid[0]:g}"]
            p12 = row["per_eps"][f"{eps_grid[2]:g}"]
            print(
                f"{row['stage']:<28} | {cs['gram_change_median']:14.4f} | "
                f"{cs['top1_rot_median_deg']:8.2f} | {p13['kappa_median']:8.2f} | {p12['kappa_median']:8.2f} | "
                f"{p13['D_G_vs_model_median']:12.4f} | {p12['D_G_vs_model_median']:12.4f}"
            )
    print(f"\nSaved cache -> {out_npz}")
    print(f"Saved report -> {out_json}")


if __name__ == "__main__":
    main()
