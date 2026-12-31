"""Stage 2 / Extensions 2 & 3: Predictor-Depth Action Geometry & Signed Alignment on Push-T.

Hooks every residual-stream checkpoint of the frozen 6-layer AdaLN LeWM predictor
across Push-T anchors (d_a = 2) and eps in {1e-3, 3e-3, 1e-2}:
  act.embed -> pred.blocks.{0..5}.resid_post -> pred.norm -> pred.out_proj

Computes four complementary layer-wise geometries (zero retraining of LeWM):
  1. Raw Hidden-State Gram (intrinsic geometry)
  2. Logit-Lens (frozen pred.norm -> pred.out_proj into 192-d target space)
  3. Affine Tuned-Lens control (fit ONCE on shared 50% episode-disjoint train split)
  4. Residual Tuned-Lens control: ``pred_proj(norm(h + W_l h + b_l))`` (fit ONCE on
     the same shared 50% episode-disjoint train split)

Reports metrics BOTH overall (top-level keys match `icwm.plots`) AND stratified into
Free-Space vs. Contact regimes under ``report["regimes"]``.

Outputs:
  - artifacts/caches/[smoke_|quick_]pusht_pred_layers.npz
  - artifacts/[smoke_|quick_]pusht_stage2_predictor.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reproduce_pusht import get_git_sha, sha256_file
from stage2_localize_predictor_cube import fit_residual_tuned_lens

from icwm.action_geometry import (
    AffineTunedLens,
    compute_gram_metrics,
    compute_one_sided_wape,
    compute_wape,
    cross_scale_gram_change,
    episode_cluster_bootstrap_ci,
    load_counterfactual_bank,
    split_episodes_train_test,
)
from icwm.wml_support import (
    add_checkpoint_trust_argument,
    worldmodellens_git_sha,
)
from world_model_lens.backends import LeWMAdapter

A_MIN, A_MAX = -1.0, 1.0


def evaluate_pusht_jacobians_against_env(
    J_layer: np.ndarray,
    J_env: np.ndarray,
    J_final_model: np.ndarray,
    G_env_1e2: np.ndarray,
    G_pose: np.ndarray,
    U_heldout: np.ndarray,
    r_centered: np.ndarray,
    r_plus: np.ndarray,
    r_minus: np.ndarray,
    episode_ids: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    compute_signed: bool = True,
    n_boot: int = 2000,
) -> dict:
    n = J_layer.shape[0]
    if n < 2:
        return {"n_anchors": int(n), "skipped": True}
    d_a = J_layer.shape[2]
    dgs = np.empty(n)
    ths = np.empty(n)
    kappas = np.empty(n)
    gains = np.empty(n)
    dgs_vs_1e2 = np.empty(n)
    ths_vs_1e2 = np.empty(n)
    dgs_vs_pose = np.full(n, np.nan)
    dgs_vs_final = np.empty(n)
    cos_signed = np.full(n, np.nan)
    c_k_signed = np.full((n, d_a), np.nan)
    cos_vs_final = np.full(n, np.nan)
    wape_raw = np.full(n, np.nan)
    wape_ora = np.full(n, np.nan)
    wape_1s = np.full(n, np.nan)

    G_layer = np.einsum("nia,nib->nab", J_layer, J_layer)
    G_env = np.einsum("nia,nib->nab", J_env, J_env)
    G_fin = np.einsum("nia,nib->nab", J_final_model, J_final_model)

    for i in range(n):
        m = compute_gram_metrics(J_env[i], J_layer[i], top_k=2)
        dgs[i] = m["D_G"]
        ths[i] = m["theta1_deg"]
        kappas[i] = m["kappa_model"]
        gains[i] = m["gain_ratio"]
        if compute_signed and m["cos_signed"] is not None:
            cos_signed[i] = m["cos_signed"]
            c_k_signed[i, :] = m["c_k_signed"]
            mf = compute_gram_metrics(J_final_model[i], J_layer[i], top_k=2)
            cos_vs_final[i] = mf["cos_signed"]
            dgs_vs_final[i] = mf["D_G"]
            wape_raw[i] = compute_wape(G_layer[i], U_heldout[i], r_centered[i])
            scale_ora = float(np.trace(G_env[i]) / np.trace(G_layer[i]))
            wape_ora[i] = compute_wape(G_layer[i] * scale_ora, U_heldout[i], r_centered[i])
            wape_1s[i] = compute_one_sided_wape(G_layer[i], U_heldout[i], r_plus[i], r_minus[i])
        else:
            gn = G_layer[i] / np.trace(G_layer[i])
            gfn = G_fin[i] / np.trace(G_fin[i])
            dgs_vs_final[i] = float(np.linalg.norm(gn - gfn, ord="fro"))

        gn = G_layer[i] / np.trace(G_layer[i])
        g12 = G_env_1e2[i] / np.trace(G_env_1e2[i])
        dgs_vs_1e2[i] = float(np.linalg.norm(gn - g12, ord="fro"))
        tr_gp = float(np.trace(G_pose[i]))
        if tr_gp > 1e-18:
            dgs_vs_pose[i] = float(np.linalg.norm(gn - G_pose[i] / tr_gp, ord="fro"))
        _, vl = np.linalg.eigh(G_layer[i])
        _, v12 = np.linalg.eigh(G_env_1e2[i])
        ths_vs_1e2[i] = float(
            np.degrees(np.arccos(np.clip(abs(np.dot(vl[:, -1], v12[:, -1])), 0.0, 1.0)))
        )

    dg_m, dg_lo, dg_hi = episode_cluster_bootstrap_ci(dgs, episode_ids, n_boot, 42)
    th_m, th_lo, th_hi = episode_cluster_bootstrap_ci(ths, episode_ids, n_boot, 42)
    g_m, g_lo, g_hi = episode_cluster_bootstrap_ci(gains, episode_ids, n_boot, 42)

    out = {
        "n_anchors": int(n),
        "skipped": False,
        "D_G_median": dg_m,
        "D_G_ci95": [dg_lo, dg_hi],
        "theta1_median_deg": th_m,
        "theta1_ci95_deg": [th_lo, th_hi],
        "kappa_median": float(np.median(kappas)),
        "gain_ratio_median": g_m,
        "gain_ratio_ci95": [g_lo, g_hi],
        "D_G_vs_env1e2_median": float(np.median(dgs_vs_1e2)),
        "theta1_vs_env1e2_median_deg": float(np.median(ths_vs_1e2)),
        "D_G_vs_pose_median": float(np.nanmedian(dgs_vs_pose)),
        "D_G_vs_final_model_median": float(np.median(dgs_vs_final)),
    }

    if compute_signed:
        cs_m, cs_lo, cs_hi = episode_cluster_bootstrap_ci(cos_signed, episode_ids, n_boot, 42)
        c1_m, c1_lo, c1_hi = episode_cluster_bootstrap_ci(c_k_signed[:, 0], episode_ids, n_boot, 42)
        wr_m, wr_lo, wr_hi = episode_cluster_bootstrap_ci(wape_raw * 100.0, episode_ids, n_boot, 42)
        wo_m, wo_lo, wo_hi = episode_cluster_bootstrap_ci(wape_ora * 100.0, episode_ids, n_boot, 42)
        w1_m, w1_lo, w1_hi = episode_cluster_bootstrap_ci(wape_1s * 100.0, episode_ids, n_boot, 42)

        out.update(
            {
                "cos_signed_median": cs_m,
                "cos_signed_ci95": [cs_lo, cs_hi],
                "c1_signed_median": c1_m,
                "c1_signed_ci95": [c1_lo, c1_hi],
                "c2_signed_median": float(np.nanmedian(c_k_signed[:, 1])),
                "c_k_signed_medians": [float(np.nanmedian(c_k_signed[:, k])) for k in range(d_a)],
                "cos_signed_vs_final_median": float(np.median(cos_vs_final)),
                "wape_raw_pct": wr_m,
                "wape_raw_ci95_pct": [wr_lo, wr_hi],
                "wape_oracle_pct": wo_m,
                "wape_oracle_ci95_pct": [wo_lo, wo_hi],
                "wape_1sided_pct": w1_m,
                "wape_1sided_ci95_pct": [w1_lo, w1_hi],
            }
        )
        if int(train_mask.sum()) >= 1 and int(test_mask.sum()) >= 1:
            gamma_cal = float(np.median(1.0 / np.maximum(gains[train_mask], 1e-12)))
            wape_cal_test = np.array(
                [
                    compute_wape(G_layer[i] * (gamma_cal**2), U_heldout[i], r_centered[i])
                    for i in np.where(test_mask)[0]
                ]
            )
            wc_m, wc_lo, wc_hi = episode_cluster_bootstrap_ci(
                wape_cal_test * 100.0, episode_ids[test_mask], n_boot, 42
            )
            wrt_m, _, _ = episode_cluster_bootstrap_ci(
                wape_raw[test_mask] * 100.0, episode_ids[test_mask], n_boot, 42
            )
            out.update(
                {
                    "non_oracle_cal_gamma": gamma_cal,
                    "test_split_wape_raw_pct": wrt_m,
                    "test_split_wape_cal_pct": wc_m,
                    "test_split_wape_cal_ci95_pct": [wc_lo, wc_hi],
                }
            )
    return out


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2 / Extensions 2 & 3: Push-T predictor-depth localization & Signed Alignment"
    )
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-pusht")
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--out-npz", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="0 = all anchors")
    parser.add_argument("--batch-anchors", type=int, default=32)
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--residual-lens-steps", type=int, default=None)
    parser.add_argument("--skip-residual-lens", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    add_checkpoint_trust_argument(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    mode_name = "smoke" if args.smoke else ("quick" if args.quick else "full")
    if args.smoke:
        bank_path = args.bank or (REPO_ROOT / "artifacts" / "banks" / "smoke_pusht_anchors_v1.npz")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "smoke_pusht_pred_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "smoke_pusht_stage2_predictor.json")
        limit = args.limit or 6
        n_boot = args.n_boot or 50
        res_steps = args.residual_lens_steps or 50
    elif args.quick:
        q_bank = REPO_ROOT / "artifacts" / "banks" / "quick_pusht_anchors_v1.npz"
        f_bank = REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz"
        bank_path = args.bank or (q_bank if q_bank.exists() else f_bank)
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "quick_pusht_pred_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "quick_pusht_stage2_predictor.json")
        limit = args.limit or 30
        n_boot = args.n_boot or 200
        res_steps = args.residual_lens_steps or 150
    else:
        bank_path = args.bank or (REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz")
        out_npz = args.out_npz or (REPO_ROOT / "artifacts" / "caches" / "pusht_pred_layers.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "pusht_stage2_predictor.json")
        limit = args.limit
        n_boot = args.n_boot or 2000
        res_steps = args.residual_lens_steps or 200

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    bank = load_counterfactual_bank(bank_path)
    with np.load(bank_path) as raw_bank:
        is_contact_base = raw_bank["is_contact_base"].astype(bool)

    n_anchors = bank.n_anchors if limit <= 0 else min(limit, bank.n_anchors)
    eps_grid = bank.eps_grid
    n_eps = len(eps_grid)
    d_a = bank.action_dim
    d_emb = bank.embed_dim
    per_eps_seq = 2 * d_a
    n_seq = 1 + n_eps * per_eps_seq

    ep_ids = bank.episode_ids[:n_anchors]
    c_mask = is_contact_base[:n_anchors]
    f_mask = ~c_mask
    ctx_embs = bank.context_embs[:n_anchors]
    J_env_emb = bank.J_env_emb[:, :n_anchors]
    J_mod_emb = bank.J_mod_emb[:, :n_anchors]
    G_env_emb = bank.G_env_emb[:, :n_anchors]
    G_env_pose = bank.G_env_pose[:, :n_anchors]
    r_cent = bank.r_emb_centered[:, :n_anchors]
    r_plus = bank.r_emb_plus[:, :n_anchors]
    r_minus = bank.r_emb_minus[:, :n_anchors]

    adapter = LeWMAdapter.from_checkpoint(args.ckpt_dir, device=device, freeze=True, trust_config=args.trust_config)
    raw_stages = (
        ["act.embed"]
        + [f"pred.blocks.{i}.resid_post" for i in range(adapter.num_predictor_layers)]
        + ["pred.norm", "pred.out_proj"]
    )
    logit_stages = [f"pred.blocks.{i}.resid_post" for i in range(adapter.num_predictor_layers)] + [
        "pred.out_proj"
    ]
    tuned_stages = [f"pred.blocks.{i}.resid_post" for i in range(adapter.num_predictor_layers)]

    print(
        f"[Push-T Ext2+3:{mode_name}] device={device} | N={n_anchors} | "
        f"contact={int(c_mask.sum())}/{n_anchors} | n_seq={n_seq}"
    )

    t0 = time.time()
    all_a_seqs = np.empty((n_anchors, n_seq, 3, 5 * d_a), dtype=np.float32)
    h_vecs = np.stack([bank.h_vec(float(e), A_MIN, A_MAX) for e in eps_grid], axis=0)
    for idx in range(n_anchors):
        all_a_seqs[idx, 0] = bank.normalized_base_sequence(idx)
        for e_idx, eps in enumerate(eps_grid):
            p_seqs, _ = bank.perturbed_sequences_for_scale(idx, float(eps), A_MIN, A_MAX)
            all_a_seqs[idx, 1 + per_eps_seq * e_idx : 1 + per_eps_seq * (e_idx + 1)] = p_seqs

    H_base = np.empty((len(raw_stages), n_anchors, d_emb), dtype=np.float64)
    J_raw = np.empty((len(raw_stages), n_eps, n_anchors, d_emb, d_a), dtype=np.float64)
    J_logit = np.empty((len(logit_stages), n_eps, n_anchors, d_emb, d_a), dtype=np.float64)
    H_tuned_all_seq = (
        None
        if args.skip_residual_lens
        else np.empty((len(tuned_stages), n_anchors, n_seq, d_emb), dtype=np.float32)
    )

    for start in range(0, n_anchors, args.batch_anchors):
        end = min(start + args.batch_anchors, n_anchors)
        bsz = end - start
        z_ctx = torch.from_numpy(ctx_embs[start:end]).to(device=device, dtype=torch.float32)
        z_flat = z_ctx.unsqueeze(1).expand(bsz, n_seq, 3, d_emb).reshape(bsz * n_seq, 3, d_emb)
        a_flat = torch.from_numpy(all_a_seqs[start:end]).to(device=device).reshape(bsz * n_seq, 3, 5 * d_a)
        pred_emb, cache = adapter.run_with_cache(z_flat, a_flat, hook_names=raw_stages)

        for s_idx, hname in enumerate(raw_stages):
            t_last_f32 = cache[hname][:, -1, :].reshape(bsz, n_seq, d_emb)
            t_last = t_last_f32.double().cpu().numpy()
            H_base[s_idx, start:end] = t_last[:, 0, :]
            if H_tuned_all_seq is not None and hname in tuned_stages:
                H_tuned_all_seq[tuned_stages.index(hname), start:end] = t_last_f32.cpu().numpy()
            for e_idx in range(n_eps):
                sub = t_last[:, 1 + per_eps_seq * e_idx : 1 + per_eps_seq * (e_idx + 1), :]
                for dim_i in range(d_a):
                    J_raw[s_idx, e_idx, start:end, :, dim_i] = (
                        sub[:, 2 * dim_i, :] - sub[:, 2 * dim_i + 1, :]
                    ) / (2.0 * h_vecs[e_idx, dim_i])

        with torch.inference_mode():
            for l_idx, hname in enumerate(logit_stages):
                proj_last = (
                    pred_emb[:, -1, :]
                    if hname == "pred.out_proj"
                    else adapter.logit_lens(cache[hname][:, -1, :])
                )
                arr = proj_last.reshape(bsz, n_seq, d_emb).double().cpu().numpy()
                for e_idx in range(n_eps):
                    sub = arr[:, 1 + per_eps_seq * e_idx : 1 + per_eps_seq * (e_idx + 1), :]
                    for dim_i in range(d_a):
                        J_logit[l_idx, e_idx, start:end, :, dim_i] = (
                            sub[:, 2 * dim_i, :] - sub[:, 2 * dim_i + 1, :]
                        ) / (2.0 * h_vecs[e_idx, dim_i])

    out_raw_idx = raw_stages.index("pred.out_proj")
    max_dg_parity = max(
        compute_gram_metrics(J_mod_emb[0, i], J_raw[out_raw_idx, 0, i], top_k=2)["D_G"]
        for i in range(n_anchors)
    )
    print(f"  Forward pass done in {time.time() - t0:.2f}s | max_out_proj_DG_diff={max_dg_parity:.2e}")
    assert max_dg_parity < 1e-3, f"pred.out_proj parity failed: {max_dg_parity}"

    # Single shared episode-disjoint 50/50 split for BOTH Tuned-Lens controls
    train_mask, test_mask = split_episodes_train_test(ep_ids, train_frac=0.5, seed=42)
    assert set(ep_ids[train_mask]).isdisjoint(set(ep_ids[test_mask]))
    n_test = int(test_mask.sum())
    Z_out_base_tr = H_base[out_raw_idx, train_mask]
    Z_out_base_te = H_base[out_raw_idx, test_mask]
    ss_tot = float(np.sum((Z_out_base_te - Z_out_base_te.mean(axis=0, keepdims=True)) ** 2)) + 1e-12

    J_tuned_test = np.empty((len(tuned_stages), n_eps, n_test, d_emb, d_a), dtype=np.float64)
    tuned_r2_test = {}
    for t_idx, hname in enumerate(tuned_stages):
        r_idx = raw_stages.index(hname)
        lens = AffineTunedLens(ridge_alpha=1e-2).fit(H_base[r_idx, train_mask], Z_out_base_tr)
        pred_te = lens.transform(H_base[r_idx, test_mask])
        tuned_r2_test[hname] = 1.0 - float(np.sum((Z_out_base_te - pred_te) ** 2)) / ss_tot
        for e_idx in range(n_eps):
            J_tuned_test[t_idx, e_idx] = lens.transform_jacobian(J_raw[r_idx, e_idx, test_mask])

    J_res_tuned_test = None
    res_tuned_r2_test = {}
    if H_tuned_all_seq is not None:
        J_res_tuned_test = np.empty((len(tuned_stages), n_eps, n_test, d_emb, d_a), dtype=np.float64)
        for t_idx, hname in enumerate(tuned_stages):
            r_idx = raw_stages.index(hname)
            delta = fit_residual_tuned_lens(
                adapter, H_base[r_idx, train_mask], Z_out_base_tr, device=device, steps=res_steps
            )
            with torch.inference_mode():
                h_te_seq = torch.from_numpy(H_tuned_all_seq[t_idx, test_mask]).to(
                    device=device, dtype=torch.float32
                )
                h_flat = h_te_seq.reshape(-1, d_emb)
                z_te = (
                    adapter.logit_lens(h_flat + delta(h_flat))
                    .reshape(n_test, n_seq, d_emb)
                    .double()
                    .cpu()
                    .numpy()
                )
            res_tuned_r2_test[hname] = (
                1.0 - float(np.sum((Z_out_base_te - z_te[:, 0, :]) ** 2)) / ss_tot
            )
            for e_idx in range(n_eps):
                sub = z_te[:, 1 + per_eps_seq * e_idx : 1 + per_eps_seq * (e_idx + 1), :]
                for dim_i in range(d_a):
                    J_res_tuned_test[t_idx, e_idx, :, :, dim_i] = (
                        sub[:, 2 * dim_i, :] - sub[:, 2 * dim_i + 1, :]
                    ) / (2.0 * h_vecs[e_idx, dim_i])

    U_all = np.empty((n_eps, n_anchors, bank.n_heldout, d_a), dtype=np.float64)
    for e_idx, eps in enumerate(eps_grid):
        for i in range(n_anchors):
            U_all[e_idx, i] = bank.heldout_u_matrix(i, float(eps), A_MIN, A_MAX)

    def _summarize_subset(sub_mask: np.ndarray, include_test_lenses: bool = False) -> dict:
        idxs = np.where(sub_mask)[0]
        if len(idxs) < 3:
            return {"n_anchors": int(len(idxs)), "skipped": True}
        tr_sub = train_mask[idxs]
        te_sub = test_mask[idxs]
        ep_sub = ep_ids[idxs]

        raw_sum = {}
        for s_idx, hname in enumerate(raw_stages):
            G_s = np.einsum("enia,enib->enab", J_raw[s_idx, :, idxs], J_raw[s_idx, :, idxs])
            cs = cross_scale_gram_change(G_s[0], G_s[2])
            per_eps = {
                f"{eps:g}": evaluate_pusht_jacobians_against_env(
                    J_raw[s_idx, e_idx, idxs], J_env_emb[e_idx, idxs], J_mod_emb[e_idx, idxs],
                    G_env_emb[2, idxs], G_env_pose[e_idx, idxs], U_all[e_idx, idxs],
                    r_cent[e_idx, idxs], r_plus[e_idx, idxs], r_minus[e_idx, idxs],
                    ep_sub, tr_sub, te_sub,
                    compute_signed=(hname == "pred.out_proj"), n_boot=n_boot,
                )
                for e_idx, eps in enumerate(eps_grid)
            }
            raw_sum[hname] = {
                "cross_scale_1e3_to_1e2_gram_median": cs["gram_change_median"],
                "cross_scale_1e3_to_1e2_rot_deg": cs["top1_rot_median_deg"],
                "per_eps": per_eps,
            }

        logit_sum = {}
        for l_idx, hname in enumerate(logit_stages):
            G_l = np.einsum("enia,enib->enab", J_logit[l_idx, :, idxs], J_logit[l_idx, :, idxs])
            cs = cross_scale_gram_change(G_l[0], G_l[2])
            per_eps = {
                f"{eps:g}": evaluate_pusht_jacobians_against_env(
                    J_logit[l_idx, e_idx, idxs], J_env_emb[e_idx, idxs], J_mod_emb[e_idx, idxs],
                    G_env_emb[2, idxs], G_env_pose[e_idx, idxs], U_all[e_idx, idxs],
                    r_cent[e_idx, idxs], r_plus[e_idx, idxs], r_minus[e_idx, idxs],
                    ep_sub, tr_sub, te_sub, compute_signed=True, n_boot=n_boot,
                )
                for e_idx, eps in enumerate(eps_grid)
            }
            logit_sum[hname] = {
                "cross_scale_1e3_to_1e2_gram_median": cs["gram_change_median"],
                "cross_scale_1e3_to_1e2_rot_deg": cs["top1_rot_median_deg"],
                "per_eps": per_eps,
            }

        out_blk: dict = {"n_anchors": int(len(idxs)), "skipped": False, "raw_hidden": raw_sum, "logit_lens_all": logit_sum}

        if include_test_lenses:
            te_sub_in_test = sub_mask[test_mask]
            te_global = test_mask & sub_mask
            n_te_sub = int(te_sub_in_test.sum())
            if n_te_sub >= 2:
                dummy_tr = np.ones(n_te_sub, dtype=bool)
                ll_te, af_te, rs_te = {}, {}, {}
                for l_idx, hname in enumerate(logit_stages):
                    ll_te[hname] = {
                        "per_eps": {
                            f"{eps:g}": evaluate_pusht_jacobians_against_env(
                                J_logit[l_idx, e_idx, te_global], J_env_emb[e_idx, te_global],
                                J_mod_emb[e_idx, te_global], G_env_emb[2, te_global],
                                G_env_pose[e_idx, te_global], U_all[e_idx, te_global],
                                r_cent[e_idx, te_global], r_plus[e_idx, te_global], r_minus[e_idx, te_global],
                                ep_ids[te_global], dummy_tr, dummy_tr, compute_signed=True, n_boot=n_boot,
                            )
                            for e_idx, eps in enumerate(eps_grid)
                        }
                    }
                for t_idx, hname in enumerate(tuned_stages):
                    af_te[hname] = {
                        "r2_to_pred_out_test": tuned_r2_test[hname],
                        "per_eps": {
                            f"{eps:g}": evaluate_pusht_jacobians_against_env(
                                J_tuned_test[t_idx, e_idx, te_sub_in_test], J_env_emb[e_idx, te_global],
                                J_mod_emb[e_idx, te_global], G_env_emb[2, te_global],
                                G_env_pose[e_idx, te_global], U_all[e_idx, te_global],
                                r_cent[e_idx, te_global], r_plus[e_idx, te_global], r_minus[e_idx, te_global],
                                ep_ids[te_global], dummy_tr, dummy_tr, compute_signed=True, n_boot=n_boot,
                            )
                            for e_idx, eps in enumerate(eps_grid)
                        },
                    }
                    if J_res_tuned_test is not None:
                        rs_te[hname] = {
                            "r2_to_pred_out_test": res_tuned_r2_test[hname],
                            "per_eps": {
                                f"{eps:g}": evaluate_pusht_jacobians_against_env(
                                    J_res_tuned_test[t_idx, e_idx, te_sub_in_test], J_env_emb[e_idx, te_global],
                                    J_mod_emb[e_idx, te_global], G_env_emb[2, te_global],
                                    G_env_pose[e_idx, te_global], U_all[e_idx, te_global],
                                    r_cent[e_idx, te_global], r_plus[e_idx, te_global], r_minus[e_idx, te_global],
                                    ep_ids[te_global], dummy_tr, dummy_tr, compute_signed=True, n_boot=n_boot,
                                )
                                for e_idx, eps in enumerate(eps_grid)
                            },
                        }
                out_blk["logit_lens_test_split"] = ll_te
                out_blk["tuned_lens_test_split"] = af_te
                out_blk["residual_tuned_lens_test_split"] = rs_te
        return out_blk

    all_mask = np.ones(n_anchors, dtype=bool)
    overall_blk = _summarize_subset(all_mask, include_test_lenses=True)
    free_blk = _summarize_subset(f_mask, include_test_lenses=True)
    cont_blk = _summarize_subset(c_mask, include_test_lenses=True)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = dict(
        raw_stage_names=np.array(raw_stages),
        logit_stage_names=np.array(logit_stages),
        tuned_stage_names=np.array(tuned_stages),
        eps_grid=eps_grid,
        episode_ids=ep_ids,
        is_contact_base=c_mask,
        train_mask=train_mask,
        test_mask=test_mask,
        H_base=H_base,
        J_raw=J_raw,
        J_logit=J_logit,
        J_tuned_test=J_tuned_test,
    )
    if J_res_tuned_test is not None:
        save_kwargs["J_res_tuned_test"] = J_res_tuned_test
    np.savez_compressed(out_npz, **save_kwargs)

    report = {
        "provenance": {
            "mode": mode_name,
            "script": "scripts/stage2_localize_predictor_pusht.py",
            "worldmodellens_git_sha": worldmodellens_git_sha(),
            "ckpt_dir": str(args.ckpt_dir),
            "ckpt_weights_sha256": sha256_file(args.ckpt_dir / "weights.pt"),
            "bank_path": str(bank_path),
            "torch_version": torch.__version__,
            "n_anchors": n_anchors,
            "n_contact_base": int(c_mask.sum()),
            "n_free_space_base": int(f_mask.sum()),
            "action_dim": d_a,
            "n_train": int(train_mask.sum()),
            "n_test": n_test,
            "residual_lens_steps": None if args.skip_residual_lens else res_steps,
            "max_out_proj_DG_diff": max_dg_parity,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "raw_hidden": overall_blk["raw_hidden"],
        "logit_lens_all": overall_blk["logit_lens_all"],
        "logit_lens_test_split": overall_blk.get("logit_lens_test_split", {}),
        "tuned_lens_test_split": overall_blk.get("tuned_lens_test_split", {}),
        "residual_tuned_lens_test_split": overall_blk.get("residual_tuned_lens_test_split", {}),
        "regimes": {
            "free_space": free_blk,
            "contact": cont_blk,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 116)
    print(f"STAGE 2 / EXT 2 & 3 — PREDICTOR-DEPTH LOCALIZATION (Push-T, N={n_anchors}, mode={mode_name})")
    print("=" * 116)
    for eps_key in [f"{eps_grid[0]:g}", f"{eps_grid[2]:g}"]:
        print(f"\n--- [LOGIT-LENS OVERALL] eps = {eps_key} ---")
        print(f"{'Stage':<28} | {'D_G':>7} | {'th1':>6} | {'kappa':>7} | {'Gain':>6} | {'cos_sgn':>7} | {'c1_sgn':>7} | {'WAPE%':>6} | {'Ora%':>6}")
        for hname in logit_stages:
            r = report["logit_lens_all"][hname]["per_eps"][eps_key]
            print(
                f"{hname:<28} | {r['D_G_median']:7.4f} | {r['theta1_median_deg']:6.2f} | "
                f"{r['kappa_median']:7.2f} | {r['gain_ratio_median']:6.3f} | "
                f"{r['cos_signed_median']:+7.4f} | {r['c1_signed_median']:+7.4f} | "
                f"{r['wape_raw_pct']:6.2f} | {r['wape_oracle_pct']:6.2f}"
            )
    print(f"\nSaved cache -> {out_npz}")
    print(f"Saved report -> {out_json}")


if __name__ == "__main__":
    main()
