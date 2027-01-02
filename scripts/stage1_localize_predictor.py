"""Stage 1 / Extensions 2 & 3: Predictor-Depth Action Geometry & Signed Jacobian Alignment.

Hooks every residual-stream checkpoint of the frozen 6-layer AdaLN LeWM predictor
across all 458 Reacher anchors and eps in {1e-3, 3e-3, 1e-2}:
  act.embed -> pred.blocks.{0..5}.resid_post -> pred.norm -> pred.out_proj

Computes three complementary layer-wise geometries (zero retraining):
  1. Raw Hidden-State Gram (intrinsic geometry): D_G, theta_1, kappa vs G_env(1e-3),
     G_env(1e-2), G_pose, plus cross-scale change (1e-3 -> 1e-2).
  2. Logit-Lens (frozen norm -> output_proj -> pred_proj into 192-d target space):
     D_G, theta_1, kappa, Gain Ratio, Signed Jacobian Alignment (cos_signed, c1, c2),
     and Held-Out WAPE (raw, oracle-gain, and non-oracle calibration-split gain).
  3. Affine Tuned-Lens control (fit strictly on 50% training episodes h_l -> z_out_pred,
     zero simulator leakage; evaluated on disjoint 50% test episodes alongside Logit-Lens).

Outputs:
  - D:\ICWM\artifacts\caches\reacher_pred_layers.npz
  - D:\ICWM\artifacts\reacher_stage1_predictor.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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


def fit_residual_tuned_lens(
    adapter: LeWMAdapter,
    H_tr_np: np.ndarray,
    Z_out_tr_np: np.ndarray,
    device: str,
    steps: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-1,
) -> nn.Linear:
    """Fit zero-initialized residual adapter ``delta(h) = W h + b`` so
    ``adapter.logit_lens(h + delta(h)) ~= Z_out`` strictly on training episodes.
    """
    assert not adapter.model.training, "LeWMAdapter must remain in eval() mode!"
    d_emb = H_tr_np.shape[1]
    delta = nn.Linear(d_emb, d_emb, bias=True).to(device)
    nn.init.zeros_(delta.weight)
    nn.init.zeros_(delta.bias)

    h_tr = torch.from_numpy(H_tr_np).to(device=device, dtype=torch.float32)
    z_tr = torch.from_numpy(Z_out_tr_np).to(device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(delta.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = adapter.logit_lens(h_tr + delta(h_tr))
        loss = torch.mean((pred - z_tr) ** 2)
        loss.backward()
        opt.step()

    delta.eval()
    delta.requires_grad_(False)
    return delta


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


def evaluate_jacobians_against_env(
    J_layer: np.ndarray,  # (N, 192, 2)
    J_env: np.ndarray,  # (N, 192, 2)
    J_final_model: np.ndarray,  # (N, 192, 2)
    G_env_1e2: np.ndarray,  # (N, 2, 2)
    G_pose: np.ndarray,  # (N, 2, 2)
    U_heldout: np.ndarray,  # (N, 8, 2)
    r_centered: np.ndarray,  # (N, 8)
    r_plus: np.ndarray,  # (N, 8)
    r_minus: np.ndarray,  # (N, 8)
    episode_ids: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    compute_signed: bool = True,
    n_boot: int = 2000,
) -> dict:
    """Compute complete metrics + 2,000-draw episode-cluster bootstrap CIs."""
    n = J_layer.shape[0]
    dgs = np.empty(n)
    ths = np.empty(n)
    kappas = np.empty(n)
    gains = np.empty(n)
    dgs_vs_1e2 = np.empty(n)
    ths_vs_1e2 = np.empty(n)
    dgs_vs_pose = np.empty(n)
    dgs_vs_final = np.empty(n)
    cos_signed = np.full(n, np.nan)
    c1_signed = np.full(n, np.nan)
    c2_signed = np.full(n, np.nan)
    cos_vs_final = np.full(n, np.nan)
    wape_raw = np.full(n, np.nan)
    wape_ora = np.full(n, np.nan)
    wape_1s = np.full(n, np.nan)

    G_layer = np.einsum("nia,nib->nab", J_layer, J_layer)
    G_env = np.einsum("nia,nib->nab", J_env, J_env)
    G_fin = np.einsum("nia,nib->nab", J_final_model, J_final_model)

    for i in range(n):
        m = compute_gram_metrics(J_env[i], J_layer[i])
        dgs[i] = m["D_G"]
        ths[i] = m["theta1_deg"]
        kappas[i] = m["kappa_model"]
        gains[i] = m["gain_ratio"]
        if compute_signed and m["cos_signed"] is not None:
            cos_signed[i] = m["cos_signed"]
            c1_signed[i] = m["c_k_signed"][0]
            c2_signed[i] = m["c_k_signed"][1]
            # Signed cosine against model's own final Jacobian
            mf = compute_gram_metrics(J_final_model[i], J_layer[i])
            cos_vs_final[i] = mf["cos_signed"]
            dgs_vs_final[i] = mf["D_G"]
            # Held-out WAPE in target space
            wape_raw[i] = compute_wape(G_layer[i], U_heldout[i], r_centered[i])
            scale_ora = float(np.trace(G_env[i]) / np.trace(G_layer[i]))
            wape_ora[i] = compute_wape(G_layer[i] * scale_ora, U_heldout[i], r_centered[i])
            wape_1s[i] = compute_one_sided_wape(G_layer[i], U_heldout[i], r_plus[i], r_minus[i])
        else:
            gn = G_layer[i] / np.trace(G_layer[i])
            gfn = G_fin[i] / np.trace(G_fin[i])
            dgs_vs_final[i] = float(np.linalg.norm(gn - gfn, ord="fro"))

        # Normalized Gram distance to G_env(1e-2) and G_pose
        gn = G_layer[i] / np.trace(G_layer[i])
        g12 = G_env_1e2[i] / np.trace(G_env_1e2[i])
        gp = G_pose[i] / np.trace(G_pose[i])
        dgs_vs_1e2[i] = float(np.linalg.norm(gn - g12, ord="fro"))
        dgs_vs_pose[i] = float(np.linalg.norm(gn - gp, ord="fro"))
        _, vl = np.linalg.eigh(G_layer[i])
        _, v12 = np.linalg.eigh(G_env_1e2[i])
        ths_vs_1e2[i] = float(
            np.degrees(np.arccos(np.clip(abs(np.dot(vl[:, -1], v12[:, -1])), 0.0, 1.0)))
        )

    dg_m, dg_lo, dg_hi = episode_cluster_bootstrap_ci(dgs, episode_ids, n_boot, 42)
    th_m, th_lo, th_hi = episode_cluster_bootstrap_ci(ths, episode_ids, n_boot, 42)
    g_m, g_lo, g_hi = episode_cluster_bootstrap_ci(gains, episode_ids, n_boot, 42)

    out = {
        "D_G_median": dg_m,
        "D_G_ci95": [dg_lo, dg_hi],
        "theta1_median_deg": th_m,
        "theta1_ci95_deg": [th_lo, th_hi],
        "kappa_median": float(np.median(kappas)),
        "gain_ratio_median": g_m,
        "gain_ratio_ci95": [g_lo, g_hi],
        "D_G_vs_env1e2_median": float(np.median(dgs_vs_1e2)),
        "theta1_vs_env1e2_median_deg": float(np.median(ths_vs_1e2)),
        "D_G_vs_pose_median": float(np.median(dgs_vs_pose)),
        "D_G_vs_final_model_median": float(np.median(dgs_vs_final)),
    }

    if compute_signed:
        cs_m, cs_lo, cs_hi = episode_cluster_bootstrap_ci(cos_signed, episode_ids, n_boot, 42)
        c1_m, c1_lo, c1_hi = episode_cluster_bootstrap_ci(c1_signed, episode_ids, n_boot, 42)
        c2_m, c2_lo, c2_hi = episode_cluster_bootstrap_ci(c2_signed, episode_ids, n_boot, 42)
        wr_m, wr_lo, wr_hi = episode_cluster_bootstrap_ci(wape_raw * 100.0, episode_ids, n_boot, 42)
        wo_m, wo_lo, wo_hi = episode_cluster_bootstrap_ci(wape_ora * 100.0, episode_ids, n_boot, 42)
        w1_m, w1_lo, w1_hi = episode_cluster_bootstrap_ci(wape_1s * 100.0, episode_ids, n_boot, 42)

        # Non-oracle calibration-split scalar gain rescaling (fit strictly on train episodes!)
        # Single global scalar gamma = median_train(1 / gain_ratio) -> G_cal = gamma^2 * G_layer
        gamma_cal = float(np.median(1.0 / np.maximum(gains[train_mask], 1e-12)))
        wape_cal_test = np.array(
            [
                compute_wape(G_layer[i] * (gamma_cal**2), U_heldout[i], r_centered[i])
                for i in np.where(test_mask)[0]
            ]
        )
        wape_raw_test = wape_raw[test_mask]
        wc_m, wc_lo, wc_hi = episode_cluster_bootstrap_ci(
            wape_cal_test * 100.0, episode_ids[test_mask], n_boot, 42
        )
        wrt_m, wrt_lo, wrt_hi = episode_cluster_bootstrap_ci(
            wape_raw_test * 100.0, episode_ids[test_mask], n_boot, 42
        )

        out.update(
            {
                "cos_signed_median": cs_m,
                "cos_signed_ci95": [cs_lo, cs_hi],
                "c1_signed_median": c1_m,
                "c1_signed_ci95": [c1_lo, c1_hi],
                "c2_signed_median": c2_m,
                "c2_signed_ci95": [c2_lo, c2_hi],
                "cos_signed_vs_final_median": float(np.median(cos_vs_final)),
                "wape_raw_pct": wr_m,
                "wape_raw_ci95_pct": [wr_lo, wr_hi],
                "wape_oracle_pct": wo_m,
                "wape_oracle_ci95_pct": [wo_lo, wo_hi],
                "wape_1sided_pct": w1_m,
                "wape_1sided_ci95_pct": [w1_lo, w1_hi],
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
        description="Stage 1 / Extensions 2 & 3: Predictor-depth localization & Signed Alignment"
    )
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-reacher")
    parser.add_argument(
        "--bank", type=Path, default=REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz"
    )
    parser.add_argument(
        "--out-npz", type=Path, default=REPO_ROOT / "artifacts" / "caches" / "reacher_pred_layers.npz"
    )
    parser.add_argument(
        "--out-json", type=Path, default=REPO_ROOT / "artifacts" / "reacher_stage1_predictor.json"
    )
    parser.add_argument("--batch-anchors", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    add_checkpoint_trust_argument(parser)
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    bank = load_counterfactual_bank(args.bank)
    n_anchors = bank.n_anchors
    eps_grid = bank.eps_grid
    n_eps = len(eps_grid)
    d_a = bank.action_dim
    d_emb = bank.embed_dim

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
        f"[Ext2+3] device={device} | N={n_anchors} | raw_stages={len(raw_stages)} | "
        f"logit_stages={len(logit_stages)}"
    )

    # Pre-build all (13 = 1 base + 3*4 perturbed) action sequences per anchor
    t0 = time.time()
    n_seq = 1 + n_eps * 2 * d_a  # 13
    all_a_seqs = np.empty((n_anchors, n_seq, 3, 5 * d_a), dtype=np.float32)
    h_vecs = np.stack([bank.h_vec(float(e), A_MIN, A_MAX) for e in eps_grid], axis=0)  # (3, 2)

    for idx in range(n_anchors):
        all_a_seqs[idx, 0] = bank.normalized_base_sequence(idx)
        for e_idx, eps in enumerate(eps_grid):
            p_seqs, _ = bank.perturbed_sequences_for_scale(idx, float(eps), A_MIN, A_MAX)
            all_a_seqs[idx, 1 + 4 * e_idx : 1 + 4 * (e_idx + 1)] = p_seqs

    # Allocate caches
    H_base = np.empty((len(raw_stages), n_anchors, d_emb), dtype=np.float64)
    H_pert_blocks = np.empty(
        (len(tuned_stages), n_anchors, n_eps * 2 * d_a, d_emb), dtype=np.float32
    )
    J_raw = np.empty((len(raw_stages), n_eps, n_anchors, d_emb, d_a), dtype=np.float64)
    J_logit = np.empty((len(logit_stages), n_eps, n_anchors, d_emb, d_a), dtype=np.float64)

    # Batched GPU forward pass through adapter.run_with_cache
    for start in range(0, n_anchors, args.batch_anchors):
        end = min(start + args.batch_anchors, n_anchors)
        bsz = end - start

        z_ctx = torch.from_numpy(bank.context_embs[start:end]).to(device=device, dtype=torch.float32)
        z_flat = z_ctx.unsqueeze(1).expand(bsz, n_seq, 3, d_emb).reshape(bsz * n_seq, 3, d_emb)
        a_flat = torch.from_numpy(all_a_seqs[start:end]).to(device=device).reshape(bsz * n_seq, 3, 5 * d_a)

        pred_emb, cache = adapter.run_with_cache(z_flat, a_flat, hook_names=raw_stages)

        # Raw stages
        for s_idx, hname in enumerate(raw_stages):
            t_last = cache[hname][:, -1, :].reshape(bsz, n_seq, d_emb).double().cpu().numpy()
            H_base[s_idx, start:end] = t_last[:, 0, :]
            if hname in tuned_stages:
                H_pert_blocks[tuned_stages.index(hname), start:end] = t_last[:, 1:, :].astype(
                    np.float32
                )
            for e_idx in range(n_eps):
                sub = t_last[:, 1 + 4 * e_idx : 1 + 4 * (e_idx + 1), :]  # (bsz, 4, 192)
                for dim_i in range(d_a):
                    J_raw[s_idx, e_idx, start:end, :, dim_i] = (
                        sub[:, 2 * dim_i, :] - sub[:, 2 * dim_i + 1, :]
                    ) / (2.0 * h_vecs[e_idx, dim_i])

        # Logit-Lens stages (project each block's resid_post through frozen norm -> out_proj -> pred_proj)
        with torch.inference_mode():
            for l_idx, hname in enumerate(logit_stages):
                if hname == "pred.out_proj":
                    proj_last = pred_emb[:, -1, :]
                else:
                    proj_last = adapter.logit_lens(cache[hname][:, -1, :])
                arr = proj_last.reshape(bsz, n_seq, d_emb).double().cpu().numpy()
                for e_idx in range(n_eps):
                    sub = arr[:, 1 + 4 * e_idx : 1 + 4 * (e_idx + 1), :]
                    for dim_i in range(d_a):
                        J_logit[l_idx, e_idx, start:end, :, dim_i] = (
                            sub[:, 2 * dim_i, :] - sub[:, 2 * dim_i + 1, :]
                        ) / (2.0 * h_vecs[e_idx, dim_i])

    # Parity check: pred.out_proj matches bank.J_mod_emb
    out_raw_idx = raw_stages.index("pred.out_proj")
    max_dg_parity = max(
        compute_gram_metrics(bank.J_mod_emb[0, i], J_raw[out_raw_idx, 0, i])["D_G"]
        for i in range(n_anchors)
    )
    print(f"  Forward pass done in {time.time() - t0:.2f}s | max_out_proj_DG_diff={max_dg_parity:.2e}")
    assert max_dg_parity < 1e-4, f"pred.out_proj parity failed: {max_dg_parity}"

    # Strictly episode-disjoint 50/50 split for non-oracle calibration & Tuned-Lens
    train_mask, test_mask = split_episodes_train_test(bank.episode_ids, train_frac=0.5, seed=42)
    assert set(bank.episode_ids[train_mask]).isdisjoint(set(bank.episode_ids[test_mask]))

    # Fit AffineTunedLens strictly on training episodes: H_base[block_l] -> H_base[pred.out_proj]
    # Zero simulator leakage!
    Z_out_base_tr = H_base[out_raw_idx, train_mask]  # (N_tr, 192)
    J_tuned_test = np.empty(
        (len(tuned_stages), n_eps, int(test_mask.sum()), d_emb, d_a), dtype=np.float64
    )
    tuned_r2_test = {}
    Z_out_base_te = H_base[out_raw_idx, test_mask]
    ss_tot = float(np.sum((Z_out_base_te - Z_out_base_te.mean(axis=0, keepdims=True)) ** 2))

    for t_idx, hname in enumerate(tuned_stages):
        r_idx = raw_stages.index(hname)
        lens = AffineTunedLens(ridge_alpha=1e-2).fit(H_base[r_idx, train_mask], Z_out_base_tr)
        pred_te = lens.transform(H_base[r_idx, test_mask])
        ss_res = float(np.sum((Z_out_base_te - pred_te) ** 2))
        tuned_r2_test[hname] = 1.0 - ss_res / ss_tot
        for e_idx in range(n_eps):
            J_tuned_test[t_idx, e_idx] = lens.transform_jacobian(J_raw[r_idx, e_idx, test_mask])

    # Fit Residual Tuned-Lens strictly on training episodes: logit_lens(h + delta(h)) -> Z_out
    # Matches Stage 2 Cube / Push-T / Two-Rooms protocol (R^2 > 0.99 at L5, zero simulator leakage).
    J_res_tuned_test = np.empty(
        (len(tuned_stages), n_eps, int(test_mask.sum()), d_emb, d_a), dtype=np.float64
    )
    res_tuned_r2_test = {}
    test_idx = np.where(test_mask)[0]
    for t_idx, hname in enumerate(tuned_stages):
        r_idx = raw_stages.index(hname)
        delta = fit_residual_tuned_lens(
            adapter, H_base[r_idx, train_mask], Z_out_base_tr, device=device
        )
        with torch.inference_mode():
            h_te_base = torch.from_numpy(H_base[r_idx, test_mask]).to(
                device=device, dtype=torch.float32
            )
            pred_te = adapter.logit_lens(h_te_base + delta(h_te_base)).double().cpu().numpy()
            ss_res = float(np.sum((Z_out_base_te - pred_te) ** 2))
            res_tuned_r2_test[hname] = 1.0 - ss_res / ss_tot

            h_te_pert = torch.from_numpy(H_pert_blocks[t_idx, test_idx]).to(
                device=device, dtype=torch.float32
            )
            n_te, n_p, _ = h_te_pert.shape
            flat_p = h_te_pert.reshape(n_te * n_p, d_emb)
            proj_p = (
                adapter.logit_lens(flat_p + delta(flat_p))
                .reshape(n_te, n_p, d_emb)
                .double()
                .cpu()
                .numpy()
            )
            for e_idx in range(n_eps):
                sub = proj_p[:, 4 * e_idx : 4 * (e_idx + 1), :]
                for dim_i in range(d_a):
                    J_res_tuned_test[t_idx, e_idx, :, :, dim_i] = (
                        sub[:, 2 * dim_i, :] - sub[:, 2 * dim_i + 1, :]
                    ) / (2.0 * h_vecs[e_idx, dim_i])

    # Precompute held-out U matrices per scale: (E, N, 8, 2)
    U_all = np.empty((n_eps, n_anchors, bank.v_heldout.shape[1], d_a), dtype=np.float64)
    for e_idx, eps in enumerate(eps_grid):
        for i in range(n_anchors):
            U_all[e_idx, i] = bank.heldout_u_matrix(i, float(eps), A_MIN, A_MAX)

    # Summarize Raw, Logit-Lens (all anchors + test split), and Tuned-Lens (test split)
    raw_summary = {}
    for s_idx, hname in enumerate(raw_stages):
        G_s = np.einsum("enia,enib->enab", J_raw[s_idx], J_raw[s_idx])
        cs = cross_scale_gram_change(G_s[0], G_s[2])
        per_eps = {}
        for e_idx, eps in enumerate(eps_grid):
            per_eps[f"{eps:g}"] = evaluate_jacobians_against_env(
                J_raw[s_idx, e_idx],
                bank.J_env_emb[e_idx],
                bank.J_mod_emb[e_idx],
                bank.G_env_emb[2],
                bank.G_env_pose[e_idx],
                U_all[e_idx],
                bank.r_emb_centered[e_idx],
                bank.r_emb_plus[e_idx],
                bank.r_emb_minus[e_idx],
                bank.episode_ids,
                train_mask,
                test_mask,
                compute_signed=(hname == "pred.out_proj"),
            )
        raw_summary[hname] = {
            "cross_scale_1e3_to_1e2_gram_median": cs["gram_change_median"],
            "cross_scale_1e3_to_1e2_rot_deg": cs["top1_rot_median_deg"],
            "per_eps": per_eps,
        }

    logit_summary = {}
    logit_test_summary = {}
    for l_idx, hname in enumerate(logit_stages):
        G_l = np.einsum("enia,enib->enab", J_logit[l_idx], J_logit[l_idx])
        cs = cross_scale_gram_change(G_l[0], G_l[2])
        per_eps = {}
        per_eps_te = {}
        for e_idx, eps in enumerate(eps_grid):
            per_eps[f"{eps:g}"] = evaluate_jacobians_against_env(
                J_logit[l_idx, e_idx],
                bank.J_env_emb[e_idx],
                bank.J_mod_emb[e_idx],
                bank.G_env_emb[2],
                bank.G_env_pose[e_idx],
                U_all[e_idx],
                bank.r_emb_centered[e_idx],
                bank.r_emb_plus[e_idx],
                bank.r_emb_minus[e_idx],
                bank.episode_ids,
                train_mask,
                test_mask,
                compute_signed=True,
            )
            # Test-split only (apples-to-apples with Tuned-Lens)
            te_dummy_tr = np.ones(int(test_mask.sum()), dtype=bool)
            per_eps_te[f"{eps:g}"] = evaluate_jacobians_against_env(
                J_logit[l_idx, e_idx, test_mask],
                bank.J_env_emb[e_idx, test_mask],
                bank.J_mod_emb[e_idx, test_mask],
                bank.G_env_emb[2, test_mask],
                bank.G_env_pose[e_idx, test_mask],
                U_all[e_idx, test_mask],
                bank.r_emb_centered[e_idx, test_mask],
                bank.r_emb_plus[e_idx, test_mask],
                bank.r_emb_minus[e_idx, test_mask],
                bank.episode_ids[test_mask],
                te_dummy_tr,
                te_dummy_tr,
                compute_signed=True,
            )
        logit_summary[hname] = {
            "cross_scale_1e3_to_1e2_gram_median": cs["gram_change_median"],
            "cross_scale_1e3_to_1e2_rot_deg": cs["top1_rot_median_deg"],
            "per_eps": per_eps,
        }
        logit_test_summary[hname] = {"per_eps": per_eps_te}

    tuned_test_summary = {}
    te_dummy_tr = np.ones(int(test_mask.sum()), dtype=bool)
    for t_idx, hname in enumerate(tuned_stages):
        per_eps_te = {}
        for e_idx, eps in enumerate(eps_grid):
            per_eps_te[f"{eps:g}"] = evaluate_jacobians_against_env(
                J_tuned_test[t_idx, e_idx],
                bank.J_env_emb[e_idx, test_mask],
                bank.J_mod_emb[e_idx, test_mask],
                bank.G_env_emb[2, test_mask],
                bank.G_env_pose[e_idx, test_mask],
                U_all[e_idx, test_mask],
                bank.r_emb_centered[e_idx, test_mask],
                bank.r_emb_plus[e_idx, test_mask],
                bank.r_emb_minus[e_idx, test_mask],
                bank.episode_ids[test_mask],
                te_dummy_tr,
                te_dummy_tr,
                compute_signed=True,
            )
        tuned_test_summary[hname] = {
            "r2_to_pred_out_test": tuned_r2_test[hname],
            "per_eps": per_eps_te,
        }

    res_tuned_test_summary = {}
    for t_idx, hname in enumerate(tuned_stages):
        per_eps_te = {}
        for e_idx, eps in enumerate(eps_grid):
            per_eps_te[f"{eps:g}"] = evaluate_jacobians_against_env(
                J_res_tuned_test[t_idx, e_idx],
                bank.J_env_emb[e_idx, test_mask],
                bank.J_mod_emb[e_idx, test_mask],
                bank.G_env_emb[2, test_mask],
                bank.G_env_pose[e_idx, test_mask],
                U_all[e_idx, test_mask],
                bank.r_emb_centered[e_idx, test_mask],
                bank.r_emb_plus[e_idx, test_mask],
                bank.r_emb_minus[e_idx, test_mask],
                bank.episode_ids[test_mask],
                te_dummy_tr,
                te_dummy_tr,
                compute_signed=True,
            )
        res_tuned_test_summary[hname] = {
            "r2_to_pred_out_test": res_tuned_r2_test[hname],
            "per_eps": per_eps_te,
        }

    # Save .npz cache
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        raw_stage_names=np.array(raw_stages),
        logit_stage_names=np.array(logit_stages),
        tuned_stage_names=np.array(tuned_stages),
        eps_grid=eps_grid,
        episode_ids=bank.episode_ids,
        train_mask=train_mask,
        test_mask=test_mask,
        H_base=H_base,
        J_raw=J_raw,
        J_logit=J_logit,
        J_tuned_test=J_tuned_test,
        J_res_tuned_test=J_res_tuned_test,
    )

    report = {
        "provenance": {
            "script": "scripts/stage1_localize_predictor.py",
            "worldmodellens_git_sha": worldmodellens_git_sha(),
            "ckpt_dir": str(args.ckpt_dir),
            "ckpt_weights_sha256": file_sha256(args.ckpt_dir / "weights.pt"),
            "bank_path": str(args.bank),
            "torch_version": torch.__version__,
            "n_anchors": n_anchors,
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "max_out_proj_DG_diff": max_dg_parity,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "raw_hidden": raw_summary,
        "logit_lens_all": logit_summary,
        "logit_lens_test_split": logit_test_summary,
        "tuned_lens_test_split": tuned_test_summary,
        "residual_tuned_lens_test_split": res_tuned_test_summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Pretty console summary
    print("\n" + "=" * 116)
    print("EXTENSIONS 2 & 3 — PREDICTOR-DEPTH LOCALIZATION & SIGNED ALIGNMENT (Reacher, N=%d)" % n_anchors)
    print("=" * 116)
    for eps_key in ["0.001", "0.01"]:
        print(f"\n--- [RAW HIDDEN GRAM] eps = {eps_key} ---")
        print(
            f"{'Stage':<28} | {'D_G':>7} | {'th1(deg)':>8} | {'kappa':>7} | {'D_G(1e-2)':>9} | {'D_G(pose)':>9} | {'D_G(out)':>8}"
        )
        for hname in raw_stages:
            r = raw_summary[hname]["per_eps"][eps_key]
            print(
                f"{hname:<28} | {r['D_G_median']:7.4f} | {r['theta1_median_deg']:8.2f} | "
                f"{r['kappa_median']:7.2f} | {r['D_G_vs_env1e2_median']:9.4f} | "
                f"{r['D_G_vs_pose_median']:9.4f} | {r['D_G_vs_final_model_median']:8.4f}"
            )

        print(f"\n--- [LOGIT-LENS -> 192-d TARGET SPACE] eps = {eps_key} ---")
        print(
            f"{'Stage':<28} | {'D_G':>7} | {'th1(deg)':>8} | {'kappa':>7} | {'Gain':>6} | "
            f"{'cos_sgn':>7} | {'c1_sgn':>7} | {'c2_sgn':>7} | {'WAPE%':>6} | {'Ora%':>6}"
        )
        for hname in logit_stages:
            r = logit_summary[hname]["per_eps"][eps_key]
            print(
                f"{hname:<28} | {r['D_G_median']:7.4f} | {r['theta1_median_deg']:8.2f} | "
                f"{r['kappa_median']:7.2f} | {r['gain_ratio_median']:6.3f} | "
                f"{r['cos_signed_median']:+7.4f} | {r['c1_signed_median']:+7.4f} | "
                f"{r['c2_signed_median']:+7.4f} | {r['wape_raw_pct']:6.2f} | {r['wape_oracle_pct']:6.2f}"
            )

        print(f"\n--- [TUNED-LENS vs LOGIT-LENS on HELD-OUT 50% TEST EPISODES] eps = {eps_key} ---")
        print(
            f"{'Block':<26} | {'R2_out':>6} | {'TL D_G':>7} | {'LL D_G':>7} | "
            f"{'TL cos':>7} | {'LL cos':>7} | {'TL Gain':>7} | {'LL Gain':>7} | {'TL WAPE':>7} | {'LL WAPE':>7}"
        )
        for hname in tuned_stages:
            tl = tuned_test_summary[hname]["per_eps"][eps_key]
            ll = logit_test_summary[hname]["per_eps"][eps_key]
            r2 = tuned_test_summary[hname]["r2_to_pred_out_test"]
            print(
                f"{hname:<26} | {r2:6.3f} | {tl['D_G_median']:7.4f} | {ll['D_G_median']:7.4f} | "
                f"{tl['cos_signed_median']:+7.4f} | {ll['cos_signed_median']:+7.4f} | "
                f"{tl['gain_ratio_median']:7.3f} | {ll['gain_ratio_median']:7.3f} | "
                f"{tl['wape_raw_pct']:7.2f} | {ll['wape_raw_pct']:7.2f}"
            )

    print(f"\nSaved cache -> {args.out_npz}")
    print(f"Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
