"""Stage 2 / Extension 4: Causal AdaLN Action-Path Patching & Gain Steering on Push-T.

Runs layer-selective AdaLN action-path patching across all 6 predictor blocks on Push-T
anchors (d_a = 2) and eps in {1e-3, 3e-3, 1e-2}:
  - Full model ([0..5]) sanity check (D_G diff < 1e-3 vs bank.J_mod_emb)
  - Single-layer sufficiency ([l]) & necessity (leave-one-out {0..5} \ {l})
  - Cumulative prefix ({0..k}) & suffix ({k..5})
  - Single-layer AdaLN gate ablation (gate_msa=gate_mlp=0 at layer l)
  - Non-oracle calibration-split AdaLN gate steering (eta fit ONCE on shared 50%
    episode-disjoint train split; reported on test split overall AND Free-Space vs Contact).

Outputs:
  - artifacts/patching/[smoke_|quick_]pusht_adaln_patch.json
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

from icwm.action_geometry import (
    compute_gram_metrics,
    compute_wape,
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


def compute_patched_jacobians_pusht(
    adapter: LeWMAdapter,
    z_ctx_all: np.ndarray,
    a_base_all: np.ndarray,
    a_pert_all: np.ndarray,
    h_vecs: np.ndarray,
    patch_layers: list[int],
    gate_scales: dict[int, float] | None = None,
    batch_anchors: int = 32,
    device: str = "cuda",
) -> np.ndarray:
    n_anchors = z_ctx_all.shape[0]
    n_eps, d_a = h_vecs.shape
    d_emb = z_ctx_all.shape[-1]
    n_pert = a_pert_all.shape[1]
    per_eps_pert = 2 * d_a

    J_out = np.empty((n_eps, n_anchors, d_emb, d_a), dtype=np.float64)
    for start in range(0, n_anchors, batch_anchors):
        end = min(start + batch_anchors, n_anchors)
        bsz = end - start

        z_b = torch.from_numpy(z_ctx_all[start:end]).to(device=device, dtype=torch.float32)
        z_flat = z_b.unsqueeze(1).expand(bsz, n_pert, 3, d_emb).reshape(bsz * n_pert, 3, d_emb)
        ab_b = torch.from_numpy(a_base_all[start:end]).to(device=device, dtype=torch.float32)
        ab_flat = ab_b.unsqueeze(1).expand(bsz, n_pert, 3, 5 * d_a).reshape(bsz * n_pert, 3, 5 * d_a)
        ap_flat = (
            torch.from_numpy(a_pert_all[start:end])
            .to(device=device, dtype=torch.float32)
            .reshape(bsz * n_pert, 3, 5 * d_a)
        )

        pred = adapter.run_adaln_patch(
            z_flat, ab_flat, ap_flat, patch_layers=patch_layers, gate_scales=gate_scales
        )
        arr = pred[:, -1, :].reshape(bsz, n_pert, d_emb).double().cpu().numpy()
        for e_idx in range(n_eps):
            sub = arr[:, per_eps_pert * e_idx : per_eps_pert * (e_idx + 1), :]
            for dim_i in range(d_a):
                J_out[e_idx, start:end, :, dim_i] = (
                    sub[:, 2 * dim_i, :] - sub[:, 2 * dim_i + 1, :]
                ) / (2.0 * h_vecs[e_idx, dim_i])
    return J_out


def summarize_patched_pusht(
    J_patched: np.ndarray,
    J_env: np.ndarray,
    J_full: np.ndarray,
    U_all: np.ndarray,
    r_centered: np.ndarray,
    episode_ids: np.ndarray,
    eps_grid: np.ndarray,
    mask: np.ndarray | None = None,
    n_boot: int = 2000,
) -> dict:
    if mask is None:
        mask = np.ones(J_patched.shape[1], dtype=bool)
    n = int(mask.sum())
    if n < 2:
        return {"skipped": True, "n_anchors": n}
    ep_sub = episode_ids[mask]
    d_a = J_patched.shape[3]
    out = {}

    for e_idx, eps in enumerate(eps_grid):
        Jp = J_patched[e_idx, mask]
        Je = J_env[e_idx, mask]
        Jf = J_full[e_idx, mask]
        U = U_all[e_idx, mask]
        rc = r_centered[e_idx, mask]

        dgs = np.empty(n)
        ths = np.empty(n)
        kappas = np.empty(n)
        gains = np.empty(n)
        cos_s = np.empty(n)
        c_k = np.empty((n, d_a))
        cos_f = np.empty(n)
        norm_frac = np.empty(n)
        wape_raw = np.empty(n)
        wape_ora = np.empty(n)

        for i in range(n):
            m = compute_gram_metrics(Je[i], Jp[i], top_k=2)
            dgs[i] = m["D_G"]
            ths[i] = m["theta1_deg"]
            kappas[i] = m["kappa_model"]
            gains[i] = m["gain_ratio"]
            cos_s[i] = m["cos_signed"]
            c_k[i, :] = m["c_k_signed"]

            mf = compute_gram_metrics(Jf[i], Jp[i], top_k=2)
            cos_f[i] = mf["cos_signed"]
            norm_frac[i] = float(
                np.linalg.norm(Jp[i], ord="fro") / (np.linalg.norm(Jf[i], ord="fro") + 1e-30)
            )
            Gp = Jp[i].T @ Jp[i]
            Ge = Je[i].T @ Je[i]
            wape_raw[i] = compute_wape(Gp, U[i], rc[i])
            wape_ora[i] = compute_wape(Gp * (np.trace(Ge) / np.trace(Gp)), U[i], rc[i])

        dg_m, dg_lo, dg_hi = episode_cluster_bootstrap_ci(dgs, ep_sub, n_boot, 42)
        th_m, th_lo, th_hi = episode_cluster_bootstrap_ci(ths, ep_sub, n_boot, 42)
        g_m, g_lo, g_hi = episode_cluster_bootstrap_ci(gains, ep_sub, n_boot, 42)
        cs_m, cs_lo, cs_hi = episode_cluster_bootstrap_ci(cos_s, ep_sub, n_boot, 42)
        c1_m, c1_lo, c1_hi = episode_cluster_bootstrap_ci(c_k[:, 0], ep_sub, n_boot, 42)
        wr_m, wr_lo, wr_hi = episode_cluster_bootstrap_ci(wape_raw * 100.0, ep_sub, n_boot, 42)
        wo_m, wo_lo, wo_hi = episode_cluster_bootstrap_ci(wape_ora * 100.0, ep_sub, n_boot, 42)

        out[f"{eps:g}"] = {
            "D_G_median": dg_m,
            "D_G_ci95": [dg_lo, dg_hi],
            "theta1_median_deg": th_m,
            "theta1_ci95_deg": [th_lo, th_hi],
            "kappa_median": float(np.median(kappas)),
            "gain_ratio_median": g_m,
            "gain_ratio_ci95": [g_lo, g_hi],
            "norm_frac_of_full_median": float(np.median(norm_frac)),
            "cos_signed_median": cs_m,
            "cos_signed_ci95": [cs_lo, cs_hi],
            "c1_signed_median": c1_m,
            "c1_signed_ci95": [c1_lo, c1_hi],
            "c_k_signed_medians": [float(np.nanmedian(c_k[:, k])) for k in range(d_a)],
            "cos_signed_vs_full_median": float(np.median(cos_f)),
            "wape_raw_pct": wr_m,
            "wape_raw_ci95_pct": [wr_lo, wr_hi],
            "wape_oracle_pct": wo_m,
            "wape_oracle_ci95_pct": [wo_lo, wo_hi],
        }
    return out


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 / Extension 4: Push-T AdaLN action-path patching")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-pusht")
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="0 = all anchors")
    parser.add_argument("--batch-anchors", type=int, default=32)
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    add_checkpoint_trust_argument(parser)
    args = parser.parse_args()

    mode_name = "smoke" if args.smoke else ("quick" if args.quick else "full")
    if args.smoke:
        bank_path = args.bank or (REPO_ROOT / "artifacts" / "banks" / "smoke_pusht_anchors_v1.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "patching" / "smoke_pusht_adaln_patch.json")
        limit = args.limit or 6
        n_boot = args.n_boot or 50
        eta_grid = [0.8, 1.0, 2.0]
    elif args.quick:
        q_bank = REPO_ROOT / "artifacts" / "banks" / "quick_pusht_anchors_v1.npz"
        f_bank = REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz"
        bank_path = args.bank or (q_bank if q_bank.exists() else f_bank)
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "patching" / "quick_pusht_adaln_patch.json")
        limit = args.limit or 30
        n_boot = args.n_boot or 200
        eta_grid = [0.8, 1.0, 1.2, 1.5, 2.0, 2.5]
    else:
        bank_path = args.bank or (REPO_ROOT / "artifacts" / "banks" / "pusht_anchors_v1.npz")
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "patching" / "pusht_adaln_patch.json")
        limit = args.limit
        n_boot = args.n_boot or 2000
        eta_grid = [0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0]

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
    per_eps_pert = 2 * d_a

    ep_ids = bank.episode_ids[:n_anchors]
    c_mask = is_contact_base[:n_anchors]
    f_mask = ~c_mask
    ctx_embs = bank.context_embs[:n_anchors]
    J_env_emb = bank.J_env_emb[:, :n_anchors]
    J_mod_emb = bank.J_mod_emb[:, :n_anchors]
    r_cent = bank.r_emb_centered[:, :n_anchors]

    adapter = LeWMAdapter.from_checkpoint(args.ckpt_dir, device=device, freeze=True, trust_config=args.trust_config)
    n_layers = adapter.num_predictor_layers
    all_layers = list(range(n_layers))

    print(
        f"[Push-T Ext4:{mode_name}] device={device} | N={n_anchors} | "
        f"contact={int(c_mask.sum())}/{n_anchors} | n_layers={n_layers}"
    )
    t0 = time.time()

    h_vecs = np.stack([bank.h_vec(float(e), A_MIN, A_MAX) for e in eps_grid], axis=0)
    a_base_all = np.empty((n_anchors, 3, 5 * d_a), dtype=np.float32)
    a_pert_all = np.empty((n_anchors, n_eps * per_eps_pert, 3, 5 * d_a), dtype=np.float32)
    U_all = np.empty((n_eps, n_anchors, bank.n_heldout, d_a), dtype=np.float64)
    for idx in range(n_anchors):
        a_base_all[idx] = bank.normalized_base_sequence(idx)
        for e_idx, eps in enumerate(eps_grid):
            p_seqs, _ = bank.perturbed_sequences_for_scale(idx, float(eps), A_MIN, A_MAX)
            a_pert_all[idx, per_eps_pert * e_idx : per_eps_pert * (e_idx + 1)] = p_seqs
            U_all[e_idx, idx] = bank.heldout_u_matrix(idx, float(eps), A_MIN, A_MAX)

    def _run_cfg(patch_layers: list[int], gate_scales: dict[int, float] | None = None) -> np.ndarray:
        return compute_patched_jacobians_pusht(
            adapter, ctx_embs, a_base_all, a_pert_all, h_vecs,
            patch_layers=patch_layers, gate_scales=gate_scales,
            batch_anchors=args.batch_anchors, device=device,
        )

    def _sum_all(Jp: np.ndarray, mask: np.ndarray | None = None) -> dict:
        return summarize_patched_pusht(
            Jp, J_env_emb, J_full, U_all, r_cent, ep_ids, eps_grid, mask=mask, n_boot=n_boot
        )

    J_full = _run_cfg(all_layers)
    max_dg_full = max(
        compute_gram_metrics(J_mod_emb[0, i], J_full[0, i], top_k=2)["D_G"] for i in range(n_anchors)
    )
    print(f"  Full-model sanity check max_DG_diff={max_dg_full:.2e}")
    assert max_dg_full < 1e-3

    J_suff = {l: _run_cfg([l]) for l in all_layers}
    J_nec = {l: _run_cfg([j for j in all_layers if j != l]) for l in all_layers}
    J_pref = {k: _run_cfg(list(range(k + 1))) for k in all_layers}
    J_sufx = {k: _run_cfg(list(range(k, n_layers))) for k in all_layers}
    J_gabl = {l: _run_cfg(all_layers, gate_scales={l: 0.0}) for l in all_layers}

    train_mask, test_mask = split_episodes_train_test(ep_ids, train_frac=0.5, seed=42)
    sufficiency_overall = {f"L{l}": {"patch_layers": [l], "metrics": _sum_all(J_suff[l])} for l in all_layers}
    peak_l = max(
        all_layers,
        key=lambda l: sufficiency_overall[f"L{l}"]["metrics"][f"{eps_grid[2]:g}"]["norm_frac_of_full_median"],
    )

    J_steer: dict[str, dict[float, np.ndarray]] = {}
    best_etas: dict[str, dict[str, float]] = {}
    sweeps_train: dict[str, list[dict]] = {}
    for mode_key, target_layers in [(f"peak_layer_L{peak_l}", [peak_l]), ("all_layers", all_layers)]:
        best_e13, best_w13 = 1.0, float("inf")
        best_e12, best_w12 = 1.0, float("inf")
        sweep_log = []
        J_steer[mode_key] = {}
        for eta in eta_grid:
            Jp = _run_cfg(all_layers, gate_scales={l: eta for l in target_layers})
            J_steer[mode_key][eta] = Jp
            tr_w13 = float(np.median([compute_wape(Jp[0, i].T @ Jp[0, i], U_all[0, i], r_cent[0, i]) for i in np.where(train_mask)[0]]) * 100.0)
            tr_w12 = float(np.median([compute_wape(Jp[2, i].T @ Jp[2, i], U_all[2, i], r_cent[2, i]) for i in np.where(train_mask)[0]]) * 100.0)
            sweep_log.append({"eta": eta, "train_wape_1e3_pct": tr_w13, "train_wape_1e2_pct": tr_w12})
            if tr_w13 < best_w13:
                best_w13, best_e13 = tr_w13, eta
            if tr_w12 < best_w12:
                best_w12, best_e12 = tr_w12, eta
        best_etas[mode_key] = {"1e3": best_e13, "1e2": best_e12}
        sweeps_train[mode_key] = sweep_log

    def _pack_results(mask: np.ndarray | None) -> dict:
        m_eval = np.ones(n_anchors, dtype=bool) if mask is None else mask
        if int(m_eval.sum()) < 2:
            return {"n_anchors": int(m_eval.sum()), "skipped": True}
        te_eval = test_mask & m_eval
        steer_out = {}
        for mode_key, target_layers in [(f"peak_layer_L{peak_l}", [peak_l]), ("all_layers", all_layers)]:
            be13 = best_etas[mode_key]["1e3"]
            be12 = best_etas[mode_key]["1e2"]
            steer_out[mode_key] = {
                "target_layers": target_layers,
                "best_eta_by_train_1e3": be13,
                "best_eta_by_train_1e2": be12,
                "sweep_train": sweeps_train[mode_key],
                "test_baseline_eta_1.0": _sum_all(J_steer[mode_key][1.0], mask=te_eval),
                "test_at_best_eta_1e3": _sum_all(J_steer[mode_key][be13], mask=te_eval),
                "test_at_best_eta_1e2": _sum_all(J_steer[mode_key][be12], mask=te_eval),
            }
        return {
            "n_anchors": int(m_eval.sum()),
            "skipped": False,
            "full_model": {"patch_layers": all_layers, "metrics": _sum_all(J_full, mask=m_eval)},
            "single_layer_sufficiency": {
                f"L{l}": {"patch_layers": [l], "metrics": _sum_all(J_suff[l], mask=m_eval)} for l in all_layers
            },
            "single_layer_necessity": {
                f"drop_L{l}": {
                    "patch_layers": [j for j in all_layers if j != l],
                    "metrics": _sum_all(J_nec[l], mask=m_eval),
                }
                for l in all_layers
            },
            "cumulative_prefix": {
                f"0..{k}": {"patch_layers": list(range(k + 1)), "metrics": _sum_all(J_pref[k], mask=m_eval)}
                for k in all_layers
            },
            "cumulative_suffix": {
                f"{k}..{n_layers - 1}": {
                    "patch_layers": list(range(k, n_layers)),
                    "metrics": _sum_all(J_sufx[k], mask=m_eval),
                }
                for k in all_layers
            },
            "single_layer_gate_ablation": {
                f"ablate_gate_L{l}": {"ablate_layer": l, "metrics": _sum_all(J_gabl[l], mask=m_eval)}
                for l in all_layers
            },
            "non_oracle_adaln_steering": steer_out,
        }

    overall_res = _pack_results(None)
    free_res = _pack_results(f_mask)
    cont_res = _pack_results(c_mask)

    report = {
        "provenance": {
            "mode": mode_name,
            "script": "scripts/stage2_adaln_patching_pusht.py",
            "worldmodellens_git_sha": worldmodellens_git_sha(),
            "ckpt_dir": str(args.ckpt_dir),
            "ckpt_weights_sha256": sha256_file(args.ckpt_dir / "weights.pt"),
            "bank_path": str(bank_path),
            "torch_version": torch.__version__,
            "n_anchors": n_anchors,
            "n_contact_base": int(c_mask.sum()),
            "n_free_space_base": int(f_mask.sum()),
            "action_dim": d_a,
            "peak_sufficiency_layer": peak_l,
            "max_full_model_DG_diff": max_dg_full,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        **{k: v for k, v in overall_res.items() if k not in ("n_anchors", "skipped")},
        "regimes": {
            "free_space": free_res,
            "contact": cont_res,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 116)
    print(f"STAGE 2 / EXT 4 — ADALN PATCHING (Push-T, N={n_anchors}, mode={mode_name}, elapsed={time.time()-t0:.1f}s)")
    print("=" * 116)
    suff_o = overall_res["single_layer_sufficiency"]
    nec_o = overall_res["single_layer_necessity"]
    s_vals = [suff_o[f"L{l}"]["metrics"][f"{eps_grid[2]:g}"]["norm_frac_of_full_median"] for l in all_layers]
    n_vals = [1.0 - nec_o[f"drop_L{l}"]["metrics"][f"{eps_grid[2]:g}"]["norm_frac_of_full_median"] for l in all_layers]
    print(f"  Overall Sufficiency @1e-2: {[round(v, 3) for v in s_vals]} (sum={sum(s_vals):.3f})")
    print(f"  Overall Necessity   @1e-2: {[round(v, 3) for v in n_vals]} (sum={sum(n_vals):.3f})")
    for lbl, rblk in [("FREE-SPACE", free_res), ("CONTACT", cont_res)]:
        if rblk.get("skipped"):
            print(f"  [{lbl}] skipped (n={rblk['n_anchors']})")
            continue
        sr = [rblk["single_layer_sufficiency"][f"L{l}"]["metrics"][f"{eps_grid[2]:g}"]["norm_frac_of_full_median"] for l in all_layers]
        print(f"  [{lbl:10s} n={rblk['n_anchors']:3d}] Sufficiency @1e-2: {[round(v, 3) for v in sr]} (sum={sum(sr):.3f})")
    print(f"\nSaved report -> {out_json}")


if __name__ == "__main__":
    main()
