"""Stage 1 / Extension 4: Causal AdaLN Action-Path Patching & Non-Oracle Gain Steering on Reacher.

Runs layer-selective AdaLN action-path patching across all 6 predictor blocks on all 458
Reacher anchors and eps in {1e-3, 3e-3, 1e-2}:
  - Full model ([0..5]) sanity check (bit-exact with bank.J_mod_emb)
  - Single-layer sufficiency: patch_layers = [l] for l in 0..5
  - Single-layer necessity (leave-one-out): patch_layers = {0..5} \ {l} for l in 0..5
  - Cumulative prefix: patch_layers = {0..k} for k in 0..5
  - Cumulative suffix: patch_layers = {k..5} for k in 0..5
  - Single-layer AdaLN gate ablation (gate_msa=gate_mlp=0 at layer l)
  - Non-oracle calibration-split AdaLN gate scaling (eta tuned on 50% train episodes,
    evaluated strictly on disjoint 50% held-out test episodes) for held-out WAPE!

Outputs:
  - D:\ICWM\artifacts\patching\reacher_adaln_patch.json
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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


def compute_patched_jacobians(
    adapter: LeWMAdapter,
    z_ctx_all: np.ndarray,  # (N, 3, 192)
    a_base_all: np.ndarray,  # (N, 3, 10)
    a_pert_all: np.ndarray,  # (N, 12, 3, 10)
    h_vecs: np.ndarray,  # (3, 2)
    patch_layers: list[int],
    gate_scales: dict[int, float] | None = None,
    batch_anchors: int = 32,
    device: str = "cuda",
) -> np.ndarray:
    """Compute patched output Jacobians J_patched of shape (E=3, N, 192, 2)."""
    n_anchors = z_ctx_all.shape[0]
    n_eps = h_vecs.shape[0]
    d_a = h_vecs.shape[1]
    d_emb = z_ctx_all.shape[-1]
    n_pert = a_pert_all.shape[1]  # 12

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
            z_flat,
            ab_flat,
            ap_flat,
            patch_layers=patch_layers,
            gate_scales=gate_scales,
        )
        arr = pred[:, -1, :].reshape(bsz, n_pert, d_emb).double().cpu().numpy()
        for e_idx in range(n_eps):
            sub = arr[:, 4 * e_idx : 4 * (e_idx + 1), :]
            for dim_i in range(d_a):
                J_out[e_idx, start:end, :, dim_i] = (
                    sub[:, 2 * dim_i, :] - sub[:, 2 * dim_i + 1, :]
                ) / (2.0 * h_vecs[e_idx, dim_i])

    return J_out


def summarize_patched(
    J_patched: np.ndarray,  # (E, N, 192, 2)
    J_env: np.ndarray,  # (E, N, 192, 2)
    J_full: np.ndarray,  # (E, N, 192, 2)
    U_all: np.ndarray,  # (E, N, 8, 2)
    r_centered: np.ndarray,  # (E, N, 8)
    episode_ids: np.ndarray,
    eps_grid: np.ndarray,
    mask: np.ndarray | None = None,
    n_boot: int = 2000,
) -> dict:
    """Summarize patched Jacobians across scales with episode-cluster bootstrap CIs."""
    if mask is None:
        mask = np.ones(J_patched.shape[1], dtype=bool)
    ep_sub = episode_ids[mask]
    out = {}
    for e_idx, eps in enumerate(eps_grid):
        Jp = J_patched[e_idx, mask]
        Je = J_env[e_idx, mask]
        Jf = J_full[e_idx, mask]
        U = U_all[e_idx, mask]
        rc = r_centered[e_idx, mask]
        n = Jp.shape[0]

        dgs = np.empty(n)
        ths = np.empty(n)
        kappas = np.empty(n)
        gains = np.empty(n)
        cos_s = np.empty(n)
        c1_s = np.empty(n)
        c2_s = np.empty(n)
        cos_f = np.empty(n)
        norm_frac = np.empty(n)
        wape_raw = np.empty(n)
        wape_ora = np.empty(n)

        for i in range(n):
            m = compute_gram_metrics(Je[i], Jp[i])
            dgs[i] = m["D_G"]
            ths[i] = m["theta1_deg"]
            kappas[i] = m["kappa_model"]
            gains[i] = m["gain_ratio"]
            cos_s[i] = m["cos_signed"]
            c1_s[i] = m["c_k_signed"][0]
            c2_s[i] = m["c_k_signed"][1]

            mf = compute_gram_metrics(Jf[i], Jp[i])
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
        c1_m, c1_lo, c1_hi = episode_cluster_bootstrap_ci(c1_s, ep_sub, n_boot, 42)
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
            "c2_signed_median": float(np.median(c2_s)),
            "cos_signed_vs_full_median": float(np.median(cos_f)),
            "wape_raw_pct": wr_m,
            "wape_raw_ci95_pct": [wr_lo, wr_hi],
            "wape_oracle_pct": wo_m,
            "wape_oracle_ci95_pct": [wo_lo, wo_hi],
        }
    return out


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 / Extension 4: AdaLN action-path patching")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-reacher")
    parser.add_argument(
        "--bank", type=Path, default=REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz"
    )
    parser.add_argument(
        "--out-json", type=Path, default=REPO_ROOT / "artifacts" / "patching" / "reacher_adaln_patch.json"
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

    adapter = LeWMAdapter.from_checkpoint(args.ckpt_dir, device=device, freeze=True, trust_config=args.trust_config)
    n_layers = adapter.num_predictor_layers  # 6
    all_layers = list(range(n_layers))

    print(f"[Ext4] device={device} | N={n_anchors} | n_predictor_layers={n_layers}")
    t0 = time.time()

    # Prepare base & perturbed action sequences for all anchors
    h_vecs = np.stack([bank.h_vec(float(e), A_MIN, A_MAX) for e in eps_grid], axis=0)
    a_base_all = np.empty((n_anchors, 3, 5 * d_a), dtype=np.float32)
    a_pert_all = np.empty((n_anchors, n_eps * 2 * d_a, 3, 5 * d_a), dtype=np.float32)
    U_all = np.empty((n_eps, n_anchors, bank.v_heldout.shape[1], d_a), dtype=np.float64)

    for idx in range(n_anchors):
        a_base_all[idx] = bank.normalized_base_sequence(idx)
        for e_idx, eps in enumerate(eps_grid):
            p_seqs, _ = bank.perturbed_sequences_for_scale(idx, float(eps), A_MIN, A_MAX)
            a_pert_all[idx, 4 * e_idx : 4 * (e_idx + 1)] = p_seqs
            U_all[e_idx, idx] = bank.heldout_u_matrix(idx, float(eps), A_MIN, A_MAX)

    # 1. Full model baseline sanity check
    J_full = compute_patched_jacobians(
        adapter, bank.context_embs, a_base_all, a_pert_all, h_vecs, patch_layers=all_layers,
        batch_anchors=args.batch_anchors, device=device,
    )
    max_dg_full = max(
        compute_gram_metrics(bank.J_mod_emb[0, i], J_full[0, i])["D_G"] for i in range(n_anchors)
    )
    print(f"  Full-model sanity check max_DG_diff={max_dg_full:.2e}")
    assert max_dg_full < 1e-4

    results: dict[str, dict] = {
        "full_model": {
            "patch_layers": all_layers,
            "metrics": summarize_patched(
                J_full, bank.J_env_emb, J_full, U_all, bank.r_emb_centered, bank.episode_ids, eps_grid
            ),
        }
    }

    # 2. Single-layer sufficiency ([l])
    sufficiency = {}
    for l in all_layers:
        Jp = compute_patched_jacobians(
            adapter, bank.context_embs, a_base_all, a_pert_all, h_vecs, patch_layers=[l],
            batch_anchors=args.batch_anchors, device=device,
        )
        sufficiency[f"L{l}"] = {
            "patch_layers": [l],
            "metrics": summarize_patched(
                Jp, bank.J_env_emb, J_full, U_all, bank.r_emb_centered, bank.episode_ids, eps_grid
            ),
        }
    results["single_layer_sufficiency"] = sufficiency

    # 3. Single-layer necessity (leave-one-out: {0..5} \ {l})
    necessity = {}
    for l in all_layers:
        keep = [j for j in all_layers if j != l]
        Jp = compute_patched_jacobians(
            adapter, bank.context_embs, a_base_all, a_pert_all, h_vecs, patch_layers=keep,
            batch_anchors=args.batch_anchors, device=device,
        )
        necessity[f"drop_L{l}"] = {
            "patch_layers": keep,
            "metrics": summarize_patched(
                Jp, bank.J_env_emb, J_full, U_all, bank.r_emb_centered, bank.episode_ids, eps_grid
            ),
        }
    results["single_layer_necessity"] = necessity

    # 4. Cumulative prefix ({0..k})
    prefix = {}
    for k in all_layers:
        layers = list(range(k + 1))
        Jp = compute_patched_jacobians(
            adapter, bank.context_embs, a_base_all, a_pert_all, h_vecs, patch_layers=layers,
            batch_anchors=args.batch_anchors, device=device,
        )
        prefix[f"0..{k}"] = {
            "patch_layers": layers,
            "metrics": summarize_patched(
                Jp, bank.J_env_emb, J_full, U_all, bank.r_emb_centered, bank.episode_ids, eps_grid
            ),
        }
    results["cumulative_prefix"] = prefix

    # 5. Cumulative suffix ({k..5})
    suffix = {}
    for k in all_layers:
        layers = list(range(k, n_layers))
        Jp = compute_patched_jacobians(
            adapter, bank.context_embs, a_base_all, a_pert_all, h_vecs, patch_layers=layers,
            batch_anchors=args.batch_anchors, device=device,
        )
        suffix[f"{k}..5"] = {
            "patch_layers": layers,
            "metrics": summarize_patched(
                Jp, bank.J_env_emb, J_full, U_all, bank.r_emb_centered, bank.episode_ids, eps_grid
            ),
        }
    results["cumulative_suffix"] = suffix

    # 6. Single-layer AdaLN gate ablation (gate_msa = gate_mlp = 0, direct offline preview of CEM)
    gate_ablation = {}
    for l in all_layers:
        Jp = compute_patched_jacobians(
            adapter, bank.context_embs, a_base_all, a_pert_all, h_vecs,
            patch_layers=all_layers,
            gate_scales={l: 0.0},
            batch_anchors=args.batch_anchors, device=device,
        )
        gate_ablation[f"ablate_gate_L{l}"] = {
            "ablate_layer": l,
            "metrics": summarize_patched(
                Jp, bank.J_env_emb, J_full, U_all, bank.r_emb_centered, bank.episode_ids, eps_grid
            ),
        }
    results["single_layer_gate_ablation"] = gate_ablation

    # 7. Non-oracle calibration-split AdaLN gate steering (50/50 disjoint episodes)
    # Identify peak sufficiency layer by norm_frac at eps=1e-2, test scaling peak layer vs all layers
    train_mask, test_mask = split_episodes_train_test(bank.episode_ids, train_frac=0.5, seed=42)
    peak_l = max(
        all_layers,
        key=lambda l: sufficiency[f"L{l}"]["metrics"]["0.01"]["norm_frac_of_full_median"],
    )
    eta_grid = [0.8, 0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5]
    steering_eval = {}

    for mode_name, target_layers in [
        (f"peak_layer_L{peak_l}", [peak_l]),
        ("all_layers", all_layers),
    ]:
        best_eta_1e3, best_tr_wape_1e3 = 1.0, float("inf")
        best_eta_1e2, best_tr_wape_1e2 = 1.0, float("inf")
        sweep_log = []
        J_by_eta = {}

        for eta in eta_grid:
            gscales = {l: eta for l in target_layers}
            Jp = compute_patched_jacobians(
                adapter, bank.context_embs, a_base_all, a_pert_all, h_vecs,
                patch_layers=all_layers,
                gate_scales=gscales,
                batch_anchors=args.batch_anchors, device=device,
            )
            J_by_eta[eta] = Jp
            tr_w13 = float(
                np.median(
                    [
                        compute_wape(Jp[0, i].T @ Jp[0, i], U_all[0, i], bank.r_emb_centered[0, i])
                        for i in np.where(train_mask)[0]
                    ]
                )
                * 100.0
            )
            tr_w12 = float(
                np.median(
                    [
                        compute_wape(Jp[2, i].T @ Jp[2, i], U_all[2, i], bank.r_emb_centered[2, i])
                        for i in np.where(train_mask)[0]
                    ]
                )
                * 100.0
            )
            sweep_log.append({"eta": eta, "train_wape_1e3_pct": tr_w13, "train_wape_1e2_pct": tr_w12})
            if tr_w13 < best_tr_wape_1e3:
                best_tr_wape_1e3, best_eta_1e3 = tr_w13, eta
            if tr_w12 < best_tr_wape_1e2:
                best_tr_wape_1e2, best_eta_1e2 = tr_w12, eta

        steering_eval[mode_name] = {
            "target_layers": target_layers,
            "best_eta_by_train_1e3": best_eta_1e3,
            "best_eta_by_train_1e2": best_eta_1e2,
            "sweep_train": sweep_log,
            "test_baseline_eta_1.0": summarize_patched(
                J_by_eta[1.0], bank.J_env_emb, J_full, U_all, bank.r_emb_centered,
                bank.episode_ids, eps_grid, mask=test_mask,
            ),
            "test_at_best_eta_1e3": summarize_patched(
                J_by_eta[best_eta_1e3], bank.J_env_emb, J_full, U_all, bank.r_emb_centered,
                bank.episode_ids, eps_grid, mask=test_mask,
            ),
            "test_at_best_eta_1e2": summarize_patched(
                J_by_eta[best_eta_1e2], bank.J_env_emb, J_full, U_all, bank.r_emb_centered,
                bank.episode_ids, eps_grid, mask=test_mask,
            ),
        }
    results["non_oracle_adaln_steering"] = steering_eval

    report = {
        "provenance": {
            "script": "scripts/stage1_adaln_patching.py",
            "worldmodellens_git_sha": worldmodellens_git_sha(),
            "ckpt_dir": str(args.ckpt_dir),
            "ckpt_weights_sha256": file_sha256(args.ckpt_dir / "weights.pt"),
            "bank_path": str(args.bank),
            "torch_version": torch.__version__,
            "n_anchors": n_anchors,
            "peak_sufficiency_layer": peak_l,
            "max_full_model_DG_diff": max_dg_full,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        **results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Pretty console summary
    print("\n" + "=" * 116)
    print(f"EXTENSION 4 — ADALN ACTION-PATH PATCHING (Reacher, N={n_anchors}, elapsed={time.time()-t0:.1f}s)")
    print("=" * 116)
    for eps_key in ["0.001", "0.01"]:
        fm = results["full_model"]["metrics"][eps_key]
        print(
            f"\n[eps={eps_key}] FULL MODEL: D_G={fm['D_G_median']:.4f}, th1={fm['theta1_median_deg']:.2f}deg, "
            f"Gain={fm['gain_ratio_median']:.3f}, cos_sgn={fm['cos_signed_median']:+.4f}, "
            f"c1={fm['c1_signed_median']:+.4f}, WAPE={fm['wape_raw_pct']:.2f}%"
        )

        def _print_table(title: str, mapping: dict) -> None:
            print(f"\n  {title} (eps={eps_key}):")
            print(
                f"  {'Config':<16} | {'D_G':>7} | {'th1':>6} | {'Gain':>6} | {'||J||/f':>7} | "
                f"{'cos_sgn':>7} | {'c1_sgn':>7} | {'cos_ful':>7} | {'WAPE%':>6} | {'Ora%':>6}"
            )
            for k, v in mapping.items():
                m = v["metrics"][eps_key]
                print(
                    f"  {k:<16} | {m['D_G_median']:7.4f} | {m['theta1_median_deg']:6.2f} | "
                    f"{m['gain_ratio_median']:6.3f} | {m['norm_frac_of_full_median']:7.3f} | "
                    f"{m['cos_signed_median']:+7.4f} | {m['c1_signed_median']:+7.4f} | "
                    f"{m['cos_signed_vs_full_median']:+7.4f} | {m['wape_raw_pct']:6.2f} | {m['wape_oracle_pct']:6.2f}"
                )

        _print_table("Single-Layer SUFFICIENCY (action only into L_i)", sufficiency)
        _print_table("Single-Layer NECESSITY (clamp L_i action to 0)", necessity)
        _print_table("Cumulative PREFIX (0..k)", prefix)
        _print_table("Cumulative SUFFIX (k..5)", suffix)
        _print_table("Single-Layer GATE ABLATION (gate=0 at L_i)", gate_ablation)

    print("\n--- Non-Oracle Calibration-Split AdaLN Gate Steering (Test 50% Episodes) ---")
    for mode_name, se in steering_eval.items():
        b13 = se["test_baseline_eta_1.0"]["0.001"]
        s13 = se["test_at_best_eta_1e3"]["0.001"]
        b12 = se["test_baseline_eta_1.0"]["0.01"]
        s12 = se["test_at_best_eta_1e2"]["0.01"]
        print(
            f"  {mode_name:<16} | 1e-3 (eta={se['best_eta_by_train_1e3']}): "
            f"WAPE {b13['wape_raw_pct']:.2f}% -> {s13['wape_raw_pct']:.2f}% (Gain {b13['gain_ratio_median']:.3f} -> {s13['gain_ratio_median']:.3f}, D_G {b13['D_G_median']:.4f} -> {s13['D_G_median']:.4f})"
        )
        print(
            f"  {mode_name:<16} | 1e-2 (eta={se['best_eta_by_train_1e2']}): "
            f"WAPE {b12['wape_raw_pct']:.2f}% -> {s12['wape_raw_pct']:.2f}% (Gain {b12['gain_ratio_median']:.3f} -> {s12['gain_ratio_median']:.3f}, D_G {b12['D_G_median']:.4f} -> {s12['D_G_median']:.4f})"
        )

    print(f"\nSaved report -> {args.out_json}")


if __name__ == "__main__":
    main()
