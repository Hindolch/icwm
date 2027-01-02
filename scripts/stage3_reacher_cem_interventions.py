"""Stage 3: Closed-Loop CEM Causal Dissociation & Dose-Response Suite on DMC Reacher.

Directly tests two core mechanistic questions on frozen LeWM (swm/ReacherDMControl-v0):
  1. Do the predictor layers most important for offline action sensitivity (Extension 4)
     also matter most for closed-loop CEM planning performance across all 6 layers L0..L5?
  2. Are those layers important specifically because they process actions (`action_clamp`:
     c_l(a) <- c_l(0), keeping state computation intact) or because they perform general
     state computation (`block_ablate`: gate_msa=gate_mlp=0, removing the full block)?
  3. How sensitive is closed-loop planning to intervention strength (action-path
     interpolation lambda in [0, 1.5] and AdaLN gate scaling eta in [0.5, 1.5])?

Includes:
  - Fast (<10s) Open-Loop & Offline-Jacobian Manipulation Check proving `action_clamp`
    leaves neutral (zero-action) state propagation bit-exact (0.0 MSE drift) while
    `block_ablate` perturbs general state propagation.
  - Crash-safe incremental JSON saving after every condition (auto-resumes by default).
  - Exact continuous Reacher metrics (`final_qpos_l2`, `final_qpos_linf`, `qpos_progress`)
    alongside binary `qpos_match` success rate on the exact 50 locked baseline episodes.

Usage:
  # Fast manipulation check + 5-episode CEM smoke test (~45s)
  python scripts/stage3_reacher_cem_interventions.py --trust-config --suite smoke --num-eval 5

  # Full 50-episode 6-layer single-layer dissociation sweep (13 runs, ~65 min)
  python scripts/stage3_reacher_cem_interventions.py --trust-config --suite single_layers --num-eval 50

  # Matched pairs (peak {L3,L4} vs low {L0,L5}, top-3 vs bot-3) + dose-response
  python scripts/stage3_reacher_cem_interventions.py --trust-config --suite pairs --num-eval 50
  python scripts/stage3_reacher_cem_interventions.py --trust-config --suite dose_response --num-eval 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from sklearn import preprocessing
from torchvision import tv_tensors

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

from eval_reacher_cem import (
    build_img_transform,
    ensure_eval_dataset,
    resolve_eval_cases,
)
from icwm.action_geometry import (
    compute_gram_metrics,
    compute_spearman_corr,
    compute_wape,
    load_counterfactual_bank,
)
from icwm.interventions import (
    adaln_intervention_from_spec,
    build_standard_reacher_specs,
    compute_null_action_cond,
    count_active_hooks,
    make_intervention_spec,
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


def bootstrap_ci_stat(values: np.ndarray, fn=np.mean, n_boot: int = 2000, seed: int = 42) -> list[float]:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < 2:
        val = float(fn(v)) if n == 1 else float("nan")
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    stats = np.array([fn(v[row]) for row in idx], dtype=np.float64)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


@torch.inference_mode()
def run_manipulation_check(
    adapter: LeWMAdapter,
    dataset,
    action_scaler: preprocessing.StandardScaler,
    img_tf,
    bank_path: Path | None,
    c_null: torch.Tensor,
    device: str,
    num_episodes: int = 20,
) -> dict[str, Any]:
    """Verify action_clamp vs block_ablate dissociation on open-loop rollouts & 458-anchor bank.

    Measures:
      1. Neutral-action rollout drift (`neutral_drift_1step`, `neutral_drift_5step`):
         MSE between intervened and baseline rollouts when input action is neutral (`0.0`).
         For `action_clamp`, this MUST be `0.0` (general state computation preserved bit-for-bit);
         for `block_ablate`, this is `> 0` (general state computation damaged).
      2. Real-trajectory open-loop MSE (`true_mse_1step`, `true_mse_5step`) on `num_episodes`.
      3. Offline counterfactual Jacobian metrics (`norm_frac`, `D_G`, `cos_signed`, `WAPE`)
         at eps=1e-2 across the 458-anchor Reacher bank (if present).
    """
    t0 = time.time()
    # Pre-encode real trajectory embeddings & action blocks from the lossless eval HDF5
    n_ep = min(num_episodes, len(dataset.lengths))
    z_hist_list = []  # (n_ep, 3, 192) at steps 0, 5, 10
    z_future_list = []  # (n_ep, 5, 192) at steps 15, 20, 25, 30, 35
    a_true_list = []  # (n_ep, 7, 10) blocks for 0..4, 5..9, 10..14, ..., 30..34

    for ep_idx in range(n_ep):
        ep = dataset.load_episode(ep_idx)
        px = ep["pixels"]
        px_t = px if isinstance(px, torch.Tensor) else torch.from_numpy(np.asarray(px))
        if px_t.ndim == 4 and px_t.shape[-1] == 3:
            px_t = px_t.permute(0, 3, 1, 2)
        acts = ep["action"]
        acts_np = acts.numpy() if isinstance(acts, torch.Tensor) else np.asarray(acts)
        if len(px_t) < 36 or len(acts_np) < 35:
            continue

        # Steps 0, 5, 10, 15, 20, 25, 30, 35 -> 8 frames
        frames = torch.stack([img_tf(tv_tensors.Image(px_t[k])) for k in range(0, 36, 5)]).to(device)
        z_8, _ = adapter.encode(frames)  # (8, 192)
        a_norm = action_scaler.transform(acts_np[:35]).reshape(7, 10)
        z_hist_list.append(z_8[:3])
        z_future_list.append(z_8[3:])
        a_true_list.append(torch.from_numpy(a_norm).to(device=device, dtype=torch.float32))

    z_hist = torch.stack(z_hist_list, dim=0)  # (N, 3, 192)
    z_future = torch.stack(z_future_list, dim=0)  # (N, 5, 192)
    a_true = torch.stack(a_true_list, dim=0)  # (N, 7, 10)
    a_zero = torch.zeros_like(a_true)

    def _rollout_5(a_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 5 autoregressive steps starting from z_hist (steps 0, 5, 10) with action blocks 0..6
        z_win = list(z_hist.unbind(dim=1))  # 3 tensors (N, 192)
        preds = []
        for step in range(5):
            z_in = torch.stack(z_win[-3:], dim=1)  # (N, 3, 192)
            a_in = a_seq[:, step : step + 3, :]  # (N, 3, 10)
            p = adapter.forward(z_in, a_in)[:, -1, :]
            preds.append(p)
            z_win.append(p)
        pred_5 = torch.stack(preds, dim=1)  # (N, 5, 192)
        return pred_5[:, 0], pred_5

    base_zero_1, base_zero_5 = _rollout_5(a_zero)

    # Optional offline 458-anchor Jacobian evaluation at eps=1e-2
    bank = load_counterfactual_bank(bank_path) if (bank_path is not None and bank_path.exists()) else None
    if bank is not None:
        eps_idx = 2  # eps = 1e-2
        eps_val = float(bank.eps_grid[eps_idx])
        h_v = bank.h_vec(eps_val, A_MIN, A_MAX)
        n_anc = bank.n_anchors
        z_bank = torch.from_numpy(bank.context_embs).to(device=device, dtype=torch.float32)  # (N, 3, 192)
        a_pert = np.empty((n_anc, 4, 3, 10), dtype=np.float32)
        U_bank = np.empty((n_anc, bank.v_heldout.shape[1], 2), dtype=np.float64)
        for i in range(n_anc):
            a_pert[i], _ = bank.perturbed_sequences_for_scale(i, eps_val, A_MIN, A_MAX)
            U_bank[i] = bank.heldout_u_matrix(i, eps_val, A_MIN, A_MAX)
        a_pert_t = torch.from_numpy(a_pert).to(device=device)  # (N, 4, 3, 10)

    def _eval_offline_bank() -> dict[str, float]:
        if bank is None:
            return {}
        n_anc = bank.n_anchors
        J_out = np.empty((n_anc, 192, 2), dtype=np.float64)
        bsz = 64
        for s in range(0, n_anc, bsz):
            e = min(s + bsz, n_anc)
            b = e - s
            zf = z_bank[s:e].unsqueeze(1).expand(b, 4, 3, 192).reshape(b * 4, 3, 192)
            af = a_pert_t[s:e].reshape(b * 4, 3, 10)
            p = adapter.forward(zf, af)[:, -1, :].reshape(b, 4, 192).double().cpu().numpy()
            J_out[s:e, :, 0] = (p[:, 0, :] - p[:, 1, :]) / (2.0 * h_v[0])
            J_out[s:e, :, 1] = (p[:, 2, :] - p[:, 3, :]) / (2.0 * h_v[1])

        dgs, gains, nfracs, coss, wapes = [], [], [], [], []
        for i in range(n_anc):
            Je = bank.J_env_emb[eps_idx, i]
            Jf = bank.J_mod_emb[eps_idx, i]
            Jp = J_out[i]
            tr_p = float(np.trace(Jp.T @ Jp))
            nfracs.append(float(np.linalg.norm(Jp, "fro") / (np.linalg.norm(Jf, "fro") + 1e-30)))
            if tr_p > 1e-20:
                m = compute_gram_metrics(Je, Jp)
                dgs.append(m["D_G"])
                gains.append(m["gain_ratio"])
                coss.append(m["cos_signed"])
                wapes.append(compute_wape(Jp.T @ Jp, U_bank[i], bank.r_emb_centered[eps_idx, i]) * 100.0)
            else:
                dgs.append(float("nan"))
                gains.append(0.0)
                coss.append(float("nan"))
                wapes.append(100.0)
        return {
            "norm_frac_median": float(np.nanmedian(nfracs)),
            "gain_ratio_median": float(np.nanmedian(gains)),
            "D_G_1e2_median": float(np.nanmedian(dgs)),
            "cos_signed_1e2_median": float(np.nanmedian(coss)),
            "wape_1e2_pct_median": float(np.nanmedian(wapes)),
        }

    # Check baseline + all 6 single layers + peak/low pairs
    specs = [
        make_intervention_spec("baseline", "baseline", [], group="baseline"),
        *[make_intervention_spec(f"action_clamp_L{l}", "action_clamp", [l], 0.0, "single_action_clamp") for l in range(6)],
        *[make_intervention_spec(f"block_ablate_L{l}", "block_ablate", [l], 0.0, "single_block_ablate") for l in range(6)],
        make_intervention_spec("action_clamp_peak_L3_L4", "action_clamp", [3, 4], 0.0, "pair_action_clamp"),
        make_intervention_spec("action_clamp_low_L0_L5", "action_clamp", [0, 5], 0.0, "pair_action_clamp"),
        make_intervention_spec("block_ablate_peak_L3_L4", "block_ablate", [3, 4], 0.0, "pair_block_ablate"),
        make_intervention_spec("block_ablate_low_L0_L5", "block_ablate", [0, 5], 0.0, "pair_block_ablate"),
        make_intervention_spec("action_clamp_all", "action_clamp", list(range(6)), 0.0, "all_action_clamp"),
    ]

    rows: dict[str, dict[str, Any]] = {}
    for sp in specs:
        with adaln_intervention_from_spec(adapter, sp, c_null=c_null):
            z1, z5 = _rollout_5(a_zero)
            t1, t5 = _rollout_5(a_true)
            off = _eval_offline_bank()
        assert count_active_hooks(adapter.model) == 0, f"Hook leak after {sp['name']}"
        rows[sp["name"]] = {
            "spec": sp,
            "neutral_drift_1step_mse": float(F.mse_loss(z1, base_zero_1).item()),
            "neutral_drift_5step_mse": float(F.mse_loss(z5, base_zero_5).item()),
            "true_act_1step_mse": float(F.mse_loss(t1, z_future[:, 0]).item()),
            "true_act_5step_mse": float(F.mse_loss(t5, z_future).item()),
            "offline_1e2": off,
        }

    print("\n" + "=" * 116)
    print(f"STAGE 3 MANIPULATION CHECK (N_ep={len(z_hist_list)}, bank={bank.n_anchors if bank else 0}, {time.time()-t0:.1f}s)")
    print("=" * 116)
    print(
        f"{'Condition':<26} | {'Neut1 MSE':>10} | {'Neut5 MSE':>10} | {'True1 MSE':>10} | "
        f"{'True5 MSE':>10} | {'||J||/f':>7} | {'WAPE1e-2%':>9}"
    )
    print("-" * 116)
    for name, r in rows.items():
        off = r["offline_1e2"]
        nf = off.get("norm_frac_median", float("nan"))
        wp = off.get("wape_1e2_pct_median", float("nan"))
        print(
            f"{name:<26} | {r['neutral_drift_1step_mse']:10.2e} | {r['neutral_drift_5step_mse']:10.2e} | "
            f"{r['true_act_1step_mse']:10.5f} | {r['true_act_5step_mse']:10.5f} | {nf:7.3f} | {wp:9.2f}"
        )

    return {
        "num_episodes": len(z_hist_list),
        "bank_anchors": bank.n_anchors if bank else 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "conditions": rows,
    }


def evaluate_cem_condition(
    adapter: LeWMAdapter,
    spec: dict[str, Any],
    c_null: torch.Tensor,
    dataset,
    action_scaler: preprocessing.StandardScaler,
    img_tf,
    eval_episodes: list[int],
    eval_starts: list[int],
    init_qpos_arr: np.ndarray,
    goal_qpos_arr: np.ndarray,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    """Run one locked closed-loop CEM evaluation under an active AdaLN intervention spec."""
    num_eval = len(eval_episodes)
    world = swm.World(
        env_name="swm/ReacherDMControl-v0",
        num_envs=num_eval,
        max_episode_steps=2 * args.eval_budget,
        image_shape=(224, 224),
        task="qpos_match",
    )

    plan_config = swm.PlanConfig(
        horizon=args.horizon,
        receding_horizon=args.receding_horizon,
        action_block=args.action_block,
    )
    solver = swm.solver.CEMSolver(
        model=adapter.model,
        batch_size=args.cem_batch_size,
        num_samples=args.cem_samples,
        var_scale=args.cem_var_scale,
        n_steps=args.cem_steps,
        topk=args.cem_topk,
        device=device,
        seed=args.seed,
    )
    if adapter.model is not solver.model:
        world.close()
        raise RuntimeError("LeWMAdapter.model and CEMSolver.model do not reference the same module!")

    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=plan_config,
        process={"action": action_scaler},
        transform={"pixels": img_tf, "goal": img_tf},
    )
    world.set_policy(policy)

    callables = [
        {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
        {"method": "set_target_qpos", "args": {"target_qpos": {"value": "goal_qpos"}}},
    ]

    t0 = time.time()
    try:
        with adaln_intervention_from_spec(adapter, spec, c_null=c_null):
            metrics = world.evaluate(
                dataset=dataset,
                start_steps=eval_starts,
                goal_offset=args.goal_offset,
                eval_budget=args.eval_budget,
                episodes_idx=eval_episodes,
                callables=callables,
                video=None,
            )
        # Read exact final qpos from every frozen env (reset_mode='wait' preserves final states!)
        final_qpos = np.empty((num_eval, 2), dtype=np.float64)
        for i in range(num_eval):
            eu = world.envs.envs[i].unwrapped
            final_qpos[i] = eu.env.physics.data.qpos.copy()
    finally:
        world.close()

    elapsed = time.time() - t0
    assert count_active_hooks(adapter.model) == 0, f"Hook leak after CEM condition {spec['name']}!"

    ep_succ = np.asarray(metrics["episode_successes"], dtype=bool)
    n_succ = int(ep_succ.sum())
    success_rate = float(metrics["success_rate"])

    init_diff = np.abs(init_qpos_arr - goal_qpos_arr)
    final_diff = np.abs(final_qpos - goal_qpos_arr)
    init_l2 = np.linalg.norm(init_diff, axis=1)
    final_l2 = np.linalg.norm(final_diff, axis=1)
    final_linf = np.max(final_diff, axis=1)
    progress = (init_l2 - final_l2) / np.maximum(init_l2, 1e-8)

    # Sanity check: qpos_match threshold is 0.05 rad
    # Note: terminated envs froze at the step where max(diff) < 0.05
    return {
        "spec": spec,
        "num_eval": num_eval,
        "success_rate": success_rate,
        "success_rate_ci95": bootstrap_ci_stat(ep_succ.astype(np.float64) * 100.0, np.mean),
        "num_success": n_succ,
        "episode_successes": ep_succ.tolist(),
        "final_qpos_l2_median": float(np.median(final_l2)),
        "final_qpos_l2_mean": float(np.mean(final_l2)),
        "final_qpos_l2_ci95": bootstrap_ci_stat(final_l2, np.median),
        "final_qpos_linf_median": float(np.median(final_linf)),
        "final_qpos_linf_mean": float(np.mean(final_linf)),
        "qpos_progress_median": float(np.median(progress)),
        "qpos_progress_mean": float(np.mean(progress)),
        "qpos_progress_ci95": bootstrap_ci_stat(progress, np.median),
        "per_ep_init_l2": np.round(init_l2, 6).tolist(),
        "per_ep_final_l2": np.round(final_l2, 6).tolist(),
        "per_ep_final_linf": np.round(final_linf, 6).tolist(),
        "per_ep_progress": np.round(progress, 6).tolist(),
        "elapsed_sec": round(elapsed, 2),
    }


def compute_offline_online_correlations(
    results: dict[str, dict[str, Any]],
    patch_json_path: Path,
) -> dict[str, Any]:
    """Compute 6-layer correlation between offline action sensitivity and closed-loop planning drop."""
    if not patch_json_path.exists():
        return {}
    needed_ac = [f"action_clamp_L{l}" for l in range(6)]
    needed_ba = [f"block_ablate_L{l}" for l in range(6)]
    if "baseline" not in results:
        return {}
    if not (all(k in results for k in needed_ac) and all(k in results for k in needed_ba)):
        return {}

    patch = json.loads(patch_json_path.read_text(encoding="utf-8"))
    off_suff = np.array(
        [patch["single_layer_sufficiency"][f"L{l}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for l in range(6)]
    )
    off_nec = np.array(
        [1.0 - patch["single_layer_necessity"][f"drop_L{l}"]["metrics"]["0.01"]["norm_frac_of_full_median"] for l in range(6)]
    )

    base_sr = results["baseline"]["success_rate"]
    base_l2 = results["baseline"]["final_qpos_l2_mean"]

    ac_sr_drop = np.array([base_sr - results[f"action_clamp_L{l}"]["success_rate"] for l in range(6)])
    ba_sr_drop = np.array([base_sr - results[f"block_ablate_L{l}"]["success_rate"] for l in range(6)])
    ac_l2_inc = np.array([results[f"action_clamp_L{l}"]["final_qpos_l2_mean"] - base_l2 for l in range(6)])
    ba_l2_inc = np.array([results[f"block_ablate_L{l}"]["final_qpos_l2_mean"] - base_l2 for l in range(6)])

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        a = a - a.mean()
        b = b - b.mean()
        d = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / d) if d > 1e-30 else float("nan")

    return {
        "layers": list(range(6)),
        "offline_sufficiency": off_suff.tolist(),
        "offline_necessity_loss": off_nec.tolist(),
        "action_clamp_sr_drop_pct": ac_sr_drop.tolist(),
        "block_ablate_sr_drop_pct": ba_sr_drop.tolist(),
        "general_compute_residual_sr_drop_pct": (ba_sr_drop - ac_sr_drop).tolist(),
        "action_clamp_qpos_l2_inc": ac_l2_inc.tolist(),
        "block_ablate_qpos_l2_inc": ba_l2_inc.tolist(),
        "general_compute_residual_qpos_l2_inc": (ba_l2_inc - ac_l2_inc).tolist(),
        "corr_offline_nec_vs_action_clamp_sr_drop": {
            "spearman": compute_spearman_corr(off_nec, ac_sr_drop),
            "pearson": _pearson(off_nec, ac_sr_drop),
        },
        "corr_offline_nec_vs_action_clamp_qpos_l2": {
            "spearman": compute_spearman_corr(off_nec, ac_l2_inc),
            "pearson": _pearson(off_nec, ac_l2_inc),
        },
        "corr_offline_nec_vs_block_ablate_sr_drop": {
            "spearman": compute_spearman_corr(off_nec, ba_sr_drop),
            "pearson": _pearson(off_nec, ba_sr_drop),
        },
        "corr_offline_nec_vs_block_ablate_qpos_l2": {
            "spearman": compute_spearman_corr(off_nec, ba_l2_inc),
            "pearson": _pearson(off_nec, ba_l2_inc),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Closed-Loop Reacher CEM Causal Interventions")
    add_checkpoint_trust_argument(parser)
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-reacher")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "datasets" / "reacher_random_eval.h5",
    )
    parser.add_argument(
        "--eval-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "reacher_cem_eval_50_lossless.json",
        help="Baseline CEM JSON locking exact eval_episodes and eval_starts",
    )
    parser.add_argument(
        "--bank-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz",
    )
    parser.add_argument(
        "--patch-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "patching" / "reacher_adaln_patch.json",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="smoke",
        choices=["smoke", "single_layers", "pairs", "dose_core", "dose_response", "all"],
    )
    parser.add_argument("--manipulation-check-only", action="store_true")
    parser.add_argument("--skip-manipulation-check", action="store_true")
    parser.add_argument("--num-eval", type=int, default=50)
    parser.add_argument("--goal-offset", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--receding-horizon", type=int, default=5)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--cem-samples", type=int, default=300)
    parser.add_argument("--cem-steps", type=int, default=30)
    parser.add_argument("--cem-topk", type=int, default=30)
    parser.add_argument("--cem-var-scale", type=float, default=1.0)
    parser.add_argument("--cem-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--force", action="store_true", help="Re-run even if condition exists in out-json")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    if args.out_json is None:
        fname = (
            "smoke_reacher_cem_interventions.json"
            if args.suite == "smoke"
            else "reacher_cem_interventions_n50.json"
        )
        args.out_json = REPO_ROOT / "artifacts" / "interventions" / fname

    print(
        f"[Stage3:Reacher] suite={args.suite} | num_eval={args.num_eval} | device={device} | "
        f"torch={torch.__version__} | mujoco={mujoco.__version__}"
    )

    import inspect
    _from_ckpt_params = inspect.signature(LeWMAdapter.from_checkpoint).parameters
    _ckpt_kwargs = {"trust_config": args.trust_config} if "trust_config" in _from_ckpt_params else {}
    adapter = LeWMAdapter.from_checkpoint(args.ckpt_dir, device=device, freeze=True, **_ckpt_kwargs)
    c_null = compute_null_action_cond(adapter)

    dataset = ensure_eval_dataset(
        args.dataset_path, num_episodes=max(60, args.num_eval), episode_steps=100, seed=args.eval_seed
    )
    act_col = np.asarray(dataset.get_col_data("action"))
    act_col = act_col[~np.isnan(act_col).any(axis=1)]
    action_scaler = preprocessing.StandardScaler().fit(act_col)
    img_tf = build_img_transform(224)

    eval_json = args.eval_json if (args.eval_json is not None and args.eval_json.exists()) else None
    eval_episodes, eval_starts = resolve_eval_cases(
        dataset,
        num_eval=args.num_eval,
        goal_offset_steps=args.goal_offset,
        eval_seed=args.eval_seed,
        eval_json=eval_json,
    )

    # Pre-extract init & goal qpos for exact continuous error metrics
    init_qpos_arr = np.empty((len(eval_episodes), 2), dtype=np.float64)
    goal_qpos_arr = np.empty((len(eval_episodes), 2), dtype=np.float64)
    ep_cache: dict[int, np.ndarray] = {}
    for i, (ep_i, st_i) in enumerate(zip(eval_episodes, eval_starts)):
        if ep_i not in ep_cache:
            ep_cache[ep_i] = np.asarray(dataset.load_episode(ep_i)["qpos"], dtype=np.float64)
        init_qpos_arr[i] = ep_cache[ep_i][st_i]
        goal_qpos_arr[i] = ep_cache[ep_i][st_i + args.goal_offset]

    # Load existing report for crash-safe incremental resume
    if args.out_json.exists():
        report = json.loads(args.out_json.read_text(encoding="utf-8"))
    else:
        report = {"conditions": {}}

    report["provenance"] = {
        "script": "scripts/stage3_reacher_cem_interventions.py",
        "env": "swm/ReacherDMControl-v0",
        "task": "qpos_match",
        "worldmodellens_git_sha": worldmodellens_git_sha(),
        "ckpt_dir": str(args.ckpt_dir),
        "ckpt_weights_sha256": file_sha256(args.ckpt_dir / "weights.pt"),
        "dataset_path": str(args.dataset_path),
        "eval_json": str(eval_json) if eval_json else None,
        "mujoco_version": mujoco.__version__,
        "torch_version": torch.__version__,
        "num_eval": args.num_eval,
        "goal_offset": args.goal_offset,
        "eval_budget": args.eval_budget,
        "cem_config": {
            "horizon": args.horizon,
            "receding_horizon": args.receding_horizon,
            "action_block": args.action_block,
            "num_samples": args.cem_samples,
            "n_steps": args.cem_steps,
            "topk": args.cem_topk,
            "var_scale": args.cem_var_scale,
            "batch_size": args.cem_batch_size,
            "seed": args.seed,
        },
        "eval_episodes": eval_episodes,
        "eval_starts": eval_starts,
    }

    # 1. Fast Open-Loop & Offline Manipulation Check
    if (not args.skip_manipulation_check) and (
        args.force or "manipulation_check" not in report or args.manipulation_check_only
    ):
        report["manipulation_check"] = run_manipulation_check(
            adapter=adapter,
            dataset=dataset,
            action_scaler=action_scaler,
            img_tf=img_tf,
            bank_path=args.bank_path,
            c_null=c_null,
            device=device,
            num_episodes=20,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.manipulation_check_only:
        print(f"\n[Done] Manipulation check saved -> {args.out_json}")
        return

    # 2. Closed-Loop CEM Intervention Runs (crash-safe save after every condition)
    specs = build_standard_reacher_specs(args.suite)
    t_all = time.time()
    for idx, spec in enumerate(specs):
        name = spec["name"]
        if (not args.force) and (name in report["conditions"]) and (
            report["conditions"][name].get("num_eval") == args.num_eval
        ):
            r = report["conditions"][name]
            print(
                f"  [{idx + 1:2d}/{len(specs)}] SKIP (cached) {name:<30} | "
                f"SR={r['success_rate']:5.1f}% ({r['num_success']}/{r['num_eval']}) | "
                f"qpos_L2={r['final_qpos_l2_mean']:.4f}"
            )
            continue

        print(f"  [{idx + 1:2d}/{len(specs)}] RUN  {name:<30} ({spec['kind']} layers={spec['layers']})...")
        res = evaluate_cem_condition(
            adapter=adapter,
            spec=spec,
            c_null=c_null,
            dataset=dataset,
            action_scaler=action_scaler,
            img_tf=img_tf,
            eval_episodes=eval_episodes,
            eval_starts=eval_starts,
            init_qpos_arr=init_qpos_arr,
            goal_qpos_arr=goal_qpos_arr,
            args=args,
            device=device,
        )
        report["conditions"][name] = res
        report["offline_online_correlations"] = compute_offline_online_correlations(
            report["conditions"], args.patch_json
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"           DONE {name:<30} | SR={res['success_rate']:5.1f}% "
            f"({res['num_success']}/{res['num_eval']}) | qpos_L2={res['final_qpos_l2_mean']:.4f} "
            f"(med={res['final_qpos_l2_median']:.4f}) | prog={res['qpos_progress_mean']:.3f} | "
            f"{res['elapsed_sec']:.1f}s"
        )

    # Summary Table
    print("\n" + "=" * 108)
    print(f"STAGE 3 REACHER CEM SUMMARY ({args.suite}, N={args.num_eval}, total={time.time()-t_all:.1f}s)")
    print("=" * 108)
    print(
        f"{'Condition':<32} | {'Success%':>8} | {'Hits':>7} | {'Mean L2':>8} | {'Med L2':>8} | {'Med Linf':>8} | {'Prog':>6}"
    )
    print("-" * 108)
    for sp in specs:
        r = report["conditions"][sp["name"]]
        print(
            f"{sp['name']:<32} | {r['success_rate']:7.1f}% | {r['num_success']:3d}/{r['num_eval']:<3d} | "
            f"{r['final_qpos_l2_mean']:8.4f} | {r['final_qpos_l2_median']:8.4f} | "
            f"{r['final_qpos_linf_median']:8.4f} | {r['qpos_progress_mean']:6.3f}"
        )

    corrs = report.get("offline_online_correlations") or {}
    if corrs:
        print("\n--- 6-Layer Offline Action Sensitivity vs. Closed-Loop CEM Drop ---")
        for k in (
            "corr_offline_nec_vs_action_clamp_sr_drop",
            "corr_offline_nec_vs_action_clamp_qpos_l2",
            "corr_offline_nec_vs_block_ablate_sr_drop",
            "corr_offline_nec_vs_block_ablate_qpos_l2",
        ):
            print(f"  {k:<46}: Spearman={corrs[k]['spearman']:+.3f}, Pearson={corrs[k]['pearson']:+.3f}")

    print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
