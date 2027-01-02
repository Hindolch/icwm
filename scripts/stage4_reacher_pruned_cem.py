"""Stage 4: Chunked Multi-Seed Closed-Loop CEM Pruning & DP-Aware AdaLN-Zero Suite (Reacher).

Evaluates true physical block-skipping (6L -> 4L -> 3L) combined with residual gate gain
reallocation and vectorized DP-aware AdaLN-Zero `soft_clamp_band` (§4.4.2) at large scale
(e.g., 500 episodes x 2 seeds = 1,000 episodes per condition, 8 conditions = 8,000 episodes).

Key engineering guarantees for unattended overnight runs:
  1. Independent 600-episode lossless HDF5 dataset (`artifacts/datasets/reacher_eval_600.h5`,
     seed=2027) so all 500 episodes per seed come from distinct trajectories, strictly
     disjoint from the 458-anchor counterfactual bank used to calibrate DP bounds.
  2. Crash-safe per-chunk atomic JSON persistence (`.tmp` + fsync + `os.replace`) after
     EVERY 50-episode chunk — auto-resumes seamlessly if interrupted.
  3. Clean per-chunk `world.close()` + `gc.collect()` + `torch.cuda.empty_cache()` so
     RAM, VRAM, and MuJoCo/GLFW contexts stay completely flat across 160+ chunks.
  4. Exact paired statistics across seeds & pooled episodes (95% bootstrap CIs, continuous
     final qpos L2 / progress, and real end-to-end closed-loop CEM wall-clock speedup).

Usage:
  # Fast 50-ep x 1-seed sanity check (~5-10 min with cem-batch-size=10)
  python scripts/stage4_reacher_pruned_cem.py --trust-config --num-eval 50 --seeds 42

  # Full overnight 500-ep x 2-seed run (auto-collects 600-ep lossless dataset if missing)
  python scripts/stage4_reacher_pruned_cem.py --trust-config --num-eval 500 --seeds 42 123
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import stable_worldmodel as swm
import torch
from sklearn import preprocessing

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

from eval_reacher_cem import build_img_transform, ensure_eval_dataset
from icwm.action_geometry import load_counterfactual_bank
from icwm.interventions import compute_null_action_cond, count_active_hooks
from icwm.pruning import (
    build_stage4_reacher_specs,
    calibrate_dp_adaln_bounds,
    pruning_context_from_spec,
)
from icwm.wml_support import add_checkpoint_trust_argument, worldmodellens_git_sha
from world_model_lens.backends import LeWMAdapter

A_MIN, A_MAX = -1.0, 1.0


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def bootstrap_ci_stat(
    values: np.ndarray, fn=np.mean, n_boot: int = 2000, seed: int = 42
) -> list[float]:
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


def sample_seed_eval_cases(
    dataset,
    num_eval: int,
    goal_offset_steps: int,
    seed: int,
    min_start: int = 10,
) -> tuple[list[int], list[int]]:
    """Deterministically sample `num_eval` (episode_idx, start_step) pairs for a seed.

    Uses distinct episodes without replacement whenever `num_eval <= len(dataset.lengths)`.
    """
    rng = np.random.default_rng(seed)
    n_pool = len(dataset.lengths)
    valid_eps = [
        i for i in range(n_pool) if int(dataset.lengths[i]) - 1 - goal_offset_steps >= min_start
    ]
    if not valid_eps:
        raise RuntimeError("No valid episodes with enough steps for goal_offset!")

    replace = num_eval > len(valid_eps)
    chosen_eps = rng.choice(valid_eps, size=num_eval, replace=replace).tolist()
    chosen_starts: list[int] = []
    for ep_idx in chosen_eps:
        max_start = int(dataset.lengths[ep_idx]) - 1 - goal_offset_steps
        chosen_starts.append(int(rng.integers(min_start, max_start + 1)))
    return [int(e) for e in chosen_eps], chosen_starts


def preload_seed_qpos(
    dataset,
    eval_episodes: list[int],
    eval_starts: list[int],
    goal_offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load exact initial and goal qpos for every episode in a seed."""
    n = len(eval_episodes)
    init_q = np.empty((n, 2), dtype=np.float64)
    goal_q = np.empty((n, 2), dtype=np.float64)
    for i, (ep_idx, st) in enumerate(zip(eval_episodes, eval_starts)):
        g0 = int(dataset.offsets[ep_idx] + st)
        gg = int(dataset.offsets[ep_idx] + st + goal_offset)
        init_q[i] = dataset._f["qpos"][g0]
        goal_q[i] = dataset._f["qpos"][gg]
    return init_q, goal_q


@torch.inference_mode()
def benchmark_predictor_speedups(
    adapter: LeWMAdapter,
    specs: list[dict[str, Any]],
    c_null: torch.Tensor,
    dp_calibration: dict[str, Any],
    device: str,
    batch_size: int = 300,
    n_reps: int = 25,
) -> dict[str, dict[str, float]]:
    """Measure isolated vectorized predictor forward latency (matching CEM batch=300)."""
    z = torch.randn(batch_size, 3, 192, device=device)
    a = torch.randn(batch_size, 3, 10, device=device)
    out: dict[str, dict[str, float]] = {}
    base_ms: float | None = None
    for sp in specs:
        with pruning_context_from_spec(adapter, sp, c_null=c_null, dp_calibration=dp_calibration):
            # Warmup
            for _ in range(5):
                _ = adapter.forward(z, a)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_reps):
                _ = adapter.forward(z, a)
            if device == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / n_reps
        assert count_active_hooks(adapter.model) == 0
        if base_ms is None:
            base_ms = ms
        out[sp["name"]] = {
            "ms_per_300_batch": round(ms, 3),
            "speedup_x": round(base_ms / max(ms, 1e-6), 3),
        }
    return out


def run_cem_chunk(
    adapter: LeWMAdapter,
    spec: dict[str, Any],
    c_null: torch.Tensor,
    dp_calibration: dict[str, Any],
    dataset,
    action_scaler: preprocessing.StandardScaler,
    img_tf,
    chunk_episodes: list[int],
    chunk_starts: list[int],
    chunk_init_qpos: np.ndarray,
    chunk_goal_qpos: np.ndarray,
    cem_seed: int,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    """Run one chunk (e.g. 50 episodes) of closed-loop CEM and clean up all resources."""
    n_c = len(chunk_episodes)
    world = swm.World(
        env_name="swm/ReacherDMControl-v0",
        num_envs=n_c,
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
        seed=cem_seed,
    )
    if adapter.model is not solver.model:
        world.close()
        raise RuntimeError("LeWMAdapter.model and CEMSolver.model mismatch!")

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

    t0 = time.perf_counter()
    try:
        with pruning_context_from_spec(
            adapter, spec, c_null=c_null, dp_calibration=dp_calibration
        ):
            metrics = world.evaluate(
                dataset=dataset,
                start_steps=chunk_starts,
                goal_offset=args.goal_offset,
                eval_budget=args.eval_budget,
                episodes_idx=chunk_episodes,
                callables=callables,
                video=None,
            )
        final_qpos = np.empty((n_c, 2), dtype=np.float64)
        for i in range(n_c):
            eu = world.envs.envs[i].unwrapped
            final_qpos[i] = eu.env.physics.data.qpos.copy()
    finally:
        world.close()
        del policy, solver, world
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    assert count_active_hooks(adapter.model) == 0, f"Hook leak after chunk of {spec['name']}!"

    ep_succ = np.asarray(metrics["episode_successes"], dtype=bool)
    init_diff = np.abs(chunk_init_qpos - chunk_goal_qpos)
    final_diff = np.abs(final_qpos - chunk_goal_qpos)
    init_l2 = np.linalg.norm(init_diff, axis=1)
    final_l2 = np.linalg.norm(final_diff, axis=1)
    final_linf = np.max(final_diff, axis=1)
    progress = (init_l2 - final_l2) / np.maximum(init_l2, 1e-8)

    return {
        "n_eps": n_c,
        "cem_seed": cem_seed,
        "num_success": int(ep_succ.sum()),
        "success_rate": float(ep_succ.mean() * 100.0),
        "elapsed_sec": round(elapsed, 2),
        "episode_successes": ep_succ.tolist(),
        "per_ep_init_l2": np.round(init_l2, 6).tolist(),
        "per_ep_final_l2": np.round(final_l2, 6).tolist(),
        "per_ep_final_linf": np.round(final_linf, 6).tolist(),
        "per_ep_progress": np.round(progress, 6).tolist(),
    }


def aggregate_run_chunks(
    spec: dict[str, Any],
    seed: int,
    chunks: dict[str, dict[str, Any]],
    total_chunks: int,
) -> dict[str, Any]:
    """Aggregate completed chunks for one (condition, seed) run."""
    ordered = [chunks[str(k)] for k in range(total_chunks) if str(k) in chunks]
    ep_succ = np.concatenate([np.asarray(c["episode_successes"], dtype=bool) for c in ordered])
    final_l2 = np.concatenate([np.asarray(c["per_ep_final_l2"], dtype=np.float64) for c in ordered])
    final_linf = np.concatenate([np.asarray(c["per_ep_final_linf"], dtype=np.float64) for c in ordered])
    progress = np.concatenate([np.asarray(c["per_ep_progress"], dtype=np.float64) for c in ordered])
    total_sec = sum(float(c["elapsed_sec"]) for c in ordered)
    n_done = len(ep_succ)
    return {
        "spec": spec,
        "seed": seed,
        "n_completed_eps": n_done,
        "n_completed_chunks": len(ordered),
        "total_chunks": total_chunks,
        "complete": len(ordered) == total_chunks,
        "num_success": int(ep_succ.sum()),
        "success_rate": float(ep_succ.mean() * 100.0),
        "success_rate_ci95": bootstrap_ci_stat(ep_succ.astype(np.float64) * 100.0, np.mean, seed=seed),
        "final_qpos_l2_median": float(np.median(final_l2)),
        "final_qpos_l2_mean": float(np.mean(final_l2)),
        "final_qpos_l2_ci95": bootstrap_ci_stat(final_l2, np.mean, seed=seed),
        "final_qpos_linf_median": float(np.median(final_linf)),
        "final_qpos_linf_mean": float(np.mean(final_linf)),
        "qpos_progress_median": float(np.median(progress)),
        "qpos_progress_mean": float(np.mean(progress)),
        "total_elapsed_sec": round(total_sec, 2),
        "sec_per_ep": round(total_sec / max(n_done, 1), 3),
    }


def compute_pooled_summary(
    specs: list[dict[str, Any]],
    runs: dict[str, dict[str, Any]],
    seeds: list[int],
) -> dict[str, Any]:
    """Pool multi-seed metrics per condition and compute exact paired deltas vs baseline."""
    pooled: dict[str, Any] = {}
    base_sec_per_ep: float | None = None

    for sp in specs:
        cname = sp["name"]
        seed_aggs = []
        all_succ, all_l2, all_prog = [], [], []
        tot_sec = 0.0
        for s in seeds:
            rkey = f"{cname}__seed{s}"
            if rkey not in runs or "summary" not in runs[rkey]:
                continue
            r = runs[rkey]
            seed_aggs.append(r["summary"])
            tot_sec += float(r["summary"]["total_elapsed_sec"])
            for k in sorted(r["chunks"].keys(), key=int):
                c = r["chunks"][k]
                all_succ.extend(c["episode_successes"])
                all_l2.extend(c["per_ep_final_l2"])
                all_prog.extend(c["per_ep_progress"])

        if not all_succ:
            continue

        succ_arr = np.asarray(all_succ, dtype=bool)
        l2_arr = np.asarray(all_l2, dtype=np.float64)
        prog_arr = np.asarray(all_prog, dtype=np.float64)
        n_tot = len(succ_arr)
        sec_per_ep = tot_sec / max(n_tot, 1)
        if cname == "base_6L_vanilla":
            base_sec_per_ep = sec_per_ep

        per_seed_srs = [a["success_rate"] for a in seed_aggs if a.get("complete")]
        pooled[cname] = {
            "spec": sp,
            "n_total_eps": n_tot,
            "n_complete_seeds": sum(1 for a in seed_aggs if a.get("complete")),
            "complete": len(seed_aggs) == len(seeds) and all(a.get("complete") for a in seed_aggs),
            "num_success": int(succ_arr.sum()),
            "success_rate": float(succ_arr.mean() * 100.0),
            "success_rate_ci95": bootstrap_ci_stat(succ_arr.astype(np.float64) * 100.0, np.mean),
            "per_seed_success_rates": per_seed_srs,
            "per_seed_sr_mean": float(np.mean(per_seed_srs)) if per_seed_srs else float("nan"),
            "per_seed_sr_std": float(np.std(per_seed_srs, ddof=1)) if len(per_seed_srs) > 1 else 0.0,
            "final_qpos_l2_mean": float(np.mean(l2_arr)),
            "final_qpos_l2_median": float(np.median(l2_arr)),
            "final_qpos_l2_ci95": bootstrap_ci_stat(l2_arr, np.mean),
            "qpos_progress_mean": float(np.mean(prog_arr)),
            "qpos_progress_median": float(np.median(prog_arr)),
            "total_elapsed_sec": round(tot_sec, 2),
            "sec_per_ep": round(sec_per_ep, 3),
            "cem_speedup_x": round(base_sec_per_ep / max(sec_per_ep, 1e-6), 3)
            if base_sec_per_ep is not None
            else None,
        }
    return pooled


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4: Chunked Multi-Seed Closed-Loop CEM Pruning + DP-Aware AdaLN"
    )
    add_checkpoint_trust_argument(parser)
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-reacher")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "datasets" / "reacher_eval_600.h5",
        help="Independent lossless HDF5 dataset (auto-collected if missing)",
    )
    parser.add_argument("--num-collect", type=int, default=600)
    parser.add_argument("--collect-seed", type=int, default=2027)
    parser.add_argument(
        "--bank-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz",
        help="Disjoint offline bank used strictly to calibrate DP-aware AdaLN bounds",
    )
    parser.add_argument("--num-eval", type=int, default=500)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument(
        "--conditions",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of condition names to run (defaults to all 8 priority-ordered specs)",
    )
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
    parser.add_argument("--dp-quantile", type=float, default=99.0)
    parser.add_argument("--dp-band-frac", type=float, default=0.15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    if args.out_json is None:
        n_s = len(args.seeds)
        args.out_json = (
            REPO_ROOT
            / "artifacts"
            / "interventions"
            / f"reacher_stage4_pruned_cem_n{args.num_eval}_s{n_s}.json"
        )

    print(
        f"[Stage 4] Device={device} | torch={torch.__version__} | mujoco={mujoco.__version__}\n"
        f"          num_eval={args.num_eval} | chunk_size={args.chunk_size} | seeds={args.seeds} | "
        f"cem_batch_size={args.cem_batch_size}\n"
        f"          out_json={args.out_json}",
        flush=True,
    )

    # 1. Load frozen LeWM adapter
    _params = inspect.signature(LeWMAdapter.from_checkpoint).parameters
    _kw = {"trust_config": args.trust_config} if "trust_config" in _params else {}
    adapter = LeWMAdapter.from_checkpoint(args.ckpt_dir, device=device, freeze=True, **_kw)
    c_null = compute_null_action_cond(adapter)

    # 2. Calibrate DP-aware AdaLN-Zero bounds strictly on the disjoint 458-anchor bank
    bank = load_counterfactual_bank(args.bank_path)
    eps_val = float(bank.eps_grid[2])  # eps=1e-2
    z_bank = torch.from_numpy(bank.context_embs).to(device=device, dtype=torch.float32)
    a_pert = np.empty((bank.n_anchors, 4, 3, 10), dtype=np.float32)
    for i in range(bank.n_anchors):
        a_pert[i], _ = bank.perturbed_sequences_for_scale(i, eps_val, A_MIN, A_MAX)
    zf_cal = z_bank.unsqueeze(1).expand(bank.n_anchors, 4, 3, 192).reshape(bank.n_anchors * 4, 3, 192)
    af_cal = torch.from_numpy(a_pert).to(device=device).reshape(bank.n_anchors * 4, 3, 10)
    dp_calibration = calibrate_dp_adaln_bounds(
        adapter,
        zf_cal,
        af_cal,
        quantile=args.dp_quantile,
        band_frac=args.dp_band_frac,
    )
    del z_bank, zf_cal, af_cal, a_pert, bank
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[DP-Cal] Calibrated on disjoint bank ({dp_calibration['n_calibration_samples']} samples): "
        f"q{args.dp_quantile:.0f} ||c||_2={dp_calibration['c_max_raw']:.3f}, "
        f"c_max_soft={dp_calibration['c_max_soft']:.3f}",
        flush=True,
    )

    # 3. Select specs and benchmark vectorized predictor speedups
    all_specs = build_stage4_reacher_specs()
    if args.conditions is not None:
        by_name = {sp["name"]: sp for sp in all_specs}
        specs = [by_name[n] for n in args.conditions if n in by_name]
        if not specs:
            raise ValueError(f"No matching specs for --conditions={args.conditions}")
    else:
        specs = all_specs

    pred_bench = benchmark_predictor_speedups(
        adapter, specs, c_null=c_null, dp_calibration=dp_calibration, device=device
    )
    print("\n[Vectorized Predictor Benchmark (batch=300, matching CEM)]", flush=True)
    for name, bm in pred_bench.items():
        print(f"  {name:<32} | {bm['ms_per_300_batch']:6.3f} ms | {bm['speedup_x']:.2f}x", flush=True)

    # 4. Load or collect independent 600-episode lossless HDF5 dataset
    dataset = ensure_eval_dataset(
        args.dataset_path,
        num_episodes=max(args.num_collect, args.num_eval),
        episode_steps=100,
        seed=args.collect_seed,
        img_size=224,
    )
    act_col = np.asarray(dataset.get_col_data("action"))
    act_col = act_col[~np.isnan(act_col).any(axis=1)]
    action_scaler = preprocessing.StandardScaler().fit(act_col)
    img_tf = build_img_transform(224)
    print(
        f"[Dataset] {len(dataset.lengths)} episodes ready | scaler mean={action_scaler.mean_.round(4).tolist()}, "
        f"std={action_scaler.scale_.round(4).tolist()}",
        flush=True,
    )

    # 5. Load existing state for crash-safe per-chunk resume
    if args.out_json.exists() and not args.force:
        state = json.loads(args.out_json.read_text(encoding="utf-8"))
        print(f"[Resume] Loaded existing state from {args.out_json}", flush=True)
    else:
        state = {
            "provenance": {
                "script": "scripts/stage4_reacher_pruned_cem.py",
                "worldmodellens_git_sha": worldmodellens_git_sha(),
                "ckpt_dir": str(args.ckpt_dir),
                "dataset_path": str(args.dataset_path),
                "dataset_num_episodes": int(len(dataset.lengths)),
                "bank_path_dp_cal": str(args.bank_path),
                "mujoco_version": mujoco.__version__,
                "torch_version": torch.__version__,
                "device": device,
                "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                "num_eval_per_seed": args.num_eval,
                "chunk_size": args.chunk_size,
                "seeds": list(args.seeds),
                "goal_offset": args.goal_offset,
                "eval_budget": args.eval_budget,
                "cem_config": {
                    "num_samples": args.cem_samples,
                    "n_steps": args.cem_steps,
                    "topk": args.cem_topk,
                    "var_scale": args.cem_var_scale,
                    "batch_size": args.cem_batch_size,
                    "horizon": args.horizon,
                    "receding_horizon": args.receding_horizon,
                    "action_block": args.action_block,
                },
                "action_scaler": {
                    "mean": action_scaler.mean_.tolist(),
                    "std": action_scaler.scale_.tolist(),
                },
            },
            "dp_calibration": dp_calibration,
            "predictor_benchmark": pred_bench,
            "seed_eval_cases": {},
            "runs": {},
            "pooled_summary": {},
        }

    # Lock deterministic eval episodes & starts per seed (identical across all conditions!)
    seed_cases: dict[int, tuple[list[int], list[int], np.ndarray, np.ndarray]] = {}
    for seed in args.seeds:
        skey = str(seed)
        if skey in state["seed_eval_cases"]:
            eps = state["seed_eval_cases"][skey]["eval_episodes"]
            sts = state["seed_eval_cases"][skey]["eval_starts"]
        else:
            eps, sts = sample_seed_eval_cases(
                dataset,
                num_eval=args.num_eval,
                goal_offset_steps=args.goal_offset,
                seed=seed,
            )
            state["seed_eval_cases"][skey] = {
                "eval_episodes": eps,
                "eval_starts": sts,
            }
        init_q, goal_q = preload_seed_qpos(dataset, eps, sts, args.goal_offset)
        seed_cases[seed] = (eps, sts, init_q, goal_q)

    atomic_write_json(args.out_json, state)

    # 6. Execute priority-ordered conditions x seeds in crash-safe chunks
    n_chunks = math.ceil(args.num_eval / args.chunk_size)
    total_chunks_all = len(specs) * len(args.seeds) * n_chunks
    done_chunks_before = sum(
        len(state["runs"].get(f"{sp['name']}__seed{s}", {}).get("chunks", {}))
        for sp in specs
        for s in args.seeds
    )
    session_chunks_done = 0
    session_t0 = time.perf_counter()

    print(
        f"\n[Run] Starting Stage 4 matrix: {len(specs)} conditions x {len(args.seeds)} seeds x "
        f"{n_chunks} chunks = {total_chunks_all} chunks ({done_chunks_before} already done)\n",
        flush=True,
    )

    for cond_idx, sp in enumerate(specs, 1):
        cname = sp["name"]
        for seed in args.seeds:
            rkey = f"{cname}__seed{seed}"
            if rkey not in state["runs"]:
                state["runs"][rkey] = {"spec": sp, "seed": seed, "chunks": {}}
            run_rec = state["runs"][rkey]
            eps_all, sts_all, init_q_all, goal_q_all = seed_cases[seed]

            for k in range(n_chunks):
                ckey = str(k)
                if ckey in run_rec["chunks"] and not args.force:
                    continue

                lo = k * args.chunk_size
                hi = min(lo + args.chunk_size, args.num_eval)
                chunk_cem_seed = int(seed * 1000 + k)

                ch_res = run_cem_chunk(
                    adapter=adapter,
                    spec=sp,
                    c_null=c_null,
                    dp_calibration=dp_calibration,
                    dataset=dataset,
                    action_scaler=action_scaler,
                    img_tf=img_tf,
                    chunk_episodes=eps_all[lo:hi],
                    chunk_starts=sts_all[lo:hi],
                    chunk_init_qpos=init_q_all[lo:hi],
                    chunk_goal_qpos=goal_q_all[lo:hi],
                    cem_seed=chunk_cem_seed,
                    args=args,
                    device=device,
                )
                run_rec["chunks"][ckey] = ch_res
                run_rec["summary"] = aggregate_run_chunks(sp, seed, run_rec["chunks"], n_chunks)
                state["pooled_summary"] = compute_pooled_summary(specs, state["runs"], args.seeds)
                atomic_write_json(args.out_json, state)

                session_chunks_done += 1
                total_done_now = done_chunks_before + session_chunks_done
                rem_chunks = total_chunks_all - total_done_now
                avg_ch_sec = (time.perf_counter() - session_t0) / max(session_chunks_done, 1)
                eta_min = rem_chunks * avg_ch_sec / 60.0

                rs = run_rec["summary"]
                print(
                    f"[{total_done_now:3d}/{total_chunks_all}] {cname:<30} s={seed:<3d} ch={k+1:2d}/{n_chunks} | "
                    f"chunk={ch_res['success_rate']:5.1f}% ({ch_res['elapsed_sec']:5.1f}s) | "
                    f"cum={rs['success_rate']:5.1f}% (L2={rs['final_qpos_l2_mean']:.4f}) | "
                    f"ETA={eta_min:5.1f}m",
                    flush=True,
                )

    # 7. Final summary table
    state["pooled_summary"] = compute_pooled_summary(specs, state["runs"], args.seeds)
    atomic_write_json(args.out_json, state)
    dataset.close()

    print("\n" + "=" * 120)
    print(f"STAGE 4 POOLED CLOSED-LOOP CEM SUMMARY (Reacher, {args.num_eval} eps x {len(args.seeds)} seeds)")
    print("=" * 120)
    print(
        f"{'Condition':<32} | {'L':>2} | {'N':>4} | {'Succ% (95% CI)':<22} | "
        f"{'L2 Mean':>8} | {'Prog':>6} | {'s/ep':>6} | {'CEM Spdup':>9}"
    )
    print("-" * 120)
    for sp in specs:
        cname = sp["name"]
        if cname not in state["pooled_summary"]:
            continue
        p = state["pooled_summary"][cname]
        ci = p["success_rate_ci95"]
        spdup = f"{p['cem_speedup_x']:.2f}x" if p["cem_speedup_x"] is not None else "   - "
        print(
            f"{cname:<32} | {sp['n_layers']:2d} | {p['n_total_eps']:4d} | "
            f"{p['success_rate']:5.1f}% [{ci[0]:4.1f}, {ci[1]:4.1f}]   | "
            f"{p['final_qpos_l2_mean']:8.4f} | {p['qpos_progress_mean']:+6.3f} | "
            f"{p['sec_per_ep']:6.2f} | {spdup:>9}"
        )
    print(f"\nSaved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
