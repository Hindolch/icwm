"""Evaluate frozen LeWM native CEM planning on Push-T (swm/PushT-v1).

Includes:
  - Visual parity check: dataset stored RGB frames vs. live `_set_state` renders
    (both pixel MAE and LeWM encoder `emb MSE`, comparing `with_target=True` vs `False`).
  - Open-loop 1-step & 5-step forward rollout MSE sanity checks (true/zero/neg/copy).
  - Chunked evaluation (`--chunk-size`, default 20) so 50-episode CEM completes cleanly.
  - Modes: --smoke (2 eps, 20x3 CEM), --quick (10 eps, 100x10 CEM), full (50 eps, 300x30 CEM).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pymunk
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from sklearn import preprocessing
from torchvision import tv_tensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_reacher_cem import (
    LosslessHDF5Dataset,
    LosslessHDF5Writer,
    build_img_transform,
    load_lewm_checkpoint,
    resolve_eval_cases,
)

PUSHT_ACTION_DIM = 2
PUSHT_BLOCK_LEN = 5
PUSHT_BLOCK_DIM = PUSHT_ACTION_DIM * PUSHT_BLOCK_LEN  # 10


class PushTLosslessHDF5Dataset(LosslessHDF5Dataset):
    """LosslessHDF5Dataset skipping nested HDF5 Groups."""

    def __init__(self, path: Path, frameskip: int = 1, num_steps: int = 1):
        self.path = Path(path)
        self._f = h5py.File(str(self.path), "r")
        lengths = self._f["ep_len"][:]
        offsets = self._f["ep_offset"][:]
        self._keys = [
            k
            for k in self._f.keys()
            if k not in ("ep_len", "ep_offset") and isinstance(self._f[k], h5py.Dataset)
        ]
        swm.data.Dataset.__init__(
            self, lengths=lengths, offsets=offsets, frameskip=frameskip, num_steps=num_steps
        )


def ensure_pusht_dataset(
    dataset_path: Path,
    num_episodes: int = 60,
    episode_steps: int = 100,
    seed: int = 42,
    img_size: int = 224,
    force_fallback: bool = False,
) -> PushTLosslessHDF5Dataset:
    if dataset_path.exists() and not force_fallback:
        print(f"[Dataset] Loading existing HDF5 dataset: {dataset_path}")
        return PushTLosslessHDF5Dataset(dataset_path)

    tag = "[Smoke]" if force_fallback else "[Dataset] WARNING:"
    print(
        f"{tag} Collecting {num_episodes} fallback random-policy Push-T episodes "
        f"(len={episode_steps + 1}) -> {dataset_path}"
    )
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset_path.exists():
        dataset_path.unlink()
    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        image_shape=(img_size, img_size),
        max_episode_steps=episode_steps,
    )
    for e in world.envs.envs:
        e.unwrapped.with_target = True
    world.set_policy(swm.policy.RandomPolicy(seed=seed))
    t0 = time.time()
    world.collect(writer=LosslessHDF5Writer(dataset_path), episodes=num_episodes, seed=seed)
    world.close()
    print(f"[Dataset] Fallback collection finished in {time.time() - t0:.1f}s")
    return PushTLosslessHDF5Dataset(dataset_path)


def infer_pusht_callables() -> list[dict]:
    """Callables for `swm/PushT-v1` (private `_set_state` / `_set_goal_state`)."""
    callables = [
        {"method": "_set_state", "args": {"state": {"value": "state"}}},
        {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
    ]
    print(f"[Eval] Push-T callables: {callables}")
    return callables


def run_pusht_visual_parity_check(
    model: torch.nn.Module,
    dataset: PushTLosslessHDF5Dataset,
    img_tf,
    device: str,
    num_frames: int = 5,
) -> dict[str, float]:
    """Compare stored dataset RGB frames against live `_set_state` renders.

    Checks both `with_target=True` (expected training format) and `with_target=False`.
    """
    print(f"\n[Parity] Checking dataset-frame vs. live Push-T render on {num_frames} frames...")
    pix_key = "pixels" if "pixels" in dataset.column_names else "front_pixels"
    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=300,
    )
    env = world.envs.envs[0]
    eu = env.unwrapped

    res: dict[str, float] = {}
    for wt in (True, False):
        maes, ems = [], []
        for ep_idx in range(min(num_frames, len(dataset.lengths))):
            ep = dataset.load_episode(ep_idx)
            px = ep[pix_key]
            px_t = px if isinstance(px, torch.Tensor) else torch.from_numpy(np.asarray(px))
            if px_t.ndim == 4 and px_t.shape[1] == 3:
                ds_im = px_t[0].permute(1, 2, 0).numpy().astype(np.uint8)
            else:
                ds_im = px_t[0].numpy().astype(np.uint8)
            st0 = ep["state"][0]
            st0_np = st0.numpy() if isinstance(st0, torch.Tensor) else np.asarray(st0)

            env.reset(seed=0)
            eu.with_target = wt
            eu.block.velocity = (0.0, 0.0)
            eu.block.angular_velocity = 0.0
            eu._set_state(st0_np.astype(np.float64))
            live_im = np.asarray(eu.render(), dtype=np.uint8).copy()

            mae = float(np.abs(ds_im.astype(np.float32) - live_im.astype(np.float32)).mean())
            maes.append(mae)

            pair = torch.stack(
                [
                    img_tf(tv_tensors.Image(ds_im.copy().transpose(2, 0, 1))),
                    img_tf(tv_tensors.Image(live_im.copy().transpose(2, 0, 1))),
                ]
            ).unsqueeze(1).to(device)
            with torch.inference_mode():
                z = model.encode({"pixels": pair})["emb"][:, 0]
            ems.append(float(F.mse_loss(z[0], z[1]).item()))

        tag = "with_target_true" if wt else "with_target_false"
        res[f"{tag}_pix_mae"] = float(np.mean(maes))
        res[f"{tag}_emb_mse"] = float(np.mean(ems))
        print(
            f"[Parity] {tag:18s}: pix MAE={res[f'{tag}_pix_mae']:.3f}/255 | "
            f"emb MSE={res[f'{tag}_emb_mse']:.6f}"
        )

    world.close()
    return res


def run_pusht_forward_rollout_check(
    model: torch.nn.Module,
    dataset: PushTLosslessHDF5Dataset,
    action_scaler: preprocessing.StandardScaler,
    img_tf,
    device: str,
    num_checks: int = 5,
    enforce_better_than_copy: bool = True,
) -> dict[str, float]:
    """Verify open-loop 1-step & 5-step rollouts and 2-D action-block shapes on Push-T."""
    print(f"\n[Check] Running open-loop forward rollout sanity check on {num_checks} Push-T episodes...")
    mse_1step_true, mse_1step_zero, mse_1step_neg, mse_1step_copy = [], [], [], []
    mse_5step_true, mse_5step_zero, mse_5step_copy = [], [], []
    emb_means, emb_stds = [], []

    pix_key = "pixels" if "pixels" in dataset.column_names else "front_pixels"

    for ep_idx in range(min(num_checks, len(dataset.lengths))):
        ep = dataset.load_episode(ep_idx)
        px = ep[pix_key]
        px_t = px if isinstance(px, torch.Tensor) else torch.from_numpy(np.asarray(px))
        if px_t.ndim == 4 and px_t.shape[-1] == 3:
            px_t = px_t.permute(0, 3, 1, 2)

        acts = ep["action"]
        acts_np = acts.numpy() if isinstance(acts, torch.Tensor) else np.asarray(acts)
        assert px_t.shape[0] >= 26, f"Episode {ep_idx} too short: {px_t.shape[0]}"
        assert acts_np.shape[-1] == PUSHT_ACTION_DIM, f"Expected 2D Push-T actions, got {acts_np.shape}"
        assert not np.isnan(acts_np[:25]).any(), f"Unexpected NaN in episode {ep_idx} actions[:25]"

        key_px = torch.stack([img_tf(tv_tensors.Image(px_t[i])) for i in range(0, 26, 5)])
        with torch.inference_mode():
            z = model.encode({"pixels": key_px.unsqueeze(0).to(device)})["emb"]
        emb_means.append(z.mean().item())
        emb_stds.append(z.std().item())

        a_norm = action_scaler.transform(acts_np[:25])
        a_blocks = torch.from_numpy(a_norm.reshape(1, 5, PUSHT_BLOCK_DIM)).float().to(device)

        with torch.inference_mode():
            pred_true = model.predict(z[:, :3], model.action_encoder(a_blocks[:, :3]))
            pred_zero = model.predict(z[:, :3], model.action_encoder(torch.zeros_like(a_blocks[:, :3])))
            pred_neg = model.predict(z[:, :3], model.action_encoder(-a_blocks[:, :3]))
            tgt = z[:, 1:4]
            mse_1step_true.append(F.mse_loss(pred_true, tgt).item())
            mse_1step_zero.append(F.mse_loss(pred_zero, tgt).item())
            mse_1step_neg.append(F.mse_loss(pred_neg, tgt).item())
            mse_1step_copy.append(F.mse_loss(z[:, :3], tgt).item())

            info_true = {"pixels": key_px[0:1].unsqueeze(0).unsqueeze(0).to(device)}
            out_true = model.rollout(info_true, a_blocks.unsqueeze(1))["predicted_emb"]
            out_zero = model.rollout(info_true, torch.zeros_like(a_blocks).unsqueeze(1))["predicted_emb"]
            assert out_true.shape == (1, 1, 6, 192), f"Unexpected rollout shape {out_true.shape}"
            mse_5step_true.append(F.mse_loss(out_true[0, 0, -1], z[0, -1]).item())
            mse_5step_zero.append(F.mse_loss(out_zero[0, 0, -1], z[0, -1]).item())
            mse_5step_copy.append(F.mse_loss(z[0, 0], z[0, -1]).item())

    summary = {
        "emb_mean": float(np.mean(emb_means)),
        "emb_std": float(np.mean(emb_stds)),
        "mse_1step_true": float(np.mean(mse_1step_true)),
        "mse_1step_zero": float(np.mean(mse_1step_zero)),
        "mse_1step_neg": float(np.mean(mse_1step_neg)),
        "mse_1step_copy": float(np.mean(mse_1step_copy)),
        "mse_5step_true": float(np.mean(mse_5step_true)),
        "mse_5step_zero": float(np.mean(mse_5step_zero)),
        "mse_5step_copy": float(np.mean(mse_5step_copy)),
    }
    print(
        f"[Check] Embeddings: mean={summary['emb_mean']:+.4f}, std={summary['emb_std']:.4f}\n"
        f"[Check] 1-step (5-act) MSE: true={summary['mse_1step_true']:.4f} "
        f"| zero={summary['mse_1step_zero']:.4f} | neg={summary['mse_1step_neg']:.4f} "
        f"| copy={summary['mse_1step_copy']:.4f}\n"
        f"[Check] 5-step (25-act) rollout MSE: true={summary['mse_5step_true']:.4f} "
        f"| zero={summary['mse_5step_zero']:.4f} | copy={summary['mse_5step_copy']:.4f}"
    )
    if enforce_better_than_copy:
        assert summary["mse_1step_true"] < summary["mse_1step_copy"], (
            "1-step true-action MSE is worse than copy baseline! Check Push-T rendering/preprocessing."
        )
    return summary


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Native LeWM CEM evaluation on Push-T")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-pusht")
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--stats-json", type=Path, default=None)
    parser.add_argument("--num-eval", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=20, help="Max simultaneous envs per CEM chunk")
    parser.add_argument("--num-collect", type=int, default=60)
    parser.add_argument("--goal-offset", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--receding-horizon", type=int, default=5)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--cem-samples", type=int, default=None)
    parser.add_argument("--cem-steps", type=int, default=None)
    parser.add_argument("--cem-topk", type=int, default=None)
    parser.add_argument("--cem-var-scale", type=float, default=1.0)
    parser.add_argument("--cem-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=None, help="Seed for sampling eval cases (defaults to --seed)")
    parser.add_argument("--eval-json", type=Path, default=None, help="Existing *_cem_eval.json to lock eval_episodes/eval_starts")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--save-video", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    mode_name = "smoke" if args.smoke else ("quick" if args.quick else "full")
    if args.smoke:
        dataset_path = args.dataset_path or (REPO_ROOT / "artifacts" / "datasets" / "smoke_pusht_random.h5")
        num_eval = args.num_eval or 2
        num_collect = 4
        ep_steps = 40
        eval_budget = args.eval_budget or 10
        cem_samples = args.cem_samples or 20
        cem_steps = args.cem_steps or 3
        cem_topk = args.cem_topk or 5
        num_checks = 2
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "smoke_pusht_cem_eval.json")
    elif args.quick:
        dataset_path = args.dataset_path or (REPO_ROOT / "artifacts" / "datasets" / "pusht_expert_eval100.h5")
        num_eval = args.num_eval or 10
        num_collect = 20
        ep_steps = 100
        eval_budget = args.eval_budget or 25
        cem_samples = args.cem_samples or 100
        cem_steps = args.cem_steps or 10
        cem_topk = args.cem_topk or 15
        num_checks = 3
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "quick_pusht_cem_eval.json")
    else:
        dataset_path = args.dataset_path or (REPO_ROOT / "artifacts" / "datasets" / "pusht_expert_eval100.h5")
        if args.num_eval is not None:
            num_eval = args.num_eval
        elif args.eval_json is not None:
            num_eval = len(json.loads(args.eval_json.read_text(encoding="utf-8"))["eval_episodes"])
        else:
            num_eval = 50
        num_collect = max(args.num_collect, num_eval)
        ep_steps = 100
        eval_budget = args.eval_budget or 50
        cem_samples = args.cem_samples or 300
        cem_steps = args.cem_steps or 30
        cem_topk = args.cem_topk or 30
        num_checks = 5
        out_json = args.out_json or (REPO_ROOT / "artifacts" / "pusht_cem_eval.json")

    eval_seed = args.eval_seed if args.eval_seed is not None else args.seed
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )
    print(f"[Setup:{mode_name}] Device: {device} | torch={torch.__version__} | pymunk={pymunk.version}")

    model = load_lewm_checkpoint(args.ckpt_dir, device=device)
    print(f"[Model] Loaded {args.ckpt_dir} strictly ({sum(p.numel() for p in model.parameters()):,} params)")

    dataset = ensure_pusht_dataset(
        dataset_path,
        num_episodes=num_collect,
        episode_steps=ep_steps,
        seed=eval_seed,
        img_size=224,
        force_fallback=(args.smoke and not dataset_path.exists()),
    )

    action_scaler = preprocessing.StandardScaler()
    default_stats = REPO_ROOT / "artifacts" / "datasets" / "pusht_action_stats.json"
    stats_path = args.stats_json or (default_stats if (not args.smoke and default_stats.exists()) else None)
    if stats_path is not None and stats_path.exists():
        st = json.loads(stats_path.read_text(encoding="utf-8"))
        mean = np.asarray(st["action_mean"], dtype=np.float64)
        std = np.asarray(st["action_std"], dtype=np.float64)
        action_scaler.mean_ = mean
        action_scaler.scale_ = std
        action_scaler.var_ = std ** 2
        action_scaler.n_features_in_ = int(mean.shape[0])
        action_scaler.n_samples_seen_ = int(st.get("n_valid_action_steps", 0))
        print(
            f"[Stats] Loaded full-dataset StandardScaler from {stats_path}: "
            f"mean={mean.round(5).tolist()}, std={std.round(5).tolist()}"
        )
    else:
        act_col = np.asarray(dataset.get_col_data("action"))
        act_col = act_col[~np.isnan(act_col).any(axis=1)]
        action_scaler.fit(act_col)
        print(
            f"[Stats] Fitted action StandardScaler on {len(act_col)} steps: "
            f"mean={action_scaler.mean_.round(5).tolist()}, std={action_scaler.scale_.round(5).tolist()}"
        )

    img_tf = build_img_transform(224)

    visual_parity = run_pusht_visual_parity_check(
        model=model,
        dataset=dataset,
        img_tf=img_tf,
        device=device,
        num_frames=min(5, len(dataset.lengths)),
    )
    rollout_check = run_pusht_forward_rollout_check(
        model=model,
        dataset=dataset,
        action_scaler=action_scaler,
        img_tf=img_tf,
        device=device,
        num_checks=num_checks,
        enforce_better_than_copy=(not args.smoke),
    )

    if not args.smoke and visual_parity["with_target_true_emb_mse"] >= rollout_check["mse_1step_true"]:
        print(
            f"[WARN] Dataset-vs-live emb MSE ({visual_parity['with_target_true_emb_mse']:.4f}) "
            f">= 1-step MSE ({rollout_check['mse_1step_true']:.4f})! Double-check render flags."
        )

    eval_episodes, eval_starts = resolve_eval_cases(
        dataset,
        num_eval=num_eval,
        goal_offset_steps=args.goal_offset,
        eval_seed=eval_seed,
        eval_json=args.eval_json,
    )
    chunk_size = max(1, min(args.chunk_size, num_eval))
    n_chunks = (num_eval + chunk_size - 1) // chunk_size
    callables = infer_pusht_callables()

    print(
        f"\n[Eval:{mode_name}] Running native CEM on {num_eval} Push-T episodes "
        f"in {n_chunks} chunk(s) of <= {chunk_size}..."
    )

    all_succ: list[bool] = []
    t0 = time.time()
    for c_idx in range(n_chunks):
        s0 = c_idx * chunk_size
        s1 = min(s0 + chunk_size, num_eval)
        c_eps = eval_episodes[s0:s1]
        c_starts = eval_starts[s0:s1]
        n_c = len(c_eps)

        world = swm.World(
            env_name="swm/PushT-v1",
            num_envs=n_c,
            max_episode_steps=2 * eval_budget,
            image_shape=(224, 224),
        )
        for e in world.envs.envs:
            e.unwrapped.with_target = True

        plan_config = swm.PlanConfig(
            horizon=args.horizon,
            receding_horizon=args.receding_horizon,
            action_block=args.action_block,
        )
        solver = swm.solver.CEMSolver(
            model=model,
            batch_size=args.cem_batch_size,
            num_samples=cem_samples,
            var_scale=args.cem_var_scale,
            n_steps=cem_steps,
            topk=cem_topk,
            device=device,
            seed=args.seed + c_idx,
        )
        policy = swm.policy.WorldModelPolicy(
            solver=solver,
            config=plan_config,
            process={"action": action_scaler},
            transform={"pixels": img_tf, "goal": img_tf},
        )
        world.set_policy(policy)

        video_dir = (
            out_json.parent / f"{mode_name}_pusht_cem_videos" / f"chunk_{c_idx}"
            if args.save_video
            else None
        )
        tc0 = time.time()
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=c_starts,
            goal_offset=args.goal_offset,
            eval_budget=eval_budget,
            episodes_idx=c_eps,
            callables=callables,
            video=video_dir,
        )
        world.close()

        ep_succ_c = np.asarray(metrics["episode_successes"], dtype=bool)
        all_succ.extend(ep_succ_c.tolist())
        print(
            f"  [Chunk {c_idx + 1}/{n_chunks}] {int(ep_succ_c.sum())}/{n_c} "
            f"({float(metrics['success_rate']):.1f}%) in {time.time() - tc0:.1f}s"
        )

    elapsed = time.time() - t0
    ep_succ = np.asarray(all_succ, dtype=bool)
    n_succ = int(ep_succ.sum())
    success_rate = float(n_succ / num_eval * 100.0)
    print(
        f"\n================ PUSHT CEM RESULTS ({mode_name}) ================\n"
        f"Success rate: {success_rate:.2f}% ({n_succ}/{num_eval})\n"
        f"Eval time:    {elapsed:.2f}s ({elapsed / num_eval:.2f}s/ep)\n"
        f"================================================================="
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "mode": mode_name,
        "env": "swm/PushT-v1",
        "pymunk_version": pymunk.version,
        "torch_version": torch.__version__,
        "device": device,
        "ckpt_dir": str(args.ckpt_dir),
        "dataset_path": str(dataset_path),
        "stats_json": str(stats_path) if stats_path is not None else None,
        "num_eval": num_eval,
        "chunk_size": chunk_size,
        "eval_seed": eval_seed,
        "eval_json": str(args.eval_json) if args.eval_json is not None else None,
        "goal_offset": args.goal_offset,
        "eval_budget": eval_budget,
        "cem_config": {
            "num_samples": cem_samples,
            "n_steps": cem_steps,
            "topk": cem_topk,
            "var_scale": args.cem_var_scale,
            "batch_size": args.cem_batch_size,
            "seed": args.seed,
        },
        "action_scaler": {
            "mean": action_scaler.mean_.tolist(),
            "std": action_scaler.scale_.tolist(),
        },
        "visual_parity": visual_parity,
        "rollout_check": rollout_check,
        "success_rate": success_rate,
        "num_success": n_succ,
        "episode_successes": ep_succ.tolist(),
        "eval_episodes": eval_episodes,
        "eval_starts": eval_starts,
        "eval_time_sec": elapsed,
    }
    out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[Saved] {out_json}")


if __name__ == "__main__":
    main()