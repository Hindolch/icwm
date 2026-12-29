"""Reproduce frozen LeWM native CEM planning on DMC Reacher (swm/ReacherDMControl-v0).

Mirrors `le-wm/eval.py` + `le-wm/config/eval/reacher.yaml` + `le-wm/config/eval/solver/cem.yaml`
using `stable_worldmodel`'s native `World.evaluate(...)`, `WorldModelPolicy`, and `CEMSolver`.

Also runs pre-flight verification checks:
  1. Strict checkpoint loading with transformers v4->v5 ViT key remapping.
  2. Open-loop 1-step & 5-step forward rollout MSE vs zero/negated/copy baselines.
  3. Zero preprocessing / action-shape mismatch assertions.
  4. Native CEM planning over 10-50 Reacher episodes (qpos_match, threshold=0.05 rad).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from sklearn import preprocessing
from torchvision import tv_tensors
from torchvision.transforms import v2 as transforms


class LosslessHDF5Writer:
    """Single-threaded lossless HDF5 writer compatible with `World.collect(writer=...)`."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f: h5py.File | None = None
        self._global_ptr = 0

    def __enter__(self):
        self._f = h5py.File(str(self.path), "w")
        return self

    def __exit__(self, *exc):
        if self._f is not None:
            self._f.close()
            self._f = None

    def write_episodes(self, episodes) -> None:
        assert self._f is not None
        initialized = False
        for ep in episodes:
            ep_len = len(next(iter(ep.values())))
            if not initialized:
                for col, vals in ep.items():
                    sample = np.asarray(vals[0])
                    comp = "lzf" if sample.ndim == 3 and sample.dtype == np.uint8 else None
                    self._f.create_dataset(
                        col,
                        shape=(0, *sample.shape),
                        maxshape=(None, *sample.shape),
                        dtype=sample.dtype,
                        chunks=(1, *sample.shape),
                        compression=comp,
                    )
                self._f.create_dataset("ep_len", shape=(0,), maxshape=(None,), dtype=np.int32)
                self._f.create_dataset("ep_offset", shape=(0,), maxshape=(None,), dtype=np.int64)
                initialized = True

            for col, vals in ep.items():
                ds = self._f[col]
                ds.resize(self._global_ptr + ep_len, axis=0)
                ds[self._global_ptr : self._global_ptr + ep_len] = np.asarray(vals)

            n = self._f["ep_len"].shape[0]
            self._f["ep_len"].resize(n + 1, axis=0)
            self._f["ep_len"][n] = ep_len
            self._f["ep_offset"].resize(n + 1, axis=0)
            self._f["ep_offset"][n] = self._global_ptr
            self._global_ptr += ep_len


class LosslessHDF5Dataset(swm.data.Dataset):
    """Lossless HDF5 reader compatible with `World.evaluate(dataset=...)` without hdf5plugin."""

    def __init__(self, path: Path, frameskip: int = 1, num_steps: int = 1):
        self.path = Path(path)
        self._f = h5py.File(str(self.path), "r")
        lengths = self._f["ep_len"][:]
        offsets = self._f["ep_offset"][:]
        self._keys = [k for k in self._f.keys() if k not in ("ep_len", "ep_offset")]
        super().__init__(lengths=lengths, offsets=offsets, frameskip=frameskip, num_steps=num_steps)

    @property
    def column_names(self) -> list[str]:
        return list(self._keys)

    def _load_slice(self, ep_idx: int, start: int, end: int) -> dict:
        g0 = int(self.offsets[ep_idx] + start)
        g1 = int(self.offsets[ep_idx] + end)
        steps = {}
        for col in self._keys:
            data = self._f[col][g0:g1]
            if col != "action":
                data = data[:: self.frameskip]
            if data.dtype == np.object_ or data.dtype.kind in ("S", "U"):
                val = data[0] if len(data) > 0 else b""
                steps[col] = val.decode() if isinstance(val, bytes) else val
            else:
                t = torch.from_numpy(np.asarray(data))
                if t.ndim == 4 and t.shape[-1] in (1, 3):
                    t = t.permute(0, 3, 1, 2)
                steps[col] = t
        return steps

    def get_col_data(self, col: str) -> np.ndarray:
        return self._f[col][:]

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


def remap_vit_v4_to_v5(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap HuggingFace ViTModel v4 state_dict keys to transformers v5 naming.

    Verified bit-exact (max_abs_diff == 0.0) against manual v4 ViT forward pass.
    """
    remapped: dict[str, torch.Tensor] = {}
    for key, val in state_dict.items():
        new_key = key
        if new_key.startswith("encoder.encoder.layer."):
            new_key = new_key.replace("encoder.encoder.layer.", "encoder.layers.", 1)
            new_key = new_key.replace(".attention.attention.query.", ".attention.q_proj.")
            new_key = new_key.replace(".attention.attention.key.", ".attention.k_proj.")
            new_key = new_key.replace(".attention.attention.value.", ".attention.v_proj.")
            new_key = new_key.replace(".attention.output.dense.", ".attention.o_proj.")
            new_key = new_key.replace(".intermediate.dense.", ".mlp.fc1.")
            new_key = new_key.replace(".output.dense.", ".mlp.fc2.")
        remapped[new_key] = val
    return remapped


def load_lewm_checkpoint(ckpt_dir: Path, device: str) -> torch.nn.Module:
    """Load frozen LeWM checkpoint strictly from local HF mirror folder."""
    config_path = ckpt_dir / "config.json"
    weights_path = ckpt_dir / "weights.pt"
    if not config_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Expected config.json and weights.pt in {ckpt_dir}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = instantiate(cfg)
    raw_sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    # Only remap if checkpoint uses v4 naming while installed model uses v5 naming
    model_keys = set(model.state_dict().keys())
    if any(k.startswith("encoder.layers.") for k in model_keys) and any(
        k.startswith("encoder.encoder.layer.") for k in raw_sd.keys()
    ):
        raw_sd = remap_vit_v4_to_v5(raw_sd)

    model.load_state_dict(raw_sd, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model


def build_img_transform(img_size: int = 224) -> transforms.Compose:
    """Exact image preprocessing from `le-wm/eval.py`."""
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def ensure_eval_dataset(
    dataset_path: Path,
    num_episodes: int = 60,
    episode_steps: int = 100,
    seed: int = 42,
    img_size: int = 224,
) -> LosslessHDF5Dataset:
    """Load or collect a lossless local `reacher_random` evaluation HDF5 dataset."""
    if dataset_path.exists():
        print(f"[Dataset] Loading existing lossless HDF5 dataset: {dataset_path}")
        return LosslessHDF5Dataset(dataset_path)

    print(
        f"[Dataset] Collecting {num_episodes} lossless random Reacher episodes "
        f"(len={episode_steps + 1}, seed={seed}) -> {dataset_path}"
    )
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    world = swm.World(
        env_name="swm/ReacherDMControl-v0",
        num_envs=1,
        image_shape=(img_size, img_size),
        max_episode_steps=episode_steps,
        task="qpos_match",
    )
    policy = swm.policy.RandomPolicy(seed=seed)
    world.set_policy(policy)
    t0 = time.time()
    world.collect(writer=LosslessHDF5Writer(dataset_path), episodes=num_episodes, seed=seed)
    world.close()
    print(f"[Dataset] Collection finished in {time.time() - t0:.1f}s")
    return LosslessHDF5Dataset(dataset_path)


def run_forward_rollout_check(
    model: torch.nn.Module,
    dataset: swm.data.Dataset,
    action_scaler: preprocessing.StandardScaler,
    img_tf: transforms.Compose,
    device: str,
    num_checks: int = 5,
) -> dict[str, float]:
    """Verify clean open-loop rollouts and zero preprocessing / action-shape mismatches."""
    print(f"\n[Check] Running open-loop forward rollout sanity check on {num_checks} episodes...")
    mse_1step_true, mse_1step_zero, mse_1step_neg, mse_1step_copy = [], [], [], []
    mse_5step_true, mse_5step_zero, mse_5step_copy = [], [], []
    emb_means, emb_stds = [], []

    for ep_idx in range(min(num_checks, len(dataset.lengths))):
        ep = dataset.load_episode(ep_idx)
        # pixels: (T, C, H, W) uint8 from LanceDataset / HDF5Dataset
        px = ep["pixels"]
        if isinstance(px, torch.Tensor):
            px_t = px
        else:
            px_t = torch.from_numpy(np.asarray(px))
        if px_t.ndim == 4 and px_t.shape[-1] == 3:
            px_t = px_t.permute(0, 3, 1, 2)

        acts = ep["action"]
        acts_np = acts.numpy() if isinstance(acts, torch.Tensor) else np.asarray(acts)
        # Slice steps 0..25 (6 keyframes at 0, 5, 10, 15, 20, 25 and 5 blocks of 5 actions = 25 actions)
        assert px_t.shape[0] >= 26, f"Episode too short: {px_t.shape[0]}"
        assert acts_np.shape[-1] == 2, f"Expected 2D Reacher actions, got {acts_np.shape}"
        assert not np.isnan(acts_np[:25]).any(), "Unexpected NaN in actions[:25]"

        # Encode keyframes 0, 5, 10, 15, 20, 25
        key_px = torch.stack([img_tf(tv_tensors.Image(px_t[i])) for i in range(0, 26, 5)])  # (6, 3, 224, 224)
        with torch.inference_mode():
            enc_out = model.encode({"pixels": key_px.unsqueeze(0).to(device)})
            z = enc_out["emb"]  # (1, 6, 192)
        emb_means.append(z.mean().item())
        emb_stds.append(z.std().item())

        # Normalize actions via StandardScaler, then group into 5 blocks of 5 steps -> (1, 5, 10)
        a_norm = action_scaler.transform(acts_np[:25])  # (25, 2)
        a_blocks = torch.from_numpy(a_norm.reshape(1, 5, 10)).float().to(device)

        # 1-step teacher-forced check (3-frame context -> next 3 targets)
        with torch.inference_mode():
            pred_true = model.predict(z[:, :3], model.action_encoder(a_blocks[:, :3]))
            pred_zero = model.predict(z[:, :3], model.action_encoder(torch.zeros_like(a_blocks[:, :3])))
            pred_neg = model.predict(z[:, :3], model.action_encoder(-a_blocks[:, :3]))
            tgt = z[:, 1:4]
            mse_1step_true.append(F.mse_loss(pred_true, tgt).item())
            mse_1step_zero.append(F.mse_loss(pred_zero, tgt).item())
            mse_1step_neg.append(F.mse_loss(pred_neg, tgt).item())
            mse_1step_copy.append(F.mse_loss(z[:, :3], tgt).item())

            # 5-step autoregressive rollout via native `model.rollout` (H=1, horizon=5, S=1)
            info_true = {"pixels": key_px[0:1].unsqueeze(0).unsqueeze(0).to(device)}  # (B=1, S=1, H=1, C, H, W)
            info_zero = {"pixels": key_px[0:1].unsqueeze(0).unsqueeze(0).to(device)}
            out_true = model.rollout(info_true, a_blocks.unsqueeze(1))["predicted_emb"]  # (1, 1, 6, 192)
            out_zero = model.rollout(info_zero, torch.zeros_like(a_blocks).unsqueeze(1))["predicted_emb"]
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
    assert summary["mse_1step_true"] < summary["mse_1step_copy"], (
        "1-step true-action MSE is worse than copy baseline! Check rendering/preprocessing."
    )
    assert summary["mse_5step_true"] < summary["mse_5step_copy"], (
        "5-step true-action rollout MSE is worse than copy baseline! Check action scaling/order."
    )
    return summary


def sample_eval_starts(
    dataset: swm.data.Dataset,
    num_eval: int,
    goal_offset_steps: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Sample `(episodes_idx, start_steps)` matching `le-wm/eval.py`'s valid-window protocol."""
    rng = np.random.default_rng(seed)
    valid_pairs: list[tuple[int, int]] = []
    for ep_idx, ep_len in enumerate(dataset.lengths):
        max_start = int(ep_len) - goal_offset_steps - 1
        for step in range(max(0, max_start + 1)):
            valid_pairs.append((ep_idx, step))

    if len(valid_pairs) < num_eval:
        raise ValueError(f"Only {len(valid_pairs)} valid starting points < num_eval={num_eval}")

    chosen = np.sort(rng.choice(len(valid_pairs), size=num_eval, replace=False))
    eval_episodes = [valid_pairs[i][0] for i in chosen]
    eval_starts = [valid_pairs[i][1] for i in chosen]
    return eval_episodes, eval_starts


def resolve_eval_cases(
    dataset: swm.data.Dataset,
    num_eval: int,
    goal_offset_steps: int,
    eval_seed: int,
    eval_json: Path | None = None,
) -> tuple[list[int], list[int]]:
    """Load locked `(eval_episodes, eval_starts)` from JSON or sample with `eval_seed`."""
    if eval_json is not None:
        data = json.loads(eval_json.read_text(encoding="utf-8"))
        eps = [int(x) for x in data["eval_episodes"]]
        starts = [int(x) for x in data["eval_starts"]]
        assert len(eps) == len(starts), f"Mismatched eval_episodes/eval_starts in {eval_json}"
        assert len(eps) >= num_eval, f"{eval_json} has only {len(eps)} cases < num_eval={num_eval}"
        eps, starts = eps[:num_eval], starts[:num_eval]
        print(f"[Eval] Loaded {len(eps)} locked eval cases from {eval_json}")
        return eps, starts

    return sample_eval_starts(
        dataset, num_eval=num_eval, goal_offset_steps=goal_offset_steps, seed=eval_seed
    )


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Native LeWM CEM evaluation on Reacher")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "lewm-reacher")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "datasets" / "reacher_random_eval.h5",
    )
    parser.add_argument("--num-eval", type=int, default=None)
    parser.add_argument("--num-collect", type=int, default=60)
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
    parser.add_argument("--eval-seed", type=int, default=None, help="Seed for sampling eval cases (defaults to --seed)")
    parser.add_argument("--eval-json", type=Path, default=None, help="Existing *_cem_eval.json to lock eval_episodes/eval_starts")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "artifacts" / "reacher_cem_eval.json",
    )
    parser.add_argument("--save-video", action="store_true")
    args = parser.parse_args()

    if args.num_eval is not None:
        num_eval = args.num_eval
    elif args.eval_json is not None:
        num_eval = len(json.loads(args.eval_json.read_text(encoding="utf-8"))["eval_episodes"])
    else:
        num_eval = 50
    eval_seed = args.eval_seed if args.eval_seed is not None else args.seed

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Setup] Device: {device} | torch={torch.__version__} | cuda={torch.cuda.is_available()}")
    if device == "cuda":
        print(f"[Setup] GPU: {torch.cuda.get_device_name(0)}")

    import mujoco
    print(f"[Setup] MuJoCo: {mujoco.__version__}")

    # 1. Load frozen LeWM model
    model = load_lewm_checkpoint(args.ckpt_dir, device=device)
    print(f"[Model] Loaded {args.ckpt_dir} strictly ({sum(p.numel() for p in model.parameters()):,} params)")

    # 2. Load or collect local evaluation dataset
    dataset = ensure_eval_dataset(
        args.dataset_path,
        num_episodes=max(args.num_collect, num_eval),
        episode_steps=100,
        seed=eval_seed,
        img_size=224,
    )

    # 3. Fit exact StandardScaler on dataset actions (mirrors `le-wm/eval.py`)
    act_col = np.asarray(dataset.get_col_data("action"))
    act_col = act_col[~np.isnan(act_col).any(axis=1)]
    action_scaler = preprocessing.StandardScaler()
    action_scaler.fit(act_col)
    print(
        f"[Stats] Fitted action StandardScaler on {len(act_col)} steps: "
        f"mean={action_scaler.mean_.round(5).tolist()}, std={action_scaler.scale_.round(5).tolist()}"
    )

    img_tf = build_img_transform(224)

    # 4. Pre-flight forward rollout sanity check
    rollout_check = run_forward_rollout_check(
        model=model,
        dataset=dataset,
        action_scaler=action_scaler,
        img_tf=img_tf,
        device=device,
        num_checks=5,
    )

    # 5. Build native swm.World + CEMSolver + WorldModelPolicy (exact `reacher.yaml` + `cem.yaml`)
    eval_episodes, eval_starts = resolve_eval_cases(
        dataset,
        num_eval=num_eval,
        goal_offset_steps=args.goal_offset,
        eval_seed=eval_seed,
        eval_json=args.eval_json,
    )
    print(f"\n[Eval] Running native CEM on {num_eval} Reacher episodes...")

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
        model=model,
        batch_size=args.cem_batch_size,
        num_samples=args.cem_samples,
        var_scale=args.cem_var_scale,
        n_steps=args.cem_steps,
        topk=args.cem_topk,
        device=device,
        seed=args.seed,
    )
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

    video_dir = args.out_json.parent / "reacher_cem_videos" if args.save_video else None
    t0 = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_starts,
        goal_offset=args.goal_offset,
        eval_budget=args.eval_budget,
        episodes_idx=eval_episodes,
        callables=callables,
        video=video_dir,
    )
    elapsed = time.time() - t0
    world.close()

    ep_succ = np.asarray(metrics["episode_successes"], dtype=bool)
    success_rate = float(metrics["success_rate"])
    n_succ = int(ep_succ.sum())
    print(
        f"\n================ RESULTS ================\n"
        f"Success rate: {success_rate:.2f}% ({n_succ}/{num_eval})\n"
        f"Eval time:    {elapsed:.2f}s ({elapsed / num_eval:.2f}s/ep)\n"
        f"========================================="
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "env": "swm/ReacherDMControl-v0",
        "task": "qpos_match",
        "mujoco_version": mujoco.__version__,
        "torch_version": torch.__version__,
        "device": device,
        "ckpt_dir": str(args.ckpt_dir),
        "num_eval": num_eval,
        "eval_seed": eval_seed,
        "eval_json": str(args.eval_json) if args.eval_json is not None else None,
        "goal_offset": args.goal_offset,
        "eval_budget": args.eval_budget,
        "plan_config": {
            "horizon": args.horizon,
            "receding_horizon": args.receding_horizon,
            "action_block": args.action_block,
        },
        "cem_config": {
            "num_samples": args.cem_samples,
            "n_steps": args.cem_steps,
            "topk": args.cem_topk,
            "var_scale": args.cem_var_scale,
            "batch_size": args.cem_batch_size,
            "seed": args.seed,
        },
        "action_scaler": {
            "mean": action_scaler.mean_.tolist(),
            "std": action_scaler.scale_.tolist(),
        },
        "rollout_check": rollout_check,
        "success_rate": success_rate,
        "num_success": n_succ,
        "episode_successes": ep_succ.tolist(),
        "eval_episodes": eval_episodes,
        "eval_starts": eval_starts,
        "eval_time_sec": elapsed,
    }
    args.out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[Saved] {args.out_json}")


if __name__ == "__main__":
    main()