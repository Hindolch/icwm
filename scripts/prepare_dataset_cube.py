"""Build the 3 slim Cube artifacts directly from `fracapuano/lewm-cube` on Colab
without downloading the 13.5 GB image column for all 10,000 episodes.

Outputs (auto-discovered by reproduce_cube_2610.py & eval_cube_cem.py):
  - artifacts/datasets/cube_single_expert_states.h5   (all eps, no images)
  - artifacts/datasets/cube_single_expert_eval100.h5  (first N eps, with pixels)
  - artifacts/datasets/cube_action_stats.json         (full-dataset action stats)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, HfFileSystem

REPO_ID = "fracapuano/lewm-cube"
STATE_COLS = ["episode_idx", "step_idx", "action", "qpos", "qvel"]


def _to_2d(col: pa.Array | pa.ChunkedArray, dtype=np.float64) -> np.ndarray:
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    if pa.types.is_fixed_size_list(col.type):
        return (
            col.values.to_numpy(zero_copy_only=False)
            .astype(dtype, copy=False)
            .reshape(len(col), col.type.list_size)
        )
    return np.asarray(col.to_pylist(), dtype=dtype)


def _to_1d_int(col: pa.Array | pa.ChunkedArray) -> np.ndarray:
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    return col.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)


def export_states_and_stats(
    out_dir: Path, eval_episodes: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    api = HfApi()
    fs = HfFileSystem()
    parquet_files = sorted(
        f
        for f in api.list_repo_files(
            REPO_ID, repo_type="dataset", revision="refs/convert/parquet"
        )
        if f.endswith(".parquet")
    )
    print(f"[States] Found {len(parquet_files)} parquet shards (projecting {STATE_COLS} only)")

    ep_chunks, st_chunks, act_chunks, qp_chunks, qv_chunks = [], [], [], [], []
    logged_dtypes = False
    for i, rel in enumerate(parquet_files):
        with fs.open(f"datasets/{REPO_ID}/{rel}", "rb", revision="refs/convert/parquet") as fh:
            tbl = pq.read_table(fh, columns=STATE_COLS)
        if not logged_dtypes:
            print("[Schema]", {f.name: str(f.type) for f in tbl.schema})
            logged_dtypes = True
        ep_chunks.append(_to_1d_int(tbl["episode_idx"]))
        st_chunks.append(_to_1d_int(tbl["step_idx"]))
        act_chunks.append(_to_2d(tbl["action"], np.float64))
        qp_chunks.append(_to_2d(tbl["qpos"], np.float64))
        qv_chunks.append(_to_2d(tbl["qvel"], np.float64))
        if (i + 1) % 10 == 0 or (i + 1) == len(parquet_files):
            print(f"  Read {i + 1}/{len(parquet_files)} shards")

    episode_idx = np.concatenate(ep_chunks, axis=0)
    step_idx = np.concatenate(st_chunks, axis=0)
    action = np.concatenate(act_chunks, axis=0)
    qpos = np.concatenate(qp_chunks, axis=0)
    qvel = np.concatenate(qv_chunks, axis=0)

    # Guarantee exact (episode_idx, step_idx) row order
    order = np.lexsort((step_idx, episode_idx))
    episode_idx = episode_idx[order]
    step_idx = step_idx[order]
    action = action[order]
    qpos = qpos[order]
    qvel = qvel[order]

    assert episode_idx.min() == 0, f"Unexpected min episode_idx={episode_idx.min()}"
    ep_len = np.bincount(episode_idx).astype(np.int32)
    assert np.all(ep_len > 0), "Non-contiguous episode_idx detected"
    ep_offset = np.zeros(len(ep_len), dtype=np.int64)
    if len(ep_len) > 1:
        ep_offset[1:] = np.cumsum(ep_len[:-1], dtype=np.int64)

    # Verify step_idx == 0..L-1 inside every episode
    expected_step = np.arange(len(step_idx), dtype=np.int64) - ep_offset[episode_idx]
    assert np.array_equal(step_idx, expected_step), "Non-contiguous step_idx detected!"

    # Audit & mask terminal actions cleanly
    last_idx = ep_offset + ep_len - 1
    is_last = np.zeros(len(action), dtype=bool)
    is_last[last_idx] = True
    term_nan = float(np.isnan(action[last_idx]).any(axis=1).mean())
    term_zero = float((np.abs(action[last_idx]).max(axis=1) == 0.0).mean())
    print(f"[Audit] n_eps={len(ep_len)}, total_steps={len(action):,}")
    print(f"[Audit] Terminal actions: frac_nan={term_nan:.3f}, frac_exact_zero={term_zero:.3f}")

    # Normalize terminal steps to NaN in states.h5 so reproduce_cube_2610.py masks them identically
    action[last_idx] = np.nan
    valid = ~np.isnan(action).any(axis=1)
    assert not valid[last_idx].any()
    a_mean = action[valid].mean(axis=0)
    a_std = action[valid].std(axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    states_h5 = out_dir / "cube_single_expert_states.h5"
    with h5py.File(str(states_h5), "w") as dst:
        dst.create_dataset("ep_len", data=ep_len, dtype=np.int32)
        dst.create_dataset("ep_offset", data=ep_offset, dtype=np.int64)
        dst.create_dataset("action", data=action, chunks=True, compression="lzf")
        dst.create_dataset("qpos", data=qpos, chunks=True, compression="lzf")
        dst.create_dataset("qvel", data=qvel, chunks=True, compression="lzf")

    stats = {
        "source_dataset": REPO_ID,
        "n_episodes": int(len(ep_len)),
        "total_steps": int(len(action)),
        "n_valid_action_steps": int(valid.sum()),
        "action_mean": a_mean.astype(float).tolist(),
        "action_std": a_std.astype(float).tolist(),
        "eval_episodes_subset": int(min(eval_episodes, len(ep_len))),
        "note_terminal_actions": f"frac_nan={term_nan:.3f}, frac_zero={term_zero:.3f} -> masked to NaN",
    }
    stats_json = out_dir / "cube_action_stats.json"
    stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[Saved] {states_h5} ({states_h5.stat().st_size / 1e6:.1f} MB)")
    print(f"[Saved] {stats_json} | mean={a_mean.round(5).tolist()} std={a_std.round(5).tolist()}")
    return ep_len, ep_offset, stats


def export_eval_pixels(out_dir: Path, ep_len: np.ndarray, eval_episodes: int) -> None:
    import sys
    import mujoco
    import stable_worldmodel as swm

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from reproduce_cube_2610 import get_mujoco_handles

    k_eval = min(eval_episodes, len(ep_len))
    print(f"\n[Eval] Streaming first {k_eval} episodes (with JPEG-decoded pixels + target pose)...")
    ds = load_dataset(REPO_ID, split="train", streaming=True)

    target_lens = {ep: int(ep_len[ep]) for ep in range(k_eval)}
    buckets: dict[int, list[dict]] = {ep: [] for ep in range(k_eval)}
    completed = 0
    for row in ds:
        ep = int(row["episode_idx"])
        if ep < k_eval:
            buckets[ep].append(
                {
                    "step_idx": int(row["step_idx"]),
                    "action": np.asarray(row["action"], dtype=np.float64),
                    "qpos": np.asarray(row["qpos"], dtype=np.float64),
                    "qvel": np.asarray(row["qvel"], dtype=np.float64),
                    "pixels": np.asarray(row["pixels"].convert("RGB"), dtype=np.uint8),
                }
            )
            if len(buckets[ep]) == target_lens[ep]:
                completed += 1
                if completed % 20 == 0 or completed == k_eval:
                    print(f"  Collected {completed}/{k_eval} complete episodes")
                if completed == k_eval:
                    break

    assert completed == k_eval, f"Only collected {completed}/{k_eval} complete episodes"
    eval_ep_len = ep_len[:k_eval].copy()
    eval_ep_off = np.zeros(k_eval, dtype=np.int64)
    if k_eval > 1:
        eval_ep_off[1:] = np.cumsum(eval_ep_len[:-1], dtype=np.int64)
    total = int(eval_ep_len.sum())

    world = swm.World(
        env_name="swm/OGBCube-v0",
        num_envs=1,
        image_shape=(224, 224),
        max_episode_steps=300,
        env_type="single",
    )
    e = world.envs.envs[0]
    e.reset(seed=0)
    mj_m, mj_d = get_mujoco_handles(e.unwrapped)

    eval_h5 = out_dir / f"cube_single_expert_eval{k_eval}.h5"
    with h5py.File(str(eval_h5), "w") as dst:
        dst.create_dataset("ep_len", data=eval_ep_len, dtype=np.int32)
        dst.create_dataset("ep_offset", data=eval_ep_off, dtype=np.int64)
        ds_act = dst.create_dataset("action", shape=(total, 5), dtype=np.float64, chunks=True, compression="lzf")
        ds_qp = dst.create_dataset("qpos", shape=(total, 21), dtype=np.float64, chunks=True, compression="lzf")
        ds_qv = dst.create_dataset("qvel", shape=(total, 20), dtype=np.float64, chunks=True, compression="lzf")
        ds_tp = dst.create_dataset("target_pos", shape=(total, 3), dtype=np.float64, chunks=True, compression="lzf")
        ds_tq = dst.create_dataset("target_quat", shape=(total, 4), dtype=np.float64, chunks=True, compression="lzf")
        ds_px = dst.create_dataset(
            "pixels", shape=(total, 224, 224, 3), dtype=np.uint8, chunks=(64, 224, 224, 3), compression="lzf"
        )
        ptr = 0
        for ep in range(k_eval):
            rows = sorted(buckets[ep], key=lambda r: r["step_idx"])
            n = len(rows)
            acts = np.stack([r["action"] for r in rows], axis=0)
            acts[-1] = np.nan
            qps = np.stack([r["qpos"] for r in rows], axis=0)
            tpos = np.empty((n, 3), dtype=np.float64)
            tquat = np.empty((n, 4), dtype=np.float64)
            for i in range(n):
                mj_d.qpos[:] = qps[i]
                mujoco.mj_forward(mj_m, mj_d)
                jq = mj_d.joint("object_joint_0").qpos
                tpos[i] = jq[:3]
                tquat[i] = jq[3:7]
            ds_act[ptr : ptr + n] = acts
            ds_qp[ptr : ptr + n] = qps
            ds_qv[ptr : ptr + n] = np.stack([r["qvel"] for r in rows], axis=0)
            ds_tp[ptr : ptr + n] = tpos
            ds_tq[ptr : ptr + n] = tquat
            ds_px[ptr : ptr + n] = np.stack([r["pixels"] for r in rows], axis=0)
            ptr += n

    world.close()
    print(f"[Saved] {eval_h5} ({eval_h5.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/datasets"))
    p.add_argument("--eval-episodes", type=int, default=100, help="0 to skip pixel export")
    args = p.parse_args()

    ep_len, _, _ = export_states_and_stats(args.out_dir, args.eval_episodes)
    if args.eval_episodes > 0:
        export_eval_pixels(args.out_dir, ep_len, args.eval_episodes)


if __name__ == "__main__":
    main()
