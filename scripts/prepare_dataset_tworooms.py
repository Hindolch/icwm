"""Build the 3 slim Two-Rooms artifacts directly from `fracapuano/lewm-tworooms`
without downloading images for the full dataset.

Aliases `pos_agent` (2-d) -> `state` so `World.evaluate` callables (`_set_state` /
`_set_goal_state`) match Push-T cleanly.

Outputs:
  - artifacts/datasets/tworooms_expert_states.h5   (all eps, zero images)
  - artifacts/datasets/tworooms_expert_eval100.h5  (first N eps, with RGB pixels)
  - artifacts/datasets/tworooms_action_stats.json  (full-dataset action & geometry audit)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, HfFileSystem

REPO_ID = "fracapuano/lewm-tworooms"
STATE_COLS = [
    "episode_idx",
    "step_idx",
    "action",
    "pos_agent",
    "pos_target",
    "proprio",
    "observation",
]
ACTION_DIM = 2
STATE_DIM = 2
OBS_DIM = 10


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


def _read_parquet_with_retry(
    fs: HfFileSystem,
    rel_path: str,
    columns: list[str],
    revision: str = "refs/convert/parquet",
    max_retries: int = 5,
) -> pa.Table:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with fs.open(f"datasets/{REPO_ID}/{rel_path}", "rb", revision=revision) as fh:
                return pq.read_table(fh, columns=columns)
        except Exception as err:
            last_err = err
            wait = min(2.0 ** (attempt - 1), 16.0)
            print(f"  [Retry {attempt}/{max_retries}] {rel_path}: {err} (sleep {wait:.0f}s)")
            time.sleep(wait)
    raise RuntimeError(f"Failed to read {rel_path} after {max_retries} attempts: {last_err}")


def export_states_and_stats(out_dir: Path, eval_episodes: int) -> tuple[np.ndarray, np.ndarray, dict]:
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

    ep_chunks, st_chunks, act_chunks = [], [], []
    pa_chunks, pt_chunks, pr_chunks, obs_chunks = [], [], [], []
    logged_dtypes = False
    for i, rel in enumerate(parquet_files):
        tbl = _read_parquet_with_retry(fs, rel, columns=STATE_COLS)
        if not logged_dtypes:
            print("[Schema]", {f.name: str(f.type) for f in tbl.schema})
            logged_dtypes = True
        ep_chunks.append(_to_1d_int(tbl["episode_idx"]))
        st_chunks.append(_to_1d_int(tbl["step_idx"]))
        act_chunks.append(_to_2d(tbl["action"], np.float64))
        pa_chunks.append(_to_2d(tbl["pos_agent"], np.float64))
        pt_chunks.append(_to_2d(tbl["pos_target"], np.float64))
        pr_chunks.append(_to_2d(tbl["proprio"], np.float64))
        obs_chunks.append(_to_2d(tbl["observation"], np.float64))
        if (i + 1) % 4 == 0 or (i + 1) == len(parquet_files):
            print(f"  Read {i + 1}/{len(parquet_files)} shards")

    episode_idx = np.concatenate(ep_chunks, axis=0)
    step_idx = np.concatenate(st_chunks, axis=0)
    action = np.concatenate(act_chunks, axis=0)
    pos_agent = np.concatenate(pa_chunks, axis=0)
    pos_target = np.concatenate(pt_chunks, axis=0)
    proprio = np.concatenate(pr_chunks, axis=0)
    observation = np.concatenate(obs_chunks, axis=0)

    order = np.lexsort((step_idx, episode_idx))
    episode_idx = episode_idx[order]
    step_idx = step_idx[order]
    action = action[order]
    pos_agent = pos_agent[order]
    pos_target = pos_target[order]
    proprio = proprio[order]
    observation = observation[order]

    assert episode_idx.min() == 0, f"Unexpected min episode_idx={episode_idx.min()}"
    assert action.shape[1] == ACTION_DIM
    assert pos_agent.shape[1] == STATE_DIM
    assert observation.shape[1] == OBS_DIM

    ep_len = np.bincount(episode_idx).astype(np.int32)
    assert np.all(ep_len > 0), "Non-contiguous episode_idx detected"
    ep_offset = np.zeros(len(ep_len), dtype=np.int64)
    if len(ep_len) > 1:
        ep_offset[1:] = np.cumsum(ep_len[:-1], dtype=np.int64)

    expected_step = np.arange(len(step_idx), dtype=np.int64) - ep_offset[episode_idx]
    assert np.array_equal(step_idx, expected_step), "Non-contiguous step_idx detected!"

    # Audit fixed door/wall geometry across all shards
    door_coords = observation[:, 4:]
    door_min = door_coords.min(axis=0)
    door_max = door_coords.max(axis=0)
    fixed_geometry = bool(np.allclose(door_min, door_max))
    print(f"[Audit] Fixed door/wall geometry: {fixed_geometry} | door_coords[0]={door_coords[0].tolist()}")

    # Mask terminal actions to NaN cleanly
    last_idx = ep_offset + ep_len - 1
    term_nan = float(np.isnan(action[last_idx]).any(axis=1).mean())
    term_zero = float((np.abs(action[last_idx]).max(axis=1) == 0.0).mean())
    print(f"[Audit] n_eps={len(ep_len)}, total_steps={len(action):,}")
    print(f"[Audit] Terminal actions: frac_nan={term_nan:.3f}, frac_exact_zero={term_zero:.3f}")

    action[last_idx] = np.nan
    valid = ~np.isnan(action).any(axis=1)
    assert not valid[last_idx].any()
    a_mean = action[valid].mean(axis=0)
    a_std = action[valid].std(axis=0)
    a_min = action[valid].min(axis=0)
    a_max = action[valid].max(axis=0)
    frac_sat = float((np.abs(action[valid]).max(axis=1) >= 1.0 - 1e-6).mean())
    frac_099 = float((np.abs(action[valid]).max(axis=1) <= 0.99).mean())

    # Also compute empirical pos_agent mean/std & natural wall-collision estimate
    print(
        f"[Audit] Valid action min={a_min.round(4).tolist()}, max={a_max.round(4).tolist()}, "
        f"frac(|a|==1.0)={frac_sat:.3f}, frac(|a|<=0.99)={frac_099:.3f}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    states_h5 = out_dir / "tworooms_expert_states.h5"
    with h5py.File(str(states_h5), "w") as dst:
        dst.create_dataset("ep_len", data=ep_len, dtype=np.int32)
        dst.create_dataset("ep_offset", data=ep_offset, dtype=np.int64)
        dst.create_dataset("action", data=action, chunks=True, compression="lzf")
        dst.create_dataset("state", data=pos_agent, chunks=True, compression="lzf")
        dst.create_dataset("pos_target", data=pos_target, chunks=True, compression="lzf")
        dst.create_dataset("proprio", data=proprio, chunks=True, compression="lzf")
        dst.create_dataset("observation", data=observation, chunks=True, compression="lzf")

    stats = {
        "source_dataset": REPO_ID,
        "n_episodes": int(len(ep_len)),
        "total_steps": int(len(action)),
        "n_valid_action_steps": int(valid.sum()),
        "action_mean": a_mean.astype(float).tolist(),
        "action_std": a_std.astype(float).tolist(),
        "action_min": a_min.astype(float).tolist(),
        "action_max": a_max.astype(float).tolist(),
        "frac_exact_saturated": frac_sat,
        "frac_valid_actions_within_099": frac_099,
        "fixed_door_geometry": fixed_geometry,
        "door_coords_sample": door_coords[0].astype(float).tolist(),
        "eval_episodes_subset": int(min(eval_episodes, len(ep_len))),
        "note_terminal_actions": f"frac_nan={term_nan:.3f}, frac_zero={term_zero:.3f} -> masked to NaN",
    }
    stats_json = out_dir / "tworooms_action_stats.json"
    stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[Saved] {states_h5} ({states_h5.stat().st_size / 1e6:.1f} MB)")
    print(f"[Saved] {stats_json} | mean={a_mean.round(5).tolist()} std={a_std.round(5).tolist()}")
    return ep_len, ep_offset, stats


def export_eval_pixels(out_dir: Path, ep_len: np.ndarray, eval_episodes: int) -> None:
    k_eval = min(eval_episodes, len(ep_len))
    print(f"\n[Eval] Streaming first {k_eval} episodes (with JPEG-decoded RGB pixels)...")
    ds = load_dataset(REPO_ID, split="train", streaming=True)

    target_lens = {ep: int(ep_len[ep]) for ep in range(k_eval)}
    buckets: dict[int, list[dict]] = {ep: [] for ep in range(k_eval)}
    completed = 0
    seen = 0
    for row in ds:
        seen += 1
        ep = int(row["episode_idx"])
        if ep < k_eval:
            buckets[ep].append(
                {
                    "step_idx": int(row["step_idx"]),
                    "action": np.asarray(row["action"], dtype=np.float64),
                    "state": np.asarray(row["pos_agent"], dtype=np.float64),
                    "pos_target": np.asarray(row["pos_target"], dtype=np.float64),
                    "proprio": np.asarray(row["proprio"], dtype=np.float64),
                    "observation": np.asarray(row["observation"], dtype=np.float64),
                    "pixels": np.asarray(row["pixels"].convert("RGB"), dtype=np.uint8),
                }
            )
            if len(buckets[ep]) == target_lens[ep]:
                completed += 1
                if completed % 20 == 0 or completed == k_eval:
                    print(f"  Collected {completed}/{k_eval} complete episodes (seen {seen:,} rows)")
                if completed == k_eval:
                    break

    assert completed == k_eval, f"Only collected {completed}/{k_eval} complete episodes"
    eval_ep_len = ep_len[:k_eval].copy()
    eval_ep_off = np.zeros(k_eval, dtype=np.int64)
    if k_eval > 1:
        eval_ep_off[1:] = np.cumsum(eval_ep_len[:-1], dtype=np.int64)
    total = int(eval_ep_len.sum())

    eval_h5 = out_dir / f"tworooms_expert_eval{k_eval}.h5"
    with h5py.File(str(eval_h5), "w") as dst:
        dst.create_dataset("ep_len", data=eval_ep_len, dtype=np.int32)
        dst.create_dataset("ep_offset", data=eval_ep_off, dtype=np.int64)
        ds_act = dst.create_dataset("action", shape=(total, ACTION_DIM), dtype=np.float64, chunks=True, compression="lzf")
        ds_st = dst.create_dataset("state", shape=(total, STATE_DIM), dtype=np.float64, chunks=True, compression="lzf")
        ds_pt = dst.create_dataset("pos_target", shape=(total, STATE_DIM), dtype=np.float64, chunks=True, compression="lzf")
        ds_pr = dst.create_dataset("proprio", shape=(total, STATE_DIM), dtype=np.float64, chunks=True, compression="lzf")
        ds_ob = dst.create_dataset("observation", shape=(total, OBS_DIM), dtype=np.float64, chunks=True, compression="lzf")
        ds_px = dst.create_dataset(
            "pixels", shape=(total, 224, 224, 3), dtype=np.uint8, chunks=(64, 224, 224, 3), compression="lzf"
        )
        ptr = 0
        for ep in range(k_eval):
            rows = sorted(buckets[ep], key=lambda r: r["step_idx"])
            n = len(rows)
            acts = np.stack([r["action"] for r in rows], axis=0)
            acts[-1] = np.nan
            ds_act[ptr : ptr + n] = acts
            ds_st[ptr : ptr + n] = np.stack([r["state"] for r in rows], axis=0)
            ds_pt[ptr : ptr + n] = np.stack([r["pos_target"] for r in rows], axis=0)
            ds_pr[ptr : ptr + n] = np.stack([r["proprio"] for r in rows], axis=0)
            ds_ob[ptr : ptr + n] = np.stack([r["observation"] for r in rows], axis=0)
            ds_px[ptr : ptr + n] = np.stack([r["pixels"] for r in rows], axis=0)
            ptr += n

    print(f"[Saved] {eval_h5} ({eval_h5.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare slim Two-Rooms artifacts from fracapuano/lewm-tworooms")
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/datasets"))
    p.add_argument("--eval-episodes", type=int, default=100, help="0 to skip pixel export")
    args = p.parse_args()

    ep_len, _, _ = export_states_and_stats(args.out_dir, args.eval_episodes)
    if args.eval_episodes > 0:
        export_eval_pixels(args.out_dir, ep_len, args.eval_episodes)


if __name__ == "__main__":
    main()
