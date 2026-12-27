"""Download/extract `quentinll/lewm-cube` once on a >115GB-disk machine and package
slim lossless HDF5 files (<1.2 GB total) for Colab T4 / Google Drive / HF Hub.

Produces:
  1. cube_single_expert_states.h5   (~150 MB): ALL episodes, all non-image columns
     (ep_len, ep_offset, action, qpos, qvel, target/goal cols) -> exact parity for
     `scripts/reproduce_cube_2610.py`.
  2. cube_single_expert_eval100.h5 (~600-900 MB): First N episodes with ALL columns
     including lossless lzf-compressed RGB frames -> ready for `scripts/eval_cube_cem.py`.
  3. cube_action_stats.json: Exact full-dataset action mean/std & dataset schema.

Usage examples:
  # Stream-extract directly (needs ~110 GB free instead of ~150 GB), then upload to HF:
  python scripts/prepare_slim_cube_dataset.py --stream --cleanup-full-h5 \
      --upload-hf-repo YOUR_HF_USERNAME/lewm-cube-slim

  # Or if you already extracted cube_single_expert.h5 locally:
  python scripts/prepare_slim_cube_dataset.py \
      --full-h5 path/to/cube_single_expert.h5 \
      --out-dir artifacts/datasets
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np

HF_TAR_URL = (
    "https://huggingface.co/datasets/quentinll/lewm-cube/resolve/main/cube_single_expert.tar.zst"
)


def stream_extract_tar_zst(work_dir: Path) -> Path:
    """Stream-download and extract cube_single_expert.tar.zst without saving the 46.2 GB archive."""
    for bin_name in ("curl", "tar", "zstd"):
        if shutil.which(bin_name) is None:
            raise RuntimeError(f"Required CLI tool '{bin_name}' not found in PATH.")

    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = f'curl -fL "{HF_TAR_URL}" | tar --zstd -xf - -C "{work_dir}"'
    print(f"[Stream] Running: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

    candidates = list(work_dir.rglob("*.h5"))
    if not candidates:
        raise FileNotFoundError(f"No .h5 file found in {work_dir} after extraction.")
    h5_path = max(candidates, key=lambda p: p.stat().st_size)
    print(f"[Stream] Extracted: {h5_path} ({h5_path.stat().st_size / 1e9:.2f} GB)")
    return h5_path


def download_and_extract(work_dir: Path, keep_archive: bool = False) -> Path:
    """Download via huggingface_hub and extract with tar --zstd."""
    from huggingface_hub import hf_hub_download

    if shutil.which("tar") is None or shutil.which("zstd") is None:
        raise RuntimeError("Required CLI tools 'tar' and 'zstd' not found in PATH.")

    work_dir.mkdir(parents=True, exist_ok=True)
    print("[Download] Fetching quentinll/lewm-cube :: cube_single_expert.tar.zst (46.2 GB)...")
    archive_path = Path(
        hf_hub_download(
            repo_id="quentinll/lewm-cube",
            filename="cube_single_expert.tar.zst",
            repo_type="dataset",
            local_dir=str(work_dir),
        )
    )
    print(f"[Extract] Extracting {archive_path} -> {work_dir}...")
    subprocess.run(
        ["tar", "--zstd", "-xf", str(archive_path), "-C", str(work_dir)],
        check=True,
    )
    if not keep_archive and archive_path.exists():
        archive_path.unlink()
        print(f"[Cleanup] Removed archive {archive_path}")

    candidates = list(work_dir.rglob("*.h5"))
    if not candidates:
        raise FileNotFoundError(f"No .h5 file found in {work_dir} after extraction.")
    return max(candidates, key=lambda p: p.stat().st_size)


def is_image_dataset(ds: h5py.Dataset) -> bool:
    """Identify image/video columns (ndim >= 4, e.g., (T, H, W, 3) or (T, 3, H, W))."""
    return ds.ndim >= 4 and ds.dtype == np.uint8


def build_slim_datasets(
    full_h5: Path,
    out_dir: Path,
    eval_episodes: int = 100,
    chunk_rows: int = 50_000,
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    states_h5 = out_dir / "cube_single_expert_states.h5"
    eval_h5 = out_dir / f"cube_single_expert_eval{eval_episodes}.h5"
    stats_json = out_dir / "cube_action_stats.json"

    with h5py.File(str(full_h5), "r") as src:
        all_keys = list(src.keys())
        print(f"[Inspect] Source keys in {full_h5.name}:")
        for k in all_keys:
            ds = src[k]
            print(f"  - {k:<32} shape={ds.shape} dtype={ds.dtype}")

        ep_len = src["ep_len"][:]
        ep_off = src["ep_offset"][:]
        n_eps = int(len(ep_len))
        total_steps = int(sum(ep_len))

        col_keys = [k for k in all_keys if k not in ("ep_len", "ep_offset")]
        img_keys = [k for k in col_keys if is_image_dataset(src[k])]
        non_img_keys = [k for k in col_keys if not is_image_dataset(src[k])]
        print(f"[Plan] n_episodes={n_eps}, total_steps={total_steps:,}")
        print(f"[Plan] Image cols (excluded from states.h5): {img_keys}")
        print(f"[Plan] Non-image cols (kept in states.h5):   {non_img_keys}")

        # 1. Write full-dataset states-only HDF5 (all episodes, zero images)
        print(f"\n[Write 1/2] Building {states_h5} ...")
        with h5py.File(str(states_h5), "w") as dst:
            dst.create_dataset("ep_len", data=ep_len, dtype=ep_len.dtype)
            dst.create_dataset("ep_offset", data=ep_off, dtype=ep_off.dtype)
            for k in non_img_keys:
                ds = src[k]
                out_ds = dst.create_dataset(
                    k, shape=ds.shape, dtype=ds.dtype, chunks=True, compression="lzf"
                )
                n_rows = ds.shape[0]
                for s in range(0, n_rows, chunk_rows):
                    e = min(s + chunk_rows, n_rows)
                    out_ds[s:e] = ds[s:e]

        # Compute exact full-dataset action stats
        acts = src["action"][:]
        valid_acts = acts[~np.isnan(acts).any(axis=1)]
        stats = {
            "source_h5": full_h5.name,
            "n_episodes": n_eps,
            "total_steps": total_steps,
            "n_valid_action_steps": int(len(valid_acts)),
            "action_mean": valid_acts.mean(axis=0).astype(float).tolist(),
            "action_std": valid_acts.std(axis=0).astype(float).tolist(),
            "image_cols": img_keys,
            "non_image_cols": non_img_keys,
            "eval_episodes_subset": min(eval_episodes, n_eps),
        }
        stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")

        # 2. Write slim eval HDF5 (first `eval_episodes` episodes, ALL columns, recomputed offsets)
        k_eval = min(eval_episodes, n_eps)
        print(f"[Write 2/2] Building {eval_h5} ({k_eval} episodes with lossless LZF images) ...")
        eval_ep_len = ep_len[:k_eval].copy()
        eval_ep_off = np.zeros(k_eval, dtype=ep_off.dtype)
        if k_eval > 1:
            eval_ep_off[1:] = np.cumsum(eval_ep_len[:-1], dtype=ep_off.dtype)
        eval_total_steps = int(eval_ep_len.sum())

        with h5py.File(str(eval_h5), "w") as dst:
            dst.create_dataset("ep_len", data=eval_ep_len, dtype=ep_len.dtype)
            dst.create_dataset("ep_offset", data=eval_ep_off, dtype=ep_off.dtype)
            for k in col_keys:
                ds = src[k]
                # Handle per-step vs per-episode datasets cleanly
                if ds.shape[0] == n_eps and n_eps != total_steps:
                    dst.create_dataset(k, data=ds[:k_eval], dtype=ds.dtype)
                    continue
                target_shape = (eval_total_steps, *ds.shape[1:])
                chunk_shape = (min(64, max(1, eval_total_steps)), *ds.shape[1:])
                out_ds = dst.create_dataset(
                    k, shape=target_shape, dtype=ds.dtype, chunks=chunk_shape, compression="lzf"
                )
                write_ptr = 0
                for ep_i in range(k_eval):
                    g0 = int(ep_off[ep_i])
                    g1 = g0 + int(ep_len[ep_i])
                    n_ep_steps = g1 - g0
                    out_ds[write_ptr : write_ptr + n_ep_steps] = ds[g0:g1]
                    write_ptr += n_ep_steps

    print(
        f"\n[Done]\n"
        f"  {states_h5.name}: {states_h5.stat().st_size / 1e6:.1f} MB\n"
        f"  {eval_h5.name}:   {eval_h5.stat().st_size / 1e6:.1f} MB\n"
        f"  {stats_json.name}: {stats_json.stat().st_size / 1e3:.1f} KB"
    )
    return states_h5, eval_h5, stats_json


def upload_to_hf(files: list[Path], repo_id: str, private: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for fpath in files:
        print(f"[Upload] Uploading {fpath.name} -> hf://datasets/{repo_id}/{fpath.name} ...")
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=fpath.name,
            repo_id=repo_id,
            repo_type="dataset",
        )
    print(f"[Upload] Complete: https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Package slim Cube HDF5 datasets from quentinll/lewm-cube")
    parser.add_argument("--full-h5", type=Path, default=None, help="Existing cube_single_expert.h5 path")
    parser.add_argument("--work-dir", type=Path, default=Path("tmp_cube_full"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/datasets"))
    parser.add_argument("--stream", action="store_true", help="Stream curl|tar --zstd (saves 46 GB disk)")
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--cleanup-full-h5", action="store_true", help="Delete 102 GB full .h5 after split")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--upload-hf-repo", type=str, default=None, help="e.g. username/lewm-cube-slim")
    parser.add_argument("--private-hf", action="store_true")
    args = parser.parse_args()

    if args.full_h5 is not None:
        full_h5 = args.full_h5
    elif args.stream:
        full_h5 = stream_extract_tar_zst(args.work_dir)
    else:
        full_h5 = download_and_extract(args.work_dir, keep_archive=args.keep_archive)

    states_h5, eval_h5, stats_json = build_slim_datasets(
        full_h5=full_h5,
        out_dir=args.out_dir,
        eval_episodes=args.eval_episodes,
    )

    if args.cleanup_full_h5 and full_h5.exists():
        full_h5.unlink()
        print(f"[Cleanup] Deleted full 102 GB HDF5: {full_h5}")

    if args.upload_hf_repo:
        upload_to_hf([states_h5, eval_h5, stats_json], repo_id=args.upload_hf_repo, private=args.private_hf)


if __name__ == "__main__":
    main()
