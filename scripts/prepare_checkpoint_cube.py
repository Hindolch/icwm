"""Fetch and verify the frozen LeWM checkpoint used by eval_cube_cem.py.

Run with Python 3.10+ from the repository root:
    python scripts/prepare_checkpoint_cube.py

Verified files are reused offline. Move a corrupt file aside before retrying.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

REPO_ID = "quentinll/lewm-cube"
REVISION = "b0747c5002e86d2ce8f3cd8178004b97524c587d"
# Published by Hugging Face and recorded in artifacts/cube_2610_repro_n500.json.
WEIGHTS_SHA256 = "2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89"
DEFAULT_CKPT_DIR = Path(__file__).resolve().parents[1] / "lewm-cube"


def _check_config(path: Path) -> None:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(config, dict) or config.get("_target_") != "stable_worldmodel.wm.lewm.LeWM":
        raise ValueError(f"Expected a LeWM model configuration in {path}")


def _check_weights(path: Path) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != WEIGHTS_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {path}\n"
            f"Expected {WEIGHTS_SHA256}\n"
            f"Received {actual}"
        )


def prepare_checkpoint(ckpt_dir: Path = DEFAULT_CKPT_DIR) -> Path:
    """Validate existing files and download only missing files from the pinned revision."""
    ckpt_dir = Path(ckpt_dir).expanduser()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checks = {"config.json": _check_config, "weights.pt": _check_weights}
    missing = []
    for name, check in checks.items():
        path = ckpt_dir / name
        if path.exists() or path.is_symlink():
            check(path)
        else:
            missing.append(name)

    if not missing:
        return ckpt_dir

    # Stage beside the final files so an interrupted or invalid download stays
    # out of the evaluator's input paths. Validate the whole batch before moving it.
    with TemporaryDirectory(dir=ckpt_dir, prefix=".download-") as tmp:
        staging = Path(tmp)
        snapshot_download(
            repo_id=REPO_ID,
            revision=REVISION,
            allow_patterns=missing,
            local_dir=staging,
        )
        for name in missing:
            checks[name](staging / name)
        for name in missing:
            (staging / name).replace(ckpt_dir / name)
    return ckpt_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the frozen Cube LeWM checkpoint.")
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR, help="Checkpoint directory")
    args = parser.parse_args()
    try:
        directory = prepare_checkpoint(args.ckpt_dir)
    except Exception as exc:
        parser.exit(1, f"Cube checkpoint setup failed: {exc}\n")
    print(f"Cube checkpoint ready: {directory.resolve()}")
    print(f"Verified weights SHA-256: {WEIGHTS_SHA256}")


if __name__ == "__main__":
    main()
