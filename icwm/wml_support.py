"""Shared WorldModelLens integration utilities."""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess

from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


def add_checkpoint_trust_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--trust-config",
        action="store_true",
        required=True,
        help="Allow Hydra to instantiate the checkpoint configuration. Only use after reviewing config.json, including nested targets."
    )

def worldmodellens_git_sha() -> str:
    """Return the Git revision of the imported WorldModelLens adapter."""
    from world_model_lens.backends import LeWMAdapter

    try:
        dist = distribution("world-model-lens")
        metadata = json.loads(dist.read_text("direct_url.json") or "{}")
        source = Path(inspect.getfile(LeWMAdapter)).resolve()

        # Editable installation from a local Git checkout.
        if metadata.get("dir_info", {}).get("editable"):
            root = source.parents[2]

            if (
                root.as_uri() != metadata.get("url", "").rstrip("/")
                or not (root / ".git").exists()
            ):
                return "unknown"

            return subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()

        # Direct installation from a pinned Git revision.
        installed = dist.locate_file(
            "world_model_lens/backends/lewm_adapter.py"
        )
        if not source.samefile(installed):
            return "unknown"

        vcs_info = metadata.get("vcs_info", {})
        if vcs_info.get("vcs") == "git":
            return vcs_info.get("commit_id") or "unknown"

    except (PackageNotFoundError, OSError, ValueError, subprocess.CalledProcessError):
        pass

    return "unknown"
