"""Offline checks for the Cube checkpoint downloader.

Run from the repository root with Python 3.10 or newer.

    HF_HUB_OFFLINE=1 python -m unittest discover -s tests -p test_prepare_checkpoint_cube.py -v

The proposed scripts/prepare_checkpoint_cube.py exports prepare_checkpoint(ckpt_dir).
It reads WEIGHTS_SHA256 at call time and imports snapshot_download from huggingface_hub.
These tests use temporary directories and tiny byte strings. No model is loaded.
"""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import prepare_checkpoint_cube as cube


# Independent references from the model repository and the team's Cube report.
REVISION = "b0747c5002e86d2ce8f3cd8178004b97524c587d"
PUBLISHED_SHA256 = "2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89"
CONFIG = b'{"_target_":"stable_worldmodel.wm.lewm.LeWM"}'
WEIGHTS = b"offline Cube checkpoint fixture"


class TestPrepareCheckpointCube(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.ckpt = self.root / "lewm-cube"

        hub = patch.object(cube, "snapshot_download", side_effect=self.fake_download)
        self.download = hub.start()
        self.addCleanup(hub.stop)

    def fake_download(self, repo_id, *, revision, allow_patterns, local_dir, **kwargs):
        self.assertEqual(repo_id, "quentinll/lewm-cube")
        self.assertEqual(kwargs.get("repo_type") or "model", "model")
        self.assertEqual(revision, REVISION)
        self.assertCountEqual(allow_patterns, ["config.json", "weights.pt"])
        dest = Path(local_dir).resolve()
        self.assertTrue(dest.is_relative_to(self.root), f"Unexpected test destination {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_bytes(CONFIG)
        (dest / "weights.pt").write_bytes(WEIGHTS)
        return str(dest)

    def test_published_checksum(self) -> None:
        self.assertEqual(cube.WEIGHTS_SHA256, PUBLISHED_SHA256)

    def test_download_then_reuse_verified_files_offline(self) -> None:
        # Only the expected digest changes. The downloader still hashes real bytes.
        digest = hashlib.sha256(WEIGHTS).hexdigest()
        with patch.object(cube, "WEIGHTS_SHA256", digest):
            cube.prepare_checkpoint(self.ckpt)
            self.download.assert_called_once()
            self.assertEqual((self.ckpt / "config.json").read_bytes(), CONFIG)
            self.assertEqual((self.ckpt / "weights.pt").read_bytes(), WEIGHTS)

            self.download.reset_mock()
            cube.prepare_checkpoint(self.ckpt)
            self.download.assert_not_called()

    def test_reject_bad_download(self) -> None:
        # The fake weights cannot match the real checkpoint's published digest.
        with self.assertRaisesRegex((ValueError, RuntimeError), r"(?i)sha-?256|checksum"):
            cube.prepare_checkpoint(self.ckpt)
        self.download.assert_called_once()

    def test_reject_corrupt_cache_without_overwriting_it(self) -> None:
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_bytes(CONFIG)
        weights = self.ckpt / "weights.pt"
        weights.write_bytes(b"truncated")
        with self.assertRaisesRegex((ValueError, RuntimeError), r"(?i)sha-?256|checksum"):
            cube.prepare_checkpoint(self.ckpt)
        self.download.assert_not_called()
        self.assertEqual(weights.read_bytes(), b"truncated")


if __name__ == "__main__":
    unittest.main()
