"""Unit, physical-metric, trace/contact-audit, and structural invariant tests for Two-Rooms."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from icwm.action_geometry import (
    compute_gram_metrics,
    load_counterfactual_bank,
    summarize_jacobian_bank,
)
from reproduce_tworooms import (
    TWOROOMS_TRANS_SCALE_PX,
    tworooms_pose_diff_vec,
    tworooms_pose_vel_diff_vec,
)

CKPT_DIR = REPO_ROOT / "lewm-tworooms"
BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "tworooms_anchors_v1.npz"
REPRO_JSON = REPO_ROOT / "artifacts" / "tworooms_repro_n500.json"
SMOKE_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "smoke_tworooms_anchors_v1.npz"
SMOKE_REPRO_JSON = REPO_ROOT / "artifacts" / "smoke_tworooms_repro.json"
QUICK_BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "quick_tworooms_anchors_v1.npz"
QUICK_REPRO_JSON = REPO_ROOT / "artifacts" / "quick_tworooms_repro.json"


class TestTwoRoomsActionGeometry(unittest.TestCase):
    def test_2d_pose_and_kinematic_disp_scaling(self) -> None:
        ref = np.array([100.0, 100.0])
        pert = np.array([100.0 + TWOROOMS_TRANS_SCALE_PX, 100.0])
        d = tworooms_pose_diff_vec(ref, pert)
        self.assertEqual(d.shape, (2,))
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0 / np.sqrt(2.0), places=12)

        pv = tworooms_pose_vel_diff_vec(ref, np.zeros(2), ref, np.array([0.0, TWOROOMS_TRANS_SCALE_PX]))
        self.assertEqual(pv.shape, (4,))
        self.assertAlmostEqual(float(np.linalg.norm(pv)), 0.5, places=12)

    def test_2d_sign_flip_and_no_topk(self) -> None:
        rng = np.random.default_rng(19)
        J_env = rng.standard_normal((192, 2))
        m = compute_gram_metrics(J_env, -J_env, top_k=2)
        self.assertAlmostEqual(m["D_G"], 0.0, places=12)
        self.assertAlmostEqual(m["theta1_deg"], 0.0, places=5)
        self.assertIsNone(m["topk_max_angle_deg"])
        self.assertAlmostEqual(m["cos_signed"], -1.0, places=12)

    def _assert_bank_and_repro_valid(self, bank_path: Path, repro_path: Path, expected_mode: str) -> None:
        bank = load_counterfactual_bank(bank_path)
        self.assertEqual(bank.action_dim, 2)
        self.assertEqual(bank.embed_dim, 192)
        self.assertTrue(np.all(np.isfinite(bank.J_env_emb)))
        self.assertTrue(np.all(np.isfinite(bank.J_mod_emb)))

        with np.load(bank_path) as d:
            for k in (
                "init_state", "is_contact_base", "n_collisions_base",
                "is_doorway_zone", "crossed_door", "is_contact_branch_flip",
            ):
                self.assertIn(k, d.files)

            # Strict Gram trace positivity across all scales
            for ei in range(bank.G_env_emb.shape[0]):
                min_tr_emb = float(np.trace(bank.G_env_emb[ei], axis1=1, axis2=2).min())
                min_tr_pix = float(np.trace(bank.G_env_pix[ei], axis1=1, axis2=2).min())
                self.assertGreater(min_tr_emb, 1e-6, f"Tiny emb Gram trace at scale {ei}: {min_tr_emb}")
                self.assertGreater(min_tr_pix, 1e-6, f"Tiny pix Gram trace at scale {ei}: {min_tr_pix}")

            c = d["is_contact_base"].astype(bool)
            if expected_mode in ("quick", "full"):
                self.assertGreater(int(c.sum()), 0, "Expected non-empty wall-contact regime")
                self.assertGreater(int((~c).sum()), 0, "Expected non-empty free-space regime")
            print(
                f"\n[Diag:{expected_mode}] wall_contact={int(c.sum())}/{len(c)} "
                f"| doorway_zone={int(d['is_doorway_zone'].sum())} | crossed_door={int(d['crossed_door'].sum())} "
                f"| branch_flip={d['is_contact_branch_flip'].sum(axis=1).tolist()}"
            )

        rep = json.loads(repro_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["meta"]["mode"], expected_mode)
        gates = rep["meta"]["replay_gates"]
        self.assertEqual(gates["max_ctx_pix_diff"], 0)
        self.assertEqual(gates["max_branch_pix_diff"], 0)
        self.assertLess(gates["max_branch_qpos_diff"], 1e-12)
        self.assertLess(gates["max_branch_qvel_diff"], 1e-12)
        self.assertLess(gates["max_resp_rel_diff"], 0.01)

    def test_tworooms_smoke_artifacts(self) -> None:
        if not (SMOKE_BANK_PATH.exists() and SMOKE_REPRO_JSON.exists()):
            self.skipTest("Run --smoke scripts first.")
        self._assert_bank_and_repro_valid(SMOKE_BANK_PATH, SMOKE_REPRO_JSON, "smoke")

    def test_tworooms_quick_artifacts(self) -> None:
        if not (QUICK_BANK_PATH.exists() and QUICK_REPRO_JSON.exists()):
            self.skipTest("Run --quick scripts first.")
        self._assert_bank_and_repro_valid(QUICK_BANK_PATH, QUICK_REPRO_JSON, "quick")

    def test_tworooms_bank_and_invariants(self) -> None:
        if not (CKPT_DIR.exists() and BANK_PATH.exists() and REPRO_JSON.exists()):
            self.skipTest("Requires lewm-tworooms, tworooms_anchors_v1.npz, and tworooms_repro_n500.json.")
        from world_model_lens.backends import LeWMAdapter

        self._assert_bank_and_repro_valid(BANK_PATH, REPRO_JSON, "full")
        rep = json.loads(REPRO_JSON.read_text(encoding="utf-8"))
        if rep["repeatability"]["enabled"]:
            for sc, icc in rep["repeatability"]["repeat_icc_by_scale"].items():
                self.assertGreater(icc, 0.99, f"Low repeat_ICC at eps={sc}: {icc}")

        s13 = rep["scales"]["0.001"]
        self.assertLess(s13["paired_model_minus_shuffle"][2], 0.0)
        self.assertLessEqual(s13["wape_env_pct"], s13["wape_model_pct"])

        t6 = rep["table6_output_spaces"]
        print(
            f"[Diag] Table-6 dG (1e-3 -> 1e-2): pose={t6['Physical pose']['gram_change_median']:.4f}, "
            f"pix={t6['Pixels']['gram_change_median']:.4f}, "
            f"env_emb={t6['Embedding (env)']['gram_change_median']:.4f}, "
            f"mod_emb={t6['Embedding (model)']['gram_change_median']:.4f}"
        )
        print(
            f"[Diag] WAPE @1e-3: env={s13['wape_env_pct']:.1f}%, iso={s13['wape_iso_pct']:.1f}%, "
            f"model={s13['wape_model_pct']:.1f}%, oracle={s13['wape_oracle_pct']:.1f}%"
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        adapter = LeWMAdapter.from_checkpoint(CKPT_DIR, device=device, freeze=True)
        bank = load_counterfactual_bank(BANK_PATH)
        s_chk = summarize_jacobian_bank(bank.J_env_emb[0], bank.J_mod_emb[0], bank.episode_ids, n_boot=100)
        self.assertTrue(np.isfinite(s_chk["D_G_median"]))

        eps = float(bank.eps_grid[0])
        for idx in range(3):
            a_seqs, h_v = bank.perturbed_sequences_for_scale(idx, eps)
            z_ctx = torch.from_numpy(bank.context_embs[idx]).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                pred = adapter.forward(
                    z_ctx.unsqueeze(0).expand(a_seqs.shape[0], -1, -1),
                    torch.from_numpy(a_seqs).to(device=device, dtype=torch.float32),
                )[:, -1, :].double().cpu().numpy()
            J_rec = np.column_stack(
                [(pred[2 * d] - pred[2 * d + 1]) / (2.0 * h_v[d]) for d in range(bank.action_dim)]
            )
            self.assertLess(compute_gram_metrics(bank.J_mod_emb[0, idx], J_rec, top_k=2)["D_G"], 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
