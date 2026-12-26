"""Unit tests for ICWM research analysis (icwm.action_geometry) and plotting (icwm.plots)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from icwm.action_geometry import (
    AffineTunedLens,
    compute_calibration_references,
    compute_gram_metrics,
    compute_one_sided_wape,
    compute_wape,
    cross_scale_gram_change,
    episode_cluster_bootstrap_ci,
    load_counterfactual_bank,
    split_episodes_train_test,
    summarize_jacobian_bank,
)
from icwm.plots import (
    plot_adaln_patching_circuit,
    plot_baseline_reproduction,
    plot_encoder_scale_curvature,
    plot_predictor_depth_localization,
    plot_stage1_mechanistic_dashboard,
)

CKPT_DIR = REPO_ROOT / "lewm-reacher"
BANK_PATH = REPO_ROOT / "artifacts" / "banks" / "reacher_anchors_v1.npz"


class TestICWMActionGeometry(unittest.TestCase):
    def test_signed_jacobian_catches_sign_flip(self) -> None:
        rng = np.random.default_rng(123)
        J_env = rng.standard_normal((192, 5))
        m = compute_gram_metrics(J_env, -J_env, top_k=2)
        self.assertAlmostEqual(m["D_G"], 0.0, places=12)
        self.assertAlmostEqual(m["theta1_deg"], 0.0, places=5)
        self.assertAlmostEqual(m["topk_max_angle_deg"], 0.0, places=5)
        self.assertAlmostEqual(m["cos_signed"], -1.0, places=12)
        self.assertAlmostEqual(m["c1_signed"], -1.0, places=12)

    def test_different_hidden_dim_skips_signed(self) -> None:
        rng = np.random.default_rng(7)
        m = compute_gram_metrics(rng.standard_normal((192, 2)), rng.standard_normal((256, 2)))
        self.assertTrue(np.isfinite(m["D_G"]))
        self.assertIsNone(m["cos_signed"])

    def test_wape_exact_on_linear_response(self) -> None:
        rng = np.random.default_rng(11)
        J = rng.standard_normal((32, 3))
        G = J.T @ J
        U = rng.standard_normal((8, 3))
        r = np.linalg.norm((J @ U.T).T, axis=1)
        self.assertAlmostEqual(compute_wape(G, U, r), 0.0, places=12)
        self.assertAlmostEqual(compute_one_sided_wape(G, U, r, r), 0.0, places=12)

    def test_tuned_lens_recovers_linear_map_and_jacobian(self) -> None:
        rng = np.random.default_rng(99)
        W = rng.standard_normal((16, 12))
        b = rng.standard_normal((16,))
        H_tr = rng.standard_normal((200, 12))
        lens = AffineTunedLens(ridge_alpha=1e-8).fit(H_tr, H_tr @ W.T + b)
        H_te = rng.standard_normal((20, 12))
        self.assertLess(float(np.max(np.abs(lens.transform(H_te) - (H_te @ W.T + b)))), 1e-5)
        J_raw = rng.standard_normal((5, 12, 2))
        self.assertLess(
            float(np.max(np.abs(lens.transform_jacobian(J_raw) - np.einsum("oi,nia->noa", W, J_raw)))),
            1e-5,
        )

    def test_episode_split_and_bootstrap(self) -> None:
        ep_ids = np.repeat(np.arange(40), 3)
        tr, te = split_episodes_train_test(ep_ids, train_frac=0.5, seed=42)
        self.assertTrue(set(ep_ids[tr]).isdisjoint(set(ep_ids[te])))

        rng = np.random.default_rng(5)
        Js_e = rng.standard_normal((20, 16, 2))
        Js_m = Js_e + 0.1 * rng.standard_normal((20, 16, 2))
        G_e = np.einsum("nia,nib->nab", Js_e, Js_e)
        G_m = np.einsum("nia,nib->nab", Js_m, Js_m)
        refs = compute_calibration_references(G_e, G_m, n_draws=50, seed=42)
        cs = cross_scale_gram_change(G_e, G_m)
        self.assertEqual(refs["D_iso"].shape, (20,))
        self.assertEqual(cs["delta_g"].shape, (20,))
        med, lo, hi = episode_cluster_bootstrap_ci(refs["D_iso"], np.arange(20), n_boot=100, seed=42)
        self.assertLessEqual(lo, med)
        self.assertLessEqual(med, hi)

    def test_plots_importable(self) -> None:
        for fn in (
            plot_baseline_reproduction,
            plot_encoder_scale_curvature,
            plot_predictor_depth_localization,
            plot_adaln_patching_circuit,
            plot_stage1_mechanistic_dashboard,
        ):
            self.assertTrue(callable(fn))

    def test_reacher_bank_and_lewm_parity(self) -> None:
        if not (CKPT_DIR.exists() and BANK_PATH.exists()):
            self.skipTest("Requires local lewm-reacher checkpoint and reacher_anchors_v1.npz bank.")
        from world_model_lens.backends import LeWMAdapter

        device = "cuda" if torch.cuda.is_available() else "cpu"
        adapter = LeWMAdapter.from_checkpoint(CKPT_DIR, device=device, freeze=True)
        bank = load_counterfactual_bank(BANK_PATH)
        self.assertEqual(bank.n_anchors, 458)

        s13 = summarize_jacobian_bank(bank.J_env_emb[0], bank.J_mod_emb[0], bank.episode_ids, n_boot=200)
        s12 = summarize_jacobian_bank(bank.J_env_emb[2], bank.J_mod_emb[2], bank.episode_ids, n_boot=200)
        self.assertTrue(0.40 <= s13["D_G_median"] <= 0.47)
        self.assertTrue(0.12 <= s12["D_G_median"] <= 0.16)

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
            self.assertLess(compute_gram_metrics(bank.J_mod_emb[0, idx], J_rec)["D_G"], 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
