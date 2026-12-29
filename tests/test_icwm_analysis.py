"""Environment-agnostic unit tests for icwm.action_geometry and icwm.plots."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from icwm.action_geometry import (
    AffineTunedLens,
    compute_calibration_references,
    compute_gram_metrics,
    compute_icc_2way_single_abs,
    compute_one_sided_wape,
    compute_spearman_corr,
    compute_wape,
    cross_scale_gram_change,
    episode_cluster_bootstrap_ci,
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

    def test_zero_trace_raises_and_floor_rel(self) -> None:
        rng = np.random.default_rng(0)
        J_ok = rng.standard_normal((16, 2))
        J_zero = np.zeros((16, 2))
        with self.assertRaises(ValueError):
            compute_gram_metrics(J_zero, J_ok)
        with self.assertRaises(ValueError):
            compute_gram_metrics(J_ok, J_zero)

        J_rank1 = np.column_stack([np.ones(16), np.ones(16) * 1e-8])
        m = compute_gram_metrics(J_rank1, J_ok, floor_rel=1e-6)
        self.assertTrue(m["floor_env"])

    def test_wape_exact_on_linear_response(self) -> None:
        rng = np.random.default_rng(11)
        J = rng.standard_normal((32, 3))
        G = J.T @ J
        U = rng.standard_normal((8, 3))
        r = np.linalg.norm((J @ U.T).T, axis=1)
        self.assertAlmostEqual(compute_wape(G, U, r), 0.0, places=12)
        self.assertAlmostEqual(compute_one_sided_wape(G, U, r, r), 0.0, places=12)

    def test_icc_spearman_and_pixels_metric(self) -> None:
        from icwm.action_geometry import pixels_metric_vec

        m_exact = np.column_stack([np.linspace(0.1, 0.9, 20)] * 3)
        self.assertAlmostEqual(compute_icc_2way_single_abs(m_exact), 1.0, places=12)

        m_bias = np.column_stack([m_exact[:, 0], m_exact[:, 0] + 0.3, m_exact[:, 0] + 0.6])
        self.assertLess(compute_icc_2way_single_abs(m_bias), 0.7)

        x = np.array([1.0, 2.0, 2.0, 4.0, np.nan])
        y = np.array([10.0, 20.0, 20.0, 40.0, 99.0])
        self.assertAlmostEqual(compute_spearman_corr(x, y), 1.0, places=12)
        self.assertAlmostEqual(compute_spearman_corr(x, -y), -1.0, places=12)

        im = np.full((4, 4, 3), 255, dtype=np.uint8)
        pv = pixels_metric_vec(im)
        self.assertEqual(pv.shape, (48,))
        self.assertAlmostEqual(float(np.linalg.norm(pv)), 1.0, places=12)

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

    def test_episode_split_bootstrap_and_batch_summary(self) -> None:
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

        U = rng.standard_normal((20, 8, 2))
        r_act = np.linalg.norm(np.einsum("nia,nja->nji", Js_e, U), axis=2)
        summary = summarize_jacobian_bank(Js_e, Js_m, np.arange(20), U_heldout=U, r_actual=r_act, n_boot=50)
        self.assertEqual(summary["n_anchors"], 20)
        self.assertLess(summary["wape_model_pct"], 30.0)
        self.assertGreater(summary["cos_signed_median"], 0.8)

    def test_plots_importable(self) -> None:
        for fn in (
            plot_baseline_reproduction,
            plot_encoder_scale_curvature,
            plot_predictor_depth_localization,
            plot_adaln_patching_circuit,
            plot_stage1_mechanistic_dashboard,
        ):
            self.assertTrue(callable(fn))


if __name__ == "__main__":
    unittest.main(verbosity=2)
